import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from .data import TextDataset, Collator
from .model import ModelConfig, MRangeDetector


def metrics(y, pred, num_classes=2):
    if num_classes != 2:
        matrix = [[0] * num_classes for _ in range(num_classes)]
        for actual, predicted in zip(y, pred):
            matrix[actual][predicted] += 1
        f1s = []
        for i in range(num_classes):
            tp = matrix[i][i]
            fp = sum(matrix[j][i] for j in range(num_classes) if j != i)
            fn = sum(matrix[i][j] for j in range(num_classes) if j != i)
            f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        return {'accuracy': sum(matrix[i][i] for i in range(num_classes)) / len(y),
                'f1_macro': sum(f1s) / num_classes, 'count': len(y), 'confusion_matrix': matrix}

    tp = sum(a == 1 and b == 1 for a, b in zip(y, pred))
    tn = sum(a == 0 and b == 0 for a, b in zip(y, pred))
    fp = sum(a == 0 and b == 1 for a, b in zip(y, pred))
    fn = sum(a == 1 and b == 0 for a, b in zip(y, pred))
    div = lambda a, b: a / b if b else 0.0
    hr, mr = div(tn, tn + fp), div(tp, tp + fn)
    return {'accuracy': div(tp + tn, len(y)), 'precision_machine': div(tp, tp + fp), 'recall_human': hr, 'recall_machine': mr, 'avg_recall': (hr + mr) / 2, 'f1_machine': div(2 * tp, 2 * tp + fp + fn), 'count': len(y), 'confusion_matrix': [[tn, fp], [fn, tp]]}


def make_proxy(config, dtype):
    return AutoModel.from_pretrained(config.proxy, torch_dtype=dtype)


def tokenizer_for(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if tok.pad_token_id is None:
        raise ValueError('Proxy tokenizer must provide a pad or EOS token')
    tok.padding_side = 'right'
    return tok


def loader(path, tokenizer, length, batch, shuffle=False, num_classes=2):
    return DataLoader(TextDataset(path, num_classes), batch_size=batch, shuffle=shuffle, collate_fn=Collator(tokenizer, length))


def device_batch(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, data, device):
    model.eval()
    y, p = [], []
    for batch in data:
        batch = device_batch(batch, device)
        output = model(**batch)
        y.extend(batch['labels'].tolist())
        p.extend(output['logits'].argmax(-1).tolist())
    return metrics(y, p, model.config.num_classes)


def save(path, model, args, epoch, result):
    # Proxy weights are not duplicated. Loading requires the same proxy revision.
    state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith('proxy.')}
    torch.save({'config': asdict(model.config), 'head': state, 'max_length': args.max_length, 'epoch': epoch, 'validation': result, 'train_args': vars(args)}, path)


def run_train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.proxy_dtype == 'bf16' else torch.float32
    if not 0 <= args.alpha_f <= 1:
        raise ValueError("alpha-f must be in [0,1]")
    config = ModelConfig(alpha_f=args.alpha_f, alpha_aux=(1-args.alpha_f)/4, proxy=args.proxy, attention_dim=args.attention_dim, global_tokens=args.global_tokens, band_width=args.band_width, dilation=args.dilation, random_ratio=args.random_ratio, ablation=args.ablation, num_classes=args.num_classes)
    tokenizer = tokenizer_for(config.proxy)
    train = loader(args.train, tokenizer, args.max_length, args.micro_batch_size, True, config.num_classes)
    val = loader(args.validation, tokenizer, args.max_length, args.micro_batch_size, num_classes=config.num_classes)
    model = MRangeDetector(make_proxy(config, dtype), config).to(device)
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    steps = math.ceil(len(train.dataset) / args.batch_size) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optim, num_warmup_steps=args.warmup_steps, num_training_steps=steps)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    assumptions = {'paper': 'https://aclanthology.org/2025.findings-acl.469.pdf',
        'unspecified_choices': {'proxy_id': config.proxy, 'attention_dim': config.attention_dim,
        'global_tokens': config.global_tokens, 'band_width': config.band_width, 'dilation': config.dilation,
        'random_ratio': config.random_ratio, 'qkv_activation': 'tanh', 'attention_heads': 1,
        'classifier': 'linear', 'checkpoint_selection': 'validation machine F1 (binary) or macro F1 (multiclass)',
        'evaluation_random_mask': 'sha256(text) seed', 'proxy_dtype': args.proxy_dtype,
        'alpha_f':config.alpha_f, 'alpha_aux':config.alpha_aux,
        'warmup_steps':args.warmup_steps, 'total_steps':steps, 'seed':args.seed,
        'ablation': config.ablation, 'raw_ablation_interpretation': 'remove raw pooled representation',
        'ablation_loss': 'remaining auxiliary losses keep original weights; no auxiliary losses uses main CE'}}
    (out / 'assumptions.json').write_text(json.dumps(assumptions, indent=2) + '\n', encoding='utf-8')
    best = -1.0
    global_step = 0
    started = time.monotonic()
    # Micro batches partition each effective batch exactly, including the tail.
    if args.batch_size % args.micro_batch_size:
        raise ValueError('batch-size must be divisible by micro-batch-size')
    accumulation = args.batch_size // args.micro_batch_size
    for epoch in range(1, args.epochs + 1):
        model.train()
        optim.zero_grad(set_to_none=True)
        total_loss = 0.0
        pending = 0
        for idx, batch in enumerate(train):
            batch = device_batch(batch, device)
            batch.pop('seeds')  # independently resample random masks during training
            n = len(batch['labels'])
            loss = model(**batch)['loss']
            (loss * n).backward()
            pending += n
            total_loss += loss.item() * n
            if (idx + 1) % accumulation == 0 or idx + 1 == len(train):
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.div_(pending)
                optim.step()
                scheduler.step()
                global_step += 1
                if args.log_every and global_step % args.log_every == 0:
                    print(json.dumps({'epoch': epoch, 'step': global_step, 'total_steps': steps,
                                      'examples_seen_epoch': min((idx + 1) * args.micro_batch_size, len(train.dataset)),
                                      'elapsed_seconds': round(time.monotonic() - started, 1),
                                      'learning_rate': scheduler.get_last_lr()[0]}), flush=True)
                optim.zero_grad(set_to_none=True)
                pending = 0
        result = evaluate(model, val, device)
        print(json.dumps({'epoch': epoch, 'train_loss': total_loss / len(train.dataset), 'validation': result}), flush=True)
        save(out / 'last.pt', model, args, epoch, result)
        score = result['f1_machine'] if config.num_classes == 2 else result['f1_macro']
        if score > best:
            best = score
            save(out / 'best.pt', model, args, epoch, result)


def load_checkpoint(checkpoint, proxy, device, dtype):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = ModelConfig(**ckpt['config'])
    if proxy:
        config.proxy = proxy
    model = MRangeDetector(make_proxy(config, dtype), config)
    missing, unexpected = model.load_state_dict(ckpt['head'], strict=False)
    if unexpected or any(not k.startswith('proxy.') for k in missing):
        raise ValueError(f'Invalid checkpoint: missing={missing}, unexpected={unexpected}')
    model.to(device)
    model.eval()
    return model, config, ckpt['max_length']


@torch.inference_mode()
def predict_one(model, tok, text, max_length, device):
    import hashlib
    if not text.strip():
        raise ValueError('Text must not be empty')
    inputs = tok([text], truncation=True, max_length=max_length, padding=True, return_tensors='pt')
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big') % (2**63 - 1)
    result = model(input_ids=inputs['input_ids'].to(device),
                   attention_mask=inputs['attention_mask'].to(device), seeds=[seed])
    human, machine = result['logits'].softmax(-1)[0].tolist()
    return {'label': int(machine > human), 'human_probability': human, 'machine_probability': machine}


def run_eval(args):
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.proxy_dtype == 'bf16' else torch.float32
    model, config, max_length = load_checkpoint(args.checkpoint, args.proxy, device, dtype)
    tok = tokenizer_for(config.proxy)
    if args.command == 'predict':
        if config.num_classes != 2:
            raise ValueError('predict currently supports binary models only; use evaluate')
        print(json.dumps(predict_one(model, tok, args.text, max_length, device), indent=2))
    else:
        data = loader(args.data, tok, max_length, args.micro_batch_size, num_classes=config.num_classes)
        print(json.dumps(evaluate(model, data, device), indent=2))


def main():
    p = argparse.ArgumentParser(description='M-RangeDetector training and evaluation')
    sub = p.add_subparsers(dest='command', required=True)
    tr = sub.add_parser('train')
    tr.add_argument('--train', required=True)
    tr.add_argument('--validation', required=True)
    tr.add_argument('--output-dir', required=True)
    tr.add_argument('--proxy', default='meta-llama/Llama-3.2-1B')
    tr.add_argument('--num-classes', type=int, default=2)
    tr.add_argument('--epochs', type=int, default=20)
    tr.add_argument('--batch-size', type=int, default=64)
    tr.add_argument('--lr', type=float, default=3e-5)
    tr.add_argument('--weight-decay', type=float, default=1e-5)
    tr.add_argument('--warmup-steps', type=int, default=2000)
    tr.add_argument('--max-length', type=int, default=512)
    tr.add_argument('--attention-dim', type=int, default=256)
    tr.add_argument('--global-tokens', type=int, default=1)
    tr.add_argument('--band-width', type=int, default=16)
    tr.add_argument('--dilation', type=int, default=4)
    tr.add_argument('--random-ratio', type=float, default=0.25)
    tr.add_argument('--ablation', choices=['none','all','raw','global','band','dilated','random','pseudo'], default='none')
    tr.add_argument('--alpha-f', type=float, default=0.5)
    tr.add_argument('--seed', type=int, default=42)
    tr.add_argument('--log-every', type=int, default=20, help='Log every N optimizer steps; 0 disables')
    ev = sub.add_parser('evaluate')
    ev.add_argument('--checkpoint', required=True)
    ev.add_argument('--data', required=True)
    ev.add_argument('--proxy', help='Local path to the exact proxy used during training')
    pred = sub.add_parser('predict')
    pred.add_argument('--checkpoint', required=True)
    pred.add_argument('--text', required=True)
    pred.add_argument('--proxy', help='Local path to the exact proxy used during training')
    for parser in (tr, ev, pred):
        parser.add_argument('--micro-batch-size', type=int, default=4)
        parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
        parser.add_argument('--proxy-dtype', choices=['bf16', 'float32'], default='bf16' if torch.cuda.is_available() else 'float32')
    args = p.parse_args()
    if args.micro_batch_size < 1 or (args.command == 'train' and (args.batch_size < 1 or args.epochs < 1)):
        p.error('Batch sizes and epochs must be positive')
    (run_train if args.command == 'train' else run_eval)(args)


if __name__ == '__main__':
    main()

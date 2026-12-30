"""White-box features for the SeqXGPT baseline: how surprising each word is to each local model.

    python -m magret.whitebox                                # every task that has features
    python -m magret.whitebox --tasks squad --models qwen --limit 16 --out-dir /tmp/wb   # smoke

Every detection instance (the texts of outputs/features/<task>.npz) is run once through every
open-source model. A token's negative log-likelihood is spread over the characters it covers and
a word's value is the mean over its characters - SeqXGPT's "word-wise log probability list"
(Wang et al., 2023), aligned through the tokenizer's offset mapping instead of the original
per-tokenizer byte tables.

Models are loaded with 4-bit bitsandbytes weights and fp32 arithmetic: a 7-9B model then fits on
one 11 GB card, and Pascal GPUs have no fast fp16 path. Output: outputs/whitebox/<task>/<model>.npz
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import features as feat
from .bench import Instance
from .config import OUT_DIR, load_yaml, model_names, models_config, runtime_config, task_names
from .thermal import Cooldown, gpu_index

WHITEBOX_DIR = OUT_DIR / "whitebox"
WORD = re.compile(r"\S+")


def instance_key(inst: Instance) -> str:
    return f"{inst.sample_id}|{inst.label}|{inst.setting}"


# --------------------------------------------------------------------------- alignment

def word_values(text: str, offsets, values) -> np.ndarray:
    """Per-word mean of per-token values, for the words the scored tokens reach.

    `offsets[i]` is the character span of token i (empty for special tokens) and `values[i]` its
    score (NaN = not scored). Words past the last scored character - a truncated text - are left
    out; a word none of whose characters was scored gets 0.
    """
    total = np.zeros(len(text))
    count = np.zeros(len(text))
    reach = 0
    for (start, end), value in zip(offsets, values):
        if end > start and not np.isnan(value):
            total[start:end] += value
            count[start:end] += 1
            reach = max(reach, end)
    out = []
    for m in WORD.finditer(text):
        if m.end() > reach:
            break
        c = count[m.start():m.end()]
        covered = c > 0
        out.append(float((total[m.start():m.end()][covered] / c[covered]).mean()) if covered.any() else 0.0)
    return np.asarray(out, dtype=np.float32)


def start_token(tok) -> int:
    """Token put in front of a text whose tokenizer adds none, so the first word has a context."""
    if tok.bos_token_id is not None:
        return tok.bos_token_id
    if "<|endoftext|>" in tok.get_vocab():
        return tok.convert_tokens_to_ids("<|endoftext|>")
    return tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id


def encode(tok, texts: list[str], max_tokens: int) -> tuple[list[list[int]], list[list[tuple[int, int]]]]:
    enc = tok(texts, return_offsets_mapping=True, truncation=True, max_length=max_tokens)
    start = start_token(tok)
    ids, offsets = [list(x) for x in enc["input_ids"]], [list(x) for x in enc["offset_mapping"]]
    for row, spans in zip(ids, offsets):
        if not row or spans[0][1] > spans[0][0]:        # starts with a text token
            row.insert(0, start)
            spans.insert(0, (0, 0))
    return ids, offsets


# --------------------------------------------------------------------------- scoring

@torch.inference_mode()
def token_nll(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """(B, T) negative log-likelihood of each token given the ones before it; NaN at position 0
    and at padding. The vocabulary projection is done `chunk` tokens at a time: the full logits
    of a batch would take gigabytes with a 150k vocabulary."""
    hidden = model.base_model(input_ids=input_ids, attention_mask=attention_mask,
                              use_cache=False).last_hidden_state
    head = model.get_output_embeddings()
    valid = attention_mask[:, 1:].bool()
    states, targets = hidden[:, :-1][valid], input_ids[:, 1:][valid]
    dtype = head.weight.dtype if head.weight.dtype.is_floating_point else states.dtype
    nll = torch.empty(len(targets), dtype=torch.float32, device=hidden.device)
    for i in range(0, len(targets), chunk):
        logits = head(states[i:i + chunk].to(dtype)).float()
        nll[i:i + chunk] = F.cross_entropy(logits, targets[i:i + chunk], reduction="none")
    out = torch.full(input_ids.shape, float("nan"), dtype=torch.float32, device=hidden.device)
    out[:, 1:][valid] = nll
    return out


def score_texts(model, tok, texts: list[str], device, max_tokens: int, batch_tokens: int,
                cooldown: Cooldown | None = None, log=None) -> list[np.ndarray]:
    """Word-level NLL of every text. Texts are batched longest first under a token budget."""
    ids, offsets = encode(tok, texts, max_tokens)
    pad = tok.pad_token_id if tok.pad_token_id is not None else start_token(tok)
    order = sorted(range(len(texts)), key=lambda i: -len(ids[i]))
    out: list = [None] * len(texts)
    done, n_tokens, t0, last = 0, 0, time.time(), time.time()
    while done < len(order):
        width = len(ids[order[done]])
        batch = order[done:done + max(1, batch_tokens // width)]
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, j in enumerate(batch):
            input_ids[r, :len(ids[j])] = torch.tensor(ids[j])
            mask[r, :len(ids[j])] = 1
        try:
            nll = token_nll(model, input_ids.to(device), mask.to(device)).cpu().numpy()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            batch_tokens = max(width, batch_tokens // 2)
            continue
        for r, j in enumerate(batch):
            out[j] = word_values(texts[j], offsets[j], nll[r, :len(ids[j])])
            n_tokens += len(ids[j])
        done += len(batch)
        if cooldown is not None:
            cooldown.check()
        if log is not None and (time.time() - last > 60 or done == len(order)):
            last = time.time()
            log(f"   {done}/{len(order)} texts, {n_tokens / (time.time() - t0):.0f} tokens/s")
    return out


def load_scorer(name: str, device):
    """Tokenizer and 4-bit model of a local generator, set up for fp32 arithmetic on one GPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = models_config()["models"][name]
    tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg.get("revision"))
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["repo"], revision=cfg.get("revision"), quantization_config=quant, dtype=torch.float16,
        device_map={"": gpu_index(device)}, low_cpu_mem_usage=True)
    return tok, widen(model.eval())


def widen(model):
    """Make an fp16-loaded model compute in fp32. The unquantised parts (embeddings, norms, output
    layer) arrive as fp16: the input embedding table stays fp16 to save memory, but its output is
    handed on as fp32 and everything else is widened, so that no matrix product runs in fp16."""
    emb = model.get_input_embeddings()
    emb.register_forward_hook(lambda module, args, output: output.float())
    for p in model.parameters():
        if p.dtype == torch.float16 and p is not emb.weight:
            p.data = p.data.float()
    return model


# --------------------------------------------------------------------------- storage

def path_for(task: str, model: str, out_dir: Path = WHITEBOX_DIR) -> Path:
    return out_dir / task / f"{model}.npz"


def save(path: Path, keys: list[str], arrays: list[np.ndarray], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, values=np.concatenate(arrays) if arrays else np.zeros(0, np.float32),
                        lengths=np.array([len(a) for a in arrays], dtype=np.int64),
                        meta=json.dumps({**meta, "keys": keys}))
    tmp.replace(path)


def load(path: Path) -> tuple[list[str], list[np.ndarray], dict]:
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        bounds = np.cumsum(z["lengths"])[:-1]
        return meta["keys"], np.split(z["values"], bounds), meta


def is_done(path: Path, keys: list[str], max_tokens: int) -> bool:
    if not path.exists():
        return False
    stored, _, meta = load(path)
    return stored == keys and meta.get("max_tokens") == max_tokens


def word_features(task: str, instances: list[Instance], models: list[str], max_words: int,
                  out_dir: Path = WHITEBOX_DIR) -> list[np.ndarray]:
    """One (n_words, n_models) array per instance: the words every model scored, at most
    `max_words` of them."""
    keys = [instance_key(i) for i in instances]
    per_model = []
    for m in models:
        stored, arrays, _ = load(path_for(task, m, out_dir))
        if stored != keys:
            raise ValueError(f"{path_for(task, m, out_dir)} was built for a different set of texts; "
                             "rerun python -m magret.whitebox")
        per_model.append(arrays)
    out = []
    for row in zip(*per_model):
        n = min(max_words, *(len(a) for a in row))
        out.append(np.stack([a[:n] for a in row], axis=1))
    return out


def available_models(task: str, out_dir: Path = WHITEBOX_DIR) -> list[str]:
    return [m for m in model_names(only_open_source=True) if path_for(task, m, out_dir).exists()]


# --------------------------------------------------------------------------- CLI

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=task_names(), choices=task_names())
    p.add_argument("--models", nargs="+", default=model_names(only_open_source=True))
    p.add_argument("--device", default=f"cuda:{runtime_config()['gpus'][0]}",
                   help="default: first GPU of configs/runtime.yaml")
    p.add_argument("--limit", type=int, help="score only the first N texts of each task (smoke run)")
    p.add_argument("--feature-dir", type=Path, default=feat.FEATURE_DIR)
    p.add_argument("--out-dir", type=Path, default=WHITEBOX_DIR)
    p.add_argument("--config", default="train.yaml")
    args = p.parse_args()
    cfg = load_yaml(args.config)["seqxgpt"]["whitebox"]
    log = lambda s: print(s, flush=True)   # noqa: E731

    texts, keys = {}, {}
    for task in args.tasks:
        if not (args.feature_dir / f"{task}.npz").exists():
            log(f"{task}: no features yet (python -m magret.features), skipped")
            continue
        instances = feat.load(task, args.feature_dir).instances[:args.limit]
        texts[task] = [i.text for i in instances]
        keys[task] = [instance_key(i) for i in instances]
    cooldown = Cooldown(args.device, log)
    failed = []
    for name in args.models:
        todo = [t for t in texts if not is_done(path_for(t, name, args.out_dir), keys[t], cfg["max_tokens"])]
        if not todo:
            log(f"== {name}: all tasks done")
            continue
        try:        # one model failing must not cost the others their night
            score_model(name, todo, texts, keys, cfg, args, cooldown, log)
        except Exception:
            failed.append(name)
            log(f"!!! {name} failed:\n{traceback.format_exc()}")
        gc.collect()            # 4-bit models sit in reference cycles; without this the next
        torch.cuda.empty_cache()    # model is loaded on top of the previous one
    log(f"done (GPU peak {cooldown.peak} C, paused {cooldown.paused_s:.0f} s for cooling)")
    if failed:
        raise SystemExit(f"white-box scoring failed for: {', '.join(failed)}")


def score_model(name: str, todo: list[str], texts: dict, keys: dict, cfg: dict, args, cooldown, log) -> None:
    repo = models_config()["models"][name]["repo"]
    log(f"== {name}: loading {repo} (4-bit) on {args.device}")
    t0 = time.time()
    on_gpu = gpu_index(args.device) is not None
    before = torch.cuda.memory_allocated(args.device) / 2**30 if on_gpu else 0.0
    tok, model = load_scorer(name, args.device)
    used = torch.cuda.memory_allocated(args.device) / 2**30 if on_gpu else 0.0
    log(f"   loaded in {time.time() - t0:.0f} s, {used:.1f} GiB on the GPU ({before:.1f} GiB before loading)")
    for task in todo:
        log(f"  {name} / {task}: {len(texts[task])} texts")
        arrays = score_texts(model, tok, texts[task], args.device, cfg["max_tokens"],
                             cfg["batch_tokens"], cooldown, log)
        path = path_for(task, name, args.out_dir)
        save(path, keys[task], arrays, {"task": task, "model": name, "repo": repo,
                                        "max_tokens": cfg["max_tokens"]})
        words = np.array([len(a) for a in arrays])
        log(f"  -> {path}  words per text: mean {words.mean():.0f}, max {words.max()}; "
            f"mean NLL {np.concatenate(arrays).mean():.2f}")


if __name__ == "__main__":
    main()

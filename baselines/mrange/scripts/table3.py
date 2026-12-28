"""Run as python -m scripts.table3 from project root."""
import json
from pathlib import Path
import torch
from mrange.cli import make_proxy, tokenizer_for, loader, evaluate
from mrange.model import ModelConfig, MRangeDetector

root = Path('data/ghostbuster-source')
out = Path('outputs/table3')
out.mkdir(parents=True, exist_ok=True)
checkpoint = 'outputs/ghostbuster/indomain_all/best.pt'
ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
cfg = ModelConfig(**ck['config'])
model = MRangeDetector(make_proxy(cfg, torch.bfloat16), cfg)
missing, extra = model.load_state_dict(ck['head'], strict=False)
assert not extra and all(k.startswith('proxy.') for k in missing)
model.cuda().eval()
tok = tokenizer_for(cfg.proxy)
prompts = ['gpt_prompt1','gpt_prompt2','gpt_writing','gpt_semantic']
report = dict(checkpoint=checkpoint, excluded_empty=json.loads((out/'test.json').read_text())['excluded_empty'], assumptions=[
    'Same human test negatives per generator, as Ghostbuster run.py',
    'Prompts = arithmetic mean of four machine-positive F1 scores',
    'ETS mapped to TOEFL-11; human-only sets scored by accuracy'])
for name in ['lang8','ets','toefl91','claude',*prompts]:
    native_test = name in ('lang8','ets','toefl91')
    path = Path('data') / ('table3_'+name+'.jsonl')
    result = evaluate(model, loader(path,tok,ck['max_length'],8),'cuda')
    if native_test:
        result = {k:result[k] for k in ('accuracy','count','confusion_matrix')}
    report[name] = result
    print(name,result,flush=True)
report['prompts'] = dict(f1_machine=sum(report[n]['f1_machine'] for n in prompts)/4)
(out/'test.json').write_text(json.dumps(report,indent=2))

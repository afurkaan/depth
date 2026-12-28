"""Section 4.6 analysis; assumptions recorded in output."""
import json, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoTokenizer, AutoModel
from mrange.model import ModelConfig, MRangeDetector, masks

root=Path('outputs/attention_analysis'); root.mkdir(parents=True,exist_ok=True)
ckpt=torch.load('outputs/ghostbuster/indomain_all/best.pt',map_location='cpu',weights_only=True)
config=ModelConfig(**ckpt['config'])
tok=AutoTokenizer.from_pretrained(config.proxy)
if tok.eos_token_id is None: raise ValueError('Analysis needs an EOS token')
proxy=AutoModel.from_pretrained(config.proxy,torch_dtype=torch.bfloat16)
model=MRangeDetector(proxy,config); model.load_state_dict(ckpt['head'],strict=False); model.to('cuda').eval()
items={}
for split in ('train','validation','test'):
 with open(f'data/ghostbuster-indomain/all/{split}.jsonl') as f:
  for line in f:
   x=json.loads(line);items[x['source']]=x
samples=random.Random(42).sample(list(items.values()),1000)
result=[]
with torch.no_grad():
 for row in samples:
  ids=tok(row['text'],truncation=True,max_length=ckpt['max_length']-1,return_tensors='pt')['input_ids'].to('cuda')
  ids=torch.cat((ids,torch.tensor([[tok.eos_token_id]],device='cuda')),dim=1)
  valid=torch.ones_like(ids,dtype=torch.bool)
  h=model.proxy(input_ids=ids,attention_mask=valid,use_cache=False).last_hidden_state.float()
  ms=masks(valid,config,seeds=[42])
  values=[]; minimum=[]; native=[]
  for branch,mask in zip(model.branches,ms):
   q=torch.tanh(branch.q(h));k=torch.tanh(branch.k(h))
   # Analysis token is made global in each mask, as stated in section 4.6.

   scores=(q[:,-1:,:] @ k.transpose(-2,-1))/math.sqrt(config.attention_dim)
   local=scores.masked_fill(~mask[:,-1:,:],float('-inf')).softmax(-1)
   native.append((local[0,0,:-1]>3e-5).double().mean().item())
   scores=scores.softmax(-1)
   minimum.append(scores[0,0,:-1].min().item())
   values.append((scores[0,0,:-1]>3e-5).float().mean().item())
  result.append({'source':row['source'],'label':row['label'],'theta':values,'minimum':minimum,'native_control':native})
(root/'diagnostics.json').write_text(json.dumps({'assumptions':{'checkpoint':'indomain_all/best.pt','sample':'1000 from all Ghostbuster splits; seed 42','special_token':'existing proxy EOS appended; max length includes token','global_ts':'last query attends all preceding tokens in each branch','threshold':3e-5,'native_control':'Diagnostic only: keep original masks for last query; random seed 42','denominator':'preceding tokens excluding Ts'},'values':result},indent=2)+'\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,4,figsize=(12,4))
for i,name in enumerate(('global','band','dilated','random')):
 axes[i].boxplot([[r['native_control'][i] for r in result if r['label']==label] for label in (0,1)],tick_labels=['Human','Machine'])
 axes[i].set_title(name);axes[i].set_ylim(0,1)
fig.suptitle('Diagnostic only: original masks without global override');fig.tight_layout();fig.savefig(root/'diagnostics.png',dpi=160)

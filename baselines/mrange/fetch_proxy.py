import argparse
import json
from pathlib import Path
from huggingface_hub import snapshot_download

revisions = json.loads(Path('proxies.json').read_text())
parser = argparse.ArgumentParser()
parser.add_argument('model', choices=revisions, nargs='?', default='Llama-3.2-1B')
name = parser.parse_args().model
owner = 'Qwen' if name.startswith('Qwen') else 'meta-llama'
snapshot_download(f'{owner}/{name}', revision=revisions[name],
                  local_dir=f'data/models/{name}', ignore_patterns=['original/*'])

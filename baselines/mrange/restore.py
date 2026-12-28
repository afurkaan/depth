"""Restore the exact JSONL files, verifying their SHA-256 digests."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

root = Path(__file__).resolve().parent
index = json.loads((root/'datasets/index.json').read_text())
for name, record in index.items():
    target = (root/name).resolve()
    target.relative_to(root/'data')
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
        path = Path(tmp.name)
        try:
            for part in record['parts']:
                source = (root/part).resolve()
                source.relative_to(root/'datasets')
                with gzip.open(source,'rb') as stream:
                    while block := stream.read(1024**2):
                        tmp.write(block)
                        digest.update(block)
            tmp.close()
            if digest.hexdigest() != record['sha256']:
                raise ValueError(name)
            if target.exists():
                with target.open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest() != record['sha256']:
                        raise FileExistsError(name)
            else:
                path.rename(target)
        finally:
            path.unlink(missing_ok=True)
print(f'{len(index)} JSONL verified')

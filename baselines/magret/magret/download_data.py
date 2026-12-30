"""Fetch the prompts and human texts: the SICO files, straight from their authors' repository.

    python -m magret.download_data        # -> data/raw/sico/{squad,eli5,yelp}/*.tsv and data/bench/*.jsonl

Source: https://github.com/ColinLu50/Evade-GPT-Detector, folder datasets/, at a fixed commit. That repository has no
licence file, so the texts are not copied into this one.
"""
from __future__ import annotations

import hashlib
import urllib.request

from .config import RAW_DIR
from .data import build_bench

URL = "https://raw.githubusercontent.com/ColinLu50/Evade-GPT-Detector/dea56350c43d8639f0b1bc9b5144164ccee0e2f0/datasets/"
SHA256 = {
    "eli5/eval.tsv": "1f309c87df459a175fad31e928b62f87bcf54d142b1fd24431fcef4531035321",
    "eli5/incontext.tsv": "11fa3d97a57dceedc41d0927613114cdd7cd1a4b619718bc68ffb79036ad8be7",
    "eli5/test.tsv": "e4482bad6d082b801d7f0b1fc1628f63dc7dde5e5c89399c3a6edcb2f571f644",
    "squad/eval.tsv": "f7b0952974d9def384f5f17b294b3a6eb8e6b23a34afbb135c2afc6c7543f73e",
    "squad/incontext.tsv": "ec2fa5b092a6a16885635ac048b3f8539fbd3a5fa922fbf56bdef22ff3afcd09",
    "squad/test.tsv": "d32dc9adaaa77ebe04c53b6c0ad0316495339508a05f00d78649853547580873",
    "yelp/eval.tsv": "1519f728d6b5b6a035e1f3aa34699462bfc2a89c788285d2c2049aaabbb8d68b",
    "yelp/incontext.tsv": "3f31e3ab1e5448e8651796e6766136cee2aacaac405b7386e052c62f672c73d3",
    "yelp/test.tsv": "fdcc5e8eb493741f4c6290a55b19882c4f3163a687e2e01b458d34c09cce645a",
}


def main() -> None:
    for name, expected in SHA256.items():
        path = RAW_DIR / name
        if not path.exists():
            with urllib.request.urlopen(URL + name, timeout=60) as r:
                data = r.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{path} is not the expected file")
    print(build_bench())


if __name__ == "__main__":
    main()

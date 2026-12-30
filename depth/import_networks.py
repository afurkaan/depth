"""Pack trained networks of the experiment code into weights/networks/<name>.safetensors (one file per run).

    python depth/import_networks.py <outputs/detect of the experiments> [--only name ...]

The experiments keep one folder per run (settings.json, model_seed<k>.pt) under mapnet/, mapnet_channels/, toknet/
and locnet/. Weights are stored as fp16, the statistics of the normalisation layers as fp32.
"""
import argparse
import glob
import hashlib
import json
import os

import torch
from safetensors.torch import save_file

SETS = {"base": ["surp", "logrank"], "full": ["surp", "logrank", "ent", "curv"], "lensct": ["surp_in", "surp", "surp_n2"]}
KIND = {"mapnet": "map", "mapnet_channels": "map", "toknet": "token", "locnet": "sentence"}
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--out", default=os.path.join(HERE, "weights", "networks"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seen = {}
    for family, kind in KIND.items():
        for folder in sorted(glob.glob(os.path.join(args.source, family, "*", ""))):
            name = os.path.basename(folder[:-1])
            files = sorted(glob.glob(os.path.join(folder, "model_seed*.pt")))
            if not files or args.only and name not in args.only:
                continue
            s = json.load(open(os.path.join(folder, "settings.json")))
            assert len(files) == s["seeds"], folder
            channels = s.get("quantities") or SETS.get(s["channels"]) or s["channels"].split("+")
            tensors, digest = {}, hashlib.sha256()
            for seed, path in enumerate(files):
                for key, v in torch.load(path, map_location="cpu", weights_only=True).items():
                    digest.update(v.numpy().tobytes())
                    small = v.is_floating_point() and "running" not in key
                    tensors[f"{seed}/{key}"] = v.half().contiguous() if small else v.contiguous()
            info = {"kind": kind, "proxy": s.get("proxy", "llama2-chat"), "lens": s.get("lens", "tuned"), "layers": s["layers"],
                    "quantities": channels, "seeds": s["seeds"], "trained_on": s.get("train") or s.get("set", "mix"),
                    "limit": s.get("limit"), "cut_copies": bool(s.get("cuts")), "augmented": bool(s.get("augment"))}
            same = seen.setdefault((digest.hexdigest(), info["lens"]), name)
            if same != name:
                print(f"{name}: identical to {same}, left out")
                continue
            save_file(tensors, os.path.join(args.out, name + ".safetensors"), {k: json.dumps(v) for k, v in info.items()})
            print(f"{name}: {kind}, {info['proxy']}, {'+'.join(channels)}, layers {info['layers']}, trained on {info['trained_on']}")


if __name__ == "__main__":
    main()

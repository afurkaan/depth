"""Llama-2-7B-chat with 4-bit weights on computers without an NVIDIA card (Apple chips, CPU).

bitsandbytes needs CUDA, so its nf4 format is rebuilt here: every 64 weights share one scale, their largest absolute
value, and each weight becomes the nearest of 16 fixed levels. A layer is unpacked to fp32 only while it computes, all
layers of one shape into the same buffer. The model takes about 5 GB of memory that way.

    python -m depth.nf4        # models/llama2-chat -> models/llama2-chat-nf4/model.safetensors, once
"""
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from depth.scorer import LLAMA_DIR

PACKED = os.path.join(os.path.dirname(LLAMA_DIR), "llama2-chat-nf4", "model.safetensors")
BLOCK = 64
LEVELS = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
          -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
          0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]
METAL = """
#include <metal_stdlib>
using namespace metal;
kernel void unpack(device float* out [[buffer(0)]], device const uchar* codes [[buffer(1)]],
                   device const float* scale [[buffer(2)]], device const float* levels [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    float s = scale[i / 32];
    uchar pair = codes[i];
    out[2 * i] = levels[pair >> 4] * s;
    out[2 * i + 1] = levels[pair & 15] * s;
}
"""


def pack(weight):
    """(rows, columns) -> two codes per byte, one scale per 64 weights."""
    x = weight.float().reshape(-1, BLOCK)
    scale = x.abs().amax(1)
    levels = torch.tensor(LEVELS, device=x.device)
    codes = torch.bucketize(x / scale.clamp(min=1e-12)[:, None], (levels[1:] + levels[:-1]) / 2).to(torch.uint8).flatten()
    return codes[::2] << 4 | codes[1::2], scale


class Unpacker:
    """Turns packed weights back into fp32 matrices. One buffer per shape, overwritten by the next layer."""

    def __init__(self, device):
        self.levels, self.buffers = torch.tensor(LEVELS, device=device), {}
        self.metal = torch.mps.compile_shader(METAL) if torch.device(device).type == "mps" else None

    def __call__(self, codes, scale, shape):
        if self.metal is None:
            pairs = torch.stack([codes >> 4, codes & 15], 1).int()
            return (self.levels[pairs].reshape(-1, BLOCK) * scale[:, None]).reshape(shape)
        if shape not in self.buffers:
            self.buffers[shape] = torch.empty(shape, device=codes.device)
        self.metal.unpack(self.buffers[shape], codes, scale, self.levels, threads=codes.numel())
        return self.buffers[shape]


class PackedLinear(nn.Module):
    def __init__(self, codes, scale, shape, unpacker):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.shape, self.unpacker = shape, unpacker

    def forward(self, x):
        return nn.functional.linear(x, self.unpacker(self.codes, self.scale, self.shape))


def convert(source=LLAMA_DIR, target=PACKED):
    """Packs the matrices of the 32 blocks. Embedding, output layer and norms stay as they are, as in bitsandbytes."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with open(os.path.join(source, "model.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    out = {}
    for shard in sorted(set(where.values())):
        with safe_open(os.path.join(source, shard), "pt") as f:
            for name in f.keys():
                if name.endswith("rotary_emb.inv_freq"):
                    continue
                w = f.get_tensor(name)
                if name.endswith("_proj.weight"):
                    codes, scale = pack(w.to(device))
                    out[name[:-6] + "codes"], out[name[:-6] + "scale"] = codes.cpu(), scale.cpu()
                else:
                    out[name] = w.half().contiguous()
    os.makedirs(os.path.dirname(target), exist_ok=True)
    save_file(out, target + ".part")
    os.replace(target + ".part", target)


def load(device, folder=LLAMA_DIR, packed=PACKED):
    """The frozen model; it computes in fp32, only the embedding table is kept in fp16."""
    from transformers import AutoConfig, AutoModelForCausalLM
    config, tensors, unpacker = AutoConfig.from_pretrained(folder), load_file(packed), Unpacker(device)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    for name, module in list(model.named_modules()):
        if name.endswith("_proj"):
            parent, _, own = name.rpartition(".")
            shape = (module.out_features, module.in_features)
            setattr(model.get_submodule(parent), own,
                    PackedLinear(tensors.pop(name + ".codes").to(device), tensors.pop(name + ".scale").to(device), shape, unpacker))
    embedding = model.get_input_embeddings()
    for name, w in tensors.items():
        parent, _, own = name.rpartition(".")
        module = model.get_submodule(parent)
        setattr(module, own, nn.Parameter(w.to(device, torch.float16 if module is embedding else torch.float32), requires_grad=False))
    embedding.register_forward_hook(lambda module, args, output: output.float())
    model.model.rotary_emb = type(model.model.rotary_emb)(config).to(device)      # its frequencies are computed, not stored
    return model.eval()


if __name__ == "__main__":
    convert()

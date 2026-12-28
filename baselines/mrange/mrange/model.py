"""M-RangeDetector: frozen causal proxy and four independently trained masks."""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    proxy: str = 'meta-llama/Llama-3.2-1B'
    attention_dim: int = 256
    global_tokens: int = 1
    band_width: int = 16
    dilation: int = 4
    random_ratio: float = 0.25
    alpha_f: float = 0.5
    alpha_aux: float = 0.125
    ablation: str = "none"
    num_classes: int = 2

    def __post_init__(self):
        if self.num_classes < 2:
            raise ValueError("At least two classes required")
        if self.attention_dim < 1 or self.global_tokens < 1 or self.band_width < 0 or self.dilation < 1 or not 0 < self.random_ratio <= 1:
            raise ValueError('Invalid attention or mask parameters')
        if self.ablation not in ("none", "all", "raw", "global", "band", "dilated", "random", "pseudo"):
            raise ValueError("Invalid ablation")
        if self.alpha_f < 0 or self.alpha_aux < 0:
            raise ValueError('Loss weights must be nonnegative')


def masks(valid, config, seeds=None):
    """Algorithm 1. True means attention is allowed; sample without replacement."""
    batch, length = valid.shape
    pos = torch.arange(length, device=valid.device)
    delta = (pos[:, None] - pos[None, :]).abs()
    g = pos < config.global_tokens
    global_mask = g[:, None] | g[None, :]
    band = delta <= config.band_width
    dilated = delta.remainder(config.dilation) == 0
    out = [x.expand(batch, -1, -1).clone() for x in (global_mask, band, dilated)]
    random = torch.zeros((batch, length, length), dtype=torch.bool, device=valid.device)
    # A separate generator per example makes evaluation independent of batch order.
    for b in range(batch):
        indices = valid[b].nonzero(as_tuple=True)[0]
        n = len(indices)
        if not n:
            raise ValueError('Empty token sequence')
        count = max(1, math.floor(config.random_ratio * n))
        generator = None
        if seeds is not None:
            generator = torch.Generator(device=valid.device).manual_seed(int(seeds[b]))
        scores = torch.rand((n, n), device=valid.device, generator=generator)
        chosen = scores.topk(count, dim=-1).indices
        random[b, indices[:, None], indices[chosen]] = True
    out.append(random)
    # No padding key may participate. Give padding queries one valid key so
    # softmax is defined; they are excluded from pooling.
    for mask in out:
        mask &= valid[:, None, :]
        for b in range(batch):
            first = valid[b].nonzero(as_tuple=True)[0][0]
            mask[b, ~valid[b], first] = True
    return out


def mean_pool(x, valid):
    weights = valid.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(1) / weights.sum(1).clamp_min(1)


class Branch(nn.Module):
    def __init__(self, hidden, dim):
        super().__init__()
        self.q = nn.Linear(hidden, dim)
        self.k = nn.Linear(hidden, dim)
        self.v = nn.Linear(hidden, dim)

    def forward(self, h, mask, valid):
        # Nonlinear transformations are specified, but activation is not.
        q, k, v = (torch.tanh(layer(h)) for layer in (self.q, self.k, self.v))
        result = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), attn_mask=mask.unsqueeze(1), dropout_p=0.0)
        return mean_pool(result.squeeze(1), valid)


class MRangeDetector(nn.Module):
    def __init__(self, proxy, config):
        super().__init__()
        self.config = config
        self.proxy = proxy
        self.proxy.requires_grad_(False)
        self.proxy.eval()
        hidden = proxy.config.hidden_size
        dim = config.attention_dim
        self.branches = nn.ModuleList(Branch(hidden, dim) for _ in range(4))
        names = ("global", "band", "dilated", "random")
        self.active = [i for i, name in enumerate(names) if config.ablation not in ("all", name)]
        self.classifier = nn.Linear((0 if config.ablation == "raw" else hidden) + len(self.active) * dim, config.num_classes)
        self.pseudo = nn.ModuleList(nn.Linear(dim, config.num_classes) for _ in range(4))

    def train(self, mode=True):
        super().train(mode)
        self.proxy.eval()
        return self

    def forward(self, input_ids, attention_mask, labels=None, seeds=None):
        valid = attention_mask.bool()
        with torch.no_grad():
            hidden = self.proxy(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        # Trainable components stay FP32; proxy can run in BF16.
        hidden = hidden.to(self.classifier.weight.dtype)
        all_masks = masks(valid, self.config, seeds) if self.active else []
        representations = [self.branches[i](hidden, all_masks[i], valid) for i in self.active]
        fused = ([] if self.config.ablation == "raw" else [mean_pool(hidden, valid)]) + representations
        logits = self.classifier(torch.cat(fused, dim=-1))
        output = {'logits': logits}
        if labels is not None:
            main = F.cross_entropy(logits, labels)
            aux = [F.cross_entropy(self.pseudo[i](rep), labels) for i, rep in zip(self.active, representations)]
            output['loss'] = main if self.config.ablation in ("all", "pseudo") else self.config.alpha_f * main + self.config.alpha_aux * sum(aux)
        return output

import math

import torch
from torch import nn


class ContextBlock(nn.Module):
    def __init__(self, d=22, heads=2, normalization="layer"):
        super().__init__()
        if normalization not in ("layer", "rms"):
            raise ValueError("Choose layer or rms normalization")
        norm = (
            nn.LayerNorm(d, elementwise_affine=False)
            if normalization == "layer"
            else nn.RMSNorm(d, eps=1e-5, elementwise_affine=False)
        )
        self.d = d
        self.heads = heads
        self.q_proj = nn.Linear(d, d * heads, bias=False)
        self.k_proj = nn.Linear(d, d * heads, bias=False)
        self.v_proj = nn.Linear(d, d * heads, bias=False)
        self.out_proj = nn.Linear(d * heads, d, bias=False)
        self.ffn = nn.Sequential(
            norm, nn.Linear(d, 2 * d, bias=False), nn.GELU(), nn.Linear(2 * d, d, bias=False)
        )

    def split(self, x):
        return x.unflatten(-1, (self.heads, self.d)).transpose(-2, -3)

    def weights(self, q, k):
        logits = self.split(self.q_proj(q)) @ self.split(self.k_proj(k)).transpose(-2, -1)
        prob = torch.softmax(torch.cat((logits, -logits), -1) / math.sqrt(self.d), dim=-1)
        pos, neg = prob.chunk(2, dim=-1)
        return pos - neg

    def read(self, weights, v):
        heads = weights @ self.split(self.v_proj(v))
        attended = self.out_proj(heads.transpose(-2, -3).flatten(-2))
        return attended + self.ffn(attended)

    def forward(self, q, k, v):
        return self.read(self.weights(q, k), v)

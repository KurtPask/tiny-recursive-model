from __future__ import annotations

from torch import nn


class Transformer1D(nn.Module):
    def __init__(self, *, dim: int, depth: int, heads: int = 8, mlp_mult: float = 4.0, dropout: float = 0.0, **kwargs):
        super().__init__()
        _ = kwargs
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_mult),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim, bias=False)

    def forward(self, x):
        return self.norm(self.encoder(x))

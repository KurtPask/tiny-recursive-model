from __future__ import annotations

import torch
from torch import nn


def exists(v):
    return v is not None


class TropicalAttention1D(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        heads: int = 8,
        dim_head: int | None = None,
        dropout: float = 0.0,
        q_dropout: float = 0.0,
        k_dropout: float = 0.0,
        v_dropout: float = 0.0,
        tropical_proj: bool = True,
        tropical_qkv_proj: bool = True,
        tropical_norm: str = "none",
        causal: bool = False,
    ):
        super().__init__()
        assert not causal, "Only causal=False is supported currently"
        assert tropical_norm in {"none", "max"}

        self.heads = heads
        self.dim_head = dim_head or (dim // heads)
        inner_dim = self.heads * self.dim_head

        self.tropical_qkv_proj = tropical_qkv_proj
        if tropical_qkv_proj:
            self.to_q = nn.Linear(dim, inner_dim, bias=False)
            self.to_k = nn.Linear(dim, inner_dim, bias=False)
            self.to_v = nn.Linear(dim, inner_dim, bias=False)
        else:
            assert inner_dim == dim, "dim must equal heads * dim_head if no qkv projection"
            self.to_q = self.to_k = self.to_v = nn.Identity()

        self.q_drop = nn.Dropout(q_dropout)
        self.k_drop = nn.Dropout(k_dropout)
        self.v_drop = nn.Dropout(v_dropout)
        self.out_drop = nn.Dropout(dropout)

        self.to_out = nn.Linear(inner_dim, dim, bias=False) if tropical_proj else nn.Identity()
        self.tropical_norm = tropical_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        inp_dtype = x.dtype

        q = self.q_drop(self.to_q(x))
        k = self.k_drop(self.to_k(x))
        v = self.v_drop(self.to_v(x))

        q = q.view(b, n, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(b, n, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, n, self.heads, self.dim_head).transpose(1, 2)

        qf, kf, vf = q.float(), k.float(), v.float()

        diff = qf.unsqueeze(3) - kf.unsqueeze(2)
        max_diff = diff.amax(dim=-1)
        min_diff = diff.amin(dim=-1)
        dist = max_diff - min_diff
        scores = -dist

        if self.tropical_norm == "max":
            scores = scores - scores.amax(dim=-1, keepdim=True)

        # max-plus style aggregation over keys
        mixed = (scores.unsqueeze(-1) + vf.unsqueeze(2)).amax(dim=3)

        out = mixed.transpose(1, 2).contiguous().view(b, n, self.heads * self.dim_head)
        out = self.to_out(out)
        out = self.out_drop(out)

        out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
        return out.to(inp_dtype)


class TropicalBlock(nn.Module):
    def __init__(self, dim: int, mlp_mult: float = 4.0, **attn_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, bias=False)
        self.attn = TropicalAttention1D(dim=dim, **attn_kwargs)
        self.norm2 = nn.LayerNorm(dim, bias=False)
        hidden = int(dim * mlp_mult)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(attn_kwargs.get("dropout", 0.0)),
            nn.Linear(hidden, dim),
            nn.Dropout(attn_kwargs.get("dropout", 0.0)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class TropicalTransformer1D(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        seq_len: int,
        depth: int,
        heads: int = 8,
        dim_head: int | None = None,
        dropout: float = 0.0,
        q_dropout: float = 0.0,
        k_dropout: float = 0.0,
        v_dropout: float = 0.0,
        tropical_proj: bool = True,
        tropical_qkv_proj: bool = True,
        tropical_norm: str = "none",
        mlp_mult: float = 4.0,
    ):
        super().__init__()
        _ = seq_len
        self.layers = nn.ModuleList([
            TropicalBlock(
                dim=dim,
                mlp_mult=mlp_mult,
                heads=heads,
                dim_head=dim_head,
                dropout=dropout,
                q_dropout=q_dropout,
                k_dropout=k_dropout,
                v_dropout=v_dropout,
                tropical_proj=tropical_proj,
                tropical_qkv_proj=tropical_qkv_proj,
                tropical_norm=tropical_norm,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)

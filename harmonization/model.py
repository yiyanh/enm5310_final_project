"""FiLM-conditioned U-Net velocity field v_theta(x, t, slice, [age, sex]).

Conditioning: sinusoidal embeddings of t and (normalized) age, learned
embeddings for slice position and sex, summed into one vector that produces a
per-channel scale and shift (FiLM) inside every residual block.
With conditional=False, age and sex are ignored (unconditional baseline), so
both models have the same architecture and parameter count apart from two
small embedding MLPs.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal(x: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    args = x.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, emb_dim, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, c_in // 4), c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2 = nn.GroupNorm(min(32, c_out // 4), c_out)
        self.film = nn.Linear(emb_dim, 2 * c_out)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.film(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(self.drop(F.silu(h)))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n = nn.GroupNorm(min(32, c // 4), c)
        self.a = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.n(x).flatten(2).transpose(1, 2)
        y, _ = self.a(y, y, y, need_weights=False)
        return x + y.transpose(1, 2).reshape(b, c, h, w)


class UNet(nn.Module):
    def __init__(self, n_slices: int, conditional: bool, ch=(64, 96, 128, 160), n_res=2,
                 attn_res=(16, 8), img_size=64, emb_dim=256, dropout=0.1,
                 age_mean=50.0, age_std=20.0):
        super().__init__()
        self.conditional = conditional
        self.age_mean, self.age_std = age_mean, age_std
        self.t_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.slice_emb = nn.Embedding(n_slices, emb_dim)
        if conditional:
            # Smooth, low-frequency age features (periods >= ~3 SD of age) so the
            # network interpolates between training ages instead of memorizing
            # each subject's exact age.
            self.register_buffer("age_freqs", torch.tensor([0.25, 0.5, 1.0, 2.0]))
            self.age_mlp = nn.Sequential(nn.Linear(1 + 2 * 4, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
            self.sex_emb = nn.Embedding(2, emb_dim)
        self.emb_dim = emb_dim

        self.inp = nn.Conv2d(1, ch[0], 3, padding=1)
        self.down, chans, res, c = nn.ModuleList(), [ch[0]], img_size, ch[0]
        for i, co in enumerate(ch):
            for _ in range(n_res):
                blk = nn.ModuleList([ResBlock(c, co, emb_dim, dropout)])
                if res in attn_res:
                    blk.append(Attn(co))
                self.down.append(blk); c = co; chans.append(c)
            if i < len(ch) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)])); chans.append(c); res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, emb_dim, dropout), Attn(c), ResBlock(c, c, emb_dim, dropout)])
        self.up = nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            for _ in range(n_res + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), co, emb_dim, dropout)])
                if res in attn_res:
                    blk.append(Attn(co))
                self.up.append(blk); c = co
            if i > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)])); res *= 2
        self.out = nn.Sequential(nn.GroupNorm(min(32, c // 4), c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def embed(self, t, z, age=None, sex=None):
        e = self.t_mlp(sinusoidal(t * 1000.0, self.emb_dim)) + self.slice_emb(z)
        if self.conditional:
            a = (age - self.age_mean) / self.age_std
            ang = a.float()[:, None] * self.age_freqs[None]
            feats = torch.cat([a.float()[:, None], torch.sin(ang), torch.cos(ang)], dim=-1)
            e = e + self.age_mlp(feats) + self.sex_emb(sex.long())
        return e

    def forward(self, x, t, z, age=None, sex=None):
        emb = self.embed(t, z, age, sex)
        h = self.inp(x); hs = [h]
        for blk in self.down:
            if isinstance(blk[0], ResBlock):
                h = blk[0](h, emb)
                for m in blk[1:]:
                    h = m(h)
            else:
                h = blk[0](h)
            hs.append(h)
        h = self.mid[0](h, emb); h = self.mid[1](h); h = self.mid[2](h, emb)
        for blk in self.up:
            if isinstance(blk[0], ResBlock):
                h = blk[0](torch.cat([h, hs.pop()], dim=1), emb)
                for m in blk[1:]:
                    h = m(h)
            else:
                h = blk[1](blk[0](h))
        return self.out(h)


class LocalNet(nn.Module):
    """Velocity field with a deliberately SMALL receptive field.

    Pairs from minibatch OT are different people, so (x1 - x0) is mostly
    anatomical mismatch plus a systematic site (contrast) difference. A network
    that only sees a small patch cannot predict the person-specific anatomy
    part, so it learns the patch-wise average, i.e. the contrast change, and
    cannot move ventricle walls by more than a few pixels. That is the
    inductive bias we want for harmonization: change contrast, keep anatomy.

    Receptive field = 1 + 2 * n_layers pixels (3x3 convs); the rest are 1x1.
    Same call signature and conditioning as UNet.
    """

    def __init__(self, n_slices: int, conditional: bool, n_layers: int = 3, width: int = 96,
                 n_pointwise: int = 3, emb_dim: int = 128, age_mean=50.0, age_std=20.0, **_):
        super().__init__()
        self.conditional = conditional
        self.age_mean, self.age_std = age_mean, age_std
        self.emb_dim = emb_dim
        self.t_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.slice_emb = nn.Embedding(n_slices, emb_dim)
        if conditional:
            self.register_buffer("age_freqs", torch.tensor([0.25, 0.5, 1.0, 2.0]))
            self.age_mlp = nn.Sequential(nn.Linear(9, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
            self.sex_emb = nn.Embedding(2, emb_dim)
        self.inp = nn.Conv2d(1, width, 3, padding=1)
        self.spatial = nn.ModuleList([nn.Conv2d(width, width, 3, padding=1) for _ in range(n_layers - 1)])
        self.point = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_pointwise)])
        n_blocks = len(self.spatial) + len(self.point)
        self.films = nn.ModuleList([nn.Linear(emb_dim, 2 * width) for _ in range(n_blocks)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, width) for _ in range(n_blocks)])
        self.out = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    embed = UNet.embed

    def forward(self, x, t, z, age=None, sex=None):
        emb = F.silu(self.embed(t, z, age, sex))
        h = self.inp(x)
        for i, conv in enumerate(list(self.spatial) + list(self.point)):
            s, b = self.films[i](emb)[:, :, None, None].chunk(2, dim=1)
            h = h + conv(F.silu(self.norms[i](h) * (1 + s) + b))
        return self.out(F.silu(h))

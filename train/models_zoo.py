"""
Multi-Paradigm PyTorch Model Zoo for Cordillera Blanca Downscaling (Colab Pro A100).

Architectures (all GroupNorm/LayerNorm — zero BatchNorm2d to avoid seasonal shift):
  1. AndesCrossAttnUNet : GFS Self-Attn -> WRF-to-GFS Cross-Attn -> ConvNeXt/ResSE U-Net
  2. AndesViTFNO        : Spectral Fourier Neural Operator (rfft2) + Global AdaLN ViT
  3. AndesConvGRU3D     : Bidirectional ConvGRU sequence model + multi-step aux supervision

Includes OfficialSkillLoss (exact Kaggle RMSE denominators + spatial gradient),
ModelEMA, and Same-Hour Mixup augmentation.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OFFICIAL_DENOMS_LIST = [25.360, 2.0652, 2.6776, 2.0876]


# ---------------------------------------------------------------------------
# Normalization, Grid Sampling & Time Harmonics (A100 bf16-safe)
# ---------------------------------------------------------------------------
def gn(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """GroupNorm with largest group count <= max_groups dividing channels."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


def _safe_grid_sample(
    feat: torch.Tensor,
    grid: torch.Tensor,
    mode: str = "bicubic",
) -> torch.Tensor:
    """Execute F.grid_sample in float32 for guaranteed bf16/amp stability."""
    b = feat.shape[0]
    g = grid.expand(b, -1, -1, -1)
    with torch.amp.autocast("cuda", enabled=False) if feat.is_cuda else _nullcontext():
        out = F.grid_sample(feat.float(), g.float(), mode=mode, align_corners=True)
    return out.to(feat.dtype)


@contextmanager
def _nullcontext():
    yield


def time_harmonics_vec(hours: torch.Tensor) -> torch.Tensor:
    """Compute (B, 6) sinusoidal harmonics for 24h, 12h, and 8h periods."""
    h = hours.float()
    angs = [2.0 * np.pi * h / p for p in (24.0, 12.0, 8.0)]
    cols: List[torch.Tensor] = []
    for a in angs:
        cols.append(torch.sin(a))
        cols.append(torch.cos(a))
    return torch.stack(cols, dim=1)  # (B, 6)


def time_harmonics_map(hours: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Expand (B, 6) harmonics to (B, 6, H, W)."""
    vec = time_harmonics_vec(hours)
    return vec[:, :, None, None].expand(hours.shape[0], 6, height, width)


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------
class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 8) -> None:
        super().__init__()
        hid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, hid),
            nn.GELU(),
            nn.Linear(hid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)[:, :, None, None]


class ResSEBlock(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.n1 = gn(cout)
        self.dp = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = gn(cout)
        self.se = SEBlock(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dp(F.gelu(self.n1(self.c1(x))))
        y = self.se(self.n2(self.c2(y)))
        return F.gelu(self.skip(x) + y)


class ConvNeXtBlock2d(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, padding=pad, groups=dim)
        self.norm = nn.GroupNorm(1, dim)  # Channel LayerNorm equivalent
        hid = int(dim * mlp_ratio)
        self.pw1 = nn.Conv2d(dim, hid, 1)
        self.pw2 = nn.Conv2d(hid, dim, 1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.dwconv(x))
        y = self.pw2(F.gelu(self.pw1(y)))
        return x + self.gamma * y


class PreNormTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm1(x)
        attn_out, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class GFSGlobalEncoder(nn.Module):
    """Encodes GFS (B, C_in, 17, 13) with ResSE + 2D pos emb + Self-Attention over 221 cells."""

    def __init__(self, in_ch: int, dim: int = 128, n_layers: int = 3, n_heads: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, dim, 3, padding=1, bias=False),
            gn(dim),
            nn.GELU(),
            ResSEBlock(dim, dim, dropout=0.05),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, dim, 17, 13) * 0.02)
        self.blocks = nn.ModuleList(
            [PreNormTransformerBlock(dim, n_heads=n_heads, mlp_ratio=2.0, dropout=0.05) for _ in range(n_layers)]
        )
        self.post = ResSEBlock(dim, dim, dropout=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.stem(x) + self.pos_emb
        b, c, h, w = f.shape
        tok = f.flatten(2).transpose(1, 2)  # (B, 221, C)
        for blk in self.blocks:
            tok = blk(tok)
        f2 = tok.transpose(1, 2).reshape(b, c, h, w)
        return self.post(f + f2)


class WRFToGFSCrossAttention(nn.Module):
    """Allows WRF spatial tokens to attend across all 221 GFS synoptic cells."""

    def __init__(self, wrf_dim: int, gfs_dim: int, n_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(wrf_dim)
        self.kv_norm = nn.LayerNorm(gfs_dim)
        self.cross = nn.MultiheadAttention(
            embed_dim=wrf_dim,
            num_heads=n_heads,
            kdim=gfs_dim,
            vdim=gfs_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(wrf_dim)
        self.ffn = nn.Sequential(
            nn.Linear(wrf_dim, wrf_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(wrf_dim * 2, wrf_dim),
        )

    def forward(self, wrf_feat: torch.Tensor, gfs_feat: torch.Tensor) -> torch.Tensor:
        b, cw, h, w = wrf_feat.shape
        q = self.q_norm(wrf_feat.flatten(2).transpose(1, 2))
        kv = self.kv_norm(gfs_feat.flatten(2).transpose(1, 2))
        attn_out, _ = self.cross(q, kv, kv, need_weights=False)
        tok = wrf_feat.flatten(2).transpose(1, 2) + attn_out
        tok = tok + self.ffn(self.ffn_norm(tok))
        return tok.transpose(1, 2).reshape(b, cw, h, w)


class DecoupledPhysicsHead(nn.Module):
    """Separate refinement heads for RH, T, and vector wind (U, V) + pixel calibration."""

    def __init__(self, in_ch: int, h_out: int = 70, w_out: int = 35) -> None:
        super().__init__()
        mid = max(in_ch // 2, 32)
        self.head_rh = nn.Sequential(ResSEBlock(in_ch, mid, dropout=0.0), nn.Conv2d(mid, 1, 1))
        self.head_t = nn.Sequential(ResSEBlock(in_ch, mid, dropout=0.0), nn.Conv2d(mid, 1, 1))
        self.head_uv = nn.Sequential(ResSEBlock(in_ch, in_ch, dropout=0.0), nn.Conv2d(in_ch, 2, 1))
        self.pixel_scale = nn.Parameter(torch.ones(1, 4, h_out, w_out))
        self.pixel_bias = nn.Parameter(torch.zeros(1, 4, h_out, w_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rh = self.head_rh(x)
        temp = self.head_t(x)
        uv = self.head_uv(x)
        out = torch.cat([rh, temp, uv], dim=1)
        out = out * self.pixel_scale + self.pixel_bias
        return out.permute(0, 2, 3, 1)  # (B, 70, 35, 4)


# ---------------------------------------------------------------------------
# Base Neural Wrapper (handles normalization buffers & anchor residual output)
# ---------------------------------------------------------------------------
class _BaseDownscaler(nn.Module):
    def __init__(
        self,
        grid_coords: np.ndarray,
        terrain_static: np.ndarray,
        norm_stats: Dict[str, np.ndarray],
    ) -> None:
        super().__init__()
        self.register_buffer("grid", torch.tensor(grid_coords, dtype=torch.float32))
        self.register_buffer("terrain", torch.tensor(terrain_static[None], dtype=torch.float32))
        for k in ("gfs_mean", "gfs_std", "wrf_mean", "wrf_std", "anc_mean", "anc_std", "resid_sd"):
            self.register_buffer(k, torch.tensor(norm_stats[k], dtype=torch.float32))

    def _normalize_inputs(
        self,
        x_gfs: torch.Tensor,
        x_wrf: torch.Tensor,
        anchor_4ch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xg = (x_gfs - self.gfs_mean) / self.gfs_std
        xw = (x_wrf - self.wrf_mean) / self.wrf_std
        xa_ch = anchor_4ch.permute(0, 3, 1, 2)
        xa = (xa_ch - self.anc_mean) / self.anc_std
        return xg, xw, xa


# ---------------------------------------------------------------------------
# Family 2: AndesCrossAttnUNet
# ---------------------------------------------------------------------------
class AndesCrossAttnUNet(_BaseDownscaler):
    def __init__(
        self,
        gfs_ch: int,
        wrf_ch: int,
        grid_coords: np.ndarray,
        terrain_static: np.ndarray,
        norm_stats: Dict[str, np.ndarray],
        dim: int = 96,
        gfs_dim: int = 128,
        pixel_emb_dim: int = 24,
    ) -> None:
        super().__init__(grid_coords, terrain_static, norm_stats)
        self.gfs_enc = GFSGlobalEncoder(gfs_ch + 6, dim=gfs_dim, n_layers=3, n_heads=4)
        self.pixel_emb = nn.Parameter(torch.zeros(1, pixel_emb_dim, 70, 35))
        nn.init.normal_(self.pixel_emb, std=0.02)

        n_topo = terrain_static.shape[0]
        # Fuse: upsampled gfs_dim + wrf_ch + anchor(4) + time(6) + topo + pixel_emb
        fuse_ch = gfs_dim + wrf_ch + 4 + 6 + n_topo + pixel_emb_dim
        self.stem = nn.Sequential(
            nn.Conv2d(fuse_ch, dim, 3, padding=1, bias=False),
            gn(dim),
            nn.GELU(),
        )
        # Level 1: 72x36
        self.e1 = nn.Sequential(ResSEBlock(dim, dim, 0.05), ConvNeXtBlock2d(dim))
        # Level 2: 36x18
        self.e2 = nn.Sequential(ResSEBlock(dim, dim * 2, 0.08), ConvNeXtBlock2d(dim * 2))
        self.cross2 = WRFToGFSCrossAttention(dim * 2, gfs_dim, n_heads=4, dropout=0.05)
        # Bottleneck: 18x9
        self.bot = nn.Sequential(
            ResSEBlock(dim * 2, dim * 2, 0.10),
            ConvNeXtBlock2d(dim * 2),
        )
        self.cross_bot = WRFToGFSCrossAttention(dim * 2, gfs_dim, n_heads=4, dropout=0.05)
        self.bot2 = ResSEBlock(dim * 2, dim * 2, 0.08)

        # Decoder
        self.d2 = nn.Sequential(ResSEBlock(dim * 4, dim * 2, 0.08), ConvNeXtBlock2d(dim * 2))
        self.d1 = nn.Sequential(ResSEBlock(dim * 3, dim, 0.05), ConvNeXtBlock2d(dim))
        self.head = DecoupledPhysicsHead(dim, h_out=70, w_out=35)

    def forward(
        self,
        x_gfs: torch.Tensor,
        x_wrf: torch.Tensor,
        anchor_4ch: torch.Tensor,
        hours: torch.Tensor,
    ) -> torch.Tensor:
        b = x_gfs.shape[0]
        xg, xw, xa = self._normalize_inputs(x_gfs, x_wrf, anchor_4ch)

        h_gfs = time_harmonics_map(hours, 17, 13).to(xg.dtype)
        gfs_feat = self.gfs_enc(torch.cat([xg, h_gfs], dim=1))  # (B, gfs_dim, 17, 13)
        gfs_up = _safe_grid_sample(gfs_feat, self.grid, mode="bicubic")  # (B, gfs_dim, 70, 35)

        h_wrf = time_harmonics_map(hours, 70, 35).to(xg.dtype)
        fused = torch.cat(
            [
                gfs_up,
                xw,
                xa,
                h_wrf,
                self.terrain.expand(b, -1, -1, -1).to(xg.dtype),
                self.pixel_emb.expand(b, -1, -1, -1).to(xg.dtype),
            ],
            dim=1,
        )
        # Pad 70x35 -> 72x36 (pad_left=0, pad_right=1, pad_top=1, pad_bottom=1)
        x0 = F.pad(self.stem(fused), (0, 1, 1, 1), mode="replicate")
        e1 = self.e1(x0)                                  # (B, dim, 72, 36)
        e2 = self.cross2(self.e2(F.avg_pool2d(e1, 2)), gfs_feat)  # (B, 2*dim, 36, 18)
        bot = self.bot2(self.cross_bot(self.bot(F.avg_pool2d(e2, 2)), gfs_feat))  # (B, 2*dim, 18, 9)

        u2 = F.interpolate(bot, scale_factor=2, mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, e1], dim=1))

        d1_crop = d1[:, :, 1:71, 0:35]
        delta = self.head(d1_crop)  # (B, 70, 35, 4)
        return anchor_4ch.float() + delta.float() * self.resid_sd.float()


# ---------------------------------------------------------------------------
# Family 3: AndesViTFNO (2D Spectral Fourier Conv + Global AdaLN Transformer)
# ---------------------------------------------------------------------------
class SpectralConv2d(nn.Module):
    """2D Fourier Neural Operator layer, casting to float32 for rfft2 bf16 safety."""

    def __init__(self, dim: int, modes_h: int = 16, modes_w: int = 10) -> None:
        super().__init__()
        self.dim = dim
        self.modes_h = modes_h
        self.modes_w = modes_w
        scale = 1.0 / max(dim, 1)
        # Store complex weights as real (..., 2) tensors for fp16 checkpoint portability
        self.w_pos = nn.Parameter(torch.randn(dim, dim, modes_h, modes_w, 2) * scale)
        self.w_neg = nn.Parameter(torch.randn(dim, dim, modes_h, modes_w, 2) * scale)
        self.bypass = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        orig_dtype = x.dtype
        with torch.amp.autocast("cuda", enabled=False) if x.is_cuda else _nullcontext():
            x_f = x.float()
            x_ft = torch.fft.rfft2(x_f, norm="ortho")  # (B, C, H, W//2+1) complex64
            out_ft = torch.zeros_like(x_ft)

            mh = min(self.modes_h, h // 2)
            mw = min(self.modes_w, w // 2 + 1)
            wp = torch.view_as_complex(self.w_pos[:, :, :mh, :mw, :].float().contiguous())
            wn = torch.view_as_complex(self.w_neg[:, :, :mh, :mw, :].float().contiguous())

            out_ft[:, :, :mh, :mw] = torch.einsum("bchw,cdhw->bdhw", x_ft[:, :, :mh, :mw], wp)
            out_ft[:, :, -mh:, :mw] = torch.einsum("bchw,cdhw->bdhw", x_ft[:, :, -mh:, :mw], wn)

            x_spec = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")

        return x_spec.to(orig_dtype) + self.bypass(x)


class AdaLNSpatialViTBlock(nn.Module):
    """Global Multi-Head Attention + FFN with Adaptive LayerNorm conditioned on hour + synoptic state."""

    def __init__(self, dim: int, cond_dim: int, n_heads: int = 6, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * dim),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, N_tok, D), cond: (B, cond_dim)
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(6, dim=-1)
        x1 = self.norm1(x) * (1.0 + scale1[:, None, :]) + shift1[:, None, :]
        attn_out, _ = self.attn(x1, x1, x1, need_weights=False)
        x = x + (1.0 + gate1[:, None, :]) * attn_out

        x2 = self.norm2(x) * (1.0 + scale2[:, None, :]) + shift2[:, None, :]
        x = x + (1.0 + gate2[:, None, :]) * self.ffn(x2)
        return x


class AndesViTFNO(_BaseDownscaler):
    def __init__(
        self,
        gfs_ch: int,
        wrf_ch: int,
        grid_coords: np.ndarray,
        terrain_static: np.ndarray,
        norm_stats: Dict[str, np.ndarray],
        dim: int = 192,
        n_blocks: int = 5,
        n_heads: int = 6,
        gfs_dim: int = 128,
        pixel_emb_dim: int = 24,
    ) -> None:
        super().__init__(grid_coords, terrain_static, norm_stats)
        self.gfs_enc = GFSGlobalEncoder(gfs_ch + 6, dim=gfs_dim, n_layers=3, n_heads=4)
        self.pixel_emb = nn.Parameter(torch.zeros(1, pixel_emb_dim, 70, 35))
        nn.init.normal_(self.pixel_emb, std=0.02)

        n_topo = terrain_static.shape[0]
        fuse_ch = gfs_dim + wrf_ch + 4 + 6 + n_topo + pixel_emb_dim
        hi_dim = max(dim // 2, 64)
        self.hi_stem = nn.Sequential(
            nn.Conv2d(fuse_ch, hi_dim, 3, padding=1, bias=False),
            gn(hi_dim),
            nn.GELU(),
            ResSEBlock(hi_dim, hi_dim, dropout=0.05),
        )
        # Patchify 72x36 -> 36x18 (648 tokens)
        self.patch_embed = nn.Conv2d(hi_dim, dim, kernel_size=2, stride=2)
        self.pos_36x18 = nn.Parameter(torch.randn(1, 36 * 18, dim) * 0.02)

        cond_dim = 128
        self.cond_mlp = nn.Sequential(
            nn.Linear(gfs_dim + 6, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.fno_blocks = nn.ModuleList([SpectralConv2d(dim, modes_h=16, modes_w=10) for _ in range(n_blocks)])
        self.fno_norms = nn.ModuleList([gn(dim) for _ in range(n_blocks)])
        self.vit_blocks = nn.ModuleList(
            [AdaLNSpatialViTBlock(dim, cond_dim=cond_dim, n_heads=n_heads, dropout=0.05) for _ in range(n_blocks)]
        )

        self.up_proj = nn.Conv2d(dim + hi_dim, hi_dim, 3, padding=1, bias=False)
        self.up_refine = nn.Sequential(
            gn(hi_dim),
            nn.GELU(),
            ResSEBlock(hi_dim, hi_dim, dropout=0.05),
            ConvNeXtBlock2d(hi_dim),
        )
        self.head = DecoupledPhysicsHead(hi_dim, h_out=70, w_out=35)

    def forward(
        self,
        x_gfs: torch.Tensor,
        x_wrf: torch.Tensor,
        anchor_4ch: torch.Tensor,
        hours: torch.Tensor,
    ) -> torch.Tensor:
        b = x_gfs.shape[0]
        xg, xw, xa = self._normalize_inputs(x_gfs, x_wrf, anchor_4ch)

        h_gfs = time_harmonics_map(hours, 17, 13).to(xg.dtype)
        gfs_feat = self.gfs_enc(torch.cat([xg, h_gfs], dim=1))
        gfs_up = _safe_grid_sample(gfs_feat, self.grid, mode="bicubic")

        # Global synoptic conditioning vector
        gfs_pool = gfs_feat.mean(dim=(2, 3))
        h_vec = time_harmonics_vec(hours).to(xg.dtype)
        cond = self.cond_mlp(torch.cat([gfs_pool, h_vec], dim=1))

        h_wrf = time_harmonics_map(hours, 70, 35).to(xg.dtype)
        fused = torch.cat(
            [
                gfs_up,
                xw,
                xa,
                h_wrf,
                self.terrain.expand(b, -1, -1, -1).to(xg.dtype),
                self.pixel_emb.expand(b, -1, -1, -1).to(xg.dtype),
            ],
            dim=1,
        )
        hi = self.hi_stem(F.pad(fused, (0, 1, 1, 1), mode="replicate"))  # (B, hi_dim, 72, 36)
        z = self.patch_embed(hi)  # (B, dim, 36, 18)

        for fno, fnorm, vit in zip(self.fno_blocks, self.fno_norms, self.vit_blocks):
            z = z + F.gelu(fnorm(fno(z)))
            tok = z.flatten(2).transpose(1, 2) + self.pos_36x18
            tok = vit(tok, cond)
            z = tok.transpose(1, 2).reshape(b, -1, 36, 18)

        z_up = F.interpolate(z, size=(72, 36), mode="bilinear", align_corners=False)
        out_hi = self.up_refine(self.up_proj(torch.cat([z_up, hi], dim=1)))
        delta = self.head(out_hi[:, :, 1:71, 0:35])
        return anchor_4ch.float() + delta.float() * self.resid_sd.float()


# ---------------------------------------------------------------------------
# Family 4: AndesConvGRU3D (Bidirectional Spatio-Temporal ConvGRU + Multi-Step Aux)
# ---------------------------------------------------------------------------
class ConvGRUCell2d(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int) -> None:
        super().__init__()
        self.gates = nn.Conv2d(in_ch + hid_ch, 2 * hid_ch, 3, padding=1)
        self.cand = nn.Conv2d(in_ch + hid_ch, hid_ch, 3, padding=1)

    def forward(self, x: torch.Tensor, h: Optional[torch.Tensor]) -> torch.Tensor:
        if h is None:
            h = torch.zeros(
                x.shape[0], self.cand.out_channels, x.shape[2], x.shape[3],
                dtype=x.dtype, device=x.device,
            )
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], dim=1))).chunk(2, dim=1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * n + z * h


class AndesConvGRU3D(_BaseDownscaler):
    def __init__(
        self,
        gfs_ch: int,
        wrf_ch: int,
        grid_coords: np.ndarray,
        terrain_static: np.ndarray,
        norm_stats: Dict[str, np.ndarray],
        sub_frame_indices: Sequence[int] = (5, 6, 7, 8, 9),
        sub_offsets: Sequence[int] = (-2, -1, 0, 1, 2),
        gru_dim: int = 96,
        dec_dim: int = 80,
        pixel_emb_dim: int = 20,
    ) -> None:
        super().__init__(grid_coords, terrain_static, norm_stats)
        self.sub_frame_indices = list(sub_frame_indices)  # expects 5 indices: [t-2, t-1, t, t+1, t+2]
        self.sub_offsets = list(sub_offsets)
        self.gru_dim = gru_dim

        # Full synoptic summary encoder (provides regional/24h context to every GRU step)
        self.ctx_enc = nn.Sequential(
            nn.Conv2d(gfs_ch, gru_dim, 3, padding=1, bias=False),
            gn(gru_dim),
            nn.GELU(),
            ResSEBlock(gru_dim, gru_dim, dropout=0.05),
        )
        # Per-step input: 4 GFS vars + 6 step-time harmonics + 1 relative offset scalar
        self.step_proj = nn.Sequential(
            nn.Conv2d(4 + 6 + 1, gru_dim // 2, 3, padding=1, bias=False),
            gn(gru_dim // 2),
            nn.GELU(),
        )
        self.fwd_gru = ConvGRUCell2d(gru_dim // 2, gru_dim)
        self.bwd_gru = ConvGRUCell2d(gru_dim // 2, gru_dim)
        self.step_merge = ResSEBlock(gru_dim * 2 + gru_dim, gru_dim, dropout=0.05)

        self.pixel_emb = nn.Parameter(torch.zeros(1, pixel_emb_dim, 70, 35))
        nn.init.normal_(self.pixel_emb, std=0.02)

        n_topo = terrain_static.shape[0]
        # Decoder takes target step upsampled GRU feat + temporal delta feats + wrf_ch + anchor + topo + emb
        dec_in = gru_dim * 2 + wrf_ch + 4 + 6 + n_topo + pixel_emb_dim
        self.dec_stem = nn.Sequential(
            nn.Conv2d(dec_in, dec_dim, 3, padding=1, bias=False),
            gn(dec_dim),
            nn.GELU(),
        )
        self.e1 = ResSEBlock(dec_dim, dec_dim, 0.05)
        self.e2 = ResSEBlock(dec_dim, dec_dim * 2, 0.08)
        self.d1 = ResSEBlock(dec_dim * 3, dec_dim, 0.05)
        self.head = DecoupledPhysicsHead(dec_dim, h_out=70, w_out=35)

    def _decode_step(
        self,
        feat_cur: torch.Tensor,
        feat_diff: torch.Tensor,
        xw: torch.Tensor,
        xa: torch.Tensor,
        h_step: torch.Tensor,
    ) -> torch.Tensor:
        b = feat_cur.shape[0]
        up_cur = _safe_grid_sample(feat_cur, self.grid, mode="bicubic")
        up_dif = _safe_grid_sample(feat_diff, self.grid, mode="bilinear")
        h_wrf = time_harmonics_map(h_step, 70, 35).to(feat_cur.dtype)
        fused = torch.cat(
            [
                up_cur,
                up_dif,
                xw,
                xa,
                h_wrf,
                self.terrain.expand(b, -1, -1, -1).to(feat_cur.dtype),
                self.pixel_emb.expand(b, -1, -1, -1).to(feat_cur.dtype),
            ],
            dim=1,
        )
        x0 = F.pad(self.dec_stem(fused), (0, 1, 1, 1), mode="replicate")
        e1 = self.e1(x0)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        u1 = F.interpolate(e2, scale_factor=2, mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, e1], dim=1))
        return self.head(d1[:, :, 1:71, 0:35])

    def forward(
        self,
        x_gfs: torch.Tensor,
        x_wrf: torch.Tensor,
        anchor_4ch: torch.Tensor,
        hours: torch.Tensor,
        return_aux: bool = False,
    ):
        xg, xw, xa = self._normalize_inputs(x_gfs, x_wrf, anchor_4ch)
        ctx = self.ctx_enc(xg)  # (B, gru_dim, 17, 13)

        step_inputs: List[torch.Tensor] = []
        step_hours: List[torch.Tensor] = []
        for idx, off in zip(self.sub_frame_indices, self.sub_offsets):
            frame = xg[:, idx * 4 : (idx + 1) * 4]
            h_s = (hours + off) % 24
            step_hours.append(h_s)
            h_map = time_harmonics_map(h_s, 17, 13).to(xg.dtype)
            off_map = torch.full(
                (xg.shape[0], 1, 17, 13), float(off) / 2.0, dtype=xg.dtype, device=xg.device
            )
            step_inputs.append(self.step_proj(torch.cat([frame, h_map, off_map], dim=1)))

        # Bidirectional ConvGRU pass over 5 steps [t-2, t-1, t, t+1, t+2]
        fwd_states: List[torch.Tensor] = []
        hf = None
        for s_in in step_inputs:
            hf = self.fwd_gru(s_in, hf)
            fwd_states.append(hf)

        bwd_states: List[torch.Tensor] = [None] * len(step_inputs)  # type: ignore
        hb = None
        for s_idx in range(len(step_inputs) - 1, -1, -1):
            hb = self.bwd_gru(step_inputs[s_idx], hb)
            bwd_states[s_idx] = hb

        merged = [
            self.step_merge(torch.cat([fwd_states[k], bwd_states[k], ctx], dim=1))
            for k in range(len(step_inputs))
        ]
        # Center step index 2 is t; 1 is t-1; 3 is t+1
        delta_t = self._decode_step(merged[2], merged[3] - merged[1], xw, xa, step_hours[2])
        pred_t = anchor_4ch.float() + delta_t.float() * self.resid_sd.float()

        if not return_aux:
            return pred_t

        delta_prev = self._decode_step(merged[1], merged[2] - merged[0], xw, xa, step_hours[1])
        delta_next = self._decode_step(merged[3], merged[4] - merged[2], xw, xa, step_hours[3])
        pred_prev = anchor_4ch.float() + delta_prev.float() * self.resid_sd.float()
        pred_next = anchor_4ch.float() + delta_next.float() * self.resid_sd.float()
        return pred_t, pred_prev, pred_next


# ---------------------------------------------------------------------------
# Loss, EMA & Same-Hour Mixup
# ---------------------------------------------------------------------------
class OfficialSkillLoss(nn.Module):
    """
    Directly optimizes Kaggle's Skill Score objective in float32:
      mean_v(sqrt(MSE_v + eps) / OFFICIAL_DENOM_v) + grad_weight * spatial_gradient_L1
    """

    def __init__(self, grad_weight: float = 0.04, eps: float = 1e-6) -> None:
        super().__init__()
        self.grad_weight = float(grad_weight)
        self.eps = float(eps)
        self.register_buffer("denoms", torch.tensor(OFFICIAL_DENOMS_LIST, dtype=torch.float32))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        y = target.float()
        mse = torch.mean((p - y) ** 2, dim=(0, 1, 2))
        rmse = torch.sqrt(mse + self.eps)
        skill_loss = torch.mean(rmse / self.denoms)
        if self.grad_weight <= 0.0:
            return skill_loss

        dy_p = p[:, 1:, :, :] - p[:, :-1, :, :]
        dy_y = y[:, 1:, :, :] - y[:, :-1, :, :]
        dx_p = p[:, :, 1:, :] - p[:, :, :-1, :]
        dx_y = y[:, :, 1:, :] - y[:, :, :-1, :]
        g_loss = (
            torch.mean(torch.abs(dy_p - dy_y) / self.denoms)
            + torch.mean(torch.abs(dx_p - dx_y) / self.denoms)
        ) * 0.5
        return skill_loss + self.grad_weight * g_loss


class ModelEMA:
    """Exponential Moving Average of model parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.994) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if not torch.is_floating_point(v):
                self.shadow[k].copy_(v)
            else:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @contextmanager
    def apply_to(self, model: nn.Module):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        try:
            yield
        finally:
            model.load_state_dict(backup, strict=True)


def same_hour_mixup_batch(
    x_gfs: torch.Tensor,
    x_wrf: torch.Tensor,
    anchor: torch.Tensor,
    hours: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convexly mixes pairs of samples sharing the EXACT same UTC hour (so solar angle
    and diurnal terrain physics remain 100% consistent).
    """
    if alpha <= 0.0:
        return x_gfs, x_wrf, anchor, y

    b = x_gfs.shape[0]
    perm = torch.arange(b, device=x_gfs.device)
    hours_cpu = hours.detach().cpu().numpy()
    by_hour: Dict[int, List[int]] = {}
    for idx, hr in enumerate(hours_cpu):
        by_hour.setdefault(int(hr), []).append(idx)

    for idxs in by_hour.values():
        if len(idxs) >= 2:
            shuffled = np.random.permutation(idxs)
            for orig, mate in zip(idxs, shuffled):
                perm[orig] = int(mate)

    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)  # keep primary sample dominant
    return (
        lam * x_gfs + (1.0 - lam) * x_gfs[perm],
        lam * x_wrf + (1.0 - lam) * x_wrf[perm],
        lam * anchor + (1.0 - lam) * anchor[perm],
        lam * y + (1.0 - lam) * y[perm],
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_neural_model(
    arch_name: str,
    config: Dict[str, Any],
    grid_coords: np.ndarray,
    terrain_static: np.ndarray,
    norm_stats: Dict[str, np.ndarray],
) -> nn.Module:
    gfs_ch = int(config["gfs_ch"])
    wrf_ch = int(config["wrf_ch"])
    if arch_name == "cross_attn_unet":
        return AndesCrossAttnUNet(
            gfs_ch=gfs_ch,
            wrf_ch=wrf_ch,
            grid_coords=grid_coords,
            terrain_static=terrain_static,
            norm_stats=norm_stats,
            dim=int(config.get("dim", 96)),
            gfs_dim=int(config.get("gfs_dim", 128)),
            pixel_emb_dim=int(config.get("pixel_emb_dim", 24)),
        )
    if arch_name == "vit_fno":
        return AndesViTFNO(
            gfs_ch=gfs_ch,
            wrf_ch=wrf_ch,
            grid_coords=grid_coords,
            terrain_static=terrain_static,
            norm_stats=norm_stats,
            dim=int(config.get("dim", 192)),
            n_blocks=int(config.get("n_blocks", 5)),
            n_heads=int(config.get("n_heads", 6)),
            gfs_dim=int(config.get("gfs_dim", 128)),
            pixel_emb_dim=int(config.get("pixel_emb_dim", 24)),
        )
    if arch_name == "convgru3d":
        return AndesConvGRU3D(
            gfs_ch=gfs_ch,
            wrf_ch=wrf_ch,
            grid_coords=grid_coords,
            terrain_static=terrain_static,
            norm_stats=norm_stats,
            sub_frame_indices=config.get("sub_frame_indices", (5, 6, 7, 8, 9)),
            sub_offsets=config.get("sub_offsets", (-2, -1, 0, 1, 2)),
            gru_dim=int(config.get("gru_dim", 96)),
            dec_dim=int(config.get("dec_dim", 80)),
            pixel_emb_dim=int(config.get("pixel_emb_dim", 20)),
        )
    raise ValueError(f"Unknown neural architecture: {arch_name}")

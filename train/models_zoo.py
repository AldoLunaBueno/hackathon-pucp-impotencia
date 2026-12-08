"""
V2 Dual-Expert Physics-Informed PyTorch Model Zoo (Colab Pro A100 bf16-safe).

Separates Thermodynamic (RH, T) and Orographic Wind (U, V) experts across
3 complementary, compact architectural families (all GroupNorm/LayerNorm):
  - Family A (`convgru_unet`)    : Bidirectional Spatial-Temporal ConvGRU2d +
                                   WRF->GFS Cross-Attention + 3-scale ResCBAM/AFNO U-Net
                                   + multi-step [t-1, t+1] auxiliary supervision
  - Family B (`fullres_dilated`) : Conv1D+Attn temporal encoder -> native 70x35
                                   zero-pooling dilated ResCBAM + grouped AFNO
  - Family C (`convnext_vit`)    : ConvNeXt 7x7 high-res + 36x18 Global AdaLN ViT
                                   conditioned on UTC spin-up & Coast-Amazon contrast

All wind experts include a learnable per-hour WRF spin-up gate initialized at 0.25
for 00 UTC (daily WRF cold-start reset to GFS IC).
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OFFICIAL_DENOMS_DICT = {"RH": 25.360, "T": 2.0652, "U": 2.6776, "V": 2.0876}


# ---------------------------------------------------------------------------
# Helpers & Safe AMP Operations
# ---------------------------------------------------------------------------
def gn(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


@contextmanager
def _nullcontext():
    yield


def _safe_grid_sample(feat: torch.Tensor, grid: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    b = feat.shape[0]
    g = grid.expand(b, -1, -1, -1)
    ctx = torch.amp.autocast("cuda", enabled=False) if feat.is_cuda else _nullcontext()
    with ctx:
        out = F.grid_sample(feat.float(), g.float(), mode=mode, align_corners=True)
    return out.to(feat.dtype)


def time_harmonics_vec(hours: torch.Tensor) -> torch.Tensor:
    """Return (B, 8): 24h/12h/8h sin/cos + is_00utc + exp(-hour/3)."""
    h = hours.float()
    cols = []
    for period in (24.0, 12.0, 8.0):
        ang = (2.0 * math.pi / period) * h
        cols.append(torch.sin(ang))
        cols.append(torch.cos(ang))
    cols.append((h < 0.5).float())
    cols.append(torch.exp(-h / 3.0))
    return torch.stack(cols, dim=1)  # (B, 8)


def time_harmonics_map(hours: torch.Tensor, height: int, width: int) -> torch.Tensor:
    vec = time_harmonics_vec(hours)
    return vec[:, :, None, None].expand(hours.shape[0], 8, height, width)


def dewpoint_magnus_torch(temp_k: torch.Tensor, rh_pct: torch.Tensor) -> torch.Tensor:
    """Differentiable Magnus-Tetens dew point in Kelvin for physics loss."""
    t_c = temp_k - 273.15
    rh = torch.clamp(rh_pct, 1.0, 100.0)
    alpha = torch.log(rh / 100.0) + (17.625 * t_c) / (243.04 + t_c + 1e-5)
    td_c = (243.04 * alpha) / (17.625 - alpha + 1e-5)
    return td_c + 273.15


# ---------------------------------------------------------------------------
# Core Building Blocks
# ---------------------------------------------------------------------------
class CBAM(nn.Module):
    """Lightweight Channel + Spatial Attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hid = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hid, bias=False),
            nn.GELU(),
            nn.Linear(hid, channels, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=5, padding=2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_p = x.mean(dim=(2, 3))
        max_p = x.amax(dim=(2, 3))
        ch_att = torch.sigmoid(self.mlp(avg_p) + self.mlp(max_p))[:, :, None, None]
        x = x * ch_att
        sp = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(sp))


class ResCBAMBlock(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0, dilation: int = 1) -> None:
        super().__init__()
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False)
        self.n1 = gn(cout)
        self.dp = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = gn(cout)
        self.cbam = CBAM(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dp(F.gelu(self.n1(self.c1(x))))
        h = self.cbam(self.n2(self.c2(h)))
        return F.gelu(self.skip(x) + h)


class MultiScaleWindBlock(nn.Module):
    """Dual-branch dilated block (d=1 & d=2) for valley channeling and ridge wakes."""

    def __init__(self, cin: int, cout: int, dropout: float = 0.0) -> None:
        super().__init__()
        half = cout // 2
        rem = cout - half
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)
        self.b1 = nn.Conv2d(cin, half, 3, padding=1, dilation=1, bias=False)
        self.b2 = nn.Conv2d(cin, rem, 3, padding=2, dilation=2, bias=False)
        self.n1 = gn(cout)
        self.dp = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = gn(cout)
        self.cbam = CBAM(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b1(x), self.b2(x)], dim=1)
        h = self.dp(F.gelu(self.n1(h)))
        h = self.cbam(self.n2(self.c2(h)))
        return F.gelu(self.skip(x) + h)


class ConvNeXtBlock2d(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        hid = int(dim * mlp_ratio)
        self.pw1 = nn.Conv2d(dim, hid, 1)
        self.pw2 = nn.Conv2d(hid, dim, 1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))
        return x + self.gamma * y


class SelfAttention2d(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = gn(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.proj = nn.Sequential(nn.Linear(channels, channels), nn.GELU(), nn.Linear(channels, channels))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tok = self.norm(x).flatten(2).transpose(1, 2)
        out, _ = self.attn(tok, tok, tok, need_weights=False)
        tok = tok + out
        tok = tok + 0.5 * self.proj(tok)
        return x + self.gamma * tok.transpose(1, 2).reshape(b, c, h, w)


class SpectralMix2d(nn.Module):
    """
    Compact block-diagonal 2D AFNO spectral mixing (~50-120K params vs 118M ungrouped).
    Runs FFT strictly in float32 for full bf16/fp16 safety.
    """

    def __init__(self, channels: int, modes_h: int = 6, modes_w: int = 4, groups: int = 8) -> None:
        super().__init__()
        g = groups
        while g > 1 and (channels % g != 0):
            g -= 1
        self.groups = g
        self.group_ch = channels // g
        self.modes_h = modes_h
        self.modes_w = modes_w
        scale = 1.0 / math.sqrt(self.group_ch)
        shape = (g, self.group_ch, self.group_ch, modes_h, modes_w)
        self.w_rp = nn.Parameter(scale * torch.randn(*shape))
        self.w_ip = nn.Parameter(scale * torch.randn(*shape))
        self.w_rn = nn.Parameter(scale * torch.randn(*shape))
        self.w_in = nn.Parameter(scale * torch.randn(*shape))
        self.norm = gn(channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _cmul(x_ft: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
        xr, xi = x_ft.real, x_ft.imag
        or_ = torch.einsum("bgihw,giohw->bgohw", xr, wr) - torch.einsum("bgihw,giohw->bgohw", xi, wi)
        oi_ = torch.einsum("bgihw,giohw->bgohw", xr, wi) + torch.einsum("bgihw,giohw->bgohw", xi, wr)
        return torch.complex(or_, oi_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        b, c, h, w = x.shape
        ctx = torch.amp.autocast("cuda", enabled=False) if x.is_cuda else _nullcontext()
        with ctx:
            xf = x.float().view(b, self.groups, self.group_ch, h, w)
            x_ft = torch.fft.rfft2(xf, norm="ortho")
            mh = min(self.modes_h, h // 2)
            mw = min(self.modes_w, w // 2 + 1)
            out_ft = torch.zeros_like(x_ft)
            out_ft[:, :, :, :mh, :mw] = self._cmul(
                x_ft[:, :, :, :mh, :mw], self.w_rp[:, :, :, :mh, :mw], self.w_ip[:, :, :, :mh, :mw]
            )
            out_ft[:, :, :, -mh:, :mw] = self._cmul(
                x_ft[:, :, :, -mh:, :mw], self.w_rn[:, :, :, :mh, :mw], self.w_in[:, :, :, :mh, :mw]
            )
            out = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho").reshape(b, c, h, w)
        return x + self.gamma * F.gelu(self.norm(out.to(orig_dtype)))


class WRFToGFSCrossAttention(nn.Module):
    """WRF mid-resolution queries attend directly to all 221 GFS synoptic tokens."""

    def __init__(self, wrf_dim: int, gfs_dim: int, num_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(wrf_dim)
        self.kv_norm = nn.LayerNorm(gfs_dim)
        self.cross = nn.MultiheadAttention(
            embed_dim=wrf_dim,
            num_heads=num_heads,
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
        self.gamma = nn.Parameter(torch.full((1,), 0.25))

    def forward(self, wrf_feat: torch.Tensor, gfs_feat: torch.Tensor) -> torch.Tensor:
        b, cw, h, w = wrf_feat.shape
        wrf_tok = wrf_feat.flatten(2).transpose(1, 2)
        kv = self.kv_norm(gfs_feat.flatten(2).transpose(1, 2))
        attn_out, _ = self.cross(self.q_norm(wrf_tok), kv, kv, need_weights=False)
        tok = wrf_tok + self.gamma * attn_out
        tok = tok + self.gamma * self.ffn(self.ffn_norm(tok))
        return tok.transpose(1, 2).reshape(b, cw, h, w)


class HourSpinupGate(nn.Module):
    """
    Learnable per-UTC-hour residual scale gate (24, out_ch).
    For wind experts, initialized at 0.25 at 00 UTC (WRF cold-start reset to GFS IC)
    and 1.0 elsewhere, letting backprop refine exact spin-up scaling per hour.
    """

    def __init__(self, out_ch: int = 2, init_00_scale: float = 1.0) -> None:
        super().__init__()
        init_vals = torch.ones(24, out_ch, dtype=torch.float32)
        init_vals[0, :] = float(init_00_scale)
        self.gate = nn.Parameter(init_vals)

    def forward(self, out_bhwc: torch.Tensor, hours: torch.Tensor) -> torch.Tensor:
        h_idx = torch.clamp(hours.long(), 0, 23)
        g = F.softplus(self.gate[h_idx] * 2.0) / F.softplus(torch.tensor(2.0, device=out_bhwc.device))
        return out_bhwc * g[:, None, None, :].to(out_bhwc.dtype)


# ---------------------------------------------------------------------------
# Coarse Encoders (Bidirectional ConvGRU2d vs Conv1D+Attn)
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


class BidirectionalConvGRUEncoder(nn.Module):
    """
    Processes 11-step GFS sequence (B, T, 17, 13, 4) with a Bidirectional Spatial
    ConvGRU2d, fused with 32 derived synoptic GFS channels + 8 time channels.
    Returns (center_feat, prev_feat, next_feat) each of shape (B, out_ch, 17, 13).
    """

    def __init__(
        self,
        out_ch: int,
        derived_ch: int = 32,
        center_index: int = 5,
        gru_ch: int = 40,
        wind_mode: bool = False,
    ) -> None:
        super().__init__()
        self.center_index = center_index
        self.step_stem = nn.Sequential(
            nn.Conv2d(4, gru_ch // 2, 3, padding=1, bias=False),
            gn(gru_ch // 2),
            nn.GELU(),
        )
        self.fwd_gru = ConvGRUCell2d(gru_ch // 2, gru_ch)
        self.bwd_gru = ConvGRUCell2d(gru_ch // 2, gru_ch)

        fused_in = gru_ch * 2 + derived_ch + 8
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_in, out_ch, 3, padding=1, bias=False),
            gn(out_ch),
            nn.GELU(),
        )
        if wind_mode:
            self.spatial = nn.Sequential(
                MultiScaleWindBlock(out_ch, out_ch),
                SelfAttention2d(out_ch, num_heads=4),
            )
        else:
            self.spatial = nn.Sequential(
                ResCBAMBlock(out_ch, out_ch),
                SelfAttention2d(out_ch, num_heads=4),
            )

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_der_norm: torch.Tensor,
        hours: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, h, w, _ = x_seq_norm.shape
        step_feats = [self.step_stem(x_seq_norm[:, k].permute(0, 3, 1, 2)) for k in range(t)]

        fwd_h: List[torch.Tensor] = []
        hf = None
        for sf in step_feats:
            hf = self.fwd_gru(sf, hf)
            fwd_h.append(hf)

        bwd_h: List[torch.Tensor] = [None] * t  # type: ignore
        hb = None
        for k in range(t - 1, -1, -1):
            hb = self.bwd_gru(step_feats[k], hb)
            bwd_h[k] = hb

        t_map = time_harmonics_map(hours, h, w).to(x_seq_norm.dtype)
        c_idx = min(self.center_index, t - 1)
        p_idx = max(c_idx - 1, 0)
        n_idx = min(c_idx + 1, t - 1)

        def _merge(k_idx: int) -> torch.Tensor:
            cat = torch.cat([fwd_h[k_idx], bwd_h[k_idx], x_der_norm, t_map], dim=1)
            return self.spatial(self.fuse(cat))

        return _merge(c_idx), _merge(p_idx), _merge(n_idx)


class TemporalConv1DEncoder(nn.Module):
    """Per-cell Temporal Conv1D + Attention Pooling + 2D spatial mixing on 17x13."""

    def __init__(
        self,
        out_ch: int,
        derived_ch: int = 32,
        center_index: int = 5,
        wind_mode: bool = False,
    ) -> None:
        super().__init__()
        self.center_index = center_index
        self.temp_conv = nn.Sequential(
            nn.Conv1d(4, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(24, 24, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.temp_attn = nn.Conv1d(24, 1, kernel_size=1)
        self.stem = nn.Sequential(
            nn.Conv2d(48 + derived_ch + 8, out_ch, 3, padding=1, bias=False),
            gn(out_ch),
            nn.GELU(),
        )
        if wind_mode:
            self.blocks = nn.Sequential(
                MultiScaleWindBlock(out_ch, out_ch),
                ResCBAMBlock(out_ch, out_ch, dilation=2),
            )
        else:
            self.blocks = nn.Sequential(
                ResCBAMBlock(out_ch, out_ch),
                ResCBAMBlock(out_ch, out_ch),
            )

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_der_norm: torch.Tensor,
        hours: torch.Tensor,
    ) -> torch.Tensor:
        b, t, h, w, c = x_seq_norm.shape
        seq_1d = x_seq_norm.permute(0, 2, 3, 4, 1).reshape(b * h * w, c, t)
        tf = self.temp_conv(seq_1d)
        wts = torch.softmax(self.temp_attn(tf), dim=-1)
        pooled = (tf * wts).sum(dim=-1)
        center = tf[:, :, min(self.center_index, t - 1)]
        temp_2d = torch.cat([pooled, center], dim=-1).reshape(b, h, w, 48).permute(0, 3, 1, 2)
        t_map = time_harmonics_map(hours, h, w).to(x_seq_norm.dtype)
        return self.blocks(self.stem(torch.cat([temp_2d, x_der_norm, t_map], dim=1)))


# ---------------------------------------------------------------------------
# Family A: ConvGRUCrossExpertNet (Bidirectional ConvGRU + CrossAttn + 3-Scale UNet)
# ---------------------------------------------------------------------------
class ConvGRUCrossExpertNet(nn.Module):
    def __init__(
        self,
        expert_type: str,
        grid_coords: np.ndarray,
        terrain_static: np.ndarray,
        base_ch: int = 48,
        static_emb_ch: int = 12,
        center_index: int = 5,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.expert_type = expert_type
        is_wind = expert_type == "wind"
        self.register_buffer("grid", torch.tensor(grid_coords, dtype=torch.float32))
        self.register_buffer("terrain", torch.tensor(terrain_static[None], dtype=torch.float32))
        self.static_emb = nn.Parameter(torch.zeros(1, static_emb_ch, 70, 35))
        nn.init.normal_(self.static_emb, std=0.02)

        self.coarse = BidirectionalConvGRUEncoder(
            out_ch=base_ch, derived_ch=32, center_index=center_index, gru_ch=40, wind_mode=is_wind
        )
        # Fused high-res: base_ch + dyn_wrf(16) + terrain(22) + time(8) + static_emb
        fused_ch = base_ch + 16 + terrain_static.shape[0] + 8 + static_emb_ch
        c = base_ch
        Block = MultiScaleWindBlock if is_wind else ResCBAMBlock

        self.e1 = Block(fused_ch, c, dropout=dropout * 0.5)
        self.e2 = Block(c, 2 * c, dropout=dropout)
        self.cross2 = WRFToGFSCrossAttention(2 * c, base_ch, num_heads=4, dropout=dropout * 0.5)
        self.e3 = Block(2 * c, 3 * c, dropout=dropout)
        self.e3_spec = SpectralMix2d(3 * c, modes_h=6, modes_w=4, groups=8) if is_wind else nn.Identity()

        self.bot1 = ResCBAMBlock(3 * c, 4 * c, dropout=dropout)
        self.bot_spec = SpectralMix2d(4 * c, modes_h=4, modes_w=3, groups=8) if is_wind else nn.Identity()
        self.bot_attn = SelfAttention2d(4 * c, num_heads=4)
        self.bot2 = ResCBAMBlock(4 * c, 3 * c, dropout=dropout)

        self.d3 = Block(6 * c, 2 * c, dropout=dropout)
        self.d2 = Block(4 * c, c, dropout=dropout * 0.5)
        self.d1 = ResCBAMBlock(2 * c, c, dropout=0.0)

        self.head_main = nn.Sequential(nn.Conv2d(c, c // 2, 3, padding=1), nn.GELU(), nn.Conv2d(c // 2, 2, 1))
        self.head_td_aux = nn.Conv2d(c, 1, 1) if not is_wind else None
        self.hour_gate = HourSpinupGate(out_ch=2, init_00_scale=0.25 if is_wind else 1.0)

    def _decode(
        self,
        coarse_feat: torch.Tensor,
        x_wrf_dyn: torch.Tensor,
        hours: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b = coarse_feat.shape[0]
        coarse_up = _safe_grid_sample(coarse_feat, self.grid, mode="bilinear")
        t_hr = time_harmonics_map(hours, 70, 35).to(coarse_feat.dtype)
        fused = torch.cat(
            [
                coarse_up,
                x_wrf_dyn.to(coarse_feat.dtype),
                self.terrain.expand(b, -1, -1, -1).to(coarse_feat.dtype),
                t_hr,
                self.static_emb.expand(b, -1, -1, -1).to(coarse_feat.dtype),
            ],
            dim=1,
        )
        # Pad 70x35 -> 72x40 (divisible by 8 -> 9x5)
        x = F.pad(fused, (2, 3, 1, 1), mode="replicate")
        e1 = self.e1(x)
        e2 = self.cross2(self.e2(F.avg_pool2d(e1, 2)), coarse_feat)
        e3 = self.e3_spec(self.e3(F.avg_pool2d(e2, 2)))
        b0 = self.bot2(self.bot_attn(self.bot_spec(self.bot1(F.avg_pool2d(e3, 2)))))

        u3 = F.interpolate(b0, size=(18, 10), mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=(36, 20), mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=(72, 40), mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, e1], dim=1))

        cropped = d1[:, :, 1:71, 2:37]
        main_out = self.head_main(cropped).permute(0, 2, 3, 1)
        main_out = self.hour_gate(main_out, hours)
        td_aux = self.head_td_aux(cropped)[:, 0] if self.head_td_aux is not None else None
        return main_out, td_aux

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_der_norm: torch.Tensor,
        x_wrf_dyn: torch.Tensor,
        hours: torch.Tensor,
        return_aux: bool = False,
    ):
        f_c, f_p, f_n = self.coarse(x_seq_norm, x_der_norm, hours)
        main_c, td_c = self._decode(f_c, x_wrf_dyn, hours)
        if not return_aux:
            return (main_c, td_c) if self.expert_type == "thermo" else main_c
        main_p, _ = self._decode(f_p, x_wrf_dyn, (hours - 1) % 24)
        main_n, _ = self._decode(f_n, x_wrf_dyn, (hours + 1) % 24)
        if self.expert_type == "thermo":
            return main_c, td_c, main_p, main_n
        return main_c, main_p, main_n


# ---------------------------------------------------------------------------
# Family B: FullResDilatedExpertNet (Native 70x35 Zero-Pooling + Grouped AFNO)
# ---------------------------------------------------------------------------
class FullResDilatedExpertNet(nn.Module):
    def __init__(
        self,
        expert_type: str,
        grid_coords: np.ndarray,
        terrain_static: np.ndarray,
        base_ch: int = 64,
        static_emb_ch: int = 12,
        center_index: int = 5,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.expert_type = expert_type
        is_wind = expert_type == "wind"
        self.register_buffer("grid", torch.tensor(grid_coords, dtype=torch.float32))
        self.register_buffer("terrain", torch.tensor(terrain_static[None], dtype=torch.float32))
        self.static_emb = nn.Parameter(torch.zeros(1, static_emb_ch, 70, 35))
        nn.init.normal_(self.static_emb, std=0.02)

        self.coarse = TemporalConv1DEncoder(
            out_ch=base_ch, derived_ch=32, center_index=center_index, wind_mode=is_wind
        )
        fused_ch = base_ch + 16 + terrain_static.shape[0] + 8 + static_emb_ch
        c = base_ch
        self.proj = nn.Sequential(nn.Conv2d(fused_ch, c, 3, padding=1, bias=False), gn(c), nn.GELU())
        self.stage1 = nn.Sequential(
            ResCBAMBlock(c, c, dropout=dropout * 0.5, dilation=1),
            ResCBAMBlock(c, c, dropout=dropout, dilation=2),
            ResCBAMBlock(c, c, dropout=dropout, dilation=4),
        )
        self.spectral = SpectralMix2d(c, modes_h=8, modes_w=5, groups=8) if is_wind else nn.Identity()
        self.stage2 = nn.Sequential(
            ResCBAMBlock(c, c, dropout=dropout, dilation=8),
            ResCBAMBlock(c, c, dropout=dropout, dilation=4),
            ResCBAMBlock(c, c, dropout=dropout * 0.5, dilation=2),
            ResCBAMBlock(c, c, dropout=0.0, dilation=1),
        )
        self.head_main = nn.Sequential(nn.Conv2d(c, c // 2, 3, padding=1), nn.GELU(), nn.Conv2d(c // 2, 2, 1))
        self.head_td_aux = nn.Conv2d(c, 1, 1) if not is_wind else None
        self.hour_gate = HourSpinupGate(out_ch=2, init_00_scale=0.25 if is_wind else 1.0)

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_der_norm: torch.Tensor,
        x_wrf_dyn: torch.Tensor,
        hours: torch.Tensor,
        return_aux: bool = False,
    ):
        b = x_seq_norm.shape[0]
        coarse_feat = self.coarse(x_seq_norm, x_der_norm, hours)
        coarse_up = _safe_grid_sample(coarse_feat, self.grid, mode="bilinear")
        t_hr = time_harmonics_map(hours, 70, 35).to(coarse_feat.dtype)
        fused = torch.cat(
            [
                coarse_up,
                x_wrf_dyn.to(coarse_feat.dtype),
                self.terrain.expand(b, -1, -1, -1).to(coarse_feat.dtype),
                t_hr,
                self.static_emb.expand(b, -1, -1, -1).to(coarse_feat.dtype),
            ],
            dim=1,
        )
        h0 = self.proj(fused)
        h = h0 + self.stage2(self.spectral(self.stage1(h0)))
        main_out = self.hour_gate(self.head_main(h).permute(0, 2, 3, 1), hours)
        if self.expert_type == "thermo":
            return main_out, self.head_td_aux(h)[:, 0]  # type: ignore
        return main_out


# ---------------------------------------------------------------------------
# Family C: ConvNeXtAdaLNExpertNet (ConvNeXt 7x7 + Compact Global AdaLN ViT)
# ---------------------------------------------------------------------------
class AdaLNSpatialViTBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int, num_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)
        x1 = self.norm1(x) * (1.0 + sc1[:, None, :]) + s1[:, None, :]
        ao, _ = self.attn(x1, x1, x1, need_weights=False)
        x = x + (1.0 + g1[:, None, :]) * ao
        x2 = self.norm2(x) * (1.0 + sc2[:, None, :]) + s2[:, None, :]
        return x + (1.0 + g2[:, None, :]) * self.ffn(x2)


class ConvNeXtAdaLNExpertNet(nn.Module):
    def __init__(
        self,
        expert_type: str,
        grid_coords: np.ndarray,
        terrain_static: np.ndarray,
        dim: int = 128,
        n_blocks: int = 3,
        num_heads: int = 4,
        static_emb_ch: int = 12,
        center_index: int = 5,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.expert_type = expert_type
        is_wind = expert_type == "wind"
        self.register_buffer("grid", torch.tensor(grid_coords, dtype=torch.float32))
        self.register_buffer("terrain", torch.tensor(terrain_static[None], dtype=torch.float32))
        self.static_emb = nn.Parameter(torch.zeros(1, static_emb_ch, 70, 35))
        nn.init.normal_(self.static_emb, std=0.02)

        coarse_ch = max(dim // 2, 64)
        self.coarse = TemporalConv1DEncoder(
            out_ch=coarse_ch, derived_ch=32, center_index=center_index, wind_mode=is_wind
        )
        fused_ch = coarse_ch + 16 + terrain_static.shape[0] + 8 + static_emb_ch
        hi_dim = coarse_ch
        self.hi_stem = nn.Sequential(
            nn.Conv2d(fused_ch, hi_dim, 3, padding=1, bias=False),
            gn(hi_dim),
            nn.GELU(),
            ConvNeXtBlock2d(hi_dim, kernel_size=7),
        )
        # 72x36 -> 36x18 (648 tokens)
        self.patch_embed = nn.Conv2d(hi_dim, dim, kernel_size=2, stride=2)
        self.pos_36x18 = nn.Parameter(torch.randn(1, 36 * 18, dim) * 0.02)

        cond_dim = 96
        self.cond_mlp = nn.Sequential(
            nn.Linear(coarse_ch + 8, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.vit_blocks = nn.ModuleList(
            [AdaLNSpatialViTBlock(dim, cond_dim, num_heads=num_heads, dropout=dropout * 0.5) for _ in range(n_blocks)]
        )
        self.spec = SpectralMix2d(dim, modes_h=6, modes_w=4, groups=8) if is_wind else nn.Identity()

        self.up_fuse = nn.Sequential(
            nn.Conv2d(dim + hi_dim, hi_dim, 3, padding=1, bias=False),
            gn(hi_dim),
            nn.GELU(),
            ConvNeXtBlock2d(hi_dim, kernel_size=7),
            ResCBAMBlock(hi_dim, hi_dim, dropout=0.0),
        )
        self.head_main = nn.Sequential(nn.Conv2d(hi_dim, hi_dim // 2, 3, padding=1), nn.GELU(), nn.Conv2d(hi_dim // 2, 2, 1))
        self.head_td_aux = nn.Conv2d(hi_dim, 1, 1) if not is_wind else None
        self.hour_gate = HourSpinupGate(out_ch=2, init_00_scale=0.25 if is_wind else 1.0)

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_der_norm: torch.Tensor,
        x_wrf_dyn: torch.Tensor,
        hours: torch.Tensor,
        return_aux: bool = False,
    ):
        b = x_seq_norm.shape[0]
        coarse_feat = self.coarse(x_seq_norm, x_der_norm, hours)
        coarse_up = _safe_grid_sample(coarse_feat, self.grid, mode="bicubic")

        cond = self.cond_mlp(torch.cat([coarse_feat.mean(dim=(2, 3)), time_harmonics_vec(hours).to(coarse_feat.dtype)], dim=1))
        t_hr = time_harmonics_map(hours, 70, 35).to(coarse_feat.dtype)
        fused = torch.cat(
            [
                coarse_up,
                x_wrf_dyn.to(coarse_feat.dtype),
                self.terrain.expand(b, -1, -1, -1).to(coarse_feat.dtype),
                t_hr,
                self.static_emb.expand(b, -1, -1, -1).to(coarse_feat.dtype),
            ],
            dim=1,
        )
        hi = self.hi_stem(F.pad(fused, (0, 1, 1, 1), mode="replicate"))  # (B, hi_dim, 72, 36)
        z = self.spec(self.patch_embed(hi))                              # (B, dim, 36, 18)
        tok = z.flatten(2).transpose(1, 2) + self.pos_36x18
        for blk in self.vit_blocks:
            tok = blk(tok, cond)
        z = tok.transpose(1, 2).reshape(b, -1, 36, 18)

        z_up = F.interpolate(z, size=(72, 36), mode="bilinear", align_corners=False)
        out_hi = self.up_fuse(torch.cat([z_up, hi], dim=1))[:, :, 1:71, 0:35]
        main_out = self.hour_gate(self.head_main(out_hi).permute(0, 2, 3, 1), hours)
        if self.expert_type == "thermo":
            return main_out, self.head_td_aux(out_hi)[:, 0]  # type: ignore
        return main_out


# ---------------------------------------------------------------------------
# Specialized Physics-Informed Losses (float32-safe)
# ---------------------------------------------------------------------------
class ThermoPhysicsLoss(nn.Module):
    """Skill-aligned loss for (RH, T) + Magnus dewpoint consistency + spatial ∇T."""

    def __init__(self, lambda_td: float = 0.03, lambda_grad_t: float = 0.04) -> None:
        super().__init__()
        self.lambda_td = float(lambda_td)
        self.lambda_grad_t = float(lambda_grad_t)
        self.d_rh = OFFICIAL_DENOMS_DICT["RH"]
        self.d_t = OFFICIAL_DENOMS_DICT["T"]

    def forward(
        self,
        pred_norm: torch.Tensor,
        td_aux_norm: Optional[torch.Tensor],
        base_phys: torch.Tensor,
        res_sd: torch.Tensor,
        true_phys: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        w = sample_weights.float()
        w = w / (w.mean() + 1e-8)
        pred_phys = base_phys.float() + pred_norm.float() * res_sd.float()
        true_f = true_phys.float()

        e_rh = (pred_phys[..., 0] - true_f[..., 0]) / self.d_rh
        e_t = (pred_phys[..., 1] - true_f[..., 1]) / self.d_t
        mse_rh = ((e_rh * e_rh).mean(dim=(1, 2)) * w).mean()
        mse_t = ((e_t * e_t).mean(dim=(1, 2)) * w).mean()
        loss = 0.80 * 0.5 * (torch.sqrt(mse_rh + 1e-6) + torch.sqrt(mse_t + 1e-6)) + 0.20 * 0.5 * (mse_rh + mse_t)

        if self.lambda_td > 0.0:
            td_true = dewpoint_magnus_torch(true_f[..., 1], true_f[..., 0])
            td_imp = dewpoint_magnus_torch(pred_phys[..., 1], pred_phys[..., 0])
            l_imp = F.smooth_l1_loss((td_imp - td_true) / 2.0, torch.zeros_like(td_true), beta=0.5)
            if td_aux_norm is not None:
                td_base = dewpoint_magnus_torch(base_phys.float()[..., 1], base_phys.float()[..., 0])
                td_aux = td_base + td_aux_norm.float() * 2.0
                l_aux = F.smooth_l1_loss((td_aux - td_true) / 2.0, torch.zeros_like(td_true), beta=0.5)
                loss = loss + self.lambda_td * 0.5 * (l_imp + l_aux)
            else:
                loss = loss + self.lambda_td * l_imp

        if self.lambda_grad_t > 0.0:
            pt, tt = pred_phys[..., 1], true_f[..., 1]
            dr_p, dr_t = (pt[:, 1:, :] - pt[:, :-1, :]) / self.d_t, (tt[:, 1:, :] - tt[:, :-1, :]) / self.d_t
            dc_p, dc_t = (pt[:, :, 1:] - pt[:, :, :-1]) / self.d_t, (tt[:, :, 1:] - tt[:, :, :-1]) / self.d_t
            loss = loss + self.lambda_grad_t * 0.5 * (
                F.smooth_l1_loss(dr_p, dr_t, beta=0.5) + F.smooth_l1_loss(dc_p, dc_t, beta=0.5)
            )
        return loss


class WindPhysicsLoss(nn.Module):
    """Skill-aligned loss for (U, V) + vector speed magnitude + 2D div/vorticity."""

    def __init__(self, lambda_speed: float = 0.05, lambda_div_vort: float = 0.02) -> None:
        super().__init__()
        self.lambda_speed = float(lambda_speed)
        self.lambda_div_vort = float(lambda_div_vort)
        self.d_u = OFFICIAL_DENOMS_DICT["U"]
        self.d_v = OFFICIAL_DENOMS_DICT["V"]

    def forward(
        self,
        pred_norm: torch.Tensor,
        base_phys: torch.Tensor,
        res_sd: torch.Tensor,
        true_phys: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        w = sample_weights.float()
        w = w / (w.mean() + 1e-8)
        pred_phys = base_phys.float() + pred_norm.float() * res_sd.float()
        true_f = true_phys.float()

        pu, pv = pred_phys[..., 0], pred_phys[..., 1]
        tu, tv = true_f[..., 0], true_f[..., 1]

        e_u = (pu - tu) / self.d_u
        e_v = (pv - tv) / self.d_v
        mse_u = ((e_u * e_u).mean(dim=(1, 2)) * w).mean()
        mse_v = ((e_v * e_v).mean(dim=(1, 2)) * w).mean()
        loss = 0.80 * 0.5 * (torch.sqrt(mse_u + 1e-6) + torch.sqrt(mse_v + 1e-6)) + 0.20 * 0.5 * (mse_u + mse_v)

        if self.lambda_speed > 0.0:
            sp_p = torch.sqrt(pu * pu + pv * pv + 1e-4)
            sp_t = torch.sqrt(tu * tu + tv * tv + 1e-4)
            e_sp = (sp_p - sp_t) / 2.4
            loss = loss + self.lambda_speed * torch.sqrt(((e_sp * e_sp).mean(dim=(1, 2)) * w).mean() + 1e-6)

        if self.lambda_div_vort > 0.0:
            du_dx_p = pu[:, :-1, 1:] - pu[:, :-1, :-1]
            dv_dy_p = pv[:, 1:, :-1] - pv[:, :-1, :-1]
            dv_dx_p = pv[:, :-1, 1:] - pv[:, :-1, :-1]
            du_dy_p = pu[:, 1:, :-1] - pu[:, :-1, :-1]

            du_dx_t = tu[:, :-1, 1:] - tu[:, :-1, :-1]
            dv_dy_t = tv[:, 1:, :-1] - tv[:, :-1, :-1]
            dv_dx_t = tv[:, :-1, 1:] - tv[:, :-1, :-1]
            du_dy_t = tu[:, 1:, :-1] - tu[:, :-1, :-1]

            div_p, div_t = (du_dx_p + dv_dy_p) / 2.4, (du_dx_t + dv_dy_t) / 2.4
            vort_p, vort_t = (dv_dx_p - du_dy_p) / 2.4, (dv_dx_t - du_dy_t) / 2.4
            loss = loss + self.lambda_div_vort * 0.5 * (
                F.smooth_l1_loss(div_p, div_t, beta=0.5) + F.smooth_l1_loss(vort_p, vort_t, beta=0.5)
            )
        return loss


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}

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


# ---------------------------------------------------------------------------
# Unified Factory
# ---------------------------------------------------------------------------
def build_expert_model(
    family: str,
    expert_type: str,
    config: Dict[str, Any],
    grid_coords: np.ndarray,
    terrain_static: np.ndarray,
) -> nn.Module:
    center_index = int(config.get("center_index", 5))
    dropout = float(config.get("dropout", 0.08))
    static_emb = int(config.get("static_emb_ch", 12))

    if family == "convgru_unet":
        base_ch = int(config.get("wind_ch", 56) if expert_type == "wind" else config.get("thermo_ch", 48))
        return ConvGRUCrossExpertNet(
            expert_type=expert_type,
            grid_coords=grid_coords,
            terrain_static=terrain_static,
            base_ch=base_ch,
            static_emb_ch=static_emb,
            center_index=center_index,
            dropout=dropout,
        )
    if family == "fullres_dilated":
        base_ch = int(config.get("wind_ch", 72) if expert_type == "wind" else config.get("thermo_ch", 64))
        return FullResDilatedExpertNet(
            expert_type=expert_type,
            grid_coords=grid_coords,
            terrain_static=terrain_static,
            base_ch=base_ch,
            static_emb_ch=static_emb,
            center_index=center_index,
            dropout=dropout,
        )
    if family == "convnext_vit":
        dim = int(config.get("wind_dim", 144) if expert_type == "wind" else config.get("thermo_dim", 128))
        return ConvNeXtAdaLNExpertNet(
            expert_type=expert_type,
            grid_coords=grid_coords,
            terrain_static=terrain_static,
            dim=dim,
            n_blocks=int(config.get("n_blocks", 3)),
            num_heads=int(config.get("num_heads", 4)),
            static_emb_ch=static_emb,
            center_index=center_index,
            dropout=dropout,
        )
    raise ValueError(f"Unknown V2 expert family: {family}")

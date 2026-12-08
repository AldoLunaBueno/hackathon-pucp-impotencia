import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .physics import compute_highres_interactions_torch


def make_group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = max_groups
    while groups > 1 and (channels % groups != 0):
        groups -= 1
    return nn.GroupNorm(groups, channels)


class CBAM(nn.Module):
    """Lightweight Channel + Spatial Attention for geophysical feature maps."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, channels, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=5, padding=2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = x.mean(dim=(2, 3))
        max_pool = x.amax(dim=(2, 3))
        ch_att = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool))[:, :, None, None]
        x = x * ch_att
        sp_avg = x.mean(dim=1, keepdim=True)
        sp_max = x.amax(dim=1, keepdim=True)
        sp_att = torch.sigmoid(self.spatial(torch.cat([sp_avg, sp_max], dim=1)))
        return x * sp_att


class ResCBAMBlock(nn.Module):
    """Residual block with GroupNorm, GELU, optional dropout, and CBAM."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dropout: float = 0.0,
        dilation: int = 1,
    ):
        super().__init__()
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.norm1 = make_group_norm(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = make_group_norm(out_ch)
        self.cbam = CBAM(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.cbam(self.norm2(self.conv2(h)))
        return F.gelu(self.shortcut(x) + h)


class MultiScaleWindBlock(nn.Module):
    """Dual-branch dilated residual block for local valley ridges and wider slope flows."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        half = out_ch // 2
        rem = out_ch - half
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.b1 = nn.Conv2d(in_ch, half, 3, padding=1, dilation=1, bias=False)
        self.b2 = nn.Conv2d(in_ch, rem, 3, padding=2, dilation=2, bias=False)
        self.norm1 = make_group_norm(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = make_group_norm(out_ch)
        self.cbam = CBAM(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b1(x), self.b2(x)], dim=1)
        h = self.drop(F.gelu(self.norm1(h)))
        h = self.cbam(self.norm2(self.conv2(h)))
        return F.gelu(self.shortcut(x) + h)


class SelfAttention2d(nn.Module):
    """Global 2D Multi-Head Self-Attention for small bottleneck feature maps."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm = make_group_norm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.proj = nn.Sequential(
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)  # (B, H*W, C)
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + 0.5 * self.proj(tokens)
        out = tokens.transpose(1, 2).reshape(b, c, h, w)
        return x + self.gamma * out


class SpectralMix2d(nn.Module):
    """
    Block-diagonal 2D Adaptive Fourier Neural Operator (AFNO) mixing block for mesoscale
    wind waves. Uses grouped spectral weights to prevent overfitting on 2.9k weather frames
    and runs FFT explicitly in float32 for full AMP/FP16 numerical safety.
    """

    def __init__(self, channels: int, modes_h: int = 6, modes_w: int = 4, groups: int = 8):
        super().__init__()
        g = groups
        while g > 1 and (channels % g != 0):
            g -= 1
        self.channels = channels
        self.groups = g
        self.group_ch = channels // g
        self.modes_h = modes_h
        self.modes_w = modes_w
        scale = 1.0 / math.sqrt(self.group_ch)
        shape = (g, self.group_ch, self.group_ch, modes_h, modes_w)
        self.w_real_pos = nn.Parameter(scale * torch.randn(*shape))
        self.w_imag_pos = nn.Parameter(scale * torch.randn(*shape))
        self.w_real_neg = nn.Parameter(scale * torch.randn(*shape))
        self.w_imag_neg = nn.Parameter(scale * torch.randn(*shape))
        self.norm = make_group_norm(channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _cmul(x_ft: torch.Tensor, w_real: torch.Tensor, w_imag: torch.Tensor) -> torch.Tensor:
        xr, xi = x_ft.real, x_ft.imag
        or_ = torch.einsum("bgihw,giohw->bgohw", xr, w_real) - torch.einsum("bgihw,giohw->bgohw", xi, w_imag)
        oi_ = torch.einsum("bgihw,giohw->bgohw", xr, w_imag) + torch.einsum("bgihw,giohw->bgohw", xi, w_real)
        return torch.complex(or_, oi_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        b, c, h, w = x.shape
        device_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            xf = x.float().view(b, self.groups, self.group_ch, h, w)
            x_ft = torch.fft.rfft2(xf, norm="ortho")
            mh = min(self.modes_h, h // 2)
            mw = min(self.modes_w, w // 2 + 1)
            out_ft = torch.zeros_like(x_ft)
            out_ft[:, :, :, :mh, :mw] = self._cmul(
                x_ft[:, :, :, :mh, :mw],
                self.w_real_pos[:, :, :, :mh, :mw],
                self.w_imag_pos[:, :, :, :mh, :mw],
            )
            out_ft[:, :, :, -mh:, :mw] = self._cmul(
                x_ft[:, :, :, -mh:, :mw],
                self.w_real_neg[:, :, :, :mh, :mw],
                self.w_imag_neg[:, :, :, :mh, :mw],
            )
            out = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho").reshape(b, c, h, w)
        out = self.norm(out.to(orig_dtype))
        return x + self.gamma * F.gelu(out)


class TemporalSpatialCoarseEncoder(nn.Module):
    """
    Encode multi-step GFS sequence (B, T, 17, 13, 4) plus derived GFS features (B, 17, 13, 25).
    Applies temporal Conv1D with learned attention pooling before 2D spatial mixing.
    """

    def __init__(
        self,
        out_channels: int,
        derived_channels: int = 25,
        time_channels: int = 6,
        center_index: int = 5,
        dilated_spatial: bool = False,
    ):
        super().__init__()
        self.center_index = center_index
        self.temp_conv = nn.Sequential(
            nn.Conv1d(4, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(24, 24, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.temp_attn = nn.Conv1d(24, 1, kernel_size=1)

        fused_in = 48 + derived_channels + time_channels
        self.stem = nn.Sequential(
            nn.Conv2d(fused_in, out_channels, 3, padding=1, bias=False),
            make_group_norm(out_channels),
            nn.GELU(),
        )
        if dilated_spatial:
            self.blocks = nn.Sequential(
                MultiScaleWindBlock(out_channels, out_channels),
                ResCBAMBlock(out_channels, out_channels, dilation=2),
            )
        else:
            self.blocks = nn.Sequential(
                ResCBAMBlock(out_channels, out_channels),
                ResCBAMBlock(out_channels, out_channels),
            )

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_derived_norm: torch.Tensor,
        time_coarse: torch.Tensor,
    ) -> torch.Tensor:
        b, t, h, w, c = x_seq_norm.shape
        seq_1d = x_seq_norm.permute(0, 2, 3, 4, 1).reshape(b * h * w, c, t)
        t_feat = self.temp_conv(seq_1d)  # (B*H*W, 24, T)
        weights = torch.softmax(self.temp_attn(t_feat), dim=-1)
        pooled = (t_feat * weights).sum(dim=-1)  # (B*H*W, 24)
        center = t_feat[:, :, min(self.center_index, t - 1)]  # (B*H*W, 24)
        temp_2d = torch.cat([pooled, center], dim=-1).reshape(b, h, w, 48).permute(0, 3, 1, 2)

        derived_2d = x_derived_norm.permute(0, 3, 1, 2)
        fused = torch.cat([temp_2d, derived_2d, time_coarse], dim=1)
        return self.blocks(self.stem(fused))


def build_time_harmonics(hours_float: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Return 24h, 12h, and 8h diurnal harmonics of shape (B, 6, H, W)."""
    maps = []
    for period in (24.0, 12.0, 8.0):
        ang = (2.0 * math.pi / period) * hours_float
        maps.append(torch.sin(ang))
        maps.append(torch.cos(ang))
    return torch.stack(maps, dim=1)[:, :, None, None].expand(hours_float.shape[0], 6, height, width)


class BasePhysicsExpertNet(nn.Module):
    """Shared geographic buffers, coarse-to-fine projection, and physical interaction fusion."""

    def __init__(
        self,
        grid_coords: np.ndarray,
        topo_bundle: dict,
        base_channels: int,
        static_embed_channels: int,
        center_index: int,
        lapse_rate_k_per_km: float = 3.45,
        dilated_coarse: bool = False,
    ):
        super().__init__()
        self.lapse_rate_k_per_km = float(lapse_rate_k_per_km)
        self.register_buffer("grid", torch.tensor(grid_coords[None], dtype=torch.float32))
        self.register_buffer("static_topo", torch.tensor(topo_bundle["static_norm"][None], dtype=torch.float32))
        self.register_buffer("delta_z_km", torch.tensor(topo_bundle["delta_z_km"][None, None], dtype=torch.float32))
        self.register_buffer("dz_dx", torch.tensor(topo_bundle["dz_dx"][None, None], dtype=torch.float32))
        self.register_buffer("dz_dy", torch.tensor(topo_bundle["dz_dy"][None, None], dtype=torch.float32))
        self.register_buffer("sheltering_8", torch.tensor(topo_bundle["sheltering_8"][None], dtype=torch.float32))

        self.static_embed = nn.Parameter(torch.zeros(1, static_embed_channels, 70, 35))
        self.coarse_enc = TemporalSpatialCoarseEncoder(
            out_channels=base_channels,
            derived_channels=25,
            time_channels=6,
            center_index=center_index,
            dilated_spatial=dilated_coarse,
        )
        # Fused high-res channels: base_channels + 13 dyn phys + 21 topo + 6 time + static_embed
        self.fused_channels = base_channels + 13 + self.static_topo.shape[1] + 6 + static_embed_channels

    def _fuse_highres(
        self,
        x_seq_norm: torch.Tensor,
        x_derived_norm: torch.Tensor,
        x_curr_phys: torch.Tensor,
        hours_float: torch.Tensor,
        pad_for_unet: bool = True,
    ) -> torch.Tensor:
        b = x_seq_norm.shape[0]
        time_coarse = build_time_harmonics(hours_float, 17, 13)
        coarse_feat = self.coarse_enc(x_seq_norm, x_derived_norm, time_coarse)

        grid_b = self.grid.expand(b, -1, -1, -1)
        coarse_up = F.grid_sample(coarse_feat, grid_b, mode="bilinear", align_corners=True)
        gfs_interp = F.grid_sample(
            x_curr_phys.permute(0, 3, 1, 2),
            grid_b,
            mode="bilinear",
            align_corners=True,
        )
        dyn_phys = compute_highres_interactions_torch(
            gfs_interp=gfs_interp,
            hours_float=hours_float,
            delta_z_km=self.delta_z_km,
            dz_dx=self.dz_dx,
            dz_dy=self.dz_dy,
            sheltering_8=self.sheltering_8,
            lapse_rate_k_per_km=self.lapse_rate_k_per_km,
        )
        time_hr = build_time_harmonics(hours_float, 70, 35)
        fused = torch.cat(
            [
                coarse_up,
                dyn_phys,
                self.static_topo.expand(b, -1, -1, -1),
                time_hr,
                self.static_embed.expand(b, -1, -1, -1),
            ],
            dim=1,
        )
        if not pad_for_unet:
            return fused
        # Replicate pad (70, 35) -> (72, 40) so 3 downsampling stages divide evenly (9, 5)
        return F.pad(fused, (2, 3, 1, 1), mode="replicate")


class ThermoExpertNet(BasePhysicsExpertNet):
    """
    Thermodynamic Expert predicting normalized residuals for (RH, T) plus auxiliary Td head.
    Uses 3-scale GroupNorm ResCBAM UNet with bottleneck 2D Self-Attention.
    """

    def __init__(
        self,
        grid_coords: np.ndarray,
        topo_bundle: dict,
        base_channels: int = 48,
        static_embed_channels: int = 8,
        center_index: int = 5,
        dropout: float = 0.08,
        lapse_rate_k_per_km: float = 3.45,
    ):
        super().__init__(
            grid_coords=grid_coords,
            topo_bundle=topo_bundle,
            base_channels=base_channels,
            static_embed_channels=static_embed_channels,
            center_index=center_index,
            lapse_rate_k_per_km=lapse_rate_k_per_km,
            dilated_coarse=False,
        )
        c = base_channels
        self.e1 = ResCBAMBlock(self.fused_channels, c, dropout=dropout * 0.5)
        self.e2 = ResCBAMBlock(c, 2 * c, dropout=dropout)
        self.e3 = ResCBAMBlock(2 * c, 3 * c, dropout=dropout)

        self.bot1 = ResCBAMBlock(3 * c, 4 * c, dropout=dropout)
        self.bot_attn = SelfAttention2d(4 * c, num_heads=4)
        self.bot2 = ResCBAMBlock(4 * c, 3 * c, dropout=dropout)

        self.d3 = ResCBAMBlock(6 * c, 2 * c, dropout=dropout)
        self.d2 = ResCBAMBlock(4 * c, c, dropout=dropout * 0.5)
        self.d1 = ResCBAMBlock(2 * c, c, dropout=0.0)

        self.head_main = nn.Sequential(
            nn.Conv2d(c, c // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c // 2, 2, 1),
        )
        self.head_td_aux = nn.Conv2d(c, 1, 1)

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_derived_norm: torch.Tensor,
        x_curr_phys: torch.Tensor,
        hours_float: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._fuse_highres(x_seq_norm, x_derived_norm, x_curr_phys, hours_float)

        e1 = self.e1(x)                       # (B, c, 72, 40)
        e2 = self.e2(F.avg_pool2d(e1, 2))     # (B, 2c, 36, 20)
        e3 = self.e3(F.avg_pool2d(e2, 2))     # (B, 3c, 18, 10)
        b0 = self.bot1(F.avg_pool2d(e3, 2))   # (B, 4c, 9, 5)
        b0 = self.bot2(self.bot_attn(b0))     # (B, 3c, 9, 5)

        u3 = F.interpolate(b0, size=(18, 10), mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=(36, 20), mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=(72, 40), mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, e1], dim=1))

        cropped = d1[:, :, 1:71, 2:37]
        main_out = self.head_main(cropped).permute(0, 2, 3, 1)
        td_aux = self.head_td_aux(cropped)[:, 0]                # (B, 70, 35)
        return main_out, td_aux


class WindExpertNet(BasePhysicsExpertNet):
    """
    Orographic Wind Expert predicting normalized residuals for (U, V).
    Uses multi-scale dilated blocks plus 2D Spectral (FNO) and Self-Attention global mixing.
    """

    def __init__(
        self,
        grid_coords: np.ndarray,
        topo_bundle: dict,
        base_channels: int = 56,
        static_embed_channels: int = 8,
        center_index: int = 5,
        dropout: float = 0.08,
        lapse_rate_k_per_km: float = 3.45,
    ):
        super().__init__(
            grid_coords=grid_coords,
            topo_bundle=topo_bundle,
            base_channels=base_channels,
            static_embed_channels=static_embed_channels,
            center_index=center_index,
            lapse_rate_k_per_km=lapse_rate_k_per_km,
            dilated_coarse=True,
        )
        c = base_channels
        self.e1 = MultiScaleWindBlock(self.fused_channels, c, dropout=dropout * 0.5)
        self.e2 = MultiScaleWindBlock(c, 2 * c, dropout=dropout)
        self.e3 = MultiScaleWindBlock(2 * c, 3 * c, dropout=dropout)
        self.e3_spec = SpectralMix2d(3 * c, modes_h=6, modes_w=4)

        self.bot1 = ResCBAMBlock(3 * c, 4 * c, dropout=dropout)
        self.bot_spec = SpectralMix2d(4 * c, modes_h=4, modes_w=3)
        self.bot_attn = SelfAttention2d(4 * c, num_heads=4)
        self.bot2 = ResCBAMBlock(4 * c, 3 * c, dropout=dropout)

        self.d3 = MultiScaleWindBlock(6 * c, 2 * c, dropout=dropout)
        self.d2 = MultiScaleWindBlock(4 * c, c, dropout=dropout * 0.5)
        self.d1 = ResCBAMBlock(2 * c, c, dropout=0.0)

        self.head_wind = nn.Sequential(
            nn.Conv2d(c, c // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c // 2, 2, 1),
        )

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_derived_norm: torch.Tensor,
        x_curr_phys: torch.Tensor,
        hours_float: torch.Tensor,
    ) -> torch.Tensor:
        x = self._fuse_highres(x_seq_norm, x_derived_norm, x_curr_phys, hours_float)

        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3_spec(self.e3(F.avg_pool2d(e2, 2)))
        b0 = self.bot1(F.avg_pool2d(e3, 2))
        b0 = self.bot_attn(self.bot_spec(b0))
        b0 = self.bot2(b0)

        u3 = F.interpolate(b0, size=(18, 10), mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=(36, 20), mode="bilinear", align_corners=False)
        d2 = self.d2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=(72, 40), mode="bilinear", align_corners=False)
        d1 = self.d1(torch.cat([u1, e1], dim=1))

        cropped = d1[:, :, 1:71, 2:37]
        # Zero-parameter physical damping at 00 UTC where WRF resets directly to GFS IC
        is_00 = (hours_float < 0.5).to(cropped.dtype)[:, None, None, None]
        wind_scale = 1.0 - 0.75 * is_00
        return self.head_wind(cropped).permute(0, 2, 3, 1) * wind_scale


class FullResDilatedThermoNet(BasePhysicsExpertNet):
    """
    Complementary Family B Thermodynamic Expert operating strictly at native 70x35 (3 km)
    resolution with exponential dilated residual blocks (zero pooling blur on steep terrain).
    """

    def __init__(
        self,
        grid_coords: np.ndarray,
        topo_bundle: dict,
        base_channels: int = 64,
        static_embed_channels: int = 8,
        center_index: int = 5,
        dropout: float = 0.08,
        lapse_rate_k_per_km: float = 3.45,
    ):
        super().__init__(
            grid_coords=grid_coords,
            topo_bundle=topo_bundle,
            base_channels=base_channels,
            static_embed_channels=static_embed_channels,
            center_index=center_index,
            lapse_rate_k_per_km=lapse_rate_k_per_km,
            dilated_coarse=False,
        )
        c = base_channels
        self.proj = nn.Sequential(
            nn.Conv2d(self.fused_channels, c, 3, padding=1, bias=False),
            make_group_norm(c),
            nn.GELU(),
        )
        dilations = (1, 2, 4, 8, 4, 2, 1)
        self.trunk = nn.Sequential(
            *[ResCBAMBlock(c, c, dropout=dropout if d > 1 else 0.0, dilation=d) for d in dilations]
        )
        self.head_main = nn.Sequential(
            nn.Conv2d(c, c // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c // 2, 2, 1),
        )
        self.head_td_aux = nn.Conv2d(c, 1, 1)

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_derived_norm: torch.Tensor,
        x_curr_phys: torch.Tensor,
        hours_float: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._fuse_highres(x_seq_norm, x_derived_norm, x_curr_phys, hours_float, pad_for_unet=False)
        h = self.proj(x)
        h = h + self.trunk(h)
        main_out = self.head_main(h).permute(0, 2, 3, 1)
        td_aux = self.head_td_aux(h)[:, 0]
        return main_out, td_aux


class FullResDilatedWindNet(BasePhysicsExpertNet):
    """
    Complementary Family B Orographic Wind Expert at native 70x35 (3 km) resolution.
    Combines exponential dilated blocks with a native-resolution AFNO spectral mixing block.
    """

    def __init__(
        self,
        grid_coords: np.ndarray,
        topo_bundle: dict,
        base_channels: int = 72,
        static_embed_channels: int = 8,
        center_index: int = 5,
        dropout: float = 0.08,
        lapse_rate_k_per_km: float = 3.45,
    ):
        super().__init__(
            grid_coords=grid_coords,
            topo_bundle=topo_bundle,
            base_channels=base_channels,
            static_embed_channels=static_embed_channels,
            center_index=center_index,
            lapse_rate_k_per_km=lapse_rate_k_per_km,
            dilated_coarse=True,
        )
        c = base_channels
        self.proj = nn.Sequential(
            nn.Conv2d(self.fused_channels, c, 3, padding=1, bias=False),
            make_group_norm(c),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ResCBAMBlock(c, c, dropout=dropout * 0.5, dilation=1),
            ResCBAMBlock(c, c, dropout=dropout, dilation=2),
            ResCBAMBlock(c, c, dropout=dropout, dilation=4),
        )
        self.spectral = SpectralMix2d(c, modes_h=8, modes_w=5, groups=8)
        self.stage2 = nn.Sequential(
            ResCBAMBlock(c, c, dropout=dropout, dilation=8),
            ResCBAMBlock(c, c, dropout=dropout, dilation=4),
            ResCBAMBlock(c, c, dropout=dropout * 0.5, dilation=2),
            ResCBAMBlock(c, c, dropout=0.0, dilation=1),
        )
        self.head_wind = nn.Sequential(
            nn.Conv2d(c, c // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c // 2, 2, 1),
        )

    def forward(
        self,
        x_seq_norm: torch.Tensor,
        x_derived_norm: torch.Tensor,
        x_curr_phys: torch.Tensor,
        hours_float: torch.Tensor,
    ) -> torch.Tensor:
        x = self._fuse_highres(x_seq_norm, x_derived_norm, x_curr_phys, hours_float, pad_for_unet=False)
        h0 = self.proj(x)
        h = self.spectral(self.stage1(h0))
        h = h0 + self.stage2(h)
        is_00 = (hours_float < 0.5).to(h.dtype)[:, None, None, None]
        wind_scale = 1.0 - 0.75 * is_00
        return self.head_wind(h).permute(0, 2, 3, 1) * wind_scale

"""
Shared Atmospheric Physics Engine, Closed-Form Baselines, and Unified Inference
Contract for Hackathon IA PUCP 2026 (Cordillera Blanca Downscaling).

Used identically by:
  1. Training & CV pipeline (train/train_a100.py)
  2. Production product (app/) via predict_from_checkpoint / predict_for_app

Dependencies: numpy, pandas, and optional torch (no scipy required).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:  # Allows pure-NumPy feature/Ridge unit tests locally without torch
    torch = None  # type: ignore


VARS: Tuple[str, ...] = ("RH", "T", "U", "V")
OFFICIAL_DENOMS: np.ndarray = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float64)
OFFSETS_DEFAULT: Tuple[int, ...] = (-12, -9, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6)
RIDGE_OFFSETS: Tuple[int, ...] = (-6, -3, -1, 0, 1, 3)

# 8 compass directions from which wind arrives, in (East ux, North uy, dr, dc)
# Note: WRF/DEM axis 0 = South->North (+dr = North), axis 1 = West->East (+dc = East)
_COMPASS_DIRS: Tuple[Tuple[float, float, int, int], ...] = (
    (0.0, 1.0, 1, 0),                   # N
    (0.70710678, 0.70710678, 1, 1),     # NE
    (1.0, 0.0, 0, 1),                   # E
    (0.70710678, -0.70710678, -1, 1),   # SE
    (0.0, -1.0, -1, 0),                 # S
    (-0.70710678, -0.70710678, -1, -1), # SW
    (-1.0, 0.0, 0, -1),                 # W
    (-0.70710678, 0.70710678, 1, -1),   # NW
)


# ---------------------------------------------------------------------------
# Metric, time, and post-processing utilities
# ---------------------------------------------------------------------------
def extract_hours(times: Sequence[str]) -> np.ndarray:
    """Return UTC hour (0..23) as int64 array from 'YYYYMMDDHH' strings."""
    return np.asarray([int(str(t)[-2:]) for t in times], dtype=np.int64)


def postprocess_predictions(pred: np.ndarray) -> np.ndarray:
    """Apply physical bounds (RH in [0, 100]) and ensure finite float32 output."""
    out = np.asarray(pred, dtype=np.float32).copy()
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    if not np.isfinite(out).all():
        out = np.nan_to_num(out, nan=0.0, posinf=100.0, neginf=0.0)
    return out


def compute_skill_score(
    pred: np.ndarray,
    true: np.ndarray,
    times: Optional[Sequence[str]] = None,
    only_3h: bool = True,
    denoms: np.ndarray = OFFICIAL_DENOMS,
) -> Dict[str, Any]:
    """
    Compute official Kaggle Skill Score:
        1 - mean_v(RMSE_v / denom_v)
    If `only_3h=True` and `times` is provided, evaluates strictly on 00, 03, ..., 21 UTC.
    """
    pred_arr = np.asarray(pred, dtype=np.float64)
    true_arr = np.asarray(true, dtype=np.float64)
    if only_3h and times is not None:
        mask = (extract_hours(times) % 3) == 0
        if mask.any():
            pred_arr = pred_arr[mask]
            true_arr = true_arr[mask]
    denoms_arr = np.asarray(denoms, dtype=np.float64)
    rmse = np.sqrt(np.mean((pred_arr - true_arr) ** 2, axis=(0, 1, 2)))
    skill_per_var = 1.0 - (rmse / denoms_arr)
    score = float(1.0 - np.mean(rmse / denoms_arr))
    return {
        "score": score,
        "rmse": {v: float(rmse[i]) for i, v in enumerate(VARS)},
        "skill_per_var": {v: float(skill_per_var[i]) for i, v in enumerate(VARS)},
        "n_eval": int(pred_arr.shape[0]),
    }


# ---------------------------------------------------------------------------
# Gap-aware temporal windowing & 24h GFS radiative/cloud proxies
# ---------------------------------------------------------------------------
def nearest_offset_indices_and_deltas(
    times: Sequence[str],
    offsets: Sequence[int] = OFFSETS_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each timestamp `t` in `times` and each requested hour `offset`, find the
    closest available timestamp moving monotonically from `offset` toward `0`.

    Returns:
        indices      : int64 (N, len(offsets))
        actual_deltas: float32 (N, len(offsets)) normalized delta = (t_found - t)/max(|offset|, 1)
    """
    ts = pd.to_datetime([str(t) for t in times], format="%Y%m%d%H")
    pos = {timestamp: i for i, timestamp in enumerate(ts)}
    n = len(ts)
    k = len(offsets)
    indices = np.empty((n, k), dtype=np.int64)
    actual_deltas = np.zeros((n, k), dtype=np.float32)

    for i, t0 in enumerate(ts):
        for j, off in enumerate(offsets):
            off_int = int(off)
            if off_int == 0:
                indices[i, j] = i
                actual_deltas[i, j] = 0.0
                continue
            step = 1 if off_int > 0 else -1
            found_idx = i
            found_dist = 0
            for dist in range(abs(off_int), 0, -1):
                cand = t0 + pd.Timedelta(hours=step * dist)
                if cand in pos:
                    found_idx = pos[cand]
                    found_dist = step * dist
                    break
            indices[i, j] = found_idx
            actual_deltas[i, j] = float(found_dist) / float(abs(off_int))

    return indices, actual_deltas


def build_24h_rolling_gfs_stats(X: np.ndarray, times: Sequence[str]) -> np.ndarray:
    """
    Compute 24h rolling GFS summary per cell over available timestamps in [t-12h, t+12h].
    Captures diurnal thermal amplitude (cloud-cover / radiative cooling proxy).

    Returns:
        stats: float32 (N, 17, 13, 6) -> [T_amp_24h, T_mean_24h, RH_mean_24h,
                                          RH_min_24h, ws_mean_24h, ws_max_24h]
    """
    X_f = np.asarray(X, dtype=np.float32)
    n, h, w, _ = X_f.shape
    ts = pd.to_datetime([str(t) for t in times], format="%Y%m%d%H")
    hours_ns = (ts.astype("int64") // 3_600_000_000_000).to_numpy()

    rh = X_f[..., 0]
    temp = X_f[..., 1]
    ws = np.sqrt(X_f[..., 2] ** 2 + X_f[..., 3] ** 2)

    out = np.empty((n, h, w, 6), dtype=np.float32)
    left = 0
    right = 0
    for i in range(n):
        t_cur = hours_ns[i]
        # Handle unsorted or sorted timestamps cleanly: fast two-pointer if sorted, mask otherwise
        if i == 0 or t_cur >= hours_ns[i - 1]:
            while left < n and hours_ns[left] < t_cur - 12:
                left += 1
            while right < n and hours_ns[right] <= t_cur + 12:
                right += 1
            sl = slice(left, right)
            t_win = temp[sl]
            rh_win = rh[sl]
            ws_win = ws[sl]
        else:
            mask = np.abs(hours_ns - t_cur) <= 12
            t_win = temp[mask]
            rh_win = rh[mask]
            ws_win = ws[mask]

        out[i, ..., 0] = t_win.max(axis=0) - t_win.min(axis=0)
        out[i, ..., 1] = t_win.mean(axis=0)
        out[i, ..., 2] = rh_win.mean(axis=0)
        out[i, ..., 3] = rh_win.min(axis=0)
        out[i, ..., 4] = ws_win.mean(axis=0)
        out[i, ..., 5] = ws_win.max(axis=0)

    return out


# ---------------------------------------------------------------------------
# Atmospheric thermodynamics & spatial interpolation
# ---------------------------------------------------------------------------
def _saturation_vapor_pressure_hpa(temp_c: np.ndarray) -> np.ndarray:
    """Magnus formula for saturation vapor pressure (hPa) from temperature in °C."""
    tc = np.clip(temp_c, -60.0, 60.0)
    return 6.112 * np.exp((17.67 * tc) / (tc + 243.5))


def compute_gfs_thermodynamics(X: np.ndarray) -> np.ndarray:
    """
    Compute 10 physical channels on the GFS 17x13 grid from (..., 17, 13, 4) [RH, T, U, V].
    Channels: [e_s, e, T_d, dew_dep, ws, ke, u_unit, v_unit, div, vort].
    Note: axis -3 is lat (North->South), axis -2 is lon (West->East).
    """
    X_f = np.asarray(X, dtype=np.float32)
    rh = np.clip(X_f[..., 0], 0.5, 100.0)
    t_c = X_f[..., 1] - 273.15
    u = X_f[..., 2]
    v = X_f[..., 3]

    e_s = _saturation_vapor_pressure_hpa(t_c)
    e = (rh / 100.0) * e_s
    ln_ratio = np.log(np.maximum(e / 6.112, 1e-6))
    t_d = (243.5 * ln_ratio) / np.maximum(17.67 - ln_ratio, 1e-3)
    dew_dep = t_c - t_d

    ws = np.sqrt(u ** 2 + v ** 2)
    ke = 0.5 * (u ** 2 + v ** 2)
    u_unit = u / (ws + 0.5)
    v_unit = v / (ws + 0.5)

    # Row 0 = North -> d/dy = -d/drow; Col 0 = West -> d/dx = +d/dcol
    du_dx = np.gradient(u, axis=-1)
    du_dy = -np.gradient(u, axis=-2)
    dv_dx = np.gradient(v, axis=-1)
    dv_dy = -np.gradient(v, axis=-2)
    div = du_dx + dv_dy
    vort = dv_dx - du_dy

    return np.stack(
        [e_s, e, t_d, dew_dep, ws, ke, u_unit, v_unit, div, vort],
        axis=-1,
    ).astype(np.float32)


def build_grid_sample_coords(static: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Build normalized [-1, 1] grid coordinates (1, 70, 35, 2) for PyTorch F.grid_sample
    aligning WRF (70x35) inside GFS (17x13).
    """
    glat = np.asarray(static["gfs_lats"], dtype=np.float32)
    glon = np.asarray(static["gfs_lons"], dtype=np.float32)
    wlat = np.asarray(static["wrf_lats"], dtype=np.float32)
    wlon = np.asarray(static["wrf_lons"], dtype=np.float32)
    lat_grid, lon_grid = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (lat_grid - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (lon_grid - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    return np.stack([gx, gy], axis=-1)[None].astype(np.float32)


def interpolate_gfs_to_wrf(X_any: np.ndarray, static: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Vectorized bilinear interpolation from GFS (..., 17, 13, C) [row 0 = North]
    to WRF (..., 70, 35, C) [row 0 = South]. Supports arbitrary leading batch dims.
    """
    arr = np.asarray(X_any, dtype=np.float32)
    lead_shape = arr.shape[:-3]
    arr_flat = arr.reshape((-1,) + arr.shape[-3:])  # (M, 17, 13, C)

    glat = np.asarray(static["gfs_lats"], dtype=np.float64)
    glon = np.asarray(static["gfs_lons"], dtype=np.float64)
    wlat = np.asarray(static["wrf_lats"], dtype=np.float64)
    wlon = np.asarray(static["wrf_lons"], dtype=np.float64)

    # Flip GFS latitude axis to South -> North ascending
    lat_asc = glat[::-1]
    xs = arr_flat[:, ::-1, :, :]

    fi = np.interp(wlat, lat_asc, np.arange(len(lat_asc)))
    fj = np.interp(wlon, glon, np.arange(len(glon)))

    i0 = np.clip(np.floor(fi).astype(np.int64), 0, len(lat_asc) - 2)
    j0 = np.clip(np.floor(fj).astype(np.int64), 0, len(glon) - 2)
    di = (fi - i0).astype(np.float32)[None, :, None, None]
    dj = (fj - j0).astype(np.float32)[None, None, :, None]

    a = xs[:, i0][:, :, j0]
    b = xs[:, i0][:, :, j0 + 1]
    c = xs[:, i0 + 1][:, :, j0]
    d = xs[:, i0 + 1][:, :, j0 + 1]
    interp = (a * (1.0 - dj) + b * dj) * (1.0 - di) + (c * (1.0 - dj) + d * dj) * di
    return interp.reshape(lead_shape + (len(wlat), len(wlon), arr.shape[-1])).astype(np.float32)


# ---------------------------------------------------------------------------
# 3 km Geomorphology & Winstral Directional Upwind Shelter (Sx)
# ---------------------------------------------------------------------------
def _box_smooth_2d(arr: np.ndarray, k: int) -> np.ndarray:
    """Exact O(HW) 2D box filter with edge padding using integral images."""
    if k <= 1:
        return np.asarray(arr, dtype=np.float32).copy()
    p_before = k // 2
    p_after = k - 1 - p_before
    padded = np.pad(arr.astype(np.float64), ((p_before, p_after), (p_before, p_after)), mode="edge")
    cs = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    cs[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    h, w = arr.shape
    total = cs[k : k + h, k : k + w] - cs[:h, k : k + w] - cs[k : k + h, :w] + cs[:h, :w]
    return (total / float(k * k)).astype(np.float32)


def compute_winstral_shelter(
    dem: np.ndarray,
    max_steps: int = 15,
    dx_m: float = 3000.0,
) -> np.ndarray:
    """
    Winstral topographic exposure / upwind shelter index Sx (8, H, W) in radians.
    Positive Sx = sheltered behind higher terrain upwind; negative = exposed ridge/peak.
    Directions follow `_COMPASS_DIRS` (wind coming FROM N, NE, E, SE, S, SW, W, NW).
    """
    dem_f = np.asarray(dem, dtype=np.float32)
    h, w = dem_f.shape
    rr = np.arange(h)[:, None]
    cc = np.arange(w)[None, :]
    shelter = np.empty((len(_COMPASS_DIRS), h, w), dtype=np.float32)

    for k, (_, _, dr, dc) in enumerate(_COMPASS_DIRS):
        step_m = dx_m * np.sqrt(float(dr * dr + dc * dc))
        max_angle = np.full((h, w), -np.pi / 2.0, dtype=np.float32)
        for s in range(1, max_steps + 1):
            r_idx = np.clip(rr + s * dr, 0, h - 1)
            c_idx = np.clip(cc + s * dc, 0, w - 1)
            diff_z = dem_f[r_idx, c_idx] - dem_f
            angle = np.arctan2(diff_z, s * step_m)
            max_angle = np.maximum(max_angle, angle)
        shelter[k] = max_angle

    return shelter


def compute_static_terrain_features(static: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Compute 22 standardized 3 km static geomorphological channels + raw physics arrays.
    Channels in `terrain_stack` (22, 70, 35):
      0: dem, 1: delta_z, 2: dz_dx, 3: dz_dy, 4: slope, 5: aspect_sin, 6: aspect_cos,
      7..10: tpi_3, tpi_7, tpi_15, tpi_31, 11: laplacian, 12: lat_grid, 13: lon_grid,
      14..21: shelter_8dir[0..7].
    """
    dem = np.asarray(static["dem"], dtype=np.float32)
    wlat = np.asarray(static["wrf_lats"], dtype=np.float32)
    wlon = np.asarray(static["wrf_lons"], dtype=np.float32)
    lat_grid, lon_grid = np.meshgrid(wlat, wlon, indexing="ij")

    dem_27km = _box_smooth_2d(dem, k=9)
    delta_z = (dem - dem_27km).astype(np.float32)

    # Row 0 = South -> +row = North (y); Col 0 = West -> +col = East (x). Grid spacing = 3 km.
    dz_dy = (np.gradient(dem, axis=0) / 3.0).astype(np.float32)  # m/km
    dz_dx = (np.gradient(dem, axis=1) / 3.0).astype(np.float32)  # m/km
    slope = np.sqrt(dz_dx ** 2 + dz_dy ** 2).astype(np.float32)

    aspect = np.arctan2(dz_dy, dz_dx)
    aspect_sin = np.sin(aspect).astype(np.float32)
    aspect_cos = np.cos(aspect).astype(np.float32)

    tpi_3 = (dem - _box_smooth_2d(dem, 3)).astype(np.float32)
    tpi_7 = (dem - _box_smooth_2d(dem, 7)).astype(np.float32)
    tpi_15 = (dem - _box_smooth_2d(dem, 15)).astype(np.float32)
    tpi_31 = (dem - _box_smooth_2d(dem, 31)).astype(np.float32)

    d2_y = np.gradient(dz_dy, axis=0)
    d2_x = np.gradient(dz_dx, axis=1)
    laplacian = (d2_x + d2_y).astype(np.float32)

    shelter_8dir = compute_winstral_shelter(dem, max_steps=15, dx_m=3000.0)

    raw_stack = np.concatenate(
        [
            np.stack(
                [
                    dem, delta_z, dz_dx, dz_dy, slope, aspect_sin, aspect_cos,
                    tpi_3, tpi_7, tpi_15, tpi_31, laplacian, lat_grid, lon_grid,
                ],
                axis=0,
            ),
            shelter_8dir,
        ],
        axis=0,
    ).astype(np.float32)

    means = raw_stack.mean(axis=(1, 2), keepdims=True)
    stds = np.maximum(raw_stack.std(axis=(1, 2), keepdims=True), 1e-6)
    terrain_stack = ((raw_stack - means) / stds).astype(np.float32)

    return {
        "terrain_stack": terrain_stack,
        "dem": dem,
        "dem_27km": dem_27km,
        "delta_z": delta_z,
        "dz_dx": dz_dx,
        "dz_dy": dz_dy,
        "slope": slope,
        "tpi_7": tpi_7,
        "tpi_31": tpi_31,
        "lat_grid": lat_grid.astype(np.float32),
        "lon_grid": lon_grid.astype(np.float32),
        "shelter_8dir": shelter_8dir,
    }


def compute_dynamic_wrf_physics(
    X_t: np.ndarray,
    static: Dict[str, np.ndarray],
    terrain_dict: Dict[str, np.ndarray],
    hours: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 3 km physical priors and dynamic wind-topography interaction fields.

    Args:
        X_t          : (N, 17, 13, 4) GFS at target time t
        static       : dict from static.npz
        terrain_dict : output of compute_static_terrain_features(static)
        hours        : (N,) UTC hours 0..23

    Returns:
        phys_prior_4ch: (N, 70, 35, 4) [RH_phys, T_phys, U_interp, V_interp]
        dyn_feats     : (N, 70, 35, 9) [RH_phys, T_phys, U_i, V_i, w_oro, v_cross,
                                        Sx_live, insol_ew, insol_ns]
    """
    X_f = np.asarray(X_t, dtype=np.float32)
    rh_gfs = np.clip(X_f[..., 0], 0.5, 100.0)
    t_c_gfs = X_f[..., 1] - 273.15
    e_gfs = (rh_gfs / 100.0) * _saturation_vapor_pressure_hpa(t_c_gfs)

    # Interpolate [e, T, U, V] simultaneously (vapor pressure interpolates more smoothly than RH)
    x_with_e = np.concatenate([e_gfs[..., None], X_f[..., 1:4]], axis=-1)
    interp = interpolate_gfs_to_wrf(x_with_e, static)
    e_i = np.maximum(interp[..., 0], 1e-4)
    t_i = interp[..., 1]
    u_i = interp[..., 2]
    v_i = interp[..., 3]

    delta_z = terrain_dict["delta_z"][None, :, :]
    t_phys = (t_i - 0.0055 * delta_z).astype(np.float32)
    e_s_phys = np.maximum(_saturation_vapor_pressure_hpa(t_phys - 273.15), 1e-3)
    rh_phys = np.clip(100.0 * (e_i / e_s_phys), 0.0, 100.0).astype(np.float32)

    phys_prior_4ch = np.stack([rh_phys, t_phys, u_i, v_i], axis=-1).astype(np.float32)

    dz_dx = terrain_dict["dz_dx"][None, :, :]
    dz_dy = terrain_dict["dz_dy"][None, :, :]
    w_oro = (u_i * dz_dx + v_i * dz_dy).astype(np.float32)
    v_cross = (-u_i * dz_dy + v_i * dz_dx).astype(np.float32)

    # Live upwind Winstral shelter Sx: wind blowing (U, V) arrives from (-U, -V)
    ws_i = np.sqrt(u_i ** 2 + v_i ** 2) + 1e-6
    u_from = -u_i / ws_i
    v_from = -v_i / ws_i
    shelter_8 = terrain_dict["shelter_8dir"]  # (8, 70, 35)
    sx_num = np.zeros_like(u_i, dtype=np.float32)
    sx_den = np.full_like(u_i, 1e-6, dtype=np.float32)
    for k, (ux, uy, _, _) in enumerate(_COMPASS_DIRS):
        align = np.maximum(0.0, u_from * ux + v_from * uy)
        sx_num += align * shelter_8[k][None, :, :]
        sx_den += align
    sx_live = (sx_num / sx_den).astype(np.float32)

    # Solar-slope interaction (Peru local noon ~17 UTC -> peak solar elevation)
    h_arr = np.asarray(hours, dtype=np.float32)
    solar_ang = 2.0 * np.pi * ((h_arr - 17.0) / 24.0)
    sun_e = np.sin(solar_ang)[:, None, None]
    sun_n = np.cos(solar_ang)[:, None, None]
    insol_ew = (sun_e * dz_dx).astype(np.float32)
    insol_ns = (sun_n * dz_dy).astype(np.float32)

    dyn_feats = np.stack(
        [rh_phys, t_phys, u_i, v_i, w_oro, v_cross, sx_live, insol_ew, insol_ns],
        axis=-1,
    ).astype(np.float32)

    return phys_prior_4ch, dyn_feats


# ---------------------------------------------------------------------------
# Family 0: Level-0 Per-Pixel Diurnal-Affine GFS Anchor (Closed-Form)
# ---------------------------------------------------------------------------
class PerPixelAffineAnchor:
    """
    Fits a regularized per-pixel, per-hour 4x4+terrain affine calibration from
    local 3 km physical priors [1, RH_phys, T_phys, U_i, V_i, w_oro, v_cross, Sx_live]
    to WRF [RH, T, U, V].
    Captures valley wind rotation (U <-> V) & local lapse/bias while staying grounded
    to real-time GFS across seasons (Feb-Jun -> Jul-Aug -> Dec).
    """

    def __init__(
        self,
        weights: Optional[np.ndarray] = None,
        feat_mean: Optional[np.ndarray] = None,
        feat_std: Optional[np.ndarray] = None,
    ) -> None:
        self.weights = weights        # (24, 70, 35, 8, 4) float32
        self.feat_mean = feat_mean    # (7,) float32
        self.feat_std = feat_std      # (7,) float32

    def _build_pixel_features(self, dyn_feats: np.ndarray) -> np.ndarray:
        """Select 7 local physical features [RH_phys, T_phys, U_i, V_i, w_oro, v_cross, Sx_live] + bias."""
        raw7 = dyn_feats[..., :7]
        norm7 = (raw7 - self.feat_mean) / self.feat_std
        ones = np.ones(norm7.shape[:-1] + (1,), dtype=np.float32)
        return np.concatenate([ones, norm7], axis=-1)  # (N, 70, 35, 8)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        times: Sequence[str],
        static: Dict[str, np.ndarray],
        terrain_dict: Optional[Dict[str, np.ndarray]] = None,
        dyn_feats: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
        reg: float = 2.5,
        adj_weight: float = 0.35,
    ) -> "PerPixelAffineAnchor":
        if terrain_dict is None:
            terrain_dict = compute_static_terrain_features(static)
        hours = extract_hours(times)
        if dyn_feats is None:
            _, dyn_feats = compute_dynamic_wrf_physics(X, static, terrain_dict, hours)

        raw7 = dyn_feats[..., :7].astype(np.float64)
        self.feat_mean = raw7.mean(axis=(0, 1, 2)).astype(np.float32)
        self.feat_std = np.maximum(raw7.std(axis=(0, 1, 2)), 1e-5).astype(np.float32)

        F_pix = self._build_pixel_features(dyn_feats)  # (N, 70, 35, 8)
        n, h_grid, w_grid, p_dim = F_pix.shape
        n_vars = Y.shape[-1]

        if sample_weights is None:
            sw = np.ones(n, dtype=np.float64)
        else:
            sw = np.asarray(sample_weights, dtype=np.float64)
            sw = sw * (n / np.maximum(sw.sum(), 1e-8))

        # Target residual relative to physical prior [RH_phys, T_phys, U_i, V_i]
        # so Ridge shrinkage smoothly falls back to physics instead of shrinking 285 K toward 0.
        phys_prior = dyn_feats[..., :4].astype(np.float64)
        Y_res = np.asarray(Y, dtype=np.float64) - phys_prior

        # Precompute per-hour normal equations across all 2450 pixels simultaneously
        F_flat = F_pix.reshape(n, h_grid * w_grid, p_dim).astype(np.float64)
        Y_flat = Y_res.reshape(n, h_grid * w_grid, n_vars)

        xtx_h = np.zeros((24, h_grid * w_grid, p_dim, p_dim), dtype=np.float64)
        xty_h = np.zeros((24, h_grid * w_grid, p_dim, n_vars), dtype=np.float64)

        for hr in range(24):
            idx = np.flatnonzero(hours == hr)
            if idx.size == 0:
                continue
            fh = F_flat[idx]
            yh = Y_flat[idx]
            wh = sw[idx][:, None, None]
            fw = fh * wh
            xtx_h[hr] = np.einsum("npi,npj->pij", fw, fh)
            xty_h[hr] = np.einsum("npi,npv->piv", fw, yh)

        xtx_global = xtx_h.mean(axis=0)
        xty_global = xty_h.mean(axis=0)
        eye_reg = np.diag([0.25 * reg] + [reg] * (p_dim - 1))[None, :, :]

        weights_all = np.empty((24, h_grid * w_grid, p_dim, n_vars), dtype=np.float32)
        for hr in range(24):
            hm = (hr - 1) % 24
            hp = (hr + 1) % 24
            xtx_eff = (
                xtx_h[hr]
                + adj_weight * (xtx_h[hm] + xtx_h[hp])
                + 0.15 * xtx_global
                + eye_reg
            )
            xty_eff = (
                xty_h[hr]
                + adj_weight * (xty_h[hm] + xty_h[hp])
                + 0.15 * xty_global
            )
            sol = np.linalg.solve(xtx_eff, xty_eff)
            weights_all[hr] = sol.astype(np.float32)

        self.weights = weights_all.reshape(24, h_grid, w_grid, p_dim, n_vars)
        return self

    def predict(
        self,
        X: np.ndarray,
        times: Sequence[str],
        static: Dict[str, np.ndarray],
        terrain_dict: Optional[Dict[str, np.ndarray]] = None,
        dyn_feats: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.weights is not None and self.feat_mean is not None and self.feat_std is not None
        if terrain_dict is None:
            terrain_dict = compute_static_terrain_features(static)
        hours = extract_hours(times)
        if dyn_feats is None:
            _, dyn_feats = compute_dynamic_wrf_physics(X, static, terrain_dict, hours)
        F_pix = self._build_pixel_features(dyn_feats)  # (N, 70, 35, 8)
        W_sel = self.weights[hours]                    # (N, 70, 35, 8, 4)
        resid = np.einsum("nhwp,nhwpv->nhwv", F_pix, W_sel).astype(np.float32)
        return (dyn_feats[..., :4] + resid).astype(np.float32)

    def to_dict(self) -> Dict[str, np.ndarray]:
        assert self.weights is not None
        return {
            "weights_fp16": self.weights.astype(np.float16),
            "feat_mean": self.feat_mean.astype(np.float32),
            "feat_std": self.feat_std.astype(np.float32),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PerPixelAffineAnchor":
        w = d["weights_fp16"] if "weights_fp16" in d else d["weights"]
        if hasattr(w, "detach"):
            w = w.detach().cpu().numpy()
        fm = d["feat_mean"].detach().cpu().numpy() if hasattr(d["feat_mean"], "detach") else d["feat_mean"]
        fs = d["feat_std"].detach().cpu().numpy() if hasattr(d["feat_std"], "detach") else d["feat_std"]
        return cls(
            weights=np.asarray(w, dtype=np.float32),
            feat_mean=np.asarray(fm, dtype=np.float32),
            feat_std=np.asarray(fs, dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# Family 1: Multi-Scale Synoptic Pixel-Ridge + RFF Kernel (Closed-Form)
# ---------------------------------------------------------------------------
class MultiScalePixelRidge:
    """
    Global synoptic GFS trajectory -> SVD/PCA + Diurnal Fourier Interactions +
    Random Fourier Features (RBF kernel) -> exact closed-form Ridge regression
    predicting residual (Y - anchor_pred) at every (70, 35, 4) pixel-variable.
    """

    def __init__(
        self,
        n_pca: int = 160,
        n_rff: int = 160,
        n_inter: int = 40,
        rff_gamma: float = 0.015,
        seed: int = 42,
    ) -> None:
        self.n_pca = int(n_pca)
        self.n_rff = int(n_rff)
        self.n_inter = int(n_inter)
        self.rff_gamma = float(rff_gamma)
        self.seed = int(seed)

        self.syn_mean: Optional[np.ndarray] = None
        self.syn_std: Optional[np.ndarray] = None
        self.pca_components: Optional[np.ndarray] = None  # (D_syn, K)
        self.rff_omega: Optional[np.ndarray] = None       # (K, n_rff)
        self.rff_bias: Optional[np.ndarray] = None        # (n_rff,)
        self.W: Optional[np.ndarray] = None              # (D_feat, 70*35*4)
        self.best_alphas: Optional[List[float]] = None

    @staticmethod
    def _extract_synoptic_matrix(
        X: np.ndarray,
        times: Sequence[str],
        rolling_24h: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        idx, _ = nearest_offset_indices_and_deltas(times, RIDGE_OFFSETS)
        frames = X[idx]  # (N, 6, 17, 13, 4)
        n = frames.shape[0]
        f_flat = frames.reshape(n, -1).astype(np.float32)
        if rolling_24h is None:
            rolling_24h = build_24h_rolling_gfs_stats(X, times)
        r_flat = rolling_24h.reshape(n, -1).astype(np.float32)
        return np.concatenate([f_flat, r_flat], axis=1)

    def _build_design_matrix(
        self,
        X: np.ndarray,
        times: Sequence[str],
        rolling_24h: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.syn_mean is not None and self.syn_std is not None
        assert self.pca_components is not None and self.rff_omega is not None and self.rff_bias is not None

        syn = self._extract_synoptic_matrix(X, times, rolling_24h=rolling_24h)
        syn_n = (syn - self.syn_mean) / self.syn_std
        z = syn_n @ self.pca_components  # (N, K)

        hours = extract_hours(times).astype(np.float32)
        ang1 = 2.0 * np.pi * hours / 24.0
        ang2 = 2.0 * np.pi * hours / 12.0
        ang3 = 2.0 * np.pi * hours / 8.0
        h_basis = np.stack(
            [
                np.ones_like(hours),
                np.sin(ang1), np.cos(ang1),
                np.sin(ang2), np.cos(ang2),
                np.sin(ang3), np.cos(ang3),
            ],
            axis=1,
        ).astype(np.float32)

        k_inter = min(self.n_inter, z.shape[1])
        inter = (h_basis[:, 1:5, None] * z[:, None, :k_inter]).reshape(len(hours), -1)

        rff = np.sqrt(2.0 / float(self.n_rff)) * np.cos(z @ self.rff_omega + self.rff_bias)
        return np.concatenate([h_basis, z, inter, rff], axis=1).astype(np.float32)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        times: Sequence[str],
        anchor_pred: np.ndarray,
        rolling_24h: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
        alphas: Sequence[float] = (30.0, 100.0, 300.0, 1000.0, 3000.0),
    ) -> "MultiScalePixelRidge":
        syn = self._extract_synoptic_matrix(X, times, rolling_24h=rolling_24h).astype(np.float64)
        self.syn_mean = syn.mean(axis=0).astype(np.float32)
        self.syn_std = np.maximum(syn.std(axis=0), 1e-5).astype(np.float32)
        syn_n = (syn - self.syn_mean) / self.syn_std

        n, d_syn = syn_n.shape
        k_pca = max(2, min(self.n_pca, n - 2, d_syn))
        # Fast randomized/exact covariance eigendecomposition when n < d_syn
        if n <= d_syn:
            gram = (syn_n @ syn_n.T) / float(n)
            eigvals, eigvecs = np.linalg.eigh(gram)
            order = np.argsort(eigvals)[::-1][:k_pca]
            s_vals = np.sqrt(np.maximum(eigvals[order] * n, 1e-10))
            u_top = eigvecs[:, order]
            comps = (syn_n.T @ u_top) / s_vals[None, :]
        else:
            _, _, vt = np.linalg.svd(syn_n, full_matrices=False)
            comps = vt[:k_pca].T
        self.pca_components = comps.astype(np.float32)

        rng = np.random.default_rng(self.seed)
        self.rff_omega = rng.normal(
            0.0, np.sqrt(2.0 * self.rff_gamma), size=(k_pca, self.n_rff)
        ).astype(np.float32)
        self.rff_bias = rng.uniform(0.0, 2.0 * np.pi, size=(self.n_rff,)).astype(np.float32)

        F = self._build_design_matrix(X, times, rolling_24h=rolling_24h).astype(np.float64)
        resid = (np.asarray(Y, dtype=np.float64) - np.asarray(anchor_pred, dtype=np.float64))
        n_pix = resid.shape[1] * resid.shape[2]
        n_vars = resid.shape[3]
        R = resid.reshape(n, n_pix, n_vars)

        if sample_weights is None:
            sw = np.ones(n, dtype=np.float64)
        else:
            sw = np.asarray(sample_weights, dtype=np.float64)
            sw = sw * (n / np.maximum(sw.sum(), 1e-8))

        # Select per-variable alpha via causal last-15% internal holdout (if n >= 60), else mid alpha
        val_cut = int(n * 0.85)
        use_internal_tune = (n - val_cut) >= 12 and val_cut >= 30
        d_feat = F.shape[1]
        W_out = np.empty((d_feat, n_pix, n_vars), dtype=np.float32)
        chosen_alphas: List[float] = []

        if use_internal_tune:
            F_tr, F_va = F[:val_cut], F[val_cut:]
            sw_tr = sw[:val_cut]
            Fw_tr = F_tr * sw_tr[:, None]
            ftf_tr = Fw_tr.T @ F_tr
            eig_vals_tr, eig_vecs_tr = np.linalg.eigh(ftf_tr)
            for v in range(n_vars):
                y_tr = R[:val_cut, :, v]
                y_va = R[val_cut:, :, v]
                rhs_tr = eig_vecs_tr.T @ (Fw_tr.T @ y_tr)
                best_a = float(alphas[len(alphas) // 2])
                best_mse = float("inf")
                for a in alphas:
                    inv_diag = 1.0 / np.maximum(eig_vals_tr + float(a), 1e-8)
                    w_cand = eig_vecs_tr @ (inv_diag[:, None] * rhs_tr)
                    mse = float(np.mean((F_va @ w_cand - y_va) ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_a = float(a)
                chosen_alphas.append(best_a)
        else:
            chosen_alphas = [float(alphas[len(alphas) // 2])] * n_vars

        # Refit on 100% of provided training samples using eigendecomposition
        Fw = F * sw[:, None]
        ftf = Fw.T @ F
        eig_vals, eig_vecs = np.linalg.eigh(ftf)
        for v in range(n_vars):
            rhs = eig_vecs.T @ (Fw.T @ R[:, :, v])
            inv_diag = 1.0 / np.maximum(eig_vals + chosen_alphas[v], 1e-8)
            W_out[:, :, v] = (eig_vecs @ (inv_diag[:, None] * rhs)).astype(np.float32)

        self.W = W_out.reshape(d_feat, n_pix * n_vars)
        self.best_alphas = chosen_alphas
        return self

    def predict(
        self,
        X: np.ndarray,
        times: Sequence[str],
        anchor_pred: np.ndarray,
        rolling_24h: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.W is not None
        F = self._build_design_matrix(X, times, rolling_24h=rolling_24h)
        resid_pred = (F @ self.W).reshape(anchor_pred.shape).astype(np.float32)
        return (np.asarray(anchor_pred, dtype=np.float32) + resid_pred).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        assert self.W is not None
        return {
            "n_pca": self.n_pca,
            "n_rff": self.n_rff,
            "n_inter": self.n_inter,
            "rff_gamma": self.rff_gamma,
            "seed": self.seed,
            "best_alphas": self.best_alphas,
            "syn_mean": self.syn_mean.astype(np.float32),
            "syn_std": self.syn_std.astype(np.float32),
            "pca_components": self.pca_components.astype(np.float32),
            "rff_omega": self.rff_omega.astype(np.float32),
            "rff_bias": self.rff_bias.astype(np.float32),
            "W_fp16": self.W.astype(np.float16),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MultiScalePixelRidge":
        obj = cls(
            n_pca=int(d["n_pca"]),
            n_rff=int(d["n_rff"]),
            n_inter=int(d["n_inter"]),
            rff_gamma=float(d["rff_gamma"]),
            seed=int(d["seed"]),
        )
        obj.best_alphas = list(d.get("best_alphas", []))
        def _np(v: Any, dt: Any) -> np.ndarray:
            arr = v.detach().cpu().numpy() if hasattr(v, "detach") else v
            return np.asarray(arr, dtype=dt)
        obj.syn_mean = _np(d["syn_mean"], np.float32)
        obj.syn_std = _np(d["syn_std"], np.float32)
        obj.pca_components = _np(d["pca_components"], np.float32)
        obj.rff_omega = _np(d["rff_omega"], np.float32)
        obj.rff_bias = _np(d["rff_bias"], np.float32)
        w_key = "W_fp16" if "W_fp16" in d else "W"
        obj.W = _np(d[w_key], np.float32)
        return obj


# ---------------------------------------------------------------------------
# Tensor preparation shared between training & unified checkpoint inference
# ---------------------------------------------------------------------------
def build_neural_feature_tensors(
    X: np.ndarray,
    times: Sequence[str],
    static: Dict[str, np.ndarray],
    offsets: Sequence[int] = OFFSETS_DEFAULT,
    terrain_dict: Optional[Dict[str, np.ndarray]] = None,
    rolling_24h: Optional[np.ndarray] = None,
    gfs_thermo: Optional[np.ndarray] = None,
    dyn_feats: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Build standardized-ready GFS (N, C_gfs, 17, 13) and WRF dynamic (N, 9, 70, 35)
    arrays from raw GFS X (N, 17, 13, 4), times, and static.npz.
    """
    X_f = np.asarray(X, dtype=np.float32)
    n = X_f.shape[0]
    hours = extract_hours(times)

    if terrain_dict is None:
        terrain_dict = compute_static_terrain_features(static)
    if rolling_24h is None:
        rolling_24h = build_24h_rolling_gfs_stats(X_f, times)
    if gfs_thermo is None:
        gfs_thermo = compute_gfs_thermodynamics(X_f)
    if dyn_feats is None:
        _, dyn_feats = compute_dynamic_wrf_physics(X_f, static, terrain_dict, hours)

    idx, deltas = nearest_offset_indices_and_deltas(times, offsets)
    frames = X_f[idx]  # (N, K, 17, 13, 4)

    # Synoptic multi-frame GFS channels:
    # K*4 raw frames + K gap-delta channels + 10 thermo channels at t + 6 rolling 24h channels
    frames_ch = frames.transpose(0, 1, 4, 2, 3).reshape(n, len(offsets) * 4, 17, 13)
    deltas_ch = np.broadcast_to(deltas[:, :, None, None], (n, len(offsets), 17, 13)).astype(np.float32)
    thermo_ch = gfs_thermo.transpose(0, 3, 1, 2)
    roll_ch = rolling_24h.transpose(0, 3, 1, 2)
    x_gfs = np.concatenate([frames_ch, deltas_ch, thermo_ch, roll_ch], axis=1).astype(np.float32)

    x_wrf = dyn_feats.transpose(0, 3, 1, 2).astype(np.float32)
    return {
        "x_gfs": x_gfs,
        "x_wrf": x_wrf,
        "hours": hours,
        "dyn_feats": dyn_feats,
    }


def compute_norm_stats(
    x_gfs: np.ndarray,
    x_wrf: np.ndarray,
    anchor_pred: np.ndarray,
    Y: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute channel-wise normalization statistics strictly on training samples."""
    gfs_mean = x_gfs.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    gfs_std = np.maximum(x_gfs.std(axis=(0, 2, 3), keepdims=True), 1e-5).astype(np.float32)

    wrf_mean = x_wrf.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    wrf_std = np.maximum(x_wrf.std(axis=(0, 2, 3), keepdims=True), 1e-5).astype(np.float32)

    anchor_ch = anchor_pred.transpose(0, 3, 1, 2).astype(np.float32)
    anc_mean = anchor_ch.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    anc_std = np.maximum(anchor_ch.std(axis=(0, 2, 3), keepdims=True), 1e-5).astype(np.float32)

    resid = np.asarray(Y, dtype=np.float32) - np.asarray(anchor_pred, dtype=np.float32)
    resid_sd = np.maximum(resid.std(axis=(0, 1, 2)), 1e-4).astype(np.float32)

    return {
        "gfs_mean": gfs_mean,
        "gfs_std": gfs_std,
        "wrf_mean": wrf_mean,
        "wrf_std": wrf_std,
        "anc_mean": anc_mean,
        "anc_std": anc_std,
        "resid_sd": resid_sd,
    }


# ---------------------------------------------------------------------------
# Unified Checkpoint Inference (models/modelo.pt -> Kaggle & app/)
# ---------------------------------------------------------------------------
def _ensure_repo_on_path() -> None:
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def predict_from_checkpoint(
    ckpt_path: str | Path,
    X: np.ndarray,
    times: Sequence[str],
    static: Dict[str, np.ndarray],
    device: str = "cpu",
    batch_size: int = 64,
) -> np.ndarray:
    """
    Load unified `models/modelo.pt` checkpoint and run full ensemble inference
    (Anchor + MultiScalePixelRidge + all neural families + optional LightGBM stacker).
    Returns physical predictions (N, 70, 35, 4) [RH, T, U, V] with RH clipped to [0, 100].
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for predict_from_checkpoint().")

    _ensure_repo_on_path()
    from train.models_zoo import build_neural_model

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    offsets = tuple(ckpt.get("offsets", OFFSETS_DEFAULT))

    terrain_dict = compute_static_terrain_features(static)
    grid_coords = build_grid_sample_coords(static)
    hours = extract_hours(times)

    rolling_24h = build_24h_rolling_gfs_stats(X, times)
    gfs_thermo = compute_gfs_thermodynamics(X)
    _, dyn_feats = compute_dynamic_wrf_physics(X, static, terrain_dict, hours)

    anchor = PerPixelAffineAnchor.from_dict(ckpt["anchor"])
    anchor_pred = anchor.predict(X, times, static, terrain_dict=terrain_dict, dyn_feats=dyn_feats)

    model_preds: Dict[str, np.ndarray] = {"anchor": anchor_pred}

    if "pixel_ridge" in ckpt and ckpt["pixel_ridge"] is not None:
        ridge = MultiScalePixelRidge.from_dict(ckpt["pixel_ridge"])
        model_preds["pixel_ridge"] = ridge.predict(
            X, times, anchor_pred, rolling_24h=rolling_24h
        )

    neural_entries: List[Dict[str, Any]] = ckpt.get("neural_models", [])
    if neural_entries:
        feats = build_neural_feature_tensors(
            X,
            times,
            static,
            offsets=offsets,
            terrain_dict=terrain_dict,
            rolling_24h=rolling_24h,
            gfs_thermo=gfs_thermo,
            dyn_feats=dyn_feats,
        )
        x_gfs_all = feats["x_gfs"]
        x_wrf_all = feats["x_wrf"]
        anc_t_all = anchor_pred.astype(np.float32)

        dev = torch.device(device)
        n = len(X)
        # Group seed predictions by family name
        family_accum: Dict[str, List[np.ndarray]] = {}
        for entry in neural_entries:
            fam = entry["family"]
            arch = entry["arch"]
            cfg = entry["config"]
            norm_stats = {
                k: (v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float32))
                for k, v in entry["norm_stats"].items()
            }
            model = build_neural_model(
                arch_name=arch,
                config=cfg,
                grid_coords=grid_coords,
                terrain_static=terrain_dict["terrain_stack"],
                norm_stats=norm_stats,
            )
            state_fp32 = {
                k: (v.float() if torch.is_floating_point(v) else v)
                for k, v in entry["state_dict"].items()
            }
            model.load_state_dict(state_fp32, strict=True)
            model.to(dev).eval()

            preds_list = []
            with torch.no_grad():
                for s in range(0, n, batch_size):
                    e = min(s + batch_size, n)
                    xg = torch.from_numpy(x_gfs_all[s:e]).to(dev)
                    xw = torch.from_numpy(x_wrf_all[s:e]).to(dev)
                    xa = torch.from_numpy(anc_t_all[s:e]).to(dev)
                    hr = torch.from_numpy(hours[s:e]).to(dev)
                    out = model(xg, xw, xa, hr)
                    preds_list.append(out.float().cpu().numpy())
            family_accum.setdefault(fam, []).append(np.concatenate(preds_list, axis=0))

        for fam, seed_preds in family_accum.items():
            model_preds[fam] = np.mean(seed_preds, axis=0).astype(np.float32)

    # Optional LightGBM boosters if saved in checkpoint
    lgbm_payload = ckpt.get("lgbm_models")
    if lgbm_payload:
        model_preds["lgbm"] = _predict_lgbm_payload(
            lgbm_payload, X, times, static, terrain_dict, rolling_24h, dyn_feats, anchor_pred
        )

    # Blend predictions according to saved weights (per-variable or per-band)
    blend_cfg = ckpt["blend"]
    model_names: List[str] = blend_cfg["model_names"]
    stack = np.stack([model_preds[m] for m in model_names], axis=0)  # (M, N, 70, 35, 4)

    if blend_cfg.get("mode") == "band":
        # weights: (3_bands, M, 4_vars)
        dem = terrain_dict["dem"]
        bands = blend_cfg["band_edges"]  # e.g. [2500.0, 4200.0]
        w_band = np.asarray(blend_cfg["weights"], dtype=np.float32)
        blended = np.zeros_like(anchor_pred, dtype=np.float32)
        masks = [
            dem < bands[0],
            (dem >= bands[0]) & (dem < bands[1]),
            dem >= bands[1],
        ]
        for b_idx, mask in enumerate(masks):
            w_b = w_band[b_idx][:, None, None, None, :]  # (M, 1, 1, 1, 4)
            contrib = np.sum(stack[:, :, mask, :] * w_band[b_idx][:, None, None, :], axis=0)
            blended[:, mask, :] = contrib
    else:
        w = np.asarray(blend_cfg["weights"], dtype=np.float32)[:, None, None, None, :]  # (M, 1, 1, 1, 4)
        blended = np.sum(stack * w, axis=0)

    return postprocess_predictions(blended)


def build_lgbm_pixel_features(
    X: np.ndarray,
    times: Sequence[str],
    static: Dict[str, np.ndarray],
    terrain_dict: Dict[str, np.ndarray],
    rolling_24h: np.ndarray,
    dyn_feats: np.ndarray,
    anchor_pred: np.ndarray,
    sample_indices: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """
    Build tabular (N*70*35, D_tab) features for LightGBM over physics + 24h GFS + anchor.
    """
    idx_arr = np.arange(len(X)) if sample_indices is None else np.asarray(sample_indices, dtype=np.int64)
    n_sel = len(idx_arr)
    hours = extract_hours(times)[idx_arr].astype(np.float32)
    ang = 2.0 * np.pi * hours / 24.0
    sin_h = np.broadcast_to(np.sin(ang)[:, None, None, None], (n_sel, 70, 35, 1))
    cos_h = np.broadcast_to(np.cos(ang)[:, None, None, None], (n_sel, 70, 35, 1))

    roll_wrf = interpolate_gfs_to_wrf(rolling_24h[idx_arr], static)  # (n_sel, 70, 35, 6)
    dyn_sel = dyn_feats[idx_arr]                                      # (n_sel, 70, 35, 9)
    anc_sel = anchor_pred if len(anchor_pred) == n_sel else anchor_pred[idx_arr]  # (n_sel, 70, 35, 4)

    static_sel = np.stack(
        [
            terrain_dict["dem"],
            terrain_dict["delta_z"],
            terrain_dict["slope"],
            terrain_dict["tpi_7"],
            terrain_dict["tpi_31"],
            terrain_dict["lat_grid"],
            terrain_dict["lon_grid"],
        ],
        axis=-1,
    )[None, :, :, :]
    static_b = np.broadcast_to(static_sel, (n_sel, 70, 35, 7))

    all_feats = np.concatenate(
        [dyn_sel, roll_wrf, anc_sel, static_b, sin_h, cos_h], axis=-1
    ).astype(np.float32)
    return all_feats.reshape(-1, all_feats.shape[-1]), (n_sel, 70, 35)


def _predict_lgbm_payload(
    lgbm_payload: Dict[str, Any],
    X: np.ndarray,
    times: Sequence[str],
    static: Dict[str, np.ndarray],
    terrain_dict: Dict[str, np.ndarray],
    rolling_24h: np.ndarray,
    dyn_feats: np.ndarray,
    anchor_pred: np.ndarray,
) -> np.ndarray:
    import lightgbm as lgb

    tab_x, (n, h, w) = build_lgbm_pixel_features(
        X, times, static, terrain_dict, rolling_24h, dyn_feats, anchor_pred
    )
    out = np.empty((n * h * w, 4), dtype=np.float32)
    for v_idx, v_name in enumerate(VARS):
        boosters = [lgb.Booster(model_str=s) for s in lgbm_payload["boosters"][v_name]]
        pred_resid = np.mean([b.predict(tab_x) for b in boosters], axis=0)
        out[:, v_idx] = anchor_pred[..., v_idx].reshape(-1) + pred_resid.astype(np.float32)
    return out.reshape(n, h, w, 4)


def predict_for_app(
    ckpt_path: str | Path,
    forecast_hours: int = 24,
    static_path: Optional[str | Path] = None,
    cache_path: Optional[str | Path] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    End-to-end live app inference helper using app/gfs_forecast.py + models/modelo.pt.
    Requests past_hours=12 and forecast_hours+6 so bidirectional GFS lags have full context,
    then slices the exact target forecast window.
    """
    app_dir = Path(__file__).resolve().parent
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    from gfs_forecast import get_gfs_forecast

    if static_path is None:
        static_path = app_dir.parent / "data" / "static.npz"
    if not os.path.exists(static_path):
        raise FileNotFoundError(f"Missing static.npz at {static_path}")
    static = dict(np.load(str(static_path)))

    if start_date:
        X, times = get_gfs_forecast(start_date=start_date, end_date=end_date or start_date)
        Y_all = predict_from_checkpoint(ckpt_path, X, times, static, device=device)
        return Y_all, times, static

    X, times = get_gfs_forecast(
        forecast_hours=int(forecast_hours) + 6,
        past_hours=12,
        cache_path=str(cache_path) if cache_path else None,
    )
    Y_all = predict_from_checkpoint(ckpt_path, X, times, static, device=device)
    # Trim the 12 past context hours and trailing buffer to return requested horizon
    start_idx = min(12, max(0, len(times) - forecast_hours))
    end_idx = min(len(times), start_idx + forecast_hours)
    return Y_all[start_idx:end_idx], times[start_idx:end_idx], static

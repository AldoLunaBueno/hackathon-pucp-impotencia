"""
V2 Shared Atmospheric Physics Engine, Clean Physical Base, Compact PixelRidge,
and Unified Dual-Expert Inference Contract for Hackathon IA PUCP 2026.

Integrates empirical discoveries from all team branches + Colab A100/Kaggle feedback:
  - Empirical lapse-rate physical anchor (-3.45 K/km) + hourly residual climatology
    with zero in-sample slope overfitting and zero 23 UTC -> 00 UTC reset bleed.
  - Bidirectional 11-step GFS window (-12..+12h) with exact gap deltas.
  - 32 coarse synoptic GFS channels (Magnus Td, VPD, div/vort, Coast-Amazon & N-S
    contrasts, 2h/6h tendencies, and 24h rolling diurnal amplitude cloud proxy).
  - 22 static 3 km geomorphology channels + 16 dynamic WRF-GFS-Solar-Spinup channels
    (including upwind shelter, downwind blocking, and explicit 00 UTC WRF reset flags).
  - Unified predict_from_checkpoint() & predict_for_app() for Kaggle and live app/.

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
except ImportError:
    torch = None  # type: ignore


VARS: Tuple[str, ...] = ("RH", "T", "U", "V")
THERMO_IDX: Tuple[int, int] = (0, 1)
WIND_IDX: Tuple[int, int] = (2, 3)
OFFICIAL_DENOMS: np.ndarray = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float64)
OFFSETS_V2: Tuple[int, ...] = (-12, -6, -3, -2, -1, 0, 1, 2, 3, 6, 12)
RIDGE_OFFSETS: Tuple[int, ...] = (-6, -3, -1, 0, 1, 3)

GRID_SPACING_M: float = 3000.0
DEFAULT_LAPSE_RATE: float = 3.45  # K/km empirical Andean lapse rate on WRF-GFS delta_z
EPS: float = 1e-6

# 8 compass directions (East ux, North uy, dr, dc) on WRF grid (row 0 = South, col 0 = West)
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
# Metric, time, recency, and post-processing utilities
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
    """Compute official Kaggle Skill Score: 1 - mean_v(RMSE_v / denom_v)."""
    pred_arr = postprocess_predictions(pred).astype(np.float64)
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


def compute_recency_weights(
    times: Sequence[str],
    indices: Optional[np.ndarray] = None,
    alpha: float = 0.0,
) -> np.ndarray:
    """Mild exponential recency weights normalized to mean 1.0."""
    n = len(times) if indices is None else len(indices)
    if alpha <= 0.0:
        return np.ones(n, dtype=np.float32)
    sel_t = [str(times[i]) for i in indices] if indices is not None else [str(t) for t in times]
    ts = pd.to_datetime(sel_t, format="%Y%m%d%H")
    days_from_end = np.asarray((ts.max() - ts).total_seconds(), dtype=np.float64) / 86400.0
    span_days = max(float(days_from_end.max()), 1.0)
    raw = np.exp(-float(alpha) * (days_from_end / span_days))
    return (raw / float(np.mean(raw))).astype(np.float32)


# ---------------------------------------------------------------------------
# Gap-aware temporal windowing & 24h rolling GFS stats
# ---------------------------------------------------------------------------
def nearest_offset_indices_and_deltas(
    times: Sequence[str],
    offsets: Sequence[int] = OFFSETS_V2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each timestamp `t` and hour `offset`, find the closest available timestamp
    stepping monotonically from `offset` toward `0`.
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
                idx = pos.get(cand)
                if idx is not None:
                    found_idx = idx
                    found_dist = step * dist
                    break
            indices[i, j] = found_idx
            actual_deltas[i, j] = float(found_dist) / float(abs(off_int))

    return indices, actual_deltas


def build_24h_rolling_gfs_stats(X: np.ndarray, times: Sequence[str]) -> np.ndarray:
    """
    24h rolling GFS summary per cell over [t-12h, t+12h]:
    [T_amp_24h, T_mean_24h, RH_mean_24h, RH_min_24h, ws_mean_24h, ws_max_24h].
    """
    X_f = np.asarray(X, dtype=np.float32)
    n, h, w, _ = X_f.shape
    ts = pd.to_datetime([str(t) for t in times], format="%Y%m%d%H")
    hours_ns = (ts.astype("int64") // 3_600_000_000_000).to_numpy()

    rh = X_f[..., 0]
    temp = X_f[..., 1]
    ws = np.sqrt(X_f[..., 2] ** 2 + X_f[..., 3] ** 2 + EPS)

    out = np.empty((n, h, w, 6), dtype=np.float32)
    left = 0
    right = 0
    for i in range(n):
        t_cur = hours_ns[i]
        if i == 0 or t_cur >= hours_ns[i - 1]:
            while left < n and hours_ns[left] < t_cur - 12:
                left += 1
            while right < n and hours_ns[right] <= t_cur + 12:
                right += 1
            sl = slice(left, right)
            t_win, rh_win, ws_win = temp[sl], rh[sl], ws[sl]
        else:
            mask = np.abs(hours_ns - t_cur) <= 12
            t_win, rh_win, ws_win = temp[mask], rh[mask], ws[mask]

        out[i, ..., 0] = t_win.max(axis=0) - t_win.min(axis=0)
        out[i, ..., 1] = t_win.mean(axis=0)
        out[i, ..., 2] = rh_win.mean(axis=0)
        out[i, ..., 3] = rh_win.min(axis=0)
        out[i, ..., 4] = ws_win.mean(axis=0)
        out[i, ..., 5] = ws_win.max(axis=0)

    return out


# ---------------------------------------------------------------------------
# Atmospheric thermodynamics & 32-channel coarse synoptic GFS features
# ---------------------------------------------------------------------------
def saturation_vapor_pressure_hpa(temp_k: np.ndarray) -> np.ndarray:
    """Magnus-Tetens saturation vapor pressure (hPa) from temperature in Kelvin."""
    tc = np.clip(temp_k - 273.15, -60.0, 60.0)
    return (6.1094 * np.exp((17.625 * tc) / (tc + 243.04))).astype(np.float32)


def dewpoint_magnus_numpy(temp_k: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Dew point temperature (Kelvin) via Magnus-Tetens."""
    tc = temp_k - 273.15
    rh = np.clip(rh_pct, 1.0, 100.0)
    alpha = np.log(rh / 100.0) + (17.625 * tc) / (243.04 + tc + EPS)
    td_c = (243.04 * alpha) / (17.625 - alpha + EPS)
    return (td_c + 273.15).astype(np.float32)


def compute_gfs_derived_v2(
    X: np.ndarray,
    times: Sequence[str],
    rolling_24h: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Build 32 coarse-grid physical & synoptic channels on GFS (N, 17, 13, 32):
      - 10 thermo/kinematic scalars: td, vpd, e, ws, div, vort, dt_dx, dt_dy, drh_dx, drh_dy
      - 8 temporal tendencies: centered 2h (4) and 6h (4)
      - 4 domain means: mean(RH, T, U, V)
      - 4 synoptic contrasts: Coast-Amazon (E-W) and North-South for T and RH
      - 6 rolling 24h cloud/radiation proxies
    """
    X_f = np.asarray(X, dtype=np.float32)
    rh = X_f[..., 0]
    temp = X_f[..., 1]
    u = X_f[..., 2]
    v = X_f[..., 3]

    td = dewpoint_magnus_numpy(temp, rh)
    es = saturation_vapor_pressure_hpa(temp)
    rh_c = np.clip(rh, 0.5, 100.0)
    e = (rh_c / 100.0) * es
    vpd = es - e
    ws = np.sqrt(u * u + v * v + EPS)

    # GFS row 0 = North (+row = South = -y); col 0 = West (+col = East = +x)
    du_dx = np.gradient(u, axis=2)
    du_dy = -np.gradient(u, axis=1)
    dv_dx = np.gradient(v, axis=2)
    dv_dy = -np.gradient(v, axis=1)
    div = du_dx + dv_dy
    vort = dv_dx - du_dy

    dt_dx = np.gradient(temp, axis=2)
    dt_dy = -np.gradient(temp, axis=1)
    drh_dx = np.gradient(rh, axis=2)
    drh_dy = -np.gradient(rh, axis=1)

    aux_idx, _ = nearest_offset_indices_and_deltas(times, (-3, -1, 1, 3))
    tend_2h = 0.5 * (X_f[aux_idx[:, 2]] - X_f[aux_idx[:, 1]])
    tend_6h = (X_f[aux_idx[:, 3]] - X_f[aux_idx[:, 0]]) / 6.0

    dom_mean = np.broadcast_to(X_f.mean(axis=(1, 2), keepdims=True), X_f.shape)

    # Coast (West, cols :3) vs Amazon (East, cols -3:) and North (rows :3) vs South (rows -3:)
    t_we = temp[:, :, -3:].mean(axis=(1, 2), keepdims=True) - temp[:, :, :3].mean(axis=(1, 2), keepdims=True)
    rh_we = rh[:, :, -3:].mean(axis=(1, 2), keepdims=True) - rh[:, :, :3].mean(axis=(1, 2), keepdims=True)
    t_ns = temp[:, :3, :].mean(axis=(1, 2), keepdims=True) - temp[:, -3:, :].mean(axis=(1, 2), keepdims=True)
    rh_ns = rh[:, :3, :].mean(axis=(1, 2), keepdims=True) - rh[:, -3:, :].mean(axis=(1, 2), keepdims=True)

    syn_contrasts = np.stack(
        [
            np.broadcast_to(t_we, temp.shape),
            np.broadcast_to(rh_we, rh.shape),
            np.broadcast_to(t_ns, temp.shape),
            np.broadcast_to(rh_ns, rh.shape),
        ],
        axis=-1,
    )

    if rolling_24h is None:
        rolling_24h = build_24h_rolling_gfs_stats(X_f, times)

    scalars = np.stack([td, vpd, e, ws, div, vort, dt_dx, dt_dy, drh_dx, drh_dy], axis=-1)
    return np.concatenate([scalars, tend_2h, tend_6h, dom_mean, syn_contrasts, rolling_24h], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Spatial interpolation & 3 km Geomorphology (22 channels)
# ---------------------------------------------------------------------------
def build_grid_sample_coords(static: Dict[str, np.ndarray]) -> np.ndarray:
    """Normalized [-1, 1] grid coordinates (1, 70, 35, 2) for PyTorch F.grid_sample."""
    glat = np.asarray(static["gfs_lats"], dtype=np.float32)
    glon = np.asarray(static["gfs_lons"], dtype=np.float32)
    wlat = np.asarray(static["wrf_lats"], dtype=np.float32)
    wlon = np.asarray(static["wrf_lons"], dtype=np.float32)
    lat_grid, lon_grid = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (lat_grid - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (lon_grid - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    return np.stack([gx, gy], axis=-1)[None].astype(np.float32)


def interpolate_gfs_to_wrf(X_any: np.ndarray, static: Dict[str, np.ndarray]) -> np.ndarray:
    """Vectorized bilinear interpolation GFS (..., 17, 13, C) -> WRF (..., 70, 35, C)."""
    arr = np.asarray(X_any, dtype=np.float32)
    lead_shape = arr.shape[:-3]
    arr_flat = arr.reshape((-1,) + arr.shape[-3:])

    glat = np.asarray(static["gfs_lats"], dtype=np.float64)
    glon = np.asarray(static["gfs_lons"], dtype=np.float64)
    wlat = np.asarray(static["wrf_lats"], dtype=np.float64)
    wlon = np.asarray(static["wrf_lons"], dtype=np.float64)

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


def _box_smooth_2d(arr: np.ndarray, k: int) -> np.ndarray:
    """Exact O(HW) 2D box filter with edge padding in float64 precision."""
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


def _local_std_2d(arr: np.ndarray, k: int = 5) -> np.ndarray:
    mean = _box_smooth_2d(arr, k)
    mean_sq = _box_smooth_2d(arr * arr, k)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0) + EPS).astype(np.float32)


def compute_winstral_shelter(
    dem: np.ndarray,
    radii: Tuple[int, ...] = (1, 2, 4, 8, 12),
    dx_m: float = GRID_SPACING_M,
) -> np.ndarray:
    """Winstral directional topographic exposure/shelter index Sx (8, 70, 35) in radians."""
    dem_f = np.asarray(dem, dtype=np.float32)
    h, w = dem_f.shape
    rr = np.arange(h)[:, None]
    cc = np.arange(w)[None, :]
    shelter = np.empty((len(_COMPASS_DIRS), h, w), dtype=np.float32)

    for k, (_, _, dr, dc) in enumerate(_COMPASS_DIRS):
        step_m = dx_m * np.hypot(dr, dc)
        max_angle = np.full((h, w), -np.pi / 2.0, dtype=np.float32)
        for s in radii:
            r_idx = np.clip(rr + s * dr, 0, h - 1)
            c_idx = np.clip(cc + s * dc, 0, w - 1)
            angle = np.arctan2(dem_f[r_idx, c_idx] - dem_f, s * step_m)
            max_angle = np.maximum(max_angle, angle)
        shelter[k] = max_angle
    return shelter


def compute_static_terrain_features(static: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Build 22 standardized 3 km static geomorphology channels + raw physical arrays:
      0: dem, 1..4: delta_z (9, 3, 15, 31), 5: dz_dx, 6: dz_dy, 7: slope,
      8: cos_aspect, 9: sin_aspect, 10: laplacian, 11: roughness_5,
      12: lat_grid, 13: lon_grid, 14..21: shelter_8dir[0..7].
    """
    dem = np.asarray(static["dem"], dtype=np.float32)
    wlat = np.asarray(static["wrf_lats"], dtype=np.float32)
    wlon = np.asarray(static["wrf_lons"], dtype=np.float32)
    lat_grid, lon_grid = np.meshgrid(wlat, wlon, indexing="ij")

    dem_27km = _box_smooth_2d(dem, 9)
    delta_z_9 = (dem - dem_27km).astype(np.float32)
    delta_z_3 = (dem - _box_smooth_2d(dem, 3)).astype(np.float32)
    delta_z_15 = (dem - _box_smooth_2d(dem, 15)).astype(np.float32)
    delta_z_31 = (dem - _box_smooth_2d(dem, 31)).astype(np.float32)

    # Physical gradients in m/m (rise / run); row 0 = South (+row = North)
    dz_dy = (np.gradient(dem, axis=0) / GRID_SPACING_M).astype(np.float32)
    dz_dx = (np.gradient(dem, axis=1) / GRID_SPACING_M).astype(np.float32)
    slope = np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + EPS).astype(np.float32)
    cos_aspect = (dz_dx / (slope + EPS)).astype(np.float32)
    sin_aspect = (dz_dy / (slope + EPS)).astype(np.float32)

    laplacian = (np.gradient(dz_dx, axis=1) + np.gradient(dz_dy, axis=0)).astype(np.float32)
    roughness_5 = _local_std_2d(dem, 5)
    shelter_8dir = compute_winstral_shelter(dem)

    raw_stack = np.concatenate(
        [
            np.stack(
                [
                    dem, delta_z_9, delta_z_3, delta_z_15, delta_z_31,
                    dz_dx, dz_dy, slope, cos_aspect, sin_aspect,
                    laplacian, roughness_5, lat_grid, lon_grid,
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
        "terrain_stack": terrain_stack,                 # (22, 70, 35)
        "dem": dem,
        "delta_z_km": (delta_z_9 / 1000.0).astype(np.float32),
        "dz_dx": dz_dx,
        "dz_dy": dz_dy,
        "shelter_8dir": shelter_8dir,
        "lat_grid": lat_grid.astype(np.float32),
        "lon_grid": lon_grid.astype(np.float32),
    }


def compute_physical_anchor(
    X_t: np.ndarray,
    static: Dict[str, np.ndarray],
    terrain_dict: Dict[str, np.ndarray],
    lapse_rate_k_per_km: float = DEFAULT_LAPSE_RATE,
) -> np.ndarray:
    """
    Zero-parameter drift-resistant physical anchor (N, 70, 35, 4):
    bilinear GFS interpolation with empirical lapse-rate adjustment on T.
    """
    interp = interpolate_gfs_to_wrf(X_t, static)
    anchor = interp.copy()
    anchor[..., 0] = np.clip(anchor[..., 0], 0.0, 100.0)
    anchor[..., 1] = anchor[..., 1] - float(lapse_rate_k_per_km) * terrain_dict["delta_z_km"][None, :, :]
    return anchor.astype(np.float32)


def compute_dynamic_wrf_physics_v2(
    X_t: np.ndarray,
    static: Dict[str, np.ndarray],
    terrain_dict: Dict[str, np.ndarray],
    hours: np.ndarray,
    lapse_rate_k_per_km: float = DEFAULT_LAPSE_RATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 3 km physical anchor (N, 70, 35, 4) and 16 O(1)-scaled dynamic interaction
    channels (N, 16, 70, 35):
      0..3:  RH_i, T_i, U_i, V_i (scaled)
      4:     T_adiabatic (scaled)
      5..7:  upslope (w_oro), cross_slope (v_cross), wind_speed
      8..10: solar_elev, solar_ew, solar_forcing (RH-attenuated)
      11..12: upwind_shelter, downwind_block (Winstral projections)
      13..15: is_00utc, exp(-hour/3.0), is_01_02utc (WRF daily cold-start spin-up indicators)
    """
    interp = interpolate_gfs_to_wrf(X_t, static)
    rh = interp[..., 0]
    temp = interp[..., 1]
    u = interp[..., 2]
    v = interp[..., 3]

    delta_z_km = terrain_dict["delta_z_km"][None, :, :]
    t_adiab = (temp - float(lapse_rate_k_per_km) * delta_z_km).astype(np.float32)

    anchor = np.stack([np.clip(rh, 0.0, 100.0), t_adiab, u, v], axis=-1).astype(np.float32)

    dz_dx = terrain_dict["dz_dx"][None, :, :]
    dz_dy = terrain_dict["dz_dy"][None, :, :]
    upslope = u * dz_dx + v * dz_dy
    cross_slope = -u * dz_dy + v * dz_dx
    ws = np.sqrt(u * u + v * v + 1e-4)

    # Solar geometry for Peru (UTC-5, solar noon ~17 UTC)
    h_f = np.asarray(hours, dtype=np.float32)
    phi = (2.0 * np.pi / 24.0) * (h_f - 17.0)
    sin_phi = np.sin(phi)[:, None, None]
    cos_phi = np.cos(phi)[:, None, None]
    solar_elev = np.broadcast_to(np.maximum(cos_phi, 0.0), rh.shape)
    solar_ew = sin_phi * dz_dx
    solar_forcing = solar_elev * (1.0 - 0.5 * np.clip(rh, 0.0, 100.0) / 100.0)

    # Project 8-direction Winstral shelter onto instantaneous upwind (-u, -v) & downwind (+u, +v)
    u_hat = u / (ws + 1e-4)
    v_hat = v / (ws + 1e-4)
    sh8 = terrain_dict["shelter_8dir"]  # (8, 70, 35)
    up_num = np.zeros_like(u)
    up_den = np.full_like(u, 1e-5)
    dn_num = np.zeros_like(u)
    dn_den = np.full_like(u, 1e-5)
    for k, (ux, uy, _, _) in enumerate(_COMPASS_DIRS):
        ua = np.maximum(0.0, (-u_hat) * ux + (-v_hat) * uy)
        da = np.maximum(0.0, u_hat * ux + v_hat * uy)
        up_num += ua * sh8[k][None, :, :]
        up_den += ua
        dn_num += da * sh8[k][None, :, :]
        dn_den += da
    upwind_shelter = up_num / up_den
    downwind_block = dn_num / dn_den

    # WRF daily re-initialization spin-up indicators (00 UTC = fresh GFS IC)
    is_00 = np.broadcast_to((h_f < 0.5).astype(np.float32)[:, None, None], rh.shape)
    spinup_exp = np.broadcast_to(np.exp(-h_f / 3.0).astype(np.float32)[:, None, None], rh.shape)
    is_01_02 = np.broadcast_to(((h_f >= 0.5) & (h_f <= 2.5)).astype(np.float32)[:, None, None], rh.shape)

    dyn_16 = np.stack(
        [
            (rh - 75.0) / 20.0,
            (temp - 285.0) / 8.0,
            u / 4.0,
            v / 4.0,
            (t_adiab - 285.0) / 8.0,
            upslope * 5.0,
            cross_slope * 5.0,
            ws / 4.0,
            solar_elev,
            solar_ew * 10.0,
            solar_forcing,
            upwind_shelter * 3.0,
            downwind_block * 3.0,
            is_00,
            spinup_exp,
            is_01_02,
        ],
        axis=1,  # (N, 16, 70, 35)
    ).astype(np.float32)

    return anchor, dyn_16


# ---------------------------------------------------------------------------
# Level-0 Clean Physical Base (Anchor + Hourly Residual Climatology)
# ---------------------------------------------------------------------------
class CleanPhysicalBase:
    """
    Season-robust Level-0 predictor:
        Base(t, r, c) = PhysicalAnchor(X_t, -3.45 K/km) + E_w[Y - Anchor | hour(t)]
    Zero per-pixel slope overfitting and strictly respects the 00 UTC WRF reset boundary.
    """

    def __init__(
        self,
        r_clim: Optional[np.ndarray] = None,
        lapse_rate_k_per_km: float = DEFAULT_LAPSE_RATE,
    ) -> None:
        self.r_clim = r_clim  # (24, 70, 35, 4) float32
        self.lapse_rate_k_per_km = float(lapse_rate_k_per_km)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        times: Sequence[str],
        static: Dict[str, np.ndarray],
        terrain_dict: Optional[Dict[str, np.ndarray]] = None,
        anchor: Optional[np.ndarray] = None,
        recency_alpha: float = 0.0,
    ) -> "CleanPhysicalBase":
        if terrain_dict is None:
            terrain_dict = compute_static_terrain_features(static)
        if anchor is None:
            anchor = compute_physical_anchor(X, static, terrain_dict, self.lapse_rate_k_per_km)
        resid = (np.asarray(Y, dtype=np.float32) - anchor).astype(np.float32)
        hours = extract_hours(times)
        sw = compute_recency_weights(times, indices=None, alpha=recency_alpha)
        r_clim = np.zeros((24,) + Y.shape[1:], dtype=np.float32)
        global_mean = np.average(resid, axis=0, weights=sw).astype(np.float32)
        for h in range(24):
            mask = hours == h
            if np.any(mask):
                r_clim[h] = np.average(resid[mask], axis=0, weights=sw[mask]).astype(np.float32)
            else:
                r_clim[h] = global_mean
        self.r_clim = r_clim
        return self

    def predict(
        self,
        X: np.ndarray,
        times: Sequence[str],
        static: Dict[str, np.ndarray],
        terrain_dict: Optional[Dict[str, np.ndarray]] = None,
        anchor: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.r_clim is not None
        if terrain_dict is None:
            terrain_dict = compute_static_terrain_features(static)
        if anchor is None:
            anchor = compute_physical_anchor(X, static, terrain_dict, self.lapse_rate_k_per_km)
        hours = extract_hours(times)
        return (anchor + self.r_clim[hours]).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        assert self.r_clim is not None
        return {
            "r_clim": self.r_clim.astype(np.float32),
            "lapse_rate_k_per_km": self.lapse_rate_k_per_km,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CleanPhysicalBase":
        rc = d["r_clim"].detach().cpu().numpy() if hasattr(d["r_clim"], "detach") else d["r_clim"]
        return cls(
            r_clim=np.asarray(rc, dtype=np.float32),
            lapse_rate_k_per_km=float(d.get("lapse_rate_k_per_km", DEFAULT_LAPSE_RATE)),
        )


# ---------------------------------------------------------------------------
# Family D: Compact Global Synoptic MultiScalePixelRidge (~5.5 MB fp16)
# ---------------------------------------------------------------------------
class MultiScalePixelRidge:
    """
    Parallel linear/RFF synoptic-to-pixel predictor trained on (Y - CleanPhysicalBase).
    Compact footprint (~5.5 MB in fp16) with uncorrelated global-to-pixel errors.
    """

    def __init__(
        self,
        n_pca: int = 96,
        n_rff: int = 96,
        n_inter: int = 32,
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
        self.pca_components: Optional[np.ndarray] = None
        self.rff_omega: Optional[np.ndarray] = None
        self.rff_bias: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None
        self.best_alphas: Optional[List[float]] = None

    @staticmethod
    def _extract_synoptic_matrix(
        X: np.ndarray,
        times: Sequence[str],
        rolling_24h: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        idx, _ = nearest_offset_indices_and_deltas(times, RIDGE_OFFSETS)
        frames = X[idx]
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
        z = syn_n @ self.pca_components

        hours = extract_hours(times).astype(np.float32)
        ang1 = 2.0 * np.pi * hours / 24.0
        ang2 = 2.0 * np.pi * hours / 12.0
        ang3 = 2.0 * np.pi * hours / 8.0
        is_00 = (hours < 0.5).astype(np.float32)
        h_basis = np.stack(
            [
                np.ones_like(hours),
                is_00,
                np.sin(ang1), np.cos(ang1),
                np.sin(ang2), np.cos(ang2),
                np.sin(ang3), np.cos(ang3),
            ],
            axis=1,
        ).astype(np.float32)

        k_inter = min(self.n_inter, z.shape[1])
        inter = (h_basis[:, 1:6, None] * z[:, None, :k_inter]).reshape(len(hours), -1)
        rff = np.sqrt(2.0 / float(self.n_rff)) * np.cos(z @ self.rff_omega + self.rff_bias)
        return np.concatenate([h_basis, z, inter, rff], axis=1).astype(np.float32)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        times: Sequence[str],
        base_pred: np.ndarray,
        rolling_24h: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
        alphas: Sequence[float] = (100.0, 300.0, 1000.0, 3000.0, 8000.0),
    ) -> "MultiScalePixelRidge":
        syn = self._extract_synoptic_matrix(X, times, rolling_24h=rolling_24h).astype(np.float64)
        self.syn_mean = syn.mean(axis=0).astype(np.float32)
        self.syn_std = np.maximum(syn.std(axis=0), 1e-5).astype(np.float32)
        syn_n = (syn - self.syn_mean) / self.syn_std

        n, d_syn = syn_n.shape
        k_pca = max(2, min(self.n_pca, n - 2, d_syn))
        if n <= d_syn:
            gram = (syn_n @ syn_n.T) / float(n)
            eigvals, eigvecs = np.linalg.eigh(gram)
            order = np.argsort(eigvals)[::-1][:k_pca]
            s_vals = np.sqrt(np.maximum(eigvals[order] * n, 1e-10))
            comps = (syn_n.T @ eigvecs[:, order]) / s_vals[None, :]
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
        resid = np.asarray(Y, dtype=np.float64) - np.asarray(base_pred, dtype=np.float64)
        n_pix = resid.shape[1] * resid.shape[2]
        n_vars = resid.shape[3]
        R = resid.reshape(n, n_pix, n_vars)

        if sample_weights is None:
            sw = np.ones(n, dtype=np.float64)
        else:
            sw = np.asarray(sample_weights, dtype=np.float64)
            sw = sw * (n / np.maximum(sw.sum(), 1e-8))

        val_cut = int(n * 0.85)
        use_tune = (n - val_cut) >= 12 and val_cut >= 30
        d_feat = F.shape[1]
        W_out = np.empty((d_feat, n_pix, n_vars), dtype=np.float32)
        chosen_alphas: List[float] = []

        if use_tune:
            F_tr, F_va = F[:val_cut], F[val_cut:]
            Fw_tr = F_tr * sw[:val_cut, None]
            eig_vals_tr, eig_vecs_tr = np.linalg.eigh(Fw_tr.T @ F_tr)
            for v in range(n_vars):
                rhs_tr = eig_vecs_tr.T @ (Fw_tr.T @ R[:val_cut, :, v])
                y_va = R[val_cut:, :, v]
                best_a, best_mse = float(alphas[len(alphas) // 2]), float("inf")
                for a in alphas:
                    inv_d = 1.0 / np.maximum(eig_vals_tr + float(a), 1e-8)
                    w_cand = eig_vecs_tr @ (inv_d[:, None] * rhs_tr)
                    mse = float(np.mean((F_va @ w_cand - y_va) ** 2))
                    if mse < best_mse:
                        best_mse, best_a = mse, float(a)
                chosen_alphas.append(best_a)
        else:
            chosen_alphas = [float(alphas[len(alphas) // 2])] * n_vars

        Fw = F * sw[:, None]
        eig_vals, eig_vecs = np.linalg.eigh(Fw.T @ F)
        for v in range(n_vars):
            rhs = eig_vecs.T @ (Fw.T @ R[:, :, v])
            inv_d = 1.0 / np.maximum(eig_vals + chosen_alphas[v], 1e-8)
            W_out[:, :, v] = (eig_vecs @ (inv_d[:, None] * rhs)).astype(np.float32)

        self.W = W_out.reshape(d_feat, n_pix * n_vars)
        self.best_alphas = chosen_alphas
        return self

    def predict(
        self,
        X: np.ndarray,
        times: Sequence[str],
        base_pred: np.ndarray,
        rolling_24h: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.W is not None
        F = self._build_design_matrix(X, times, rolling_24h=rolling_24h)
        resid_pred = (F @ self.W).reshape(base_pred.shape).astype(np.float32)
        return (np.asarray(base_pred, dtype=np.float32) + resid_pred).astype(np.float32)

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
        def _np(v: Any) -> np.ndarray:
            arr = v.detach().cpu().numpy() if hasattr(v, "detach") else v
            return np.asarray(arr, dtype=np.float32)
        obj.syn_mean = _np(d["syn_mean"])
        obj.syn_std = _np(d["syn_std"])
        obj.pca_components = _np(d["pca_components"])
        obj.rff_omega = _np(d["rff_omega"])
        obj.rff_bias = _np(d["rff_bias"])
        obj.W = _np(d["W_fp16"] if "W_fp16" in d else d["W"])
        return obj


# ---------------------------------------------------------------------------
# V2 Neural Feature Bundle & Normalization Stats
# ---------------------------------------------------------------------------
def build_v2_arrays(
    X: np.ndarray,
    times: Sequence[str],
    static: Dict[str, np.ndarray],
    offsets: Sequence[int] = OFFSETS_V2,
    terrain_dict: Optional[Dict[str, np.ndarray]] = None,
    lapse_rate_k_per_km: float = DEFAULT_LAPSE_RATE,
) -> Dict[str, np.ndarray]:
    """
    Precompute all V2 arrays for training or inference:
      seq      : (N, T=11, 17, 13, 4) raw GFS window
      deltas   : (N, T=11) gap continuity deltas
      derived  : (N, 32, 17, 13) synoptic/thermo/24h GFS channels
      dyn_wrf  : (N, 16, 70, 35) dynamic GFS x Topo x Solar x Spinup channels
      anchor   : (N, 70, 35, 4) physical anchor (-3.45 K/km)
      rolling  : (N, 17, 13, 6) 24h rolling GFS stats (for PixelRidge)
      hours    : (N,) int64 UTC hours
    """
    X_f = np.asarray(X, dtype=np.float32)
    if terrain_dict is None:
        terrain_dict = compute_static_terrain_features(static)
    hours = extract_hours(times)

    idx, deltas = nearest_offset_indices_and_deltas(times, offsets)
    seq = X_f[idx].astype(np.float32)
    rolling = build_24h_rolling_gfs_stats(X_f, times)
    derived_nhwc = compute_gfs_derived_v2(X_f, times, rolling_24h=rolling)
    derived = derived_nhwc.transpose(0, 3, 1, 2).astype(np.float32)
    anchor, dyn_wrf = compute_dynamic_wrf_physics_v2(
        X_f, static, terrain_dict, hours, lapse_rate_k_per_km=lapse_rate_k_per_km
    )

    return {
        "seq": seq,
        "deltas": deltas,
        "derived": derived,
        "dyn_wrf": dyn_wrf,
        "anchor": anchor,
        "rolling": rolling,
        "hours": hours,
    }


def compute_v2_fold_stats(
    X_trn: np.ndarray,
    derived_trn: np.ndarray,
    Y_trn: np.ndarray,
    base_trn: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute normalization statistics strictly from training split."""
    mu_x = X_trn.mean(axis=(0, 1, 2)).astype(np.float32)
    sd_x = np.maximum(X_trn.std(axis=(0, 1, 2)), 1e-5).astype(np.float32)

    mu_der = derived_trn.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    sd_der = np.maximum(derived_trn.std(axis=(0, 2, 3), keepdims=True), 1e-5).astype(np.float32)

    resid = np.asarray(Y_trn, dtype=np.float32) - np.asarray(base_trn, dtype=np.float32)
    res_sd = np.maximum(resid.std(axis=(0, 1, 2)), 1e-4).astype(np.float32)
    return {
        "mu_x": mu_x,
        "sd_x": sd_x,
        "mu_der": mu_der,
        "sd_der": sd_der,
        "res_sd": res_sd,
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
    Load unified V2 checkpoint (`models/modelo.pt`) and run full dual-expert ensemble
    inference on (N, 17, 13, 4) GFS inputs. Returns (N, 70, 35, 4) [RH, T, U, V].
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for predict_from_checkpoint().")

    _ensure_repo_on_path()
    from train.models_zoo import build_expert_model

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    offsets = tuple(ckpt.get("offsets", OFFSETS_V2))
    lapse_rate = float(ckpt.get("lapse_rate_k_per_km", DEFAULT_LAPSE_RATE))

    terrain_dict = compute_static_terrain_features(static)
    grid_coords = build_grid_sample_coords(static)
    arrays = build_v2_arrays(
        X, times, static, offsets=offsets, terrain_dict=terrain_dict, lapse_rate_k_per_km=lapse_rate
    )
    hours = arrays["hours"]

    phys_base = CleanPhysicalBase.from_dict(ckpt["phys_base"])
    base_pred = phys_base.predict(X, times, static, terrain_dict=terrain_dict, anchor=arrays["anchor"])

    model_preds: Dict[str, np.ndarray] = {"phys_base": base_pred}

    if ckpt.get("pixel_ridge") is not None:
        ridge = MultiScalePixelRidge.from_dict(ckpt["pixel_ridge"])
        model_preds["pixel_ridge"] = ridge.predict(X, times, base_pred, rolling_24h=arrays["rolling"])

    expert_entries: List[Dict[str, Any]] = ckpt.get("expert_members", [])
    if expert_entries:
        dev = torch.device(device)
        n = len(X)
        stats = {
            k: (v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float32))
            for k, v in ckpt["norm_stats"].items()
        }
        mu_x = torch.from_numpy(stats["mu_x"]).to(dev)
        sd_x = torch.from_numpy(stats["sd_x"]).to(dev)
        mu_der = torch.from_numpy(stats["mu_der"]).to(dev)
        sd_der = torch.from_numpy(stats["sd_der"]).to(dev)
        res_sd_t = stats["res_sd"][list(THERMO_IDX)]
        res_sd_w = stats["res_sd"][list(WIND_IDX)]

        family_accum: Dict[str, List[np.ndarray]] = {}
        for entry in expert_entries:
            fam = entry["family"]
            cfg = entry["config"]

            m_t = build_expert_model(fam, "thermo", cfg, grid_coords, terrain_dict["terrain_stack"])
            m_t.load_state_dict(
                {k: (v.float() if torch.is_floating_point(v) else v) for k, v in entry["thermo_state"].items()},
                strict=True,
            )
            m_t.to(dev).eval()

            m_w = build_expert_model(fam, "wind", cfg, grid_coords, terrain_dict["terrain_stack"])
            m_w.load_state_dict(
                {k: (v.float() if torch.is_floating_point(v) else v) for k, v in entry["wind_state"].items()},
                strict=True,
            )
            m_w.to(dev).eval()

            p_t_list, p_w_list = [], []
            with torch.no_grad():
                for s in range(0, n, batch_size):
                    e = min(s + batch_size, n)
                    seq_b = (torch.from_numpy(arrays["seq"][s:e]).to(dev) - mu_x) / sd_x
                    der_b = (torch.from_numpy(arrays["derived"][s:e]).to(dev) - mu_der) / sd_der
                    dyn_b = torch.from_numpy(arrays["dyn_wrf"][s:e]).to(dev)
                    hr_b = torch.from_numpy(hours[s:e]).to(dev)

                    out_t, _ = m_t(seq_b, der_b, dyn_b, hr_b)
                    out_w = m_w(seq_b, der_b, dyn_b, hr_b)
                    p_t_list.append(out_t.float().cpu().numpy())
                    p_w_list.append(out_w.float().cpu().numpy())

            pred_t = base_pred[..., list(THERMO_IDX)] + np.concatenate(p_t_list, axis=0) * res_sd_t
            pred_w = base_pred[..., list(WIND_IDX)] + np.concatenate(p_w_list, axis=0) * res_sd_w
            family_accum.setdefault(fam, []).append(np.concatenate([pred_t, pred_w], axis=-1).astype(np.float32))
            del m_t, m_w

        for fam, plist in family_accum.items():
            model_preds[fam] = np.mean(plist, axis=0).astype(np.float32)

    blend_cfg = ckpt["blend"]
    model_names: List[str] = blend_cfg["model_names"]
    stack = np.stack([model_preds[m] for m in model_names], axis=0)  # (M, N, 70, 35, 4)

    if blend_cfg.get("mode") == "hour00_split":
        w_00 = np.asarray(blend_cfg["weights_00"], dtype=np.float32)[:, None, None, None, :]
        w_other = np.asarray(blend_cfg["weights_other"], dtype=np.float32)[:, None, None, None, :]
        is_00 = (hours == 0)
        blended = np.sum(stack * w_other, axis=0)
        if np.any(is_00):
            blended[is_00] = np.sum(stack[:, is_00] * w_00, axis=0)
    else:
        w = np.asarray(blend_cfg["weights"], dtype=np.float32)[:, None, None, None, :]
        blended = np.sum(stack * w, axis=0)

    return postprocess_predictions(blended)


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
    Requests past_hours=12 and forecast_hours+12 to cover bidirectional [-12..+12h].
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
        forecast_hours=int(forecast_hours) + 12,
        past_hours=12,
        cache_path=str(cache_path) if cache_path else None,
    )
    Y_all = predict_from_checkpoint(ckpt_path, X, times, static, device=device)
    start_idx = min(12, max(0, len(times) - forecast_hours))
    end_idx = min(len(times), start_idx + forecast_hours)
    return Y_all[start_idx:end_idx], times[start_idx:end_idx], static

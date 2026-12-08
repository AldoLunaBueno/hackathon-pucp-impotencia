from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import EVAL_HOURS_UTC, OFFICIAL_DENOMS, PlanConfig, VARS
from .physics import compute_gfs_derived_features, compute_physical_anchor


def extract_utc_hours(times: np.ndarray) -> np.ndarray:
    return np.array([int(str(t)[-2:]) for t in times], dtype=np.int64)


def official_eval_mask(times: np.ndarray) -> np.ndarray:
    hours = extract_utc_hours(times)
    return np.isin(hours, EVAL_HOURS_UTC)


def nearest_offset_indices(times: np.ndarray, offsets: Sequence[int]) -> np.ndarray:
    """
    For each timestamp i and hour offset k, find index of timestamp + k hours.
    If missing due to gaps or boundaries, step monotonically toward k=0.
    """
    ts = pd.to_datetime(times.astype(str), format="%Y%m%d%H")
    pos = {timestamp: i for i, timestamp in enumerate(ts)}
    out = np.empty((len(ts), len(offsets)), dtype=np.int64)
    for i, timestamp in enumerate(ts):
        for j, offset in enumerate(offsets):
            step = 1 if offset > 0 else -1
            found = i
            for dist in range(abs(int(offset)), -1, -1):
                candidate = timestamp + pd.Timedelta(hours=step * dist)
                idx = pos.get(candidate)
                if idx is not None:
                    found = idx
                    break
            out[i, j] = found
    return out


def build_temporal_inputs(
    x_gfs: np.ndarray,
    times: np.ndarray,
    offsets: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct temporal GFS sequence (N, T, 17, 13, 4) and derived GFS maps (N, 17, 13, 25).
    """
    offset_idx = nearest_offset_indices(times, offsets)
    seq = x_gfs[offset_idx].astype(np.float32)

    aux_idx = nearest_offset_indices(times, (-3, -1, 1, 3))
    derived = compute_gfs_derived_features(
        x_gfs,
        idx_m1=aux_idx[:, 1],
        idx_p1=aux_idx[:, 2],
        idx_m3=aux_idx[:, 0],
        idx_p3=aux_idx[:, 3],
    )
    return seq, derived


def compute_residual_climatology(
    y_true: np.ndarray,
    anchor: np.ndarray,
    times: np.ndarray,
    sample_weights: np.ndarray = None,
) -> np.ndarray:
    """
    Compute hourly per-pixel weighted mean residual E[Y - anchor | hour] of shape (24, 70, 35, 4).
    """
    residual = y_true - anchor
    hours = extract_utc_hours(times)
    w = np.ones(len(times), dtype=np.float32) if sample_weights is None else sample_weights.astype(np.float32)
    r_clim = np.zeros((24,) + y_true.shape[1:], dtype=np.float32)
    global_mean = np.average(residual, axis=0, weights=w).astype(np.float32)
    for h in range(24):
        mask = hours == h
        if np.any(mask):
            r_clim[h] = np.average(residual[mask], axis=0, weights=w[mask]).astype(np.float32)
        else:
            r_clim[h] = global_mean
    return r_clim


def build_purged_temporal_splits(
    times: np.ndarray,
    mode: str,
    n_folds: int = 4,
    purge_hours: int = 24,
    holdout_start: str = "2024061600",
) -> List[Tuple[np.ndarray, np.ndarray, str]]:
    """
    Generate leakage-free temporal train/val splits with a purge gap around validation blocks.

    Returns list of (train_indices, val_indices, fold_name).
    """
    ts = pd.to_datetime(times.astype(str), format="%Y%m%d%H")
    purge_delta = pd.Timedelta(hours=int(purge_hours))
    all_idx = np.arange(len(times), dtype=np.int64)

    if mode == "holdout":
        val_mask = times.astype(str) >= holdout_start
        val_idx = all_idx[val_mask]
        val_start_ts = ts[val_idx[0]]
        trn_mask = ts <= (val_start_ts - purge_delta)
        trn_idx = all_idx[trn_mask]
        return [(trn_idx, val_idx, "holdout_jun")]

    # Contiguous temporal blocks matching ~1 month test horizon
    splits: List[Tuple[np.ndarray, np.ndarray, str]] = []
    block_edges = np.linspace(0, len(times), n_folds + 1, dtype=np.int64)
    for f in range(n_folds):
        start, end = int(block_edges[f]), int(block_edges[f + 1])
        val_idx = all_idx[start:end]
        t_start = ts[val_idx[0]]
        t_end = ts[val_idx[-1]]
        trn_mask = (ts <= (t_start - purge_delta)) | (ts >= (t_end + purge_delta))
        trn_idx = all_idx[trn_mask]
        splits.append((trn_idx, val_idx, f"fold{f}"))
    return splits


def compute_recency_weights(times: np.ndarray, indices: np.ndarray, alpha: float) -> np.ndarray:
    """
    Compute mild exponential recency sample weights normalized to mean 1.0.
    alpha=0.0 produces exact uniform weights.
    """
    if alpha <= 0.0:
        return np.ones(len(indices), dtype=np.float32)
    ts = pd.to_datetime(times[indices].astype(str), format="%Y%m%d%H")
    days_from_end = np.asarray((ts.max() - ts).total_seconds(), dtype=np.float64) / 86400.0
    span_days = max(float(days_from_end.max()), 1.0)
    raw = np.exp(-float(alpha) * (days_from_end / span_days))
    weights = raw / float(np.mean(raw))
    return np.asarray(weights, dtype=np.float32)


def compute_fold_stats(
    x_gfs: np.ndarray,
    derived_gfs: np.ndarray,
    y_true: np.ndarray,
    anchor: np.ndarray,
    times: np.ndarray,
    train_idx: np.ndarray,
    config: PlanConfig,
) -> Dict[str, np.ndarray]:
    """Compute normalization statistics and residual climatology strictly from train_idx."""
    x_trn = x_gfs[train_idx]
    d_trn = derived_gfs[train_idx]
    y_trn = y_true[train_idx]
    a_trn = anchor[train_idx]
    t_trn = times[train_idx]

    mu_x = x_trn.mean(axis=(0, 1, 2)).astype(np.float32)
    sd_x = np.maximum(x_trn.std(axis=(0, 1, 2)), 1e-6).astype(np.float32)

    mu_derived = d_trn.mean(axis=(0, 1, 2)).astype(np.float32)
    sd_derived = np.maximum(d_trn.std(axis=(0, 1, 2)), 1e-6).astype(np.float32)

    if config.use_residual_climatology:
        rec_w = compute_recency_weights(times, train_idx, config.recency_alpha)
        r_clim = compute_residual_climatology(y_trn, a_trn, t_trn, sample_weights=rec_w)
    else:
        r_clim = np.zeros((24,) + y_trn.shape[1:], dtype=np.float32)

    hours_trn = extract_utc_hours(t_trn)
    target_res = y_trn - (a_trn + r_clim[hours_trn])
    res_sd = np.maximum(target_res.std(axis=(0, 1, 2)), 1e-6).astype(np.float32)

    return {
        "mu_x": mu_x,
        "sd_x": sd_x,
        "mu_derived": mu_derived,
        "sd_derived": sd_derived,
        "r_clim": r_clim,
        "res_sd": res_sd,
    }


def evaluate_official_skill(
    pred: np.ndarray,
    true: np.ndarray,
    times: np.ndarray = None,
    only_3h: bool = True,
) -> Tuple[float, Dict[str, float]]:
    """
    Evaluate exact Kaggle Skill Score using official denominators.
    If times is provided and only_3h=True, scores only 00, 03, ..., 21 UTC.
    """
    if times is not None and only_3h:
        mask = official_eval_mask(times)
        if np.any(mask):
            pred = pred[mask]
            true = true[mask]

    pred_eval = pred.copy()
    pred_eval[..., 0] = np.clip(pred_eval[..., 0], 0.0, 100.0)
    rmse = np.sqrt(np.mean((pred_eval - true) ** 2, axis=(0, 1, 2)))
    per_var = {name: float(val) for name, val in zip(VARS, rmse)}
    ratios = [per_var[name] / OFFICIAL_DENOMS[name] for name in VARS]
    skill = float(1.0 - np.mean(ratios))
    return skill, per_var


def prepare_dataset_arrays(
    x_gfs: np.ndarray,
    times: np.ndarray,
    static_raw: Dict[str, np.ndarray],
    topo_bundle: Dict[str, np.ndarray],
    config: PlanConfig,
) -> Dict[str, np.ndarray]:
    """Precompute temporal sequences, derived GFS features, and physical anchor."""
    seq, derived = build_temporal_inputs(x_gfs, times, config.offsets)
    anchor = compute_physical_anchor(
        x_gfs=x_gfs,
        delta_z_km=topo_bundle["delta_z_km"],
        gfs_lats=static_raw["gfs_lats"],
        gfs_lons=static_raw["gfs_lons"],
        wrf_lats=static_raw["wrf_lats"],
        wrf_lons=static_raw["wrf_lons"],
        lapse_rate_k_per_km=config.lapse_rate_k_per_km,
    )
    hours = extract_utc_hours(times)
    return {
        "seq": seq,
        "derived": derived,
        "anchor": anchor,
        "hours": hours,
    }

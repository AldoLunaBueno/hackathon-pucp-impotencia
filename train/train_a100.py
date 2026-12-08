"""
V2 Colab Pro (A100 GPU) Causal Rolling-Origin Training, Dual-Expert Zoo,
OOF Stacking, and Unified <95 MB Export Pipeline.

Stages:
  --stage stage1      : Causal 3-fold benchmark of CleanPhysicalBase (recency check) + PixelRidge
  --stage stage2      : Causal 3-fold CV of (Thermo + Wind) experts across 3 diverse families + OOF stacking
  --stage full_submit : Multi-seed 100% train refit -> models/modelo.pt (<95 MB) + submission.csv(.zip)
  --stage all         : Run stage1 -> stage2 -> full_submit sequentially
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.downscaler import (
    DEFAULT_LAPSE_RATE,
    OFFICIAL_DENOMS,
    OFFSETS_V2,
    THERMO_IDX,
    VARS,
    WIND_IDX,
    CleanPhysicalBase,
    MultiScalePixelRidge,
    build_grid_sample_coords,
    build_v2_arrays,
    compute_recency_weights,
    compute_skill_score,
    compute_static_terrain_features,
    compute_v2_fold_stats,
    postprocess_predictions,
    predict_from_checkpoint,
)
from train.models_zoo import (
    ModelEMA,
    ThermoPhysicsLoss,
    WindPhysicsLoss,
    build_expert_model,
)


# ---------------------------------------------------------------------------
# File discovery & runtime environment
# ---------------------------------------------------------------------------
def find_data_file(name: str, data_dir: Optional[str] = None) -> Path:
    candidates: List[Path] = []
    if data_dir:
        candidates.append(Path(data_dir) / name)
    candidates.extend([REPO_ROOT / "data" / name, Path.cwd() / "data" / name, Path.cwd() / name])
    for p in candidates:
        if p.exists():
            return p
    for root in ("/kaggle/input", "/content"):
        if os.path.exists(root):
            hits = glob.glob(f"{root}/**/{name}", recursive=True)
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(f"Could not locate official competition file: {name}")


def get_amp_dtype(device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# ---------------------------------------------------------------------------
# Strictly Causal Rolling-Origin Temporal Folds (24h purge, zero future data)
# ---------------------------------------------------------------------------
CAUSAL_FOLD_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("causal_0", "2024051600", "2024060100"),  # May 16-31 (trained strictly <= May 15)
    ("causal_1", "2024060100", "2024061600"),  # Jun 01-15 (trained strictly <= May 31)
    ("causal_2", "2024061600", "2099010100"),  # Jun 16-30 (trained strictly <= Jun 15; primary holdout)
)


def make_causal_rolling_folds(
    times: Sequence[str],
    purge_hours: int = 24,
) -> List[Dict[str, Any]]:
    """
    Expanding-window strictly causal folds: for every validation block, training uses
    ONLY timestamps <= (val_start - purge_hours). Zero future leakage.
    """
    ts = pd.to_datetime([str(t) for t in times], format="%Y%m%d%H")
    t_str = np.asarray([str(t) for t in times])
    purge = pd.Timedelta(hours=int(purge_hours))
    folds: List[Dict[str, Any]] = []

    for name, start_s, end_s in CAUSAL_FOLD_SPECS:
        val_mask = (t_str >= start_s) & (t_str < end_s)
        val_idx = np.flatnonzero(val_mask)
        if val_idx.size == 0:
            continue
        t_val_min = ts[val_idx].min()
        trn_mask = ts <= (t_val_min - purge)
        trn_idx = np.flatnonzero(trn_mask)
        assert ts[trn_idx].max() <= t_val_min - purge, f"Causal leakage detected in {name}!"
        folds.append(
            {
                "name": name,
                "trn_idx": trn_idx,
                "val_idx": val_idx,
                "start": start_s,
                "end": end_s,
            }
        )
    return folds


# ---------------------------------------------------------------------------
# Precomputed V2 Feature Cache
# ---------------------------------------------------------------------------
class FeatureCacheV2:
    def __init__(self, data_dir: Optional[str] = None, lapse_rate: float = DEFAULT_LAPSE_RATE) -> None:
        t0 = time.time()
        tr = np.load(find_data_file("train.npz", data_dir))
        te = np.load(find_data_file("test.npz", data_dir))
        st = np.load(find_data_file("static.npz", data_dir))

        self.X_tr = tr["X"].astype(np.float32)
        self.Y_tr = tr["Y"].astype(np.float32)
        self.t_tr = tr["times"].astype(str)

        self.X_te = te["X"].astype(np.float32)
        self.t_te = te["times"].astype(str)
        self.static = {k: st[k] for k in st.files}
        self.lapse_rate = float(lapse_rate)

        print(
            f"[Data] Train X={self.X_tr.shape}, Y={self.Y_tr.shape} ({self.t_tr[0]}->{self.t_tr[-1]}) | "
            f"Test X={self.X_te.shape} ({self.t_te[0]}->{self.t_te[-1]})"
        )
        assert not np.isnan(self.X_tr).any() and not np.isnan(self.Y_tr).any(), "NaNs in train!"
        assert not np.isnan(self.X_te).any(), "NaNs in test!"

        self.terrain_dict = compute_static_terrain_features(self.static)
        self.grid_coords = build_grid_sample_coords(self.static)

        print("[Features V2] Computing 11-step GFS windows, 32 synoptic ch, 22 topo ch, 16 dyn ch...")
        self.tr_arr = build_v2_arrays(
            self.X_tr, self.t_tr, self.static, offsets=OFFSETS_V2,
            terrain_dict=self.terrain_dict, lapse_rate_k_per_km=self.lapse_rate,
        )
        self.te_arr = build_v2_arrays(
            self.X_te, self.t_te, self.static, offsets=OFFSETS_V2,
            terrain_dict=self.terrain_dict, lapse_rate_k_per_km=self.lapse_rate,
        )

        ts_tr = pd.to_datetime([str(t) for t in self.t_tr], format="%Y%m%d%H")
        pos_tr = {t: i for i, t in enumerate(ts_tr)}
        self.prev_idx_tr = np.array([pos_tr.get(t - pd.Timedelta(hours=1), -1) for t in ts_tr], dtype=np.int64)
        self.next_idx_tr = np.array([pos_tr.get(t + pd.Timedelta(hours=1), -1) for t in ts_tr], dtype=np.int64)

        print(
            f"[Features V2] Ready in {time.time() - t0:.1f}s | "
            f"seq={self.tr_arr['seq'].shape}, derived={self.tr_arr['derived'].shape}, "
            f"dyn_wrf={self.tr_arr['dyn_wrf'].shape}, topo={self.terrain_dict['terrain_stack'].shape}"
        )


# ---------------------------------------------------------------------------
# OOF Persistence & Summary
# ---------------------------------------------------------------------------
def save_oof_bundle(
    work_dir: Path,
    model_name: str,
    val_idx: np.ndarray,
    oof_pred: np.ndarray,
    test_pred: np.ndarray,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    out_dir = work_dir / "oof"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_name}_oof.npz"
    payload: Dict[str, Any] = {
        "val_idx": np.asarray(val_idx, dtype=np.int64),
        "oof_pred": np.asarray(oof_pred, dtype=np.float32),
        "test_pred": np.asarray(test_pred, dtype=np.float32),
    }
    if extra:
        payload.update(extra)
    np.savez_compressed(path, **payload)
    return path


def load_all_oof_bundles(work_dir: Path, extra_oof_dir: Optional[str] = None) -> Dict[str, Dict[str, np.ndarray]]:
    bundles: Dict[str, Dict[str, np.ndarray]] = {}
    search_dirs = [work_dir / "oof"]
    if extra_oof_dir:
        search_dirs.append(Path(extra_oof_dir))
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*_oof.npz")):
            name = p.name.replace("_oof.npz", "")
            data = np.load(p)
            bundles[name] = {k: data[k] for k in data.files}
    return bundles


def evaluate_oof_summary(
    bundles: Dict[str, Dict[str, np.ndarray]],
    cache: FeatureCacheV2,
    folds: List[Dict[str, Any]],
) -> pd.DataFrame:
    jun_val = folds[-1]["val_idx"]
    rows: List[Dict[str, Any]] = []
    for name, b in bundles.items():
        val_idx = b["val_idx"]
        oof_pred = postprocess_predictions(b["oof_pred"])
        res_all = compute_skill_score(oof_pred, cache.Y_tr[val_idx], cache.t_tr[val_idx], only_3h=True)
        in_jun = np.isin(val_idx, jun_val)
        jun_sc = (
            compute_skill_score(oof_pred[in_jun], cache.Y_tr[val_idx[in_jun]], cache.t_tr[val_idx[in_jun]], only_3h=True)["score"]
            if in_jun.any() else float("nan")
        )
        rows.append(
            {
                "model": name,
                "causal_oof_3h": round(res_all["score"], 5),
                "causal2_jun_3h": round(jun_sc, 5),
                "rmse_RH": round(res_all["rmse"]["RH"], 4),
                "rmse_T": round(res_all["rmse"]["T"], 4),
                "rmse_U": round(res_all["rmse"]["U"], 4),
                "rmse_V": round(res_all["rmse"]["V"], 4),
            }
        )
    return pd.DataFrame(rows).sort_values("causal_oof_3h", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage 1: CleanPhysicalBase (recency test) + Compact MultiScalePixelRidge
# ---------------------------------------------------------------------------
def run_stage1(
    cache: FeatureCacheV2,
    folds: List[Dict[str, Any]],
    work_dir: Path,
    recency_override: Optional[float] = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], float]:
    print("\n=== STAGE 1 (Causal): CleanPhysicalBase + Compact MultiScalePixelRidge ===")
    all_val_idx = np.concatenate([f["val_idx"] for f in folds])
    n_val_total = len(all_val_idx)

    # Compare recency_alpha=0.0 vs 0.35 on Causal OOF unless explicitly overridden
    alphas_to_test = [float(recency_override)] if recency_override is not None else [0.0, 0.35]
    best_alpha = alphas_to_test[0]
    best_base_score = -1e9
    best_fold_bases: Dict[str, Dict[str, np.ndarray]] = {}
    best_oof_base = None
    best_te_base = None

    for alpha in alphas_to_test:
        oof_b = np.empty((n_val_total, 70, 35, 4), dtype=np.float32)
        te_bs = []
        fb: Dict[str, Dict[str, np.ndarray]] = {}
        off = 0
        for fold in folds:
            trn_idx, val_idx = fold["trn_idx"], fold["val_idx"]
            base = CleanPhysicalBase(lapse_rate_k_per_km=cache.lapse_rate).fit(
                cache.X_tr[trn_idx], cache.Y_tr[trn_idx], cache.t_tr[trn_idx],
                cache.static, terrain_dict=cache.terrain_dict,
                anchor=cache.tr_arr["anchor"][trn_idx], recency_alpha=alpha,
            )
            b_trn = base.predict(cache.X_tr[trn_idx], cache.t_tr[trn_idx], cache.static, cache.terrain_dict, cache.tr_arr["anchor"][trn_idx])
            b_val = base.predict(cache.X_tr[val_idx], cache.t_tr[val_idx], cache.static, cache.terrain_dict, cache.tr_arr["anchor"][val_idx])
            b_te = base.predict(cache.X_te, cache.t_te, cache.static, cache.terrain_dict, cache.te_arr["anchor"])
            k = len(val_idx)
            oof_b[off : off + k] = b_val
            off += k
            te_bs.append(b_te)
            fb[fold["name"]] = {"base_trn": b_trn, "base_val": b_val, "base_te": b_te}
        sc = compute_skill_score(oof_b, cache.Y_tr[all_val_idx], cache.t_tr[all_val_idx], only_3h=True)["score"]
        print(f"  CleanPhysicalBase (recency_alpha={alpha:.2f}) -> causal_oof_3h={sc:.5f}")
        if sc > best_base_score:
            best_base_score = sc
            best_alpha = alpha
            best_fold_bases = fb
            best_oof_base = oof_b
            best_te_base = np.mean(te_bs, axis=0).astype(np.float32)

    print(f"  -> Selected recency_alpha={best_alpha:.2f} (causal_oof_3h={best_base_score:.5f})")
    save_oof_bundle(work_dir, "phys_base", all_val_idx, best_oof_base, best_te_base)

    # Fit compact MultiScalePixelRidge in parallel on (Y - CleanPhysicalBase)
    oof_ridge = np.empty((n_val_total, 70, 35, 4), dtype=np.float32)
    te_ridge_folds = []
    off = 0
    for fold in folds:
        t0 = time.time()
        fn = fold["name"]
        trn_idx, val_idx = fold["trn_idx"], fold["val_idx"]
        sw = compute_recency_weights(cache.t_tr, trn_idx, alpha=best_alpha)
        ridge = MultiScalePixelRidge(n_pca=96, n_rff=96, n_inter=32).fit(
            cache.X_tr[trn_idx], cache.Y_tr[trn_idx], cache.t_tr[trn_idx],
            base_pred=best_fold_bases[fn]["base_trn"],
            rolling_24h=cache.tr_arr["rolling"][trn_idx],
            sample_weights=sw,
        )
        r_val = ridge.predict(cache.X_tr[val_idx], cache.t_tr[val_idx], best_fold_bases[fn]["base_val"], cache.tr_arr["rolling"][val_idx])
        r_te = ridge.predict(cache.X_te, cache.t_te, best_fold_bases[fn]["base_te"], cache.te_arr["rolling"])
        k = len(val_idx)
        oof_ridge[off : off + k] = r_val
        off += k
        te_ridge_folds.append(r_te)
        sc_r = compute_skill_score(r_val, cache.Y_tr[val_idx], cache.t_tr[val_idx], only_3h=True)["score"]
        print(f"  [{fn}] n_trn={len(trn_idx)} n_val={len(val_idx)} | PixelRidge={sc_r:.5f} (alphas={ridge.best_alphas}) | {time.time() - t0:.1f}s")

    save_oof_bundle(work_dir, "pixel_ridge", all_val_idx, oof_ridge, np.mean(te_ridge_folds, axis=0))

    np.savez(
        work_dir / "fold_bases_cache.npz",
        **{f"{fn}_{k}": v for fn, fd in best_fold_bases.items() for k, v in fd.items()},
    )
    with open(work_dir / "stage1_meta.json", "w", encoding="utf-8") as f:
        json.dump({"best_recency_alpha": best_alpha, "best_base_score": best_base_score}, f, indent=2)
    return best_fold_bases, best_alpha


# ---------------------------------------------------------------------------
# Dual-Expert Training (Thermo & Wind separately, bf16 + best(raw, ema) + GFS noise)
# ---------------------------------------------------------------------------
def _partial_skill_2ch(
    pred_2ch: np.ndarray,
    true_2ch: np.ndarray,
    expert_type: str,
    eval_mask: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, float]]:
    if eval_mask is not None and np.any(eval_mask):
        pred_2ch = pred_2ch[eval_mask]
        true_2ch = true_2ch[eval_mask]
    p = pred_2ch.copy()
    if expert_type == "thermo":
        p[..., 0] = np.clip(p[..., 0], 0.0, 100.0)
        names = ("RH", "T")
        denoms = (OFFICIAL_DENOMS[0], OFFICIAL_DENOMS[1])
    else:
        names = ("U", "V")
        denoms = (OFFICIAL_DENOMS[2], OFFICIAL_DENOMS[3])
    rmse = np.sqrt(np.mean((p - true_2ch) ** 2, axis=(0, 1, 2)))
    per_var = {names[0]: float(rmse[0]), names[1]: float(rmse[1])}
    skill = float(1.0 - 0.5 * (rmse[0] / denoms[0] + rmse[1] / denoms[1]))
    return skill, per_var


@torch.no_grad()
def predict_expert(
    model: nn.Module,
    expert_type: str,
    arrays: Dict[str, np.ndarray],
    base_pred: np.ndarray,
    indices: Optional[np.ndarray],
    stats: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 96,
) -> np.ndarray:
    model.eval()
    var_idx = list(THERMO_IDX if expert_type == "thermo" else WIND_IDX)
    mu_x = torch.from_numpy(stats["mu_x"]).to(device)
    sd_x = torch.from_numpy(stats["sd_x"]).to(device)
    mu_der = torch.from_numpy(stats["mu_der"]).to(device)
    sd_der = torch.from_numpy(stats["sd_der"]).to(device)
    res_sd = stats["res_sd"][var_idx]
    amp_dtype = get_amp_dtype(device)

    idx_arr = np.arange(len(arrays["hours"]), dtype=np.int64) if indices is None else indices
    out_list: List[np.ndarray] = []
    for s in range(0, len(idx_arr), batch_size):
        b = idx_arr[s : s + batch_size]
        seq_b = (torch.from_numpy(arrays["seq"][b]).to(device, non_blocking=True) - mu_x) / sd_x
        der_b = (torch.from_numpy(arrays["derived"][b]).to(device, non_blocking=True) - mu_der) / sd_der
        dyn_b = torch.from_numpy(arrays["dyn_wrf"][b]).to(device, non_blocking=True)
        hr_b = torch.from_numpy(arrays["hours"][b]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            if expert_type == "thermo":
                pred_norm, _ = model(seq_b, der_b, dyn_b, hr_b)
            else:
                pred_norm = model(seq_b, der_b, dyn_b, hr_b)
        out_list.append(pred_norm.float().cpu().numpy())

    pred_phys = base_pred[..., var_idx] + np.concatenate(out_list, axis=0) * res_sd
    if expert_type == "thermo":
        pred_phys[..., 0] = np.clip(pred_phys[..., 0], 0.0, 100.0)
    return pred_phys.astype(np.float32)


def train_single_expert(
    family: str,
    expert_type: str,
    config: Dict[str, Any],
    cache: FeatureCacheV2,
    trn_idx: np.ndarray,
    base_trn: np.ndarray,
    stats: Dict[str, np.ndarray],
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    val_idx: Optional[np.ndarray] = None,
    base_val: Optional[np.ndarray] = None,
    recency_alpha: float = 0.0,
    gfs_noise_std: float = 0.025,
) -> Tuple[nn.Module, int, float, Optional[np.ndarray]]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    var_idx = list(THERMO_IDX if expert_type == "thermo" else WIND_IDX)
    model = build_expert_model(
        family=family,
        expert_type=expert_type,
        config=config,
        grid_coords=cache.grid_coords,
        terrain_static=cache.terrain_dict["terrain_stack"],
    ).to(device)

    criterion: nn.Module = (
        ThermoPhysicsLoss(lambda_td=0.03, lambda_grad_t=0.04).to(device)
        if expert_type == "thermo"
        else WindPhysicsLoss(lambda_speed=0.05, lambda_div_vort=0.02).to(device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    steps_per_ep = max(1, int(math.ceil(len(trn_idx) / batch_size)))
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = min(steps_per_ep * 2, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    ema = ModelEMA(model, decay=0.995)
    amp_dtype = get_amp_dtype(device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    mu_x = torch.from_numpy(stats["mu_x"]).to(device)
    sd_x = torch.from_numpy(stats["sd_x"]).to(device)
    mu_der = torch.from_numpy(stats["mu_der"]).to(device)
    sd_der = torch.from_numpy(stats["sd_der"]).to(device)
    res_sd_t = torch.from_numpy(stats["res_sd"][var_idx]).to(device)

    seq_trn = np.ascontiguousarray(cache.tr_arr["seq"][trn_idx])
    der_trn = np.ascontiguousarray(cache.tr_arr["derived"][trn_idx])
    dyn_trn = np.ascontiguousarray(cache.tr_arr["dyn_wrf"][trn_idx])
    hr_trn = np.ascontiguousarray(cache.tr_arr["hours"][trn_idx])
    y_trn = np.ascontiguousarray(cache.Y_tr[trn_idx][..., var_idx])
    b_trn = np.ascontiguousarray(base_trn[..., var_idx])
    sw_trn = compute_recency_weights(cache.t_tr, trn_idx, alpha=recency_alpha)

    use_aux = (family == "convgru_unet")
    if use_aux:
        trn_map = {int(orig): loc for loc, orig in enumerate(trn_idx)}
        prev_loc = np.array([trn_map.get(int(cache.prev_idx_tr[orig]), -1) for orig in trn_idx], dtype=np.int64)
        next_loc = np.array([trn_map.get(int(cache.next_idx_tr[orig]), -1) for orig in trn_idx], dtype=np.int64)

    val_3h_mask = ((cache.tr_arr["hours"][val_idx] % 3) == 0) if val_idx is not None else None
    best_skill = -1e9
    best_epoch = epochs
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_pred: Optional[np.ndarray] = None

    rng = np.random.default_rng(seed)
    n_trn = len(trn_idx)

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        order = rng.permutation(n_trn)
        ep_losses = []

        for s in range(0, n_trn, batch_size):
            b = order[s : s + batch_size]
            seq_b = (torch.from_numpy(seq_trn[b]).to(device, non_blocking=True) - mu_x) / sd_x
            der_b = (torch.from_numpy(der_trn[b]).to(device, non_blocking=True) - mu_der) / sd_der
            if gfs_noise_std > 0.0:
                seq_b = seq_b + torch.randn_like(seq_b) * gfs_noise_std
                der_b = der_b + torch.randn_like(der_b) * (0.5 * gfs_noise_std)
            dyn_b = torch.from_numpy(dyn_trn[b]).to(device, non_blocking=True)
            hr_b = torch.from_numpy(hr_trn[b]).to(device, non_blocking=True)
            base_b = torch.from_numpy(b_trn[b]).to(device, non_blocking=True)
            true_b = torch.from_numpy(y_trn[b]).to(device, non_blocking=True)
            w_b = torch.from_numpy(sw_trn[b]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                if use_aux:
                    if expert_type == "thermo":
                        pred_c, td_c, pred_p, pred_n = model(seq_b, der_b, dyn_b, hr_b, return_aux=True)
                    else:
                        pred_c, pred_p, pred_n = model(seq_b, der_b, dyn_b, hr_b, return_aux=True)
                        td_c = None
                else:
                    if expert_type == "thermo":
                        pred_c, td_c = model(seq_b, der_b, dyn_b, hr_b)
                    else:
                        pred_c = model(seq_b, der_b, dyn_b, hr_b)
                        td_c = None

            with torch.amp.autocast("cuda", enabled=False) if device.type == "cuda" else _nullcontext():
                if expert_type == "thermo":
                    loss = criterion(pred_c.float(), td_c.float() if td_c is not None else None, base_b, res_sd_t, true_b, w_b)
                else:
                    loss = criterion(pred_c.float(), base_b, res_sd_t, true_b, w_b)

                if use_aux:
                    p_i = prev_loc[b]
                    n_i = next_loc[b]
                    vp = p_i >= 0
                    vn = n_i >= 0
                    if vp.any():
                        vp_t = torch.from_numpy(vp).to(device)
                        bp_t = torch.from_numpy(b_trn[p_i[vp]]).to(device, non_blocking=True)
                        yp_t = torch.from_numpy(y_trn[p_i[vp]]).to(device, non_blocking=True)
                        wp_t = torch.from_numpy(sw_trn[p_i[vp]]).to(device, non_blocking=True)
                        if expert_type == "thermo":
                            loss = loss + 0.12 * criterion(pred_p[vp_t].float(), None, bp_t, res_sd_t, yp_t, wp_t)
                        else:
                            loss = loss + 0.12 * criterion(pred_p[vp_t].float(), bp_t, res_sd_t, yp_t, wp_t)
                    if vn.any():
                        vn_t = torch.from_numpy(vn).to(device)
                        bn_t = torch.from_numpy(b_trn[n_i[vn]]).to(device, non_blocking=True)
                        yn_t = torch.from_numpy(y_trn[n_i[vn]]).to(device, non_blocking=True)
                        wn_t = torch.from_numpy(sw_trn[n_i[vn]]).to(device, non_blocking=True)
                        if expert_type == "thermo":
                            loss = loss + 0.12 * criterion(pred_n[vn_t].float(), None, bn_t, res_sd_t, yn_t, wn_t)
                        else:
                            loss = loss + 0.12 * criterion(pred_n[vn_t].float(), bn_t, res_sd_t, yn_t, wn_t)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            ema.update(model)
            ep_losses.append(float(loss.detach().item()))

        if val_idx is not None and base_val is not None:
            p_raw = predict_expert(model, expert_type, cache.tr_arr, base_val, val_idx, stats, device)
            sc_raw, pv_raw = _partial_skill_2ch(p_raw, cache.Y_tr[val_idx][..., var_idx], expert_type, val_3h_mask)
            cand_sc, cand_pv, cand_p, cand_src = sc_raw, pv_raw, p_raw, "raw"
            cand_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if ep >= 4:
                with ema.apply_to(model):
                    p_ema = predict_expert(model, expert_type, cache.tr_arr, base_val, val_idx, stats, device)
                sc_ema, pv_ema = _partial_skill_2ch(p_ema, cache.Y_tr[val_idx][..., var_idx], expert_type, val_3h_mask)
                if sc_ema > cand_sc:
                    cand_sc, cand_pv, cand_p, cand_src = sc_ema, pv_ema, p_ema, "ema"
                    cand_sd = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}

            if cand_sc > best_skill:
                best_skill = cand_sc
                best_epoch = ep
                best_state = cand_sd
                best_val_pred = cand_p
            if ep == 1 or ep % 6 == 0 or ep == epochs:
                pv_s = " ".join(f"{k}={v:.3f}" for k, v in cand_pv.items())
                print(
                    f"      [{expert_type:6s}] ep {ep:02d}/{epochs:02d} | loss={np.mean(ep_losses):.4f} | "
                    f"val_3h={cand_sc:.5f} ({cand_src}) best={best_skill:.5f}@{best_epoch} | {pv_s} | {time.time() - t_ep:.1f}s"
                )
        else:
            if ep == 1 or ep % 8 == 0 or ep == epochs:
                print(f"      [refit {expert_type:6s}] ep {ep:02d}/{epochs:02d} | loss={np.mean(ep_losses):.4f} | {time.time() - t_ep:.1f}s")

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    else:
        model.load_state_dict(ema.shadow, strict=True)
    return model, best_epoch, best_skill, best_val_pred


from contextlib import contextmanager as _cm


@_cm
def _nullcontext():
    yield


# ---------------------------------------------------------------------------
# Fast Gram-Based OOF Stacking Optimizer (Global vs 00 UTC Split in Nested CV)
# ---------------------------------------------------------------------------
def _fit_simplex_weights_gram(
    preds_m: np.ndarray,  # (M, N_eval, H, W)
    target: np.ndarray,   # (N_eval, H, W)
    l2_reg: float = 1e-3,
) -> np.ndarray:
    m = preds_m.shape[0]
    p_flat = preds_m.reshape(m, -1).astype(np.float64)
    y_flat = target.reshape(-1).astype(np.float64)
    n_pts = float(len(y_flat))
    gram = (p_flat @ p_flat.T) / n_pts
    rhs = (p_flat @ y_flat) / n_pts
    y2 = float(np.dot(y_flat, y_flat)) / n_pts
    w0 = np.ones(m, dtype=np.float64) / float(m)

    try:
        from scipy.optimize import minimize

        def obj(w: np.ndarray) -> float:
            mse = max(float(w @ gram @ w - 2.0 * np.dot(w, rhs) + y2), 1e-12)
            return math.sqrt(mse) + l2_reg * float(np.sum((w - w0) ** 2))

        res = minimize(
            obj,
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 250, "ftol": 1e-10},
        )
        w = np.clip(res.x, 0.0, 1.0)
        return (w / np.maximum(w.sum(), 1e-12)).astype(np.float32)
    except ImportError:
        w = w0.copy()
        for _ in range(300):
            mse = max(float(w @ gram @ w - 2.0 * np.dot(w, rhs) + y2), 1e-12)
            grad = (gram @ w - rhs) / math.sqrt(mse) + 2.0 * l2_reg * (w - w0)
            w = w - 0.2 * grad
            u = np.sort(w)[::-1]
            cssv = np.cumsum(u) - 1.0
            ind = np.arange(1, m + 1)
            cond = u - cssv / ind > 0
            rho = ind[cond][-1]
            w = np.maximum(w - cssv[cond][-1] / float(rho), 0.0)
        return w.astype(np.float32)


def optimize_ensemble_blend(
    bundles: Dict[str, Dict[str, np.ndarray]],
    cache: FeatureCacheV2,
    folds: List[Dict[str, Any]],
) -> Dict[str, Any]:
    all_val_idx = np.concatenate([f["val_idx"] for f in folds])
    valid_names = sorted(
        name for name, b in bundles.items()
        if len(b["val_idx"]) == len(all_val_idx) and np.array_equal(b["val_idx"], all_val_idx)
    )
    if not valid_names:
        raise RuntimeError("No aligned OOF bundles found for stacking.")

    mask_3h = (cache.tr_arr["hours"][all_val_idx] % 3) == 0
    eval_idx = all_val_idx[mask_3h]
    Y_eval = cache.Y_tr[eval_idx]
    h_eval = cache.tr_arr["hours"][eval_idx]
    oof_stack = np.stack([postprocess_predictions(bundles[n]["oof_pred"][mask_3h]) for n in valid_names], axis=0)
    m = len(valid_names)

    fold_ids = np.concatenate([np.full(len(f["val_idx"]), fi) for fi, f in enumerate(folds)])[mask_3h]
    nested_global = np.empty_like(Y_eval, dtype=np.float32)
    nested_h00 = np.empty_like(Y_eval, dtype=np.float32)

    for fi in range(len(folds)):
        tr_m = fold_ids != fi
        va_m = fold_ids == fi
        tr_00 = tr_m & (h_eval == 0)
        tr_ot = tr_m & (h_eval != 0)
        va_00 = va_m & (h_eval == 0)
        va_ot = va_m & (h_eval != 0)
        for v_idx in range(4):
            oof_v = oof_stack[..., v_idx]   # (M, N3, 70, 35)
            y_v = Y_eval[..., v_idx]        # (N3, 70, 35)
            ng_v = nested_global[..., v_idx]
            nh_v = nested_h00[..., v_idx]

            wg = _fit_simplex_weights_gram(oof_v[:, tr_m], y_v[tr_m])
            ng_v[va_m] = np.tensordot(wg, oof_v[:, va_m], axes=(0, 0))

            w00 = _fit_simplex_weights_gram(oof_v[:, tr_00], y_v[tr_00], l2_reg=5e-3)
            wot = _fit_simplex_weights_gram(oof_v[:, tr_ot], y_v[tr_ot], l2_reg=2e-3)
            if va_00.any():
                nh_v[va_00] = np.tensordot(w00, oof_v[:, va_00], axes=(0, 0))
            if va_ot.any():
                nh_v[va_ot] = np.tensordot(wot, oof_v[:, va_ot], axes=(0, 0))

    sc_global = compute_skill_score(nested_global, Y_eval, only_3h=False)
    sc_h00 = compute_skill_score(nested_h00, Y_eval, only_3h=False)

    print("\n=== Causal OOF Stacking Nested CV Comparison ===")
    print(f"  Global per-var blend   : {sc_global['score']:.5f} | {sc_global['rmse']}")
    print(f"  00-UTC split blend     : {sc_h00['score']:.5f} | {sc_h00['rmse']}")

    use_h00 = sc_h00["score"] > (sc_global["score"] + 0.0003)
    w_global = np.zeros((m, 4), dtype=np.float32)
    for v_idx in range(4):
        w_global[:, v_idx] = _fit_simplex_weights_gram(oof_stack[..., v_idx], Y_eval[..., v_idx])

    if use_h00:
        w_00 = np.zeros((m, 4), dtype=np.float32)
        w_ot = np.zeros((m, 4), dtype=np.float32)
        is_00 = (h_eval == 0)
        for v_idx in range(4):
            oof_v = oof_stack[..., v_idx]
            y_v = Y_eval[..., v_idx]
            w_00[:, v_idx] = _fit_simplex_weights_gram(oof_v[:, is_00], y_v[is_00], l2_reg=5e-3)
            w_ot[:, v_idx] = _fit_simplex_weights_gram(oof_v[:, ~is_00], y_v[~is_00], l2_reg=2e-3)
        blend_cfg: Dict[str, Any] = {
            "mode": "hour00_split",
            "model_names": valid_names,
            "weights": w_ot,
            "weights_00": w_00,
            "weights_other": w_ot,
            "nested_cv_score": float(sc_h00["score"]),
        }
    else:
        blend_cfg = {
            "mode": "global",
            "model_names": valid_names,
            "weights": w_global,
            "nested_cv_score": float(sc_global["score"]),
        }

    print(f"  Selected blend mode: {blend_cfg['mode']} (weights for RH, T, U, V):")
    for mi, mname in enumerate(valid_names):
        print(f"    {mname:18s} -> {np.round(blend_cfg['weights'][mi], 3).tolist()}")
    return blend_cfg


# ---------------------------------------------------------------------------
# Stage 2: Dual-Expert Family Specs & Causal CV Tournament
# ---------------------------------------------------------------------------
V2_FAMILY_SPECS: Dict[str, Dict[str, Any]] = {
    "convgru_unet": {
        "thermo_epochs": 28,
        "wind_epochs": 22,
        "lr": 1.5e-3,
        "batch_size": 64,
        "config": {"thermo_ch": 48, "wind_ch": 56, "static_emb_ch": 12, "center_index": 5, "dropout": 0.08},
    },
    "fullres_dilated": {
        "thermo_epochs": 28,
        "wind_epochs": 22,
        "lr": 1.5e-3,
        "batch_size": 64,
        "config": {"thermo_ch": 64, "wind_ch": 72, "static_emb_ch": 12, "center_index": 5, "dropout": 0.08},
    },
    "convnext_vit": {
        "thermo_epochs": 28,
        "wind_epochs": 22,
        "lr": 1.3e-3,
        "batch_size": 64,
        "config": {"thermo_dim": 128, "wind_dim": 144, "n_blocks": 3, "num_heads": 4, "static_emb_ch": 12, "center_index": 5, "dropout": 0.08},
    },
}


def run_stage2(
    cache: FeatureCacheV2,
    folds: List[Dict[str, Any]],
    work_dir: Path,
    device: torch.device,
    families: Sequence[str],
    quick: bool = False,
    force: bool = False,
    extra_oof_dir: Optional[str] = None,
) -> Dict[str, Any]:
    bases_cache_path = work_dir / "fold_bases_cache.npz"
    meta_s1_path = work_dir / "stage1_meta.json"
    if not bases_cache_path.exists() or not meta_s1_path.exists():
        fold_bases, best_alpha = run_stage1(cache, folds, work_dir)
    else:
        raw_b = np.load(bases_cache_path)
        fold_bases = {
            f["name"]: {k: raw_b[f"{f['name']}_{k}"] for k in ("base_trn", "base_val", "base_te")}
            for f in folds
        }
        with open(meta_s1_path, "r", encoding="utf-8") as f:
            best_alpha = float(json.load(f)["best_recency_alpha"])

    all_val_idx = np.concatenate([f["val_idx"] for f in folds])
    best_epochs_record: Dict[str, Dict[str, List[int]]] = {}

    for fam in families:
        if fam not in V2_FAMILY_SPECS:
            raise ValueError(f"Unknown V2 family '{fam}'")
        oof_path = work_dir / "oof" / f"{fam}_oof.npz"
        if oof_path.exists() and not force:
            cached = np.load(oof_path)
            ep_t = cached["best_epochs_thermo"].tolist() if "best_epochs_thermo" in cached.files else [24]
            ep_w = cached["best_epochs_wind"].tolist() if "best_epochs_wind" in cached.files else [18]
            best_epochs_record[fam] = {"thermo": ep_t, "wind": ep_w}
            print(f"[Skip] Using cached OOF for '{fam}' -> {oof_path} (thermo={ep_t}, wind={ep_w})")
            continue

        spec = V2_FAMILY_SPECS[fam]
        cfg = dict(spec["config"])
        ep_t_max = 3 if quick else int(spec["thermo_epochs"])
        ep_w_max = 3 if quick else int(spec["wind_epochs"])
        bs = int(spec["batch_size"])
        lr = float(spec["lr"])

        print(f"\n=== Training Dual-Expert Family '{fam}' (3 Causal Folds, T={ep_t_max}ep, W={ep_w_max}ep, alpha={best_alpha}) ===")
        oof_pred = np.empty((len(all_val_idx), 70, 35, 4), dtype=np.float32)
        te_fold_preds = []
        ep_t_list, ep_w_list = [], []

        offset = 0
        for fi, fold in enumerate(folds):
            fn = fold["name"]
            trn_idx, val_idx = fold["trn_idx"], fold["val_idx"]
            b_trn = fold_bases[fn]["base_trn"]
            b_val = fold_bases[fn]["base_val"]
            b_te = fold_bases[fn]["base_te"]

            stats = compute_v2_fold_stats(
                cache.X_tr[trn_idx], cache.tr_arr["derived"][trn_idx], cache.Y_tr[trn_idx], b_trn
            )
            print(f"  -> {fam} · {fn} (n_trn={len(trn_idx)}, n_val={len(val_idx)})")
            m_t, best_ep_t, _, val_t = train_single_expert(
                fam, "thermo", cfg, cache, trn_idx, b_trn, stats,
                seed=100 * fi + 11, epochs=ep_t_max, batch_size=bs, lr=lr, device=device,
                val_idx=val_idx, base_val=b_val, recency_alpha=best_alpha,
            )
            te_t = predict_expert(m_t, "thermo", cache.te_arr, b_te, None, stats, device)
            del m_t

            m_w, best_ep_w, _, val_w = train_single_expert(
                fam, "wind", cfg, cache, trn_idx, b_trn, stats,
                seed=100 * fi + 22, epochs=ep_w_max, batch_size=bs, lr=lr, device=device,
                val_idx=val_idx, base_val=b_val, recency_alpha=best_alpha,
            )
            te_w = predict_expert(m_w, "wind", cache.te_arr, b_te, None, stats, device)
            del m_w
            if device.type == "cuda":
                torch.cuda.empty_cache()

            fold_val_4ch = np.concatenate([val_t, val_w], axis=-1)
            fold_te_4ch = np.concatenate([te_t, te_w], axis=-1)
            k = len(val_idx)
            oof_pred[offset : offset + k] = fold_val_4ch
            offset += k
            te_fold_preds.append(fold_te_4ch)
            ep_t_list.append(best_ep_t)
            ep_w_list.append(best_ep_w)

            sc_f = compute_skill_score(fold_val_4ch, cache.Y_tr[val_idx], cache.t_tr[val_idx], only_3h=True)
            print(f"    [{fn} COMBINED] val_3h={sc_f['score']:.5f} | { {k: round(v, 3) for k, v in sc_f['rmse'].items()} }")

        best_epochs_record[fam] = {"thermo": ep_t_list, "wind": ep_w_list}
        save_oof_bundle(
            work_dir, fam, all_val_idx, oof_pred, np.mean(te_fold_preds, axis=0),
            extra={
                "best_epochs_thermo": np.asarray(ep_t_list, dtype=np.int64),
                "best_epochs_wind": np.asarray(ep_w_list, dtype=np.int64),
            },
        )

    bundles = load_all_oof_bundles(work_dir, extra_oof_dir=extra_oof_dir)
    summary_df = evaluate_oof_summary(bundles, cache, folds)
    print("\n=== Causal CV Leaderboard Summary (45 Days May-Jun, Official 3h Metric) ===")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(work_dir / "oof_summary.csv", index=False)

    blend_cfg = optimize_ensemble_blend(bundles, cache, folds)
    meta_out = {
        "best_recency_alpha": best_alpha,
        "blend": {
            "mode": blend_cfg["mode"],
            "model_names": blend_cfg["model_names"],
            "weights": blend_cfg["weights"].tolist(),
            "weights_00": blend_cfg["weights_00"].tolist() if "weights_00" in blend_cfg else None,
            "weights_other": blend_cfg["weights_other"].tolist() if "weights_other" in blend_cfg else None,
            "nested_cv_score": blend_cfg["nested_cv_score"],
        },
        "best_epochs": best_epochs_record,
    }
    with open(work_dir / "blend_config.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
    return meta_out


# ---------------------------------------------------------------------------
# Stage 3: Full-Data Multi-Seed Refit + <95 MB Unified Export + Parity Check
# ---------------------------------------------------------------------------
def _state_dict_fp16(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        k: (v.detach().cpu().half() if torch.is_floating_point(v) else v.detach().cpu())
        for k, v in model.state_dict().items()
    }


def run_full_submit(
    cache: FeatureCacheV2,
    folds: List[Dict[str, Any]],
    work_dir: Path,
    device: torch.device,
    families: Sequence[str],
    refit_seeds: Sequence[int] = (0, 1, 2),
    quick: bool = False,
    full_recency_alpha: Optional[float] = None,
    models_out_path: Optional[Path] = None,
    sub_out_path: Optional[Path] = None,
    data_dir: Optional[str] = None,
) -> None:
    print("\n=== STAGE 3 (V2): Full-Data Multi-Seed Refit & <95 MB Unified Export ===")
    n_full = len(cache.X_tr)
    full_idx = np.arange(n_full, dtype=np.int64)

    blend_json_path = work_dir / "blend_config.json"
    if blend_json_path.exists():
        with open(blend_json_path, "r", encoding="utf-8") as f:
            meta_cfg = json.load(f)
        blend_cfg = meta_cfg["blend"]
        best_epochs_record = meta_cfg.get("best_epochs", {})
        rec_alpha = float(full_recency_alpha) if full_recency_alpha is not None else float(meta_cfg.get("best_recency_alpha", 0.35))
    else:
        bundles = load_all_oof_bundles(work_dir)
        bcfg = optimize_ensemble_blend(bundles, cache, folds) if bundles else None
        blend_cfg = (
            {
                "mode": bcfg["mode"],
                "model_names": bcfg["model_names"],
                "weights": bcfg["weights"].tolist(),
                "weights_00": bcfg["weights_00"].tolist() if "weights_00" in bcfg else None,
                "weights_other": bcfg["weights_other"].tolist() if "weights_other" in bcfg else None,
                "nested_cv_score": bcfg["nested_cv_score"],
            }
            if bcfg
            else {"mode": "global", "model_names": ["phys_base", "pixel_ridge"] + list(families), "weights": None, "nested_cv_score": None}
        )
        best_epochs_record = {}
        rec_alpha = 0.35 if full_recency_alpha is None else float(full_recency_alpha)

    print(f"  Using full_recency_alpha={rec_alpha:.2f} | seeds={list(refit_seeds)}")

    # 1. Fit CleanPhysicalBase & compact MultiScalePixelRidge on 100% of train.npz
    phys_base_full = CleanPhysicalBase(lapse_rate_k_per_km=cache.lapse_rate).fit(
        cache.X_tr, cache.Y_tr, cache.t_tr, cache.static,
        terrain_dict=cache.terrain_dict, anchor=cache.tr_arr["anchor"], recency_alpha=rec_alpha,
    )
    base_tr_full = phys_base_full.predict(cache.X_tr, cache.t_tr, cache.static, cache.terrain_dict, cache.tr_arr["anchor"])
    sw_full = compute_recency_weights(cache.t_tr, full_idx, alpha=rec_alpha)
    ridge_full = MultiScalePixelRidge(n_pca=96, n_rff=96, n_inter=32).fit(
        cache.X_tr, cache.Y_tr, cache.t_tr, base_pred=base_tr_full,
        rolling_24h=cache.tr_arr["rolling"], sample_weights=sw_full,
    )
    norm_stats_full = compute_v2_fold_stats(cache.X_tr, cache.tr_arr["derived"], cache.Y_tr, base_tr_full)

    # Determine active neural families from OOF weights
    model_names_cfg = list(blend_cfg["model_names"])
    weights_arr = np.asarray(blend_cfg["weights"], dtype=np.float32) if blend_cfg["weights"] is not None else None
    active_families: List[str] = []
    for fam in families:
        if weights_arr is None or fam not in model_names_cfg:
            active_families.append(fam)
            continue
        mi = model_names_cfg.index(fam)
        max_w = float(weights_arr[mi].max())
        if blend_cfg.get("weights_00") is not None:
            w00_arr = np.asarray(blend_cfg["weights_00"], dtype=np.float32)
            max_w = max(max_w, float(w00_arr[mi].max()))
        if max_w >= 0.01:
            active_families.append(fam)
        else:
            print(f"  [Skip Refit] Family '{fam}' has max blend weight {max_w:.4f} < 0.01")

    # Budget-aware seed allocation to guarantee models/modelo.pt < 95 MB
    expert_members: List[Dict[str, Any]] = []
    est_bytes = 7_500_000  # ~7.5 MB for CleanPhysicalBase + compact PixelRidge + stats
    max_bytes = 93_000_000  # strict <93 MB budget

    for fam in active_families:
        spec = V2_FAMILY_SPECS[fam]
        cfg = dict(spec["config"])
        ep_rec = best_epochs_record.get(fam, {})
        ep_t = 3 if quick else int(np.clip(round(np.median(ep_rec.get("thermo", [spec["thermo_epochs"]]))), 10, spec["thermo_epochs"]))
        ep_w = 3 if quick else int(np.clip(round(np.median(ep_rec.get("wind", [spec["wind_epochs"]]))), 10, spec["wind_epochs"]))
        bs = int(spec["batch_size"])
        lr = float(spec["lr"])

        for s_idx, seed in enumerate(refit_seeds):
            print(f"  -> Refitting '{fam}' on 100% train ({n_full}h) | seed={seed} | T={ep_t}ep, W={ep_w}ep")
            m_t, _, _, _ = train_single_expert(
                fam, "thermo", cfg, cache, full_idx, base_tr_full, norm_stats_full,
                seed=int(seed) * 10 + 1, epochs=ep_t, batch_size=bs, lr=lr, device=device,
                val_idx=None, base_val=None, recency_alpha=rec_alpha,
            )
            sd_t = _state_dict_fp16(m_t)
            del m_t

            m_w, _, _, _ = train_single_expert(
                fam, "wind", cfg, cache, full_idx, base_tr_full, norm_stats_full,
                seed=int(seed) * 10 + 2, epochs=ep_w, batch_size=bs, lr=lr, device=device,
                val_idx=None, base_val=None, recency_alpha=rec_alpha,
            )
            sd_w = _state_dict_fp16(m_w)
            del m_w
            if device.type == "cuda":
                torch.cuda.empty_cache()

            pair_bytes = sum(t.numel() * t.element_size() for t in sd_t.values()) + sum(t.numel() * t.element_size() for t in sd_w.values())
            if s_idx > 0 and (est_bytes + pair_bytes) > max_bytes:
                print(f"  [Budget Guard] Stopping extra seeds for '{fam}' to keep checkpoint < 95 MB ({est_bytes/1e6:.1f} MB used).")
                break
            est_bytes += pair_bytes
            expert_members.append(
                {
                    "family": fam,
                    "seed": int(seed),
                    "config": cfg,
                    "thermo_state": sd_t,
                    "wind_state": sd_w,
                }
            )

    # Re-normalize blend weights strictly over packed models
    packed_names = ["phys_base", "pixel_ridge"] + sorted({e["family"] for e in expert_members})
    if weights_arr is not None:
        keep_idx = [model_names_cfg.index(n) for n in packed_names if n in model_names_cfg]
        kept_names = [n for n in packed_names if n in model_names_cfg]
        w_sub = weights_arr[keep_idx, :]
        w_sub = w_sub / np.maximum(w_sub.sum(axis=0, keepdims=True), 1e-8)
        final_blend: Dict[str, Any] = {
            "mode": blend_cfg["mode"],
            "model_names": kept_names,
            "weights": w_sub,
        }
        if blend_cfg["mode"] == "hour00_split" and blend_cfg.get("weights_00") is not None:
            w00_sub = np.asarray(blend_cfg["weights_00"], dtype=np.float32)[keep_idx, :]
            w00_sub = w00_sub / np.maximum(w00_sub.sum(axis=0, keepdims=True), 1e-8)
            final_blend["weights_00"] = w00_sub
            final_blend["weights_other"] = w_sub
    else:
        m_av = len(packed_names)
        final_blend = {
            "mode": "global",
            "model_names": packed_names,
            "weights": np.full((m_av, 4), 1.0 / float(m_av), dtype=np.float32),
        }

    if models_out_path is None:
        models_out_path = REPO_ROOT / "models" / "modelo.pt"
    models_out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt_payload = {
        "format_version": "v2_dual_experts",
        "offsets": list(OFFSETS_V2),
        "lapse_rate_k_per_km": cache.lapse_rate,
        "phys_base": phys_base_full.to_dict(),
        "pixel_ridge": ridge_full.to_dict(),
        "norm_stats": norm_stats_full,
        "expert_members": expert_members,
        "blend": final_blend,
        "nested_cv_score": blend_cfg.get("nested_cv_score"),
    }
    torch.save(ckpt_payload, str(models_out_path))
    size_mb = models_out_path.stat().st_size / 1e6
    print(f"[Export V2] Saved unified checkpoint -> {models_out_path} ({size_mb:.2f} MB | {len(expert_members)} dual-expert members)")
    assert size_mb < 100.0, f"Checkpoint {size_mb:.2f} MB exceeds 100 MB GitHub limit!"

    # End-to-end inference from saved checkpoint + 24h benchmark for REPORTE_PRODUCTO.md
    t_inf0 = time.perf_counter()
    P_24 = predict_from_checkpoint(models_out_path, cache.X_te[:36], cache.t_te[:36], cache.static, device=str(device))[:24]
    dt_24 = time.perf_counter() - t_inf0
    print(f"[Benchmark] 24h forecast inference on {device}: {dt_24:.3f}s")

    P_test = predict_from_checkpoint(models_out_path, cache.X_te, cache.t_te, cache.static, device=str(device), batch_size=64)
    parity_diff = float(np.max(np.abs(P_24 - P_test[:24])))
    print(f"[Parity Check] max_abs_diff(24h slice vs full test) = {parity_diff:.5f}")

    sample_path = find_data_file("sample_submission.csv", data_dir)
    sample = pd.read_csv(sample_path)
    pos = {str(k): i for i, k in enumerate(cache.t_te)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).to_numpy(dtype=np.int64)
    ri = parts[1].to_numpy(dtype=np.int64)
    ci = parts[2].to_numpy(dtype=np.int64)

    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = np.round(P_test[ti, ri, ci, k], 3)

    assert sub.shape == (646800, 5), f"Unexpected shape: {sub.shape}"
    assert list(sub.columns) == ["id", "RH", "T", "U", "V"]
    assert not sub.isna().any().any(), "Submission contains NaNs!"
    assert (sub["RH"] >= 0.0).all() and (sub["RH"] <= 100.0).all(), "RH out of [0, 100]"

    if sub_out_path is None:
        sub_out_path = work_dir / "submission.csv"
    sub.to_csv(sub_out_path, index=False)
    zip_path = sub_out_path.with_suffix(".csv.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sub_out_path, arcname="submission.csv")

    print(f"[Submission V2] Verified {sub.shape} -> {sub_out_path} & {zip_path}")
    print(sub[list(VARS)].describe().T[["min", "mean", "max"]].round(3))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="V2 Causal Dual-Expert Downscaler Pipeline (Colab A100)")
    ap.add_argument("--stage", default="all", choices=["stage1", "stage2", "full_submit", "all"])
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--work-dir", default=str(REPO_ROOT / "work_a100_v2"))
    ap.add_argument("--extra-oof-dir", default=None)
    ap.add_argument("--families", default="convgru_unet,fullres_dilated,convnext_vit")
    ap.add_argument("--refit-seeds", default="0,1,2")
    ap.add_argument("--recency-alpha", type=float, default=None, help="Override Stage 1 recency alpha")
    ap.add_argument("--full-recency-alpha", type=float, default=None, help="Override Stage 3 full-refit recency alpha")
    ap.add_argument("--force", action="store_true", help="Re-run families even if cached OOF exists")
    ap.add_argument("--quick", action="store_true", help="3-epoch smoke run")
    ap.add_argument("--models-out", default=str(REPO_ROOT / "models" / "modelo.pt"))
    ap.add_argument("--sub-out", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    quick = args.quick or (os.environ.get("QUICK") == "1")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    families = [s.strip() for s in args.families.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.refit_seeds.split(",") if s.strip()]

    print(f"[Env V2] Device={device} | AMP={get_amp_dtype(device)} | Stage={args.stage} | Families={families} | Quick={quick}")
    cache = FeatureCacheV2(data_dir=args.data_dir)
    folds = make_causal_rolling_folds(cache.t_tr, purge_hours=24)

    if args.stage in ("stage1", "all"):
        run_stage1(cache, folds, work_dir, recency_override=args.recency_alpha)
        bundles = load_all_oof_bundles(work_dir, extra_oof_dir=args.extra_oof_dir)
        print("\n=== Stage 1 Summary ===")
        print(evaluate_oof_summary(bundles, cache, folds).to_string(index=False))

    if args.stage in ("stage2", "all"):
        run_stage2(
            cache=cache, folds=folds, work_dir=work_dir, device=device,
            families=families, quick=quick, force=args.force, extra_oof_dir=args.extra_oof_dir,
        )

    if args.stage in ("full_submit", "all"):
        run_full_submit(
            cache=cache, folds=folds, work_dir=work_dir, device=device,
            families=families, refit_seeds=seeds, quick=quick,
            full_recency_alpha=args.full_recency_alpha,
            models_out_path=Path(args.models_out),
            sub_out_path=Path(args.sub_out) if args.sub_out else None,
            data_dir=args.data_dir,
        )


if __name__ == "__main__":
    main()

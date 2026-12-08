"""
Colab Pro (A100 GPU) Multi-Paradigm Training, Temporal CV, OOF Stacking,
Teammate Branch Blending, and Unified Export Pipeline.

Stages:
  --stage stage1      : Data audit + Physical Priors + PerPixelAffineAnchor + MultiScalePixelRidge
  --stage stage2      : 3-Fold Temporal CV across CrossAttnUNet, ViTFNO, ConvGRU3D, GBDT + Stacking
  --stage full_submit : Multi-seed refit on 100% train.npz -> models/modelo.pt (<95 MB) + submission.csv(.zip)
  --stage all         : Run stage1 -> stage2 -> full_submit sequentially
"""
from __future__ import annotations

import argparse
import glob
import json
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
    OFFICIAL_DENOMS,
    OFFSETS_DEFAULT,
    VARS,
    MultiScalePixelRidge,
    PerPixelAffineAnchor,
    build_24h_rolling_gfs_stats,
    build_grid_sample_coords,
    build_lgbm_pixel_features,
    build_neural_feature_tensors,
    compute_dynamic_wrf_physics,
    compute_gfs_thermodynamics,
    compute_norm_stats,
    compute_skill_score,
    compute_static_terrain_features,
    extract_hours,
    nearest_offset_indices_and_deltas,
    postprocess_predictions,
    predict_from_checkpoint,
)
from train.models_zoo import (
    ModelEMA,
    OfficialSkillLoss,
    build_neural_model,
    same_hour_mixup_batch,
)


# ---------------------------------------------------------------------------
# File discovery & runtime environment
# ---------------------------------------------------------------------------
def find_data_file(name: str, data_dir: Optional[str] = None) -> Path:
    candidates: List[Path] = []
    if data_dir:
        candidates.append(Path(data_dir) / name)
    candidates.extend(
        [
            REPO_ROOT / "data" / name,
            Path.cwd() / "data" / name,
            Path.cwd() / name,
        ]
    )
    for p in candidates:
        if p.exists():
            return p
    for root in ("/kaggle/input", "/content"):
        if os.path.exists(root):
            hits = glob.glob(f"{root}/**/{name}", recursive=True)
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(f"Could not find official competition file: {name}")


def get_amp_dtype(device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# ---------------------------------------------------------------------------
# Temporal CV Folds with 12h Embargo (Zero Leakage)
# ---------------------------------------------------------------------------
FOLD_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("fold_0", "2024050100", "2024051600"),
    ("fold_1", "2024052500", "2024060900"),
    ("fold_2", "2024061600", "2099010100"),
)


def make_temporal_folds(
    times: Sequence[str],
    embargo_hours: int = 12,
) -> List[Dict[str, Any]]:
    ts = pd.to_datetime([str(t) for t in times], format="%Y%m%d%H")
    t_str = np.asarray([str(t) for t in times])
    folds: List[Dict[str, Any]] = []
    emb = pd.Timedelta(hours=embargo_hours)

    for name, start_s, end_s in FOLD_SPECS:
        val_mask = (t_str >= start_s) & (t_str < end_s)
        val_idx = np.flatnonzero(val_mask)
        if val_idx.size == 0:
            continue
        t_val_min = ts[val_idx].min()
        t_val_max = ts[val_idx].max()
        # Exclude validation window +/- embargo_hours from training
        trn_mask = (ts < (t_val_min - emb)) | (ts > (t_val_max + emb))
        trn_idx = np.flatnonzero(trn_mask)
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


def build_recency_weights(times: Sequence[str], indices: np.ndarray, power: float) -> np.ndarray:
    if power <= 0.0:
        return np.ones(len(indices), dtype=np.float32)
    ts = pd.to_datetime([str(times[i]) for i in indices], format="%Y%m%d%H")
    hours_val = (ts.astype("int64") // 3_600_000_000_000).to_numpy(dtype=np.float64)
    span = max(hours_val.max() - hours_val.min(), 1.0)
    norm_t = (hours_val - hours_val.min()) / span
    w = (0.5 + norm_t) ** float(power)
    w = w / np.mean(w)
    return w.astype(np.float32)


# ---------------------------------------------------------------------------
# Precomputed Feature Cache (shared across all folds and model families)
# ---------------------------------------------------------------------------
class FeatureCache:
    def __init__(self, data_dir: Optional[str] = None) -> None:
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

        print(
            f"[Data] Train X={self.X_tr.shape}, Y={self.Y_tr.shape} ({self.t_tr[0]}->{self.t_tr[-1]}) | "
            f"Test X={self.X_te.shape} ({self.t_te[0]}->{self.t_te[-1]})"
        )
        assert not np.isnan(self.X_tr).any() and not np.isnan(self.Y_tr).any(), "NaNs in train!"
        assert not np.isnan(self.X_te).any(), "NaNs in test!"

        self.terrain_dict = compute_static_terrain_features(self.static)
        self.grid_coords = build_grid_sample_coords(self.static)
        self.h_tr = extract_hours(self.t_tr)
        self.h_te = extract_hours(self.t_te)

        print("[Features] Computing 24h rolling stats, thermodynamics, Winstral Sx, and 3 km priors...")
        self.roll_tr = build_24h_rolling_gfs_stats(self.X_tr, self.t_tr)
        self.roll_te = build_24h_rolling_gfs_stats(self.X_te, self.t_te)

        self.thermo_tr = compute_gfs_thermodynamics(self.X_tr)
        self.thermo_te = compute_gfs_thermodynamics(self.X_te)

        self.phys_tr, self.dyn_tr = compute_dynamic_wrf_physics(
            self.X_tr, self.static, self.terrain_dict, self.h_tr
        )
        self.phys_te, self.dyn_te = compute_dynamic_wrf_physics(
            self.X_te, self.static, self.terrain_dict, self.h_te
        )

        tr_tensors = build_neural_feature_tensors(
            self.X_tr,
            self.t_tr,
            self.static,
            offsets=OFFSETS_DEFAULT,
            terrain_dict=self.terrain_dict,
            rolling_24h=self.roll_tr,
            gfs_thermo=self.thermo_tr,
            dyn_feats=self.dyn_tr,
        )
        te_tensors = build_neural_feature_tensors(
            self.X_te,
            self.t_te,
            self.static,
            offsets=OFFSETS_DEFAULT,
            terrain_dict=self.terrain_dict,
            rolling_24h=self.roll_te,
            gfs_thermo=self.thermo_te,
            dyn_feats=self.dyn_te,
        )
        self.x_gfs_tr = tr_tensors["x_gfs"]
        self.x_wrf_tr = tr_tensors["x_wrf"]
        self.x_gfs_te = te_tensors["x_gfs"]
        self.x_wrf_te = te_tensors["x_wrf"]

        # Map t -> consecutive (t-1, t+1) indices in train for ConvGRU3D aux supervision
        ts_tr = pd.to_datetime([str(t) for t in self.t_tr], format="%Y%m%d%H")
        pos_tr = {t: i for i, t in enumerate(ts_tr)}
        self.prev_idx_tr = np.array([pos_tr.get(t - pd.Timedelta(hours=1), -1) for t in ts_tr], dtype=np.int64)
        self.next_idx_tr = np.array([pos_tr.get(t + pd.Timedelta(hours=1), -1) for t in ts_tr], dtype=np.int64)

        print(
            f"[Features] Ready in {time.time() - t0:.1f}s | "
            f"x_gfs={self.x_gfs_tr.shape}, x_wrf={self.x_wrf_tr.shape}, topo={self.terrain_dict['terrain_stack'].shape}"
        )


# ---------------------------------------------------------------------------
# OOF / Test Persistence & Metric Reporting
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
    payload = {
        "val_idx": np.asarray(val_idx, dtype=np.int64),
        "oof_pred": np.asarray(oof_pred, dtype=np.float32),
        "test_pred": np.asarray(test_pred, dtype=np.float32),
    }
    if extra:
        for k, v in extra.items():
            payload[k] = v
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
    cache: FeatureCache,
    folds: List[Dict[str, Any]],
) -> pd.DataFrame:
    fold2_val = folds[-1]["val_idx"]
    rows: List[Dict[str, Any]] = []
    for name, b in bundles.items():
        val_idx = b["val_idx"]
        oof_pred = postprocess_predictions(b["oof_pred"])
        res_all = compute_skill_score(oof_pred, cache.Y_tr[val_idx], cache.t_tr[val_idx], only_3h=True)

        # Primary fold_2 metric
        in_f2 = np.isin(val_idx, fold2_val)
        if in_f2.any():
            res_f2 = compute_skill_score(
                oof_pred[in_f2], cache.Y_tr[val_idx[in_f2]], cache.t_tr[val_idx[in_f2]], only_3h=True
            )
            f2_score = res_f2["score"]
        else:
            f2_score = float("nan")

        rows.append(
            {
                "model": name,
                "oof_3h_official": round(res_all["score"], 5),
                "fold2_3h_official": round(f2_score, 5),
                "rmse_RH": round(res_all["rmse"]["RH"], 4),
                "rmse_T": round(res_all["rmse"]["T"], 4),
                "rmse_U": round(res_all["rmse"]["U"], 4),
                "rmse_V": round(res_all["rmse"]["V"], 4),
            }
        )
    df = pd.DataFrame(rows).sort_values("oof_3h_official", ascending=False).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Stage 1: Physical Priors + PerPixelAffineAnchor + MultiScalePixelRidge
# ---------------------------------------------------------------------------
def run_stage1(
    cache: FeatureCache,
    folds: List[Dict[str, Any]],
    work_dir: Path,
    recency_power: float = 0.0,
) -> Dict[str, Dict[str, np.ndarray]]:
    print("\n=== STAGE 1: Physical Priors + PerPixelAffineAnchor + MultiScalePixelRidge ===")
    all_val_idx = np.concatenate([f["val_idx"] for f in folds])
    n_val_total = len(all_val_idx)
    n_test = len(cache.X_te)

    oof_phys = postprocess_predictions(cache.phys_tr[all_val_idx])
    te_phys = postprocess_predictions(cache.phys_te)
    save_oof_bundle(work_dir, "phys_prior", all_val_idx, oof_phys, te_phys)

    oof_anchor = np.empty((n_val_total, 70, 35, 4), dtype=np.float32)
    te_anchor_folds = []
    oof_ridge = np.empty((n_val_total, 70, 35, 4), dtype=np.float32)
    te_ridge_folds = []

    # Also store per-fold anchor predictions for training neural networks leak-free
    fold_anchors: Dict[str, Dict[str, np.ndarray]] = {}

    offset = 0
    for fold in folds:
        t0 = time.time()
        trn_idx = fold["trn_idx"]
        val_idx = fold["val_idx"]
        sw = build_recency_weights(cache.t_tr, trn_idx, power=recency_power)

        anchor = PerPixelAffineAnchor().fit(
            cache.X_tr[trn_idx],
            cache.Y_tr[trn_idx],
            cache.t_tr[trn_idx],
            cache.static,
            terrain_dict=cache.terrain_dict,
            dyn_feats=cache.dyn_tr[trn_idx],
            sample_weights=sw,
        )
        anc_trn = anchor.predict(
            cache.X_tr[trn_idx], cache.t_tr[trn_idx], cache.static,
            terrain_dict=cache.terrain_dict, dyn_feats=cache.dyn_tr[trn_idx],
        )
        anc_val = anchor.predict(
            cache.X_tr[val_idx], cache.t_tr[val_idx], cache.static,
            terrain_dict=cache.terrain_dict, dyn_feats=cache.dyn_tr[val_idx],
        )
        anc_te = anchor.predict(
            cache.X_te, cache.t_te, cache.static,
            terrain_dict=cache.terrain_dict, dyn_feats=cache.dyn_te,
        )

        ridge = MultiScalePixelRidge().fit(
            cache.X_tr[trn_idx],
            cache.Y_tr[trn_idx],
            cache.t_tr[trn_idx],
            anchor_pred=anc_trn,
            rolling_24h=cache.roll_tr[trn_idx],
            sample_weights=sw,
        )
        rdg_val = ridge.predict(cache.X_tr[val_idx], cache.t_tr[val_idx], anc_val, rolling_24h=cache.roll_tr[val_idx])
        rdg_te = ridge.predict(cache.X_te, cache.t_te, anc_te, rolling_24h=cache.roll_te)

        k = len(val_idx)
        oof_anchor[offset : offset + k] = anc_val
        oof_ridge[offset : offset + k] = rdg_val
        offset += k
        te_anchor_folds.append(anc_te)
        te_ridge_folds.append(rdg_te)

        fold_anchors[fold["name"]] = {
            "anc_trn": anc_trn.astype(np.float32),
            "anc_val": anc_val.astype(np.float32),
            "anc_te": anc_te.astype(np.float32),
        }

        s_anc = compute_skill_score(postprocess_predictions(anc_val), cache.Y_tr[val_idx], cache.t_tr[val_idx])["score"]
        s_rdg = compute_skill_score(postprocess_predictions(rdg_val), cache.Y_tr[val_idx], cache.t_tr[val_idx])["score"]
        print(
            f"  [{fold['name']}] n_trn={len(trn_idx)} n_val={len(val_idx)} | "
            f"Anchor={s_anc:.5f} | PixelRidge={s_rdg:.5f} (alphas={ridge.best_alphas}) | {time.time() - t0:.1f}s"
        )

    save_oof_bundle(work_dir, "anchor", all_val_idx, oof_anchor, np.mean(te_anchor_folds, axis=0))
    save_oof_bundle(work_dir, "pixel_ridge", all_val_idx, oof_ridge, np.mean(te_ridge_folds, axis=0))

    # Cache fold anchors for stage2
    anc_cache_path = work_dir / "fold_anchors_cache.npz"
    np.savez(
        anc_cache_path,
        **{
            f"{fn}_{k}": v
            for fn, fd in fold_anchors.items()
            for k, v in fd.items()
        },
    )
    return fold_anchors


# ---------------------------------------------------------------------------
# Neural Training Helpers (PyTorch A100 bf16 + EMA + Same-Hour Mixup)
# ---------------------------------------------------------------------------
def _predict_neural(
    model: nn.Module,
    x_gfs: np.ndarray,
    x_wrf: np.ndarray,
    anchor: np.ndarray,
    hours: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    amp_dtype = get_amp_dtype(device)
    out = []
    n = len(x_gfs)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xg = torch.from_numpy(x_gfs[s:e]).to(device, non_blocking=True)
            xw = torch.from_numpy(x_wrf[s:e]).to(device, non_blocking=True)
            xa = torch.from_numpy(anchor[s:e]).to(device, non_blocking=True)
            hr = torch.from_numpy(hours[s:e]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(xg, xw, xa, hr)
            out.append(pred.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def train_one_neural_run(
    arch_name: str,
    config: Dict[str, Any],
    cache: FeatureCache,
    trn_idx: np.ndarray,
    anc_trn: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    val_idx: Optional[np.ndarray] = None,
    anc_val: Optional[np.ndarray] = None,
    mixup_alpha: float = 0.4,
    mixup_stop_frac: float = 0.75,
    recency_power: float = 0.0,
) -> Tuple[nn.Module, int, float, Optional[np.ndarray]]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    norm_stats = compute_norm_stats(
        cache.x_gfs_tr[trn_idx],
        cache.x_wrf_tr[trn_idx],
        anc_trn,
        cache.Y_tr[trn_idx],
    )
    model = build_neural_model(
        arch_name=arch_name,
        config=config,
        grid_coords=cache.grid_coords,
        terrain_static=cache.terrain_dict["terrain_stack"],
        norm_stats=norm_stats,
    ).to(device)

    criterion = OfficialSkillLoss(grad_weight=float(config.get("grad_weight", 0.04))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)

    warmup_ep = min(3, max(1, epochs // 8))
    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        progress = float(ep_idx - warmup_ep) / float(max(1, epochs - warmup_ep))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    ema = ModelEMA(model, decay=0.994)
    amp_dtype = get_amp_dtype(device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Pre-move fold training arrays to CPU pinned-friendly contiguous buffers
    xg_trn = np.ascontiguousarray(cache.x_gfs_tr[trn_idx])
    xw_trn = np.ascontiguousarray(cache.x_wrf_tr[trn_idx])
    y_trn = np.ascontiguousarray(cache.Y_tr[trn_idx])
    h_trn = np.ascontiguousarray(cache.h_tr[trn_idx])
    sw_trn = build_recency_weights(cache.t_tr, trn_idx, power=recency_power)
    prob_trn = sw_trn / sw_trn.sum()

    # Track valid t-1 and t+1 targets strictly inside trn_idx for ConvGRU3D aux loss
    is_convgru = arch_name == "convgru3d"
    if is_convgru:
        trn_pos_map = {int(orig_i): local_i for local_i, orig_i in enumerate(trn_idx)}
        prev_local = np.array([trn_pos_map.get(int(cache.prev_idx_tr[orig_i]), -1) for orig_i in trn_idx], dtype=np.int64)
        next_local = np.array([trn_pos_map.get(int(cache.next_idx_tr[orig_i]), -1) for orig_i in trn_idx], dtype=np.int64)

    n_trn = len(trn_idx)
    best_score = -1e9
    best_epoch = epochs
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_pred: Optional[np.ndarray] = None

    rng = np.random.default_rng(seed)
    mixup_cutoff = int(np.floor(epochs * mixup_stop_frac))

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        if recency_power > 0.0:
            order = rng.choice(n_trn, size=n_trn, replace=True, p=prob_trn)
        else:
            order = rng.permutation(n_trn)

        ep_losses = []
        do_mixup = (mixup_alpha > 0.0) and (ep <= mixup_cutoff)

        for s in range(0, n_trn, batch_size):
            b = order[s : s + batch_size]
            xg = torch.from_numpy(xg_trn[b]).to(device, non_blocking=True)
            xw = torch.from_numpy(xw_trn[b]).to(device, non_blocking=True)
            xa = torch.from_numpy(anc_trn[b]).to(device, non_blocking=True)
            hr = torch.from_numpy(h_trn[b]).to(device, non_blocking=True)
            yy = torch.from_numpy(y_trn[b]).to(device, non_blocking=True)

            if do_mixup and not is_convgru:
                xg, xw, xa, yy = same_hour_mixup_batch(xg, xw, xa, hr, yy, alpha=mixup_alpha)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                if is_convgru:
                    pred_t, pred_prev, pred_next = model(xg, xw, xa, hr, return_aux=True)
                    loss = criterion(pred_t, yy)
                    p_idx = prev_local[b]
                    n_idx = next_local[b]
                    vp = p_idx >= 0
                    vn = n_idx >= 0
                    if vp.any():
                        yp = torch.from_numpy(y_trn[p_idx[vp]]).to(device, non_blocking=True)
                        loss = loss + 0.15 * criterion(pred_prev[torch.from_numpy(vp).to(device)], yp)
                    if vn.any():
                        yn = torch.from_numpy(y_trn[n_idx[vn]]).to(device, non_blocking=True)
                        loss = loss + 0.15 * criterion(pred_next[torch.from_numpy(vn).to(device)], yn)
                else:
                    pred_t = model(xg, xw, xa, hr)
                    loss = criterion(pred_t, yy)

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

            ema.update(model)
            ep_losses.append(float(loss.detach().item()))

        scheduler.step()

        if val_idx is not None and anc_val is not None:
            with ema.apply_to(model):
                val_pred = _predict_neural(
                    model,
                    cache.x_gfs_tr[val_idx],
                    cache.x_wrf_tr[val_idx],
                    anc_val,
                    cache.h_tr[val_idx],
                    device=device,
                )
            sc_dict = compute_skill_score(
                postprocess_predictions(val_pred),
                cache.Y_tr[val_idx],
                cache.t_tr[val_idx],
                only_3h=True,
            )
            sc = sc_dict["score"]
            if sc > best_score:
                best_score = sc
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
                best_val_pred = val_pred.astype(np.float32)
            if ep == 1 or ep % 5 == 0 or ep == epochs:
                rmse_s = {k: round(v, 3) for k, v in sc_dict["rmse"].items()}
                print(
                    f"    ep {ep:02d}/{epochs:02d} | loss={np.mean(ep_losses):.4f} | "
                    f"val_3h={sc:.5f} (best={best_score:.5f}@{best_epoch}) | {rmse_s} | {time.time() - t_ep:.1f}s"
                )
        else:
            if ep == 1 or ep % 5 == 0 or ep == epochs:
                print(
                    f"    [full refit] ep {ep:02d}/{epochs:02d} | loss={np.mean(ep_losses):.4f} | "
                    f"{time.time() - t_ep:.1f}s"
                )

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    else:
        model.load_state_dict(ema.shadow, strict=True)
    return model, best_epoch, best_score, best_val_pred


# ---------------------------------------------------------------------------
# Family 5: LightGBM Tabular GBDT (Per-Variable)
# ---------------------------------------------------------------------------
def train_lgbm_cv(
    cache: FeatureCache,
    folds: List[Dict[str, Any]],
    fold_anchors: Dict[str, Dict[str, np.ndarray]],
    work_dir: Path,
    hour_stride: int = 3,
) -> Optional[Dict[str, np.ndarray]]:
    try:
        import lightgbm as lgb
    except ImportError:
        print("[LightGBM] lightgbm not installed; skipping GBDT family.")
        return None

    print("\n=== Family 5: LightGBM Physics GBDT (3-Fold Temporal CV) ===")
    all_val_idx = np.concatenate([f["val_idx"] for f in folds])
    oof_lgb = np.empty((len(all_val_idx), 70, 35, 4), dtype=np.float32)
    te_preds = []

    offset = 0
    for fold in folds:
        t0 = time.time()
        fn = fold["name"]
        trn_idx = fold["trn_idx"]
        val_idx = fold["val_idx"]
        anc_trn = fold_anchors[fn]["anc_trn"]
        anc_val = fold_anchors[fn]["anc_val"]
        anc_te = fold_anchors[fn]["anc_te"]

        # Subsample training hours by stride (e.g., every 3h -> ~700h * 2450 = 1.7M rows)
        sub_mask = (np.arange(len(trn_idx)) % hour_stride) == 0
        sub_trn_idx = trn_idx[sub_mask]
        sub_anc_trn = anc_trn[sub_mask]

        X_tr_tab, _ = build_lgbm_pixel_features(
            cache.X_tr, cache.t_tr, cache.static, cache.terrain_dict,
            cache.roll_tr, cache.dyn_tr, sub_anc_trn, sample_indices=sub_trn_idx,
        )
        X_va_tab, va_shape = build_lgbm_pixel_features(
            cache.X_tr, cache.t_tr, cache.static, cache.terrain_dict,
            cache.roll_tr, cache.dyn_tr, anc_val, sample_indices=val_idx,
        )
        X_te_tab, te_shape = build_lgbm_pixel_features(
            cache.X_te, cache.t_te, cache.static, cache.terrain_dict,
            cache.roll_te, cache.dyn_te, anc_te, sample_indices=None,
        )

        # Validation early stopping only on 3h rows
        va_3h_mask = (cache.h_tr[val_idx] % 3) == 0
        va_3h_pix = np.repeat(va_3h_mask, 70 * 35)

        val_out = np.empty((len(val_idx), 70, 35, 4), dtype=np.float32)
        te_out = np.empty((len(cache.X_te), 70, 35, 4), dtype=np.float32)

        for v_idx, v_name in enumerate(VARS):
            y_tr_res = (cache.Y_tr[sub_trn_idx, :, :, v_idx] - sub_anc_trn[..., v_idx]).reshape(-1)
            y_va_res = (cache.Y_tr[val_idx, :, :, v_idx] - anc_val[..., v_idx]).reshape(-1)

            dtrain = lgb.Dataset(X_tr_tab, label=y_tr_res)
            dval = lgb.Dataset(X_va_tab[va_3h_pix], label=y_va_res[va_3h_pix], reference=dtrain)
            params = {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.05,
                "num_leaves": 95,
                "min_child_samples": 120,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
                "n_jobs": -1,
                "verbose": -1,
                "seed": 42 + v_idx,
            }
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=900,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            val_res_pred = booster.predict(X_va_tab).reshape(va_shape)
            te_res_pred = booster.predict(X_te_tab).reshape(te_shape)
            val_out[..., v_idx] = anc_val[..., v_idx] + val_res_pred.astype(np.float32)
            te_out[..., v_idx] = anc_te[..., v_idx] + te_res_pred.astype(np.float32)

        k = len(val_idx)
        oof_lgb[offset : offset + k] = val_out
        offset += k
        te_preds.append(te_out)
        sc = compute_skill_score(postprocess_predictions(val_out), cache.Y_tr[val_idx], cache.t_tr[val_idx])["score"]
        print(f"  [{fn}] LightGBM val_3h={sc:.5f} | {time.time() - t0:.1f}s")

    te_mean = np.mean(te_preds, axis=0).astype(np.float32)
    save_oof_bundle(work_dir, "lgbm", all_val_idx, oof_lgb, te_mean)
    return {"val_idx": all_val_idx, "oof_pred": oof_lgb, "test_pred": te_mean}


# ---------------------------------------------------------------------------
# OOF Stacking Optimizer (Per-Variable & Nested Band-Aware Check)
# ---------------------------------------------------------------------------
def _fit_simplex_weights_for_var(
    preds_m: np.ndarray,  # (M, N_eval, H, W)
    target: np.ndarray,   # (N_eval, H, W)
    l2_reg: float = 1e-3,
) -> np.ndarray:
    m = preds_m.shape[0]
    p_flat = preds_m.reshape(m, -1).astype(np.float64)
    y_flat = target.reshape(-1).astype(np.float64)
    assert p_flat.shape[1] == y_flat.shape[0], f"shape mismatch {preds_m.shape} vs {target.shape}"
    w0 = np.ones(m, dtype=np.float64) / float(m)
    # Gram-matrix form: MSE(w) = w'Gw - 2b'w + c (fast, avoids touching millions of pixels per eval)
    n_el = float(y_flat.shape[0])
    gram = (p_flat @ p_flat.T) / n_el
    b_vec = (p_flat @ y_flat) / n_el
    c_const = float(y_flat @ y_flat) / n_el

    try:
        from scipy.optimize import minimize

        def obj(w: np.ndarray) -> float:
            mse = float(w @ gram @ w - 2.0 * (b_vec @ w) + c_const)
            rmse = float(np.sqrt(max(mse, 0.0) + 1e-12))
            return rmse + l2_reg * float(np.sum((w - w0) ** 2))

        res = minimize(
            obj,
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 200, "ftol": 1e-9},
        )
        w = np.clip(res.x, 0.0, 1.0)
        return (w / np.maximum(w.sum(), 1e-12)).astype(np.float32)
    except ImportError:
        # Pure-NumPy projected gradient fallback on simplex
        w = w0.copy()
        lr = 0.2
        for _ in range(250):
            mse = float(w @ gram @ w - 2.0 * (b_vec @ w) + c_const)
            rmse = np.sqrt(max(mse, 0.0) + 1e-12)
            grad = (gram @ w - b_vec) / rmse + 2.0 * l2_reg * (w - w0)
            w = w - lr * grad
            # Simplex projection
            u = np.sort(w)[::-1]
            cssv = np.cumsum(u) - 1.0
            ind = np.arange(1, m + 1)
            cond = u - cssv / ind > 0
            rho = ind[cond][-1]
            theta = cssv[cond][-1] / float(rho)
            w = np.maximum(w - theta, 0.0)
        return w.astype(np.float32)


def optimize_ensemble_blend(
    bundles: Dict[str, Dict[str, np.ndarray]],
    cache: FeatureCache,
    folds: List[Dict[str, Any]],
) -> Dict[str, Any]:
    # Keep models sharing the full OOF index set
    all_val_idx = np.concatenate([f["val_idx"] for f in folds])
    valid_names = [
        name for name, b in bundles.items()
        if len(b["val_idx"]) == len(all_val_idx) and np.array_equal(b["val_idx"], all_val_idx)
    ]
    if not valid_names:
        raise RuntimeError("No aligned OOF bundles found for stacking.")

    # Filter to 3h evaluation mask matching Kaggle
    mask_3h = (cache.h_tr[all_val_idx] % 3) == 0
    eval_idx = all_val_idx[mask_3h]
    Y_eval = cache.Y_tr[eval_idx]

    oof_stack = np.stack([bundles[n]["oof_pred"][mask_3h] for n in valid_names], axis=0)  # (M, N3, 70, 35, 4)
    m = len(valid_names)

    # 1. Global per-variable weights
    w_global = np.zeros((m, 4), dtype=np.float32)
    for v_idx in range(4):
        w_global[:, v_idx] = _fit_simplex_weights_for_var(oof_stack[..., v_idx], Y_eval[..., v_idx])

    # Evaluate global blend in nested leave-one-fold-out CV vs band-aware blend
    dem = cache.terrain_dict["dem"]
    band_edges = [2500.0, 4200.0]
    band_masks = [dem < band_edges[0], (dem >= band_edges[0]) & (dem < band_edges[1]), dem >= band_edges[1]]

    fold_ids = np.concatenate([np.full(len(f["val_idx"]), fi) for fi, f in enumerate(folds)])[mask_3h]
    nested_global = np.empty_like(Y_eval, dtype=np.float32)
    nested_band = np.empty_like(Y_eval, dtype=np.float32)

    for fi in range(len(folds)):
        tr_idx_f = np.flatnonzero(fold_ids != fi)
        va_idx_f = np.flatnonzero(fold_ids == fi)
        # Materialize explicit (M, n, 70, 35, 4) slices to avoid NumPy advanced-index axis reordering
        stack_tr = oof_stack[:, tr_idx_f]
        stack_va = oof_stack[:, va_idx_f]
        y_tr_f = Y_eval[tr_idx_f]
        for v_idx in range(4):
            wg = _fit_simplex_weights_for_var(stack_tr[..., v_idx], y_tr_f[..., v_idx])
            nested_global[va_idx_f, :, :, v_idx] = np.tensordot(wg, stack_va[..., v_idx], axes=(0, 0))
            for bm in band_masks:
                if not bm.any():
                    continue
                p_tr_b = stack_tr[..., v_idx][:, :, bm]   # (M, n_tr, n_pix_band)
                y_tr_b = y_tr_f[..., v_idx][:, bm]        # (n_tr, n_pix_band)
                wb = _fit_simplex_weights_for_var(p_tr_b, y_tr_b, l2_reg=5e-3)
                p_va_b = stack_va[..., v_idx][:, :, bm]
                blended_b = np.tensordot(wb, p_va_b, axes=(0, 0))  # (n_va, n_pix_band)
                tmp = nested_band[va_idx_f, :, :, v_idx]            # (n_va, 70, 35) copy
                tmp[:, bm] = blended_b
                nested_band[va_idx_f, :, :, v_idx] = tmp

    sc_global = compute_skill_score(postprocess_predictions(nested_global), Y_eval, only_3h=False)
    sc_band = compute_skill_score(postprocess_predictions(nested_band), Y_eval, only_3h=False)

    print("\n=== OOF Stacking Nested CV Comparison ===")
    print(f"  Global per-var blend : {sc_global['score']:.5f} | {sc_global['rmse']}")
    print(f"  Band-aware blend     : {sc_band['score']:.5f} | {sc_band['rmse']}")

    use_band = sc_band["score"] > (sc_global["score"] + 0.0005)
    if use_band:
        w_band = np.zeros((3, m, 4), dtype=np.float32)
        for bi, bm in enumerate(band_masks):
            for v_idx in range(4):
                w_band[bi, :, v_idx] = _fit_simplex_weights_for_var(
                    oof_stack[..., v_idx][:, :, bm], Y_eval[..., v_idx][:, bm], l2_reg=5e-3
                )
        blend_cfg = {
            "mode": "band",
            "band_edges": band_edges,
            "model_names": valid_names,
            "weights": w_band,
            "nested_cv_score": float(sc_band["score"]),
        }
    else:
        blend_cfg = {
            "mode": "global",
            "model_names": valid_names,
            "weights": w_global,
            "nested_cv_score": float(sc_global["score"]),
        }

    print("  Selected blend weights (per variable RH, T, U, V):")
    w_disp = w_global if not use_band else np.mean(blend_cfg["weights"], axis=0)
    for mi, mname in enumerate(valid_names):
        print(f"    {mname:18s} -> {np.round(w_disp[mi], 3).tolist()}")

    return blend_cfg


# ---------------------------------------------------------------------------
# Stage 2: Deep Learning Zoo + GBDT Tournament
# ---------------------------------------------------------------------------
NEURAL_FAMILY_SPECS: Dict[str, Dict[str, Any]] = {
    "cross_attn_unet": {
        "arch": "cross_attn_unet",
        "epochs": 42,
        "lr": 1.4e-3,
        "batch_size": 96,
        "config": {"dim": 96, "gfs_dim": 128, "pixel_emb_dim": 24, "grad_weight": 0.04},
    },
    "vit_fno": {
        "arch": "vit_fno",
        "epochs": 42,
        "lr": 1.2e-3,
        "batch_size": 96,
        "config": {"dim": 192, "n_blocks": 5, "n_heads": 6, "gfs_dim": 128, "pixel_emb_dim": 24, "grad_weight": 0.04},
    },
    "convgru3d": {
        "arch": "convgru3d",
        "epochs": 38,
        "lr": 1.4e-3,
        "batch_size": 96,
        "config": {
            "sub_frame_indices": (5, 6, 7, 8, 9),
            "sub_offsets": (-2, -1, 0, 1, 2),
            "gru_dim": 96,
            "dec_dim": 80,
            "pixel_emb_dim": 20,
            "grad_weight": 0.04,
        },
    },
}


def run_stage2(
    cache: FeatureCache,
    folds: List[Dict[str, Any]],
    work_dir: Path,
    device: torch.device,
    families: Sequence[str],
    quick: bool = False,
    skip_gbdt: bool = False,
    recency_power: float = 0.0,
    extra_oof_dir: Optional[str] = None,
) -> Dict[str, Any]:
    anc_cache_path = work_dir / "fold_anchors_cache.npz"
    if not anc_cache_path.exists():
        fold_anchors = run_stage1(cache, folds, work_dir, recency_power=recency_power)
    else:
        raw_anc = np.load(anc_cache_path)
        fold_anchors = {
            f["name"]: {
                "anc_trn": raw_anc[f"{f['name']}_anc_trn"],
                "anc_val": raw_anc[f"{f['name']}_anc_val"],
                "anc_te": raw_anc[f"{f['name']}_anc_te"],
            }
            for f in folds
        }

    all_val_idx = np.concatenate([f["val_idx"] for f in folds])
    best_epochs_record: Dict[str, List[int]] = {}

    for fam in families:
        if fam not in NEURAL_FAMILY_SPECS:
            raise ValueError(f"Unknown neural family '{fam}'")
        cached_oof = work_dir / "oof" / f"{fam}_oof.npz"
        if cached_oof.exists() and not quick:
            c_data = np.load(cached_oof)
            if "best_epochs" in c_data.files:
                best_epochs_record[fam] = c_data["best_epochs"].tolist()
            print(f"[Skip] Using cached OOF for '{fam}' -> {cached_oof} (best_epochs={best_epochs_record.get(fam)})")
            continue
        spec = NEURAL_FAMILY_SPECS[fam]
        cfg = dict(spec["config"])
        cfg["gfs_ch"] = int(cache.x_gfs_tr.shape[1])
        cfg["wrf_ch"] = int(cache.x_wrf_tr.shape[1])
        epochs = 3 if quick else int(spec["epochs"])
        bs = int(spec["batch_size"])
        lr = float(spec["lr"])

        print(f"\n=== Training Neural Family '{fam}' (3-Fold Temporal CV, epochs={epochs}, dev={device}) ===")
        oof_pred = np.empty((len(all_val_idx), 70, 35, 4), dtype=np.float32)
        te_fold_preds = []
        best_eps = []

        offset = 0
        for fi, fold in enumerate(folds):
            fn = fold["name"]
            trn_idx = fold["trn_idx"]
            val_idx = fold["val_idx"]
            anc_trn = fold_anchors[fn]["anc_trn"]
            anc_val = fold_anchors[fn]["anc_val"]
            anc_te = fold_anchors[fn]["anc_te"]

            print(f"  -> {fam} · {fn} (n_trn={len(trn_idx)}, n_val={len(val_idx)})")
            model, best_ep, best_sc, val_p = train_one_neural_run(
                arch_name=spec["arch"],
                config=cfg,
                cache=cache,
                trn_idx=trn_idx,
                anc_trn=anc_trn,
                seed=100 * fi + 7,
                epochs=epochs,
                batch_size=bs,
                lr=lr,
                device=device,
                val_idx=val_idx,
                anc_val=anc_val,
                recency_power=recency_power,
            )
            te_p = _predict_neural(
                model, cache.x_gfs_te, cache.x_wrf_te, anc_te, cache.h_te, device=device, batch_size=bs
            )
            k = len(val_idx)
            oof_pred[offset : offset + k] = val_p
            offset += k
            te_fold_preds.append(te_p)
            best_eps.append(best_ep)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        best_epochs_record[fam] = best_eps
        save_oof_bundle(
            work_dir,
            fam,
            all_val_idx,
            oof_pred,
            np.mean(te_fold_preds, axis=0),
            extra={"best_epochs": np.asarray(best_eps, dtype=np.int64)},
        )

    if not skip_gbdt and not quick:
        train_lgbm_cv(cache, folds, fold_anchors, work_dir, hour_stride=3)

    bundles = load_all_oof_bundles(work_dir, extra_oof_dir=extra_oof_dir)
    summary_df = evaluate_oof_summary(bundles, cache, folds)
    print("\n=== CV Leaderboard Summary (3-Fold Temporal OOF, Official 3h Metric) ===")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(work_dir / "oof_summary.csv", index=False)

    blend_cfg = optimize_ensemble_blend(bundles, cache, folds)
    # Persist blend_config + optimal epoch counts
    meta_out = {
        "blend": {
            "mode": blend_cfg["mode"],
            "model_names": blend_cfg["model_names"],
            "weights": blend_cfg["weights"].tolist(),
            "band_edges": blend_cfg.get("band_edges"),
            "nested_cv_score": blend_cfg["nested_cv_score"],
        },
        "best_epochs": best_epochs_record,
    }
    with open(work_dir / "blend_config.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    return meta_out


# ---------------------------------------------------------------------------
# Stage 3: Full-Data Multi-Seed Refit + Unified Export (models/modelo.pt + submission.csv)
# ---------------------------------------------------------------------------
def run_full_submit(
    cache: FeatureCache,
    folds: List[Dict[str, Any]],
    work_dir: Path,
    device: torch.device,
    families: Sequence[str],
    refit_seeds: Sequence[int] = (0, 1),
    quick: bool = False,
    recency_power: float = 0.0,
    models_out_path: Optional[Path] = None,
    sub_out_path: Optional[Path] = None,
    data_dir: Optional[str] = None,
) -> None:
    print("\n=== STAGE 3: Full-Data Multi-Seed Refit & Unified Export (models/modelo.pt) ===")
    n_full = len(cache.X_tr)
    full_idx = np.arange(n_full, dtype=np.int64)
    sw_full = build_recency_weights(cache.t_tr, full_idx, power=recency_power)

    # Load CV blend config if available, else build from available OOFs
    blend_json_path = work_dir / "blend_config.json"
    if blend_json_path.exists():
        with open(blend_json_path, "r", encoding="utf-8") as f:
            meta_cfg = json.load(f)
        blend_cfg = meta_cfg["blend"]
        best_epochs_record = meta_cfg.get("best_epochs", {})
    else:
        bundles = load_all_oof_bundles(work_dir)
        if bundles:
            bcfg = optimize_ensemble_blend(bundles, cache, folds)
            blend_cfg = {
                "mode": bcfg["mode"],
                "model_names": bcfg["model_names"],
                "weights": bcfg["weights"].tolist(),
                "band_edges": bcfg.get("band_edges"),
                "nested_cv_score": bcfg["nested_cv_score"],
            }
        else:
            blend_cfg = {
                "mode": "global",
                "model_names": ["anchor", "pixel_ridge"] + list(families),
                "weights": None,
                "nested_cv_score": None,
            }
        best_epochs_record = {}

    # 1. Fit Anchor & PixelRidge on 100% of train.npz
    anchor_full = PerPixelAffineAnchor().fit(
        cache.X_tr, cache.Y_tr, cache.t_tr, cache.static,
        terrain_dict=cache.terrain_dict, dyn_feats=cache.dyn_tr, sample_weights=sw_full,
    )
    anc_tr_full = anchor_full.predict(
        cache.X_tr, cache.t_tr, cache.static,
        terrain_dict=cache.terrain_dict, dyn_feats=cache.dyn_tr,
    )
    ridge_full = MultiScalePixelRidge().fit(
        cache.X_tr, cache.Y_tr, cache.t_tr,
        anchor_pred=anc_tr_full, rolling_24h=cache.roll_tr, sample_weights=sw_full,
    )

    # Determine which neural families have non-trivial blend weight
    model_names_cfg = list(blend_cfg["model_names"])
    weights_arr = np.asarray(blend_cfg["weights"], dtype=np.float32) if blend_cfg["weights"] is not None else None
    active_neural: List[str] = []
    for fam in families:
        if weights_arr is None or fam not in model_names_cfg:
            active_neural.append(fam)
            continue
        mi = model_names_cfg.index(fam)
        max_w = float(weights_arr[mi].max()) if weights_arr.ndim == 2 else float(weights_arr[:, mi, :].max())
        if max_w >= 0.01:
            active_neural.append(fam)
        else:
            print(f"  [Skip Refit] Neural family '{fam}' has max blend weight {max_w:.4f} < 0.01")

    neural_entries: List[Dict[str, Any]] = []
    norm_stats_full = compute_norm_stats(cache.x_gfs_tr, cache.x_wrf_tr, anc_tr_full, cache.Y_tr)

    for fam in active_neural:
        spec = NEURAL_FAMILY_SPECS[fam]
        cfg = dict(spec["config"])
        cfg["gfs_ch"] = int(cache.x_gfs_tr.shape[1])
        cfg["wrf_ch"] = int(cache.x_wrf_tr.shape[1])
        if fam in best_epochs_record and best_epochs_record[fam]:
            ep_opt = int(np.clip(round(np.median(best_epochs_record[fam])), 10, spec["epochs"]))
        else:
            ep_opt = int(spec["epochs"])
        epochs = 3 if quick else ep_opt
        bs = int(spec["batch_size"])
        lr = float(spec["lr"])

        for seed in refit_seeds:
            print(f"  -> Refitting {fam} on 100% train ({n_full}h) | seed={seed} | epochs={epochs}")
            model, _, _, _ = train_one_neural_run(
                arch_name=spec["arch"],
                config=cfg,
                cache=cache,
                trn_idx=full_idx,
                anc_trn=anc_tr_full,
                seed=int(seed),
                epochs=epochs,
                batch_size=bs,
                lr=lr,
                device=device,
                val_idx=None,
                anc_val=None,
                recency_power=recency_power,
            )
            # Store neural weights in float16 to guarantee < 95 MB unified checkpoint
            sd_fp16 = {
                k: (v.detach().cpu().half() if torch.is_floating_point(v) else v.detach().cpu())
                for k, v in model.state_dict().items()
            }
            neural_entries.append(
                {
                    "family": fam,
                    "arch": spec["arch"],
                    "seed": int(seed),
                    "config": cfg,
                    "norm_stats": norm_stats_full,
                    "state_dict": sd_fp16,
                }
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Optional LightGBM full refit if lgbm is in blend with weight >= 0.01
    lgbm_payload = None
    if "lgbm" in model_names_cfg and weights_arr is not None:
        mi = model_names_cfg.index("lgbm")
        max_w = float(weights_arr[mi].max()) if weights_arr.ndim == 2 else float(weights_arr[:, mi, :].max())
        if max_w >= 0.01:
            try:
                import lightgbm as lgb

                print("  -> Refitting LightGBM on 100% train...")
                sub_idx = full_idx[::3]
                X_full_tab, _ = build_lgbm_pixel_features(
                    cache.X_tr, cache.t_tr, cache.static, cache.terrain_dict,
                    cache.roll_tr, cache.dyn_tr, anc_tr_full[sub_idx], sample_indices=sub_idx,
                )
                boosters: Dict[str, List[str]] = {}
                for v_idx, v_name in enumerate(VARS):
                    y_res = (cache.Y_tr[sub_idx, :, :, v_idx] - anc_tr_full[sub_idx, :, :, v_idx]).reshape(-1)
                    dtrain = lgb.Dataset(X_full_tab, label=y_res)
                    params = {
                        "objective": "regression",
                        "metric": "rmse",
                        "learning_rate": 0.05,
                        "num_leaves": 95,
                        "min_child_samples": 120,
                        "subsample": 0.8,
                        "subsample_freq": 1,
                        "colsample_bytree": 0.8,
                        "reg_alpha": 1.0,
                        "reg_lambda": 5.0,
                        "n_jobs": -1,
                        "verbose": -1,
                        "seed": 100 + v_idx,
                    }
                    booster = lgb.train(params, dtrain, num_boost_round=450)
                    boosters[v_name] = [booster.model_to_string()]
                lgbm_payload = {"boosters": boosters}
            except ImportError:
                pass

    # Re-normalize blend weights over models actually packed into models/modelo.pt
    available_names = ["anchor", "pixel_ridge"] + active_neural + (["lgbm"] if lgbm_payload else [])
    if weights_arr is not None:
        keep_idx = [model_names_cfg.index(n) for n in available_names if n in model_names_cfg]
        kept_names = [n for n in available_names if n in model_names_cfg]
        if weights_arr.ndim == 2:
            w_sub = weights_arr[keep_idx, :]
            w_sub = w_sub / np.maximum(w_sub.sum(axis=0, keepdims=True), 1e-8)
        else:
            w_sub = weights_arr[:, keep_idx, :]
            w_sub = w_sub / np.maximum(w_sub.sum(axis=1, keepdims=True), 1e-8)
        final_blend = {
            "mode": blend_cfg["mode"],
            "model_names": kept_names,
            "weights": w_sub,
            "band_edges": blend_cfg.get("band_edges"),
        }
    else:
        m_av = len(available_names)
        final_blend = {
            "mode": "global",
            "model_names": available_names,
            "weights": np.full((m_av, 4), 1.0 / float(m_av), dtype=np.float32),
        }

    if models_out_path is None:
        models_out_path = REPO_ROOT / "models" / "modelo.pt"
    models_out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt_payload = {
        "version": "1.0",
        "offsets": list(OFFSETS_DEFAULT),
        "anchor": anchor_full.to_dict(),
        "pixel_ridge": ridge_full.to_dict(),
        "neural_models": neural_entries,
        "lgbm_models": lgbm_payload,
        "blend": final_blend,
        "nested_cv_score": blend_cfg.get("nested_cv_score"),
    }
    torch.save(ckpt_payload, str(models_out_path))
    size_mb = models_out_path.stat().st_size / 1e6
    print(f"[Export] Saved unified checkpoint -> {models_out_path} ({size_mb:.2f} MB)")
    if size_mb >= 100.0:
        print(f"WARNING: Checkpoint size {size_mb:.2f} MB >= 100 MB GitHub limit!")

    # Generate Kaggle submission directly from saved unified checkpoint (proves 100% parity!)
    print("[Submission] Running end-to-end predict_from_checkpoint() on test.npz...")
    P_test = predict_from_checkpoint(
        models_out_path,
        cache.X_te,
        cache.t_te,
        cache.static,
        device=str(device),
        batch_size=64,
    )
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

    assert sub.shape == (646800, 5), f"Unexpected submission shape: {sub.shape}"
    assert list(sub.columns) == ["id", "RH", "T", "U", "V"]
    assert not sub.isna().any().any(), "Submission contains NaNs!"
    assert (sub["RH"] >= 0.0).all() and (sub["RH"] <= 100.0).all(), "RH out of [0, 100]"

    if sub_out_path is None:
        sub_out_path = work_dir / "submission.csv"
    sub.to_csv(sub_out_path, index=False)
    zip_path = sub_out_path.with_suffix(".csv.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sub_out_path, arcname="submission.csv")

    print(f"[Submission] Verified {sub.shape} -> {sub_out_path} & {zip_path}")
    print(sub[list(VARS)].describe().T[["min", "mean", "max"]].round(3))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab Pro A100 Multi-Paradigm Downscaler Pipeline")
    ap.add_argument(
        "--stage",
        default="all",
        choices=["stage1", "stage2", "full_submit", "all"],
        help="Pipeline stage to execute.",
    )
    ap.add_argument("--data-dir", default=None, help="Directory with train.npz/test.npz/static.npz")
    ap.add_argument("--work-dir", default=str(REPO_ROOT / "work_a100"), help="Directory for OOF & checkpoints")
    ap.add_argument("--extra-oof-dir", default=None, help="Optional dir with teammate *_oof.npz bundles")
    ap.add_argument(
        "--families",
        default="cross_attn_unet,vit_fno,convgru3d",
        help="Comma-separated neural families from {cross_attn_unet,vit_fno,convgru3d}",
    )
    ap.add_argument("--refit-seeds", default="0,1", help="Comma-separated seeds for Stage 3 full-data refit")
    ap.add_argument("--recency-power", type=float, default=0.0, help="Seasonal recency weighting exponent")
    ap.add_argument("--skip-gbdt", action="store_true", help="Skip LightGBM family")
    ap.add_argument("--quick", action="store_true", help="Fast smoke run (3 epochs)")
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

    print(
        f"[Env] Device={device} | AMP={get_amp_dtype(device)} | Stage={args.stage} | "
        f"Families={families} | Quick={quick}"
    )
    cache = FeatureCache(data_dir=args.data_dir)
    folds = make_temporal_folds(cache.t_tr, embargo_hours=12)

    if args.stage in ("stage1", "all"):
        fold_anchors = run_stage1(cache, folds, work_dir, recency_power=args.recency_power)
        bundles = load_all_oof_bundles(work_dir, extra_oof_dir=args.extra_oof_dir)
        print("\n=== Stage 1 Summary ===")
        print(evaluate_oof_summary(bundles, cache, folds).to_string(index=False))

    if args.stage in ("stage2", "all"):
        run_stage2(
            cache=cache,
            folds=folds,
            work_dir=work_dir,
            device=device,
            families=families,
            quick=quick,
            skip_gbdt=args.skip_gbdt,
            recency_power=args.recency_power,
            extra_oof_dir=args.extra_oof_dir,
        )

    if args.stage in ("full_submit", "all"):
        run_full_submit(
            cache=cache,
            folds=folds,
            work_dir=work_dir,
            device=device,
            families=families,
            refit_seeds=seeds,
            quick=quick,
            recency_power=args.recency_power,
            models_out_path=Path(args.models_out),
            sub_out_path=Path(args.sub_out) if args.sub_out else None,
            data_dir=args.data_dir,
        )


if __name__ == "__main__":
    main()

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import OFFICIAL_DENOMS, PlanConfig, THERMO_IDX, VARS, WIND_IDX
from .dataset import (
    build_purged_temporal_splits,
    compute_fold_stats,
    compute_recency_weights,
    evaluate_official_skill,
    prepare_dataset_arrays,
)
from .losses import ThermoPhysicsLoss, WindPhysicsLoss
from .models import (
    FullResDilatedThermoNet,
    FullResDilatedWindNet,
    ThermoExpertNet,
    WindExpertNet,
)
from .physics import compute_grid_sample_coords, compute_static_topography


def build_expert_model(
    family: str,
    expert_type: str,
    grid_coords: np.ndarray,
    topo_bundle: Dict[str, np.ndarray],
    config: PlanConfig,
    center_index: int,
) -> nn.Module:
    if family == "unet":
        if expert_type == "thermo":
            return ThermoExpertNet(
                grid_coords=grid_coords,
                topo_bundle=topo_bundle,
                base_channels=config.thermo_base_channels,
                static_embed_channels=config.static_embed_channels,
                center_index=center_index,
                dropout=config.dropout,
                lapse_rate_k_per_km=config.lapse_rate_k_per_km,
            )
        return WindExpertNet(
            grid_coords=grid_coords,
            topo_bundle=topo_bundle,
            base_channels=config.wind_base_channels,
            static_embed_channels=config.static_embed_channels,
            center_index=center_index,
            dropout=config.dropout,
            lapse_rate_k_per_km=config.lapse_rate_k_per_km,
        )
    if family == "dilated":
        if expert_type == "thermo":
            return FullResDilatedThermoNet(
                grid_coords=grid_coords,
                topo_bundle=topo_bundle,
                base_channels=config.dilated_thermo_channels,
                static_embed_channels=config.static_embed_channels,
                center_index=center_index,
                dropout=config.dropout,
                lapse_rate_k_per_km=config.lapse_rate_k_per_km,
            )
        return FullResDilatedWindNet(
            grid_coords=grid_coords,
            topo_bundle=topo_bundle,
            base_channels=config.dilated_wind_channels,
            static_embed_channels=config.static_embed_channels,
            center_index=center_index,
            dropout=config.dropout,
            lapse_rate_k_per_km=config.lapse_rate_k_per_km,
        )
    raise ValueError(f"Unknown model family: {family}")


def optimize_blend_weights_oof(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    true_y: np.ndarray,
    times: np.ndarray,
    step: float = 0.02,
) -> Dict[str, Dict[str, float]]:
    """
    Find optimal convex weight w_v in [0, 1] per variable on official 3h OOF predictions:
      blend_v = (1 - w_v) * pred_a_v + w_v * pred_b_v
    """
    hours = np.array([int(str(t)[-2:]) for t in times], dtype=np.int64)
    mask = (hours % 3) == 0
    pa = pred_a[mask] if np.any(mask) else pred_a
    pb = pred_b[mask] if np.any(mask) else pred_b
    yt = true_y[mask] if np.any(mask) else true_y

    grid = np.arange(0.0, 1.0 + 1e-9, step)
    weights: Dict[str, Dict[str, float]] = {}
    for idx, var_name in enumerate(VARS):
        best_w = 0.0
        best_rmse = 1e9
        a_v = pa[..., idx]
        b_v = pb[..., idx]
        y_v = yt[..., idx]
        for w in grid:
            cand = (1.0 - w) * a_v + w * b_v
            if idx == 0:
                cand = np.clip(cand, 0.0, 100.0)
            rmse = float(np.sqrt(np.mean((cand - y_v) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_w = float(round(w, 4))
        weights[var_name] = {"unet": round(1.0 - best_w, 4), "dilated": best_w}
    return weights


def apply_family_blend(
    pred_unet: np.ndarray,
    pred_dilated: np.ndarray,
    blend_weights: Dict[str, Dict[str, float]],
) -> np.ndarray:
    out = np.empty_like(pred_unet, dtype=np.float32)
    for idx, var_name in enumerate(VARS):
        w_u = float(blend_weights[var_name]["unet"])
        w_d = float(blend_weights[var_name]["dilated"])
        out[..., idx] = w_u * pred_unet[..., idx] + w_d * pred_dilated[..., idx]
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def state_dict_to_cpu(state_dict: Dict[str, torch.Tensor], fp16: bool = False) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        t = tensor.detach().cpu()
        if fp16 and t.is_floating_point():
            t = t.half()
        out[key] = t
    return out


class ModelEMA:
    """Exponential Moving Average of model weights for smoother generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())


def _partial_official_skill(
    pred_2ch: np.ndarray,
    true_2ch: np.ndarray,
    var_names: Tuple[str, str],
    clip_first_rh: bool,
    eval_mask: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, float]]:
    if eval_mask is not None and np.any(eval_mask):
        pred_2ch = pred_2ch[eval_mask]
        true_2ch = true_2ch[eval_mask]
    pred_eval = pred_2ch.copy()
    if clip_first_rh:
        pred_eval[..., 0] = np.clip(pred_eval[..., 0], 0.0, 100.0)
    rmse = np.sqrt(np.mean((pred_eval - true_2ch) ** 2, axis=(0, 1, 2)))
    per_var = {var_names[0]: float(rmse[0]), var_names[1]: float(rmse[1])}
    skill = float(
        1.0
        - 0.5
        * (
            per_var[var_names[0]] / OFFICIAL_DENOMS[var_names[0]]
            + per_var[var_names[1]] / OFFICIAL_DENOMS[var_names[1]]
        )
    )
    return skill, per_var


@torch.no_grad()
def predict_expert_arrays(
    model: nn.Module,
    expert_type: str,
    arrays: Dict[str, np.ndarray],
    indices: np.ndarray,
    stats: Dict[str, np.ndarray],
    center_index: int,
    device: str,
    batch_size: int = 64,
    use_amp: bool = True,
) -> np.ndarray:
    model.eval()
    var_slice = THERMO_IDX if expert_type == "thermo" else WIND_IDX
    idx_list = list(var_slice)

    mu_x = torch.tensor(stats["mu_x"], dtype=torch.float32, device=device)
    sd_x = torch.tensor(stats["sd_x"], dtype=torch.float32, device=device)
    mu_d = torch.tensor(stats["mu_derived"], dtype=torch.float32, device=device)
    sd_d = torch.tensor(stats["sd_derived"], dtype=torch.float32, device=device)
    r_clim = torch.tensor(stats["r_clim"][..., idx_list], dtype=torch.float32, device=device)
    res_sd = torch.tensor(stats["res_sd"][idx_list], dtype=torch.float32, device=device)

    amp_enabled = use_amp and (device == "cuda")
    outputs: List[np.ndarray] = []

    for start in range(0, len(indices), batch_size):
        b_idx = indices[start : start + batch_size]
        seq_raw = torch.tensor(arrays["seq"][b_idx], dtype=torch.float32, device=device)
        der_raw = torch.tensor(arrays["derived"][b_idx], dtype=torch.float32, device=device)
        anchor_b = torch.tensor(arrays["anchor"][b_idx][..., idx_list], dtype=torch.float32, device=device)
        hours_l = torch.tensor(arrays["hours"][b_idx], dtype=torch.long, device=device)

        x_seq_norm = (seq_raw - mu_x) / sd_x
        x_der_norm = (der_raw - mu_d) / sd_d
        x_curr_phys = seq_raw[:, center_index]

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            if expert_type == "thermo":
                pred_norm, _ = model(x_seq_norm, x_der_norm, x_curr_phys, hours_l.float())
            else:
                pred_norm = model(x_seq_norm, x_der_norm, x_curr_phys, hours_l.float())

        base_phys = anchor_b + r_clim[hours_l]
        pred_phys = base_phys + pred_norm.float() * res_sd
        outputs.append(pred_phys.cpu().numpy())

    out = np.concatenate(outputs, axis=0).astype(np.float32)
    if expert_type == "thermo":
        out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out


def _make_grad_scaler(enabled: bool):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_single_expert(
    expert_type: str,
    arrays_tr: Dict[str, np.ndarray],
    y_tr: np.ndarray,
    times_tr: np.ndarray,
    train_idx: np.ndarray,
    val_idx: Optional[np.ndarray],
    stats: Dict[str, np.ndarray],
    grid_coords: np.ndarray,
    topo_bundle: Dict[str, np.ndarray],
    config: PlanConfig,
    seed: int,
    device: str,
    fold_label: str,
    override_epochs: Optional[int] = None,
    family: str = "unet",
) -> Dict:
    seed_everything(seed)
    center_index = list(config.offsets).index(0)

    model = build_expert_model(
        family=family,
        expert_type=expert_type,
        grid_coords=grid_coords,
        topo_bundle=topo_bundle,
        config=config,
        center_index=center_index,
    ).to(device)

    if expert_type == "thermo":
        criterion: nn.Module = ThermoPhysicsLoss(
            lambda_td=config.lambda_td,
            lambda_grad_t=config.lambda_grad_t,
        ).to(device)
        epochs = override_epochs if override_epochs is not None else config.thermo_epochs
        lr = config.thermo_lr
        var_idx = list(THERMO_IDX)
        var_names = ("RH", "T")
    else:
        criterion = WindPhysicsLoss(
            lambda_speed=config.lambda_wind_speed,
            lambda_div_vort=config.lambda_wind_div_vort,
        ).to(device)
        epochs = override_epochs if override_epochs is not None else config.wind_epochs
        lr = config.wind_lr
        var_idx = list(WIND_IDX)
        var_names = ("U", "V")

    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.weight_decay)
    steps_per_epoch = int(math.ceil(len(train_idx) / config.batch_size))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(steps_per_epoch * 2, max(1, total_steps // 10))
    scheduler = _build_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    amp_enabled = config.use_amp and (device == "cuda")
    scaler = _make_grad_scaler(enabled=amp_enabled)
    ema = ModelEMA(model, decay=config.ema_decay)

    mu_x = torch.tensor(stats["mu_x"], dtype=torch.float32, device=device)
    sd_x = torch.tensor(stats["sd_x"], dtype=torch.float32, device=device)
    mu_d = torch.tensor(stats["mu_derived"], dtype=torch.float32, device=device)
    sd_d = torch.tensor(stats["sd_derived"], dtype=torch.float32, device=device)
    r_clim = torch.tensor(stats["r_clim"][..., var_idx], dtype=torch.float32, device=device)
    res_sd = torch.tensor(stats["res_sd"][var_idx], dtype=torch.float32, device=device)

    recency_w = compute_recency_weights(times_tr, train_idx, config.recency_alpha)
    train_hours = arrays_tr["hours"][train_idx]
    hour_to_pos = {h: np.where(train_hours == h)[0] for h in range(24)}
    val_3h_mask = None
    if val_idx is not None:
        val_hours = arrays_tr["hours"][val_idx]
        val_3h_mask = (val_hours % 3) == 0

    best_skill = -1e9
    best_epoch = epochs
    best_per_var: Dict[str, float] = {}
    best_state = state_dict_to_cpu(model.state_dict(), fp16=False)
    best_source = "raw"

    print(
        f"[{fold_label} | {family}/{expert_type}] params={n_params:,} | train={len(train_idx)} "
        f"| val={0 if val_idx is None else len(val_idx)} | epochs={epochs} | device={device}"
    )

    order_positions = np.arange(len(train_idx), dtype=np.int64)
    for ep in range(1, epochs + 1):
        model.train()
        np.random.shuffle(order_positions)
        t0 = time.time()
        running_loss = 0.0
        seen = 0

        for start in range(0, len(order_positions), config.batch_size):
            pos_b = order_positions[start : start + config.batch_size]
            b_idx = train_idx[pos_b]
            seq_np = arrays_tr["seq"][b_idx]
            der_np = arrays_tr["derived"][b_idx]
            anchor_np = arrays_tr["anchor"][b_idx][..., var_idx]
            true_np = y_tr[b_idx][..., var_idx]
            w_np = recency_w[pos_b]

            # Exact same-hour Mixup: preserves diurnal solar geometry and 00 UTC WRF reset regime
            if config.mixup_alpha > 0.0 and config.mixup_prob > 0.0 and (np.random.rand() < config.mixup_prob):
                partner_pos = np.empty_like(pos_b)
                for idx_i, p_i in enumerate(pos_b):
                    pool = hour_to_pos[int(train_hours[p_i])]
                    partner_pos[idx_i] = pool[np.random.randint(len(pool))]
                p_idx = train_idx[partner_pos]
                lam = np.random.beta(config.mixup_alpha, config.mixup_alpha, size=len(pos_b)).astype(np.float32)
                lam = np.maximum(lam, 1.0 - lam)
                l_seq = lam[:, None, None, None, None]
                l_4d = lam[:, None, None, None]
                seq_np = l_seq * seq_np + (1.0 - l_seq) * arrays_tr["seq"][p_idx]
                der_np = l_4d * der_np + (1.0 - l_4d) * arrays_tr["derived"][p_idx]
                anchor_np = l_4d * anchor_np + (1.0 - l_4d) * arrays_tr["anchor"][p_idx][..., var_idx]
                true_np = l_4d * true_np + (1.0 - l_4d) * y_tr[p_idx][..., var_idx]
                w_np = lam * w_np + (1.0 - lam) * recency_w[partner_pos]

            w_b = torch.tensor(w_np, dtype=torch.float32, device=device)
            seq_raw = torch.tensor(seq_np, dtype=torch.float32, device=device)
            der_raw = torch.tensor(der_np, dtype=torch.float32, device=device)
            anchor_b = torch.tensor(anchor_np, dtype=torch.float32, device=device)
            true_b = torch.tensor(true_np, dtype=torch.float32, device=device)
            hours_l = torch.tensor(arrays_tr["hours"][b_idx], dtype=torch.long, device=device)

            x_seq_norm = (seq_raw - mu_x) / sd_x
            x_der_norm = (der_raw - mu_d) / sd_d
            if config.gfs_noise_std > 0.0:
                x_seq_norm = x_seq_norm + torch.randn_like(x_seq_norm) * config.gfs_noise_std
                x_der_norm = x_der_norm + torch.randn_like(x_der_norm) * (0.5 * config.gfs_noise_std)
            x_curr_phys = seq_raw[:, center_index]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                if expert_type == "thermo":
                    pred_norm, td_aux = model(x_seq_norm, x_der_norm, x_curr_phys, hours_l.float())
                else:
                    pred_norm = model(x_seq_norm, x_der_norm, x_curr_phys, hours_l.float())
                    td_aux = None

            base_phys = anchor_b + r_clim[hours_l]
            with torch.amp.autocast(device_type="cuda", enabled=False):
                if expert_type == "thermo":
                    loss = criterion(pred_norm.float(), td_aux.float(), base_phys, res_sd, true_b, w_b)
                else:
                    loss = criterion(pred_norm.float(), base_phys, res_sd, true_b, w_b)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            bs = len(b_idx)
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(1, seen)
        elapsed = time.time() - t0

        if val_idx is not None:
            pred_raw = predict_expert_arrays(
                model,
                expert_type,
                arrays_tr,
                val_idx,
                stats,
                center_index,
                device,
                batch_size=config.eval_batch_size,
                use_amp=config.use_amp,
            )
            skill_raw, per_var_raw = _partial_official_skill(
                pred_raw,
                y_tr[val_idx][..., var_idx],
                var_names,
                clip_first_rh=(expert_type == "thermo"),
                eval_mask=val_3h_mask,
            )

            cand_skill, cand_pv, cand_state, cand_src = (
                skill_raw,
                per_var_raw,
                model.state_dict(),
                "raw",
            )

            if ep >= 4:
                raw_backup = copy.deepcopy(model.state_dict())
                model.load_state_dict(ema.shadow)
                pred_ema = predict_expert_arrays(
                    model,
                    expert_type,
                    arrays_tr,
                    val_idx,
                    stats,
                    center_index,
                    device,
                    batch_size=config.eval_batch_size,
                    use_amp=config.use_amp,
                )
                skill_ema, per_var_ema = _partial_official_skill(
                    pred_ema,
                    y_tr[val_idx][..., var_idx],
                    var_names,
                    clip_first_rh=(expert_type == "thermo"),
                    eval_mask=val_3h_mask,
                )
                model.load_state_dict(raw_backup)
                if skill_ema > cand_skill:
                    cand_skill, cand_pv, cand_state, cand_src = (
                        skill_ema,
                        per_var_ema,
                        ema.shadow,
                        "ema",
                    )

            saved_tag = ""
            if cand_skill > best_skill:
                best_skill = cand_skill
                best_epoch = ep
                best_per_var = cand_pv
                best_state = state_dict_to_cpu(cand_state, fp16=False)
                best_source = cand_src
                saved_tag = f" *best({cand_src})*"

            if ep in (1, 5, 10, 15, 20, 25, 30, 35, epochs) or saved_tag:
                pv_str = " ".join(f"{k}={v:.4f}" for k, v in cand_pv.items())
                print(
                    f"  ep {ep:02d}/{epochs:02d} | loss={train_loss:.4f} "
                    f"| val_3h={cand_skill:.4f} ({pv_str}) | {elapsed:.1f}s{saved_tag}"
                )
        else:
            if ep in (1, 10, 20, epochs):
                print(f"  ep {ep:02d}/{epochs:02d} | loss={train_loss:.4f} | {elapsed:.1f}s")

    if val_idx is None:
        best_state = state_dict_to_cpu(ema.shadow, fp16=False)
        best_source = "ema"

    # Recompute exact validation prediction with best weights
    val_pred = None
    if val_idx is not None:
        model.load_state_dict(best_state)
        val_pred = predict_expert_arrays(
            model,
            expert_type,
            arrays_tr,
            val_idx,
            stats,
            center_index,
            device,
            batch_size=config.eval_batch_size,
            use_amp=config.use_amp,
        )

    return {
        "expert_type": expert_type,
        "best_skill": float(best_skill),
        "best_epoch": int(best_epoch),
        "best_per_var": best_per_var,
        "best_source": best_source,
        "n_params": int(n_params),
        "state_dict_fp32": best_state,
        "val_pred": val_pred,
    }


def run_plan_experiment(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    t_tr: np.ndarray,
    x_te: Optional[np.ndarray],
    t_te: Optional[np.ndarray],
    static_raw: Dict[str, np.ndarray],
    config: PlanConfig,
    output_dir: Path,
    bundle_path: Optional[Path] = None,
    device: Optional[str] = None,
) -> Dict:
    """
    Execute complete Plan training, OOF validation, test inference, and bundle export.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    center_index = list(config.offsets).index(0)

    topo_bundle = compute_static_topography(
        static_raw["dem"], static_raw["wrf_lats"], static_raw["wrf_lons"]
    )
    grid_coords = compute_grid_sample_coords(
        static_raw["gfs_lats"],
        static_raw["gfs_lons"],
        static_raw["wrf_lats"],
        static_raw["wrf_lons"],
    )

    arrays_tr = prepare_dataset_arrays(x_tr, t_tr, static_raw, topo_bundle, config)
    arrays_te = (
        prepare_dataset_arrays(x_te, t_te, static_raw, topo_bundle, config)
        if x_te is not None and t_te is not None
        else None
    )

    splits = build_purged_temporal_splits(
        times=t_tr,
        mode=config.mode,
        n_folds=config.n_folds,
        purge_hours=config.purge_hours,
        holdout_start=config.holdout_start,
    )

    families = ("unet", "dilated") if config.use_dual_family else ("unet",)
    oof_by_family: Dict[str, np.ndarray] = {fam: np.zeros_like(y_tr, dtype=np.float32) for fam in families}
    test_preds_by_family: Dict[str, List[np.ndarray]] = {fam: [] for fam in families}
    oof_filled = np.zeros(len(t_tr), dtype=bool)
    bundle_members: List[Dict] = []
    fold_metrics: List[Dict] = []

    best_epochs_t: Dict[str, List[int]] = {fam: [] for fam in families}
    best_epochs_w: Dict[str, List[int]] = {fam: [] for fam in families}

    for f_idx, (trn_idx, val_idx, fold_name) in enumerate(splits):
        stats = compute_fold_stats(
            x_gfs=x_tr,
            derived_gfs=arrays_tr["derived"],
            y_true=y_tr,
            anchor=arrays_tr["anchor"],
            times=t_tr,
            train_idx=trn_idx,
            config=config,
        )
        oof_filled[val_idx] = True

        for fam_idx, fam in enumerate(families):
            seed_base = config.seed + fam_idx * 500 + f_idx * 10
            res_thermo = train_single_expert(
                expert_type="thermo",
                arrays_tr=arrays_tr,
                y_tr=y_tr,
                times_tr=t_tr,
                train_idx=trn_idx,
                val_idx=val_idx,
                stats=stats,
                grid_coords=grid_coords,
                topo_bundle=topo_bundle,
                config=config,
                seed=seed_base + 1,
                device=dev,
                fold_label=fold_name,
                family=fam,
            )
            res_wind = train_single_expert(
                expert_type="wind",
                arrays_tr=arrays_tr,
                y_tr=y_tr,
                times_tr=t_tr,
                train_idx=trn_idx,
                val_idx=val_idx,
                stats=stats,
                grid_coords=grid_coords,
                topo_bundle=topo_bundle,
                config=config,
                seed=seed_base + 2,
                device=dev,
                fold_label=fold_name,
                family=fam,
            )

            best_epochs_t[fam].append(res_thermo["best_epoch"])
            best_epochs_w[fam].append(res_wind["best_epoch"])

            fold_val_pred = np.concatenate([res_thermo["val_pred"], res_wind["val_pred"]], axis=-1)
            oof_by_family[fam][val_idx] = fold_val_pred

            skill_3h, pv_3h = evaluate_official_skill(fold_val_pred, y_tr[val_idx], t_tr[val_idx], only_3h=True)
            skill_all, pv_all = evaluate_official_skill(fold_val_pred, y_tr[val_idx], t_tr[val_idx], only_3h=False)
            print(
                f"[{fold_name} | {fam} SUMMARY] official_3h={skill_3h:.5f} | official_all={skill_all:.5f} "
                f"| RH={pv_3h['RH']:.3f} T={pv_3h['T']:.4f} U={pv_3h['U']:.4f} V={pv_3h['V']:.4f}"
            )

            fold_metrics.append(
                {
                    "fold": fold_name,
                    "family": fam,
                    "skill_3h": skill_3h,
                    "skill_all": skill_all,
                    "rmse_3h": pv_3h,
                    "thermo_best_epoch": res_thermo["best_epoch"],
                    "wind_best_epoch": res_wind["best_epoch"],
                }
            )

            bundle_members.append(
                {
                    "name": f"{fold_name}_{fam}",
                    "family": fam,
                    "stats": {k: v.astype(np.float32) for k, v in stats.items()},
                    "thermo_state": state_dict_to_cpu(res_thermo["state_dict_fp32"], fp16=config.save_fp16_weights),
                    "wind_state": state_dict_to_cpu(res_wind["state_dict_fp32"], fp16=config.save_fp16_weights),
                }
            )

            if arrays_te is not None:
                te_idx = np.arange(len(t_te), dtype=np.int64)
                m_t = build_expert_model(fam, "thermo", grid_coords, topo_bundle, config, center_index).to(dev)
                m_t.load_state_dict(res_thermo["state_dict_fp32"])
                p_t = predict_expert_arrays(
                    m_t, "thermo", arrays_te, te_idx, stats, center_index, dev, config.eval_batch_size, config.use_amp
                )
                del m_t

                m_w = build_expert_model(fam, "wind", grid_coords, topo_bundle, config, center_index).to(dev)
                m_w.load_state_dict(res_wind["state_dict_fp32"])
                p_w = predict_expert_arrays(
                    m_w, "wind", arrays_te, te_idx, stats, center_index, dev, config.eval_batch_size, config.use_amp
                )
                del m_w
                test_preds_by_family[fam].append(np.concatenate([p_t, p_w], axis=-1))

            if dev == "cuda":
                torch.cuda.empty_cache()

    if config.train_full_after_cv:
        all_idx = np.arange(len(t_tr), dtype=np.int64)
        full_cfg = copy.deepcopy(config)
        full_cfg.recency_alpha = config.full_recency_alpha
        full_stats = compute_fold_stats(
            x_gfs=x_tr,
            derived_gfs=arrays_tr["derived"],
            y_true=y_tr,
            anchor=arrays_tr["anchor"],
            times=t_tr,
            train_idx=all_idx,
            config=full_cfg,
        )
        for fam_idx, fam in enumerate(families):
            ep_t = max(2, int(round(float(np.median(best_epochs_t[fam])))))
            ep_w = max(2, int(round(float(np.median(best_epochs_w[fam])))))
            for s_off in config.full_seed_offsets:
                full_name = f"full_{fam}_s{s_off}"
                seed_base = config.seed + fam_idx * 500 + s_off
                res_t = train_single_expert(
                    "thermo", arrays_tr, y_tr, t_tr, all_idx, None, full_stats,
                    grid_coords, topo_bundle, full_cfg, seed_base + 1, dev, full_name,
                    override_epochs=ep_t, family=fam,
                )
                res_w = train_single_expert(
                    "wind", arrays_tr, y_tr, t_tr, all_idx, None, full_stats,
                    grid_coords, topo_bundle, full_cfg, seed_base + 2, dev, full_name,
                    override_epochs=ep_w, family=fam,
                )
                bundle_members.append(
                    {
                        "name": full_name,
                        "family": fam,
                        "stats": {k: v.astype(np.float32) for k, v in full_stats.items()},
                        "thermo_state": state_dict_to_cpu(res_t["state_dict_fp32"], fp16=config.save_fp16_weights),
                        "wind_state": state_dict_to_cpu(res_w["state_dict_fp32"], fp16=config.save_fp16_weights),
                    }
                )
                if arrays_te is not None:
                    te_idx = np.arange(len(t_te), dtype=np.int64)
                    m_t = build_expert_model(fam, "thermo", grid_coords, topo_bundle, full_cfg, center_index).to(dev)
                    m_t.load_state_dict(res_t["state_dict_fp32"])
                    p_t = predict_expert_arrays(
                        m_t, "thermo", arrays_te, te_idx, full_stats, center_index, dev, config.eval_batch_size, config.use_amp
                    )
                    del m_t

                    m_w = build_expert_model(fam, "wind", grid_coords, topo_bundle, full_cfg, center_index).to(dev)
                    m_w.load_state_dict(res_w["state_dict_fp32"])
                    p_w = predict_expert_arrays(
                        m_w, "wind", arrays_te, te_idx, full_stats, center_index, dev, config.eval_batch_size, config.use_amp
                    )
                    del m_w
                    test_preds_by_family[fam].append(np.concatenate([p_t, p_w], axis=-1))

    family_oof_summary: Dict[str, Dict] = {}
    for fam in families:
        sc3, pv3 = evaluate_official_skill(
            oof_by_family[fam][oof_filled], y_tr[oof_filled], t_tr[oof_filled], only_3h=True
        )
        sca, _ = evaluate_official_skill(
            oof_by_family[fam][oof_filled], y_tr[oof_filled], t_tr[oof_filled], only_3h=False
        )
        family_oof_summary[fam] = {"skill_3h": sc3, "skill_all": sca, "rmse_3h": pv3}
        print(
            f"[FAMILY OOF | {fam:7s}] official_3h={sc3:.5f} | official_all={sca:.5f} "
            f"| RH={pv3['RH']:.3f} T={pv3['T']:.4f} U={pv3['U']:.4f} V={pv3['V']:.4f}"
        )

    if config.use_dual_family:
        blend_weights = optimize_blend_weights_oof(
            oof_by_family["unet"][oof_filled],
            oof_by_family["dilated"][oof_filled],
            y_tr[oof_filled],
            t_tr[oof_filled],
        )
        oof_pred = apply_family_blend(oof_by_family["unet"], oof_by_family["dilated"], blend_weights)
        print(f"[OOF BLEND WEIGHTS] {blend_weights}")
    else:
        blend_weights = {v: {"unet": 1.0, "dilated": 0.0} for v in VARS}
        oof_pred = oof_by_family["unet"]

    oof_skill_3h, oof_rmse_3h = evaluate_official_skill(
        oof_pred[oof_filled], y_tr[oof_filled], t_tr[oof_filled], only_3h=True
    )
    oof_skill_all, oof_rmse_all = evaluate_official_skill(
        oof_pred[oof_filled], y_tr[oof_filled], t_tr[oof_filled], only_3h=False
    )

    print(
        f"[OVERALL OOF] official_3h={oof_skill_3h:.5f} | official_all={oof_skill_all:.5f} "
        f"| RH={oof_rmse_3h['RH']:.3f} T={oof_rmse_3h['T']:.4f} "
        f"U={oof_rmse_3h['U']:.4f} V={oof_rmse_3h['V']:.4f}"
    )

    test_pred_mean = None
    if arrays_te is not None:
        mean_by_fam = {}
        for fam in families:
            m = np.mean(test_preds_by_family[fam], axis=0).astype(np.float32)
            m[..., 0] = np.clip(m[..., 0], 0.0, 100.0)
            mean_by_fam[fam] = m
        if config.use_dual_family:
            test_pred_mean = apply_family_blend(mean_by_fam["unet"], mean_by_fam["dilated"], blend_weights)
        else:
            test_pred_mean = mean_by_fam["unet"]

    summary = {
        "config": config.to_dict(),
        "oof_skill_3h": oof_skill_3h,
        "oof_skill_all": oof_skill_all,
        "oof_rmse_3h": oof_rmse_3h,
        "oof_rmse_all": oof_rmse_all,
        "family_oof": family_oof_summary,
        "blend_weights": blend_weights,
        "folds": fold_metrics,
        "n_ensemble_members": len(bundle_members),
    }

    with open(output_dir / f"{config.name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if bundle_path is not None:
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "format_version": "plan_v2_dual",
            "config": config.to_dict(),
            "blend_weights": blend_weights,
            "summary": summary,
            "members": bundle_members,
        }
        torch.save(bundle, bundle_path)
        size_mb = bundle_path.stat().st_size / 1e6
        print(f"Saved inference bundle -> {bundle_path} ({size_mb:.2f} MB)")

    return {
        "summary": summary,
        "oof_pred": oof_pred,
        "oof_mask": oof_filled,
        "test_pred": test_pred_mean,
    }

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .config import PlanConfig, VARS
from .dataset import prepare_dataset_arrays
from .engine import apply_family_blend, build_expert_model, predict_expert_arrays
from .physics import compute_grid_sample_coords, compute_static_topography


def _cast_state_dict_fp32(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        out[key] = tensor.float() if tensor.is_floating_point() else tensor
    return out


class PlanPredictor:
    """
    Production and Kaggle inference wrapper for Plan modular physics experts.

    Loads a single exported bundle (models/plan_bundle.pt) and predicts (N, 70, 35, 4)
    in physical units [RH %, T K, U m/s, V m/s] with row 0 = south.
    """

    def __init__(
        self,
        bundle_path: Path,
        static_raw: Dict[str, np.ndarray],
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.config = PlanConfig.from_dict(bundle["config"])
        self.summary = bundle.get("summary", {})
        self.static_raw = static_raw
        self.center_index = list(self.config.offsets).index(0)

        self.topo_bundle = compute_static_topography(
            static_raw["dem"], static_raw["wrf_lats"], static_raw["wrf_lons"]
        )
        self.grid_coords = compute_grid_sample_coords(
            static_raw["gfs_lats"],
            static_raw["gfs_lons"],
            static_raw["wrf_lats"],
            static_raw["wrf_lons"],
        )

        self.blend_weights = bundle.get(
            "blend_weights", {v: {"unet": 1.0, "dilated": 0.0} for v in VARS}
        )
        self.members: List[Dict] = []
        for entry in bundle["members"]:
            fam = entry.get("family", "unet")
            thermo = build_expert_model(
                fam, "thermo", self.grid_coords, self.topo_bundle, self.config, self.center_index
            ).to(self.device)
            thermo.load_state_dict(_cast_state_dict_fp32(entry["thermo_state"]))
            thermo.eval()

            wind = build_expert_model(
                fam, "wind", self.grid_coords, self.topo_bundle, self.config, self.center_index
            ).to(self.device)
            wind.load_state_dict(_cast_state_dict_fp32(entry["wind_state"]))
            wind.eval()

            self.members.append(
                {
                    "name": entry["name"],
                    "family": fam,
                    "stats": entry["stats"],
                    "thermo": thermo,
                    "wind": wind,
                }
            )

    def predict(self, x_gfs: np.ndarray, times: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """
        Downscale GFS forecasts X (H, 17, 13, 4) with UTC timestamps ('YYYYMMDDHH')
        into 3 km WRF-like grids (H, 70, 35, 4).
        """
        arrays = prepare_dataset_arrays(
            x_gfs=x_gfs,
            times=np.asarray(times).astype(str),
            static_raw=self.static_raw,
            topo_bundle=self.topo_bundle,
            config=self.config,
        )
        indices = np.arange(len(x_gfs), dtype=np.int64)
        preds_by_fam: Dict[str, List[np.ndarray]] = {}
        for member in self.members:
            p_t = predict_expert_arrays(
                member["thermo"],
                "thermo",
                arrays,
                indices,
                member["stats"],
                self.center_index,
                self.device,
                batch_size=batch_size,
                use_amp=self.config.use_amp,
            )
            p_w = predict_expert_arrays(
                member["wind"],
                "wind",
                arrays,
                indices,
                member["stats"],
                self.center_index,
                self.device,
                batch_size=batch_size,
                use_amp=self.config.use_amp,
            )
            fam = member["family"]
            preds_by_fam.setdefault(fam, []).append(np.concatenate([p_t, p_w], axis=-1))

        mean_by_fam = {}
        for fam, plist in preds_by_fam.items():
            m = np.mean(plist, axis=0).astype(np.float32)
            m[..., 0] = np.clip(m[..., 0], 0.0, 100.0)
            mean_by_fam[fam] = m

        if "unet" in mean_by_fam and "dilated" in mean_by_fam:
            return apply_family_blend(mean_by_fam["unet"], mean_by_fam["dilated"], self.blend_weights)
        return next(iter(mean_by_fam.values()))

    def benchmark_24h(self, x_gfs: np.ndarray, times: np.ndarray) -> Tuple[np.ndarray, float]:
        n = min(24, len(x_gfs))
        max_future = max(0, max(self.config.offsets))
        end = min(len(x_gfs), n + max_future)
        t0 = time.perf_counter()
        pred = self.predict(x_gfs[:end], times[:end])[:n]
        elapsed = time.perf_counter() - t0
        return pred, elapsed


def write_and_verify_submission(
    pred_test: np.ndarray,
    times_test: np.ndarray,
    sample_submission_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """
    Format predictions to exact Kaggle template order and run strict sanity checks.
    """
    if pred_test.ndim != 4 or pred_test.shape[1:] != (70, 35, 4):
        raise ValueError(f"Expected test predictions of shape (N, 70, 35, 4), got {pred_test.shape}")
    if pred_test.shape[0] != len(times_test):
        raise ValueError("Mismatch between prediction count and test timestamps length")

    template = pd.read_csv(sample_submission_path)
    parts = template["id"].str.split("_", n=2, expand=True)
    sub_times = parts[0].astype(str)
    rows = parts[1].astype(int).to_numpy()
    cols = parts[2].astype(int).to_numpy()

    time_to_idx = {str(t): i for i, t in enumerate(times_test)}
    ti = sub_times.map(time_to_idx)
    if ti.isna().any():
        missing = sub_times[ti.isna()].unique().tolist()[:10]
        raise ValueError(f"Missing timestamps in test predictions: {missing}")
    ti_arr = ti.to_numpy(dtype=np.int64)

    flat = pred_test[ti_arr, rows, cols].copy()
    flat[:, 0] = np.clip(flat[:, 0], 0.0, 100.0)

    sub = pd.DataFrame({"id": template["id"]})
    for idx, col in enumerate(VARS):
        sub[col] = np.round(flat[:, idx], 3)

    if len(sub) != 646800:
        raise ValueError(f"Expected 646800 rows, got {len(sub)}")
    if list(sub.columns) != ["id", "RH", "T", "U", "V"]:
        raise ValueError(f"Unexpected columns: {list(sub.columns)}")
    if not sub["id"].equals(template["id"]):
        raise ValueError("Submission IDs do not match sample_submission.csv exactly")
    vals = sub[list(VARS)].to_numpy()
    if not np.isfinite(vals).all():
        raise ValueError("Submission contains NaN or Inf values")
    if not sub["RH"].between(0.0, 100.0).all():
        raise ValueError("Predicted RH outside [0, 100]")
    if not sub["T"].between(240.0, 330.0).all():
        raise ValueError("Predicted T outside plausible Kelvin range [240, 330]")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_path, index=False)

    print(f"Verified submission saved -> {output_path} ({len(sub):,} rows)")
    for col in VARS:
        s = sub[col]
        print(
            f"  {col}: min={s.min():.2f}  mean={s.mean():.2f}  std={s.std():.2f}  max={s.max():.2f}"
        )
    return sub

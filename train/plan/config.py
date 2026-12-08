from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


VARS: Tuple[str, ...] = ("RH", "T", "U", "V")
THERMO_IDX: Tuple[int, int] = (0, 1)
WIND_IDX: Tuple[int, int] = (2, 3)

OFFICIAL_DENOMS: Dict[str, float] = {
    "RH": 25.360,
    "T": 2.0652,
    "U": 2.6776,
    "V": 2.0876,
}

EVAL_HOURS_UTC: Tuple[int, ...] = (0, 3, 6, 9, 12, 15, 18, 21)

DEFAULT_OFFSETS: Tuple[int, ...] = (-12, -6, -3, -2, -1, 0, 1, 2, 3, 6, 12)
CAUSAL_OFFSETS: Tuple[int, ...] = (-12, -6, -3, -2, -1, 0)


@dataclass
class PlanConfig:
    name: str = "plan_physics_experts"
    mode: str = "cv"
    seed: int = 42
    offsets: Tuple[int, ...] = DEFAULT_OFFSETS
    lapse_rate_k_per_km: float = 5.0
    use_residual_climatology: bool = True
    use_amp: bool = True
    batch_size: int = 32
    eval_batch_size: int = 64
    num_workers: int = 0

    thermo_epochs: int = 24
    wind_epochs: int = 18
    thermo_lr: float = 1.5e-3
    wind_lr: float = 1.5e-3
    weight_decay: float = 2e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    gfs_noise_std: float = 0.03
    mixup_alpha: float = 0.0
    mixup_prob: float = 0.0

    thermo_base_channels: int = 48
    wind_base_channels: int = 56
    dilated_thermo_channels: int = 64
    dilated_wind_channels: int = 72
    static_embed_channels: int = 8
    dropout: float = 0.08
    use_dual_family: bool = True

    lambda_td: float = 0.03
    lambda_grad_t: float = 0.04
    lambda_wind_speed: float = 0.05
    lambda_wind_div_vort: float = 0.02

    n_folds: int = 5
    purge_hours: int = 24
    holdout_start: str = "2024061600"
    recency_alpha: float = 0.0
    full_recency_alpha: float = 0.35
    train_full_after_cv: bool = False
    full_seed_offsets: Tuple[int, ...] = (100,)
    save_fp16_weights: bool = True

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["offsets"] = list(self.offsets)
        data["full_seed_offsets"] = list(self.full_seed_offsets)
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "PlanConfig":
        payload = dict(data)
        if "offsets" in payload:
            payload["offsets"] = tuple(int(v) for v in payload["offsets"])
        if "full_seed_offsets" in payload:
            payload["full_seed_offsets"] = tuple(int(v) for v in payload["full_seed_offsets"])
        return cls(**payload)


def find_data_file(filename: str, extra_roots: Optional[List[Path]] = None) -> Path:
    candidates: List[Path] = []
    if extra_roots:
        candidates.extend(extra_roots)
    cwd = Path.cwd()
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend([
        repo_root / "data",
        cwd / "data",
        cwd.parent / "data",
        Path("/kaggle/input"),
        cwd,
    ])
    for root in candidates:
        if not root.exists():
            continue
        direct = root / filename
        if direct.is_file():
            return direct
        matches = sorted(root.rglob(filename))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not locate '{filename}'. Place official competition files inside data/."
    )

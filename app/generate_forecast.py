"""
Generate verified 3 km Cordillera Blanca forecast snapshots using the official
trained weights (models/modelo.pt) + Open-Meteo GFS (app/gfs_forecast.py).

Produces app/web/public/data/forecast_snapshot.json with:
  1. "live": Real-time 48h forecast from Open-Meteo GFS downscaled by models/modelo.pt.
  2. "frost_case": Historical severe Andean frost event (2024-06-24, same date shown
     in the Hackathon Participant Guide) downscaled by models/modelo.pt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from agro_engine import build_compact_scenario, build_full_payload
from downscaler import predict_from_checkpoint
from gfs_forecast import get_gfs_forecast


def _load_ckpt_metadata(ckpt_path: Path) -> Dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    blend = ckpt.get("blend", {})
    return {
        "checkpoint": ckpt_path.name,
        "size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "format_version": ckpt.get("format_version", "v2_dual_experts"),
        "families": list(blend.get("model_names", [])),
        "nested_cv_score": round(float(ckpt.get("nested_cv_score", 0.0)), 5),
        "lapse_rate_k_per_km": float(ckpt.get("lapse_rate_k_per_km", 3.45)),
    }


def generate_snapshot(
    ckpt_path: Path,
    static_path: Path,
    out_path: Path,
    forecast_hours: int = 48,
    cache_path: Path = APP_DIR / "gfs_cache.npz",
    include_frost_case: bool = True,
    device: str | None = None,
) -> Dict[str, Any]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    static = dict(np.load(str(static_path)))
    meta = _load_ckpt_metadata(ckpt_path)

    scenarios: Dict[str, Dict[str, Any]] = {}

    # 1. Live 48h GFS forecast from Open-Meteo (with local cache fallback)
    print(f"Fetching live GFS forecast ({forecast_hours}h + 12h past/future buffer)...")
    try:
        X_live, t_live = get_gfs_forecast(
            forecast_hours=forecast_hours + 12,
            past_hours=12,
            cache_path=str(cache_path),
            cache_max_age_h=2.0,
        )
        source_note = "Open-Meteo GFS Global (live) -> models/modelo.pt (3 km)"
    except Exception as exc:
        print(f"Live Open-Meteo fetch failed ({exc}); falling back to official test.npz slice.")
        te = np.load(str(REPO_ROOT / "data" / "test.npz"))
        X_live = te["X"][: forecast_hours + 24]
        t_live = te["times"][: forecast_hours + 24].astype(str)
        source_note = "Cached GFS forecast -> models/modelo.pt (3 km)"

    t0 = time.perf_counter()
    Y_live_all = predict_from_checkpoint(ckpt_path, X_live, t_live, static, device=dev)
    elapsed_live = time.perf_counter() - t0
    start_idx = min(12, max(0, len(t_live) - forecast_hours))
    end_idx = min(len(t_live), start_idx + forecast_hours)
    Y_live = Y_live_all[start_idx:end_idx]
    X_live_trim = X_live[start_idx:end_idx]
    t_live_trim = t_live[start_idx:end_idx]

    meta["inference_48h_sec"] = round(elapsed_live, 2)
    meta["inference_device"] = dev
    print(f"Live 48h inference complete in {elapsed_live:.2f}s on {dev}")

    scenarios["live"] = build_compact_scenario(
        scenario_id="live",
        label_es="Pronostico actual (48 horas)",
        label_qu="Kanan pacha qaway (48 ura)",
        label_en="Live forecast (48 hours)",
        source_note=source_note,
        Y_wrf=Y_live,
        X_gfs=X_live_trim,
        times_utc=t_live_trim,
        static=static,
    )

    # 2. Historical severe Andean frost showcase (2024-06-24, Cordillera Blanca winter)
    if include_frost_case:
        tr_path = REPO_ROOT / "data" / "train.npz"
        X_hist, t_hist = None, None
        hist_note = ""
        if tr_path.is_file():
            tr = np.load(str(tr_path))
            times_tr = tr["times"].astype(str)
            mask = (times_tr >= "2024062312") & (times_tr <= "2024062517")
            if mask.sum() >= 36:
                X_hist = tr["X"][mask]
                t_hist = times_tr[mask]
                hist_note = "Evento historico de helada (24 jun 2024) -> models/modelo.pt (3 km)"
        if X_hist is None:
            try:
                X_hist, t_hist = get_gfs_forecast(start_date="2024-06-23", end_date="2024-06-25")
                hist_note = "Open-Meteo GFS historico (24 jun 2024) -> models/modelo.pt (3 km)"
            except Exception as exc:
                print(f"Skipping historical frost case ({exc})")

        if X_hist is not None and t_hist is not None:
            Y_hist_all = predict_from_checkpoint(ckpt_path, X_hist, t_hist, static, device=dev)
            # Keep 24h centered on 2024-06-24 Peru local day (2024062405..2024062504 UTC)
            day_mask = (t_hist >= "2024062405") & (t_hist <= "2024062504")
            if day_mask.sum() >= 12:
                Y_hist = Y_hist_all[day_mask]
                X_hist_trim = X_hist[day_mask]
                t_hist_trim = t_hist[day_mask]
            else:
                Y_hist, X_hist_trim, t_hist_trim = Y_hist_all[:24], X_hist[:24], t_hist[:24]

            scenarios["frost_case"] = build_compact_scenario(
                scenario_id="frost_case",
                label_es="Helada severa (24 jun 2024)",
                label_qu="Sinchi qasa (24 jun 2024)",
                label_en="Severe frost event (Jun 24, 2024)",
                source_note=hist_note,
                Y_wrf=Y_hist,
                X_gfs=X_hist_trim,
                times_utc=t_hist_trim,
                static=static,
            )

    payload = build_full_payload(scenarios, static, meta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    print(f"Wrote forecast snapshot -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3 km Cordillera Blanca forecast snapshot")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "models" / "modelo.pt")
    parser.add_argument("--static", type=Path, default=REPO_ROOT / "data" / "static.npz")
    parser.add_argument(
        "--out",
        type=Path,
        default=APP_DIR / "web" / "public" / "data" / "forecast_snapshot.json",
    )
    parser.add_argument("--hours", type=int, default=48)
    parser.add_argument("--no-frost-case", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    generate_snapshot(
        ckpt_path=args.ckpt,
        static_path=args.static,
        out_path=args.out,
        forecast_hours=args.hours,
        include_frost_case=not args.no_frost_case,
        device=args.device,
    )


if __name__ == "__main__":
    main()

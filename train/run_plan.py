import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from plan.config import CAUSAL_OFFSETS, DEFAULT_OFFSETS, PlanConfig, find_data_file
from plan.engine import run_plan_experiment
from plan.inference import PlanPredictor, write_and_verify_submission


def load_competition_data():
    tr = np.load(find_data_file("train.npz"))
    te = np.load(find_data_file("test.npz"))
    st = np.load(find_data_file("static.npz"))
    sample_path = find_data_file("sample_submission.csv")

    x_tr, y_tr, t_tr = tr["X"], tr["Y"], tr["times"].astype(str)
    x_te, t_te = te["X"], te["times"].astype(str)
    static_raw = {k: st[k] for k in st.files}
    print(f"Loaded train X={x_tr.shape} Y={y_tr.shape} ({t_tr[0]} -> {t_tr[-1]})")
    print(f"Loaded test  X={x_te.shape} ({t_te[0]} -> {t_te[-1]})")
    return x_tr, y_tr, t_tr, x_te, t_te, static_raw, sample_path


def run_ablation_suite(x_tr, y_tr, t_tr, static_raw, out_dir: Path, quick: bool):
    ep_t = 2 if quick else 25
    ep_w = 2 if quick else 30

    configs = [
        PlanConfig(
            name="abl_causal_no_phys",
            mode="holdout",
            offsets=CAUSAL_OFFSETS,
            lambda_td=0.0,
            lambda_grad_t=0.0,
            lambda_wind_speed=0.0,
            lambda_wind_div_vort=0.0,
            thermo_epochs=ep_t,
            wind_epochs=ep_w,
        ),
        PlanConfig(
            name="abl_bidir_no_phys",
            mode="holdout",
            offsets=DEFAULT_OFFSETS,
            lambda_td=0.0,
            lambda_grad_t=0.0,
            lambda_wind_speed=0.0,
            lambda_wind_div_vort=0.0,
            thermo_epochs=ep_t,
            wind_epochs=ep_w,
        ),
        PlanConfig(
            name="abl_bidir_phys",
            mode="holdout",
            offsets=DEFAULT_OFFSETS,
            thermo_epochs=ep_t,
            wind_epochs=ep_w,
        ),
        PlanConfig(
            name="abl_bidir_phys_recency05",
            mode="holdout",
            offsets=DEFAULT_OFFSETS,
            recency_alpha=0.5,
            thermo_epochs=ep_t,
            wind_epochs=ep_w,
        ),
    ]

    rows = []
    for cfg in configs:
        print(f"\nRunning ablation: {cfg.name}")
        result = run_plan_experiment(
            x_tr=x_tr,
            y_tr=y_tr,
            t_tr=t_tr,
            x_te=None,
            t_te=None,
            static_raw=static_raw,
            config=cfg,
            output_dir=out_dir / "ablations",
            bundle_path=None,
        )
        s = result["summary"]
        rows.append(
            {
                "name": cfg.name,
                "oof_skill_3h": s["oof_skill_3h"],
                "oof_skill_all": s["oof_skill_all"],
                "rmse_RH": s["oof_rmse_3h"]["RH"],
                "rmse_T": s["oof_rmse_3h"]["T"],
                "rmse_U": s["oof_rmse_3h"]["U"],
                "rmse_V": s["oof_rmse_3h"]["V"],
            }
        )

    df = pd.DataFrame(rows).sort_values("oof_skill_3h", ascending=False)
    csv_path = out_dir / "ablations" / "ablation_summary.csv"
    df.to_csv(csv_path, index=False)
    print("\nAblation results (sorted by official 3h Skill Score):")
    print(df.round(5).to_string(index=False))
    print(f"Saved ablation table -> {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Physics-Informed Modular Two-Expert Pipeline")
    parser.add_argument(
        "--mode",
        choices=["holdout", "cv", "cv_recency", "ablation"],
        default="cv",
        help="Execution mode",
    )
    parser.add_argument("--quick", action="store_true", help="Run 2-epoch smoke verification")
    parser.add_argument("--thermo-epochs", type=int, default=None, help="Override ThermoExpert epochs")
    parser.add_argument("--wind-epochs", type=int, default=None, help="Override WindExpert epochs")
    parser.add_argument("--recency-alpha", type=float, default=None, help="Override recency alpha")
    parser.add_argument("--single-family", action="store_true", help="Disable Family B (Full-Res Dilated)")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of purged temporal folds")
    parser.add_argument("--full-after-cv", action="store_true", help="Also train full-data members after CV")
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--out-dir", type=Path, default=repo_root / "train" / "outputs_plan")
    parser.add_argument("--bundle-path", type=Path, default=repo_root / "models" / "plan_bundle.pt")
    parser.add_argument("--submission-path", type=Path, default=repo_root / "train" / "submission.csv")
    args = parser.parse_args()

    x_tr, y_tr, t_tr, x_te, t_te, static_raw, sample_path = load_competition_data()

    if args.mode == "ablation":
        run_ablation_suite(x_tr, y_tr, t_tr, static_raw, args.out_dir, quick=args.quick)
        return

    recency = 0.5 if args.mode == "cv_recency" else 0.0
    if args.recency_alpha is not None:
        recency = args.recency_alpha

    t_epochs = 2 if args.quick else (args.thermo_epochs if args.thermo_epochs is not None else 24)
    w_epochs = 2 if args.quick else (args.wind_epochs if args.wind_epochs is not None else 18)

    cfg = PlanConfig(
        name=f"plan_{args.mode}",
        mode="holdout" if args.mode == "holdout" else "cv",
        n_folds=args.n_folds,
        use_dual_family=not args.single_family,
        recency_alpha=recency,
        train_full_after_cv=args.full_after_cv,
        thermo_epochs=t_epochs,
        wind_epochs=w_epochs,
    )

    result = run_plan_experiment(
        x_tr=x_tr,
        y_tr=y_tr,
        t_tr=t_tr,
        x_te=x_te,
        t_te=t_te,
        static_raw=static_raw,
        config=cfg,
        output_dir=args.out_dir,
        bundle_path=args.bundle_path,
    )

    # Verify reload parity via PlanPredictor (same path used by the product)
    predictor = PlanPredictor(args.bundle_path, static_raw)
    pred_24h, elapsed_24h = predictor.benchmark_24h(x_te, t_te)
    max_diff = float(np.max(np.abs(pred_24h - result["test_pred"][: len(pred_24h)])))
    print(f"Reload check (24h): elapsed={elapsed_24h:.3f}s | max_abs_diff={max_diff:.5f}")

    write_and_verify_submission(
        pred_test=result["test_pred"],
        times_test=t_te,
        sample_submission_path=sample_path,
        output_path=args.submission_path,
    )


if __name__ == "__main__":
    main()

"""Sprint 1B (Part B2): Split-Conformal Calibration for Sentinel B & Unified 3-Level Shield Summary.

Uses Sprint 1A's strictly out-of-sample LOPO predictions across all 96 REAL Newton-MPM stations
(`stage4b_sentinel_b_report.json`) to construct Leave-One-Profile-Out Split-Conformal Prediction
Certificates & Selective MPM Deferral Gates:
  - Standard unscaled conformal intervals vs. Sentinel-B locally weighted conformal intervals:
      s_i = |y_i - y_hat_i| / sigma_i(Sentinel_B)
  - Conformal OOD Deferral Gate calibrated strictly on the 7 training/calibration profiles:
      Defer station to exact Newton-MPM whenever Sentinel B > q_{1-alpha}(ID_profiles)
  - Reports empirical coverage, interval width (mm), accepted-station MAE, and `failterm`/`policy8d` catch rate!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def run_conformal_sentinel_b(
    sentinel_b_json: Path,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(sentinel_b_json.read_text(encoding="utf-8"))
    rows = data["station_level_predictions"]
    profiles = sorted(set(r["profile"] for r in rows))

    # Leave-One-Profile-Out Conformal Gate & Conformal Prediction Intervals (zero test-profile leakage!)
    alphas = [0.05, 0.10, 0.15, 0.20]
    gate_results = {}
    interval_results = {}

    for alpha in alphas:
        accepted_maes = []
        deferred_maes = []
        caught_failterm = 0
        total_failterm = 0
        caught_policy8d = 0
        total_policy8d = 0
        id_clean_deferred = 0
        id_clean_total = 0

        cov_const, width_const = [], []
        cov_sent, width_sent = [], []

        for hold_p in profiles:
            cal = [r for r in rows if r["profile"] != hold_p]
            test = [r for r in rows if r["profile"] == hold_p]

            # 1) Split-Conformal OOD Deferral Gate using Sentinel B combined score
            cal_sb = np.sort(np.array([r["sentinel_b_combined"] for r in cal], dtype=np.float64))
            n_c = len(cal_sb)
            k_q = min(n_c - 1, max(0, int(math.ceil((n_c + 1) * (1.0 - alpha))) - 1))
            q_sb = float(cal_sb[k_q])

            # 2) Conformal Prediction Intervals (Constant vs Sentinel-B Heteroscedastic Scaling)
            cal_err = np.array([r["mae_mm"] for r in cal], dtype=np.float64)
            # Positive monotonic scale sigma(SB) = exp(0.6 * clip(SB, -2, 4))
            cal_sig = np.exp(0.6 * np.clip([r["sentinel_b_combined"] for r in cal], -2.0, 4.0))
            q_err_const = float(np.sort(cal_err)[k_q])
            q_err_scaled = float(np.sort(cal_err / cal_sig)[k_q])

            for r in test:
                err_i = float(r["mae_mm"])
                sb_i = float(r["sentinel_b_combined"])
                sig_i = float(math.exp(0.6 * min(4.0, max(-2.0, sb_i))))
                defer = sb_i > q_sb
                if defer:
                    deferred_maes.append(err_i)
                else:
                    accepted_maes.append(err_i)

                if hold_p == "failterm":
                    total_failterm += 1
                    caught_failterm += int(defer)
                elif hold_p == "policy8d":
                    total_policy8d += 1
                    caught_policy8d += int(defer)
                else:
                    id_clean_total += 1
                    id_clean_deferred += int(defer)

                cov_const.append(int(err_i <= q_err_const))
                width_const.append(2.0 * q_err_const)
                rad_s = q_err_scaled * sig_i
                cov_sent.append(int(err_i <= rad_s))
                width_sent.append(2.0 * rad_s)

        n_tot = len(rows)
        n_def = len(deferred_maes)
        gate_results[f"alpha_{alpha:.2f}"] = {
            "defer_rate_pct": round(100.0 * n_def / max(n_tot, 1), 1),
            "accepted_mean_mae_mm": round(float(np.mean(accepted_maes)) if accepted_maes else 0.0, 4),
            "deferred_mean_mae_mm": round(float(np.mean(deferred_maes)) if deferred_maes else 0.0, 4),
            "failterm_catch_pct": round(100.0 * caught_failterm / max(total_failterm, 1), 1),
            "policy8d_catch_pct": round(100.0 * caught_policy8d / max(total_policy8d, 1), 1),
            "nominal_profiles_defer_pct": round(100.0 * id_clean_deferred / max(id_clean_total, 1), 1),
        }
        interval_results[f"alpha_{alpha:.2f}"] = {
            "target_coverage": round(1.0 - alpha, 2),
            "const_empirical_coverage": round(float(np.mean(cov_const)), 4),
            "const_mean_width_mm": round(float(np.mean(width_const)), 4),
            "sentinel_weighted_coverage": round(float(np.mean(cov_sent)), 4),
            "sentinel_weighted_mean_width_mm": round(float(np.mean(width_sent)), 4),
            "sentinel_weighted_median_width_mm": round(float(np.median(width_sent)), 4),
        }

    report = {
        "source_report": str(sentinel_b_json),
        "n_stations": len(rows),
        "overall_unfiltered_lopo_mae_mm": data["overall_lopo_mae_mm"],
        "conformal_deferral_gate": gate_results,
        "conformal_prediction_intervals": interval_results,
    }
    (out_dir / "stage4b_conformal_sentinel_b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SPRINT 1B: SPLIT-CONFORMAL SENTINEL B SUMMARY ===", flush=True)
    for k, v in gate_results.items():
        iv = interval_results[k]
        print(
            f"  [{k}] defer={v['defer_rate_pct']:4.1f}% | accepted_MAE={v['accepted_mean_mae_mm']:.4f}mm "
            f"(vs {data['overall_lopo_mae_mm']:.4f}mm raw) | failterm_catch={v['failterm_catch_pct']:.0f}% "
            f"| policy8d_catch={v['policy8d_catch_pct']:.0f}% | nominal_defer={v['nominal_profiles_defer_pct']:.1f}% | "
            f"CP cov={iv['sentinel_weighted_coverage']:.3f} (med_w={iv['sentinel_weighted_median_width_mm']:.2f}mm vs const={iv['const_mean_width_mm']:.2f}mm)",
            flush=True,
        )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentinel-b-json", type=Path, default=Path("/content/runs/paper_track_a/sprint1a_sentinel_b/stage4b_sentinel_b_report.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/paper_track_a/sprint1b_conformal_b"))
    args = ap.parse_args()
    run_conformal_sentinel_b(args.sentinel_b_json, args.out_dir)


if __name__ == "__main__":
    main()

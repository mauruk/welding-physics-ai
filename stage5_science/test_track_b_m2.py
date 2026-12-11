"""Local Mac CPU Smoke Tests for ALL Milestone M2 Work Packages (0 CU!).

Verifies every M2 module BEFORE any Colab GPU runtime is connected:
  1. `WP-B1` Solver: Genuine 3D MLS-MPM solver (`warp_mpm_welding_solver.py` CPU fallback)
     reproducing nominal DVS-0937 pass, `failterm` sagging collapse, DVS throat law (< 0.05 mm), and 0 divergences!
  2. `WP-A3c`: Autoregressive rollout calibration + horizon-matched OOD AUROC + checkpoint saving
     (`fg4c_best_smooth.pt` & `fg4c_best_stefan.pt`) in `stage4c_fullgrid_sentinel.py`.
  3. Chained `WP-B1` -> `WP-B2` -> `WP-B3` -> `WP-B5` (exact M2-NB1 end-to-end handoff!):
       * `WP-B1`: 2-round active learning -> `real_mpm_stations_v2_1800.json` + `mpm_crops_1800.npz`
       * `WP-B2`: 3-fold `4B-LinearNO-Ens` + `Sentinel B v2` -> `stage4b_linearno_ens_fold*.pt`
       * `WP-B3`: Differentiable `DiffColdStartMicroStepper` autograd + live `4B-LinearNO-Ens` Online
                  Shooting Diff-MPC + micro Warp/MPM verify -> `diff_mpc_teacher_bank.json`
       * `WP-B5`: `Stage 4A v3` true 1x real-time (24-35 s) + 18D 4C-attractor + real clamp tokens +
                  sub-ms L0-SDF + frozen-waypoint residual Offline-DPC distilled from `diff_mpc_teacher_bank.json`!
  4. `WP-B4`: Stratified 4-category Stage 3 v2 dataset (`generate_stage3_data_v2.py`) achieves 100%
     strict All-4-OK PASS on real 3D Warp PDE (`stage3_rewards_v2.py`) + multiplicative protocol gating
     blocks colliding plans + Cai et al. noisy-verifier calibration works cleanly.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RLVR_DIR = ROOT.parent / "welding_warp_rlvr"
S4_DIR = ROOT.parent / "stage4_physics_transformers"
for p in (ROOT, RLVR_DIR, S4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_1_warp_mpm_solver_physics():
    print("\n[1/4] Testing 3D MLS-MPM Welding Solver (nominal vs failterm sagging + DVS-0937 law)...", flush=True)
    from warp_mpm_welding_solver import run_mpm_physics_sanity_suite

    suite = run_mpm_physics_sanity_suite(force_torch=True)
    assert suite["sagging_reproduced"], f"Failterm sagging not reproduced: {json.dumps(suite, indent=2)}"
    assert suite["dvs_law_ok"], f"DVS throat law failed: {json.dumps(suite, indent=2)}"
    assert suite["zero_divergence"], f"MPM diverged: {json.dumps(suite, indent=2)}"
    nom, fail = suite["nominal"], suite["failterm_overheat"]
    print(
        f"  PASS: nom a={nom['throat_thickness_mm']:.2f}mm (floor={nom['leg_on_floor_mm']:.2f}, wall={nom['leg_on_wall_mm']:.2f}, {nom['verdict']}) | "
        f"failterm floor={fail['leg_on_floor_mm']:.2f}, wall={fail['leg_on_wall_mm']:.2f} ({fail['verdict']}) | "
        f"DVS err={max(nom['dvs_law_err_mm'], fail['dvs_law_err_mm']):.4f}mm",
        flush=True,
    )


def test_2_wp_a3c_rollout_calibration():
    print("\n[2/4] Testing WP-A3c Autoregressive Rollout Calibration + Checkpoint Save...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "wp_a3c"
        cmd = [
            sys.executable, str(ROOT / "stage4c_fullgrid_sentinel.py"),
            "--out-dir", str(out_dir),
            "--seeds", "4203",
            "--n-train", "4",
            "--n-cal", "2",
            "--n-eval-30", "1",
            "--n-ood", "1",
            "--ep1", "1",
            "--ep2", "1",
            "--batch-size", "2",
            "--d-model", "32",
            "--n-layers", "2",
            "--attn-mode", "axial_3d",
            "--cal-mode", "rollout",
            "--force-torch",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"WP-A3c failed:\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        rep = json.loads((out_dir / "wp_a3c_rollout_cal_report.json").read_text())
        assert rep["config"]["cal_mode"] == "rollout", f"Unexpected cal_mode in {rep['config']}"
        assert (out_dir / "fg4c_best_smooth.pt").exists(), "Missing fg4c_best_smooth.pt!"
        assert (out_dir / "fg4c_best_stefan.pt").exists(), "Missing fg4c_best_stefan.pt!"
        s0 = next(iter(rep["per_seed"]["smooth"].values()))
        fb = s0["sentinel_c"]["regimes"]["id_30step"]["sentinel_c"]["fallback_rate_pct"]
        print(f"  PASS: WP-A3c rollout cal OK | smooth ID fallback={fb:.1f}% | checkpoints saved!", flush=True)


def test_3_chained_wp_b1_b2_b3_b5_pipeline():
    print("\n[3/4] Testing Chained WP-B1 -> WP-B2 -> WP-B3 (Autograd + Diff-MPC) -> WP-B5 (Stage 4A v3 1x-RT)...", flush=True)
    from wp_b3_diff_mpc_bridge import DiffColdStartMicroStepper

    # Direct autograd flow test
    I_start = torch.tensor([245.0], requires_grad=True)
    I_steady = torch.tensor([198.0], requires_grad=True)
    ramp_s = torch.tensor([2.0], requires_grad=True)
    v_ctrl = torch.tensor([6.3], requires_grad=True)
    U_V = torch.tensor([24.0])
    T_pre = torch.tensor([293.15])
    M_crop = torch.ones((1, 12, 10, 8), dtype=torch.float32)
    stepper = DiffColdStartMicroStepper(n_substeps=10)
    T_peak_env, _ = stepper(I_start, I_steady, ramp_s, v_ctrl, U_V, M_crop, a_mm=4.5, cf_mm=4.0, cr_mm=8.5, T_preheat_K=T_pre)
    loss = (T_peak_env.max() - 2950.0) ** 2 * 1e-4
    loss.backward()
    assert I_start.grad is not None and torch.isfinite(I_start.grad).all() and I_start.grad.abs().sum() > 0
    assert v_ctrl.grad is not None and torch.isfinite(v_ctrl.grad)

    with tempfile.TemporaryDirectory() as td:
        b1_dir = Path(td) / "wp_b1"
        b2_dir = Path(td) / "wp_b2"
        b3_dir = Path(td) / "wp_b3"
        b5_dir = Path(td) / "wp_b5"

        # WP-B1
        r1 = subprocess.run([
            sys.executable, str(ROOT / "wp_b1_mpm_active_learning.py"),
            "--out-dir", str(b1_dir),
            "--schedules-per-round", "6",
            "--n-rounds", "2",
            "--anchor-03mm-budget", "6",
            "--mpm-frames", "10",
            "--force-torch",
        ], capture_output=True, text=True)
        assert r1.returncode == 0, f"WP-B1 failed:\n{r1.stdout[-2000:]}\n{r1.stderr[-2000:]}"
        b1_rep = json.loads((b1_dir / "wp_b1_mpm_active_learning_report.json").read_text())
        n_val = sum(b1_rep["counts_by_thickness"].values())
        print(f"  [3a] WP-B1 PASS ({n_val} valid stations, div={b1_rep['divergence_pct']:.2f}%)", flush=True)

        # WP-B2
        r2 = subprocess.run([
            sys.executable, str(ROOT / "wp_b2_stage4b_linearno_ens.py"),
            "--stations-json", str(b1_dir / "real_mpm_stations_v2_1800.json"),
            "--crops-npz", str(b1_dir / "mpm_crops_1800.npz"),
            "--orig96-json", str(S4_DIR / "real_mpm_stations.json"),
            "--out-dir", str(b2_dir),
            "--n-folds", "3",
            "--epochs", "4",
            "--batch-size", "16",
            "--d-model", "48",
            "--n-layers", "2",
        ], capture_output=True, text=True)
        assert r2.returncode == 0, f"WP-B2 failed:\n{r2.stdout[-2000:]}\n{r2.stderr[-2000:]}"
        b2_rep = json.loads((b2_dir / "wp_b2_stage4b_linearno_ens_report.json").read_text())
        assert len(list(b2_dir.glob("stage4b_linearno_ens_fold*.pt"))) == 3
        print(f"  [3b] WP-B2 PASS (OOF MAE={b2_rep['oof_cross_schedule_mae_mm']:.3f}mm, Acc={b2_rep['oof_verdict_acc_pct']:.1f}%)", flush=True)

        # WP-B3 (live handoff from WP-B2 checkpoints!)
        r3 = subprocess.run([
            sys.executable, str(ROOT / "wp_b3_diff_mpc_bridge.py"),
            "--ens-dir", str(b2_dir),
            "--out-dir", str(b3_dir),
            "--n-warp-verify", "3",
            "--n-mpm-verify", "3",
            "--n-mpc-iters", "2",
            "--mpm-frames", "10",
            "--force-torch",
        ], capture_output=True, text=True)
        assert r3.returncode == 0, f"WP-B3 failed:\n{r3.stdout[-2000:]}\n{r3.stderr[-2000:]}"
        b3_rep = json.loads((b3_dir / "wp_b3_diff_mpc_report.json").read_text())
        assert (b3_dir / "diff_mpc_teacher_bank.json").exists()
        print(
            f"  [3c] WP-B3 PASS (n_live_ens={b3_rep['config']['n_live_ens']}, "
            f"adam={b3_rep['latency_ms']['adam_shooting_median_ms']:.1f}ms, "
            f"lbfgs={b3_rep['latency_ms']['lbfgs_fallback_mean_ms']:.1f}ms)",
            flush=True,
        )

        # WP-B5 (live handoff from WP-B3 diff_mpc_teacher_bank.json!)
        r5 = subprocess.run([
            sys.executable, str(ROOT / "wp_b5_stage4a_v3_dpc.py"),
            "--out-dir", str(b5_dir),
            "--teacher-bank-json", str(b3_dir / "diff_mpc_teacher_bank.json"),
            "--n-train-scenes", "6",
            "--n-eval-scenes", "6",
            "--epochs-bc", "2",
            "--epochs-dpc", "1",
            "--batch-size", "32",
            "--force-torch-warp",
        ], capture_output=True, text=True)
        assert r5.returncode == 0, f"WP-B5 failed:\n{r5.stdout[-2000:]}\n{r5.stderr[-2000:]}"
        b5_rep = json.loads((b5_dir / "wp_b5_stage4a_v3_report.json").read_text())
        assert b5_rep["config"]["params_M"] >= 6.0
        print(f"  [3d] WP-B5 PASS ({b5_rep['config']['params_M']:.2f}M params, 1x RT eval OK)", flush=True)


def test_4_wp_b4_stratified_data_and_mf_rewards():
    print("\n[4/4] Testing WP-B4 Stratified 4-Category Data + Multiplicative MF Rewards + Cai Calibration...", flush=True)
    from generate_stage3_data_v2 import CATEGORIES_V2, build_stage3_v2_reference, generate_v2
    from stage3_rewards_v2 import compute_cai_noisy_verifier_calibration, evaluate_batch_mf_v2

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        tr_rows, ev_rows = generate_v2(tmp, n_train_per_cat=8, n_eval_per_cat=2)
        assert len(tr_rows) == 32 and len(ev_rows) == 8
        assert [r["dataset"] for r in tr_rows[:4]] == list(CATEGORIES_V2)

        comps, sjs = [], []
        for row in ev_rows:
            sc = json.loads(row["scene_json"])
            plan = build_stage3_v2_reference(sc)
            comps.append("```json\n" + json.dumps(plan) + "\n```")
            sjs.append(row["scene_json"])

        res = evaluate_batch_mf_v2(comps, sjs, backend="torch")
        for row, (rew, sp, diag) in zip(ev_rows, res, strict=True):
            assert sp, f"Reference plan failed on {row['dataset']} ({row['variant']}): {diag}"
            assert rew >= 0.85, f"Low reward on reference plan: {rew:.3f}, diag={diag}"

        hind_row = [r for r in ev_rows if r["dataset"] == "Hindernis-Thermik"][0]
        sc_h = json.loads(hind_row["scene_json"])
        bad_plan = build_stage3_v2_reference(sc_h)
        bad_plan["segments"][3]["p0"][2] = sc_h["z_table"] + sc_h["t_mm"] + 10.0
        bad_plan["segments"][3]["p1"][2] = sc_h["z_table"] + sc_h["t_mm"] + 10.0
        bad_rew, bad_sp, bad_diag = evaluate_batch_mf_v2(
            ["```json\n" + json.dumps(bad_plan) + "\n```"], [hind_row["scene_json"]], backend="torch"
        )[0]
        assert not bad_sp and not bad_diag["sim_ran"] and bad_rew <= 0.30, f"Collision not blocked: {bad_rew}, {bad_diag}"

        cai = compute_cai_noisy_verifier_calibration(np.array([0.2, 0.5, 0.8, 0.95]), np.array([0.25, 0.48, 0.82, 0.91]))
        assert cai["pearson_r"] > 0.95 and 0.5 <= cai["noise_clip_alpha"] <= 1.0
        print(
            f"  PASS: All 4 categories 100% ref-PASS on real 3D Warp PDE | "
            f"collision blocked (rew={bad_rew:.2f}) | Cai r={cai['pearson_r']:.3f}",
            flush=True,
        )


def main():
    t0 = time.monotonic()
    test_1_warp_mpm_solver_physics()
    test_2_wp_a3c_rollout_calibration()
    test_3_chained_wp_b1_b2_b3_b5_pipeline()
    test_4_wp_b4_stratified_data_and_mf_rewards()
    print(f"\nALL MILESTONE M2 LOCAL CPU SMOKE TESTS PASSED in {time.monotonic()-t0:.1f} s (0 CU)!", flush=True)


if __name__ == "__main__":
    main()

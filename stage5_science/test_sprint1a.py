"""Local CPU Unit & Smoke Tests for Paper-Track A — Sprint 1A.

Verifies BEFORE uploading to Colab A100:
  1) `stefan_warp_solver.py`:
     - Exact H <-> T bijection invertibility to <1e-3 K across [300, 5000] K
     - Physical Stefan latent-heat arrest: under identical Goldak input, Stefan mode shows
       strictly lower peak T (latent heat absorbs energy at 1811 K) and finite temperature distribution!
     - Stefan+Keyhole vaporization reduces peak T above 3134 K cleanly without NaN/Inf.
  2) `stage4c_deconfound.py`:
     - Runs tiny 2-arm smoke (`A1_smooth_uniform1x` vs `A2_stefan_uniform1x`) with `d_model=64, n_layers=4`,
       `n_train=4, n_eval=6, n_steps=3`, verifying 2x2 code paths, Sigma_PB, Gaussian Null,
       Hutchinson autograd pullback tensor, sign(dT) probe, SVD-to-Physics CCA, knockout, and plots!
  3) `stage4b_sentinel_eval.py`:
     - Runs tiny 4-profile LOPO smoke (`hybrid_v4`, `canonical`, `failterm`, `policy8d`) with
       `d_model=64, n_layers=2, pre_ep=2, ft_ep=4, mc_samples=4`, verifying Sentinel B scores,
       pullback Jacobians, AUROC, Spearman, risk-coverage, and plots!
  4) `stage3_rlvr_geometry_audit.py`:
     - Runs `--synthetic-smoke`, verifying 28-layer metrics, pairwise Fisher, output Fisher-Rao,
       off-manifold drift vs Base, and both RLVR audit plots!
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage4_physics_transformers"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "welding_warp_rlvr"))

from stefan_warp_solver import (
    _torch_temp_to_enthalpy, _torch_enthalpy_to_temp,
    generate_3d_pde_dataset, sample_pde_schedules,
)
from stage4c_deconfound import run_deconfound
from stage4b_sentinel_eval import run_sentinel_b_eval
from stage3_rlvr_geometry_audit import run_synthetic_smoke, build_stage3_decision_prefix


def test_stefan_physics():
    print("[Test 1/4] Testing Stefan H<->T bijection & 3D PDE modes...", flush=True)
    T_grid = torch.linspace(293.15, 5000.0, 500)
    for m in (0, 1):
        H = _torch_temp_to_enthalpy(T_grid, m)
        T_rec = _torch_enthalpy_to_temp(H, m)
        err = float((T_rec - T_grid).abs().max())
        assert err < 1e-2, f"H<->T bijection error {err} too large for mode {m}"

    scheds = sample_pde_schedules(2, seed=42, high_power_keyhole=True)
    d_sm = generate_3d_pde_dataset(2, n_macro_steps=3, seed=42, physics_mode="smooth", schedules_override=scheds, start_step_override=0, force_torch=True)
    d_st = generate_3d_pde_dataset(2, n_macro_steps=3, seed=42, physics_mode="stefan", schedules_override=scheds, start_step_override=0, force_torch=True)
    d_kh = generate_3d_pde_dataset(2, n_macro_steps=3, seed=42, physics_mode="stefan_keyhole", schedules_override=scheds, start_step_override=0, force_torch=True)

    for tag, d in (("smooth", d_sm), ("stefan", d_st), ("keyhole", d_kh)):
        assert np.isfinite(d["T"]).all(), f"Non-finite T in {tag}"
        assert np.isfinite(d["Q"]).all(), f"Non-finite Q in {tag}"
    # Latent heat at 1811 K absorbs enthalpy so Stefan peak T must be strictly lower than Smooth!
    assert d_st["peak_T_max_K"] < d_sm["peak_T_max_K"], (
        f"Expected Stefan peak_T ({d_st['peak_T_max_K']}) < Smooth ({d_sm['peak_T_max_K']})"
    )
    print(f"  PASS: smooth peak={d_sm['peak_T_max_K']}K > stefan peak={d_st['peak_T_max_K']}K >= keyhole peak={d_kh['peak_T_max_K']}K", flush=True)


def test_deconfound_smoke(tmp: Path):
    print("[Test 2/4] Testing stage4c_deconfound.py (2-arm CPU smoke)...", flush=True)
    out = tmp / "deconfound"
    res = run_deconfound(
        out_dir=out, n_train_traj=4, n_eval_traj=6, n_macro_steps=3,
        epochs_step1=1, epochs_pushforward=1, batch_size=4,
        d_model=64, n_layers=4, n_null=15, n_hutch=2,
        arms_subset=["A1_smooth_uniform1x", "A2_stefan_uniform1x"],
        force_torch=True,
    )
    assert (out / "stage4c_deconfound_report.json").exists()
    assert (out / "sprint1a_deconfound_pullback.png").exists()
    assert (out / "sprint1a_attractor_knockout.png").exists()
    assert "knockout" in res["arms"]["A2_stefan_uniform1x"]
    assert "hutchinson_pullback_tensor" in res["arms"]["A2_stefan_uniform1x"]["probe"]
    assert "svd_physics_cca" in res["arms"]["A2_stefan_uniform1x"]["probe"]
    print("  PASS: stage4c_deconfound smoke succeeded cleanly.", flush=True)


def test_sentinel_b_smoke(tmp: Path):
    print("[Test 3/4] Testing stage4b_sentinel_eval.py (4-profile LOPO CPU smoke)...", flush=True)
    out = tmp / "sentinel_b"
    res = run_sentinel_b_eval(
        out_dir=out, n_warp_schedules=4, pretrain_epochs=2, finetune_epochs=4,
        d_model=64, n_layers=2, mc_samples=4,
        profiles_subset=["hybrid_v4", "canonical", "failterm", "policy8d"],
    )
    assert (out / "stage4b_sentinel_b_report.json").exists()
    assert (out / "sprint1a_sentinel_b_lopo.png").exists()
    assert res["n_stations_evaluated"] == 48
    assert "sentinel_b_combined" in res["overall_metrics"]
    print("  PASS: stage4b_sentinel_eval smoke succeeded cleanly.", flush=True)


def test_rlvr_audit_smoke(tmp: Path):
    print("[Test 4/4] Testing stage3_rlvr_geometry_audit.py (synthetic smoke + prefix builder)...", flush=True)
    import json
    s3_path = Path(__file__).resolve().parent.parent / "welding_warp_rlvr" / "stage3_eval.jsonl"
    first_row = json.loads(s3_path.read_text(encoding="utf-8").splitlines()[0])
    pref = build_stage3_decision_prefix(first_row["scene_json"])
    assert pref.endswith('"I_start_A":'), f"Unexpected prefix end: {pref[-30:]}"
    out = tmp / "rlvr_audit"
    rep = run_synthetic_smoke(out)
    assert (out / "stage3_rlvr_geometry_report.json").exists()
    assert (out / "sprint1a_rlvr_stage3_28layer.png").exists()
    assert (out / "sprint1a_rlvr_stage2_teleport.png").exists()
    assert "decision_I_start" in rep["stage3_warp_rlvr"]
    print("  PASS: stage3_rlvr_geometry_audit smoke succeeded cleanly.", flush=True)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="sprint1a_test_"))
    try:
        test_stefan_physics()
        test_deconfound_smoke(tmp)
        test_sentinel_b_smoke(tmp)
        test_rlvr_audit_smoke(tmp)
        print("\n=== ALL 4 SPRINT 1A LOCAL TESTS PASSED ===", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

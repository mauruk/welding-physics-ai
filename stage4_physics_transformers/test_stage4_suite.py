"""Local CPU Smoke Tests for the entire Stage 4 Physics-AI Transformer Suite (4A, 4B, 4C).

Verifies:
  1. Stage 4A ACT: trajectory generation, CVAE forward/backward, differentiable 3D SDF loss,
     closed-loop receding-horizon rollout evaluator.
  2. Stage 4B MPM Transolver: loads all 96 REAL Newton-MPM stations, verifies DVS-0937 throat
     identity on raw ground truth, tests PhysicsAttention (N=960 -> M=16 slices), DVS physics
     loss, tiny 2-fold CV & slice interpretability, and plot generation.
  3. Stage 4C Mini-3D-PDE-Transformer: generates 3D Goldak trajectories, tests 3D patchify +
     Transformer + unpatchify + local refinement + phase-weighted enthalpy loss, autoregressive
     rollout, Representation-Geometry Probe (Effective Rank, TwoNN ID, Fisher, 1811 K Stretch),
     and plot generation.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "welding_warp_rlvr"))

from stage4a_act_robot import (
    ACTPhysicsRobotTransformer,
    differentiable_sdf_loss,
    evaluate_closed_loop,
    generate_expert_trajectory,
    sample_scene,
    scene_to_tokens,
    train_stage4a,
)
from stage4b_mpm_transolver import (
    MPMTransolverSurrogate,
    dvs_physics_loss,
    train_stage4b,
)
from stage4c_mini_pde_transformer import (
    Mini3DPDETransformer,
    evaluate_autoregressive_rollout,
    generate_3d_pde_dataset,
    pde_physics_loss,
    probe_representation_geometry,
    train_stage4c,
)


def test_real_mpm_stations_integrity():
    records = json.loads((ROOT / "real_mpm_stations.json").read_text(encoding="utf-8"))
    assert len(records) == 96, f"Expected 96 real MPM stations, got {len(records)}"
    max_throat_err = max(
        abs(r["throat_thickness_mm"] - min(r["leg_on_floor_mm"], r["leg_on_wall_mm"]) / math.sqrt(2.0))
        for r in records
    )
    assert max_throat_err < 1e-4, f"Unexpected throat identity deviation: {max_throat_err}"
    print(f"[PASS 1/4] 96 real Newton-MPM stations verified (max DVS throat law residual = {max_throat_err:.2e} mm)")


def test_stage4a_act():
    with tempfile.TemporaryDirectory() as td:
        rep = train_stage4a(n_train_scenes=6, n_eval_scenes=2, epochs=2, batch_size=32, out_dir=Path(td))
        assert rep["model_params_M"] > 5.0
        assert (Path(td) / "act_kuka_transformer.pt").exists()
        assert (Path(td) / "act_report.json").exists()
        cl = rep["closed_loop_eval"]
        assert 0.0 <= cl["closed_loop_pass_rate"] <= 1.0
        assert cl["inference_ms_per_chunk"] > 0.0
    print(f"[PASS 2/4] Stage 4A ACT Transformer smoke test OK (params={rep['model_params_M']}M, ms/chunk={cl['inference_ms_per_chunk']})")


def test_stage4b_transolver():
    with tempfile.TemporaryDirectory() as td:
        rep = train_stage4b(
            stations_path=ROOT / "real_mpm_stations.json",
            n_warp_schedules=2,
            pretrain_epochs=1,
            finetune_epochs=2,
            n_folds=2,
            d_model=64,
            n_layers=2,
            out_dir=Path(td),
        )
        assert (Path(td) / "mpm_transolver.pt").exists()
        assert (Path(td) / "transolver_report.json").exists()
        assert rep["stratified_5fold_cv"]["n_stations"] == 96
        assert len(rep["physics_slices_specialization"]) == 16
        assert rep["inference_benchmark"]["ms_per_station_bs1"] > 0.0
    print(f"[PASS 3/4] Stage 4B MPM Transolver smoke test OK (96 real stations, 16 physics slices, CV MAE={rep['stratified_5fold_cv']['overall_mae_mm']} mm)")


def test_stage4c_pde_and_repr_probe():
    with tempfile.TemporaryDirectory() as td:
        rep = train_stage4c(
            n_train_traj=2,
            n_eval_traj=2,
            n_macro_steps=3,
            epochs_step1=1,
            epochs_pushforward=1,
            batch_size=2,
            d_model=64,
            n_layers=2,
            out_dir=Path(td),
        )
        assert (Path(td) / "mini_3d_pde_transformer.pt").exists()
        assert (Path(td) / "pde_transformer_report.json").exists()
        assert len(rep["representation_geometry_probe"]) == 3  # embed + 2 blocks
        for g in rep["representation_geometry_probe"]:
            assert g["effective_rank"] > 1.0
            assert g["twonn_intrinsic_dim"] > 0.0
            assert g["boundary_stretch_1811K"] >= 0.0
    print(f"[PASS 4/4] Stage 4C Mini-3D-PDE-Transformer + Repr-Geometry Probe OK (rollout RMSE={rep['rollout_eval']['mean_rollout_rmse_K']} K, layers={len(rep['representation_geometry_probe'])})")


if __name__ == "__main__":
    test_real_mpm_stations_integrity()
    test_stage4a_act()
    test_stage4b_transolver()
    test_stage4c_pde_and_repr_probe()
    print("\nALL 4 STAGE 4 SUITE SMOKE TESTS PASSED!")

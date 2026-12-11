"""Local CPU Unit & Smoke Test Suite for Paper-Track A Milestone M1 (WP-A1 .. WP-A5).

Verifies EVERY new and upgraded M1 script end-to-end on local Mac CPU (0 CU) before
connecting any Colab H100 / A100 / G4 GPU!
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m1_utils import summarize_seeds, paired_comparison
from stage4c_deconfound import run_deconfound, aggregate_deconfound_multiseed
from stage4b_mechanistic import run_stage4b_mechanistic, aggregate_4b_multiseed
from stage4c_straighten_sentinel import run_h2a1_and_sentinel_c, aggregate_straighten_multiseed
from stage4c_stratum_twonn import run_stratum_twonn
from stage4c_fullgrid_sentinel import (
    FG_X, FG_Y, FG_Z, _pad_full_to_fg, FullGrid3DPDETransformer, run_wp_a3,
)
from stage4a_v21_sdf_sentinel import scene_to_tokens_v21, exact_l0_sdf_margin_mm, run_wp_a4
from stage4c_sae_fno import run_wp_a5


def main():
    with tempfile.TemporaryDirectory(prefix="m1_smoke_") as tmp:
        base = Path(tmp)

        print("[Test 1/6] Testing m1_utils statistical aggregation...")
        s = summarize_seeds([10.0, 11.0, 12.0, 13.0, 14.0])
        assert s["n"] == 5 and abs(s["mean"] - 12.0) < 1e-6 and s["ci95_t"][0] < 12.0 < s["ci95_t"][1]
        pc = paired_comparison([11.0, 11.5, 12.0], [17.0, 17.5, 18.0], lower_is_better=True)
        assert pc["wins_a_over_b"] == 3 and abs(pc["mean_diff_a_minus_b"] + 6.0) < 1e-6
        print("  PASS: m1_utils verified.")

        print("[Test 2/6] Testing WP-A1 multi-seed deconfound (2 seeds x A2/A4) + checkpoints...")
        d_reps = {}
        for sd in (4204, 4205):
            d_reps[sd] = run_deconfound(
                out_dir=base / "a1_deconf" / f"seed_{sd}",
                n_train_traj=3, n_eval_traj=6, n_macro_steps=4,
                epochs_step1=1, epochs_pushforward=1, batch_size=4,
                d_model=64, n_layers=8, n_null=10, n_hutch=4,
                arms_subset=["A2_stefan_uniform1x", "A4_stefan_keyhole_unif1x"],
                force_torch=True, seed=sd, save_all_ckpts=True,
            )
        d_agg = aggregate_deconfound_multiseed(d_reps, base / "a1_deconf")
        assert d_agg["n_seeds"] == 2
        assert (base / "a1_deconf" / "seed_4204" / "A4_stefan_keyhole_unif1x.pt").exists()
        assert (base / "a1_deconf" / "wp_a1_deconfound_multiseed_summary.json").exists()
        print("  PASS: WP-A1 multi-seed deconfound + A4 checkpoint saving verified.")

        print("[Test 3/6] Testing WP-A2 Stratum-Local TwoNN (8-mm patches + 2-mm post-local_refine voxels)...")
        w2 = run_stratum_twonn(
            out_dir=base / "wp_a2",
            ckpt_roots=[base / "a1_deconf"],
            b_probe=6, n_null=10, d_model=64, n_layers=8, force_torch=True,
        )
        assert "A2_stefan_uniform1x" in w2["arms_summary"] and "A4_stefan_keyhole_unif1x" in w2["arms_summary"]
        assert w2["arms_summary"]["A2_stefan_uniform1x"]["n_seeds"] == 2
        assert (base / "wp_a2" / "wp_a2_stratum_twonn_report.json").exists()
        print("  PASS: WP-A2 Stratum-Local TwoNN verified.")

        print("[Test 4/6] Testing WP-A1 multi-seed 4B LinearNO & 4C Straightening...")
        b4_reps = {}
        for sd in (4204, 4205):
            b4_reps[sd] = run_stage4b_mechanistic(
                out_dir=base / "a1_4b" / f"seed_{sd}",
                n_warp_schedules=2, pretrain_epochs=1, finetune_epochs=2,
                n_folds=3, d_model=64, n_layers=2, seed=sd, fresh_pretrain=True,
            )
        b4_agg = aggregate_4b_multiseed(b4_reps, base / "a1_4b")
        assert b4_agg["n_seeds"] == 2 and "linearno_linear_mix" in b4_agg["variants"]

        st_reps = {}
        for sd in (4204, 4205):
            st_reps[sd] = run_h2a1_and_sentinel_c(
                out_dir=base / "a1_str" / f"seed_{sd}",
                n_train=3, n_cal=3, n_eval_30=3, n_ood_burn=3,
                n_train_steps=4, n_long_steps=5, ep1=1, ep2=1,
                batch_size=4, d_model=64, n_layers=8, force_torch=True,
                seed=sd, skip_sentinel_c=True,
            )
        st_agg = aggregate_straighten_multiseed(st_reps, base / "a1_str")
        assert st_agg["n_seeds"] == 2 and "B1_vs_B0_rmse_15step" in st_agg["paired_tests"]
        print("  PASS: WP-A1 4B LinearNO & 4C Straightening multi-seed verified.")

        print("[Test 5/6] Testing WP-A3 Full-Grid 104x56x24 shapes + Axial/SDPA + Sentinel C smoke...")
        arr_raw = np.zeros((2, 105, 55, 25), dtype=np.float32)
        arr_fg = _pad_full_to_fg(arr_raw)
        assert arr_fg.shape == (2, FG_X, FG_Y, FG_Z)
        for amode in ("full_sdpa", "axial_3d"):
            m_fg = FullGrid3DPDETransformer(grid_shape=(FG_X, FG_Y, FG_Z), d_model=32, nhead=4, n_layers=2, attn_mode=amode)
            with torch.no_grad():
                out_t, h5 = m_fg.forward_with_l5(
                    torch.full((1, FG_X, FG_Y, FG_Z), 300.0),
                    torch.zeros((1, FG_X, FG_Y, FG_Z)),
                    torch.ones((1, FG_X, FG_Y, FG_Z)),
                    torch.zeros((1, FG_X, FG_Y, FG_Z)),
                )
            assert out_t.shape == (1, FG_X, FG_Y, FG_Z) and h5.shape == (1, 2184, 32)
        w3 = run_wp_a3(
            out_dir=base / "wp_a3", seeds=[4203],
            n_train=3, n_cal=4, n_eval_30=3, n_ood=3,
            n_train_steps=4, n_long_steps=5, ep1=1, ep2=1, batch_size=4,
            d_model=48, n_layers=4, attn_mode="axial_3d",
            grid_shape=(32, 16, 8), force_torch=True,
        )
        assert (base / "wp_a3" / "wp_a3_fullgrid_sentinel_c_report.json").exists()
        assert w3["multiseed_smooth"]["n_seeds"] == 1
        print("  PASS: WP-A3 Full-Grid 104x56x24 + Sentinel C verified.")

        print("[Test 6/6] Testing WP-A4 Stage 4A v2.1 + L0-SDF & WP-A5 SAE-FNO...")
        w4 = run_wp_a4(
            out_dir=base / "wp_a4", seeds=[4201],
            n_train_scenes=6, epochs=2, batch_size=64,
            n_cal=4, n_per_regime=3, token_mode="dims",
        )
        assert (base / "wp_a4" / "wp_a4_stage4a_v21_sdf_report.json").exists()
        assert "ood3_wide_shifted_clamp" in w4["multiseed_regimes"]

        w5 = run_wp_a5(
            out_dir=base / "wp_a5",
            a2_ckpt=base / "a1_deconf" / "seed_4204" / "A2_stefan_uniform1x.pt",
            a4_ckpt=base / "a1_deconf" / "seed_4204" / "A4_stefan_keyhole_unif1x.pt",
            n_train_traj=3, n_eval_traj=3, max_tokens=2000,
            d_sae=128, k_active=12, sae_epochs=2, d_model=64, n_layers=8, force_torch=True,
        )
        assert len(w5["saes"]) == 4 and (base / "wp_a5" / "wp_a5_sae_fno_report.json").exists()
        print("  PASS: WP-A4 Stage 4A v2.1 + L0-SDF & WP-A5 SAE-FNO verified.")

    print("\n=== ALL 6 MILESTONE M1 LOCAL CPU TESTS PASSED ===")


if __name__ == "__main__":
    main()

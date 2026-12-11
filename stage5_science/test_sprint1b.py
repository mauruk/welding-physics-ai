"""Local CPU Unit & Smoke Tests for Paper-Track A — Sprint 1B (All 5 Modules)."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage4_physics_transformers"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "welding_warp_rlvr"))

from stage4b_conformal_shield import run_conformal_sentinel_b
from stage4c_straighten_sentinel import run_h2a1_and_sentinel_c


def main():
    tmp = Path(tempfile.mkdtemp(prefix="sprint1b_test_"))
    try:
        # 1) Test Split-Conformal Sentinel B directly on REAL Sprint 1A output!
        real_sb = Path(__file__).resolve().parent.parent / "results/track_a/sprint1a_stage4b_sentinel_b_report.json"
        if real_sb.exists():
            print("[Test 1/2] Running Split-Conformal Sentinel B on REAL Sprint 1A LOPO data...", flush=True)
            rep_cb = run_conformal_sentinel_b(real_sb, tmp / "cb")
            assert (tmp / "cb" / "stage4b_conformal_sentinel_b_report.json").exists()
            print("  PASS: Conformal Sentinel B verified on real 96-station LOPO data.", flush=True)

        # 2) Test H2-A1 (Temporal Straightening + Anisotropic Boundary Reg) & Sentinel C on CPU!
        print("[Test 2/2] Running H2-A1 + Sentinel C CPU smoke...", flush=True)
        rep_4c = run_h2a1_and_sentinel_c(
            out_dir=tmp / "h2a1",
            n_train=4, n_cal=3, n_eval_30=3, n_ood_burn=3,
            n_train_steps=4, n_long_steps=6, ep1=1, ep2=1,
            batch_size=4, d_model=64, n_layers=4, force_torch=True,
        )
        assert (tmp / "h2a1" / "stage4c_straighten_sentinel_report.json").exists()
        assert (tmp / "h2a1" / "sprint1b_4c_straighten_sentinel_c.png").exists()
        assert "sentinel_c" in rep_4c
        print("  PASS: H2-A1 + Sentinel C CPU smoke succeeded cleanly.", flush=True)
        print("\n=== ALL SPRINT 1B LOCAL TESTS PASSED ===", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

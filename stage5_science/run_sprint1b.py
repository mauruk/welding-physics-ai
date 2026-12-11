"""Master Runner for Paper-Track A — Sprint 1B (Adaptive Geometry Regularization, 3-Level Conformal Shield & Mechanistics).

Runs all Sprint 1B modules sequentially on Colab A100-80GB with streaming logs,
Drive persistence, and single-archive bundling (`sprint1b_results.tar.gz`):
  1) Part B1: stage4a_sentinel_ood.py          (~1 min)  — Sentinel A Conformal OOD Clamp Stress-Test on Stage 4A v2
  2) Part B2: stage4b_conformal_shield.py      (~2 s)    — Split-Conformal Calibration for Sentinel B (all 8 LOPO splits)
  3) Part C1: stage4b_mechanistic.py           (~6 min)  — LinearNO Ablation, Sharp Slices & Causal Slice Knockout on Stage 4B
  4) Part C2: stage4bc_topology_transfer.py    (~2 min)  — Multi-Scale Zigzag Persistence (4C) & 4B<->4C Procrustes/J-Space Transfer
  5) Part A+B3: stage4c_straighten_sentinel.py (~22 min) — Temporal Straightening + Anisotropic Boundary Reg (H2-A1, 15s & 30s) + Conformal Sentinel C (<15% Warp Fallback)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

RUN_ROOT = Path("/content/runs/paper_track_a")
DRIVE_ROOT = Path("/content/drive/MyDrive/pocketrl_runs/paper_track_a")
SCRIPT_DIR = Path(__file__).resolve().parent


def _run_module(name: str, cmd: list[str]) -> dict:
    print(f"\n{'='*78}\n>>> [SPRINT 1B] Starting {name}\n>>> CMD: {' '.join(cmd)}\n{'='*78}", flush=True)
    t0 = time.monotonic()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = f"{SCRIPT_DIR}:/content/stage4_physics_transformers:/content/welding_warp_rlvr:" + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    elapsed = round(time.monotonic() - t0, 1)
    if rc != 0:
        raise RuntimeError(f"{name} failed with exit code {rc} after {elapsed}s")
    print(f">>> [SPRINT 1B] Finished {name} cleanly in {elapsed}s", flush=True)
    return {"name": name, "elapsed_sec": elapsed, "exit_code": rc}


def main():
    t_all = time.monotonic()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    steps = []
    steps.append(_run_module(
        "Part B1: Sentinel A Conformal Safety Shield & OOD Clamp Stress-Test (Stage 4A v2)",
        [py, str(SCRIPT_DIR / "stage4a_sentinel_ood.py"),
         "--out-dir", str(RUN_ROOT / "sprint1b_sentinel_a"),
         "--n-cal", "60", "--n-per-regime", "30", "--mc-samples", "8"],
    ))
    steps.append(_run_module(
        "Part B2: Split-Conformal Calibration for Sentinel B (All 8 LOPO Splits)",
        [py, str(SCRIPT_DIR / "stage4b_conformal_shield.py"),
         "--sentinel-b-json", str(RUN_ROOT / "sprint1a_sentinel_b" / "stage4b_sentinel_b_report.json"),
         "--out-dir", str(RUN_ROOT / "sprint1b_conformal_b")],
    ))
    steps.append(_run_module(
        "Part C1: Stage 4B LinearNO Ablation, Sharp Slices & Causal Slice Knockout",
        [py, str(SCRIPT_DIR / "stage4b_mechanistic.py"),
         "--out-dir", str(RUN_ROOT / "sprint1b_4b_mechanistic"),
         "--ft-ep", "80"],
    ))
    steps.append(_run_module(
        "Part C2: Stage 4C Multi-Scale Zigzag Persistence & 4B<->4C Procrustes/J-Space Transfer",
        [py, str(SCRIPT_DIR / "stage4bc_topology_transfer.py"),
         "--out-dir", str(RUN_ROOT / "sprint1b_topology_transfer"),
         "--n-zz-traj", "12", "--n-states", "96"],
    ))
    steps.append(_run_module(
        "Part A+B3: Stage 4C Temporal Straightening + Anisotropic Boundary Reg (H2-A1) & Conformal Sentinel C",
        [py, str(SCRIPT_DIR / "stage4c_straighten_sentinel.py"),
         "--out-dir", str(RUN_ROOT / "sprint1b_4c_straighten"),
         "--n-train", "220", "--n-cal", "32", "--n-eval-30", "24", "--n-ood", "24",
         "--ep1", "24", "--ep2", "14"],
    ))

    summary = {
        "sprint": "1B",
        "total_elapsed_sec": round(time.monotonic() - t_all, 1),
        "steps": steps,
    }
    (RUN_ROOT / "sprint1b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Bundle all Sprint 1B JSONs & PNGs into a single tarball for 1-call Drive download
    tar_path = RUN_ROOT / "sprint1b_results.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(RUN_ROOT.rglob("*")):
            if p.is_file() and p.suffix in (".json", ".png") and ("sprint1b" in str(p)):
                tf.add(p, arcname=str(p.relative_to(RUN_ROOT)))
    print(f"\n[SPRINT 1B] Packed results archive: {tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)", flush=True)

    if Path("/content/drive/MyDrive").exists():
        DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", f"{RUN_ROOT}/", f"{DRIVE_ROOT}/"], check=True)
        print(f"[SPRINT 1B] Synced to Google Drive: {DRIVE_ROOT}", flush=True)

    print(f"\n=== SPRINT 1B ALL DONE IN {summary['total_elapsed_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

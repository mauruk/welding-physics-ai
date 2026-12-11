"""Master Runner for Paper-Track A — Sprint 1A (Gate Experiments) on Colab A100-80GB.

Runs all three Sprint 1A modules sequentially with streaming logs, peak VRAM tracking,
Drive persistence, and single-archive bundling of all plots + JSON reports:
  1) Part B: stage4b_sentinel_eval.py      (~3 min)  — Zero-Training Sentinel B across all 8 LOPO splits
  2) Part A: stage4c_deconfound.py         (~22 min) — 2x2 Stefan Deconfounding + Keyhole A4 + 5D CCA + L5-L8 Knockout
  3) Part C: stage3_rlvr_geometry_audit.py (~12 min) — 28-Layer RLVR Audit (Base/10/20/30/35 + Stage 2 v1/v2)

Running Part B first gives an immediate early signal in 3 minutes; then Part A (the core 2x2 gate);
then Part C (7B checkpoint inference). Everything saves locally in `/content/runs/paper_track_a` and
rsyncs cleanly to `/content/drive/MyDrive/pocketrl_runs/paper_track_a`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

RUN_ROOT = Path("/content/runs/paper_track_a")
DRIVE_ROOT = Path("/content/drive/MyDrive/pocketrl_runs/paper_track_a")
SCRIPT_DIR = Path(__file__).resolve().parent


def _run_module(name: str, cmd: list[str]) -> dict:
    print(f"\n{'='*78}\n>>> [SPRINT 1A] Starting {name}\n>>> CMD: {' '.join(cmd)}\n{'='*78}", flush=True)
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
    print(f">>> [SPRINT 1A] Finished {name} cleanly in {elapsed}s", flush=True)
    return {"name": name, "elapsed_sec": elapsed, "exit_code": rc}


def main():
    t_all = time.monotonic()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    steps = []
    steps.append(_run_module(
        "Part B: Stage 4B Zero-Training Sentinel B (All 8 LOPO Splits)",
        [py, str(SCRIPT_DIR / "stage4b_sentinel_eval.py"),
         "--out-dir", str(RUN_ROOT / "sprint1a_sentinel_b"),
         "--n-warp", "48", "--pre-ep", "18", "--ft-ep", "80", "--mc-samples", "30"],
    ))
    steps.append(_run_module(
        "Part A: Stage 4C 2x2 Stefan Deconfounding + Keyhole A4 + CCA + L5-L8 Knockout",
        [py, str(SCRIPT_DIR / "stage4c_deconfound.py"),
         "--out-dir", str(RUN_ROOT / "sprint1a_deconfound"),
         "--n-train", "160", "--n-eval", "64", "--n-steps", "15",
         "--ep1", "20", "--ep2", "8", "--d-model", "384", "--n-layers", "8",
         "--n-null", "100", "--n-hutch", "12"],
    ))
    steps.append(_run_module(
        "Part C: Stage 3 & Stage 2 28-Layer RLVR Representation Geometry Audit",
        [py, str(SCRIPT_DIR / "stage3_rlvr_geometry_audit.py"),
         "--out-dir", str(RUN_ROOT / "sprint1a_rlvr_audit"),
         "--batch-size", "4"],
    ))

    summary = {
        "sprint": "1A",
        "total_elapsed_sec": round(time.monotonic() - t_all, 1),
        "steps": steps,
    }
    (RUN_ROOT / "sprint1a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Bundle all Sprint 1A JSONs & PNGs into a single tarball for 1-call Drive download
    tar_path = RUN_ROOT / "sprint1a_results.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(RUN_ROOT.rglob("*")):
            if p.is_file() and p.suffix in (".json", ".png"):
                tf.add(p, arcname=str(p.relative_to(RUN_ROOT)))
    print(f"\n[SPRINT 1A] Packed results archive: {tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # Sync full RUN_ROOT (including checkpoints for Sprint 1B!) to Google Drive
    if Path("/content/drive/MyDrive").exists():
        DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", f"{RUN_ROOT}/", f"{DRIVE_ROOT}/"], check=True)
        print(f"[SPRINT 1A] Synced to Google Drive: {DRIVE_ROOT}", flush=True)

    print(f"\n=== SPRINT 1A ALL DONE IN {summary['total_elapsed_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

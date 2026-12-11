"""Master Runner for Stage 4 Physics-AI Transformer Suite on NVIDIA A100-80GB.

Sequentially trains, evaluates, plots, and syncs to Google Drive all three Physics-AI Transformers:
  - Stage 4A: KUKA KR 210 Action-Chunking Physics Transformer (ACT, ~9.5M params, closed-loop + Warp)
  - Stage 4B: 3D Physics-Attention Transformer (Transolver, ~5.4M params, 96 real Newton-MPM stations)
  - Stage 4C: Mini-3D-PDE-Transformer (~14.7M params, 20x Warp coarsening + Representation-Geometry Probe)
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for cand in ("/content/welding_warp_rlvr", str(ROOT.parent / "welding_warp_rlvr")):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from stage4a_act_robot import train_stage4a
from stage4b_mpm_transolver import train_stage4b
from stage4c_mini_pde_transformer import train_stage4c


def _peak_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)


def _reset_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _sync_to_drive(src_dir: Path, drive_dst: Path):
    if not drive_dst.parent.exists():
        print(f"  [Drive Sync] Skipping ({drive_dst.parent} not mounted)", flush=True)
        return
    drive_dst.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-a", f"{src_dir}/", f"{drive_dst}/"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print(f"  [Drive Sync] Synced {src_dir} -> {drive_dst}", flush=True)
    else:
        print(f"  [Drive Sync] Warning: {res.stderr.strip()}", flush=True)


def main():
    t_suite = time.monotonic()
    base_run = Path("/content/runs/stage4_physics_transformers")
    base_run.mkdir(parents=True, exist_ok=True)
    drive_dst = Path("/content/drive/MyDrive/pocketrl_runs/stage4_physics_transformers")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print("=" * 74, flush=True)
    print(f"  STAGE 4 PHYSICS-AI TRANSFORMER SUITE | Device: {gpu_name}", flush=True)
    print("=" * 74, flush=True)

    summary = {"device": gpu_name, "stages": {}}

    # ------------------ STAGE 4A: ACT Robot Physics Transformer ------------------
    _reset_vram()
    print("\n" + "#" * 74, flush=True)
    print("  [1/3] STAGE 4A: KUKA KR 210 Action-Chunking Physics Transformer (ACT)", flush=True)
    print("#" * 74, flush=True)
    rep_4a = train_stage4a(
        n_train_scenes=500,
        n_eval_scenes=60,
        epochs=25,
        batch_size=256,
        out_dir=base_run / "stage4a_act_robot",
    )
    rep_4a["peak_vram_gb"] = _peak_vram_gb()
    summary["stages"]["4a_act_robot"] = {
        "params_M": rep_4a["model_params_M"],
        "train_sec": rep_4a["train_sec"],
        "peak_vram_gb": rep_4a["peak_vram_gb"],
        "closed_loop_eval": rep_4a["closed_loop_eval"],
    }
    _sync_to_drive(base_run, drive_dst)

    # ------------------ STAGE 4B: MPM Transolver Surrogate ------------------
    _reset_vram()
    print("\n" + "#" * 74, flush=True)
    print("  [2/3] STAGE 4B: 3D Physics-Attention Transformer (Transolver) -> Newton-MPM", flush=True)
    print("#" * 74, flush=True)
    rep_4b = train_stage4b(
        stations_path=ROOT / "real_mpm_stations.json",
        n_warp_schedules=48,
        pretrain_epochs=18,
        finetune_epochs=80,
        n_folds=5,
        d_model=256,
        n_layers=6,
        out_dir=base_run / "stage4b_mpm_transolver",
    )
    rep_4b["peak_vram_gb"] = _peak_vram_gb()
    summary["stages"]["4b_mpm_transolver"] = {
        "params_M": rep_4b["model_params_M"],
        "total_sec": rep_4b["total_sec"],
        "peak_vram_gb": rep_4b["peak_vram_gb"],
        "stratified_5fold_cv": rep_4b["stratified_5fold_cv"],
        "lopo_unseen_profiles": {
            k: {mk: mv for mk, mv in v.items() if mk != "per_target"}
            for k, v in rep_4b["lopo_unseen_profiles"].items()
        },
        "inference_benchmark": rep_4b["inference_benchmark"],
    }
    _sync_to_drive(base_run, drive_dst)

    # ------------------ STAGE 4C: Mini-3D-PDE-Transformer + Repr Geometry ------------------
    _reset_vram()
    print("\n" + "#" * 74, flush=True)
    print("  [3/3] STAGE 4C: Mini-3D-PDE-Transformer + Representation-Geometry Probe", flush=True)
    print("#" * 74, flush=True)
    rep_4c = train_stage4c(
        n_train_traj=160,
        n_eval_traj=24,
        n_macro_steps=15,
        epochs_step1=22,
        epochs_pushforward=10,
        batch_size=24,
        d_model=384,
        n_layers=8,
        out_dir=base_run / "stage4c_mini_pde_transformer",
    )
    rep_4c["peak_vram_gb"] = _peak_vram_gb()
    summary["stages"]["4c_mini_pde_transformer"] = {
        "params_M": rep_4c["model_params_M"],
        "train_sec": rep_4c["train_sec"],
        "peak_vram_gb": rep_4c["peak_vram_gb"],
        "rollout_eval": {k: v for k, v in rep_4c["rollout_eval"].items() if not isinstance(v, list)},
        "representation_geometry_probe": rep_4c["representation_geometry_probe"],
    }

    summary["total_suite_sec"] = round(time.monotonic() - t_suite, 1)
    (base_run / "stage4_suite_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _sync_to_drive(base_run, drive_dst)

    print("\n" + "=" * 74, flush=True)
    print(f"  STAGE 4 SUITE COMPLETE in {summary['total_suite_sec']:.1f}s ({summary['total_suite_sec']/60:.1f} min)!", flush=True)
    print("=" * 74, flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

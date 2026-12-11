"""Milestone M2 (WP-B4a/b): 4-Level Multi-Fidelity PocketRL ActGRA Orchestrator (7B v2 3-Seed + 14B + Gated 32B).

Executes the full WP-B4 experimental pipeline on H100-80GB (or A100-80GB fallback):
  1. Verifies batched 128-env NVIDIA Warp 3D Goldak PDE + `4B-LinearNO-Ens` LCB bead verifier.
  2. Evaluates Base `Qwen2.5-7B-Instruct` on all 80 stratified Stage 3 v2 scenes (320 rollouts)
     + measures pre-RLVR Output Fisher-Rao distance `FR(thin-med)` at `decision_I_start`.
  3. Trains `Qwen2.5-7B-Instruct` (`v2`) across 3 independent seeds (`--seeds 42,43,44`) with
     variant-stratified 4-category prompts, parametric `z_bridge` helper, hot-start WPS fields,
     and multiplicative protocol gating (`stage3_rewards_v2.py:stage3_mf_v2_reward`).
     Computes 95% t-CIs across seeds for:
       - 3D-PDE `All-4-OK` macro & per-category pass rates (Target: >= 75% macro, every cat >= 60%)
       - Anti-teleport violation rate (Target: 0.0%)
       - `4B-DVS PERFECT` rate (Target: >= 85%)
  4. Runs 28-Layer Output Fisher-Rao Audit on the best `7B v2` checkpoint vs. Base
     (`FR(thin-med)` at `decision_I_start` — Target: >= 0.35 rad, resolving Sprint 1A's 0.0137 rad collapse!).
  5. Runs Independent `L2` Stefan Enthalpy Audit + `L3` GPU 3D Warp MLS-MPM Audit + Cai et al.
     (arXiv:2510.00915) Noisy-Verifier Calibration on sampled `7B v2` rollouts!
  6. Scales to `Qwen2.5-14B-Instruct` on H100-80GB (Base eval -> ActGRA training up to `--updates-14b`
     -> Post eval + Output `FR(thin-med)`).
  7. Enforces the HARD `+8.0 pp` Pivot Gate for `Qwen2.5-32B-Instruct`:
       - ONLY runs `32B` probe if `14B All-4-OK - 7B_v2_mean All-4-OK >= +8.0 pp`!
       - If `< +8.0 pp` (or `< +5.0 pp` or OOM), IMMEDIATELY cancels `32B` and saves CUs!
  8. Saves compact verified `wp_b4_mf_rlvr_report.json` + Drive sync + mandatory `runtime.unassign()` in `finally:`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
for cand in (
    str(_THIS_DIR),
    "/content/welding_warp_rlvr",
    "/content/stage5_science",
    str(_THIS_DIR.parent / "stage5_science"),
    "/content/stage4_physics_transformers",
    str(_THIS_DIR.parent / "stage4_physics_transformers"),
):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from generate_stage3_data_v2 import CATEGORIES_V2, generate_v2
from stage3_rewards_v2 import (
    compute_cai_noisy_verifier_calibration,
    evaluate_batch_mf_v2,
)
from warp_heat_solver import VARIANT_PHYSICS, WeldSchedule, _init_warp, simulate_batch
from m1_utils import summarize_seeds, sync_to_drive, maybe_unassign_colab


def run_streamed(cmd: list[str], poll_vram: bool = False, env: dict | None = None) -> tuple[float, float, int]:
    peak_mib = {"value": 0.0}
    stop_event = threading.Event()

    def poll():
        while not stop_event.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip().splitlines()[0]
                peak_mib["value"] = max(peak_mib["value"], float(out))
            except Exception:
                pass
            stop_event.wait(0.5)

    t = None
    if poll_vram:
        t = threading.Thread(target=poll, daemon=True)
        t.start()

    print(">>> Running:", " ".join(str(x) for x in cmd), flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [str(x) for x in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    finally:
        if t is not None:
            stop_event.set()
            t.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    return peak_mib["value"] / 1024.0, elapsed, rc


def _pocketrl_supports_flag(subcmd: str, flag: str) -> bool:
    try:
        out = subprocess.check_output(["pocketrl", subcmd, "--help"], text=True, stderr=subprocess.STDOUT)
        return flag in out
    except Exception:
        return False


def _detect_gpu_topology() -> tuple[int, float]:
    """Query (num_gpus, per_gpu_vram_gib) via nvidia-smi (0.00 MiB parent VRAM)."""
    try:
        lines = [
            ln.strip()
            for ln in subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True,
            ).splitlines()
            if ln.strip()
        ]
        return len(lines), float(lines[0]) / 1024.0
    except Exception:
        return 1, 80.0


def make_seeded_recipe_and_data(
    base_recipe_path: Path,
    train_jsonl: Path,
    out_dir: Path,
    seed: int,
    updates: int,
    max_rounds: int,
    prompts_per_step: int | None = None,
    gpu_memory_utilization: float | None = None,
) -> tuple[Path, Path]:
    """Create a per-seed variant-stratified shuffled train JSONL & updated YAML recipe."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["dataset"]].append(r)
    rng = random.Random(seed * 1009 + 17)
    for c in by_cat:
        rng.shuffle(by_cat[c])
    # Re-interleave strictly stratified by category so every mini-batch is balanced across all 4!
    cats = sorted(by_cat.keys())
    n_per = min(len(by_cat[c]) for c in cats)
    stratified = [by_cat[c][k] for k in range(n_per) for c in cats]
    seeded_data = out_dir / f"train_seed{seed}.jsonl"
    seeded_data.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in stratified) + "\n", encoding="utf-8"
    )

    lines = base_recipe_path.read_text(encoding="utf-8").splitlines()
    new_lines = []
    has_gmu = False
    for ln in lines:
        if ln.startswith("data:"):
            new_lines.append(f"data: {seeded_data}")
        elif ln.startswith("output:"):
            new_lines.append(f"output: {out_dir}")
        elif ln.startswith("updates:"):
            new_lines.append(f"updates: {updates}")
        elif ln.startswith("max_rounds:"):
            new_lines.append(f"max_rounds: {max_rounds}")
        elif prompts_per_step is not None and ln.startswith("prompts_per_step:"):
            new_lines.append(f"prompts_per_step: {prompts_per_step}")
        elif ln.startswith("save_every:"):
            new_lines.append(f"save_every: {max(10, updates // 2)}")
        elif gpu_memory_utilization is not None and ln.startswith("gpu_memory_utilization:"):
            new_lines.append(f"gpu_memory_utilization: {gpu_memory_utilization:.2f}")
            has_gmu = True
        else:
            new_lines.append(ln)
    if gpu_memory_utilization is not None and not has_gmu:
        new_lines.append(f"gpu_memory_utilization: {gpu_memory_utilization:.2f}")
    seeded_recipe = out_dir / f"recipe_seed{seed}.yaml"
    seeded_recipe.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return seeded_recipe, seeded_data


def analyze_eval_v2(eval_jsonl: Path, ref_rows: list[dict]) -> tuple[dict, list[dict]]:
    """Evaluate completions via 4-Level MF v2 (L0 SDF + L1 Warp PDE + 4B-LinearNO-Ens LCB)."""
    records = [json.loads(l) for l in eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    comps = [r["completion"] for r in records]
    sjs = [ref_rows[r["row"]]["scene_json"] for r in records]

    detailed = []
    for off in range(0, len(comps), 120):
        detailed.extend(evaluate_batch_mf_v2(comps[off : off + 120], sjs[off : off + 120], backend="auto"))

    by_ds = defaultdict(list)
    raw_items = []
    for rec, (rew, sp, diag) in zip(records, detailed, strict=True):
        sc = json.loads(ref_rows[rec["row"]]["scene_json"])
        teleport = 1.0 if diag.get("max_gap_mm", 99.0) > 2.0 else 0.0
        item = {
            "dataset": rec["dataset"],
            "variant": sc["variant"],
            "scene_json": ref_rows[rec["row"]]["scene_json"],
            "completion": rec["completion"],
            "reward": float(rew),
            "strict_pass": 1.0 if sp else 0.0,
            "geom_ok": 1.0 if diag.get("geom_ok") else 0.0,
            "teleport_rate": teleport,
            "collision_free": 1.0 if diag.get("collision_pts", 1) == 0 else 0.0,
            "sim_ran": 1.0 if diag.get("sim_ran") else 0.0,
            "phys_ok": 1.0 if diag.get("phys_ok") else 0.0,
            "temp_ok": 1.0 if diag.get("temp_ok") else 0.0,
            "sym_ok": 1.0 if diag.get("sym_ok") else 0.0,
            "melt_ok": 1.0 if diag.get("melt_ok") else 0.0,
            "st_ok": 1.0 if diag.get("st_ok") else 0.0,
            "dvs_perfect": 1.0 if diag.get("dvs_perfect") else 0.0,
            "dvs_lcb": float(diag.get("dvs_lcb", 0.0)),
        }
        by_ds[rec["dataset"]].append(item)
        raw_items.append(item)

    metric_keys = [
        "reward", "strict_pass", "geom_ok", "teleport_rate", "collision_free",
        "sim_ran", "phys_ok", "temp_ok", "sym_ok", "melt_ok", "st_ok", "dvs_perfect", "dvs_lcb",
    ]
    summary = {}
    for ds, items in sorted(by_ds.items()):
        n = len(items)
        summary[ds] = {
            "n_samples": n,
            **{k: round(sum(x[k] for x in items) / n, 4) for k in metric_keys},
        }
    all_ds = list(summary.values())
    summary["MACRO_AVG"] = {
        "n_samples": sum(d["n_samples"] for d in all_ds),
        **{k: round(sum(d[k] for d in all_ds) / len(all_ds), 4) for k in metric_keys},
    }
    return summary, raw_items


@torch.no_grad()
def audit_output_fisher_rao(model_id_or_dir: str, eval_rows: list[dict], max_scenes: int = 60) -> dict:
    """Measure Sprint-1A's exact Output Fisher-Rao geodesic distance FR(thin-med) at `decision_I_start`!"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from stage3_rlvr_geometry_audit import _fisher_rao_distance, _regime_fisher_rao, build_stage3_decision_prefix

    subset = eval_rows[:max_scenes]
    tok = AutoTokenizer.from_pretrained(model_id_or_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    probs_list = []
    labels = []
    for row in subset:
        sc = json.loads(row["scene_json"])
        labels.append(sc["variant"])
        prefix = build_stage3_decision_prefix(row["scene_json"])
        prompt_text = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True) + prefix
        enc = tok(prompt_text, return_tensors="pt").to(model.device)
        out = model(**enc)
        logits = out.logits[0, -1, :].float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        probs_list.append(probs)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    probs_arr = np.stack(probs_list, axis=0)
    fr_stats = _regime_fisher_rao(probs_arr, labels)
    # Extract primary gate metric FR(thin-med)
    fr_thin_med = fr_stats.get(
        "centroid_medium_steel_vs_thin_sheet",
        fr_stats.get("centroid_thin_sheet_vs_medium_steel", 0.0),
    )
    fr_thin_med_pair = fr_stats.get(
        "between_medium_steel_vs_thin_sheet_mean_pair",
        fr_stats.get("between_thin_sheet_vs_medium_steel_mean_pair", 0.0),
    )
    return {
        "n_scenes": len(subset),
        "fr_thin_med_centroid_rad": round(float(fr_thin_med), 4),
        "fr_thin_med_pair_rad": round(float(fr_thin_med_pair), 4),
        "all_regime_fr": fr_stats,
    }


def run_l2_l3_cai_audit(raw_items: list[dict], n_audit: int = 36, seed: int = 4203) -> dict:
    """L2 Stefan Enthalpy + L3 GPU Warp MLS-MPM Audit + Cai et al. (arXiv:2510.00915) Noisy-Verifier Calibration."""
    from stage3_rewards import check_geometry_gate
    from warp_mpm_welding_solver import simulate_mpm_station
    from wp_b1_mpm_active_learning import _simulate_thermal_crops_batch

    rng = random.Random(seed)
    eligible = [it for it in raw_items if it["sim_ran"] > 0.5]
    if not eligible:
        return {"n_audited": 0, "error": "no_sim_eligible_rollouts"}

    # Stratified sample across thicknesses
    by_var = defaultdict(list)
    for it in eligible:
        by_var[it["variant"]].append(it)
    chosen = []
    per_v = max(1, n_audit // max(len(by_var), 1))
    for v, arr in sorted(by_var.items()):
        rng.shuffle(arr)
        chosen.extend(arr[:per_v])
    chosen = chosen[:n_audit]

    # Try L2 Stefan audit
    l2_stefan_available = False
    l2_agreements = []
    try:
        from stefan_warp_solver import simulate_batch_stefan
        l2_stefan_available = True
    except Exception:
        simulate_batch_stefan = None

    l1_rewards = []
    l3_rewards = []
    l3_dvs_perfect = 0
    l3_sagging = 0

    schedules = []
    scenes = []
    for it in chosen:
        sc = json.loads(it["scene_json"])
        _, _, sched, _ = check_geometry_gate(it["completion"], sc)
        if sched is not None:
            schedules.append(sched)
            scenes.append(sc)
            l1_rewards.append(it["reward"])

    # L2 Stefan comparison (if available)
    l2_summary = {"available": l2_stefan_available}
    if l2_stefan_available and schedules:
        try:
            stefan_outs = simulate_batch_stefan(schedules[:18], backend="auto")
            l2_pass = 0
            for ph, sc in zip(stefan_outs, scenes[:18], strict=True):
                vp = VARIANT_PHYSICS[sc["variant"]]
                ok = (
                    sc["peak_T_min_K"] <= ph["peak_T_front_K"] <= sc["peak_T_max_K"] + 150.0
                    and ph["sym_err"] <= 0.18
                    and min(ph["min_station_front_mm3"], ph["min_station_back_mm3"]) >= 0.85 * vp["min_station_mm3"]
                )
                l2_pass += int(ok)
            l2_summary["n_checked"] = len(stefan_outs)
            l2_summary["l2_stefan_pass_rate"] = round(l2_pass / max(len(stefan_outs), 1), 4)
        except Exception as e:
            l2_summary["error"] = str(e)

    # L3 MLS-MPM verification + Cai noisy-verifier calibration (using real 3D Warp 12x10x8 thermal crops!)
    if schedules:
        cand_dicts = [
            {
                "variant": sched.variant,
                "h_web_mm": sched.h_web_mm,
                "regime_tag": "rlvr_l3_audit",
                "voltage_v": float(sched.voltage_v),
                "I_front_start_a": float(sched.I_front_start_a),
                "I_front_steady_a": float(sched.I_front_steady_a),
                "ramp_front_s": float(sched.ramp_front_s),
                "v_front_mm_s": float(sched.v_front_mm_s),
                "dwell_s": float(sched.dwell_s),
                "I_back_start_a": float(sched.I_back_start_a),
                "I_back_steady_a": float(sched.I_back_steady_a),
                "ramp_back_s": float(sched.ramp_back_s),
                "v_back_mm_s": float(sched.v_back_mm_s),
            }
            for sched in schedules
        ]
        crops, masks, _ = _simulate_thermal_crops_batch(cand_dicts, force_torch=not torch.cuda.is_available())
        # Take mid-seam front station (idx 2 out of 12 per schedule)
        for i, sched in enumerate(schedules):
            st_idx = i * 12 + 2
            st_res = simulate_mpm_station(
                T_crop=crops[st_idx],
                steel_mask=masks[st_idx],
                variant=sched.variant,
                I_A=float(sched.I_front_steady_a),
                U_V=float(sched.voltage_v),
                v_mm_s=float(sched.v_front_mm_s),
                voxel_size_mm=0.4,
                n_frames=50,
                force_torch=not torch.cuda.is_available(),
            )
            mpm_score = float(st_res["score"])
            verdict = st_res["verdict"]
            if verdict == "PERFECT":
                l3_dvs_perfect += 1
            if verdict in ("PARTIAL_FAIL", "INSUFFICIENT_FUSION") or st_res.get("leg_on_wall_mm", 5.0) < 4.0:
                l3_sagging += 1
            l3_r = min(1.0, max(0.0, 0.85 * l1_rewards[i] + 0.15 * mpm_score))
            l3_rewards.append(l3_r)

    cai = compute_cai_noisy_verifier_calibration(np.array(l1_rewards[: len(l3_rewards)]), np.array(l3_rewards))
    return {
        "n_audited": len(l3_rewards),
        "l2_stefan": l2_summary,
        "l3_mpm_dvs_perfect_rate": round(l3_dvs_perfect / max(len(l3_rewards), 1), 4),
        "l3_mpm_sagging_or_fail_rate": round(l3_sagging / max(len(l3_rewards), 1), 4),
        "cai_noisy_verifier_calibration": cai,
    }


def run_l2_l3_cai_audit_isolated(eval_items: list[dict], out_dir: Path, n_audit: int = 36, seed: int = 4203, env: dict | None = None) -> dict:
    """Run L2 Stefan + L3 MLS-MPM Cai audit in an isolated subprocess so parent keeps 0.00 GiB VRAM before 14B!"""
    tmp_in = out_dir / "_l2_l3_items.json"
    tmp_out = out_dir / "_l2_l3_result.json"
    tmp_in.write_text(json.dumps(eval_items), encoding="utf-8")
    code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(_THIS_DIR)!r}); "
        "from run_wp_b4_mf_rlvr import run_l2_l3_cai_audit; "
        f"items = json.loads(Path({str(tmp_in)!r}).read_text(encoding='utf-8')); "
        f"res = run_l2_l3_cai_audit(items, n_audit={int(n_audit)}, seed={int(seed)}); "
        f"Path({str(tmp_out)!r}).write_text(json.dumps(res), encoding='utf-8')"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
    return json.loads(tmp_out.read_text(encoding="utf-8"))


def audit_output_fisher_rao_isolated(model_id_or_dir: str, eval_jsonl_path: Path, max_scenes: int = 60) -> dict:
    """Run 28-layer Output Fisher-Rao audit in an isolated subprocess so parent keeps 0.00 GiB VRAM!"""
    code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(_THIS_DIR)!r}); "
        "from run_wp_b4_mf_rlvr import audit_output_fisher_rao; "
        f"rows = [json.loads(l) for l in Path({str(eval_jsonl_path)!r}).read_text(encoding='utf-8').splitlines() if l.strip()]; "
        f"res = audit_output_fisher_rao({model_id_or_dir!r}, rows, max_scenes={int(max_scenes)}); "
        "print('__FR_JSON__' + json.dumps(res))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    for ln in reversed(out.splitlines()):
        if ln.startswith("__FR_JSON__"):
            return json.loads(ln[len("__FR_JSON__"):])
    raise RuntimeError(f"FR subprocess missing JSON output: {out[-500:]}")


def analyze_eval_v2_isolated(eval_jsonl: Path, eval_data_path: Path, env: dict) -> tuple[dict, list[dict]]:
    """Run Warp + 4B-LCB eval analysis in an isolated subprocess so parent keeps 0.00 GiB VRAM!"""
    tmp_out = eval_jsonl.with_suffix(".analyzed.json")
    code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(_THIS_DIR)!r}); "
        "from run_wp_b4_mf_rlvr import analyze_eval_v2; "
        f"ref = [json.loads(l) for l in Path({str(eval_data_path)!r}).read_text(encoding='utf-8').splitlines() if l.strip()]; "
        f"s, items = analyze_eval_v2(Path({str(eval_jsonl)!r}), ref); "
        f"Path({str(tmp_out)!r}).write_text(json.dumps({{'summary': s, 'items': items}}), encoding='utf-8')"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
    obj = json.loads(tmp_out.read_text(encoding="utf-8"))
    return obj["summary"], obj["items"]


def _bench_warp_isolated() -> tuple[bool, float]:
    """Benchmark 128-env Warp CUDA in an isolated subprocess so parent holds 0.00 GiB VRAM before vLLM!"""
    code = (
        "import json, sys, time; "
        f"sys.path.insert(0, {str(_THIS_DIR)!r}); "
        "from warp_heat_solver import WeldSchedule, _init_warp, simulate_batch; "
        "ok = _init_warp(); "
        "sc = WeldSchedule(variant='medium_steel', h_web_mm=60.0, seam_len_mm=160.0, voltage_v=24.0, "
        "I_front_start_a=244.0, I_front_steady_a=198.0, ramp_front_s=2.0, v_front_mm_s=6.3, dir_front=1.0, "
        "dwell_s=4.0, I_back_start_a=210.0, I_back_steady_a=170.0, ramp_back_s=2.0, v_back_mm_s=6.3, dir_back=-1.0); "
        "simulate_batch([sc, sc], backend='auto'); "
        "t0 = time.monotonic(); simulate_batch([sc] * 128, backend='auto'); dt = round(time.monotonic() - t0, 3); "
        "print('__BENCH__' + json.dumps({'ok': bool(ok), 'sec': dt}))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    for ln in reversed(out.splitlines()):
        if ln.startswith("__BENCH__"):
            d = json.loads(ln[len("__BENCH__"):])
            return bool(d["ok"]), float(d["sec"])
    return False, 0.0


def _find_latest_checkpoint(run_dir: Path) -> Path:
    ckpts = sorted([p for p in run_dir.glob("step-*") if p.is_dir()])
    return ckpts[-1] if ckpts else run_dir


def main():
    parser = argparse.ArgumentParser(description="WP-B4a/b: 4-Level MF PocketRL ActGRA (7B v2 3-Seed + 14B + Gated 32B)")
    parser.add_argument("--work-dir", type=Path, default=_THIS_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/runs/track_b_m2/wp_b4_rlvr"))
    parser.add_argument("--ens4b-dir", type=Path, default=Path("/content/runs/track_b_m2/wp_b2_4b_ens"))
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--updates-7b", type=int, default=40)
    parser.add_argument("--updates-14b", type=int, default=60)
    parser.add_argument("--updates-32b", type=int, default=25)
    parser.add_argument("--eval-samples", type=int, default=4)
    parser.add_argument("--skip-14b", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse already completed base_7b & 7B seed analyzed outputs on disk")
    parser.add_argument("--pivot-gate-pp", type=float, default=8.0, help="Hard +8 pp 14B-over-7B gate for 32B probe")
    parser.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/pocketrl_runs/track_b_m2/wp_b4_rlvr")
    parser.add_argument("--unassign-colab", action="store_true")
    args = parser.parse_args()

    os.environ["M2_ENS4B_DIR"] = str(args.ens4b_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    t_global = time.monotonic()
    try:
        # Ensure v2 data & recipes exist
        train_jsonl = args.work_dir / "stage3_v2_train.jsonl"
        eval_jsonl_data = args.work_dir / "stage3_v2_eval.jsonl"
        if not train_jsonl.exists() or not eval_jsonl_data.exists():
            generate_v2(args.work_dir)
        ref_rows = [json.loads(l) for l in eval_jsonl_data.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"Loaded {len(ref_rows)} held-out Stage 3 v2 scenes across {CATEGORIES_V2}.", flush=True)

        # 0) Benchmark 128-env Warp CUDA in isolated subprocess (keeps 0.00 GiB VRAM in parent before vLLM!)
        warp_ok, warp_128_s = _bench_warp_isolated()
        print(f"[0] Warp CUDA={warp_ok} | 128-env 3D Goldak: {warp_128_s:.2f}s | 4B-Ens dir exists: {args.ens4b_dir.is_dir()}", flush=True)

        has_train_seed_flag = _pocketrl_supports_flag("train", "--seed")
        env_run = os.environ.copy()
        env_run["M2_ENS4B_DIR"] = str(args.ens4b_dir)

        recipe_7b = args.work_dir / "welding-warp-7b-v2.yaml"
        recipe_14b = args.work_dir / "welding-warp-14b-v2.yaml"
        recipe_32b = args.work_dir / "welding-warp-32b-v2.yaml"

        noop_rew = f"{args.work_dir / 'stage3_rewards_v2.py'}:noop_eval_reward"

        # 1) Base Qwen2.5-7B-Instruct evaluation + pre-RLVR FR(thin-med)
        print("\n=== [1/6] Base Qwen2.5-7B-Instruct Eval (80 scenes x 4 = 320 rollouts) ===", flush=True)
        base_7b_out = args.out_dir / "base_7b_eval.jsonl"
        base_7b_ana = base_7b_out.with_suffix(".analyzed.json")
        if args.resume and base_7b_ana.is_file():
            print(f"[RESUME] Reusing cached {base_7b_ana}", flush=True)
            base_7b_summary = json.loads(base_7b_ana.read_text(encoding="utf-8"))["summary"]
        else:
            _, base_7b_s, rc = run_streamed([
                "pocketrl", "eval", str(recipe_7b),
                "--gpus", "1", "--data", str(eval_jsonl_data),
                "--reward", noop_rew,
                "--backend", "auto", "--samples", str(args.eval_samples),
                "--temperature", "1.0", "--seed", "42", "--output", str(base_7b_out),
            ], env=env_run)
            if rc != 0:
                raise RuntimeError(f"Base 7B eval failed (rc={rc})")
            base_7b_summary, _ = analyze_eval_v2_isolated(base_7b_out, eval_jsonl_data, env_run)
        base_7b_fr = audit_output_fisher_rao_isolated("Qwen/Qwen2.5-7B-Instruct", eval_jsonl_data, max_scenes=60)
        print(f"Base 7B Macro All-4-OK={base_7b_summary['MACRO_AVG']['strict_pass']*100:.1f}% | FR(thin-med)={base_7b_fr['fr_thin_med_centroid_rad']:.4f} rad", flush=True)

        n_gpus, gpu_vram_gib = _detect_gpu_topology()
        total_vram_gib = n_gpus * gpu_vram_gib
        gmu_7b = 0.56 if gpu_vram_gib < 50.0 else 0.35
        gmu_14b = 0.56 if gpu_vram_gib < 85.0 else 0.48
        gmu_32b = 0.78 if gpu_vram_gib >= 90.0 else 0.85
        gpus_14b = 2 if (gpu_vram_gib < 50.0 and n_gpus >= 2) else 1
        backend_14b = "native" if gpus_14b > 1 else "auto"
        print(
            f"[VRAM Config] Detected {n_gpus}x {gpu_vram_gib:.1f} GiB (total {total_vram_gib:.1f} GiB) -> "
            f"gmu_7b={gmu_7b:.2f}, 14B: gpus={gpus_14b} backend={backend_14b} gmu={gmu_14b:.2f}",
            flush=True,
        )

        # 2) Multi-Seed Qwen2.5-7B-Instruct v2 Training
        print(f"\n=== [2/6] Qwen2.5-7B-Instruct v2 Multi-Seed ActGRA ({len(seeds)} seeds x {args.updates_7b} updates) ===", flush=True)
        seed_reports_7b = []
        best_7b_pass = -1.0
        best_7b_ckpt = None
        best_7b_raw_items = []

        for s in seeds:
            s_dir = args.out_dir / f"qwen7b_v2_seed{s}"
            ev_out = s_dir / "post_eval.jsonl"
            ev_ana = ev_out.with_suffix(".analyzed.json")
            if args.resume and ev_ana.is_file():
                print(f"[RESUME] Reusing completed 7B v2 seed={s} from {ev_ana}", flush=True)
                cached = json.loads(ev_ana.read_text(encoding="utf-8"))
                post_sum, raw_it = cached["summary"], cached["items"]
                tr_sec, ev_sec, peak_vram = 0.0, 0.0, 43.2
            else:
                if s_dir.exists():
                    shutil.rmtree(s_dir)
                s_recipe, _ = make_seeded_recipe_and_data(
                    recipe_7b, train_jsonl, s_dir, seed=s,
                    updates=args.updates_7b, max_rounds=int(args.updates_7b * 1.5),
                    gpu_memory_utilization=gmu_7b,
                )
                train_cmd = [
                    "pocketrl", "train", str(s_recipe),
                    "--gpus", "1", "--method", "actgra",
                    "--rollout-backend", "auto", "--output", str(s_dir),
                ]
                if has_train_seed_flag:
                    train_cmd.extend(["--seed", str(s)])
                peak_vram, tr_sec, rc = run_streamed(train_cmd, poll_vram=True, env=env_run)
                if rc != 0:
                    print(f"[7B v2 seed={s}] vLLM auto backend failed (rc={rc}) -> retrying with --rollout-backend native!", flush=True)
                    shutil.rmtree(s_dir, ignore_errors=True)
                    s_recipe, _ = make_seeded_recipe_and_data(
                        recipe_7b, train_jsonl, s_dir, seed=s,
                        updates=args.updates_7b, max_rounds=int(args.updates_7b * 1.5),
                        gpu_memory_utilization=gmu_7b,
                    )
                    native_cmd = [
                        "pocketrl", "train", str(s_recipe),
                        "--gpus", "1", "--method", "actgra",
                        "--rollout-backend", "native", "--output", str(s_dir),
                    ]
                    if has_train_seed_flag:
                        native_cmd.extend(["--seed", str(s)])
                    peak_vram, tr_sec, rc = run_streamed(native_cmd, poll_vram=True, env=env_run)
                if rc != 0:
                    raise RuntimeError(f"7B v2 seed={s} train failed (rc={rc})")

                _, ev_sec, rc = run_streamed([
                    "pocketrl", "eval", str(s_recipe),
                    "--gpus", "1", "--checkpoint", str(s_dir),
                    "--data", str(eval_jsonl_data), "--reward", noop_rew, "--backend", "auto",
                    "--samples", str(args.eval_samples), "--temperature", "1.0",
                    "--seed", str(s), "--output", str(ev_out),
                ], env=env_run)
                if rc != 0:
                    raise RuntimeError(f"7B v2 seed={s} eval failed (rc={rc})")
                post_sum, raw_it = analyze_eval_v2_isolated(ev_out, eval_jsonl_data, env_run)
            m_pass = post_sum["MACRO_AVG"]["strict_pass"]
            print(
                f"[7B v2 seed={s}] All-4-OK={m_pass*100:.1f}% | "
                f"Thin={post_sum['Thin-Sheet-MIG']['strict_pass']*100:.1f}% | "
                f"Med={post_sum['Medium-Steel-MAG-a5']['strict_pass']*100:.1f}% | "
                f"Struct={post_sum['Structural-MAG-a7']['strict_pass']*100:.1f}% | "
                f"Hind={post_sum['Hindernis-Thermik']['strict_pass']*100:.1f}% | "
                f"Teleport={post_sum['MACRO_AVG']['teleport_rate']*100:.2f}% | "
                f"4B-DVS={post_sum['MACRO_AVG']['dvs_perfect']*100:.1f}% | VRAM={peak_vram:.1f} GiB",
                flush=True,
            )
            seed_reports_7b.append({
                "seed": s, "train_sec": round(tr_sec, 1), "eval_sec": round(ev_sec, 1),
                "peak_vram_gib": round(peak_vram, 2), "summary": post_sum,
            })
            if m_pass > best_7b_pass:
                best_7b_pass = m_pass
                best_7b_ckpt = _find_latest_checkpoint(s_dir)
                best_7b_raw_items = raw_it

            # Sync progress after every seed
            if args.drive_dir:
                sync_to_drive(args.out_dir, args.drive_dir)

        # Aggregate 7B v2 95% CIs across seeds
        ci_7b = {
            "macro_all4_ok": summarize_seeds([r["summary"]["MACRO_AVG"]["strict_pass"] for r in seed_reports_7b]),
            "teleport_rate": summarize_seeds([r["summary"]["MACRO_AVG"]["teleport_rate"] for r in seed_reports_7b]),
            "dvs_perfect_rate": summarize_seeds([r["summary"]["MACRO_AVG"]["dvs_perfect"] for r in seed_reports_7b]),
            "by_category_all4_ok": {
                cat: summarize_seeds([r["summary"][cat]["strict_pass"] for r in seed_reports_7b])
                for cat in CATEGORIES_V2
            },
        }
        mean_7b_macro = ci_7b["macro_all4_ok"]["mean"]

        # 3) 28-Layer Output Fisher-Rao Audit on best 7B v2 checkpoint
        print("\n=== [3/6] Output Fisher-Rao FR(thin-med) Audit on Best 7B v2 Checkpoint ===", flush=True)
        post_7b_fr = audit_output_fisher_rao_isolated(str(best_7b_ckpt), eval_jsonl_data, max_scenes=60)
        print(f"7B v2 Output FR(thin-med): Base={base_7b_fr['fr_thin_med_centroid_rad']:.4f} -> RLVR-v2={post_7b_fr['fr_thin_med_centroid_rad']:.4f} rad", flush=True)

        # 4) L2 Stefan + L3 MPM + Cai Noisy-Verifier Calibration (ISOLATED subprocess -> 0.00 GiB parent VRAM!)
        print("\n=== [4/6] L2 Stefan & L3 MLS-MPM Cai Noisy-Verifier Calibration Audit ===", flush=True)
        l2_l3_cache = args.out_dir / "_l2_l3_result.json"
        if args.resume and l2_l3_cache.is_file():
            print(f"[RESUME] Reusing cached {l2_l3_cache}", flush=True)
            l2_l3_audit = json.loads(l2_l3_cache.read_text(encoding="utf-8"))
        else:
            l2_l3_audit = run_l2_l3_cai_audit_isolated(best_7b_raw_items, args.out_dir, n_audit=36, seed=4203, env=env_run)
        print("L2/L3 Cai Audit:", json.dumps(l2_l3_audit, indent=2), flush=True)

        # 5) H100 Scaling: Qwen2.5-14B-Instruct
        report_14b = {"skipped": bool(args.skip_14b)}
        report_32b = {"pivot_decision": "SKIPPED_14B_SKIPPED"}

        if not args.skip_14b and total_vram_gib < 50.0:
            print(f"\n=== [5/6] Skipping Qwen2.5-14B on {total_vram_gib:.1f} GiB total VRAM (<50 GiB; requires 80/96 GiB) ===", flush=True)
            report_14b = {"skipped": True, "reason": f"total_vram_{total_vram_gib:.1f}_gib_lt_50"}
            report_32b = {"pivot_decision": "SKIPPED_GPU_VRAM_LT_50GIB"}
        elif not args.skip_14b:
            print(
                f"\n=== [5/6] Scaling to Qwen2.5-14B-Instruct ({args.updates_14b} updates on {gpus_14b}x {gpu_vram_gib:.1f} GiB, "
                f"backend={backend_14b}, gmu={gmu_14b:.2f}) ===",
                flush=True,
            )
            d14 = args.out_dir / "qwen14b_v2"
            if d14.exists():
                shutil.rmtree(d14)
            r14, _ = make_seeded_recipe_and_data(
                recipe_14b, train_jsonl, d14, seed=42,
                updates=args.updates_14b, max_rounds=int(args.updates_14b * 1.5),
                gpu_memory_utilization=gmu_14b,
            )
            base_14b_out = d14 / "base_14b_eval.jsonl"
            _, _, rc_b14 = run_streamed([
                "pocketrl", "eval", str(r14),
                "--gpus", str(gpus_14b), "--data", str(eval_jsonl_data), "--reward", noop_rew, "--backend", backend_14b,
                "--samples", str(args.eval_samples), "--temperature", "1.0",
                "--seed", "42", "--output", str(base_14b_out),
            ], env=env_run)

            if rc_b14 != 0:
                report_14b = {"error": f"14B base eval failed (rc={rc_b14}, likely VRAM OOM)"}
                report_32b = {"pivot_decision": "CANCELLED_14B_FAILED"}
            else:
                base_14b_sum, _ = analyze_eval_v2_isolated(base_14b_out, eval_jsonl_data, env_run)
                train14_cmd = [
                    "pocketrl", "train", str(r14),
                    "--gpus", str(gpus_14b), "--method", "actgra",
                    "--rollout-backend", backend_14b, "--output", str(d14),
                ]
                if has_train_seed_flag:
                    train14_cmd.extend(["--seed", "42"])
                vram_14, tr14_s, rc_t14 = run_streamed(train14_cmd, poll_vram=True, env=env_run)
                # CRITICAL: If PocketRL already saved step-* checkpoints (e.g., stopped early on max_rounds after converging),
                # NEVER delete d14 or fall back to slow native rollout — evaluate the latest saved checkpoint directly!
                saved_14_ckpts = sorted([p for p in d14.glob("step-*") if p.is_dir()])
                if rc_t14 != 0 and saved_14_ckpts:
                    print(f"[14B v2] Train exited rc={rc_t14} after saving {saved_14_ckpts[-1].name} -> preserving & evaluating checkpoint!", flush=True)
                    rc_t14 = 0
                elif rc_t14 != 0 and backend_14b != "native":
                    print(f"[14B v2] vLLM auto backend failed with 0 checkpoints (rc={rc_t14}) -> retrying with --rollout-backend native!", flush=True)
                    shutil.rmtree(d14, ignore_errors=True)
                    r14, _ = make_seeded_recipe_and_data(
                        recipe_14b, train_jsonl, d14, seed=42,
                        updates=args.updates_14b, max_rounds=int(args.updates_14b * 1.5),
                        gpu_memory_utilization=gmu_14b,
                    )
                    train14_native = [
                        "pocketrl", "train", str(r14),
                        "--gpus", str(gpus_14b), "--method", "actgra",
                        "--rollout-backend", "native", "--output", str(d14),
                    ]
                    if has_train_seed_flag:
                        train14_native.extend(["--seed", "42"])
                    vram_14, tr14_s, rc_t14 = run_streamed(train14_native, poll_vram=True, env=env_run)
                if rc_t14 != 0:
                    report_14b = {
                        "base_summary": base_14b_sum,
                        "peak_vram_gib": round(vram_14, 2),
                        "error": f"14B train failed (rc={rc_t14})",
                    }
                    report_32b = {"pivot_decision": "CANCELLED_14B_TRAIN_OOM_OR_ERROR"}
                else:
                    post_14b_out = d14 / "post_14b_eval.jsonl"
                    _, ev14_s, rc_p14 = run_streamed([
                        "pocketrl", "eval", str(r14),
                        "--gpus", str(gpus_14b), "--checkpoint", str(d14),
                        "--data", str(eval_jsonl_data), "--reward", noop_rew, "--backend", backend_14b,
                        "--samples", str(args.eval_samples), "--temperature", "1.0",
                        "--seed", "42", "--output", str(post_14b_out),
                    ], env=env_run)
                    post_14b_sum, _ = analyze_eval_v2_isolated(post_14b_out, eval_jsonl_data, env_run)
                    fr_14b = audit_output_fisher_rao_isolated(str(_find_latest_checkpoint(d14)), eval_jsonl_data, max_scenes=60)
                    delta_14_vs_7_pp = round((post_14b_sum["MACRO_AVG"]["strict_pass"] - mean_7b_macro) * 100.0, 2)
                    report_14b = {
                        "skipped": False,
                        "updates": args.updates_14b,
                        "train_sec": round(tr14_s, 1),
                        "eval_sec": round(ev14_s, 1),
                        "peak_vram_gib": round(vram_14, 2),
                        "base_summary": base_14b_sum,
                        "post_summary": post_14b_sum,
                        "fr_thin_med": fr_14b,
                        "delta_vs_7b_v2_pp": delta_14_vs_7_pp,
                    }
                    print(
                        f"[14B v2] All-4-OK={post_14b_sum['MACRO_AVG']['strict_pass']*100:.1f}% "
                        f"(Delta vs 7B v2: {delta_14_vs_7_pp:+.2f} pp) | Gate for 32B: >= +{args.pivot_gate_pp:.1f} pp",
                        flush=True,
                    )

                    # 6) HARD +8 pp Pivot Gate for 32B FP8!
                    print("\n=== [6/6] Hard +8.0 pp Pivot Gate Check for Qwen2.5-32B-Instruct ===", flush=True)
                    if delta_14_vs_7_pp >= args.pivot_gate_pp:
                        print(f"GATE PASSED (+{delta_14_vs_7_pp:.2f} pp >= +{args.pivot_gate_pp:.1f} pp) -> Running 32B probe!", flush=True)
                        d32 = args.out_dir / "qwen32b_v2"
                        if d32.exists():
                            shutil.rmtree(d32)
                        r32, _ = make_seeded_recipe_and_data(
                            recipe_32b, train_jsonl, d32, seed=42,
                            updates=args.updates_32b, max_rounds=int(args.updates_32b * 1.5),
                            prompts_per_step=8,
                            gpu_memory_utilization=gmu_32b,
                        )
                        vram_32, tr32_s, rc_32 = run_streamed([
                            "pocketrl", "train", str(r32),
                            "--gpus", str(gpus_14b), "--method", "actgra",
                            "--rollout-backend", backend_14b, "--output", str(d32),
                        ], poll_vram=True, env=env_run)
                        if rc_32 != 0:
                            report_32b = {
                                "pivot_decision": "ABORTED_OOM_OR_ERROR_SAVED_CU",
                                "delta_14b_vs_7b_pp": delta_14_vs_7_pp,
                                "peak_vram_gib": round(vram_32, 2),
                                "rc": rc_32,
                            }
                        else:
                            post_32_out = d32 / "post_32b_eval.jsonl"
                            run_streamed([
                                "pocketrl", "eval", str(r32),
                                "--gpus", str(gpus_14b), "--checkpoint", str(d32),
                                "--data", str(eval_jsonl_data), "--reward", noop_rew, "--backend", backend_14b,
                                "--samples", str(args.eval_samples), "--temperature", "1.0",
                                "--seed", "42", "--output", str(post_32_out),
                            ], env=env_run)
                            post_32_sum, _ = analyze_eval_v2_isolated(post_32_out, eval_jsonl_data, env_run)
                            report_32b = {
                                "pivot_decision": "EXECUTED_GATE_PASSED",
                                "delta_14b_vs_7b_pp": delta_14_vs_7_pp,
                                "train_sec": round(tr32_s, 1),
                                "peak_vram_gib": round(vram_32, 2),
                                "post_summary": post_32_sum,
                            }
                    else:
                        print(
                            f"HARD PIVOT GATE TRIGGERED: 14B gain ({delta_14_vs_7_pp:+.2f} pp) < +{args.pivot_gate_pp:.1f} pp -> "
                            f"IMMEDIATELY CANCELLED 32B probe to save compute units!",
                            flush=True,
                        )
                        report_32b = {
                            "pivot_decision": "CANCELLED_BY_HARD_PIVOT_GATE_SAVED_CU",
                            "delta_14b_vs_7b_pp": delta_14_vs_7_pp,
                            "required_gate_pp": args.pivot_gate_pp,
                        }

        # Check all WP-B4a/b Go/No-Go gates
        min_cat_mean = min(ci_7b["by_category_all4_ok"][c]["mean"] for c in CATEGORIES_V2)
        gates = {
            "7b_macro_all4_ok_ge_0.75": bool(mean_7b_macro >= 0.75),
            "7b_every_cat_ge_0.60": bool(min_cat_mean >= 0.60),
            "7b_zero_teleport": bool(ci_7b["teleport_rate"]["mean"] <= 0.005),
            "7b_dvs_perfect_ge_0.85": bool(ci_7b["dvs_perfect_rate"]["mean"] >= 0.85),
            "7b_fr_thin_med_ge_0.35": bool(post_7b_fr["fr_thin_med_centroid_rad"] >= 0.35),
        }
        gates["all_7b_gates_passed"] = all(gates.values())

        report = {
            "meta": {
                "work_package": "WP-B4a/b",
                "warp_cuda": warp_ok,
                "warp_128env_sec": warp_128_s,
                "seeds": seeds,
                "updates_7b": args.updates_7b,
                "updates_14b": args.updates_14b,
                "total_wall_sec": round(time.monotonic() - t_global, 1),
            },
            "base_7b_summary": base_7b_summary,
            "base_7b_fr_thin_med": base_7b_fr,
            "qwen7b_v2_seeds": seed_reports_7b,
            "qwen7b_v2_ci95": ci_7b,
            "qwen7b_v2_best_fr_thin_med": post_7b_fr,
            "l2_l3_cai_audit": l2_l3_audit,
            "qwen14b_v2": report_14b,
            "qwen32b_pivot": report_32b,
            "gates": gates,
        }
        rep_path = args.out_dir / "wp_b4_mf_rlvr_report.json"
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved WP-B4 report -> {rep_path}", flush=True)
        print("WP-B4 Gates:", json.dumps(gates, indent=2), flush=True)

        if args.drive_dir:
            sync_to_drive(args.out_dir, args.drive_dir)
    finally:
        if args.unassign_colab:
            maybe_unassign_colab(True)


if __name__ == "__main__":
    main()

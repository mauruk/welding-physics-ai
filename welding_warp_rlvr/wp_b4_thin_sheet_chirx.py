"""Milestone M2 Hardening (WP-B4 chirx): Thin-Sheet Curriculum Reward + KL/Entropy-Floor Anti-Collapse Harness.

Directly closes BOTH honest partial falsifications recorded in WP-B4 Colab (`wp_b4_mf_rlvr_report.json`):
  1. `Thin-Sheet-MIG` 0.0% `melt_ok` (across all 3 seeds of 7B v2 [52.81% macro, 63.12% peak] and 14B):
     - Exact Warp 3D Goldak diagnosis: `ref_v2` (I=196/170 A, v=7.5 mm/s -> Q_lin=344.5 J/mm) passes strictly
       (T=2828 K, melt=2576/2760 mm^3 <= 3200 mm^3, st=48 >= 32 mm^3, All-4-OK=True).
     - However, `hot_thin` (190/165 A, v=6.5 mm/s -> melt=3768/3552 mm^3) still received phys_rew=0.452/0.500
       and `med_like` (220/185 A, v=6.0 mm/s -> melt=4432/5016 mm^3) still received total reward 0.764 because:
         (a) `s_melt` carried only 9.45% of total reward with wide 735 mm^3 decay scale;
         (b) `4B-LinearNO-Ens` LCB gave 0.936 (+0.140) even when total melt exceeded the 3200 mm^3 ceiling!
     - Fix: 3-stage curriculum reward (`stage3_thin_sheet_curriculum_reward`) with an asymmetric thin-sheet
       melt-ceiling multiplicative barrier (`melt_cap_mult = exp(-overshoot / scale_cap)` tightening
       750 -> 450 -> 280 mm^3 across Stages 1->3) applied to non-melt physics + 4B-LCB terms, annealed
       linear heat-input guidance (`Q_lin = eta * U * I_steady / v` in [280, 365] J/mm, decayed to 0 in Stage 3),
       and staged Thin-Sheet upsampling (50% -> 37.5% -> 25% exact balanced stratification).
     - Evaluation ALWAYS uses the UNMODIFIED strict ground-truth criteria (`stage3_rewards.py` + `stage3_rewards_v2.py`:
       `melt in [1100, 3200] mm^3`, `peak_T in [2500, 3150] K`, `HAZ/Melt in [1.4, 4.2]`, `sym <= 15%`, `st >= 32 mm^3`).

  2. `Qwen2.5-14B` entropy/regime collapse (`FR(thin-med) -> 0.0000 rad`, `frac_reward_zero_std -> 1.0`):
     - Fix:
       (a) Dynamic PocketRL capability probe (enables native `kl_coef`/`beta`/`entropy_coef` YAML fields when
           supported by the installed PocketRL build without risking unknown-key crashes);
       (b) Conservative anti-collapse 14B/7B hyperparameters (14B `lr=8e-7 -> 6e-7 -> 4e-7`, `temperature=1.18 -> 1.05`,
           `samples=12`, `max_grad_norm=0.5`, disk-safe checkpoint pruning `keep_last=1` preventing `os error 28`);
       (c) Reward-side cross-variant regime-separation & within-prompt diversity floor breaking identical-reward ties;
       (d) Live `EntropyFloorMonitor` watchdog parsing PocketRL JSON step telemetry (`frac_reward_zero_std`,
           `reward_std`, `updated`) to halt early on collapse and adaptively cool LR / raise temperature;
       (e) Isolated `decision_I_start` KL + Token-Entropy + Output Fisher-Rao probe (`audit_kl_entropy_fisher_rao`).

Works both as:
  - A PocketRL reward module (`wp_b4_thin_sheet_chirx.py:stage3_thin_sheet_curriculum_reward`)
  - A standalone CLI orchestrator (`--smoke` for 0-CU local verification, `--mode prepare-only|train-7b|train-14b`).
"""

# NOTE: Intentionally omit `from __future__ import annotations`!
# `pocketrl/rewards.py:33-35` loads `.py` reward modules via
# `spec_from_file_location("pocketrl_custom_reward", path)` + `exec_module(loaded)`
# WITHOUT registering `loaded` in `sys.modules`. Under Python 3.10, combining
# PEP 563 stringified annotations with `@dataclass` triggers
# `dataclasses._is_type -> sys.modules.get(cls.__module__).__dict__` -> AttributeError!

import argparse
import gc
import importlib.util
import inspect
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
for cand in (
    str(_THIS_DIR),
    "/content/welding_warp_rlvr",
    str(_THIS_DIR.parent / "stage5_science"),
    "/content/stage5_science",
    str(_THIS_DIR.parent / "stage4_physics_transformers"),
    "/content/stage4_physics_transformers",
):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from generate_stage3_data_v2 import (
    CATEGORIES_V2,
    USD_STAGE3_V2,
    build_stage3_v2_reference,
    generate_v2,
)
from stage3_rewards import _score_physics, check_geometry_gate
from stage3_rewards_v2 import _score_4b_lcb_batch, evaluate_batch_mf_v2
from warp_heat_solver import ETA_MAG, VARIANT_PHYSICS, WeldSchedule, simulate_batch


# ---------------------------------------------------------------------------
# 1. Curriculum Stage Parameters & Thin-Sheet Melt-Ceiling Reward Shaping
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CurriculumStageConfig:
    stage: int
    name: str
    scale_cap_mm3: float          # Asymmetric thin-sheet >3200 mm^3 barrier decay scale
    w_q_guide: float              # Linear heat-input potential weight (annealed to 0 in stage 3!)
    thin_melt_weight: float       # Explicit melt-band shaping weight inside thin_sheet physics score
    diversity_bonus: float        # Small anti-template spread regularizer breaking zero-std ties
    cat_slots_per_16: Dict[str, int]  # Exact prompt counts per 16-prompt ActGRA mini-batch


CURRICULUM_STAGES: Dict[int, CurriculumStageConfig] = {
    1: CurriculumStageConfig(
        stage=1,
        name="stage1_thin_basin_discovery",
        scale_cap_mm3=750.0,
        w_q_guide=0.08,
        thin_melt_weight=0.24,
        diversity_bonus=0.025,
        cat_slots_per_16={
            "Thin-Sheet-MIG": 8,
            "Medium-Steel-MAG-a5": 2,
            "Structural-MAG-a7": 3,
            "Hindernis-Thermik": 3,
        },
    ),
    2: CurriculumStageConfig(
        stage=2,
        name="stage2_ceiling_hardening",
        scale_cap_mm3=450.0,
        w_q_guide=0.03,
        thin_melt_weight=0.24,
        diversity_bonus=0.020,
        cat_slots_per_16={
            "Thin-Sheet-MIG": 6,
            "Medium-Steel-MAG-a5": 3,
            "Structural-MAG-a7": 3,
            "Hindernis-Thermik": 4,
        },
    ),
    3: CurriculumStageConfig(
        stage=3,
        name="stage3_strict_balanced_polish",
        scale_cap_mm3=280.0,
        w_q_guide=0.00,
        thin_melt_weight=0.22,
        diversity_bonus=0.015,
        cat_slots_per_16={
            "Thin-Sheet-MIG": 4,
            "Medium-Steel-MAG-a5": 4,
            "Structural-MAG-a7": 4,
            "Hindernis-Thermik": 4,
        },
    ),
}

_CURR_CALL_CNT = 0
_ACTIVE_CHILD_PGRPS: Set[int] = set()
_ACTIVE_CHILD_LOCK = threading.Lock()


def _parse_float_triple(raw: str, name: str) -> Tuple[float, float, float]:
    vals = tuple(float(x.strip()) for x in raw.split(",") if x.strip())
    if len(vals) != 3:
        raise ValueError(f"{name} must have 3 comma-separated floats, got: {raw!r}")
    return vals  # type: ignore[return-value]


def _terminate_pgrp(pgid: int, grace_sec: float = 5.0) -> None:
    """Cleanly terminate a detached child process group (SIGTERM -> grace -> SIGKILL)."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        return
    deadline = time.monotonic() + max(0.2, grace_sec)
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            return
        time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _cleanup_all_child_pgrps(grace_sec: float = 5.0) -> None:
    with _ACTIVE_CHILD_LOCK:
        pgids = list(_ACTIVE_CHILD_PGRPS)
    for pgid in pgids:
        _terminate_pgrp(pgid, grace_sec=grace_sec)
    with _ACTIVE_CHILD_LOCK:
        _ACTIVE_CHILD_PGRPS.clear()


def _install_termination_handlers() -> Tuple[object, object]:
    """Ensure SIGTERM/SIGINT cleanly kill any detached `pocketrl` child process groups."""
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)

    def _handle(signum, _frame):
        print(f"\n[SignalGuard] Caught signal {signum} -> terminating active child process group(s)...", flush=True)
        _cleanup_all_child_pgrps(grace_sec=5.0)
        raise SystemExit(128 + int(signum))

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    return prev_term, prev_int


def _restore_termination_handlers(prev_term, prev_int) -> None:
    try:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
    except Exception:
        pass


def detect_gpu_vram_gib() -> Tuple[int, float]:
    """Query visible GPU count & GPU-0 total VRAM (GiB) via nvidia-smi (0 MiB parent VRAM)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        mibs = [float(ln.strip()) for ln in out.splitlines() if ln.strip()]
        if mibs:
            return len(mibs), round(mibs[0] / 1024.0, 2)
    except Exception:
        pass
    return 0, 0.0


def resolve_safe_gmu(gmu_arg: Union[str, float], model_size: str, vram_gib: Optional[float] = None) -> float:
    """Resolve vLLM `gpu_memory_utilization` safely for 40GB (0.48), 48GB (0.52), or 80GB+ (0.58) GPUs."""
    raw = str(gmu_arg).strip().lower()
    if raw not in ("", "auto", "0", "0.0"):
        val = float(raw)
        if not (0.10 <= val <= 0.90):
            raise ValueError(f"--gmu must be in [0.10, 0.90] or 'auto', got: {gmu_arg!r}")
        return val
    if vram_gib is None:
        _, vram_gib = detect_gpu_vram_gib()
    if model_size == "14b":
        if vram_gib >= 70.0:
            return 0.56
        if vram_gib >= 44.0:
            return 0.54
        return 0.46
    # 7B single-GPU safe ceilings leaving ample headroom for ActGRA backward + Warp 3D Goldak PDE
    if vram_gib >= 70.0:
        return 0.58
    if vram_gib >= 44.0:
        return 0.52
    if vram_gib > 0.0:
        return 0.48
    return 0.52


def _resolve_stage(
    stage: Optional[Union[int, str, CurriculumStageConfig]] = None,
    call_count: int = 0,
    allow_env_overrides: bool = True,
) -> CurriculumStageConfig:
    if isinstance(stage, CurriculumStageConfig):
        return stage
    if isinstance(stage, int) and stage in CURRICULUM_STAGES:
        base_cfg = CURRICULUM_STAGES[stage]
    else:
        raw = str(stage if stage is not None else os.environ.get("WP_B4_CURRICULUM_STAGE", "auto")).strip().lower()
        if raw in ("1", "2", "3"):
            base_cfg = CURRICULUM_STAGES[int(raw)]
        else:
            s1_calls = int(os.environ.get("WP_B4_STAGE1_CALLS", "15"))
            s2_calls = int(os.environ.get("WP_B4_STAGE2_CALLS", "35"))
            if call_count <= s1_calls:
                base_cfg = CURRICULUM_STAGES[1]
            elif call_count <= s2_calls:
                base_cfg = CURRICULUM_STAGES[2]
            else:
                base_cfg = CURRICULUM_STAGES[3]

    if allow_env_overrides:
        cap_env = os.environ.get("WP_B4_SCALE_CAP_MM3", "").strip()
        q_env = os.environ.get("WP_B4_W_Q_GUIDE", "").strip()
        if cap_env or q_env:
            return CurriculumStageConfig(
                stage=base_cfg.stage,
                name=base_cfg.name,
                scale_cap_mm3=float(cap_env) if cap_env else base_cfg.scale_cap_mm3,
                w_q_guide=float(q_env) if q_env else base_cfg.w_q_guide,
                thin_melt_weight=base_cfg.thin_melt_weight,
                diversity_bonus=base_cfg.diversity_bonus,
                cat_slots_per_16=base_cfg.cat_slots_per_16,
            )
    return base_cfg


def _band_score(val: float, lo: float, hi: float, scale: float) -> float:
    if lo <= val <= hi:
        return 1.0
    dist = (lo - val) if val < lo else (val - hi)
    return math.exp(-dist / max(scale, 1e-6))


def evaluate_batch_thin_sheet_curriculum(
    completions: List[str],
    scene_jsons: List[str],
    stage: Union[int, str, CurriculumStageConfig] = 1,
    backend: str = "auto",
) -> List[Tuple[float, bool, dict]]:
    """Evaluate a rollout batch with Thin-Sheet asymmetric melt-ceiling shaping & regime-diversity floor.

    NOTE: `strict_pass` is ALWAYS computed with the exact unmodified `check_geometry_gate` + `_score_physics`
    criteria (`melt in [1100, 3200] mm^3`, `peak_T in [2500, 3150] K`, `HAZ/Melt in [1.4, 4.2]`, `sym <= 0.15`,
    `min_station >= 32 mm^3`) — zero relaxation of any physical verification gate!
    """
    cfg = _resolve_stage(stage, call_count=_CURR_CALL_CNT, allow_env_overrides=not isinstance(stage, int))
    scenes = [json.loads(sj) for sj in scene_jsons]
    gate_results = [check_geometry_gate(c, sc) for c, sc in zip(completions, scenes, strict=True)]

    sim_indices, sim_schedules = [], []
    for idx, (_g_rew, _g_ok, sched, diag) in enumerate(gate_results):
        if sched is not None and diag["collision_pts"] == 0 and diag["crosses_web"] and diag["max_gap_mm"] <= 2.0:
            sim_indices.append(idx)
            sim_schedules.append(sched)

    phys_by_idx: Dict[int, dict] = {}
    lcb_by_idx: Dict[int, dict] = {}
    sched_by_idx: Dict[int, WeldSchedule] = {}
    if sim_schedules:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        phys_outs = []
        for off in range(0, len(sim_schedules), 32):
            chunk = sim_schedules[off : off + 32]
            try:
                phys_outs.extend(simulate_batch(chunk, backend=backend))
            except RuntimeError as e:
                emsg = str(e).lower()
                if "out of memory" in emsg or "primary context" in emsg or "failed to allocate" in emsg:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    phys_outs.extend(simulate_batch(chunk, backend="torch"))
                else:
                    raise
        lcb_outs = _score_4b_lcb_batch(sim_schedules, phys_outs)
        for idx, sc_obj, p_out, l_out in zip(sim_indices, sim_schedules, phys_outs, lcb_outs, strict=True):
            phys_by_idx[idx] = p_out
            lcb_by_idx[idx] = l_out
            sched_by_idx[idx] = sc_obj

    # Compute batch-level Medium-Steel reference current/speed to detect 14B-style cross-variant template collapse
    med_currents = [sc.I_front_steady_a for sc in sched_by_idx.values() if sc.variant == "medium_steel"]
    med_speeds = [sc.v_front_mm_s for sc in sched_by_idx.values() if sc.variant == "medium_steel"]
    mean_med_I = float(np.mean(med_currents)) if med_currents else 198.0
    mean_med_v = float(np.mean(med_speeds)) if med_speeds else 6.3

    # Track per-prompt parameter diversity to break zero-std GRPO plateaus
    by_scene_params: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for idx, sc_obj in sched_by_idx.items():
        by_scene_params[scene_jsons[idx]].append((sc_obj.I_front_steady_a, sc_obj.v_front_mm_s))

    final = []
    for idx, (g_rew, g_ok, sched, diag) in enumerate(gate_results):
        l0_score = min(0.28, max(0.0, g_rew * (0.28 / 0.35)))
        if idx not in phys_by_idx:
            final.append((
                float(l0_score),
                False,
                {
                    **diag,
                    "phys_ok": False,
                    "sim_ran": False,
                    "dvs_perfect": False,
                    "dvs_lcb": 0.0,
                    "curriculum_stage": cfg.stage,
                    "melt_cap_mult": 0.0,
                    "template_collapse_flag": False,
                },
            ))
            continue

        sc_dict = scenes[idx]
        sc_obj = sched_by_idx[idx]
        phys = phys_by_idx[idx]
        lcb_d = lcb_by_idx[idx]
        p_rew, p_ok, p_diag = _score_physics(phys, sc_dict)

        clr_mult = math.exp(-float(diag.get("clearance_viol_mm", 0.0)) / 15.0)
        if g_ok:
            g_mult = 1.0
        else:
            f_ok = diag.get("front_err_mm", 99.0) <= 2.5
            b_ok = diag.get("back_err_mm", 99.0) <= 2.5
            g_mult = clr_mult * (
                0.45
                + 0.20 * float(f_ok and b_ok)
                + 0.175 * float(diag.get("tilt_ok", False))
                + 0.175 * float(diag.get("dir_ok", False))
            )

        strict_pass = bool(g_ok and p_ok)
        melt_cap_mult = 1.0
        template_collapse = False
        q_lin_J_mm = ETA_MAG * sc_obj.voltage_v * sc_obj.I_front_steady_a / max(sc_obj.v_front_mm_s, 1.0)

        if sc_dict["variant"] == "thin_sheet":
            vp = VARIANT_PHYSICS["thin_sheet"]
            m_lo, m_hi = vp["melt_band_mm3"]
            mf, mb = float(phys["melt_front_mm3"]), float(phys["melt_back_mm3"])
            pf, pb = float(phys["peak_T_front_K"]), float(phys["peak_T_back_K"])
            hm = float(phys["haz_to_melt"])
            sym = float(phys["sym_err"])
            st_min = min(float(phys["min_station_front_mm3"]), float(phys["min_station_back_mm3"]))

            overshoot = max(0.0, max(mf, mb) - m_hi)
            undershoot = max(0.0, m_lo - min(mf, mb))
            melt_cap_mult = math.exp(-overshoot / cfg.scale_cap_mm3) * math.exp(-undershoot / 500.0)

            # Reweighted thin-sheet physics core [0..0.44]: strong melt-band gradient + strict ceiling gate
            t_lo, t_hi = float(sc_dict["peak_T_min_K"]), float(sc_dict["peak_T_max_K"])
            s_temp = 0.5 * _band_score(pf, t_lo, t_hi, 300.0) + 0.5 * _band_score(pb, t_lo, t_hi, 300.0)
            # Tighter asymmetric melt decay above 3200 mm^3 so overheated plans lose reward rapidly
            s_mf = _band_score(mf, m_lo, m_hi, 320.0 if mf > m_hi else 550.0)
            s_mb = _band_score(mb, m_lo, m_hi, 320.0 if mb > m_hi else 550.0)
            s_melt = 0.5 * (s_mf + s_mb)
            s_hm = _band_score(hm, 1.4, 4.2, 0.9)
            s_sym = 1.0 if sym <= 0.12 else math.exp(-(sym - 0.12) / 0.15)
            min_st = float(vp["min_station_mm3"])
            s_st = 1.0 if st_min >= min_st else math.exp(-(min_st - st_min) / max(min_st, 20.0))

            w_melt = cfg.thin_melt_weight
            w_other = 0.44 - w_melt
            other_phys = w_other * (0.40 * s_temp + 0.25 * s_sym + 0.20 * s_st + 0.15 * s_hm)
            # Melt ceiling gate blocks high non-melt + 4B-LCB reward when melt > 3200 mm^3!
            l1_warp = w_melt * s_melt + melt_cap_mult * other_phys
            l1_mpm = 0.13 * float(lcb_d["dvs_lcb"]) * melt_cap_mult

            # Stage 1-2 linear heat-input shaping (annealed to 0 in Stage 3!)
            s_q = _band_score(q_lin_J_mm, 280.0, 365.0, 45.0)
            q_bonus = cfg.w_q_guide * s_q

            # Anti-template-collapse check: penalize thin_sheet mimicking medium_steel or system-prompt template
            # (e.g., I_steady ~ 185-200 A, v ~ 6.0-6.3 mm/s, Q_lin >= 410 J/mm vs valid thin_sheet ~345 J/mm)
            if (
                (sc_obj.I_front_steady_a >= mean_med_I - 18.0 and sc_obj.v_front_mm_s <= mean_med_v + 0.5)
                or (q_lin_J_mm >= 410.0 and sc_obj.v_front_mm_s <= 6.5)
            ):
                template_collapse = True
                collapse_pen = -0.04
            else:
                collapse_pen = 0.0

            # Small within-prompt diversity bonus only when not already strictly passing & not collapsed
            group_pts = by_scene_params[scene_jsons[idx]]
            if len(group_pts) >= 2 and not strict_pass and not template_collapse:
                g_i_std = float(np.std([pt[0] for pt in group_pts]))
                g_v_std = float(np.std([pt[1] for pt in group_pts]))
                div_sig = min(1.0, 0.5 * (g_i_std / 12.0) + 0.5 * (g_v_std / 0.6))
                div_bonus = cfg.diversity_bonus * div_sig * (0.5 + 0.5 * s_melt)
            else:
                div_bonus = 0.0

            total = l0_score + g_mult * (l1_warp + l1_mpm + q_bonus) + collapse_pen + div_bonus + (0.15 if strict_pass else 0.0)
        else:
            # Medium-Steel & Structural: keep proven v2 shaping intact + strict All-4-OK bonus (+0.15)
            l1_warp = p_rew * (0.44 / 0.50)
            l1_mpm = 0.13 * float(lcb_d["dvs_lcb"])
            total = l0_score + g_mult * (l1_warp + l1_mpm) + (0.15 if strict_pass else 0.0)

        final.append((
            float(min(1.0, max(0.0, total))),
            strict_pass,
            {
                **diag,
                **p_diag,
                **lcb_d,
                "sim_ran": True,
                "curriculum_stage": cfg.stage,
                "melt_cap_mult": round(melt_cap_mult, 4),
                "q_lin_J_mm": round(q_lin_J_mm, 1),
                "template_collapse_flag": template_collapse,
            },
        ))
    return final


def stage3_thin_sheet_curriculum_reward(prompts, completions, scene_json, **kwargs):
    """PocketRL ActGRA curriculum reward fixing Thin-Sheet melt overshoot & regime template collapse."""
    global _CURR_CALL_CNT
    _CURR_CALL_CNT += 1
    cfg = _resolve_stage(None, call_count=_CURR_CALL_CNT, allow_env_overrides=True)
    out = evaluate_batch_thin_sheet_curriculum(completions, scene_json, stage=cfg, backend="auto")
    if _CURR_CALL_CNT % 4 == 0 and out:
        n = len(out)
        g_pct = 100.0 * sum(1 for _, _, d in out if d.get("geom_ok")) / n
        sp_pct = 100.0 * sum(1 for _, sp, _ in out if sp) / n
        melt_pct = 100.0 * sum(1 for _, _, d in out if d.get("melt_ok")) / n
        thin_rows = [(r, sp, d) for (r, sp, d), sj in zip(out, scene_json, strict=True) if '"thin_sheet"' in sj]
        thin_melt = 100.0 * sum(1 for _, _, d in thin_rows if d.get("melt_ok")) / max(1, len(thin_rows))
        thin_ok = 100.0 * sum(1 for _, sp, _ in thin_rows if sp) / max(1, len(thin_rows))
        coll = sum(1 for _, _, d in thin_rows if d.get("template_collapse_flag"))
        print(
            f"[WP-B4 Curr stg={cfg.stage} cap={cfg.scale_cap_mm3:.0f} q={cfg.w_q_guide:.2f} call={_CURR_CALL_CNT}] "
            f"geom={g_pct:.0f}% melt={melt_pct:.0f}% All4OK={sp_pct:.1f}% | "
            f"Thin(n={len(thin_rows)}): melt_ok={thin_melt:.0f}% All4OK={thin_ok:.1f}% collapse_flags={coll}",
            flush=True,
        )
    return [r for r, _, _ in out]


def stage3_thin_sheet_curriculum_pass_rate(prompts, completions, scene_json, **kwargs):
    """Strict unmodified binary 0/1 All-4-OK pass rate."""
    return [1.0 if sp else 0.0 for _, sp, _ in evaluate_batch_mf_v2(completions, scene_json, backend="auto")]


# ---------------------------------------------------------------------------
# 2. Staged Curriculum Dataset Generator (50% -> 37.5% -> 25% Thin-Sheet)
# ---------------------------------------------------------------------------

def build_curriculum_datasets(
    base_train_jsonl: Path,
    out_dir: Path,
    seed: int = 42,
    blocks_per_stage: int = 30,
) -> Dict[int, dict]:
    """Build 3 stratified curriculum JSONL files whose 16-prompt blocks enforce exact Thin-Sheet ratios."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in base_train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_cat: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["dataset"]].append(r)

    manifest: Dict[int, dict] = {}
    for stg_id, cfg in CURRICULUM_STAGES.items():
        rng = random.Random(seed * 997 + stg_id * 31)
        pools = {c: list(by_cat[c]) for c in CATEGORIES_V2}
        cursors = {c: 0 for c in CATEGORIES_V2}
        for c in CATEGORIES_V2:
            rng.shuffle(pools[c])

        out_rows: List[dict] = []
        counts: Dict[str, int] = defaultdict(int)
        for _blk in range(blocks_per_stage):
            block_items: List[dict] = []
            for c in CATEGORIES_V2:
                n_slots = cfg.cat_slots_per_16[c]
                for _ in range(n_slots):
                    if cursors[c] >= len(pools[c]):
                        rng.shuffle(pools[c])
                        cursors[c] = 0
                    block_items.append(pools[c][cursors[c]])
                    cursors[c] += 1
                    counts[c] += 1
            rng.shuffle(block_items)
            out_rows.extend(block_items)

        dst = out_dir / f"curriculum_stage{stg_id}_seed{seed}.jsonl"
        dst.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
            encoding="utf-8",
        )
        n_tot = len(out_rows)
        manifest[stg_id] = {
            "stage": stg_id,
            "name": cfg.name,
            "path": str(dst),
            "n_rows": n_tot,
            "counts": dict(counts),
            "thin_sheet_frac": round(counts["Thin-Sheet-MIG"] / max(1, n_tot), 4),
        }
    return manifest


# ---------------------------------------------------------------------------
# 3. PocketRL Capability Probe, Anti-Collapse Recipe Builder & Live Watchdog
# ---------------------------------------------------------------------------

def probe_pocketrl_capabilities() -> dict:
    """Dynamically detect installed PocketRL CLI flags & YAML config keys (zero hardcoded guesswork)."""
    caps = {
        "pocketrl_installed": False,
        "supports_seed_flag": False,
        "supports_enforce_eager_yaml": False,
        "kl_yaml_key": None,
        "entropy_yaml_key": None,
        "supported_config_keys": [],
    }
    if shutil.which("pocketrl") is None:
        return caps
    caps["pocketrl_installed"] = True
    try:
        help_out = subprocess.check_output(["pocketrl", "train", "--help"], text=True, stderr=subprocess.STDOUT)
        caps["supports_seed_flag"] = "--seed" in help_out
    except Exception:
        pass

    # Inspect PocketRL config dataclass/class fields if importable in this Python env
    try:
        import pocketrl  # type: ignore

        found_keys: Set[str] = set()
        for mod_name in ("pocketrl.config", "pocketrl.trainer", "pocketrl.recipe"):
            try:
                mod = __import__(mod_name, fromlist=["*"])
                for _, obj in inspect.getmembers(mod, inspect.isclass):
                    ann = getattr(obj, "__annotations__", {})
                    if isinstance(ann, dict):
                        found_keys.update(ann.keys())
                    dc_fields = getattr(obj, "__dataclass_fields__", {})
                    if isinstance(dc_fields, dict):
                        found_keys.update(dc_fields.keys())
            except Exception:
                continue
        caps["supported_config_keys"] = sorted(found_keys)
        caps["supports_enforce_eager_yaml"] = "enforce_eager" in found_keys
        for k in ("kl_coef", "kl_beta", "beta", "kl_penalty"):
            if k in found_keys:
                caps["kl_yaml_key"] = k
                break
        for k in ("entropy_coef", "entropy_bonus", "ent_coef"):
            if k in found_keys:
                caps["entropy_yaml_key"] = k
                break
    except Exception:
        pass
    return caps


def write_anticollapse_recipe(
    out_path: Path,
    model_id_or_dir: str,
    data_jsonl: Path,
    output_dir: Path,
    reward_spec: str,
    model_size: str,
    stage: int,
    updates: int,
    gpus: int,
    gpu_memory_utilization: float,
    pocketrl_caps: dict,
    lr_scale: float = 1.0,
    temp_offset: float = 0.0,
    save_every_override: int = 0,
    enforce_eager: Optional[bool] = None,
) -> Path:
    """Write a stage-specific anti-collapse PocketRL YAML recipe for 7B or 14B."""
    is_14b = (model_size == "14b")
    # Conservative LR & exploration floor preventing 14B's step-12..47 entropy collapse
    lr_table = {
        "7b": {1: 2.0e-6, 2: 1.5e-6, 3: 1.0e-6},
        "14b": {1: 8.0e-7, 2: 6.0e-7, 3: 4.0e-7},
    }
    temp_table = {
        "7b": {1: 1.12, 2: 1.06, 3: 1.00},
        "14b": {1: 1.18, 2: 1.12, 3: 1.05},
    }
    lr = lr_table["14b" if is_14b else "7b"][stage] * lr_scale
    temperature = min(1.35, temp_table["14b" if is_14b else "7b"][stage] + temp_offset)
    samples = 12 if is_14b else 10
    prompts_per_step = 16
    max_rounds = max(updates + 8, int(math.ceil(updates * 1.6)))
    save_every = int(save_every_override) if save_every_override > 0 else max(8, updates // 2)

    lines = [
        f"model: {model_id_or_dir}",
        f"data: {data_jsonl}",
        f"reward: {reward_spec}",
        "prompt_mode: chat",
        f"output: {output_dir}",
        "device: cuda",
        f"gpus: {gpus}",
        f"updates: {updates}",
        f"max_rounds: {max_rounds}",
        f"prompts_per_step: {prompts_per_step}",
        f"samples: {samples}",
        "context_length: 4096",
        "max_new_tokens: 1536",
        f"temperature: {temperature:.2f}",
        f"top_p: {0.98 if is_14b else 1.00:.2f}",
        "zero_on_truncation: true",
        "rank: 128",
        "refresh: 8",
        "min_sketch_tokens: 1024",
        "remainder_bits: 4",
        f"lr: {lr:.8f}",
        f"max_grad_norm: {0.5 if is_14b else 0.7:.2f}",
        f"save_every: {save_every}",
        f"gpu_memory_utilization: {gpu_memory_utilization:.2f}",
    ]
    # Add native KL / entropy / enforce_eager keys ONLY if verified supported by installed PocketRL!
    if enforce_eager is not None and pocketrl_caps.get("supports_enforce_eager_yaml"):
        lines.append(f"enforce_eager: {'true' if enforce_eager else 'false'}")
    kl_key = pocketrl_caps.get("kl_yaml_key")
    if kl_key:
        lines.append(f"{kl_key}: {0.04 if is_14b else 0.02:.4f}")
    ent_key = pocketrl_caps.get("entropy_yaml_key")
    if ent_key:
        lines.append(f"{ent_key}: {0.015 if is_14b else 0.008:.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


@dataclass
class EntropyFloorMonitor:
    """Streaming telemetry watchdog detecting 14B-style zero-std / entropy collapse early."""

    max_zero_std_frac: float = 0.85
    min_reward_std: float = 0.015
    patience_rounds: int = 4
    consec_collapse_rounds: int = 0
    total_rounds: int = 0
    total_updates: int = 0
    collapse_triggered: bool = False
    collapse_reason: str = ""
    history: List[dict] = field(default_factory=list)

    def observe_line(self, line: str) -> bool:
        """Parse a PocketRL stdout line; return True iff entropy-collapse early-stop should trigger."""
        s = line.strip()
        if not (s.startswith("{") and s.endswith("}")):
            return False
        try:
            obj = json.loads(s)
        except Exception:
            return False
        if "round" not in obj or "frac_reward_zero_std" not in obj:
            return False

        self.total_rounds += 1
        updated = bool(obj.get("updated", True))
        if updated:
            self.total_updates = max(self.total_updates, int(obj.get("step", self.total_updates)))
        fz = float(obj.get("frac_reward_zero_std", 0.0))
        rstd = float(obj.get("reward_std", 0.0))
        self.history.append({
            "step": int(obj.get("step", 0)),
            "round": int(obj.get("round", 0)),
            "updated": updated,
            "reward": round(float(obj.get("reward", 0.0)), 4),
            "reward_std": round(rstd, 4),
            "frac_reward_zero_std": round(fz, 4),
        })

        is_collapsed = (fz >= self.max_zero_std_frac) or (not updated) or (rstd < self.min_reward_std)
        if is_collapsed:
            self.consec_collapse_rounds += 1
        else:
            self.consec_collapse_rounds = 0

        if self.consec_collapse_rounds >= self.patience_rounds and not self.collapse_triggered:
            self.collapse_triggered = True
            self.collapse_reason = (
                f"entropy_collapse_detected_at_round_{obj.get('round')}_step_{obj.get('step')}_"
                f"zero_std={fz:.3f}_rstd={rstd:.4f}_consec={self.consec_collapse_rounds}"
            )
            return True
        return False

    def summary(self) -> dict:
        return {
            "total_rounds": self.total_rounds,
            "total_updates": self.total_updates,
            "collapse_triggered": self.collapse_triggered,
            "collapse_reason": self.collapse_reason,
            "max_frac_zero_std": round(max((h["frac_reward_zero_std"] for h in self.history), default=0.0), 4),
            "final_reward": self.history[-1]["reward"] if self.history else 0.0,
        }


# ---------------------------------------------------------------------------
# 4. Exact Token-Entropy, Forward KL, & Output Fisher-Rao Probe
# ---------------------------------------------------------------------------

def compute_kl_entropy_fr_from_probs(
    probs_curr: np.ndarray,
    probs_ref: Optional[np.ndarray],
    labels: List[str],
    eps: float = 1e-12,
) -> dict:
    """Compute next-token Shannon entropy H(p), KL(p || p_ref), and Output Fisher-Rao FR(thin-med)."""
    from stage3_rlvr_geometry_audit import _regime_fisher_rao

    p = np.clip(np.asarray(probs_curr, dtype=np.float64), eps, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    ent_per_scene = -np.sum(p * np.log(p), axis=-1)

    ent_by_regime: Dict[str, float] = {}
    for reg in sorted(set(labels)):
        idx = [i for i, lbl in enumerate(labels) if lbl == reg]
        ent_by_regime[reg] = round(float(np.mean(ent_per_scene[idx])), 4)

    kl_mean = None
    kl_max = None
    if probs_ref is not None:
        q = np.clip(np.asarray(probs_ref, dtype=np.float64), eps, 1.0)
        q = q / q.sum(axis=-1, keepdims=True)
        kl_vec = np.sum(p * (np.log(p) - np.log(q)), axis=-1)
        kl_mean = round(float(np.mean(kl_vec)), 4)
        kl_max = round(float(np.max(kl_vec)), 4)

    fr_stats = _regime_fisher_rao(p, labels)
    fr_thin_med = fr_stats.get(
        "centroid_medium_steel_vs_thin_sheet",
        fr_stats.get("centroid_thin_sheet_vs_medium_steel", 0.0),
    )
    return {
        "n_scenes": len(labels),
        "entropy_mean_nats": round(float(np.mean(ent_per_scene)), 4),
        "entropy_min_nats": round(float(np.min(ent_per_scene)), 4),
        "entropy_by_regime_nats": ent_by_regime,
        "entropy_floor_ok_ge_0_15": bool(float(np.mean(ent_per_scene)) >= 0.15),
        "kl_to_ref_mean_nats": kl_mean,
        "kl_to_ref_max_nats": kl_max,
        "fr_thin_med_centroid_rad": round(float(fr_thin_med), 4),
        "fr_gate_ge_0_35": bool(float(fr_thin_med) >= 0.35),
        "all_regime_fr": fr_stats,
    }


@torch.no_grad()
def _collect_decision_probs(model_id_or_dir: str, eval_rows: List[dict], max_scenes: int = 60) -> Tuple[np.ndarray, List[str]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from stage3_rlvr_geometry_audit import build_stage3_decision_prefix

    subset = eval_rows[:max_scenes]
    tok = AutoTokenizer.from_pretrained(model_id_or_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id_or_dir,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id_or_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    model.eval()
    probs_list, labels = [], []
    for row in subset:
        sc = json.loads(row["scene_json"])
        labels.append(sc["variant"])
        prefix = build_stage3_decision_prefix(row["scene_json"])
        prompt_text = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True) + prefix
        enc = tok(prompt_text, return_tensors="pt").to(model.device)
        logits = model(**enc).logits[0, -1, :].float()
        probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.stack(probs_list, axis=0), labels


def _build_kl_fr_probe_code(
    ckpt_dir: str,
    ref_model_id: str,
    eval_jsonl_path: Path,
    ref_cache: Path,
    out_json: Path,
    max_scenes: int = 60,
) -> str:
    """Build multi-line Python source for isolated KL/Entropy/Fisher-Rao subprocess (no `;`-joined compound blocks)."""
    lines = [
        "import json",
        "import sys",
        "from pathlib import Path",
        "import numpy as np",
        f"sys.path.insert(0, {str(_THIS_DIR)!r})",
        "from wp_b4_thin_sheet_chirx import _collect_decision_probs, compute_kl_entropy_fr_from_probs",
        f"rows = [json.loads(l) for l in Path({str(eval_jsonl_path)!r}).read_text(encoding='utf-8').splitlines() if l.strip()]",
        f"ref_p = Path({str(ref_cache)!r})",
        f"ckpt_dir = {ckpt_dir!r}",
        f"ref_model_id = {ref_model_id!r}",
        f"max_scenes = {int(max_scenes)}",
        "labels = None",
        "if ref_p.is_file():",
        "    z = np.load(ref_p, allow_pickle=False)",
        "    p_ref = z['probs']",
        "    if 'labels' in z.files:",
        "        labels = z['labels'].tolist()",
        "else:",
        "    p_ref, labels = _collect_decision_probs(ref_model_id, rows, max_scenes=max_scenes)",
        "    np.savez_compressed(ref_p, probs=p_ref.astype(np.float32), labels=np.array(labels))",
        "if ckpt_dir == ref_model_id and labels is not None:",
        "    p_cur = p_ref",
        "else:",
        "    p_cur, labels = _collect_decision_probs(ckpt_dir, rows, max_scenes=max_scenes)",
        "res = compute_kl_entropy_fr_from_probs(p_cur, p_ref, labels)",
        f"Path({str(out_json)!r}).write_text(json.dumps(res, indent=2), encoding='utf-8')",
    ]
    return "\n".join(lines) + "\n"


def audit_kl_entropy_fisher_rao_isolated(
    ckpt_dir: str,
    ref_model_id: str,
    eval_jsonl_path: Path,
    out_dir: Path,
    max_scenes: int = 60,
    env: Optional[Dict[str, str]] = None,
) -> dict:
    """Run KL + Token-Entropy + Output Fisher-Rao probe in an isolated subprocess (0.00 GiB parent VRAM)."""
    ref_cache = out_dir / f"_ref_probs_{ref_model_id.replace('/', '_')}.npz"
    out_json = out_dir / "_kl_entropy_fr_probe.json"
    code = _build_kl_fr_probe_code(
        ckpt_dir=ckpt_dir,
        ref_model_id=ref_model_id,
        eval_jsonl_path=eval_jsonl_path,
        ref_cache=ref_cache,
        out_json=out_json,
        max_scenes=max_scenes,
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
    return json.loads(out_json.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 5. Subprocess Runner with Watchdog & Disk-Safe Checkpoint Pruning
# ---------------------------------------------------------------------------

def _find_latest_checkpoint(run_dir: Path) -> Optional[Path]:
    ckpts = sorted([p for p in run_dir.glob("step-*") if p.is_dir()])
    return ckpts[-1] if ckpts else None


def _prune_old_checkpoints(run_dir: Path, keep_last: int = 1) -> int:
    ckpts = sorted([p for p in run_dir.glob("step-*") if p.is_dir()])
    removed = 0
    for old in ckpts[: max(0, len(ckpts) - keep_last)]:
        shutil.rmtree(old, ignore_errors=True)
        removed += 1
    return removed


def run_pocketrl_with_watchdog(
    cmd: List[str],
    env: Dict[str, str],
    monitor: EntropyFloorMonitor,
    stage_dir: Path,
    keep_last_ckpts: int = 1,
) -> Tuple[float, int, dict]:
    """Stream PocketRL training with live EntropyFloorMonitor collapse interception + VRAM polling."""
    peak_mib = {"value": 0.0}
    stop_poll = threading.Event()

    def _poll():
        while not stop_poll.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip().splitlines()
                peak_mib["value"] = max(peak_mib["value"], max(float(x) for x in out if x.strip()))
            except Exception:
                pass
            stop_poll.wait(1.0)

    t_poll = threading.Thread(target=_poll, daemon=True)
    t_poll.start()

    print(">>> Running:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        start_new_session=True,
    )
    with _ACTIVE_CHILD_LOCK:
        _ACTIVE_CHILD_PGRPS.add(proc.pid)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if monitor.observe_line(line):
                print(
                    f"[EntropyFloorMonitor] Early-stopping collapsed stage cleanly: {monitor.collapse_reason}",
                    flush=True,
                )
                _terminate_pgrp(proc.pid, grace_sec=8.0)
                break
        try:
            rc = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _terminate_pgrp(proc.pid, grace_sec=3.0)
            rc = proc.wait()
    finally:
        if proc.poll() is None:
            _terminate_pgrp(proc.pid, grace_sec=5.0)
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        with _ACTIVE_CHILD_LOCK:
            _ACTIVE_CHILD_PGRPS.discard(proc.pid)
        stop_poll.set()
        t_poll.join(timeout=2.0)

    pruned = _prune_old_checkpoints(stage_dir, keep_last=keep_last_ckpts)
    if pruned > 0:
        print(f"[DiskGuard] Pruned {pruned} older step-* checkpoint(s) in {stage_dir}", flush=True)
    return round(peak_mib["value"] / 1024.0, 2), rc, monitor.summary()


def _eval_model_heldout(
    label: str,
    model_or_ckpt: str,
    base_model: str,
    recipe_path: Path,
    eval_jsonl: Path,
    out_dir: Path,
    noop_rew: str,
    rollout_backend: str,
    gpus: int,
    eval_samples: int,
    seed: int,
    env_ev: Dict[str, str],
    run_kl_fr: bool = True,
) -> Tuple[dict, Optional[dict], float]:
    """Run strict unmodified Stage 3 v2 held-out eval (+ optional KL/Entropy/FR probe)."""
    from run_wp_b4_mf_rlvr import analyze_eval_v2_isolated, run_streamed

    eval_out = out_dir / f"{label}_eval.jsonl"
    eval_cmd = [
        "pocketrl", "eval", str(recipe_path),
        "--gpus", str(gpus),
    ]
    if Path(model_or_ckpt).is_dir():
        eval_cmd.extend(["--checkpoint", str(model_or_ckpt)])
    else:
        eval_cmd.extend(["--model", str(model_or_ckpt)])
    eval_cmd.extend([
        "--data", str(eval_jsonl),
        "--reward", noop_rew,
        "--backend", rollout_backend,
        "--samples", str(eval_samples),
        "--temperature", "1.0",
        "--seed", str(seed),
        "--output", str(eval_out),
    ])
    _, eval_sec, rc_ev = run_streamed(eval_cmd, env=env_ev)
    if rc_ev != 0:
        raise RuntimeError(f"Held-out eval '{label}' failed (rc={rc_ev})")
    summary, _ = analyze_eval_v2_isolated(eval_out, eval_jsonl, env_ev)
    kl_fr = (
        audit_kl_entropy_fisher_rao_isolated(
            model_or_ckpt, base_model, eval_jsonl, out_dir, max_scenes=60, env=env_ev
        )
        if run_kl_fr
        else None
    )
    return summary, kl_fr, round(eval_sec, 1)


def run_curriculum_training(
    model_size: str,
    work_dir: Path,
    out_dir: Path,
    ens4b_dir: Path,
    seed: int,
    stage_updates: Tuple[int, int, int],
    gpus: int,
    eval_samples: int,
    gmu: Union[str, float],
    stage_scale_caps: Optional[Tuple[float, float, float]] = None,
    stage_q_guides: Optional[Tuple[float, float, float]] = None,
    save_every_override: int = 0,
    resume_stage1_ckpt: str = "",
    enforce_eager: Optional[bool] = None,
    eval_base: bool = False,
    eval_each_stage: bool = False,
) -> dict:
    """Execute 3-stage Thin-Sheet curriculum + Entropy-Floor Watchdog on chirx or Colab A100/H100/G4."""
    base_model = os.environ.get("WP_B4_BASE_MODEL", "").strip() or (
        "Qwen/Qwen2.5-14B-Instruct" if model_size == "14b" else "Qwen/Qwen2.5-7B-Instruct"
    )
    train_jsonl = work_dir / "stage3_v2_train.jsonl"
    eval_jsonl = work_dir / "stage3_v2_eval.jsonl"
    if not train_jsonl.is_file() or not eval_jsonl.is_file():
        generate_v2(work_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    caps = probe_pocketrl_capabilities()
    if not caps["pocketrl_installed"]:
        raise RuntimeError("`pocketrl` CLI not found in PATH. Run on chirx/Colab with pocketrl[math,vllm] installed!")

    n_gpu_det, vram_gib = detect_gpu_vram_gib()
    resolved_gmu = resolve_safe_gmu(gmu, model_size=model_size, vram_gib=vram_gib)
    scale_caps = stage_scale_caps or tuple(CURRICULUM_STAGES[s].scale_cap_mm3 for s in (1, 2, 3))
    q_guides = stage_q_guides or tuple(CURRICULUM_STAGES[s].w_q_guide for s in (1, 2, 3))
    if enforce_eager is not None and not caps.get("supports_enforce_eager_yaml"):
        print(
            f"[PocketRL] Installed build manages vLLM enforce_eager internally "
            f"(requested enforce_eager={enforce_eager}; graceful fallback without unknown YAML key).",
            flush=True,
        )
    print(
        f"[WP-B4 Config] model={model_size} | detected_gpus={n_gpu_det} ({vram_gib:.1f} GiB) | "
        f"gmu={resolved_gmu:.2f} | stage_updates={stage_updates} | "
        f"scale_caps={scale_caps} | q_guides={q_guides} | save_every={save_every_override or 'auto'}",
        flush=True,
    )

    curr_manifest = build_curriculum_datasets(train_jsonl, out_dir / "curriculum_data", seed=seed)
    reward_spec = f"{Path(__file__).resolve()}:stage3_thin_sheet_curriculum_reward"
    noop_rew = f"{work_dir / 'stage3_rewards_v2.py'}:noop_eval_reward"
    rollout_backend = "native" if gpus > 1 else "auto"
    env_ev = os.environ.copy()
    env_ev["M2_ENS4B_DIR"] = str(ens4b_dir)

    current_model = base_model
    if resume_stage1_ckpt:
        resume_p = Path(resume_stage1_ckpt)
        if not resume_p.is_dir():
            raise FileNotFoundError(f"--resume-stage1-ckpt directory not found: {resume_p}")
        current_model = str(resume_p)
        print(f"[WP-B4 Resume] Initializing Stage 1 from checkpoint: {current_model}", flush=True)

    rep_p = out_dir / f"wp_b4_thin_sheet_{model_size}_report.json"
    base_eval_summary: Optional[dict] = None
    base_kl_fr: Optional[dict] = None
    stage_progression: List[dict] = []
    last_ckpt_recipe: Optional[Path] = None
    last_recipe_seen: Optional[Path] = None
    lr_scale = 1.0
    temp_offset = 0.0
    stage_logs: List[dict] = []
    t_all = time.monotonic()

    prev_term, prev_int = _install_termination_handlers()
    try:
        if eval_base:
            base_recipe = write_anticollapse_recipe(
                out_path=out_dir / f"recipe_base_{model_size}_eval.yaml",
                model_id_or_dir=base_model,
                data_jsonl=Path(curr_manifest[1]["path"]),
                output_dir=out_dir / f"base_{model_size}_eval_work",
                reward_spec=noop_rew,
                model_size=model_size,
                stage=1,
                updates=1,
                gpus=gpus,
                gpu_memory_utilization=resolved_gmu,
                pocketrl_caps=caps,
                save_every_override=save_every_override,
                enforce_eager=enforce_eager,
            )
            print(f"\n=== [Base Eval] Evaluating Base {base_model} on held-out Stage 3 v2 scenes ===", flush=True)
            base_eval_summary, base_kl_fr, base_eval_s = _eval_model_heldout(
                label=f"base_{model_size}_seed{seed}",
                model_or_ckpt=base_model,
                base_model=base_model,
                recipe_path=base_recipe,
                eval_jsonl=eval_jsonl,
                out_dir=out_dir,
                noop_rew=noop_rew,
                rollout_backend=rollout_backend,
                gpus=gpus,
                eval_samples=eval_samples,
                seed=seed,
                env_ev=env_ev,
                run_kl_fr=True,
            )
            stage_progression.append({
                "label": "base",
                "checkpoint": base_model,
                "eval_sec": base_eval_s,
                "macro_strict_pass": base_eval_summary["MACRO_AVG"]["strict_pass"],
                "thin_sheet_melt_ok": base_eval_summary["Thin-Sheet-MIG"]["melt_ok"],
                "thin_sheet_strict_pass": base_eval_summary["Thin-Sheet-MIG"]["strict_pass"],
                "nominal_mean_strict_pass": round(
                    sum(float(base_eval_summary[c]["strict_pass"]) for c in CATEGORIES_V2 if c != "Thin-Sheet-MIG") / 3.0,
                    4,
                ),
                "fr_thin_med_centroid_rad": base_kl_fr["fr_thin_med_centroid_rad"] if base_kl_fr else None,
                "entropy_mean_nats": base_kl_fr["entropy_mean_nats"] if base_kl_fr else None,
            })

        for stg_id, n_upd in zip((1, 2, 3), stage_updates, strict=True):
            if n_upd <= 0:
                continue
            stg_dir = out_dir / f"qwen{model_size}_curr_seed{seed}_stage{stg_id}"
            if stg_dir.exists():
                shutil.rmtree(stg_dir)
            stg_dir.mkdir(parents=True, exist_ok=True)

            cap_mm3 = float(scale_caps[stg_id - 1])
            q_w = float(q_guides[stg_id - 1])
            recipe_p = write_anticollapse_recipe(
                out_path=stg_dir / f"recipe_stage{stg_id}.yaml",
                model_id_or_dir=current_model,
                data_jsonl=Path(curr_manifest[stg_id]["path"]),
                output_dir=stg_dir,
                reward_spec=reward_spec,
                model_size=model_size,
                stage=stg_id,
                updates=n_upd,
                gpus=gpus,
                gpu_memory_utilization=resolved_gmu,
                pocketrl_caps=caps,
                lr_scale=lr_scale,
                temp_offset=temp_offset,
                save_every_override=save_every_override,
                enforce_eager=enforce_eager,
            )
            last_recipe_seen = recipe_p
            env = os.environ.copy()
            env["M2_ENS4B_DIR"] = str(ens4b_dir)
            env["WP_B4_CURRICULUM_STAGE"] = str(stg_id)
            env["WP_B4_SCALE_CAP_MM3"] = f"{cap_mm3:.4f}"
            env["WP_B4_W_Q_GUIDE"] = f"{q_w:.4f}"

            cmd = [
                "pocketrl", "train", str(recipe_p),
                "--gpus", str(gpus),
                "--method", "actgra",
                "--rollout-backend", rollout_backend,
                "--output", str(stg_dir),
            ]
            if caps["supports_seed_flag"]:
                cmd.extend(["--seed", str(seed + stg_id)])

            monitor = EntropyFloorMonitor(max_zero_std_frac=0.85, min_reward_std=0.015, patience_rounds=4)
            t_stg = time.monotonic()
            peak_vram, rc, mon_sum = run_pocketrl_with_watchdog(cmd, env, monitor, stg_dir, keep_last_ckpts=1)
            latest_ckpt = _find_latest_checkpoint(stg_dir)

            if mon_sum["collapse_triggered"]:
                # Cool LR & boost exploration temperature for subsequent stage!
                lr_scale *= 0.5
                temp_offset = min(0.25, temp_offset + 0.12)
            if latest_ckpt is not None:
                current_model = str(latest_ckpt)
                last_ckpt_recipe = recipe_p
            elif mon_sum["collapse_triggered"] and last_ckpt_recipe is not None:
                print(
                    f"[EntropyFloorMonitor] Stage {stg_id} stopped early before saving a checkpoint; "
                    f"preserving prior healthy checkpoint {current_model} and continuing with cooled LR.",
                    flush=True,
                )
            elif rc != 0:
                raise RuntimeError(f"WP-B4 {model_size} stage {stg_id} failed with rc={rc} and 0 checkpoints!")

            stg_entry: dict = {
                "stage": stg_id,
                "updates_target": n_upd,
                "scale_cap_mm3": cap_mm3,
                "w_q_guide": q_w,
                "elapsed_sec": round(time.monotonic() - t_stg, 1),
                "peak_vram_gib": peak_vram,
                "rc": rc,
                "checkpoint": current_model,
                "watchdog": mon_sum,
            }

            if eval_each_stage and stg_id < 3:
                print(f"\n=== [Stage {stg_id} Eval] Held-out eval on {current_model} ===", flush=True)
                stg_sum, stg_kl_fr, stg_ev_s = _eval_model_heldout(
                    label=f"stage{stg_id}_{model_size}_curr_seed{seed}",
                    model_or_ckpt=current_model,
                    base_model=base_model,
                    recipe_path=last_ckpt_recipe or recipe_p,
                    eval_jsonl=eval_jsonl,
                    out_dir=out_dir,
                    noop_rew=noop_rew,
                    rollout_backend=rollout_backend,
                    gpus=gpus,
                    eval_samples=eval_samples,
                    seed=seed,
                    env_ev=env_ev,
                    run_kl_fr=True,
                )
                stg_entry["eval_sec"] = stg_ev_s
                stg_entry["eval_summary"] = stg_sum
                stg_entry["kl_entropy_fisher_rao"] = stg_kl_fr
                stage_progression.append({
                    "label": f"stage{stg_id}",
                    "checkpoint": current_model,
                    "eval_sec": stg_ev_s,
                    "macro_strict_pass": stg_sum["MACRO_AVG"]["strict_pass"],
                    "thin_sheet_melt_ok": stg_sum["Thin-Sheet-MIG"]["melt_ok"],
                    "thin_sheet_strict_pass": stg_sum["Thin-Sheet-MIG"]["strict_pass"],
                    "nominal_mean_strict_pass": round(
                        sum(float(stg_sum[c]["strict_pass"]) for c in CATEGORIES_V2 if c != "Thin-Sheet-MIG") / 3.0,
                        4,
                    ),
                    "fr_thin_med_centroid_rad": stg_kl_fr["fr_thin_med_centroid_rad"] if stg_kl_fr else None,
                    "entropy_mean_nats": stg_kl_fr["entropy_mean_nats"] if stg_kl_fr else None,
                })

            stage_logs.append(stg_entry)
            # Progressive checkpoint of partial report after every completed stage
            rep_p.write_text(
                json.dumps(
                    {
                        "work_package": f"WP-B4_thin_sheet_curriculum_{model_size}_chirx",
                        "status": f"in_progress_after_stage{stg_id}",
                        "base_model": base_model,
                        "current_checkpoint": current_model,
                        "seed": seed,
                        "detected_gpu_vram_gib": vram_gib,
                        "resolved_gmu": resolved_gmu,
                        "stage_scale_caps": list(scale_caps),
                        "stage_q_guides": list(q_guides),
                        "base_eval_summary": base_eval_summary,
                        "base_kl_entropy_fisher_rao": base_kl_fr,
                        "stage_progression": stage_progression,
                        "stages": stage_logs,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        # Final strict evaluation using unmodified Stage 3 v2 verifier + KL/Entropy/FR probe!
        eval_recipe = last_ckpt_recipe or last_recipe_seen
        if eval_recipe is None:
            raise RuntimeError(f"No stages ran for WP-B4 {model_size}!")
        post_summary, kl_ent_fr, eval_sec = _eval_model_heldout(
            label=f"post_{model_size}_curr_seed{seed}",
            model_or_ckpt=current_model,
            base_model=base_model,
            recipe_path=eval_recipe,
            eval_jsonl=eval_jsonl,
            out_dir=out_dir,
            noop_rew=noop_rew,
            rollout_backend=rollout_backend,
            gpus=gpus,
            eval_samples=eval_samples,
            seed=seed,
            env_ev=env_ev,
            run_kl_fr=True,
        )
        assert kl_ent_fr is not None
        final_stg_label = f"stage{stage_logs[-1]['stage']}" if stage_logs else "final"
        stage_progression.append({
            "label": final_stg_label,
            "checkpoint": current_model,
            "eval_sec": eval_sec,
            "macro_strict_pass": post_summary["MACRO_AVG"]["strict_pass"],
            "thin_sheet_melt_ok": post_summary["Thin-Sheet-MIG"]["melt_ok"],
            "thin_sheet_strict_pass": post_summary["Thin-Sheet-MIG"]["strict_pass"],
            "nominal_mean_strict_pass": round(
                sum(float(post_summary[c]["strict_pass"]) for c in CATEGORIES_V2 if c != "Thin-Sheet-MIG") / 3.0,
                4,
            ),
            "fr_thin_med_centroid_rad": kl_ent_fr["fr_thin_med_centroid_rad"],
            "entropy_mean_nats": kl_ent_fr["entropy_mean_nats"],
        })
    finally:
        _cleanup_all_child_pgrps(grace_sec=5.0)
        _restore_termination_handlers(prev_term, prev_int)

    thin_melt_ok = float(post_summary["Thin-Sheet-MIG"]["melt_ok"])
    thin_pass = float(post_summary["Thin-Sheet-MIG"]["strict_pass"])
    macro_pass = float(post_summary["MACRO_AVG"]["strict_pass"])
    min_cat_pass = min(float(post_summary[c]["strict_pass"]) for c in CATEGORIES_V2)
    gates = {
        "macro_all4_ok_ge_0.75": bool(macro_pass >= 0.75),
        "every_cat_ge_0.60": bool(min_cat_pass >= 0.60),
        "thin_sheet_melt_ok_ge_0.60": bool(thin_melt_ok >= 0.60),
        "zero_teleport_le_0.005": bool(float(post_summary["MACRO_AVG"]["teleport_rate"]) <= 0.005),
        "dvs_perfect_ge_0.85": bool(float(post_summary["MACRO_AVG"]["dvs_perfect"]) >= 0.85),
        "fr_thin_med_ge_0.35": bool(kl_ent_fr["fr_thin_med_centroid_rad"] >= 0.35),
        "entropy_floor_ge_0.15": bool(kl_ent_fr["entropy_floor_ok_ge_0_15"]),
    }
    gates["all_gates_passed"] = all(gates.values())

    report = {
        "work_package": f"WP-B4_thin_sheet_curriculum_{model_size}_chirx",
        "status": "complete",
        "base_model": base_model,
        "final_checkpoint": current_model,
        "seed": seed,
        "detected_gpu_vram_gib": vram_gib,
        "resolved_gmu": resolved_gmu,
        "stage_scale_caps": list(scale_caps),
        "stage_q_guides": list(q_guides),
        "save_every_override": save_every_override,
        "enforce_eager_requested": enforce_eager,
        "pocketrl_capabilities": caps,
        "curriculum_datasets": curr_manifest,
        "base_eval_summary": base_eval_summary,
        "base_kl_entropy_fisher_rao": base_kl_fr,
        "stage_progression": stage_progression,
        "stages": stage_logs,
        "eval_sec": round(eval_sec, 1),
        "total_wall_sec": round(time.monotonic() - t_all, 1),
        "post_summary": post_summary,
        "kl_entropy_fisher_rao": kl_ent_fr,
        "gates": gates,
    }
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n[WP-B4 {model_size} COMPLETE] Macro={macro_pass*100:.1f}% | Thin={thin_pass*100:.1f}% "
        f"(melt_ok={thin_melt_ok*100:.1f}%) | FR={kl_ent_fr['fr_thin_med_centroid_rad']:.4f} rad | "
        f"H={kl_ent_fr['entropy_mean_nats']:.3f} nats -> {rep_p}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# 6. Local 0-CU Smoke Test (Verifies Physics Separation, Curriculum, Watchdog, KL/FR)
# ---------------------------------------------------------------------------

def _plan_with_params(scene: dict, i1s: float, i1: float, i2s: float, i2: float, v: float, dwell: float) -> str:
    plan = build_stage3_v2_reference(scene)
    plan["interpass_dwell_s"] = dwell
    for seg in plan["segments"]:
        if seg["name"] == "weld_front":
            seg["I_start_A"], seg["I_steady_A"], seg["v_mm_s"] = i1s, i1, v
        elif seg["name"] == "weld_back":
            seg["I_start_A"], seg["I_steady_A"], seg["v_mm_s"] = i2s, i2, v
    return "```json\n" + json.dumps(plan) + "\n```"


def run_smoke_test(work_dir: Path, out_dir: Path) -> dict:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl = work_dir / "stage3_v2_train.jsonl"
    eval_jsonl = work_dir / "stage3_v2_eval.jsonl"
    if not train_jsonl.is_file() or not eval_jsonl.is_file():
        generate_v2(work_dir)

    # 1) Verify curriculum dataset stratification (50% -> 37.5% -> 25% Thin-Sheet-MIG)
    curr_manifest = build_curriculum_datasets(train_jsonl, out_dir / "curriculum_data", seed=42, blocks_per_stage=6)
    assert abs(curr_manifest[1]["thin_sheet_frac"] - 0.50) < 1e-6, curr_manifest[1]
    assert abs(curr_manifest[2]["thin_sheet_frac"] - 0.375) < 1e-6, curr_manifest[2]
    assert abs(curr_manifest[3]["thin_sheet_frac"] - 0.25) < 1e-6, curr_manifest[3]

    # 2) Verify exact 3D Goldak PDE reward separation on Thin-Sheet ref vs hot_thin vs med_like collapse
    eval_rows = [json.loads(ln) for ln in eval_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_cat_row = {}
    for r in eval_rows:
        if r["dataset"] not in by_cat_row:
            by_cat_row[r["dataset"]] = r
    sc_thin = json.loads(by_cat_row["Thin-Sheet-MIG"]["scene_json"])
    sc_med = json.loads(by_cat_row["Medium-Steel-MAG-a5"]["scene_json"])
    sc_str = json.loads(by_cat_row["Structural-MAG-a7"]["scene_json"])
    sc_hnd = json.loads(by_cat_row["Hindernis-Thermik"]["scene_json"])

    # Build 6 completions: Thin(ref), Thin(hot_thin melt>3200), Thin(med_like collapse), Med(ref), Struct(ref), Hind(ref)
    cases = [
        ("thin_ref", by_cat_row["Thin-Sheet-MIG"]["scene_json"], _plan_with_params(sc_thin, 196, 170, 170, 148, 7.5, 5.0)),
        ("thin_hot_overshoot", by_cat_row["Thin-Sheet-MIG"]["scene_json"], _plan_with_params(sc_thin, 190, 165, 165, 142, 6.5, 4.0)),
        ("thin_med_template_collapse", by_cat_row["Thin-Sheet-MIG"]["scene_json"], _plan_with_params(sc_thin, 220, 185, 190, 160, 6.0, 4.0)),
        ("medium_ref", by_cat_row["Medium-Steel-MAG-a5"]["scene_json"], "```json\n" + json.dumps(build_stage3_v2_reference(sc_med)) + "\n```"),
        ("structural_ref", by_cat_row["Structural-MAG-a7"]["scene_json"], "```json\n" + json.dumps(build_stage3_v2_reference(sc_str)) + "\n```"),
        ("hindernis_ref", by_cat_row["Hindernis-Thermik"]["scene_json"], "```json\n" + json.dumps(build_stage3_v2_reference(sc_hnd)) + "\n```"),
    ]
    comps = [c[2] for c in cases]
    sjs = [c[1] for c in cases]

    v2_res = evaluate_batch_mf_v2(comps, sjs, backend="torch")
    stage_comparisons = {}
    for stg in (1, 2, 3):
        cur_res = evaluate_batch_thin_sheet_curriculum(comps, sjs, stage=stg, backend="torch")
        rows_out = {}
        for (name, _, _), (r_v2, sp_v2, d_v2), (r_c, sp_c, d_c) in zip(cases, v2_res, cur_res, strict=True):
            assert sp_v2 == sp_c, f"Strict pass mismatch on {name}: v2={sp_v2} vs curr={sp_c}"
            rows_out[name] = {
                "strict_pass": sp_c,
                "melt_ok": bool(d_c["melt_ok"]),
                "melt_max_mm3": round(max(float(d_c["melt_front_mm3"]), float(d_c["melt_back_mm3"])), 1),
                "v2_reward": round(r_v2, 4),
                "curr_reward": round(r_c, 4),
                "melt_cap_mult": d_c["melt_cap_mult"],
                "template_collapse_flag": d_c["template_collapse_flag"],
            }
        # Assert Thin-Sheet ref strictly passes while hot_thin & med_like fail melt_ok with huge curriculum margin!
        assert rows_out["thin_ref"]["strict_pass"] and rows_out["thin_ref"]["melt_ok"]
        assert not rows_out["thin_hot_overshoot"]["melt_ok"]
        assert not rows_out["thin_med_template_collapse"]["melt_ok"]
        assert rows_out["thin_med_template_collapse"]["template_collapse_flag"] is True
        margin_hot = rows_out["thin_ref"]["curr_reward"] - rows_out["thin_hot_overshoot"]["curr_reward"]
        margin_med = rows_out["thin_ref"]["curr_reward"] - rows_out["thin_med_template_collapse"]["curr_reward"]
        assert margin_hot >= 0.30, f"Stage {stg} hot overshoot margin too small: {margin_hot:.4f}"
        assert margin_med >= 0.55, f"Stage {stg} med collapse margin too small: {margin_med:.4f}"
        assert rows_out["medium_ref"]["strict_pass"] and rows_out["structural_ref"]["strict_pass"] and rows_out["hindernis_ref"]["strict_pass"]
        stage_comparisons[f"stage{stg}"] = {
            "margin_ref_vs_hot_overshoot": round(margin_hot, 4),
            "margin_ref_vs_med_collapse": round(margin_med, 4),
            "cases": rows_out,
        }

    # 3) Verify anti-collapse recipe generation for 7B & 14B
    caps = probe_pocketrl_capabilities()
    r7 = write_anticollapse_recipe(
        out_dir / "recipes/smoke_7b_stage1.yaml",
        "Qwen/Qwen2.5-7B-Instruct", Path(curr_manifest[1]["path"]), out_dir / "q7",
        f"{Path(__file__).resolve()}:stage3_thin_sheet_curriculum_reward",
        "7b", 1, 20, 1, 0.52, caps,
    )
    r14 = write_anticollapse_recipe(
        out_dir / "recipes/smoke_14b_stage1.yaml",
        "Qwen/Qwen2.5-14B-Instruct", Path(curr_manifest[1]["path"]), out_dir / "q14",
        f"{Path(__file__).resolve()}:stage3_thin_sheet_curriculum_reward",
        "14b", 1, 20, 2, 0.56, caps,
    )
    assert r7.is_file() and r14.is_file()

    # 4) Verify EntropyFloorMonitor watchdog catches 14B-style zero-std collapse in exactly 4 rounds
    mon = EntropyFloorMonitor(max_zero_std_frac=0.85, min_reward_std=0.015, patience_rounds=4)
    sample_stream = [
        json.dumps({"step": 1, "round": 1, "updated": True, "reward": 0.42, "reward_std": 0.18, "frac_reward_zero_std": 0.0}),
        json.dumps({"step": 2, "round": 2, "updated": True, "reward": 0.71, "reward_std": 0.12, "frac_reward_zero_std": 0.25}),
        json.dumps({"step": 3, "round": 3, "updated": False, "reward": 0.76, "reward_std": 0.15, "frac_reward_zero_std": 1.0}),
        json.dumps({"step": 3, "round": 4, "updated": False, "reward": 0.76, "reward_std": 0.15, "frac_reward_zero_std": 1.0}),
        json.dumps({"step": 3, "round": 5, "updated": False, "reward": 0.75, "reward_std": 0.14, "frac_reward_zero_std": 1.0}),
        json.dumps({"step": 3, "round": 6, "updated": False, "reward": 0.75, "reward_std": 0.14, "frac_reward_zero_std": 1.0}),
    ]
    triggers = [mon.observe_line(ln) for ln in sample_stream]
    assert triggers == [False, False, False, False, False, True], f"Unexpected watchdog triggers: {triggers}"

    # 5) Verify KL + Token-Entropy + Output Fisher-Rao math (healthy separation vs collapsed template)
    labels = ["thin_sheet"] * 4 + ["medium_steel"] * 4
    p_ref = np.array([[0.60, 0.25, 0.15]] * 4 + [[0.20, 0.65, 0.15]] * 4)
    p_healthy = np.array([[0.70, 0.18, 0.12]] * 4 + [[0.12, 0.73, 0.15]] * 4)
    p_collapsed = np.array([[0.999, 0.0005, 0.0005]] * 8)
    probe_healthy = compute_kl_entropy_fr_from_probs(p_healthy, p_ref, labels)
    probe_collapsed = compute_kl_entropy_fr_from_probs(p_collapsed, p_ref, labels)
    assert probe_healthy["entropy_floor_ok_ge_0_15"] and probe_healthy["fr_gate_ge_0_35"]
    assert (not probe_collapsed["entropy_floor_ok_ge_0_15"]) and (not probe_collapsed["fr_gate_ge_0_35"])

    # 6) Regression test for pocketrl/rewards.py:33-35 dynamic loader (exec_module WITHOUT sys.modules entry!)
    # Under Python 3.10, `from __future__ import annotations` + `@dataclass` crashed with:
    # `dataclasses.py:711 AttributeError: 'NoneType' object has no attribute '__dict__'`.
    dyn_name = "pocketrl_custom_reward"
    sys.modules.pop(dyn_name, None)
    dyn_spec = importlib.util.spec_from_file_location(dyn_name, Path(__file__).resolve())
    assert dyn_spec is not None and dyn_spec.loader is not None
    dyn_mod = importlib.util.module_from_spec(dyn_spec)
    assert dyn_name not in sys.modules
    dyn_spec.loader.exec_module(dyn_mod)
    dyn_fn = getattr(dyn_mod, "stage3_thin_sheet_curriculum_reward")
    assert callable(dyn_fn), "Dynamically loaded reward must be callable"

    # 7) Verify tightened Colab overrides (520,340,260 / 0.05,0.02,0.0), auto-GMU (40GB vs 80GB), save_every, & pgrp cleanup
    assert abs(resolve_safe_gmu("auto", "7b", vram_gib=39.6) - 0.48) < 1e-6
    assert abs(resolve_safe_gmu("auto", "7b", vram_gib=47.4) - 0.52) < 1e-6
    assert abs(resolve_safe_gmu("auto", "7b", vram_gib=79.2) - 0.58) < 1e-6
    assert abs(resolve_safe_gmu("0.51", "7b", vram_gib=79.2) - 0.51) < 1e-6

    old_stg, old_cap, old_q = (
        os.environ.get("WP_B4_CURRICULUM_STAGE"),
        os.environ.get("WP_B4_SCALE_CAP_MM3"),
        os.environ.get("WP_B4_W_Q_GUIDE"),
    )
    try:
        os.environ["WP_B4_CURRICULUM_STAGE"] = "1"
        os.environ["WP_B4_SCALE_CAP_MM3"] = "520"
        os.environ["WP_B4_W_Q_GUIDE"] = "0.05"
        cfg_tight = _resolve_stage(None, call_count=1, allow_env_overrides=True)
        assert cfg_tight.stage == 1 and abs(cfg_tight.scale_cap_mm3 - 520.0) < 1e-6 and abs(cfg_tight.w_q_guide - 0.05) < 1e-6
        tight_res = evaluate_batch_thin_sheet_curriculum(comps[:2], sjs[:2], stage=cfg_tight, backend="torch")
        tight_margin = round(tight_res[0][0] - tight_res[1][0], 4)
        assert tight_margin > stage_comparisons["stage1"]["margin_ref_vs_hot_overshoot"], (
            f"Tightened cap=520 should beat default cap=750 margin: {tight_margin} vs {stage_comparisons['stage1']['margin_ref_vs_hot_overshoot']}"
        )
    finally:
        for k, v in (("WP_B4_CURRICULUM_STAGE", old_stg), ("WP_B4_SCALE_CAP_MM3", old_cap), ("WP_B4_W_Q_GUIDE", old_q)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    r7_tight = write_anticollapse_recipe(
        out_dir / "recipes/smoke_7b_tight_save4.yaml",
        "Qwen/Qwen2.5-7B-Instruct", Path(curr_manifest[1]["path"]), out_dir / "q7_tight",
        f"{Path(__file__).resolve()}:stage3_thin_sheet_curriculum_reward",
        "7b", 1, 8, 1, resolve_safe_gmu("auto", "7b", vram_gib=79.2), caps,
        save_every_override=4, enforce_eager=False,
    )
    r7_txt = r7_tight.read_text(encoding="utf-8")
    assert "save_every: 4\n" in r7_txt and "gpu_memory_utilization: 0.58\n" in r7_txt

    # Verify detached child process-group cleanup (`os.killpg`) kills start_new_session child cleanly
    dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    with _ACTIVE_CHILD_LOCK:
        _ACTIVE_CHILD_PGRPS.add(dummy.pid)
    _cleanup_all_child_pgrps(grace_sec=2.0)
    assert dummy.wait(timeout=5) != 0

    # 8) Compile-check multi-line isolated KL/Entropy/FR probe code (prevents `;`-joined compound SyntaxError!)
    for probe_ckpt in ("Qwen/Qwen2.5-7B-Instruct", str(out_dir / "q7_tight/step-000004")):
        probe_src = _build_kl_fr_probe_code(
            ckpt_dir=probe_ckpt,
            ref_model_id="Qwen/Qwen2.5-7B-Instruct",
            eval_jsonl_path=eval_jsonl,
            ref_cache=out_dir / "_smoke_ref_probs.npz",
            out_json=out_dir / "_smoke_kl_fr.json",
            max_scenes=60,
        )
        compile(probe_src, "<kl_fr_probe>", "exec")

    report = {
        "status": "SMOKE_OK",
        "wall_sec": round(time.monotonic() - t0, 2),
        "pocketrl_dynamic_loader_ok": True,
        "pgrp_signal_cleanup_ok": True,
        "kl_fr_probe_compile_ok": True,
        "tight_stage1_margin_hot": tight_margin,
        "auto_gmu_table": {"40gb": 0.48, "48gb": 0.52, "80gb": 0.58},
        "pocketrl_capabilities": caps,
        "curriculum_manifest": curr_manifest,
        "physics_reward_separation": stage_comparisons,
        "watchdog_test": mon.summary(),
        "probe_healthy": probe_healthy,
        "probe_collapsed": probe_collapsed,
        "recipes_generated": [str(r7), str(r14)],
    }
    rep_p = out_dir / "wp_b4_thin_sheet_smoke_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SMOKE_OK WP-B4 Thin-Sheet chirx:", json.dumps({
        "stage1_margin_hot": stage_comparisons["stage1"]["margin_ref_vs_hot_overshoot"],
        "stage3_margin_hot": stage_comparisons["stage3"]["margin_ref_vs_hot_overshoot"],
        "stage3_margin_med_collapse": stage_comparisons["stage3"]["margin_ref_vs_med_collapse"],
        "watchdog_triggered": mon.collapse_triggered,
        "healthy_fr_rad": probe_healthy["fr_thin_med_centroid_rad"],
        "collapsed_fr_rad": probe_collapsed["fr_thin_med_centroid_rad"],
        "wall_sec": report["wall_sec"],
        "report": str(rep_p),
    }), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description="WP-B4 chirx/Colab: Thin-Sheet Curriculum Reward + 14B Entropy-Floor Harness")
    p.add_argument("--work-dir", type=Path, default=_THIS_DIR)
    p.add_argument("--out-dir", type=Path, default=Path.home() / "runs/track_b_m2/wp_b4_thin_sheet_chirx")
    p.add_argument("--ens4b-dir", type=Path, default=Path.home() / "runs/track_b_m2/wp_b2_4b_ens")
    p.add_argument("--mode", choices=["prepare-only", "train-7b", "train-14b"], default="prepare-only")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stage-updates", type=str, default="18,16,12", help="Comma-separated updates for stages 1,2,3")
    p.add_argument("--stage-scale-caps", type=str, default="", help="Optional comma-separated thin-sheet melt barrier scales mm^3 (e.g. 520,340,260)")
    p.add_argument("--stage-q-guides", type=str, default="", help="Optional comma-separated Q_lin guide weights (e.g. 0.05,0.02,0.0)")
    p.add_argument("--save-every", type=int, default=0, help="Override checkpoint save_every (0=auto max(8, updates//2))")
    p.add_argument("--resume-stage1-ckpt", type=str, default="", help="Optional checkpoint dir to initialize Stage 1 from")
    p.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Request vLLM enforce_eager (written to YAML only if supported by installed PocketRL; graceful fallback)",
    )
    p.add_argument("--gpus", type=int, default=1, help="GPUs to use (1 for 7B on A100/RTX 6000 Ada, 2 for 14B)")
    p.add_argument("--gmu", type=str, default="0.52", help="vLLM gpu_memory_utilization float or 'auto' (0.48@40GB / 0.52@48GB / 0.58@80GB)")
    p.add_argument("--eval-samples", type=int, default=4)
    p.add_argument("--eval-base", action="store_true", help="Run full held-out Stage 3 v2 eval on Base model before Stage 1")
    p.add_argument("--eval-each-stage", action="store_true", help="Run full held-out Stage 3 v2 eval after Stages 1, 2, and 3")
    p.add_argument("--smoke", action="store_true", help="Fast 0-CU local CPU/MPS end-to-end smoke test")
    args = p.parse_args()

    if args.smoke:
        run_smoke_test(args.work_dir, args.out_dir)
        return

    stage_upd = tuple(int(x.strip()) for x in args.stage_updates.split(",") if x.strip())
    if len(stage_upd) != 3:
        raise ValueError(f"--stage-updates must have 3 comma-separated ints, got: {args.stage_updates}")
    scale_caps = _parse_float_triple(args.stage_scale_caps, "--stage-scale-caps") if args.stage_scale_caps.strip() else None
    q_guides = _parse_float_triple(args.stage_q_guides, "--stage-q-guides") if args.stage_q_guides.strip() else None

    if args.mode == "prepare-only":
        train_jsonl = args.work_dir / "stage3_v2_train.jsonl"
        if not train_jsonl.is_file():
            generate_v2(args.work_dir)
        caps = probe_pocketrl_capabilities()
        manifest = build_curriculum_datasets(train_jsonl, args.out_dir / "curriculum_data", seed=args.seed)
        reward_spec = f"{Path(__file__).resolve()}:stage3_thin_sheet_curriculum_reward"
        for size, gpus_m, gmu_m in (("7b", 1, resolve_safe_gmu(args.gmu, "7b")), ("14b", 2, resolve_safe_gmu(args.gmu, "14b"))):
            model_id = "Qwen/Qwen2.5-14B-Instruct" if size == "14b" else "Qwen/Qwen2.5-7B-Instruct"
            for stg_id, n_u in zip((1, 2, 3), stage_upd, strict=True):
                write_anticollapse_recipe(
                    args.out_dir / f"recipes/welding_warp_{size}_curr_stage{stg_id}.yaml",
                    model_id, Path(manifest[stg_id]["path"]), args.out_dir / f"qwen{size}_stage{stg_id}",
                    reward_spec, size, stg_id, n_u, gpus_m, gmu_m, caps,
                    save_every_override=args.save_every, enforce_eager=args.enforce_eager,
                )
        print(f"Prepared 3 curriculum JSONLs & 6 recipes in {args.out_dir}", flush=True)
        return

    model_size = "14b" if args.mode == "train-14b" else "7b"
    run_curriculum_training(
        model_size=model_size,
        work_dir=args.work_dir,
        out_dir=args.out_dir,
        ens4b_dir=args.ens4b_dir,
        seed=args.seed,
        stage_updates=stage_upd,
        gpus=args.gpus,
        eval_samples=args.eval_samples,
        gmu=args.gmu,
        stage_scale_caps=scale_caps,
        stage_q_guides=q_guides,
        save_every_override=args.save_every,
        resume_stage1_ckpt=args.resume_stage1_ckpt,
        enforce_eager=args.enforce_eager,
        eval_base=args.eval_base,
        eval_each_stage=args.eval_each_stage,
    )


if __name__ == "__main__":
    main()

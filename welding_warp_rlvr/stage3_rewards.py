"""Stage 3 PocketRL Verifier: 3D SDF Anti-Teleport Kinematics + Live Batched 3D Warp Goldak PDE.

Combines:
1. Fast-Fail 3D KUKA KR 210 Geometry/Collision/Anti-Teleport Gate (catches teleports, steel web/clamp
   collisions, arc-ON transfers, missing seams, wrong +/-45 deg tilt angles in <1 ms)
2. Batched nvidia-warp 3D Goldak Heat Solver (runs all geometrically valid rollouts in a batch in
   parallel on GPU, scoring peak_T_K, melt volume, HAZ/Melt ratio, front/back thermal symmetry, and
   longitudinal 6-station fusion uniformity).
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from warp_heat_solver import VARIANT_PHYSICS, WeldSchedule, simulate_batch

KUKA_R_MIN_MM = 600.0
KUKA_R_MAX_MM = 2700.0
KUKA_Z_MAX_MM = 2600.0
NOZZLE_RADIUS_MM = 8.0
MAX_TRANSFER_SPEED_MM_S = 300.0

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_plan(completion: str) -> dict | None:
    candidates = _JSON_BLOCK_RE.findall(completion)
    if not candidates:
        idx = completion.find("{")
        ridx = completion.rfind("}")
        if idx != -1 and ridx > idx:
            candidates = [completion[idx : ridx + 1]]
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("segments"), list) and len(obj["segments"]) >= 2:
            return obj
    return None


def _valid_vec3(v) -> tuple[float, float, float] | None:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        return None
    try:
        out = (float(v[0]), float(v[1]), float(v[2]))
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(x) for x in out) else None


def _dist3(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _point_in_aabb(p, box, margin=0.0) -> bool:
    return (
        box[0] - margin <= p[0] <= box[1] + margin
        and box[2] - margin <= p[1] <= box[3] + margin
        and box[4] - margin <= p[2] <= box[5] + margin
    )


def _sample_segment(p0, p1, step_mm=2.0):
    length = _dist3(p0, p1)
    n = max(2, int(math.ceil(length / step_mm)) + 1)
    return [
        (
            p0[0] + (p1[0] - p0[0]) * i / (n - 1),
            p0[1] + (p1[1] - p0[1]) * i / (n - 1),
            p0[2] + (p1[2] - p0[2]) * i / (n - 1),
        )
        for i in range(n)
    ]


def check_geometry_gate(completion: str, scene: dict) -> tuple[float, bool, WeldSchedule | None, dict]:
    """Fast-fail 3D kinematics, collision, anti-teleport, and seam-tracking gate.

    Returns (geom_reward in [0, 0.35], geom_ok, optional WeldSchedule for Warp PDE, diag).
    """
    plan = extract_plan(completion)
    if plan is None:
        return 0.0, False, None, {"reason": "invalid_json"}

    raw_segs = plan["segments"]
    if len(raw_segs) > 20:
        return 0.02, False, None, {"reason": "too_many_segments"}

    segs = []
    for s in raw_segs:
        if not isinstance(s, dict):
            return 0.02, False, None, {"reason": "bad_segment"}
        p0 = _valid_vec3(s.get("p0"))
        p1 = _valid_vec3(s.get("p1"))
        mode = str(s.get("mode", "")).strip().lower()
        arc = s.get("arc")
        if p0 is None or p1 is None or mode not in ("ik_transfer", "seam_weld") or not isinstance(arc, bool):
            return 0.02, False, None, {"reason": "bad_segment_fields"}
        try:
            tilt_deg = float(s.get("tilt_deg", 0.0))
            i_steady = float(s.get("I_steady_A", s.get("I_A", 0.0)))
            i_start = float(s.get("I_start_A", i_steady))
            ramp_s = float(s.get("ramp_s", 0.0))
            v_mm_s = float(s.get("v_mm_s", 0.0))
        except (TypeError, ValueError):
            return 0.02, False, None, {"reason": "non_numeric_params"}
        if not all(math.isfinite(x) for x in (tilt_deg, i_steady, i_start, ramp_s, v_mm_s)):
            return 0.02, False, None, {"reason": "nan_params"}
        segs.append({
            "mode": mode, "arc": arc, "p0": p0, "p1": p1,
            "tilt_deg": tilt_deg, "I_start_A": i_start, "I_steady_A": i_steady,
            "ramp_s": max(0.0, min(10.0, ramp_s)), "v_mm_s": v_mm_s,
        })

    try:
        dwell_s = float(plan.get("interpass_dwell_s", 0.0))
        if not math.isfinite(dwell_s):
            dwell_s = 0.0
    except (TypeError, ValueError):
        dwell_s = 0.0

    xw, yw, z_table = float(scene["x_work"]), float(scene["y_work"]), float(scene["z_table"])
    t = float(scene["t_mm"])
    lx, h_web = float(scene["plate_length_mm"]), float(scene["web_height_mm"])
    xs0, xs1 = float(scene["seam_x_start"]), float(scene["seam_x_end"])
    z_top = z_table + t
    y_front, y_back = yw + t / 2.0, yw - t / 2.0
    clearance = float(scene["clearance_mm"])
    clamps = scene.get("clamps", [])
    web_box = [xw - lx / 2.0, xw + lx / 2.0, yw - t / 2.0, yw + t / 2.0, z_top, z_top + h_web]

    # Continuity + implicit gap collision check (blocks steel-wall teleports!)
    gaps = [_dist3(segs[i]["p1"], segs[i + 1]["p0"]) for i in range(len(segs) - 1)]
    max_gap = max(gaps) if gaps else 0.0

    collision_pts = 0
    arc_transfer_violations = 0
    clearance_viol = 0.0
    crosses_web = False
    workspace_viol = 0
    transfer_speed_viol = 0

    for i in range(len(segs) - 1):
        if gaps[i] > 2.0:
            gp0, gp1 = segs[i]["p1"], segs[i + 1]["p0"]
            g_cross = ((gp0[1] - yw) * (gp1[1] - yw)) < 0.0
            for p in _sample_segment(gp0, gp1, step_mm=1.0):
                in_web_x = (web_box[0] - 2.0 <= p[0] <= web_box[1] + 2.0)
                if p[2] < z_top - 1.0:
                    collision_pts += 1
                if in_web_x and (web_box[2] + 0.1 < p[1] < web_box[3] - 0.1) and (z_top - 0.5 <= p[2] <= web_box[5] + 2.0):
                    collision_pts += 1
                if g_cross and in_web_x and abs(p[1] - yw) <= t / 2.0 + 2.0 and p[2] <= web_box[5] + 2.0:
                    collision_pts += 1
                for cb in clamps:
                    if _point_in_aabb(p, cb, margin=NOZZLE_RADIUS_MM):
                        collision_pts += 1

    for seg in segs:
        pts = _sample_segment(seg["p0"], seg["p1"], step_mm=2.0)
        for p in pts:
            r_xy = math.hypot(p[0], p[1])
            if not (KUKA_R_MIN_MM <= r_xy <= KUKA_R_MAX_MM and z_table - 10.0 <= p[2] <= KUKA_Z_MAX_MM):
                workspace_viol += 1

        if seg["mode"] == "ik_transfer":
            if seg["arc"] or abs(seg["I_steady_A"]) > 1e-3 or abs(seg["I_start_A"]) > 1e-3:
                arc_transfer_violations += 1
            if not (10.0 <= seg["v_mm_s"] <= MAX_TRANSFER_SPEED_MM_S):
                transfer_speed_viol += 1
            seg_cross = ((seg["p0"][1] - yw) * (seg["p1"][1] - yw)) < 0.0
            if seg_cross:
                crosses_web = True
            for p in pts:
                if p[2] < z_top - 1.0:
                    collision_pts += 1
                in_web_x = (web_box[0] - 2.0 <= p[0] <= web_box[1] + 2.0)
                if in_web_x and (web_box[2] + 0.2 < p[1] < web_box[3] - 0.2) and (z_top + 0.5 <= p[2] <= web_box[5] + 2.0):
                    collision_pts += 1
                if seg_cross and in_web_x and abs(p[1] - yw) <= t / 2.0 + 2.0 and p[2] <= web_box[5] + 2.0:
                    collision_pts += 1
                for cb in clamps:
                    if _point_in_aabb(p, cb, margin=NOZZLE_RADIUS_MM):
                        collision_pts += 1
                if seg_cross and in_web_x and abs(p[1] - yw) <= t / 2.0 + 5.0:
                    req_z = z_top + h_web + clearance
                    for cb in clamps:
                        req_z = max(req_z, cb[5] + clearance)
                    if p[2] < req_z:
                        clearance_viol = max(clearance_viol, req_z - p[2])

    # Match front & back weld seams
    weld_segs = [s for s in segs if s["mode"] == "seam_weld" and s["arc"]]
    fa, fb = (xs0, y_front, z_top), (xs1, y_front, z_top)
    ba, bb = (xs0, y_back, z_top), (xs1, y_back, z_top)

    def match(ws, ta, tb):
        df = max(_dist3(ws["p0"], ta), _dist3(ws["p1"], tb))
        dr = max(_dist3(ws["p0"], tb), _dist3(ws["p1"], ta))
        return (df, +1.0) if df <= dr else (dr, -1.0)

    best_f, best_b = None, None
    for idx, ws in enumerate(weld_segs):
        df, dir_f = match(ws, fa, fb)
        db, dir_b = match(ws, ba, bb)
        if df <= db:
            if best_f is None or df < best_f[0]:
                best_f = (df, dir_f, idx, ws)
        else:
            if best_b is None or db < best_b[0]:
                best_b = (db, dir_b, idx, ws)

    front_err = best_f[0] if best_f else 999.0
    back_err = best_b[0] if best_b else 999.0
    front_ok = front_err <= 2.5
    back_ok = back_err <= 2.5
    tilt_ok = bool(
        best_f and best_b
        and abs(best_f[3]["tilt_deg"] - 45.0) <= 5.0
        and abs(best_b[3]["tilt_deg"] + 45.0) <= 5.0
    )
    dir_ok = bool(best_f and best_b and (best_f[1] == -best_b[1]))
    dwell_ok = (0.0 <= dwell_s <= 15.0)

    # Geometric reward component [0.0 .. 0.35]
    geom_rew = 0.05  # valid JSON
    geom_rew += 0.05 * (1.0 if max_gap <= 2.0 else math.exp(-(max_gap - 2.0) / 10.0))
    if crosses_web and max_gap <= 2.0:
        safe = (
            (1.0 if collision_pts == 0 else math.exp(-collision_pts / 4.0) * 0.2)
            * (1.0 if arc_transfer_violations == 0 else 0.2)
            * math.exp(-clearance_viol / 15.0)
        )
    else:
        safe = 0.0
    geom_rew += 0.12 * safe
    seam_s = 0.0
    if best_f:
        seam_s += 0.5 * (1.0 if front_err <= 1.0 else math.exp(-(front_err - 1.0) / 15.0))
    if best_b:
        seam_s += 0.5 * (1.0 if back_err <= 1.0 else math.exp(-(back_err - 1.0) / 15.0))
    if len(weld_segs) > 2:
        seam_s *= 0.5
    geom_rew += 0.08 * seam_s
    geom_rew += 0.05 * ((0.5 if tilt_ok else 0.0) + (0.3 if dir_ok else 0.0) + (0.2 if workspace_viol == 0 and dwell_ok else 0.0))

    geom_ok = (
        max_gap <= 2.0
        and collision_pts == 0
        and arc_transfer_violations == 0
        and clearance_viol <= 1e-6
        and crosses_web
        and workspace_viol == 0
        and transfer_speed_viol == 0
        and front_ok
        and back_ok
        and len(weld_segs) == 2
        and tilt_ok
        and dir_ok
        and dwell_ok
    )

    # Build WeldSchedule for Warp 3D PDE whenever BOTH seams are present with valid currents/speeds
    schedule = None
    if best_f is not None and best_b is not None:
        ordered = sorted([best_f, best_b], key=lambda x: x[2])
        w1, w2 = ordered[0][3], ordered[1][3]
        d1, d2 = ordered[0][1], ordered[1][1]
        if (
            50.0 <= w1["I_steady_A"] <= 420.0
            and 50.0 <= w2["I_steady_A"] <= 420.0
            and 50.0 <= w1["I_start_A"] <= 420.0
            and 50.0 <= w2["I_start_A"] <= 420.0
            and 2.5 <= w1["v_mm_s"] <= 20.0
            and 2.5 <= w2["v_mm_s"] <= 20.0
            and dwell_ok
        ):
            schedule = WeldSchedule(
                variant=scene["variant"],
                h_web_mm=h_web,
                seam_len_mm=abs(xs1 - xs0),
                voltage_v=float(scene["U_V"]),
                I_front_start_a=w1["I_start_A"],
                I_front_steady_a=w1["I_steady_A"],
                ramp_front_s=w1["ramp_s"],
                v_front_mm_s=w1["v_mm_s"],
                dir_front=d1,
                dwell_s=dwell_s,
                I_back_start_a=w2["I_start_A"],
                I_back_steady_a=w2["I_steady_A"],
                ramp_back_s=w2["ramp_s"],
                v_back_mm_s=w2["v_mm_s"],
                dir_back=d2,
            )

    diag = {
        "geom_ok": geom_ok,
        "max_gap_mm": max_gap,
        "collision_pts": collision_pts,
        "arc_transfer_violations": arc_transfer_violations,
        "clearance_viol_mm": clearance_viol,
        "crosses_web": crosses_web,
        "front_err_mm": front_err,
        "back_err_mm": back_err,
        "tilt_ok": tilt_ok,
        "dir_ok": dir_ok,
        "dwell_s": dwell_s,
        "geom_rew": geom_rew,
    }
    return geom_rew, geom_ok, schedule, diag


def _score_physics(phys: dict, scene: dict) -> tuple[float, bool, dict]:
    """Score real 3D Warp Goldak PDE output [0.0 .. 0.50] + strict physics pass."""
    vp = VARIANT_PHYSICS[scene["variant"]]
    t_lo, t_hi = float(scene["peak_T_min_K"]), float(scene["peak_T_max_K"])
    m_lo, m_hi = vp["melt_band_mm3"]
    min_st = vp["min_station_mm3"]

    pf, pb = phys["peak_T_front_K"], phys["peak_T_back_K"]
    mf, mb = phys["melt_front_mm3"], phys["melt_back_mm3"]
    hm = phys["haz_to_melt"]
    sym = phys["sym_err"]
    st_min = min(phys["min_station_front_mm3"], phys["min_station_back_mm3"])

    def band_score(val, lo, hi, scale):
        if lo <= val <= hi:
            return 1.0
        dist = (lo - val) if val < lo else (val - hi)
        return math.exp(-dist / scale)

    # 1) Peak temperatures on BOTH front and back seams in [t_lo, t_hi] (0.15)
    s_temp = 0.5 * band_score(pf, t_lo, t_hi, 350.0) + 0.5 * band_score(pb, t_lo, t_hi, 350.0)
    temp_ok = (t_lo <= pf <= t_hi) and (t_lo <= pb <= t_hi)

    # 2) Melt pool volume per seam & HAZ/Melt ratio in [1.4, 4.2] (0.15)
    s_melt = 0.5 * band_score(mf, m_lo, m_hi, 0.35 * (m_hi - m_lo)) + 0.5 * band_score(mb, m_lo, m_hi, 0.35 * (m_hi - m_lo))
    s_hm = band_score(hm, 1.4, 4.2, 1.0)
    melt_ok = (m_lo <= mf <= m_hi) and (m_lo <= mb <= m_hi) and (1.4 <= hm <= 4.2)

    # 3) Front/Back thermal symmetry (forces discovering optimal back-seam current reduction!) (0.12)
    s_sym = 1.0 if sym <= 0.12 else math.exp(-(sym - 0.12) / 0.15)
    sym_ok = sym <= 0.15

    # 4) Longitudinal station fusion (prevents cold start / lack of fusion) (0.08)
    s_st = 1.0 if st_min >= min_st else math.exp(-(min_st - st_min) / max(min_st, 20.0))
    st_ok = st_min >= min_st

    phys_rew = 0.15 * s_temp + 0.15 * (0.7 * s_melt + 0.3 * s_hm) + 0.12 * s_sym + 0.08 * s_st
    phys_ok = temp_ok and melt_ok and sym_ok and st_ok
    return phys_rew, phys_ok, {
        **phys,
        "temp_ok": temp_ok,
        "melt_ok": melt_ok,
        "sym_ok": sym_ok,
        "st_ok": st_ok,
        "phys_ok": phys_ok,
        "phys_rew": phys_rew,
    }


def evaluate_batch_detailed(completions: list[str], scene_jsons: list[str], backend: str = "auto") -> list[tuple[float, bool, dict]]:
    """Evaluate an entire PocketRL rollout batch using ONE batched 3D Warp PDE pass."""
    n = len(completions)
    scenes = [json.loads(sj) for sj in scene_jsons]
    gate_results = [check_geometry_gate(c, sc) for c, sc in zip(completions, scenes, strict=True)]

    # Collect indices whose schedules are eligible for GPU 3D Warp simulation
    sim_indices = []
    sim_schedules = []
    for idx, (g_rew, g_ok, sched, diag) in enumerate(gate_results):
        # Only run Warp for plans with valid seams & no steel-wall collision/teleport
        # (fast-fail saves GPU time AND blocks physics reward on colliding plans!)
        if sched is not None and diag["collision_pts"] == 0 and diag["crosses_web"] and diag["max_gap_mm"] <= 2.0:
            sim_indices.append(idx)
            sim_schedules.append(sched)

    phys_by_idx: dict[int, dict] = {}
    if sim_schedules:
        phys_outs = simulate_batch(sim_schedules, backend=backend)
        for idx, p_out in zip(sim_indices, phys_outs, strict=True):
            phys_by_idx[idx] = p_out

    final = []
    for idx, (g_rew, g_ok, sched, diag) in enumerate(gate_results):
        if idx not in phys_by_idx:
            final.append((float(min(0.35, max(0.0, g_rew))), False, {**diag, "phys_ok": False, "sim_ran": False}))
            continue
        p_rew, p_ok, p_diag = _score_physics(phys_by_idx[idx], scenes[idx])
        total = g_rew + p_rew
        strict_pass = bool(g_ok and p_ok)
        if strict_pass:
            total += 0.15
        final.append((float(min(1.0, max(0.0, total))), strict_pass, {**diag, **p_diag, "sim_ran": True}))
    return final


def stage3_warp_reward(prompts, completions, scene_json, **kwargs):
    """Shaped RLVR reward in [0.0, 1.0] driven by batched 3D Warp Goldak PDE simulation."""
    return [r for r, _, _ in evaluate_batch_detailed(completions, scene_json, backend="auto")]


def stage3_warp_pass_rate(prompts, completions, scene_json, **kwargs):
    """Strict binary 0/1 pass rate (both 3D collision-free arm transfer AND 3D Warp PDE physics)."""
    return [1.0 if sp else 0.0 for _, sp, _ in evaluate_batch_detailed(completions, scene_json, backend="auto")]

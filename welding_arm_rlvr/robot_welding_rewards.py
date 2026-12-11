"""Stage 2 PocketRL Verifier: KUKA KR 210 L150 3D T-Joint Welding & Collision-Free Transfer Planner.

Grounded in Christoph Maurer's newton_warp USD Welding Twin:
- Real USD VariantSets: thin_sheet (t=3mm, table=980mm), medium_steel (t=6mm, table=900mm),
  structural (t=12mm, table=820mm)
- T-joint grid reference: [210, 110, 50] mm, dual fillet welds (front/back), DVS 0937 a5
- Hybrid architecture solving the 8D-PPO transfer wall: ik_transfer (arc OFF, 3D SDF collision-free)
  + seam_weld (arc ON, +/-45 deg fillet torch orientation, back-seam thermal current reduction)
"""

import json
import math
import re

# KUKA KR 210 L150 approximate reach envelope (mm, robot base at origin [0, 0, 0])
KUKA_R_MIN_MM = 600.0
KUKA_R_MAX_MM = 2700.0
KUKA_Z_MAX_MM = 2600.0
NOZZLE_RADIUS_MM = 8.0
MAX_TRANSFER_SPEED_MM_S = 300.0

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_plan(completion: str) -> dict | None:
    """Extract JSON plan with a non-empty 'segments' list."""
    candidates = _JSON_BLOCK_RE.findall(completion)
    if not candidates:
        # Fallback: locate outermost {...} containing "segments"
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
    if not all(math.isfinite(x) for x in out):
        return None
    return out


def _dist3(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _point_in_aabb(p, box, margin=0.0) -> bool:
    """box = [xmin, xmax, ymin, ymax, zmin, zmax]."""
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


def score_single_plan(
    completion: str,
    scene: dict,
) -> tuple[float, bool, dict]:
    """Deterministic 3D geometry, collision, kinematics, seam-tracking & thermal verifier."""
    plan = extract_plan(completion)
    if plan is None:
        return 0.0, False, {"reason": "invalid_json"}

    raw_segs = plan["segments"]
    if len(raw_segs) > 20:
        return 0.05, False, {"reason": "too_many_segments"}

    segs = []
    for s in raw_segs:
        if not isinstance(s, dict):
            return 0.05, False, {"reason": "bad_segment"}
        p0 = _valid_vec3(s.get("p0"))
        p1 = _valid_vec3(s.get("p1"))
        mode = str(s.get("mode", "")).strip().lower()
        arc = s.get("arc")
        if p0 is None or p1 is None or mode not in ("ik_transfer", "seam_weld") or not isinstance(arc, bool):
            return 0.05, False, {"reason": "bad_segment_fields"}
        try:
            tilt_deg = float(s.get("tilt_deg", 0.0))
            i_a = float(s.get("I_A", 0.0))
            v_mm_s = float(s.get("v_mm_s", 0.0))
        except (TypeError, ValueError):
            return 0.05, False, {"reason": "non_numeric_params"}
        if not all(math.isfinite(x) for x in (tilt_deg, i_a, v_mm_s)):
            return 0.05, False, {"reason": "nan_params"}
        segs.append({
            "name": str(s.get("name", "")),
            "mode": mode,
            "arc": arc,
            "p0": p0,
            "p1": p1,
            "tilt_deg": tilt_deg,
            "I_A": i_a,
            "v_mm_s": v_mm_s,
        })

    # Scene geometry in world coordinates (mm)
    xw = float(scene["x_work"])
    yw = float(scene["y_work"])
    z_table = float(scene["z_table"])
    t = float(scene["t_mm"])
    lx = float(scene["plate_length_mm"])
    wy = float(scene["plate_width_mm"])
    h_web = float(scene["web_height_mm"])
    x_s0 = float(scene["seam_x_start"])
    x_s1 = float(scene["seam_x_end"])
    z_top = z_table + t
    y_front = yw + t / 2.0
    y_back = yw - t / 2.0
    clearance = float(scene["clearance_mm"])
    clamps = scene.get("clamps", [])

    # Solid obstacles (world AABBs)
    base_plate_box = [xw - lx / 2.0, xw + lx / 2.0, yw - wy / 2.0, yw + wy / 2.0, z_table, z_top]
    web_plate_box = [xw - lx / 2.0, xw + lx / 2.0, yw - t / 2.0, yw + t / 2.0, z_top, z_top + h_web]

    # 1) Valid schema (0.10)
    reward = 0.10

    # 2) Trajectory continuity between consecutive segments (0.10)
    #    AND implicit straight-line collision check across any gap > 2.0 mm (blocks teleporting through steel!)
    gaps = [_dist3(segs[i]["p1"], segs[i + 1]["p0"]) for i in range(len(segs) - 1)]
    max_gap = max(gaps) if gaps else 0.0
    cont_score = 1.0 if max_gap <= 2.0 else math.exp(-(max_gap - 2.0) / 10.0)
    reward += 0.10 * cont_score

    # 3) 3D Collision, Clearance & Arc-Safety during transfers (0.25)
    collision_pts = 0
    arc_transfer_violations = 0
    clearance_violation_mm = 0.0
    crosses_web = False

    # Check implicit gap lines (>2mm jumps) for solid web/clamp/plate collisions!
    for i in range(len(segs) - 1):
        if gaps[i] > 2.0:
            gp0, gp1 = segs[i]["p1"], segs[i + 1]["p0"]
            g_cross = ((gp0[1] - yw) * (gp1[1] - yw)) < 0.0
            for p in _sample_segment(gp0, gp1, step_mm=1.0):
                in_web_x = (web_plate_box[0] - 2.0 <= p[0] <= web_plate_box[1] + 2.0)
                if p[2] < z_top - 1.0:
                    collision_pts += 1
                if in_web_x and (web_plate_box[2] + 0.1 < p[1] < web_plate_box[3] - 0.1) and (z_top - 0.5 <= p[2] <= web_plate_box[5] + 2.0):
                    collision_pts += 1
                if g_cross and in_web_x and abs(p[1] - yw) <= t / 2.0 + 2.0 and p[2] <= web_plate_box[5] + 2.0:
                    collision_pts += 1
                for cb in clamps:
                    if _point_in_aabb(p, cb, margin=NOZZLE_RADIUS_MM):
                        collision_pts += 1

    # Check KUKA workspace + speed across all segments
    workspace_violations = 0
    transfer_speed_violations = 0

    for seg in segs:
        pts = _sample_segment(seg["p0"], seg["p1"], step_mm=2.0)
        for p in pts:
            r_xy = math.hypot(p[0], p[1])
            if not (KUKA_R_MIN_MM <= r_xy <= KUKA_R_MAX_MM and z_table - 10.0 <= p[2] <= KUKA_Z_MAX_MM):
                workspace_violations += 1

        if seg["mode"] == "ik_transfer":
            if seg["arc"] or abs(seg["I_A"]) > 1e-3:
                arc_transfer_violations += 1
            if not (10.0 <= seg["v_mm_s"] <= MAX_TRANSFER_SPEED_MM_S):
                transfer_speed_violations += 1

            # Check crossing web plane y == yw
            y0_rel = seg["p0"][1] - yw
            y1_rel = seg["p1"][1] - yw
            if (y0_rel * y1_rel) < 0.0:
                crosses_web = True

            # Sample along transfer for solid collisions & web-crossing clearance
            n_pts = len(pts)
            seg_crosses_web = (y0_rel * y1_rel) < 0.0
            for idx, p in enumerate(pts):
                if p[2] < z_top - 1.0:
                    collision_pts += 1

                in_web_x = (web_plate_box[0] - 2.0 <= p[0] <= web_plate_box[1] + 2.0)
                # Solid web penetration: inside web thickness (strictly between front & back face)
                # OR crossing y==yw below top of web (+2mm margin)
                in_web_y_strict = (web_plate_box[2] + 0.2 < p[1] < web_plate_box[3] - 0.2)
                if in_web_x and in_web_y_strict and (z_top + 0.5 <= p[2] <= web_plate_box[5] + 2.0):
                    collision_pts += 1
                if seg_crosses_web and in_web_x and abs(p[1] - yw) <= t / 2.0 + 2.0 and p[2] <= web_plate_box[5] + 2.0:
                    collision_pts += 1

                # Clamp / fixture obstacles (strict 3D AABB + nozzle radius)
                for cb in clamps:
                    if _point_in_aabb(p, cb, margin=NOZZLE_RADIUS_MM):
                        collision_pts += 1

                # Required industrial safe-transfer plane when crossing over the web/fixture
                if seg_crosses_web and in_web_x and abs(p[1] - yw) <= t / 2.0 + 5.0:
                    req_z = z_top + h_web + clearance
                    for cb in clamps:
                        req_z = max(req_z, cb[5] + clearance)
                    if p[2] < req_z:
                        clearance_violation_mm = max(clearance_violation_mm, req_z - p[2])

    # Gate transfer safety reward strictly on actually executing a continuous web-crossing ik_transfer!
    if not crosses_web or max_gap > 2.0:
        safety_score = 0.0
    else:
        safety_score = (
            (1.0 if collision_pts == 0 else math.exp(-collision_pts / 4.0) * 0.25)
            * (1.0 if arc_transfer_violations == 0 else 0.2)
            * math.exp(-clearance_violation_mm / 15.0)
        )
    reward += 0.25 * safety_score

    # 4) Seam coverage, TCP tracking, direction & torch tilt angles (0.20 + 0.15)
    weld_segs = [s for s in segs if s["mode"] == "seam_weld" and s["arc"]]
    front_target_a = (x_s0, y_front, z_top)
    front_target_b = (x_s1, y_front, z_top)
    back_target_a = (x_s0, y_back, z_top)
    back_target_b = (x_s1, y_back, z_top)

    def match_seam(ws, ta, tb):
        d_fwd = max(_dist3(ws["p0"], ta), _dist3(ws["p1"], tb))
        d_rev = max(_dist3(ws["p0"], tb), _dist3(ws["p1"], ta))
        if d_fwd <= d_rev:
            return d_fwd, +1  # +x direction
        return d_rev, -1      # -x direction

    best_front = None
    best_back = None
    for idx, ws in enumerate(weld_segs):
        df, dir_f = match_seam(ws, front_target_a, front_target_b)
        db, dir_b = match_seam(ws, back_target_a, back_target_b)
        if df <= db:
            if best_front is None or df < best_front[0]:
                best_front = (df, dir_f, idx, ws)
        else:
            if best_back is None or db < best_back[0]:
                best_back = (db, dir_b, idx, ws)

    seam_score = 0.0
    front_err = 999.0
    back_err = 999.0
    front_ok = False
    back_ok = False
    if best_front is not None:
        front_err = best_front[0]
        front_ok = front_err <= 2.5
        seam_score += 0.5 * (1.0 if front_err <= 1.0 else math.exp(-(front_err - 1.0) / 15.0))
    if best_back is not None:
        back_err = best_back[0]
        back_ok = back_err <= 2.5
        seam_score += 0.5 * (1.0 if back_err <= 1.0 else math.exp(-(back_err - 1.0) / 15.0))
    # Penalize extra spurious weld segments
    if len(weld_segs) > 2:
        seam_score *= math.exp(-(len(weld_segs) - 2) * 0.5)
    reward += 0.20 * seam_score

    # Kinematics, torch angle (+/-45 deg mirrored per side) & travel speed (0.15)
    v_target = float(scene["v_weld_mm_s"])
    tilt_ok = False
    speed_ok = False
    kin_parts = []
    kin_parts.append(1.0 if workspace_violations == 0 else math.exp(-workspace_violations / 10.0))
    kin_parts.append(1.0 if transfer_speed_violations == 0 else 0.5)

    tilt_errs = []
    speed_rel_errs = []
    if best_front is not None:
        ws = best_front[3]
        tilt_errs.append(abs(ws["tilt_deg"] - 45.0))
        speed_rel_errs.append(abs(ws["v_mm_s"] - v_target) / max(v_target, 0.1))
    if best_back is not None:
        ws = best_back[3]
        tilt_errs.append(abs(ws["tilt_deg"] - (-45.0)))
        speed_rel_errs.append(abs(ws["v_mm_s"] - v_target) / max(v_target, 0.1))

    if len(tilt_errs) == 2:
        max_tilt_err = max(tilt_errs)
        tilt_ok = max_tilt_err <= 5.0
        kin_parts.append(1.0 if max_tilt_err <= 2.0 else math.exp(-(max_tilt_err - 2.0) / 15.0))
        max_spd_err = max(speed_rel_errs)
        speed_ok = max_spd_err <= 0.10
        kin_parts.append(1.0 if max_spd_err <= 0.05 else math.exp(-(max_spd_err - 0.05) / 0.20))
    else:
        kin_parts.extend([0.0, 0.0])

    reward += 0.15 * (sum(kin_parts) / len(kin_parts))

    # 5) Thermal sequencing: 1st seam at I_first, 2nd seam thermally reduced I_second,
    #    plus opposing weld direction (anti-distortion) when requested (0.10)
    i_first_target = float(scene["I_first_A"])
    i_second_target = float(scene["I_second_A"])
    require_opposite = bool(scene.get("require_opposite_direction", True))

    thermal_score = 0.0
    thermal_ok = False
    dir_ok = False
    if best_front is not None and best_back is not None:
        # Determine actual chronological order in segments
        ordered = sorted([best_front, best_back], key=lambda item: item[2])
        first_ws, second_ws = ordered[0][3], ordered[1][3]
        e1 = abs(first_ws["I_A"] - i_first_target)
        e2 = abs(second_ws["I_A"] - i_second_target)
        s1 = 1.0 if e1 <= 3.0 else math.exp(-(e1 - 3.0) / 15.0)
        s2 = 1.0 if e2 <= 3.0 else math.exp(-(e2 - 3.0) / 15.0)
        opposite = (ordered[0][1] == -ordered[1][1])
        dir_ok = (opposite or not require_opposite)
        s_dir = 1.0 if dir_ok else 0.0
        thermal_score = 0.35 * s1 + 0.35 * s2 + 0.30 * s_dir
        thermal_ok = (e1 <= 8.0 and e2 <= 8.0 and dir_ok)
    reward += 0.10 * thermal_score

    # 6) Strict Engineering Pass Bonus (+0.10)
    strict_pass = (
        max_gap <= 2.0
        and collision_pts == 0
        and arc_transfer_violations == 0
        and clearance_violation_mm <= 1e-6
        and crosses_web
        and workspace_violations == 0
        and transfer_speed_violations == 0
        and front_ok
        and back_ok
        and len(weld_segs) == 2
        and tilt_ok
        and speed_ok
        and thermal_ok
    )
    if strict_pass:
        reward += 0.10

    return float(min(1.0, max(0.0, reward))), strict_pass, {
        "max_gap_mm": max_gap,
        "collision_pts": collision_pts,
        "arc_transfer_violations": arc_transfer_violations,
        "clearance_violation_mm": clearance_violation_mm,
        "crosses_web": crosses_web,
        "workspace_violations": workspace_violations,
        "front_err_mm": front_err,
        "back_err_mm": back_err,
        "tilt_ok": tilt_ok,
        "speed_ok": speed_ok,
        "thermal_ok": thermal_ok,
        "dir_ok": dir_ok,
    }


def robot_welding_reward(prompts, completions, scene_json, **kwargs):
    """Shaped RLVR reward in [0.0, 1.0] for PocketRL Stage 2 training."""
    return [
        score_single_plan(c, json.loads(sj))[0]
        for c, sj in zip(completions, scene_json, strict=True)
    ]


def robot_welding_pass_rate(prompts, completions, scene_json, **kwargs):
    """Strict binary 0.0 / 1.0 engineering pass rate for evaluation."""
    return [
        1.0 if score_single_plan(c, json.loads(sj))[1] else 0.0
        for c, sj in zip(completions, scene_json, strict=True)
    ]

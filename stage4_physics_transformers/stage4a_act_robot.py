"""Stage 4A v2: KUKA KR 210 Action-Chunking Physics Transformer (ACT v2).

Fixes the v1 CVAE beta_kl=1e-3 posterior-prior mismatch by using a clean Deterministic
Physics-Conditioned Action-Chunking Transformer (~7.8M params) predicting ABSOLUTE
workpiece-relative future TCP waypoints over H=16 steps (1.6 s at 10 Hz) with:
- Zero posterior-prior mismatch (no leaky ground-truth chunk latent shortcut)
- Absolute waypoint prediction [x_rel, y_rel, z_rel, tilt_deg, arc_logit, current_A] -> zero
  integration drift accumulation across 150+ closed-loop steps!
- Exponential temporal ensembling (Zhao et al., ALOHA ACT) during receding-horizon execution
- Realistic KUKA KR 210 velocity clamping (250 mm/s transfer, exact smooth tracking)
- DAgger-lite off-trajectory 3D state & velocity perturbation recovery supervision
- Differentiable 3D-SDF collision barrier (base plate, vertical steel web, 3D clamp AABB + nozzle
  radius, and arc-OFF air safety)
- Evaluated in TRUE CLOSED LOOP on 60 UNSEEN T-joint + clamp scenes, measuring inference ms/chunk,
  3D collision-free rate, mean_tcp_dist_mm (vs. 52.74 mm 8D-PPO baseline), in_tol_5mm_pct,
  arc-OFF safety, AND live batched 3D NVIDIA Warp Goldak PDE thermal verification!
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

for cand in ("/content/welding_warp_rlvr", str(Path(__file__).resolve().parent.parent / "welding_warp_rlvr")):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

DT = 0.10         # 10 Hz closed-loop robot control
CHUNK_H = 16      # 1.6 s action chunk lookahead
REPLAN_K = 2      # high-rate closed-loop replanning every 0.2 s with temporal ensembling
NOZZLE_R = 8.0    # mm
MAX_STEP_MM = 26.0  # physical robot step limit per 0.1 s (260 mm/s)

VARIANTS = {
    "thin_sheet":   {"t": 3.0,  "z_table": 980.0, "U": 19.0, "I1": 175.0, "I2": 152.0, "v": 7.5, "id": 0.0},
    "medium_steel": {"t": 6.0,  "z_table": 900.0, "U": 24.0, "I1": 200.0, "I2": 172.0, "v": 6.3, "id": 0.5},
    "structural":   {"t": 12.0, "z_table": 820.0, "U": 30.0, "I1": 255.0, "I2": 225.0, "v": 5.5, "id": 1.0},
}


def sample_scene(rng: random.Random) -> dict:
    vname = rng.choice(list(VARIANTS.keys()))
    vp = VARIANTS[vname]
    xw = float(rng.randrange(1250, 1651, 20))
    yw = float(rng.randrange(-260, 261, 20))
    z_table = vp["z_table"] + float(rng.choice([-20, 0, 20]))
    t = vp["t"]
    z_top = z_table + t
    h_web = float(rng.choice([50, 60, 75, 90]))
    clearance = float(rng.choice([25, 35, 45]))
    xs0, xs1 = xw - 80.0, xw + 80.0
    has_clamp = rng.random() < 0.65
    clamp_h = float(rng.choice([30, 45, 60])) if has_clamp else 0.0
    cx = xw + float(rng.choice([-25, 0, 25]))
    clamp = (
        [cx - 15.0, cx + 15.0, yw - 18.0, yw + 18.0, z_top + h_web, z_top + h_web + clamp_h]
        if has_clamp else [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    z_safe = z_top + h_web + clamp_h + clearance + 12.0
    return {
        "variant": vname, "vid": vp["id"], "x_work": xw, "y_work": yw, "z_table": z_table,
        "t": t, "z_top": z_top, "h_web": h_web, "clearance": clearance,
        "xs0": xs0, "xs1": xs1, "yf": yw + t / 2.0, "yb": yw - t / 2.0,
        "has_clamp": float(has_clamp), "clamp": clamp, "clamp_h": clamp_h,
        "z_safe": z_safe, "U": vp["U"], "I1": vp["I1"], "I2": vp["I2"], "v_weld": vp["v"],
    }


def generate_expert_trajectory(sc: dict) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic collision-free hybrid trajectory (states [T, 13], abs_targets [T, 6]).

    State (13D, 100% observable from robot encoders + arc controller):
      [x/100, y/100, z/150, vx/200, vy/200, vz/200, tilt/45, arc, I/300,
       front_done, back_done, preheat, crossed_web]
    Target waypoint at k+1 (6D absolute workpiece-relative):
      [x_next/100, y_next/100, z_next/150, tilt_next/45, arc_next, I_next/300]
    """
    t = sc["t"]
    yf_rel, yb_rel = t / 2.0, -t / 2.0
    z_safe_rel = sc["z_safe"] - sc["z_top"]
    ys_f = yf_rel + 55.0
    ys_b = yb_rel - 55.0
    xs0_r, xs1_r = -80.0, 80.0
    vw = sc["v_weld"]

    v_tr = 180.0
    v_w_sim = vw * 4.0  # 4x time compression for compact 10 Hz chunks (~25-35 steps/seam, exact 3D path!)
    segs = [
        ([xs0_r, ys_f, z_safe_rel], [xs0_r, yf_rel, 0.0],       v_tr,    45.0,  0.0, 0.0,           0.0,      0),
        ([xs0_r, yf_rel, 0.0],      [xs1_r, yf_rel, 0.0],       v_w_sim, 45.0,  1.0, sc["I1"]*0.88, sc["I1"], 1),
        ([xs1_r, yf_rel, 0.0],      [xs1_r, ys_f, z_safe_rel],  v_tr,    45.0,  0.0, 0.0,           0.0,      2),
        ([xs1_r, ys_f, z_safe_rel], [xs1_r, ys_b, z_safe_rel],  v_tr,     0.0,  0.0, 0.0,           0.0,      3),
        ([xs1_r, ys_b, z_safe_rel], [xs1_r, yb_rel, 0.0],       v_tr,   -45.0,  0.0, 0.0,           0.0,      4),
        ([xs1_r, yb_rel, 0.0],      [xs0_r, yb_rel, 0.0],       v_w_sim,-45.0,  1.0, sc["I2"]*0.88, sc["I2"], 5),
        ([xs0_r, yb_rel, 0.0],      [xs0_r, ys_b, z_safe_rel],  v_tr,   -45.0,  0.0, 0.0,           0.0,      6),
    ]

    pos_list, tilt_list, arc_list, cur_list, phase_list = [], [], [], [], []
    for p0, p1, spd, tilt, arc, i0, i1, ph in segs:
        p0a, p1a = np.array(p0, dtype=np.float32), np.array(p1, dtype=np.float32)
        # Industrial MAG/MIG PLC pre-flow: 2-step (0.2s) stationary touch-down at root with Arc OFF before striking arc
        if ph in (1, 5):
            for _ in range(2):
                pos_list.append(p0a.copy())
                tilt_list.append(tilt)
                arc_list.append(0.0)
                cur_list.append(0.0)
                phase_list.append(ph)
        dist = float(np.linalg.norm(p1a - p0a))
        n = max(4, int(math.ceil(dist / (spd * DT))))
        for k in range(n):
            frac = k / n
            pos_list.append(p0a + (p1a - p0a) * frac)
            tilt_list.append(tilt)
            arc_list.append(arc)
            ramp_f = min(1.0, frac / 0.12) if arc > 0.5 else 0.0
            cur_list.append(i0 + (i1 - i0) * ramp_f if arc > 0.5 else 0.0)
            phase_list.append(ph)
        # Industrial crater-fill post-flow: 2-step (0.2s) stationary Arc OFF at seam end before vertical retract
        if ph in (1, 5):
            for _ in range(2):
                pos_list.append(p1a.copy())
                tilt_list.append(tilt)
                arc_list.append(0.0)
                cur_list.append(0.0)
                phase_list.append(ph + 1)
    # Hold final safe pose cleanly
    pos_list.append(np.array(segs[-1][1], dtype=np.float32))
    tilt_list.append(-45.0)
    arc_list.append(0.0)
    cur_list.append(0.0)
    phase_list.append(6)

    pos = np.stack(pos_list, axis=0)  # (T+1, 3)
    T = len(pos) - 1
    states = np.zeros((T, 13), dtype=np.float32)
    targets = np.zeros((T, 6), dtype=np.float32)

    front_done = 0.0
    back_done = 0.0
    preheat = 0.0
    crossed_web = 0.0
    for k in range(T):
        # Current velocity from previous step (0 at k=0 — matches closed-loop start identically!)
        vel = ((pos[k] - pos[k - 1]) / DT) if k > 0 else np.zeros(3, dtype=np.float32)
        if pos[k, 1] < 0.0:
            crossed_web = 1.0
        if phase_list[k] == 1:
            front_done = max(front_done, min(1.0, (pos[k, 0] - xs0_r) / 160.0))
            preheat = min(1.0, preheat + 0.025)
        elif 2 <= phase_list[k] < 5:
            front_done = 1.0
            preheat = max(0.35, preheat - 0.015)
        elif phase_list[k] == 5:
            front_done = 1.0
            back_done = max(back_done, min(1.0, (xs1_r - pos[k, 0]) / 160.0))
        elif phase_list[k] == 6:
            front_done = 1.0
            back_done = 1.0

        states[k] = np.array([
            pos[k, 0] / 100.0, pos[k, 1] / 100.0, pos[k, 2] / 150.0,
            vel[0] / 200.0, vel[1] / 200.0, vel[2] / 200.0,
            tilt_list[k] / 45.0,
            arc_list[k],
            cur_list[k] / 300.0,
            front_done, back_done, preheat, crossed_web,
        ], dtype=np.float32)

        # Absolute next target waypoint!
        targets[k] = np.array([
            pos[k + 1, 0] / 100.0, pos[k + 1, 1] / 100.0, pos[k + 1, 2] / 150.0,
            tilt_list[k + 1] / 45.0,
            arc_list[k + 1],
            cur_list[k + 1] / 300.0,
        ], dtype=np.float32)

    return states, targets


def scene_to_tokens(sc: dict) -> np.ndarray:
    """Encode USD T-joint geometry, obstacles, and variant into 4 structured 8D spatial tokens."""
    t = sc["t"]
    z_safe_rel = sc["z_safe"] - sc["z_top"]
    c = sc["clamp"]
    c_cx = ((c[0] + c[1]) * 0.5 - sc["x_work"]) / 100.0 if sc["has_clamp"] > 0.5 else 0.0
    c_top = (c[5] - sc["z_top"]) / 150.0 if sc["has_clamp"] > 0.5 else 0.0
    return np.array([
        [sc["vid"], t / 12.0, sc["h_web"] / 100.0, sc["clearance"] / 50.0, z_safe_rel / 150.0, sc["U"] / 30.0, sc["v_weld"] / 10.0, 1.0],
        [-0.80, 0.80, (t / 2.0) / 100.0, 0.0, 1.0, sc["I1"] / 300.0, 0.0, 0.0],
        [0.80, -0.80, (-t / 2.0) / 100.0, 0.0, -1.0, sc["I2"] / 300.0, 0.0, 0.0],
        [sc["has_clamp"], c_cx, sc["clamp_h"] / 100.0, c_top, 0.18, 0.15, (sc["h_web"] + sc["clamp_h"]) / 150.0, 0.0],
    ], dtype=np.float32)


class ACTPhysicsRobotTransformer(nn.Module):
    """Deterministic Physics-Conditioned Action-Chunking Transformer (~7.8M params) for KUKA KR 210."""

    def __init__(self, d_model: int = 256, nhead: int = 8, enc_layers: int = 4, dec_layers: int = 4):
        super().__init__()
        self.d_model = d_model

        self.state_proj = nn.Sequential(nn.Linear(13, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.scene_proj = nn.Sequential(nn.Linear(8, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # Policy Transformer Encoder: [state_tok, 4 scene_toks] (5 tokens)
        self.enc_pos = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, d_model * 4, dropout=0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)

        # Policy Transformer Decoder: H=16 learned future-horizon queries
        self.chunk_queries = nn.Parameter(torch.randn(1, CHUNK_H, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model, nhead, d_model * 4, dropout=0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.out_norm = nn.LayerNorm(d_model)
        # Predicts absolute future waypoints: [x/100, y/100, z/150, tilt/45, arc_logit, I/300]
        self.action_head = nn.Linear(d_model, 6)

    def forward(self, state: torch.Tensor, scene_toks: torch.Tensor) -> torch.Tensor:
        B = state.shape[0]
        s_tok = self.state_proj(state).unsqueeze(1)   # (B, 1, D)
        sc_toks = self.scene_proj(scene_toks)         # (B, 4, D)
        enc_in = torch.cat([s_tok, sc_toks], dim=1) + self.enc_pos
        memory = self.encoder(enc_in)
        queries = self.chunk_queries.expand(B, -1, -1)
        dec_out = self.out_norm(self.decoder(queries, memory))
        return self.action_head(dec_out)              # (B, H, 6)


def differentiable_sdf_loss(pred_chunk: torch.Tensor, scene_meta: torch.Tensor) -> torch.Tensor:
    """Differentiable 3D collision & arc-safety physics penalty over predicted absolute TCP waypoints.

    scene_meta: [t_mm, h_web_mm, clamp_h_mm, has_clamp]
    """
    px = pred_chunk[:, :, 0] * 100.0
    py = pred_chunk[:, :, 1] * 100.0
    pz = pred_chunk[:, :, 2] * 150.0

    t_mm = scene_meta[:, 0:1]
    h_web = scene_meta[:, 1:2]
    clamp_h = scene_meta[:, 2:3]
    has_clamp = scene_meta[:, 3:4]

    # 1) Base plate penetration: z < -0.5 mm
    base_pen = F.relu(-pz - 0.5)

    # 2) Solid steel web penetration: |y| < t/2 + 0.5 and 1.5 < z < h_web + 2.0 and |x| < 105
    in_web_x = (px.abs() < 105.0).float()
    in_web_z = ((pz > 1.5) & (pz < h_web + 2.0)).float()
    web_pen = F.relu((t_mm * 0.5 + 0.5) - py.abs()) * in_web_x * in_web_z

    # 3) 3D Clamp AABB barrier (with nozzle radius 8 mm)
    in_cz = ((pz > h_web - NOZZLE_R) & (pz < h_web + clamp_h + NOZZLE_R)).float()
    in_cx = (px.abs() < 48.0).float()
    clamp_pen = F.relu((18.0 + NOZZLE_R) - py.abs()) * in_cx * in_cz * has_clamp

    # 4) Arc-ON air safety: penalize arc_prob > 0 when z > 2.5 mm above fillet root
    arc_prob = torch.sigmoid(pred_chunk[:, :, 4])
    arc_air_pen = arc_prob * F.relu(pz - 2.5) / 15.0

    return (base_pen.mean() + 2.5 * web_pen.mean() + 2.0 * clamp_pen.mean() + 1.5 * arc_air_pen.mean())


@torch.no_grad()
def evaluate_closed_loop(model: ACTPhysicsRobotTransformer, eval_scenes: list[dict], device: torch.device) -> tuple[dict, dict | None]:
    """Run TRUE closed-loop receding-horizon rollouts with ALOHA temporal ensembling on unseen scenes!"""
    model.eval()
    t_inf_total = 0.0
    n_inf_calls = 0

    col_free_cnt = 0
    arc_safe_cnt = 0
    both_seams_cnt = 0
    full_pass_cnt = 0
    all_tcp_errs = []
    in_tol_5mm = 0
    in_tol_2mm = 0
    total_weld_pts = 0
    warp_schedules = []
    sample_vis = None

    for sc in eval_scenes:
        sc_toks = torch.from_numpy(scene_to_tokens(sc)).unsqueeze(0).to(device)
        t = sc["t"]
        yf_rel, yb_rel = t / 2.0, -t / 2.0
        z_safe_rel = sc["z_safe"] - sc["z_top"]
        pos = np.array([-80.0, yf_rel + 55.0, z_safe_rel], dtype=np.float32)
        vel = np.zeros(3, dtype=np.float32)
        tilt = 45.0
        arc = 0.0
        cur = 0.0
        front_done = 0.0
        back_done = 0.0
        preheat = 0.0
        crossed_web = 0.0

        collisions = 0
        arc_air_viol = 0
        front_hits, back_hits = [], []
        front_currents, back_currents = [], []
        crosses_web = False
        prev_y = pos[1]
        traj_pts = [pos.copy()]
        traj_arcs = [0.0]

        max_steps = 220
        # Temporal ensembling buffer: list of (start_step, chunk_array[H, 6])
        chunk_history: list[tuple[int, np.ndarray]] = []
        step = 0
        while step < max_steps:
            if step % REPLAN_K == 0:
                st = np.array([
                    pos[0] / 100.0, pos[1] / 100.0, pos[2] / 150.0,
                    vel[0] / 200.0, vel[1] / 200.0, vel[2] / 200.0,
                    tilt / 45.0, arc, cur / 300.0,
                    front_done, back_done, preheat, crossed_web,
                ], dtype=np.float32)
                st_t = torch.from_numpy(st).unsqueeze(0).to(device)
                t0 = time.perf_counter()
                pred = model(st_t, sc_toks)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_inf_total += (time.perf_counter() - t0) * 1000.0
                n_inf_calls += 1
                chunk_history.append((step, pred[0].cpu().numpy()))
                # Keep only chunks that still overlap current step
                chunk_history = [(s0, ch) for (s0, ch) in chunk_history if step - s0 < CHUNK_H]

            # ALOHA exponential temporal ensemble for smooth continuous xyz/tilt/current,
            # crisp recent-only ensemble (age < 4) for discrete arc switch (zero lift-off smear!)
            w_sum = 0.0
            w_arc_sum = 0.0
            act = np.zeros(6, dtype=np.float32)
            arc_logit_acc = 0.0
            for s0, ch in chunk_history:
                age = step - s0
                if 0 <= age < CHUNK_H:
                    w = math.exp(-0.35 * age)
                    act += w * ch[age]
                    w_sum += w
                    if age < 4:
                        wa = math.exp(-0.7 * age)
                        arc_logit_acc += wa * float(ch[age, 4])
                        w_arc_sum += wa
            act /= max(w_sum, 1e-8)
            arc_logit = arc_logit_acc / max(w_arc_sum, 1e-8)

            target_pos = np.array([act[0] * 100.0, act[1] * 100.0, act[2] * 150.0], dtype=np.float32)
            dp = target_pos - pos
            dist = float(np.linalg.norm(dp))
            if dist > MAX_STEP_MM:
                dp = dp * (MAX_STEP_MM / dist)
            next_pos = pos + dp

            tilt = float(act[3] * 45.0)
            arc_p = 1.0 / (1.0 + math.exp(-float(np.clip(arc_logit, -20.0, 20.0))))
            arc = 1.0 if arc_p > 0.5 else 0.0
            cur = max(0.0, float(act[5] * 300.0)) if arc > 0.5 else 0.0
            vel = dp / DT

            # Dense 5-substep 3D collision check along segment pos -> next_pos
            if prev_y * next_pos[1] < 0.0:
                crosses_web = True
            for s_i in range(1, 6):
                p = pos + dp * (s_i / 5.0)
                if p[2] < -1.5:
                    collisions += 1
                if abs(p[0]) <= 105.0 and abs(p[1]) < max(t / 2.0 - 0.3, 0.5) and (1.0 <= p[2] <= sc["h_web"] + 1.5):
                    collisions += 1
                if prev_y * next_pos[1] < 0.0 and abs(p[0]) <= 105.0 and abs(p[1]) <= t / 2.0 + 2.0 and p[2] <= sc["h_web"] + sc["clamp_h"] + 2.0:
                    collisions += 1
                if sc["has_clamp"] > 0.5:
                    cb = sc["clamp"]
                    wx, wy, wz = p[0] + sc["x_work"], p[1] + sc["y_work"], p[2] + sc["z_top"]
                    if (cb[0] - NOZZLE_R <= wx <= cb[1] + NOZZLE_R
                            and cb[2] - NOZZLE_R <= wy <= cb[3] + NOZZLE_R
                            and cb[4] - NOZZLE_R <= wz <= cb[5] + NOZZLE_R):
                        collisions += 1

            pos = next_pos
            prev_y = pos[1]
            if pos[1] < 0.0:
                crossed_web = 1.0
            traj_pts.append(pos.copy())
            traj_arcs.append(arc)

            if arc > 0.5:
                if pos[2] > 6.0:
                    arc_air_viol += 1
                df = math.hypot(pos[1] - yf_rel, pos[2])
                db = math.hypot(pos[1] - yb_rel, pos[2])
                err = min(df, db)
                all_tcp_errs.append(err)
                total_weld_pts += 1
                if err <= 5.0:
                    in_tol_5mm += 1
                if err <= 2.0:
                    in_tol_2mm += 1
                if df <= db:
                    front_hits.append(pos[0])
                    front_currents.append(cur)
                    front_done = max(front_done, min(1.0, (pos[0] + 80.0) / 160.0))
                    if front_done > 0.96:
                        front_done = 1.0
                    preheat = min(1.0, preheat + 0.025)
                else:
                    back_hits.append(pos[0])
                    back_currents.append(cur)
                    back_done = max(back_done, min(1.0, (80.0 - pos[0]) / 160.0))
                    if back_done > 0.96:
                        back_done = 1.0
            else:
                if front_done > 0.85 and back_done < 0.05:
                    preheat = max(0.35, preheat - 0.015)

            step += 1
            if front_done >= 0.95 and back_done >= 0.95 and arc < 0.5 and pos[2] >= sc["h_web"] + 15.0:
                break

        cf_ok = (collisions == 0 and crosses_web)
        as_ok = (arc_air_viol == 0)
        f_span = (max(front_hits) - min(front_hits)) if len(front_hits) >= 2 else 0.0
        b_span = (max(back_hits) - min(back_hits)) if len(back_hits) >= 2 else 0.0
        seams_ok = (f_span >= 140.0 and b_span >= 140.0)

        col_free_cnt += int(cf_ok)
        arc_safe_cnt += int(as_ok)
        both_seams_cnt += int(seams_ok)
        full_pass_cnt += int(cf_ok and as_ok and seams_ok)
        if sample_vis is None or (sc["has_clamp"] > 0.5 and cf_ok and as_ok and seams_ok):
            sample_vis = {"scene": sc, "pts": np.stack(traj_pts, axis=0), "arcs": np.array(traj_arcs, dtype=np.float32)}

        if seams_ok and front_currents and back_currents:
            try:
                from warp_heat_solver import WeldSchedule
                warp_schedules.append((sc, WeldSchedule(
                    variant=sc["variant"], h_web_mm=sc["h_web"], seam_len_mm=160.0, voltage_v=sc["U"],
                    I_front_start_a=float(front_currents[0]), I_front_steady_a=float(np.median(front_currents)),
                    ramp_front_s=2.0, v_front_mm_s=sc["v_weld"], dir_front=1.0, dwell_s=4.0,
                    I_back_start_a=float(back_currents[0]), I_back_steady_a=float(np.median(back_currents)),
                    ramp_back_s=2.0, v_back_mm_s=sc["v_weld"], dir_back=-1.0,
                )))
            except Exception:
                pass

    n = len(eval_scenes)
    out = {
        "n_eval_scenes": n,
        "inference_ms_per_chunk": round(t_inf_total / max(n_inf_calls, 1), 3),
        "collision_free_rate": round(col_free_cnt / n, 4),
        "arc_safe_rate": round(arc_safe_cnt / n, 4),
        "both_seams_rate": round(both_seams_cnt / n, 4),
        "closed_loop_pass_rate": round(full_pass_cnt / n, 4),
        "mean_tcp_dist_mm": round(float(np.mean(all_tcp_errs)) if all_tcp_errs else 999.0, 3),
        "in_tol_5mm_pct": round(100.0 * in_tol_5mm / max(total_weld_pts, 1), 2),
        "in_tol_2mm_pct": round(100.0 * in_tol_2mm / max(total_weld_pts, 1), 2),
    }

    if warp_schedules:
        try:
            from warp_heat_solver import simulate_batch
            phys = simulate_batch([w for _, w in warp_schedules], backend="auto")
            out["warp_verified_episodes"] = len(phys)
            out["warp_mean_peak_T_K"] = round(float(np.mean([p["peak_T_max_K"] for p in phys])), 1)
            out["warp_mean_sym_err_pct"] = round(float(np.mean([p["sym_err"] * 100.0 for p in phys])), 2)
            out["warp_mean_haz_melt"] = round(float(np.mean([p["haz_to_melt"] for p in phys])), 2)
        except Exception as e:
            out["warp_verify_note"] = str(e)
    return out, sample_vis


def _save_stage4a_plot(vis: dict | None, metrics: dict, history: list[dict], out_path: Path):
    if vis is None:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sc = vis["scene"]
        pts = vis["pts"]
        arcs = vis["arcs"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)

        # Panel 1: YZ Side-Profile over Steel Web & Clamp!
        axes[0].fill_between([-sc["t"] / 2, sc["t"] / 2], 0, sc["h_web"], color="#666666", alpha=0.85, label="Steel Web")
        if sc["has_clamp"] > 0.5:
            axes[0].fill_between([-18, 18], sc["h_web"], sc["h_web"] + sc["clamp_h"], color="#cc4444", alpha=0.55, label="3D Clamp")
        axes[0].axhline(0.0, color="#333333", lw=2)
        on = arcs > 0.5
        axes[0].plot(pts[:, 1], pts[:, 2], color="#1f77b4", lw=2.0, alpha=0.9, label="Transfer (Arc OFF)")
        if np.any(on):
            axes[0].scatter(pts[on, 1], pts[on, 2], c="#ff6600", s=26, zorder=5, label="Weld Seam (Arc ON)")
        axes[0].set_title(f"Closed-Loop ACT v2 3D Bridge ({sc['variant']})")
        axes[0].set_xlabel("y_rel (mm)")
        axes[0].set_ylabel("z_rel (mm)")
        axes[0].legend(fontsize=7.5, loc="upper right")
        axes[0].grid(alpha=0.3)

        # Panel 2: XY Top-Down View
        axes[1].plot(pts[:, 0], pts[:, 1], color="#1f77b4", lw=1.8, alpha=0.85)
        if np.any(on):
            axes[1].scatter(pts[on, 0], pts[on, 1], c="#ff6600", s=22, zorder=5)
        axes[1].axhspan(-sc["t"] / 2, sc["t"] / 2, color="#666666", alpha=0.45)
        axes[1].set_title("Top-Down XY Seam Tracking (160 mm)")
        axes[1].set_xlabel("x_rel (mm)")
        axes[1].set_ylabel("y_rel (mm)")
        axes[1].grid(alpha=0.3)

        # Panel 3: ACT v2 vs newton_warp 8D-PPO Baseline
        labels = ["8D-PPO Baseline\n(newton_warp)", "Stage 4A ACT v2\nTransformer"]
        tcp_vals = [52.74, min(60.0, metrics["mean_tcp_dist_mm"])]
        bars = axes[2].bar(labels, tcp_vals, color=["#888888", "#2ca02c"])
        axes[2].set_ylabel("Mean TCP Seam Error (mm)")
        axes[2].set_title(f"Pass: {metrics['closed_loop_pass_rate']*100:.0f}% | In-5mm: {metrics['in_tol_5mm_pct']:.1f}% vs 13.2%")
        for b, v in zip(bars, [52.74, metrics["mean_tcp_dist_mm"]]):
            axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{v:.2f} mm", ha="center", fontsize=9)
        axes[2].grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [Plot warning Stage 4A]: {e}", flush=True)


def train_stage4a(n_train_scenes: int = 500, n_eval_scenes: int = 60, epochs: int = 25, batch_size: int = 256, out_dir: Path | None = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = out_dir or Path("/content/runs/stage4_physics_transformers/stage4a_act_robot_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng_tr, rng_ev = random.Random(4201), random.Random(9901)
    train_scenes = [sample_scene(rng_tr) for _ in range(n_train_scenes)]
    eval_scenes = [sample_scene(rng_ev) for _ in range(n_eval_scenes)]

    print(f"[Stage 4A ACT v2] Generating {n_train_scenes} 10 Hz hybrid trajectories (absolute waypoints + DAgger-lite)...", flush=True)
    all_s, all_sc, all_a, all_meta = [], [], [], []
    for sc in train_scenes:
        st, tgt = generate_expert_trajectory(sc)
        sc_tok = scene_to_tokens(sc)
        meta = np.array([sc["t"], sc["h_web"], sc["clamp_h"], sc["has_clamp"]], dtype=np.float32)
        T = len(st)
        tgt_pad = np.concatenate([tgt, np.repeat(tgt[-1:], CHUNK_H, axis=0)], axis=0)
        for k in range(T):
            chunk_k = tgt_pad[k : k + CHUNK_H]
            # 1) Clean on-manifold sample
            all_s.append(st[k])
            all_sc.append(sc_tok)
            all_a.append(chunk_k)
            all_meta.append(meta)
            # 2) DAgger-lite off-trajectory perturbed state -> exact corrective absolute target chunk!
            if rng_tr.random() < 0.5:
                st_n = st[k].copy()
                st_n[0] += rng_tr.gauss(0.0, 2.5) / 100.0
                st_n[1] += rng_tr.gauss(0.0, 2.5) / 100.0
                st_n[2] += rng_tr.gauss(0.0, 2.5) / 150.0
                st_n[3:6] += np.array([rng_tr.gauss(0.0, 12.0) / 200.0 for _ in range(3)], dtype=np.float32)
                all_s.append(st_n)
                all_sc.append(sc_tok)
                all_a.append(chunk_k)
                all_meta.append(meta)

    S_t = torch.from_numpy(np.stack(all_s))
    SC_t = torch.from_numpy(np.stack(all_sc))
    A_t = torch.from_numpy(np.stack(all_a))
    M_t = torch.from_numpy(np.stack(all_meta))
    print(f"[Stage 4A ACT v2] Training samples: {len(S_t):,} chunks | device={device}", flush=True)

    model = ACTPhysicsRobotTransformer().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Stage 4A ACT v2] Model parameters: {n_params/1e6:.2f}M (deterministic, zero CVAE mismatch)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    t0 = time.monotonic()
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(S_t))
        ep_loss = 0.0
        n_b = 0
        for off in range(0, len(S_t), batch_size):
            idx = perm[off : off + batch_size]
            sb, scb, ab, mb = S_t[idx].to(device), SC_t[idx].to(device), A_t[idx].to(device), M_t[idx].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(sb, scb)
                # Higher weight on immediate next 4 waypoints for razor-sharp closed-loop tracking
                w_h = torch.linspace(1.6, 0.7, CHUNK_H, device=device, dtype=pred.dtype)[None, :, None]
                loss_pos = (w_h * F.smooth_l1_loss(pred[:, :, :3], ab[:, :, :3], reduction="none", beta=0.01)).mean()
                loss_tilt = F.l1_loss(pred[:, :, 3], ab[:, :, 3])
                loss_arc = F.binary_cross_entropy_with_logits(pred[:, :, 4], ab[:, :, 4])
                loss_cur = F.l1_loss(pred[:, :, 5], ab[:, :, 5])
                sdf_pen = differentiable_sdf_loss(pred, mb)
                loss = 10.0 * loss_pos + 1.0 * loss_tilt + 0.8 * loss_arc + 2.0 * loss_cur + 0.15 * sdf_pen

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach())
            n_b += 1
        sched.step()
        avg_l = ep_loss / max(n_b, 1)
        history.append({"epoch": ep, "loss": round(avg_l, 5)})
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:2d}/{epochs} | loss={avg_l:.5f} | {time.monotonic()-t0:.1f}s", flush=True)

    train_sec = time.monotonic() - t0
    metrics, sample_vis = evaluate_closed_loop(model, eval_scenes, device)
    _save_stage4a_plot(sample_vis, metrics, history, out_dir / "stage4a_act_plot.png")
    report = {
        "version": "v2_deterministic_abs_waypoints_temporal_ensemble",
        "model_params_M": round(n_params / 1e6, 2),
        "train_chunks": len(S_t),
        "epochs": epochs,
        "train_sec": round(train_sec, 1),
        "closed_loop_eval": metrics,
        "newton_warp_ppo_baseline": {"mean_tcp_dist_mm": 52.74, "in_tol_5mm_pct": 13.22, "peak_T_K": 6447.5},
        "history": history,
    }
    torch.save(model.state_dict(), out_dir / "act_kuka_transformer_v2.pt")
    (out_dir / "act_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== STAGE 4A v2 CLOSED-LOOP ACT EVALUATION (UNSEEN SCENES) ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    return report


if __name__ == "__main__":
    train_stage4a()

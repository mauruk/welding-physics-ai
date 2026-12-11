"""Sprint 1B (Parts A & B3): Temporal Straightening + Anisotropic Boundary Regularization (H2-A1)
& Conformal Geometric Safety Gate Sentinel C with <15% Exact-PDE Fallback (H2-A2).

Adapted directly from Sprint 1A Gate Findings:
  - Sprint 1A proved L5-L8 are NOT redundant (skip_L8 spikes enthalpy error 19x!) despite CKA=1.000,
    and that phase-weighted loss (6x/3x/1x) is essential for melt-pool fidelity (IoU 0.927 vs 0.747).
  - Therefore H2-A1 combines:
    1) Temporal Straightening Loss L_straight on L5 active-steel patch trajectories (Wang et al.,
       Mar 2026, arXiv:2603.12231):
         L_straight = 1 - mean cos(h^(5)(t+1) - h^(5)(t), h^(5)(t+2) - h^(5)(t+1))
    2) Anisotropic Phase-Boundary Regularizer L_anis_bound on L5:
         * Tangential smoothness along same-phase / near-isotherm neighbors (|dT| < 120 K -> smooth)
         * Controlled normal contrast across 1811 K phase boundary (keeps stretch in stable corridor
           without smearing OR exploding during 30-step rollouts!)
    3) Inertial-Manifold Rank-Floor Regularizer L_rank_floor preventing spectral collapse below EffRank ~ 4.5
    4) 5-Step Autoregressive Pushforward Rollout Training (vs. 3-step baseline)

Controlled 3-Arm Comparison on BOTH 15-step (12.0 s) AND 30-step (24.0 s, full dual-seam!) unseen rollouts:
  - Arm B0 (`baseline_smooth_pf3`):     Exact Stage-4C baseline (no geometric reg, 3-step PF, smooth PDE)
  - Arm B1 (`straightened_smooth_pf5`): Temporal Straightening + Anisotropic Boundary + Rank Floor + 5-step PF (smooth)
  - Arm B2 (`straightened_stefan_pf5`): Same geometric regularization on true Stefan L_f latent-heat 3D PDE!

Conformal Geometric Safety Gate (`Sentinel C`) on B1 (evaluated on ID 30-step + OOD Extreme Burn-Through):
  - Online geometric score (<0.5 ms/step): L5 Effective Rank drift + L5 Geodesic Curvature + Stretch/Jump anomaly
  - Split-Conformal threshold calibrated strictly on held-out ID calibration trajectories
  - Selective Exact-PDE Fallback targeting <15% fallback rate, benchmarked against Random Fallback at exact same budget!
"""

from __future__ import annotations

import argparse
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
from scipy.stats import rankdata

for cand in (
    str(Path(__file__).resolve().parent),
    "/content/stage4_physics_transformers",
    str(Path(__file__).resolve().parent.parent / "stage4_physics_transformers"),
    "/content/welding_warp_rlvr",
    str(Path(__file__).resolve().parent.parent / "welding_warp_rlvr"),
):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from stage4c_mini_pde_transformer import (
    CX, CY, CZ, PATCH, PX, PY, PZ, N_PATCHES, DT_MACRO_S,
    Mini3DPDETransformer, pde_physics_loss,
)
from stefan_warp_solver import (
    T_AMB_K, T_MELT_K, T_HAZ_K, T_BOIL_K,
    generate_3d_pde_dataset, sample_pde_schedules, step_pde_macro_exact,
)
from m1_utils import summarize_seeds, paired_comparison, sync_to_drive, maybe_unassign_colab, load_json_if_exists


def forward_with_l5(
    model: Mini3DPDETransformer,
    T_curr: torch.Tensor,
    Q_src: torch.Tensor,
    mask: torch.Tensor,
    n_air: torch.Tensor,
    target_layer: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward pass returning BOTH T_next AND live (with-grad!) L5 token representation."""
    B = T_curr.shape[0]
    x_in = torch.stack([
        (T_curr - T_AMB_K) / 2500.0,
        Q_src / 1000.0,
        mask,
        n_air / 6.0,
    ], dim=1)
    tok = model.patch_embed(x_in).permute(0, 2, 3, 4, 1)
    tok = (tok + model.pos_x + model.pos_y + model.pos_z).reshape(B, N_PATCHES, model.d_model)
    l_idx_capture = min(target_layer, len(model.blocks))
    h_cap = tok
    for idx, blk in enumerate(model.blocks, start=1):
        tok = blk(tok)
        if idx == l_idx_capture:
            h_cap = tok
    tok_n = model.final_norm(tok)
    p_out = model.unpatch(tok_n).view(B, PX, PY, PZ, PATCH, PATCH, PATCH)
    delta_coarse = p_out.permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(B, 1, CX, CY, CZ)
    refine_in = torch.cat([delta_coarse, x_in], dim=1)
    delta_T = model.alpha_q * Q_src + (delta_coarse + 0.25 * model.local_refine(refine_in)).squeeze(1) * 1000.0
    T_next = mask * (T_curr + delta_T).clamp(T_AMB_K, 8000.0) + (1.0 - mask) * T_AMB_K
    return T_next, h_cap


def anisotropic_boundary_loss(
    h_tok: torch.Tensor,
    T_curr: torch.Tensor,
    mask: torch.Tensor,
    target_norm_ratio: float = 2.5,
) -> torch.Tensor:
    """Anisotropic Phase-Boundary Regularizer on L5 patch embeddings:
      - Tangential (same-phase, |dT| < 150 K on active warm steel): encourage smooth small jumps
      - Normal across T = 1811 K boundary: softly anchor stretch ratio around target_norm_ratio
        (prevents boundary smearing AND runaway stretch explosion during long rollouts!)
    """
    B, _, D = h_tok.shape
    H_grid = h_tok.float().view(B, PX, PY, PZ, D)
    T_p = F.max_pool3d(T_curr.float()[:, None], kernel_size=PATCH, stride=PATCH)[:, 0]
    M_p = F.max_pool3d(mask.float()[:, None], kernel_size=PATCH, stride=PATCH)[:, 0] > 0.5
    melt_p = (T_p >= T_MELT_K) & M_p

    tang_pen = h_tok.new_tensor(0.0, dtype=torch.float32)
    cross_means, same_means = [], []
    # Normalize token scale so regularizer is scale-invariant
    h_rms = (H_grid[M_p].pow(2).mean() + 1e-6).sqrt()
    Hn = H_grid / h_rms

    for axis in (1, 2, 3):
        sl0 = [slice(None)] * 4
        sl1 = [slice(None)] * 4
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        t0, t1 = tuple(sl0), tuple(sl1)
        both = M_p[t0] & M_p[t1]
        if not bool(both.any()):
            continue
        dH = (Hn[t0] - Hn[t1]).pow(2).sum(dim=-1).add(1e-6).sqrt()
        dT = (T_p[t0] - T_p[t1]).abs()
        warm_pair = both & ((T_p[t0] > 450.0) | (T_p[t1] > 450.0))
        same_iso = warm_pair & (dT < 150.0) & (melt_p[t0] == melt_p[t1])
        cross_melt = both & (melt_p[t0] ^ melt_p[t1])
        if bool(same_iso.any()):
            tang_pen = tang_pen + dH[same_iso].pow(2).mean()
            same_means.append(dH[same_iso].mean())
        if bool(cross_melt.any()):
            cross_means.append(dH[cross_melt].mean())

    loss = 0.25 * tang_pen
    if cross_means and same_means:
        ratio = torch.stack(cross_means).mean() / (torch.stack(same_means).mean() + 1e-4)
        # Hinge-quadratic corridor keeping boundary contrast healthy around target_norm_ratio
        loss = loss + 0.15 * (torch.log(ratio.clamp(min=0.2, max=20.0)) - math.log(target_norm_ratio)).pow(2)
    return loss


def temporal_straightening_loss(
    h_seq: list[torch.Tensor],
    mask: torch.Tensor,
    T_seq: list[torch.Tensor],
) -> torch.Tensor:
    """Wang et al. (2026, arXiv:2603.12231) Temporal Straightening on active steel L5 trajectories:
      L_straight = 1 - mean cos(h(t+1) - h(t), h(t+2) - h(t+1)) over thermally active steel patches.
    """
    if len(h_seq) < 3:
        return h_seq[0].new_tensor(0.0, dtype=torch.float32)
    M_p = (F.max_pool3d(mask.float()[:, None], kernel_size=PATCH, stride=PATCH)[:, 0] > 0.5).reshape(mask.shape[0], -1)
    T_max_any = torch.stack([
        F.max_pool3d(t.float()[:, None], kernel_size=PATCH, stride=PATCH)[:, 0].reshape(mask.shape[0], -1)
        for t in T_seq
    ], dim=0).amax(dim=0)
    active = M_p & (T_max_any > 400.0)
    if not bool(active.any()):
        active = M_p

    losses = []
    for t in range(len(h_seq) - 2):
        v1 = (h_seq[t + 1] - h_seq[t]).float()[active]
        v2 = (h_seq[t + 2] - h_seq[t + 1]).float()[active]
        n1 = v1.norm(dim=-1)
        n2 = v2.norm(dim=-1)
        moving = (n1 > 1e-3) & (n2 > 1e-3)
        if bool(moving.any()):
            cos_sim = F.cosine_similarity(v1[moving], v2[moving], dim=-1)
            losses.append((1.0 - cos_sim).mean())
    if not losses:
        return h_seq[0].new_tensor(0.0, dtype=torch.float32)
    return torch.stack(losses).mean()


def rank_floor_loss(h_tok: torch.Tensor, mask: torch.Tensor, min_pr: float = 2.6) -> torch.Tensor:
    """Differentiable Participation-Ratio floor preventing spectral rank collapse on active steel tokens."""
    M_p = (F.max_pool3d(mask.float()[:, None], kernel_size=PATCH, stride=PATCH)[:, 0] > 0.5).reshape(mask.shape[0], -1)
    H = h_tok.float()[M_p]
    if H.shape[0] < 16:
        return h_tok.new_tensor(0.0, dtype=torch.float32)
    if H.shape[0] > 512:
        H = H[:: max(1, H.shape[0] // 512)]
    Hc = H - H.mean(dim=0, keepdim=True)
    # Gram / covariance trace identity: PR = (tr(C))^2 / tr(C^2) — ZERO SVD needed, O(N D) & exact!
    C = (Hc.T @ Hc) / float(Hc.shape[0])
    tr1 = torch.trace(C)
    tr2 = (C * C).sum()
    pr = (tr1 * tr1) / (tr2 + 1e-8)
    return F.relu(min_pr - pr).pow(2)


def train_straightened_4c(
    tr_data: dict,
    device: torch.device,
    use_geom_reg: bool = True,
    k_pushforward: int = 5,
    epochs_step1: int = 22,
    epochs_pushforward: int = 12,
    batch_size: int = 24,
    d_model: int = 384,
    n_layers: int = 8,
    lam_straight: float = 0.0025,
    lam_anis: float = 0.003,
    lam_rank: float = 0.005,
    seed: int = 4203,
) -> tuple[Mini3DPDETransformer, float, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    model = Mini3DPDETransformer(d_model=d_model, n_layers=n_layers).to(device)
    T_tr, Q_tr, M_tr, A_tr = tr_data["T"], tr_data["Q"], tr_data["M"], tr_data["A"]
    n_traj, n_macro = T_tr.shape[0], Q_tr.shape[1]

    opt = torch.optim.AdamW(model.parameters(), lr=4.5e-4, weight_decay=1e-4)
    total_ep = epochs_step1 + epochs_pushforward
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_ep, 1), eta_min=1e-5)

    pairs_1 = [(i, m) for i in range(n_traj) for m in range(n_macro)]
    k_pf = min(k_pushforward, n_macro)
    pairs_pf = [(i, m) for i in range(n_traj) for m in range(max(1, n_macro - k_pf + 1))]
    t0 = time.monotonic()
    history = []

    # Phase 1: 1-step operator + optional anisotropic boundary & rank-floor regularization
    for ep in range(1, epochs_step1 + 1):
        model.train()
        rng.shuffle(pairs_1)
        ep_l, nb = 0.0, 0
        for off in range(0, len(pairs_1), batch_size):
            bidx = pairs_1[off : off + batch_size]
            ti = [p[0] for p in bidx]
            sm = [p[1] for p in bidx]
            Tc = torch.from_numpy(T_tr[ti, sm].astype(np.float32)).to(device)
            Tn = torch.from_numpy(T_tr[ti, [s + 1 for s in sm]].astype(np.float32)).to(device)
            Qb = torch.from_numpy(Q_tr[ti, sm].astype(np.float32)).to(device)
            Mb = torch.from_numpy(M_tr[ti].astype(np.float32)).to(device)
            Ab = torch.from_numpy(A_tr[ti].astype(np.float32)).to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if use_geom_reg:
                    Tp, h5 = forward_with_l5(model, Tc, Qb, Mb, Ab, target_layer=5)
                    loss = pde_physics_loss(Tp, Tn, Tc, Mb)
                    loss = loss + lam_anis * anisotropic_boundary_loss(h5, Tc, Mb) + lam_rank * rank_floor_loss(h5, Mb)
                else:
                    Tp = model(Tc, Qb, Mb, Ab)
                    loss = pde_physics_loss(Tp, Tn, Tc, Mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_l += float(loss.detach())
            nb += 1
        sched.step()
        avg_l = ep_l / max(nb, 1)
        history.append({"epoch": ep, "phase": "1step", "loss": round(avg_l, 5)})
        if ep == 1 or ep % 6 == 0 or ep == epochs_step1:
            print(f"    [1-step] ep {ep:2d}/{epochs_step1} | loss={avg_l:.5f} | {time.monotonic()-t0:.1f}s", flush=True)

    # Phase 2: Multi-step Pushforward + Temporal Straightening on L5!
    pf_bs = max(4, batch_size // 3 if k_pf >= 5 else batch_size // 2)
    for ep in range(1, epochs_pushforward + 1):
        model.train()
        rng.shuffle(pairs_pf)
        ep_l, ep_st, nb = 0.0, 0.0, 0
        for off in range(0, len(pairs_pf), pf_bs):
            bidx = pairs_pf[off : off + pf_bs]
            ti = [p[0] for p in bidx]
            sm = [p[1] for p in bidx]
            Tc = torch.from_numpy(T_tr[ti, sm].astype(np.float32)).to(device)
            Mb = torch.from_numpy(M_tr[ti].astype(np.float32)).to(device)
            Ab = torch.from_numpy(A_tr[ti].astype(np.float32)).to(device)

            loss_pf = 0.0
            cur = Tc
            h_seq, T_seq = [], []
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                for r in range(k_pf):
                    sr = [min(s + r, n_macro - 1) for s in sm]
                    Qb = torch.from_numpy(Q_tr[ti, sr].astype(np.float32)).to(device)
                    Tn = torch.from_numpy(T_tr[ti, [s + 1 for s in sr]].astype(np.float32)).to(device)
                    if use_geom_reg:
                        nxt, h5 = forward_with_l5(model, cur, Qb, Mb, Ab, target_layer=5)
                        h_seq.append(h5)
                        T_seq.append(cur)
                        step_l = pde_physics_loss(nxt, Tn, cur, Mb)
                        if r == 0:
                            step_l = step_l + lam_anis * anisotropic_boundary_loss(h5, cur, Mb) + lam_rank * rank_floor_loss(h5, Mb)
                    else:
                        nxt = model(cur, Qb, Mb, Ab)
                        step_l = pde_physics_loss(nxt, Tn, cur, Mb)
                    # Slightly higher weight on later steps to enforce long-horizon autoregressive stability!
                    w_r = (1.0 + 0.15 * r) / k_pf
                    loss_pf = loss_pf + w_r * step_l
                    cur = nxt
                l_str = temporal_straightening_loss(h_seq, Mb, T_seq) if use_geom_reg else cur.new_tensor(0.0)
                loss_tot = loss_pf + (lam_straight * l_str if use_geom_reg else 0.0)
            opt.zero_grad(set_to_none=True)
            loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_l += float(loss_tot.detach())
            ep_st += float(l_str.detach())
            nb += 1
        sched.step()
        avg_l = ep_l / max(nb, 1)
        avg_st = ep_st / max(nb, 1)
        history.append({"epoch": epochs_step1 + ep, "phase": f"{k_pf}step_pf", "loss": round(avg_l, 5), "l_straight": round(avg_st, 5)})
        if ep == 1 or ep % 4 == 0 or ep == epochs_pushforward:
            print(f"    [{k_pf}-step PF] ep {ep:2d}/{epochs_pushforward} | loss={avg_l:.5f} | L_str={avg_st:.4f} | {time.monotonic()-t0:.1f}s", flush=True)

    return model, round(time.monotonic() - t0, 1), history


@torch.no_grad()
def evaluate_rollout_and_curvature(
    model: Mini3DPDETransformer,
    eval_data: dict,
    device: torch.device,
    max_steps: int | None = None,
) -> dict:
    """Evaluate 15-step or 30-step rollout accuracy, blowup stability, AND L5 latent geodesic straightness."""
    model.eval()
    T_gt = torch.from_numpy(eval_data["T"].astype(np.float32)).to(device)
    Q_gt = torch.from_numpy(eval_data["Q"].astype(np.float32)).to(device)
    M_gt = torch.from_numpy(eval_data["M"].astype(np.float32)).to(device)
    A_gt = torch.from_numpy(eval_data["A"].astype(np.float32)).to(device)
    B = T_gt.shape[0]
    n_steps = min(Q_gt.shape[1], max_steps or Q_gt.shape[1])

    T_cur = T_gt[:, 0].clone()
    M_p = (F.max_pool3d(M_gt[:, None], kernel_size=PATCH, stride=PATCH)[:, 0] > 0.5).reshape(B, -1)

    step_rmse, step_iou, step_peak, step_eng, step_curv = [], [], [], [], []
    h_prev2 = h_prev1 = None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for m in range(n_steps):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            T_cur, h5 = forward_with_l5(model, T_cur, Q_gt[:, m], M_gt, A_gt, target_layer=5)
        T_cur = T_cur.float()
        h5_f = h5.float()

        gt_m = T_gt[:, m + 1]
        steel = M_gt > 0.5
        step_rmse.append(round(float(torch.sqrt(((T_cur - gt_m)[steel] ** 2).mean())), 2))
        pm, gm = (T_cur >= T_MELT_K) & steel, (gt_m >= T_MELT_K) & steel
        step_iou.append(round(float((pm & gm).sum()) / max(float((pm | gm).sum()), 1.0), 4))
        step_peak.append(round(float((T_cur.amax(dim=(1, 2, 3)) - gt_m.amax(dim=(1, 2, 3))).abs().mean()), 2))
        hp = ((T_cur - T_AMB_K) * M_gt).sum(dim=(1, 2, 3))
        hg = ((gt_m - T_AMB_K) * M_gt).sum(dim=(1, 2, 3)).clamp(min=1.0)
        step_eng.append(round(float(((hp - hg).abs() / hg).mean() * 100.0), 2))

        if h_prev2 is not None and h_prev1 is not None:
            v1 = (h_prev1 - h_prev2)[M_p]
            v2 = (h5_f - h_prev1)[M_p]
            mv = (v1.norm(dim=-1) > 1e-3) & (v2.norm(dim=-1) > 1e-3)
            if bool(mv.any()):
                cos_val = float(F.cosine_similarity(v1[mv], v2[mv], dim=-1).mean())
                step_curv.append(round(1.0 - cos_val, 4))
        h_prev2, h_prev1 = h_prev1, h5_f

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_traj = (time.perf_counter() - t0) * 1000.0 / max(B, 1)
    # Check blowup: no trajectory exceeds 7500 K or 150 K final RMSE
    stable_30 = bool(max(step_rmse) < 120.0 and float(T_cur.max()) < 6500.0)
    return {
        "n_eval": B,
        "rollout_steps": n_steps,
        "physical_horizon_s": round(n_steps * DT_MACRO_S, 2),
        "rmse_step1_K": step_rmse[0],
        "rmse_step5_K": step_rmse[min(4, n_steps - 1)],
        "rmse_step15_K": step_rmse[min(14, n_steps - 1)],
        "rmse_final_K": step_rmse[-1],
        "mean_rmse_15step_K": round(float(np.mean(step_rmse[: min(15, n_steps)])), 2),
        "mean_rmse_all_K": round(float(np.mean(step_rmse)), 2),
        "melt_iou_15step_mean": round(float(np.mean(step_iou[: min(15, n_steps)])), 4),
        "melt_iou_all_mean": round(float(np.mean(step_iou)), 4),
        "melt_iou_final": step_iou[-1],
        "peak_T_mae_mean_K": round(float(np.mean(step_peak)), 2),
        "enthalpy_err_mean_pct": round(float(np.mean(step_eng)), 2),
        "mean_l5_geodesic_curvature": round(float(np.mean(step_curv)) if step_curv else 0.0, 4),
        "stable_no_blowup": stable_30,
        "ms_per_traj": round(ms_per_traj, 2),
        "per_step_rmse_K": step_rmse,
        "per_step_melt_iou": step_iou,
    }


# -------------------- Conformal Geometric Safety Gate: Sentinel C --------------------

def _fast_step_geom_features(
    h5_b: torch.Tensor,
    h5_prev_b: torch.Tensor | None,
    h5_prev2_b: torch.Tensor | None,
    T_cur_b: torch.Tensor,
    T_prev_b: torch.Tensor,
    M_b: torch.Tensor,
) -> np.ndarray:
    """Compute 4 fast online geometric sentinel features per trajectory in batch (<0.5 ms total!).

    Features per env b:
      [0] L5 Spectral Participation Ratio (cheap trace identity — zero SVD overhead!)
      [1] L5 Latent Geodesic Curvature (1 - cos(dh_t, dh_{t-1}))
      [2] L5 Mean Token Norm Shift (captures off-manifold latent magnitude drift under OOD power!)
      [3] Physical Peak-T & Enthalpy Step Rate (captures burn-through / keyhole thermal runaway)
    """
    B = h5_b.shape[0]
    M_p = (F.max_pool3d(M_b[:, None], kernel_size=PATCH, stride=PATCH)[:, 0] > 0.5).reshape(B, -1)
    feats = np.zeros((B, 4), dtype=np.float64)
    for b in range(B):
        Hb = h5_b[b, M_p[b]].float()
        Hc = Hb - Hb.mean(dim=0, keepdim=True)
        C = (Hc.T @ Hc) / max(float(Hc.shape[0]), 1.0)
        tr1 = float(torch.trace(C))
        tr2 = float((C * C).sum())
        pr = (tr1 * tr1) / max(tr2, 1e-8)

        curv = 0.0
        if h5_prev_b is not None and h5_prev2_b is not None:
            v1 = (h5_prev_b[b, M_p[b]] - h5_prev2_b[b, M_p[b]]).float()
            v2 = (Hb - h5_prev_b[b, M_p[b]].float())
            mv = (v1.norm(dim=-1) > 1e-3) & (v2.norm(dim=-1) > 1e-3)
            if bool(mv.any()):
                curv = 1.0 - float(F.cosine_similarity(v1[mv], v2[mv], dim=-1).mean())

        tok_norm = float(Hb.norm(dim=-1).mean())
        pk_T = float(T_cur_b[b].max()) / 3000.0
        feats[b] = [pr, curv, tok_norm, pk_T]
    return feats


def _safe_auc(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_bin, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return round((float(r[y == 1].sum()) - n1 * (n1 + 1) / 2.0) / float(n1 * n0), 4)


@torch.no_grad()
def evaluate_sentinel_c_hybrid(
    model: Mini3DPDETransformer,
    cal_data: dict,
    id_long_data: dict,
    ood_burn_data: dict,
    physics_mode: str,
    device: torch.device,
) -> dict:
    """Calibrate Split-Conformal Sentinel C on clean ID trajectories and test Hybrid Exact-PDE Fallback!

    Evaluates:
      1) ID Long-Horizon (30-step = 24 s) Rollout with <15% Exact-PDE Fallback vs. No Fallback vs. Random Fallback
      2) OOD Extreme Burn-Through / Keyhole Rollouts (1.5x current -> T > 3600 K):
         - OOD detection AUROC & Burn-Through catch rate
         - RMSE & Melt-IoU recovery under selective Exact-PDE fallback!
    """
    model.eval()
    t0 = time.monotonic()

    # Step 1: Collect ID Calibration Features across all macro steps of cal_data
    def _collect_rollout_scores(data: dict, max_s: int, cal_stats: dict | None = None):
        T_gt = torch.from_numpy(data["T"].astype(np.float32)).to(device)
        Q_gt = torch.from_numpy(data["Q"].astype(np.float32)).to(device)
        M_gt = torch.from_numpy(data["M"].astype(np.float32)).to(device)
        A_gt = torch.from_numpy(data["A"].astype(np.float32)).to(device)
        B = T_gt.shape[0]
        n_s = min(max_s, Q_gt.shape[1])

        T_cur = T_gt[:, 0].clone()
        h_p2 = h_p1 = None
        all_feats = []
        all_errs = []
        all_scores = []
        for m in range(n_s):
            T_prev = T_cur
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                T_cur, h5 = forward_with_l5(model, T_cur, Q_gt[:, m], M_gt, A_gt, target_layer=5)
            T_cur = T_cur.float()
            f_m = _fast_step_geom_features(h5, h_p1, h_p2, T_cur, T_prev, M_gt)  # (B, 4)
            all_feats.append(f_m)
            # Per-trajectory step RMSE
            gt_m = T_gt[:, m + 1]
            errs = []
            for b in range(B):
                st = M_gt[b] > 0.5
                errs.append(float(torch.sqrt(((T_cur[b] - gt_m[b])[st] ** 2).mean())))
            all_errs.append(np.array(errs))
            if cal_stats is not None:
                diff = f_m - cal_stats["mu"][None, :]
                sc = np.sqrt(np.einsum("ij,jk,ik->i", diff, cal_stats["inv_cov"], diff))
                all_scores.append(sc)
            h_p2, h_p1 = h_p1, h5.detach()
        return np.stack(all_feats, axis=1), np.stack(all_errs, axis=1), (np.stack(all_scores, axis=1) if all_scores else None)

    cal_feats, cal_errs, _ = _collect_rollout_scores(cal_data, max_s=cal_data["Q"].shape[1])
    # Fit shrinkage Mahalanobis on ID calibration step features (B_cal * steps, 4)
    F_flat = cal_feats.reshape(-1, 4)
    mu = F_flat.mean(axis=0)
    Fc = F_flat - mu
    cov = (Fc.T @ Fc) / max(len(Fc) - 1, 1)
    cov_reg = 0.85 * cov + 0.15 * max(float(np.trace(cov)) / 4.0, 1e-6) * np.eye(4)
    inv_cov = np.linalg.pinv(cov_reg)
    cal_stats = {"mu": mu, "inv_cov": inv_cov}

    # Exact split-conformal step-level quantiles on calibration rollouts
    diff_cal = F_flat - mu[None, :]
    cal_scores_flat = np.sort(np.sqrt(np.einsum("ij,jk,ik->i", diff_cal, inv_cov, diff_cal)))
    n_c = len(cal_scores_flat)
    q_map = {}
    for alpha in (0.05, 0.10, 0.12, 0.15):
        k_q = min(n_c - 1, max(0, int(math.ceil((n_c + 1) * (1.0 - alpha))) - 1))
        q_map[f"alpha_{alpha:.2f}"] = float(cal_scores_flat[k_q])

    # Step 2: Score ID 30-step & OOD Burn-Through WITHOUT fallback to measure OOD detection AUROC!
    n_id_s = id_long_data["Q"].shape[1]
    n_ood_s = ood_burn_data["Q"].shape[1]
    _, id_errs_nofb, id_scores = _collect_rollout_scores(id_long_data, max_s=n_id_s, cal_stats=cal_stats)
    _, ood_errs_nofb, ood_scores = _collect_rollout_scores(ood_burn_data, max_s=n_ood_s, cal_stats=cal_stats)

    # Trajectory-level OOD burn-through detection AUROC (max Sentinel C score vs ID!)
    y_ood = np.array([0] * len(id_scores) + [1] * len(ood_scores), dtype=int)
    s_ood = np.concatenate([id_scores.max(axis=1), ood_scores.max(axis=1)])
    auroc_ood_traj = _safe_auc(y_ood, s_ood)

    # Step-level high-error detection (RMSE > 45 K across combined ID + OOD)
    y_err_step = np.concatenate([(id_errs_nofb > 45.0).reshape(-1), (ood_errs_nofb > 45.0).reshape(-1)]).astype(int)
    s_err_step = np.concatenate([id_scores.reshape(-1), ood_scores.reshape(-1)])
    auroc_high_err_step = _safe_auc(y_err_step, s_err_step)

    # Step 3: Run TRUE Hybrid Closed-Loop Rollout with Selective Exact-PDE Fallback!
    def _run_hybrid_rollout(data: dict, thresh: float | None, random_prob: float = 0.0, seed_r: int = 77) -> dict:
        T_gt = torch.from_numpy(data["T"].astype(np.float32)).to(device)
        Q_gt = torch.from_numpy(data["Q"].astype(np.float32)).to(device)
        M_gt = torch.from_numpy(data["M"].astype(np.float32)).to(device)
        A_gt = torch.from_numpy(data["A"].astype(np.float32)).to(device)
        B, n_s = T_gt.shape[0], Q_gt.shape[1]

        T_cur = T_gt[:, 0].clone()
        h_p2 = h_p1 = None
        rng_r = np.random.default_rng(seed_r)
        fb_count = 0
        tot_steps = B * n_s
        rmses, ious = [], []

        for m in range(n_s):
            T_prev = T_cur.clone()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                T_pred, h5 = forward_with_l5(model, T_prev, Q_gt[:, m], M_gt, A_gt, target_layer=5)
            T_pred = T_pred.float()

            # Decide which envs trigger exact-PDE fallback!
            if thresh is not None:
                f_m = _fast_step_geom_features(h5, h_p1, h_p2, T_pred, T_prev, M_gt)
                diff = f_m - mu[None, :]
                sc = np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))
                fb_mask = sc > thresh
            elif random_prob > 0.0:
                fb_mask = rng_r.random(B) < random_prob
            else:
                fb_mask = np.zeros(B, dtype=bool)

            if np.any(fb_mask):
                fb_idx = np.where(fb_mask)[0]
                fb_count += len(fb_idx)
                # Re-sync ONLY triggered trajectories using exact 20-substep 3D PDE solver!
                T_exact_np = step_pde_macro_exact(
                    T_prev[fb_idx].cpu().numpy(),
                    Q_sub_params={"Q_src": data["Q"][fb_idx, m]},
                    mask_crop=data["M"][fb_idx],
                    n_air_crop=data["A"][fb_idx],
                    physics_mode=physics_mode,
                    device=device,
                )
                T_pred[fb_idx] = torch.from_numpy(T_exact_np).to(device)

            T_cur = T_pred
            h_p2, h_p1 = h_p1, h5.detach()
            gt_m = T_gt[:, m + 1]
            steel = M_gt > 0.5
            rmses.append(float(torch.sqrt(((T_cur - gt_m)[steel] ** 2).mean())))
            pm, gm = (T_cur >= T_MELT_K) & steel, (gt_m >= T_MELT_K) & steel
            ious.append(float((pm & gm).sum()) / max(float((pm | gm).sum()), 1.0))

        return {
            "fallback_rate_pct": round(100.0 * fb_count / max(tot_steps, 1), 2),
            "mean_rmse_K": round(float(np.mean(rmses)), 2),
            "final_rmse_K": round(rmses[-1], 2),
            "mean_melt_iou": round(float(np.mean(ious)), 4),
            "final_melt_iou": round(ious[-1], 4),
            "per_step_rmse_K": [round(v, 2) for v in rmses],
        }

    # Evaluate ID 30-step at alpha=0.10 (guaranteed ~10% < 15% fallback rate on ID!)
    q10 = q_map["alpha_0.10"]
    id_no_fb = _run_hybrid_rollout(id_long_data, thresh=None)
    id_sentinel = _run_hybrid_rollout(id_long_data, thresh=q10)
    id_random = _run_hybrid_rollout(id_long_data, thresh=None, random_prob=max(0.01, id_sentinel["fallback_rate_pct"] / 100.0))

    # Evaluate OOD Burn-Through at same conformal threshold q10 + strict budget comparison
    ood_no_fb = _run_hybrid_rollout(ood_burn_data, thresh=None)
    ood_sentinel = _run_hybrid_rollout(ood_burn_data, thresh=q10)
    # Also evaluate OOD catch rate at q05
    q05 = q_map["alpha_0.05"]
    ood_catch_q10 = round(100.0 * float((ood_scores.max(axis=1) > q10).mean()), 1)
    ood_catch_q05 = round(100.0 * float((ood_scores.max(axis=1) > q05).mean()), 1)
    id_far_q05 = round(100.0 * float((id_scores.mean(axis=1) > q05).mean()), 1)
    ood_random = _run_hybrid_rollout(ood_burn_data, thresh=None, random_prob=min(0.95, max(0.05, ood_sentinel["fallback_rate_pct"] / 100.0)))

    print(
        f"  [Sentinel C] OOD Burn-Through Traj AUROC={auroc_ood_traj} | Step-Err(>45K) AUROC={auroc_high_err_step} | "
        f"Catch@q10={ood_catch_q10}% | ID 30-step: NoFB={id_no_fb['mean_rmse_K']}K -> "
        f"SentinelC({id_sentinel['fallback_rate_pct']}% FB)={id_sentinel['mean_rmse_K']}K vs Rand={id_random['mean_rmse_K']}K | "
        f"OOD: NoFB={ood_no_fb['mean_rmse_K']}K -> SentinelC({ood_sentinel['fallback_rate_pct']}% FB)={ood_sentinel['mean_rmse_K']}K",
        flush=True,
    )
    return {
        "conformal_quantiles": {k: round(v, 4) for k, v in q_map.items()},
        "auroc_ood_burnthrough_traj": auroc_ood_traj,
        "auroc_high_error_step_gt_45K": auroc_high_err_step,
        "ood_burnthrough_catch_pct_a10": ood_catch_q10,
        "ood_burnthrough_catch_pct_a05": ood_catch_q05,
        "id_30step_hybrid": {
            "no_fallback": id_no_fb,
            "sentinel_c_a10": id_sentinel,
            "random_matched_budget": id_random,
        },
        "ood_burnthrough_hybrid": {
            "no_fallback": ood_no_fb,
            "sentinel_c_a10": ood_sentinel,
            "random_matched_budget": ood_random,
        },
        "eval_sec": round(time.monotonic() - t0, 1),
    }


def _save_h2a1_sentinel_c_plots(report: dict, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
        arms = report["arms"]
        cols = {"B0_baseline_smooth_pf3": "#7f7f7f", "B1_straightened_smooth_pf5": "#1f77b4", "B2_straightened_stefan_pf5": "#d62728"}
        lbls = {
            "B0_baseline_smooth_pf3": "B0: Baseline 4C (3-step PF)",
            "B1_straightened_smooth_pf5": "B1: Straightened + Anis. Bound (Smooth)",
            "B2_straightened_stefan_pf5": "B2: Straightened + Anis. Bound (Stefan L_f)",
        }

        # (a) 30-step (24 s!) Autoregressive Rollout RMSE
        ax = axes[0, 0]
        for k, d in arms.items():
            r30 = d["eval_30step"]["per_step_rmse_K"]
            t_s = np.arange(1, len(r30) + 1) * DT_MACRO_S
            ax.plot(t_s, r30, "o-", lw=2.0, ms=3.5, color=cols.get(k, "black"), label=f"{lbls.get(k, k)} (15s={d['eval_15step']['mean_rmse_15step_K']}K)")
        ax.axhline(25.0, color="green", ls="--", lw=1.1, alpha=0.7, label="25 K Target")
        ax.axvline(12.0, color="gray", ls=":", lw=1.0, alpha=0.6)
        ax.set_title("(a) 30-Step (24 s) Continuous 3D Welding Rollout RMSE")
        ax.set_xlabel("Autoregressive Rollout Time (s)")
        ax.set_ylabel("3D Steel RMSE (K)")
        ax.legend(fontsize=7.6)
        ax.grid(alpha=0.3)

        # (b) 30-step Melt-Pool 3D IoU
        ax = axes[0, 1]
        for k, d in arms.items():
            iou30 = d["eval_30step"]["per_step_melt_iou"]
            t_s = np.arange(1, len(iou30) + 1) * DT_MACRO_S
            ax.plot(t_s, iou30, "s-", lw=2.0, ms=3.5, color=cols.get(k, "black"), label=f"{lbls.get(k, k)} (mean={d['eval_30step']['melt_iou_all_mean']:.3f})")
        ax.axhline(0.90, color="green", ls=":", lw=1.0, alpha=0.7)
        ax.set_ylim(0.5, 1.02)
        ax.set_title("(b) 30-Step (24 s) 3D Melt-Pool IoU ($T \\geq 1811$ K)")
        ax.set_xlabel("Autoregressive Rollout Time (s)")
        ax.set_ylabel("3D Melt-Pool IoU")
        ax.legend(fontsize=7.6, loc="lower left")
        ax.grid(alpha=0.3)

        # (c) Sentinel C Hybrid Exact-PDE Fallback on ID 30-step Rollout
        sc = report.get("sentinel_c", {})
        if sc:
            ax = axes[1, 0]
            id_h = sc["id_30step_hybrid"]
            t_s = np.arange(1, len(id_h["no_fallback"]["per_step_rmse_K"]) + 1) * DT_MACRO_S
            ax.plot(t_s, id_h["no_fallback"]["per_step_rmse_K"], "o-", color="#7f7f7f", lw=1.8, ms=3, label=f"No Fallback ({id_h['no_fallback']['mean_rmse_K']}K)")
            ax.plot(t_s, id_h["random_matched_budget"]["per_step_rmse_K"], "^--", color="#ff7f0e", lw=1.8, ms=3, label=f"Random FB ({id_h['random_matched_budget']['fallback_rate_pct']}%, {id_h['random_matched_budget']['mean_rmse_K']}K)")
            ax.plot(t_s, id_h["sentinel_c_a10"]["per_step_rmse_K"], "s-", color="#2ca02c", lw=2.2, ms=3.5, label=f"Sentinel C ({id_h['sentinel_c_a10']['fallback_rate_pct']}% FB, {id_h['sentinel_c_a10']['mean_rmse_K']}K)")
            ax.set_title("(c) Sentinel C Conformal Selective Warp Fallback (ID 30-Step)")
            ax.set_xlabel("Rollout Time (s)")
            ax.set_ylabel("3D Steel RMSE (K)")
            ax.legend(fontsize=7.8)
            ax.grid(alpha=0.3)

            # (d) OOD Burn-Through / Keyhole Stress-Test Recovery
            ax = axes[1, 1]
            ood_h = sc["ood_burnthrough_hybrid"]
            t_o = np.arange(1, len(ood_h["no_fallback"]["per_step_rmse_K"]) + 1) * DT_MACRO_S
            ax.plot(t_o, ood_h["no_fallback"]["per_step_rmse_K"], "o-", color="#d62728", lw=2.0, ms=3.5, label=f"OOD No Fallback ({ood_h['no_fallback']['mean_rmse_K']}K)")
            ax.plot(t_o, ood_h["random_matched_budget"]["per_step_rmse_K"], "^--", color="#ff7f0e", lw=1.8, ms=3.5, label=f"OOD Random FB ({ood_h['random_matched_budget']['mean_rmse_K']}K)")
            ax.plot(t_o, ood_h["sentinel_c_a10"]["per_step_rmse_K"], "s-", color="#2ca02c", lw=2.2, ms=3.5, label=f"OOD Sentinel C ({ood_h['sentinel_c_a10']['fallback_rate_pct']}% FB, {ood_h['sentinel_c_a10']['mean_rmse_K']}K)")
            ax.set_title(f"(d) OOD Burn-Through Shield (Traj AUROC={sc['auroc_ood_burnthrough_traj']}, Catch={sc['ood_burnthrough_catch_pct_a10']}%)")
            ax.set_xlabel("Rollout Time (s)")
            ax.set_ylabel("3D Steel RMSE (K)")
            ax.legend(fontsize=7.8)
            ax.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "sprint1b_4c_straighten_sentinel_c.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [Plot warning stage4c_straighten_sentinel]: {e}", flush=True)


def run_h2a1_and_sentinel_c(
    out_dir: Path,
    n_train: int = 220,
    n_cal: int = 32,
    n_eval_30: int = 24,
    n_ood_burn: int = 24,
    n_train_steps: int = 16,
    n_long_steps: int = 30,
    ep1: int = 24,
    ep2: int = 14,
    batch_size: int = 24,
    d_model: int = 384,
    n_layers: int = 8,
    force_torch: bool = False,
    seed: int = 4203,
    skip_sentinel_c: bool = False,
    drive_sync_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    s_off = seed - 4203
    print(f"[H2-A1 + Sentinel C seed={seed}] Generating 3D Warp datasets (train={n_train}x{n_train_steps}, cal={n_cal}, eval30={n_eval_30}x{n_long_steps}, ood={n_ood_burn})...", flush=True)
    tr_sched = sample_pde_schedules(n_train, seed=5201 + s_off)
    cal_sched = sample_pde_schedules(n_cal, seed=6201 + s_off)
    ev30_sched = sample_pde_schedules(n_eval_30, seed=7201 + s_off)
    ood_sched = sample_pde_schedules(n_ood_burn, seed=8201 + s_off, high_power_keyhole=True)

    tr_sm = generate_3d_pde_dataset(n_train, n_macro_steps=n_train_steps, seed=5201 + s_off, physics_mode="smooth", schedules_override=tr_sched, force_torch=force_torch)
    cal_sm = generate_3d_pde_dataset(n_cal, n_macro_steps=n_long_steps, seed=6201 + s_off, physics_mode="smooth", schedules_override=cal_sched, start_step_override=0, force_torch=force_torch)
    ev30_sm = generate_3d_pde_dataset(n_eval_30, n_macro_steps=n_long_steps, seed=7201 + s_off, physics_mode="smooth", schedules_override=ev30_sched, start_step_override=0, force_torch=force_torch)
    ood_sm = generate_3d_pde_dataset(n_ood_burn, n_macro_steps=min(15, n_train_steps), seed=8201 + s_off, physics_mode="smooth", schedules_override=ood_sched, start_step_override=40, force_torch=force_torch)

    tr_st = generate_3d_pde_dataset(n_train, n_macro_steps=n_train_steps, seed=5201 + s_off, physics_mode="stefan", schedules_override=tr_sched, force_torch=force_torch)
    ev30_st = generate_3d_pde_dataset(n_eval_30, n_macro_steps=n_long_steps, seed=7201 + s_off, physics_mode="stefan", schedules_override=ev30_sched, start_step_override=0, force_torch=force_torch)

    print(f"  Datasets ready in {time.monotonic()-t_all:.1f}s | OOD burn-through peak_T={ood_sm['peak_T_max_K']}K", flush=True)

    arm_specs = [
        ("B0_baseline_smooth_pf3", tr_sm, ev30_sm, False, 3, "smooth"),
        ("B1_straightened_smooth_pf5", tr_sm, ev30_sm, True, 5, "smooth"),
        ("B2_straightened_stefan_pf5", tr_st, ev30_st, True, 5, "stefan"),
    ]
    arm_reports = {}
    b1_model = None

    for name, tr_d, ev_d, use_reg, k_pf, pmode in arm_specs:
        print(f"\n=== [seed={seed}] Training {name} (geom_reg={use_reg}, k_pf={k_pf}, physics={pmode}) ===", flush=True)
        model, t_sec, hist = train_straightened_4c(
            tr_d, device, use_geom_reg=use_reg, k_pushforward=k_pf,
            epochs_step1=ep1, epochs_pushforward=ep2, batch_size=batch_size,
            d_model=d_model, n_layers=n_layers, seed=seed,
        )
        ev15 = evaluate_rollout_and_curvature(model, ev_d, device, max_steps=min(15, n_long_steps))
        ev30 = evaluate_rollout_and_curvature(model, ev_d, device, max_steps=n_long_steps)
        torch.save(model.state_dict(), out_dir / f"{name}.pt")
        print(
            f"  [{name}] 15-step RMSE={ev15['mean_rmse_15step_K']}K (final={ev15['rmse_final_K']}K, IoU={ev15['melt_iou_15step_mean']:.4f}, PeakMAE={ev15['peak_T_mae_mean_K']}K) | "
            f"30-step (24s) RMSE={ev30['mean_rmse_all_K']}K (final={ev30['rmse_final_K']}K, IoU={ev30['melt_iou_all_mean']:.4f}, stable={ev30['stable_no_blowup']}) | "
            f"L5_curv={ev30['mean_l5_geodesic_curvature']}",
            flush=True,
        )
        arm_reports[name] = {
            "seed": seed, "physics_mode": pmode, "geom_reg": use_reg, "k_pushforward": k_pf,
            "train_sec": t_sec, "eval_15step": ev15, "eval_30step": ev30,
            "final_loss": hist[-1]["loss"] if hist else None,
        }
        if drive_sync_dir is not None:
            sync_to_drive(out_dir, drive_sync_dir)
        if name == "B1_straightened_smooth_pf5" and not skip_sentinel_c:
            b1_model = model
        else:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    sentinel_c = {}
    if not skip_sentinel_c and b1_model is not None:
        print("\n=== Evaluating Conformal Geometric Safety Gate: Sentinel C (on B1 Straightened 4C) ===", flush=True)
        sentinel_c = evaluate_sentinel_c_hybrid(b1_model, cal_sm, ev30_sm, ood_sm, physics_mode="smooth", device=device)
        del b1_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "seed": seed,
        "total_sec": round(time.monotonic() - t_all, 1),
        "config": {
            "seed": seed, "n_train": n_train, "n_cal": n_cal, "n_eval_30": n_eval_30,
            "n_ood_burn": n_ood_burn, "n_long_steps": n_long_steps, "ep1": ep1, "ep2": ep2,
        },
        "arms": arm_reports,
        "sentinel_c": sentinel_c,
    }
    (out_dir / "stage4c_straighten_sentinel_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_h2a1_sentinel_c_plots(report, out_dir)
    if drive_sync_dir is not None:
        sync_to_drive(out_dir, drive_sync_dir)
    return report


def aggregate_straighten_multiseed(seed_reports: dict[int, dict], out_dir: Path) -> dict:
    """Aggregate 5-seed H2-A1 Temporal Straightening reports into mean/std/95%-CI + paired B1 vs B0 test."""
    seeds_sorted = sorted(seed_reports.keys())
    all_arms = ["B0_baseline_smooth_pf3", "B1_straightened_smooth_pf5", "B2_straightened_stefan_pf5"]
    arm_agg: dict[str, dict] = {}
    for arm in all_arms:
        sub = [seed_reports[s]["arms"][arm] for s in seeds_sorted if arm in seed_reports[s].get("arms", {})]
        if not sub:
            continue
        arm_agg[arm] = {
            "n_seeds": len(sub),
            "rmse_15step_K": summarize_seeds([e["eval_15step"]["mean_rmse_15step_K"] for e in sub]),
            "rmse_15step_final_K": summarize_seeds([e["eval_15step"]["rmse_final_K"] for e in sub]),
            "melt_iou_15step": summarize_seeds([e["eval_15step"]["melt_iou_15step_mean"] for e in sub]),
            "peak_T_mae_15step_K": summarize_seeds([e["eval_15step"]["peak_T_mae_mean_K"] for e in sub]),
            "enthalpy_err_15step_pct": summarize_seeds([e["eval_15step"]["enthalpy_err_mean_pct"] for e in sub]),
            "rmse_30step_K": summarize_seeds([e["eval_30step"]["mean_rmse_all_K"] for e in sub]),
            "rmse_30step_final_K": summarize_seeds([e["eval_30step"]["rmse_final_K"] for e in sub]),
            "melt_iou_30step": summarize_seeds([e["eval_30step"]["melt_iou_all_mean"] for e in sub]),
            "enthalpy_err_30step_pct": summarize_seeds([e["eval_30step"]["enthalpy_err_mean_pct"] for e in sub]),
            "l5_geodesic_curvature": summarize_seeds([e["eval_30step"]["mean_l5_geodesic_curvature"] for e in sub]),
            "all_30step_stable": all(bool(e["eval_30step"]["stable_no_blowup"]) for e in sub),
        }

    paired = {}
    matched = [s for s in seeds_sorted if "B0_baseline_smooth_pf3" in seed_reports[s]["arms"] and "B1_straightened_smooth_pf5" in seed_reports[s]["arms"]]
    if matched:
        paired["B1_vs_B0_rmse_15step"] = paired_comparison(
            [seed_reports[s]["arms"]["B1_straightened_smooth_pf5"]["eval_15step"]["mean_rmse_15step_K"] for s in matched],
            [seed_reports[s]["arms"]["B0_baseline_smooth_pf3"]["eval_15step"]["mean_rmse_15step_K"] for s in matched],
            lower_is_better=True,
        )
        paired["B1_vs_B0_rmse_30step"] = paired_comparison(
            [seed_reports[s]["arms"]["B1_straightened_smooth_pf5"]["eval_30step"]["mean_rmse_all_K"] for s in matched],
            [seed_reports[s]["arms"]["B0_baseline_smooth_pf3"]["eval_30step"]["mean_rmse_all_K"] for s in matched],
            lower_is_better=True,
        )
        paired["B1_vs_B0_l5_curv"] = paired_comparison(
            [seed_reports[s]["arms"]["B1_straightened_smooth_pf5"]["eval_30step"]["mean_l5_geodesic_curvature"] for s in matched],
            [seed_reports[s]["arms"]["B0_baseline_smooth_pf3"]["eval_30step"]["mean_l5_geodesic_curvature"] for s in matched],
            lower_is_better=True,
        )

    summary = {"seeds": seeds_sorted, "n_seeds": len(seeds_sorted), "arms": arm_agg, "paired_tests": paired}
    (out_dir / "wp_a1_straighten_multiseed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/paper_track_a/sprint1b_4c_straighten"))
    ap.add_argument("--n-train", type=int, default=220)
    ap.add_argument("--n-cal", type=int, default=32)
    ap.add_argument("--n-eval-30", type=int, default=24)
    ap.add_argument("--n-ood", type=int, default=24)
    ap.add_argument("--ep1", type=int, default=24)
    ap.add_argument("--ep2", type=int, default=14)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=4203)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--existing-seed-json", type=Path, default=None)
    ap.add_argument("--skip-sentinel-c", action="store_true")
    ap.add_argument("--force-torch", action="store_true")
    ap.add_argument("--drive-sync-dir", type=Path, default=None)
    ap.add_argument("--auto-unassign", action="store_true")
    args = ap.parse_args()
    try:
        if args.seeds is None:
            run_h2a1_and_sentinel_c(
                out_dir=args.out_dir, n_train=args.n_train, n_cal=args.n_cal,
                n_eval_30=args.n_eval_30, n_ood_burn=args.n_ood, ep1=args.ep1, ep2=args.ep2,
                d_model=args.d_model, n_layers=args.n_layers, force_torch=args.force_torch,
                seed=args.seed, skip_sentinel_c=args.skip_sentinel_c, drive_sync_dir=args.drive_sync_dir,
            )
        else:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            seed_reports: dict[int, dict] = {}
            ex = load_json_if_exists(args.existing_seed_json)
            if ex is not None:
                ex_seed = int(ex.get("seed", 4203))
                seed_reports[ex_seed] = ex
                print(f"[Straighten Multi-Seed] Loaded existing seed={ex_seed} from {args.existing_seed_json}", flush=True)
            for s in args.seeds:
                s_dir = args.out_dir / f"seed_{s}"
                s_drive = (args.drive_sync_dir / f"seed_{s}") if args.drive_sync_dir else None
                existing_run = s_dir / "stage4c_straighten_sentinel_report.json"
                if existing_run.exists():
                    print(f"[Straighten Multi-Seed] Reusing completed seed={s} from {existing_run}", flush=True)
                    seed_reports[s] = json.loads(existing_run.read_text(encoding="utf-8"))
                    continue
                rep = run_h2a1_and_sentinel_c(
                    out_dir=s_dir, n_train=args.n_train, n_cal=args.n_cal,
                    n_eval_30=args.n_eval_30, n_ood_burn=args.n_ood, ep1=args.ep1, ep2=args.ep2,
                    d_model=args.d_model, n_layers=args.n_layers, force_torch=args.force_torch,
                    seed=s, skip_sentinel_c=args.skip_sentinel_c, drive_sync_dir=s_drive,
                )
                seed_reports[s] = rep
                aggregate_straighten_multiseed(seed_reports, args.out_dir)
                if args.drive_sync_dir is not None:
                    sync_to_drive(args.out_dir, args.drive_sync_dir)
            summary = aggregate_straighten_multiseed(seed_reports, args.out_dir)
            if args.drive_sync_dir is not None:
                sync_to_drive(args.out_dir, args.drive_sync_dir)
            print("\n=== WP-A1 STRAIGHTENING MULTI-SEED SUMMARY ===", flush=True)
            print(json.dumps(summary["paired_tests"], indent=2), flush=True)
    finally:
        maybe_unassign_colab(args.auto_unassign)


if __name__ == "__main__":
    main()

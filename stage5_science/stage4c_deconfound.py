"""Sprint 1A (Part A): 2x2 Stefan Thermodynamic Boundary Deconfounding + 5D-Attractor Anatomy + L5-L8 Knockout.

Scientifically open-ended, pre-registered falsification study of Stage 4C's observed 6.60x
boundary stretch at T = 1811 K, 86.7% -> 40.0% melt linear probe recall drop, and L5-L8
Effective Rank = 4.93 plateau:

1) Full 2x2 Factorial Matrix (+ Dual-Stratification Keyhole Arm A4):
   - A0 (smooth_phase6x):        Smooth Goldak PDE + Phase-weighted loss (6x/3x/1x) [Stage 4C repro]
   - A1 (smooth_uniform1x):      Smooth Goldak PDE + Uniform loss (1x/1x/1x) [Pure-Physics Control]
   - A2 (stefan_uniform1x):      Stefan Enthalpy PDE (L_f=2.7e5 J/kg, k:30->45) + Uniform loss [H-TB1]
   - A3 (stefan_phase6x):        Stefan Enthalpy PDE + Phase-weighted loss (6x/3x/1x) [2x2 interaction]
   - A4 (stefan_keyhole_unif1x): Stefan + Keyhole vaporization (3134 K) + Uniform loss [H-TB2]

2) Three Independent Pullback / Boundary Stretch Measures (B_probe = 64 unseen trajectories):
   - Raw Euclidean spatial stretch across T_c (apples-to-apples continuity with Stage 4C)
   - Gradient-normalized spatial pullback stretch Sigma_PB^(l)(T_c) across 13 isotherms [600..3300 K]
     tested against an Anisotropy-Preserving Gaussian Null (100 covariance-matched resamples!)
   - Exact Hutchinson Autograd Pullback Metric Tensor diagonal G_PB^(l)(T) = sqrt(E[||dH^(l)/dT||_F^2])
     free of positional embeddings and spatial |grad T| confounding!

3) Recall-Paradox Resolution & State-to-Operator Rotation (B_probe = 64):
   - Static 3-phase Ridge probe (Cold / HAZ / Melt) with exact test melt count (>100 patches)
   - Dynamic sign(Delta T) linear probe (melting front vs. solidifying tail, all warm & melt-only)
   - Continuous Ridge R^2 predicting static T(t) vs. dynamic increment Delta T(t) across L0..L8

4) 5D-Attractor Anatomy (SVD-to-Physics CCA & R^2) + Causal L5-L8 Layer Knockout:
   - Canonical Correlation Analysis & Ridge R^2 from Top-5 / Top-10 SVD modes to [T, Q_src, dT/dx,
     |grad_yz T|, n_air, Delta_T]
   - Layer-to-layer linear CKA & Grassmann subspace drift across L0..L8
   - Causal skipping of {L8}, {L7-8}, {L6-8}, {L5-8} vs. early control {L1-2}, {L3-4} on 15-step rollout!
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
    Mini3DPDETransformer, _twonn_intrinsic_dim, evaluate_autoregressive_rollout,
)
from stefan_warp_solver import (
    T_AMB_K, T_HAZ_K, T_MELT_K, T_BOIL_K,
    generate_3d_pde_dataset, sample_pde_schedules,
)
from m1_utils import summarize_seeds, paired_comparison, sync_to_drive, maybe_unassign_colab, load_json_if_exists

ISOTHERM_SWEEP_K = [600.0, 900.0, 1200.0, 1500.0, 1650.0, 1811.0, 1950.0, 2100.0, 2400.0, 2700.0, 3000.0, 3134.0, 3300.0]
PULLBACK_TEMP_BINS = [350.0, 600.0, 900.0, 1200.0, 1500.0, 1720.0, 1900.0, 2200.0, 2600.0, 3000.0, 3260.0, 3800.0]


def pde_loss_configurable(
    T_pred: torch.Tensor,
    T_true: torch.Tensor,
    T_curr: torch.Tensor,
    mask: torch.Tensor,
    phase_weighted: bool = True,
) -> torch.Tensor:
    """Either Stage-4C phase-weighted (6x/3x/1x) OR strictly uniform (1x/1x/1x) 3D PDE loss."""
    if phase_weighted:
        hot = torch.maximum(T_true, T_curr)
        w = torch.where(hot >= T_MELT_K, 6.0, torch.where(hot >= T_HAZ_K, 3.0, 1.0)) * mask
    else:
        w = mask
    err = (T_pred - T_true) / 1000.0
    l_field = (
        w * (F.smooth_l1_loss(T_pred / 1000.0, T_true / 1000.0, reduction="none", beta=0.05) + 0.5 * err.pow(2))
    ).sum() / (w.sum() + 1e-6)

    steel_cnt = mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
    dH_pred = ((T_pred - T_curr) * mask).sum(dim=(1, 2, 3)) / steel_cnt / 1000.0
    dH_true = ((T_true - T_curr) * mask).sum(dim=(1, 2, 3)) / steel_cnt / 1000.0
    l_energy = F.l1_loss(dH_pred, dH_true)
    return l_field + 0.4 * l_energy


def train_arm_model(
    tr_data: dict,
    phase_weighted: bool,
    device: torch.device,
    epochs_step1: int = 20,
    epochs_pushforward: int = 8,
    batch_size: int = 24,
    d_model: int = 384,
    n_layers: int = 8,
    seed: int = 4203,
) -> tuple[Mini3DPDETransformer, float, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    model = Mini3DPDETransformer(d_model=d_model, n_layers=n_layers).to(device)
    T_tr, Q_tr, M_tr, A_tr = tr_data["T"], tr_data["Q"], tr_data["M"], tr_data["A"]
    n_traj = T_tr.shape[0]
    n_macro = Q_tr.shape[1]

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    total_epochs = epochs_step1 + epochs_pushforward
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_epochs, 1))

    pairs_1 = [(i, m) for i in range(n_traj) for m in range(n_macro)]
    pairs_pf = [(i, m) for i in range(n_traj) for m in range(max(1, n_macro - 2))]
    history = []
    t0 = time.monotonic()

    for ep in range(1, epochs_step1 + 1):
        model.train()
        rng.shuffle(pairs_1)
        ep_l, nb = 0.0, 0
        for off in range(0, len(pairs_1), batch_size):
            batch_idx = pairs_1[off : off + batch_size]
            ti = [p[0] for p in batch_idx]
            sm = [p[1] for p in batch_idx]
            Tc = torch.from_numpy(T_tr[ti, sm].astype(np.float32)).to(device)
            Tn = torch.from_numpy(T_tr[ti, [s + 1 for s in sm]].astype(np.float32)).to(device)
            Qb = torch.from_numpy(Q_tr[ti, sm].astype(np.float32)).to(device)
            Mb = torch.from_numpy(M_tr[ti].astype(np.float32)).to(device)
            Ab = torch.from_numpy(A_tr[ti].astype(np.float32)).to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                Tp = model(Tc, Qb, Mb, Ab)
                loss = pde_loss_configurable(Tp, Tn, Tc, Mb, phase_weighted=phase_weighted)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_l += float(loss.detach())
            nb += 1
        sched.step()
        avg_l = ep_l / max(nb, 1)
        history.append({"epoch": ep, "phase": "1step", "loss": round(avg_l, 5)})
        if ep == 1 or ep % 5 == 0 or ep == epochs_step1:
            print(f"    [1-step] ep {ep:2d}/{epochs_step1} | loss={avg_l:.5f} | {time.monotonic()-t0:.1f}s", flush=True)

    k_roll = min(3, n_macro)
    pf_bs = max(4, batch_size // 2)
    for ep in range(1, epochs_pushforward + 1):
        model.train()
        rng.shuffle(pairs_pf)
        ep_l, nb = 0.0, 0
        for off in range(0, len(pairs_pf), pf_bs):
            batch_idx = pairs_pf[off : off + pf_bs]
            ti = [p[0] for p in batch_idx]
            sm = [p[1] for p in batch_idx]
            Tc = torch.from_numpy(T_tr[ti, sm].astype(np.float32)).to(device)
            Mb = torch.from_numpy(M_tr[ti].astype(np.float32)).to(device)
            Ab = torch.from_numpy(A_tr[ti].astype(np.float32)).to(device)

            loss_pf = 0.0
            cur = Tc
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                for r in range(k_roll):
                    sr = [min(s + r, n_macro - 1) for s in sm]
                    Qb = torch.from_numpy(Q_tr[ti, sr].astype(np.float32)).to(device)
                    Tn = torch.from_numpy(T_tr[ti, [s + 1 for s in sr]].astype(np.float32)).to(device)
                    nxt = model(cur, Qb, Mb, Ab)
                    loss_pf = loss_pf + pde_loss_configurable(nxt, Tn, cur, Mb, phase_weighted=phase_weighted) / k_roll
                    cur = nxt
            opt.zero_grad(set_to_none=True)
            loss_pf.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_l += float(loss_pf.detach())
            nb += 1
        sched.step()
        avg_l = ep_l / max(nb, 1)
        history.append({"epoch": epochs_step1 + ep, "phase": f"{k_roll}step_pf", "loss": round(avg_l, 5)})
        if ep == 1 or ep % 4 == 0 or ep == epochs_pushforward:
            print(f"    [{k_roll}-step PF] ep {ep:2d}/{epochs_pushforward} | loss={avg_l:.5f} | {time.monotonic()-t0:.1f}s", flush=True)

    return model, round(time.monotonic() - t0, 1), history


def _select_probe_snapshots(eval_data: dict, max_b: int = 64) -> dict:
    """Pick active hot-pool snapshot per trajectory from unseen eval_data (up to B_probe=64)."""
    B_probe = min(max_b, eval_data["T"].shape[0])
    n_m = eval_data["Q"].shape[1]
    T_sub = eval_data["T"][:B_probe, :n_m].astype(np.float32)
    best_steps = [int(np.argmax(T_sub[b].reshape(n_m, -1).max(axis=1))) for b in range(B_probe)]
    T_curr = np.stack([eval_data["T"][b, best_steps[b]] for b in range(B_probe)]).astype(np.float32)
    T_next = np.stack([eval_data["T"][b, best_steps[b] + 1] for b in range(B_probe)]).astype(np.float32)
    Q_curr = np.stack([eval_data["Q"][b, best_steps[b]] for b in range(B_probe)]).astype(np.float32)
    M_curr = eval_data["M"][:B_probe].astype(np.float32)
    A_curr = eval_data["A"][:B_probe].astype(np.float32)
    return {
        "B": B_probe, "T_curr": T_curr, "T_next": T_next,
        "Q_curr": Q_curr, "M_curr": M_curr, "A_curr": A_curr,
    }


def _collect_hidden_states_batched(
    model: Mini3DPDETransformer,
    snap: dict,
    device: torch.device,
    batch_size: int = 16,
) -> list[np.ndarray]:
    """Extract hidden states across all 9 depths (L0..L8) in batches to keep peak VRAM tiny."""
    model.eval()
    B = snap["B"]
    acc: list[list[np.ndarray]] = []
    with torch.no_grad():
        for b0 in range(0, B, batch_size):
            b1 = min(B, b0 + batch_size)
            Tb = torch.from_numpy(snap["T_curr"][b0:b1]).to(device)
            Qb = torch.from_numpy(snap["Q_curr"][b0:b1]).to(device)
            Mb = torch.from_numpy(snap["M_curr"][b0:b1]).to(device)
            Ab = torch.from_numpy(snap["A_curr"][b0:b1]).to(device)
            _, hiddens = model(Tb, Qb, Mb, Ab, return_hidden_states=True)
            if not acc:
                acc = [[] for _ in range(len(hiddens))]
            for l_idx, h in enumerate(hiddens):
                acc[l_idx].append(h.float().cpu().numpy())
    return [np.concatenate(chunks, axis=0) for chunks in acc]


def _compute_spatial_pullback_stretch(
    H_grid: np.ndarray,
    T_patch: np.ndarray,
    steel_p: np.ndarray,
    isotherms: list[float],
    n_null: int = 100,
    seed: int = 123,
) -> dict:
    """Compute raw stretch AND gradient-normalized Sigma_PB^(l)(T_c) + Anisotropy-Preserving Gaussian Null.

    Anisotropy-Preserving Gaussian Null:
      For every active steel pair (i, j) with spatial diff vector dh_ij = h_i - h_j and temperature jump dT_ij,
      we know dh_ij has empirical covariance Sigma_dh (preserving exact spectral anisotropy!) and radial scaling
      correlated with |dT_ij|. Under the null hypothesis (no phase-localized metric ridge at T_c), we fit a
      smooth linear relationship ||dh||_null ~ c0 + c1 * |dT| in anisotropic Gaussian coordinates (or equivalently
      permute residualized normalized sensitivities g_ij = ||dh_ij|| / |dT_ij| within matched |dT| strata AND
      draw covariance-matched Gaussian differences scaled by matched |dT|). We compute BOTH:
        - `null_gauss_mean`, `null_gauss_p99`, `z_score_gauss`: Anisotropy-preserving covariance-matched Gaussian null
        - `dT_matched_ratio`: Ratio of g_ij across T_c vs. same-side pairs in the EXACT same |dT| decile!
    """
    # Collect all adjacent 3D steel patch pairs along X, Y, Z + axis-specific cold positional baseline
    all_dh = []
    all_T0 = []
    all_T1 = []
    all_cpos = []
    for axis in (1, 2, 3):
        sl0 = [slice(None)] * 4
        sl1 = [slice(None)] * 4
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        t0_s, t1_s = tuple(sl0), tuple(sl1)
        both = steel_p[t0_s] & steel_p[t1_s]
        if not np.any(both):
            continue
        dh_ax = H_grid[t0_s][both] - H_grid[t1_s][both]
        t0_ax = T_patch[t0_s][both]
        t1_ax = T_patch[t1_s][both]
        cold_ax = (np.abs(t0_ax - t1_ax) < 5.0) & (np.maximum(t0_ax, t1_ax) < 350.0)
        c_pos_ax = float(np.linalg.norm(dh_ax[cold_ax], axis=1).mean()) if np.any(cold_ax) else 0.0
        all_dh.append(dh_ax)
        all_T0.append(t0_ax)
        all_T1.append(t1_ax)
        all_cpos.append(np.full(len(t0_ax), c_pos_ax, dtype=np.float64))

    dh = np.concatenate(all_dh, axis=0)  # (N_pairs, D)
    T0 = np.concatenate(all_T0, axis=0)
    T1 = np.concatenate(all_T1, axis=0)
    c_pos = np.concatenate(all_cpos, axis=0)
    norms = np.linalg.norm(dh, axis=1)
    norms_debiased = np.maximum(norms - c_pos, 0.0)
    dT = np.abs(T0 - T1)
    T_lo = np.minimum(T0, T1)
    T_hi = np.maximum(T0, T1)

    # Active pairs with meaningful gradient (|dT| >= 40 K) so denominator is well-conditioned
    active = dT >= 40.0
    g_active = norms[active] / dT[active]
    g_debiased = norms_debiased[active] / dT[active]
    T_lo_a = T_lo[active]
    T_hi_a = T_hi[active]
    dT_a = dT[active]

    # Exact |dT|-decile stratification + Anisotropy-Preserving Gaussian Null per |dT| stratum!
    # Under the null hypothesis (no phase-localized metric ridge at T_c), directional sensitivity
    # vectors v_ij = dh_ij / |dT_ij| depend smoothly on |dT_ij| (via positional floor & gradient scale)
    # and follow an anisotropic Gaussian distribution matching the empirical spectrum within each |dT| bin.
    rng = np.random.default_rng(seed)
    dh_act = dh[active]
    decile_edges = np.quantile(dT_a, np.linspace(0.0, 1.0, 11))
    decile_edges[-1] += 1.0
    decile_id = np.clip(np.digitize(dT_a, decile_edges) - 1, 0, 9)

    # Generate n_null synthetic sensitivity scalars per active pair from stratum-wise anisotropic Gaussian
    # preserving exact eigenvalue anisotropy AND exact |dT|-decile conditional mean/scale!
    N_act = len(g_active)
    G_null_all = np.empty((n_null, N_act), dtype=np.float64)
    for d_bin in range(10):
        idx_b = np.where(decile_id == d_bin)[0]
        if len(idx_b) < 4:
            G_null_all[:, idx_b] = g_debiased[idx_b][None, :]
            continue
        V_b = dh_act[idx_b] / dT_a[idx_b, None]
        V_mu = V_b.mean(axis=0, keepdims=True)
        V_c = V_b - V_mu
        sub_n = min(len(V_c), 1200)
        s_idx = rng.choice(len(V_c), size=sub_n, replace=False) if len(V_c) > sub_n else np.arange(len(V_c))
        _, sv_s, Vt_s = np.linalg.svd(V_c[s_idx], full_matrices=False)
        k_eff = min(32, len(sv_s))
        std_k = sv_s[:k_eff] / math.sqrt(max(sub_n - 1, 1))
        mu_proj = (V_mu @ Vt_s[:k_eff].T).reshape(1, 1, k_eff)
        mu_perp_sq = max(0.0, float(np.sum(V_mu ** 2)) - float(np.sum(mu_proj ** 2)))
        Z = rng.standard_normal((n_null, len(idx_b), k_eff))
        raw_g_null = np.sqrt(np.sum((mu_proj + Z * std_k.reshape(1, 1, k_eff)) ** 2, axis=-1) + mu_perp_sq)
        G_null_all[:, idx_b] = np.maximum(raw_g_null - (c_pos[active][idx_b] / dT_a[idx_b])[None, :], 0.0)

    sweep = {}
    for Tc in isotherms:
        cross_all = (T_lo < Tc) & (T_hi >= Tc)
        same_all = ~cross_all
        n_cross_all = int(cross_all.sum())
        raw_stretch = (
            float(norms[cross_all].mean()) / max(float(norms[same_all].mean()), 1e-8)
            if n_cross_all >= 5 else float("nan")
        )

        cross_a = (T_lo_a < Tc) & (T_hi_a >= Tc)
        same_a = ~cross_a
        n_cross_a = int(cross_a.sum())
        if n_cross_a >= 8 and int(same_a.sum()) >= 20:
            # Position-debiased unstratified gradient-normalized stretch
            sigma_pb = float(g_debiased[cross_a].mean()) / max(float(g_debiased[same_a].mean()), 1e-8)

            # Exact |dT|-decile matched stretch (weighted by crossing count per decile!)
            valid_bins = []
            num_obs, den_obs = 0.0, 0.0
            for d_bin in range(10):
                mc = cross_a & (decile_id == d_bin)
                ms = same_a & (decile_id == d_bin)
                nc = int(mc.sum())
                if nc >= 3 and int(ms.sum()) >= 5:
                    valid_bins.append((mc, ms, nc))
                    num_obs += nc * float(g_debiased[mc].mean() / max(float(g_debiased[ms].mean()), 1e-8))
                    den_obs += nc
            if valid_bins and den_obs > 0:
                dt_matched = num_obs / den_obs
                # Exact matched Anisotropy-Preserving Gaussian Null (same crossing masks!)
                null_ratios = np.zeros(n_null, dtype=np.float64)
                for mc, ms, nc in valid_bins:
                    r_b = G_null_all[:, mc].mean(axis=1) / np.maximum(G_null_all[:, ms].mean(axis=1), 1e-8)
                    null_ratios += nc * r_b
                null_ratios /= den_obs
                null_mean = float(null_ratios.mean())
                null_std = float(null_ratios.std()) + 1e-8
                null_p99 = float(np.quantile(null_ratios, 0.99))
                z_gauss = float((dt_matched - null_mean) / null_std)
            else:
                dt_matched = float("nan")
                null_mean = float("nan")
                null_p99 = float("nan")
                z_gauss = float("nan")
        else:
            sigma_pb = float("nan")
            null_mean = float("nan")
            null_p99 = float("nan")
            z_gauss = float("nan")
            dt_matched = float("nan")

        sweep[str(int(Tc))] = {
            "n_cross": n_cross_a,
            "raw_stretch": None if math.isnan(raw_stretch) else round(raw_stretch, 4),
            "sigma_pb": None if math.isnan(sigma_pb) else round(sigma_pb, 4),
            "dt_matched_sigma_pb": None if math.isnan(dt_matched) else round(dt_matched, 4),
            "null_gauss_mean": None if math.isnan(null_mean) else round(null_mean, 4),
            "null_gauss_p99": None if math.isnan(null_p99) else round(null_p99, 4),
            "z_score_gauss": None if math.isnan(z_gauss) else round(z_gauss, 2),
        }
    return sweep


def _compute_hutchinson_pullback_tensor(
    model: Mini3DPDETransformer,
    snap: dict,
    device: torch.device,
    layers_to_probe: list[int] = (0, 2, 5, 7, 8),
    n_hutch: int = 12,
    max_b: int = 16,
) -> dict:
    """Exact Autograd Hutchinson Pullback Metric diagonal G_PB^(l)(x) = sqrt(E_z[||d<H^(l),z>/dT(x)||^2]).

    Completely eliminates spatial positional embeddings and spatial |grad T| confounding!
    Binned over local voxel temperature T(x) in PULLBACK_TEMP_BINS and normalized by cold-steel baseline.
    """
    model.eval()
    B = min(max_b, snap["B"])
    Tb_all = torch.from_numpy(snap["T_curr"][:B]).to(device)
    Qb_all = torch.from_numpy(snap["Q_curr"][:B]).to(device)
    Mb_all = torch.from_numpy(snap["M_curr"][:B]).to(device)
    Ab_all = torch.from_numpy(snap["A_curr"][:B]).to(device)

    # Accumulate squared gradients per layer on CPU
    layer_g2 = {l: np.zeros((B, CX, CY, CZ), dtype=np.float64) for l in layers_to_probe}
    rng_t = torch.Generator(device=device)
    rng_t.manual_seed(777)

    bs = min(4, B)
    for b0 in range(0, B, bs):
        b1 = min(B, b0 + bs)
        Qb = Qb_all[b0:b1]
        Mb = Mb_all[b0:b1]
        Ab = Ab_all[b0:b1]

        for l_target in layers_to_probe:
            g2_acc = torch.zeros((b1 - b0, CX, CY, CZ), device=device, dtype=torch.float32)
            for _ in range(n_hutch):
                Tb = Tb_all[b0:b1].detach().clone().requires_grad_(True)
                # Manual forward up to l_target WITH grad enabled!
                x_in = torch.stack([
                    (Tb - T_AMB_K) / 2500.0,
                    Qb / 1000.0,
                    Mb,
                    Ab / 6.0,
                ], dim=1)
                tok = model.patch_embed(x_in).permute(0, 2, 3, 4, 1)
                tok = (tok + model.pos_x + model.pos_y + model.pos_z).reshape(b1 - b0, N_PATCHES, model.d_model)
                for idx_blk in range(l_target):
                    tok = model.blocks[idx_blk](tok)
                z = (torch.randint(0, 2, tok.shape, generator=rng_t, device=device, dtype=torch.float32) * 2.0 - 1.0)
                scalar = (tok * z).sum()
                grad_T = torch.autograd.grad(scalar, Tb, retain_graph=False, create_graph=False)[0]
                g2_acc += (grad_T.detach() ** 2)
            layer_g2[l_target][b0:b1] = (g2_acc / float(n_hutch)).cpu().numpy()

    T_np = snap["T_curr"][:B]
    M_np = snap["M_curr"][:B] > 0.5
    results = {}
    for l_idx in layers_to_probe:
        g_norm = np.sqrt(np.maximum(layer_g2[l_idx], 0.0))  # ||dH^(l)/dT(x)||_F per voxel
        # Cold-steel reference (300..500 K)
        cold_mask = M_np & (T_np < 500.0)
        cold_ref = float(g_norm[cold_mask].mean()) if np.any(cold_mask) else 1.0
        cold_ref = max(cold_ref, 1e-8)

        bins_out = []
        for k in range(len(PULLBACK_TEMP_BINS) - 1):
            t_lo, t_hi = PULLBACK_TEMP_BINS[k], PULLBACK_TEMP_BINS[k + 1]
            bm = M_np & (T_np >= t_lo) & (T_np < t_hi)
            cnt = int(bm.sum())
            val = float(g_norm[bm].mean() / cold_ref) if cnt >= 10 else None
            bins_out.append({
                "T_lo": t_lo, "T_hi": t_hi, "T_mid": round(0.5 * (t_lo + t_hi), 1),
                "n_voxels": cnt,
                "g_pb_norm": None if val is None else round(val, 4),
            })
        results[f"L{l_idx}"] = {
            "cold_ref_raw": round(cold_ref, 6),
            "bins": bins_out,
        }
    return results


def _ridge_r2(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray, alpha: float = 5.0) -> float:
    if len(Xtr) < 10 or len(Xte) < 10:
        return 0.0
    Xb_tr = np.concatenate([Xtr, np.ones((len(Xtr), 1))], axis=1)
    Xb_te = np.concatenate([Xte, np.ones((len(Xte), 1))], axis=1)
    W = np.linalg.solve(Xb_tr.T @ Xb_tr + alpha * np.eye(Xb_tr.shape[1]), Xb_tr.T @ ytr)
    pred = Xb_te @ W
    ss_res = float(np.sum((pred - yte) ** 2))
    ss_tot = float(np.sum((yte - np.mean(yte, axis=0, keepdims=True)) ** 2))
    return round(1.0 - ss_res / max(ss_tot, 1e-12), 4)


def _balanced_binary_ridge(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray, alpha: float = 5.0) -> dict:
    if len(Xtr) < 10 or len(Xte) < 10 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return {"acc": None, "bal_acc": None, "fisher": None, "n_test": int(len(yte))}
    Xb_tr = np.concatenate([Xtr, np.ones((len(Xtr), 1))], axis=1)
    Xb_te = np.concatenate([Xte, np.ones((len(Xte), 1))], axis=1)
    counts = np.bincount(ytr, minlength=2).astype(np.float64)
    w = (len(ytr) / np.maximum(2.0 * counts, 1.0))[ytr][:, None]
    Yoh = np.eye(2)[ytr]
    W = np.linalg.solve((Xb_tr * w).T @ Xb_tr + alpha * np.eye(Xb_tr.shape[1]), (Xb_tr * w).T @ Yoh)
    pred = np.argmax(Xb_te @ W, axis=1)
    acc = float(np.mean(pred == yte))
    r0 = float(np.mean(pred[yte == 0] == 0))
    r1 = float(np.mean(pred[yte == 1] == 1))
    bal_acc = 0.5 * (r0 + r1)
    v0, v1 = Xte[yte == 0], Xte[yte == 1]
    mu0, mu1 = v0.mean(axis=0), v1.mean(axis=0)
    sep = float(np.sum((mu1 - mu0) ** 2))
    var_w = float(np.mean(np.sum((v0 - mu0) ** 2, axis=1)) + np.mean(np.sum((v1 - mu1) ** 2, axis=1)))
    return {
        "acc": round(acc, 4),
        "bal_acc": round(bal_acc, 4),
        "fisher": round(sep / max(var_w, 1e-8), 4),
        "n_test": int(len(yte)),
    }


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    return round(hsic_xy / max(math.sqrt(hsic_xx * hsic_yy), 1e-12), 4)


def _compute_svd_physics_cca(H_steel: np.ndarray, phys_fields: dict[str, np.ndarray], split_pt: int) -> dict:
    """5D-Attractor Anatomy: Top-5 / Top-10 SVD modes vs. 6 physical quantities via Ridge R^2 & CCA."""
    Hc = H_steel - H_steel.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Hc, full_matrices=False)
    Z10 = U[:, :10] * S[:10]
    Z5 = Z10[:, :5]

    per_var_r2_top5 = {}
    per_var_r2_top10 = {}
    phys_mat_cols = []
    phys_names = list(phys_fields.keys())
    for name in phys_names:
        y = phys_fields[name].astype(np.float64).reshape(-1, 1)
        yn = (y - y[:split_pt].mean()) / max(float(y[:split_pt].std()), 1e-8)
        phys_mat_cols.append(yn)
        per_var_r2_top5[name] = _ridge_r2(Z5[:split_pt], yn[:split_pt], Z5[split_pt:], yn[split_pt:], alpha=1.0)
        per_var_r2_top10[name] = _ridge_r2(Z10[:split_pt], yn[:split_pt], Z10[split_pt:], yn[split_pt:], alpha=1.0)

    Y_all = np.concatenate(phys_mat_cols, axis=1)
    # Exact CCA between Z5 (or Z10) and Y_all on held-out test set via whitened SVD
    def _cca_corrs(A: np.ndarray, B: np.ndarray) -> list[float]:
        Ac = A - A.mean(axis=0, keepdims=True)
        Bc = B - B.mean(axis=0, keepdims=True)
        Qa, _ = np.linalg.qr(Ac)
        Qb, _ = np.linalg.qr(Bc)
        s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
        return [round(float(np.clip(v, 0.0, 1.0)), 4) for v in s]

    cca_top5 = _cca_corrs(Z5[split_pt:], Y_all[split_pt:])
    cca_top10 = _cca_corrs(Z10[split_pt:], Y_all[split_pt:])
    var_explained_top5 = round(float(np.sum(S[:5] ** 2) / max(float(np.sum(S ** 2)), 1e-12)), 4)
    var_explained_top10 = round(float(np.sum(S[:10] ** 2) / max(float(np.sum(S ** 2)), 1e-12)), 4)
    return {
        "var_explained_top5": var_explained_top5,
        "var_explained_top10": var_explained_top10,
        "phys_r2_from_top5_svd": per_var_r2_top5,
        "phys_r2_from_top10_svd": per_var_r2_top10,
        "mean_phys_r2_top5": round(float(np.mean(list(per_var_r2_top5.values()))), 4),
        "mean_phys_r2_top10": round(float(np.mean(list(per_var_r2_top10.values()))), 4),
        "cca_corrs_top5": cca_top5,
        "cca_corrs_top10": cca_top10,
    }


def deep_probe_arm(
    model: Mini3DPDETransformer,
    eval_data: dict,
    device: torch.device,
    max_b_probe: int = 64,
    n_null: int = 100,
    n_hutch: int = 12,
    run_hutchinson: bool = True,
) -> dict:
    """Run complete Sprint 1A geometric, operator-rotation, pullback, and 5D-attractor analysis."""
    snap = _select_probe_snapshots(eval_data, max_b=max_b_probe)
    B = snap["B"]
    hiddens = _collect_hidden_states_batched(model, snap, device, batch_size=16)

    # Patch-level physical quantities (B, 16, 8, 4)
    T_t = torch.from_numpy(snap["T_curr"])[:, None]
    Tn_t = torch.from_numpy(snap["T_next"])[:, None]
    Q_t = torch.from_numpy(snap["Q_curr"])[:, None]
    M_t = torch.from_numpy(snap["M_curr"])[:, None]
    A_t = torch.from_numpy(snap["A_curr"])[:, None]

    T_p_max = F.max_pool3d(T_t, kernel_size=PATCH, stride=PATCH)[:, 0].numpy()
    T_p_mean = F.avg_pool3d(T_t, kernel_size=PATCH, stride=PATCH)[:, 0].numpy()
    dT_p_mean = F.avg_pool3d(Tn_t - T_t, kernel_size=PATCH, stride=PATCH)[:, 0].numpy()
    Q_p_mean = F.avg_pool3d(Q_t, kernel_size=PATCH, stride=PATCH)[:, 0].numpy()
    M_p_max = F.max_pool3d(M_t, kernel_size=PATCH, stride=PATCH)[:, 0].numpy()
    A_p_mean = F.avg_pool3d(A_t, kernel_size=PATCH, stride=PATCH)[:, 0].numpy()

    # Spatial gradients of patch-mean temperature
    gx = np.gradient(T_p_mean, axis=1)
    gy = np.gradient(T_p_mean, axis=2)
    gz = np.gradient(T_p_mean, axis=3)
    grad_yz = np.sqrt(gy ** 2 + gz ** 2)

    steel_p = M_p_max > 0.5
    phase_3d = np.where(T_p_max >= T_MELT_K, 2, np.where(T_p_max >= T_HAZ_K, 1, 0))
    steel_flat = steel_p.reshape(-1)
    y_phase = phase_3d.reshape(-1)[steel_flat]
    T_flat = T_p_mean.reshape(-1)[steel_flat]
    Tmax_flat = T_p_max.reshape(-1)[steel_flat]
    dT_flat = dT_p_mean.reshape(-1)[steel_flat]
    warm_flat = Tmax_flat > 310.0

    # Zero-leakage trajectory-level 50/50 split for all probes
    n_steel_per_b = steel_p.reshape(B, -1).sum(axis=1)
    split_pt = int(n_steel_per_b[: max(1, B // 2)].sum())

    phys_fields = {
        "T_mean": T_flat,
        "Q_src": Q_p_mean.reshape(-1)[steel_flat],
        "dT_dx": gx.reshape(-1)[steel_flat],
        "grad_yz": grad_yz.reshape(-1)[steel_flat],
        "n_air": A_p_mean.reshape(-1)[steel_flat],
        "Delta_T": dT_flat,
    }

    layer_stats = []
    adj_cka = []
    prev_H_sub = None
    rng_sub = np.random.default_rng(99)
    sub_cka_idx = rng_sub.choice(int(steel_flat.sum()), size=min(2000, int(steel_flat.sum())), replace=False)

    for l_idx, H_np in enumerate(hiddens):
        H_grid = H_np.reshape(B, PX, PY, PZ, -1)
        H_steel = H_np.reshape(-1, H_np.shape[-1])[steel_flat]

        # 1) Spectral Effective Rank & PR
        Hc = H_steel - H_steel.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(Hc, full_matrices=False)
        eig = sv ** 2
        p_eig = eig / max(float(eig.sum()), 1e-12)
        p_pos = p_eig[p_eig > 1e-12]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
        part_ratio = float((eig.sum() ** 2) / max(float((eig ** 2).sum()), 1e-12))

        # 2) TwoNN Intrinsic Dim on thermally active patches
        H_active = H_steel[warm_flat] if int(warm_flat.sum()) >= 30 else H_steel
        id_twonn = _twonn_intrinsic_dim(H_active, max_points=800)

        # 3) Static 3-phase probe (with exact n_melt_test!)
        Xtr, Ytr = H_steel[:split_pt], y_phase[:split_pt]
        Xte, Yte = H_steel[split_pt:], y_phase[split_pt:]
        Xb_tr = np.concatenate([Xtr, np.ones((len(Xtr), 1))], axis=1)
        Xb_te = np.concatenate([Xte, np.ones((len(Xte), 1))], axis=1)
        counts = np.bincount(Ytr, minlength=3).astype(np.float64)
        sw = (len(Ytr) / np.maximum(3.0 * counts, 1.0))[Ytr][:, None]
        W3 = np.linalg.solve((Xb_tr * sw).T @ Xb_tr + 5.0 * np.eye(Xb_tr.shape[1]), (Xb_tr * sw).T @ np.eye(3)[Ytr])
        pred3 = np.argmax(Xb_te @ W3, axis=1)
        probe_acc = float(np.mean(pred3 == Yte))
        melt_te = (Yte == 2)
        n_melt_te = int(melt_te.sum())
        melt_recall = float(np.mean(pred3[melt_te] == 2)) if n_melt_te > 0 else 0.0
        tp_m = int(((pred3 == 2) & melt_te).sum())
        fp_m = int(((pred3 == 2) & (~melt_te)).sum())
        melt_f1 = (2.0 * tp_m) / max(2 * tp_m + fp_m + (n_melt_te - tp_m), 1)

        melt_v = H_steel[y_phase == 2]
        haz_v = H_steel[y_phase == 1]
        if len(melt_v) >= 3 and len(haz_v) >= 3:
            mu_m, mu_h = melt_v.mean(axis=0), haz_v.mean(axis=0)
            fisher_mh = float(np.sum((mu_m - mu_h) ** 2)) / max(
                float(np.mean(np.sum((melt_v - mu_m) ** 2, axis=1)) + np.mean(np.sum((haz_v - mu_h) ** 2, axis=1))),
                1e-8,
            )
        else:
            fisher_mh = 0.0

        # 4) State-to-Operator Rotation probes: sign(Delta T) & continuous R^2(T) vs R^2(Delta T)
        dyn_mask_tr = np.abs(dT_flat[:split_pt]) >= 30.0
        dyn_mask_te = np.abs(dT_flat[split_pt:]) >= 30.0
        sign_all = _balanced_binary_ridge(
            Xtr[dyn_mask_tr], (dT_flat[:split_pt][dyn_mask_tr] > 0).astype(int),
            Xte[dyn_mask_te], (dT_flat[split_pt:][dyn_mask_te] > 0).astype(int),
        )
        # Also sign(Delta T) restricted specifically to hot/melt zone (Tmax >= 1200 K)
        hot_dyn_tr = dyn_mask_tr & (Tmax_flat[:split_pt] >= 1200.0)
        hot_dyn_te = dyn_mask_te & (Tmax_flat[split_pt:] >= 1200.0)
        sign_hot = _balanced_binary_ridge(
            Xtr[hot_dyn_tr], (dT_flat[:split_pt][hot_dyn_tr] > 0).astype(int),
            Xte[hot_dyn_te], (dT_flat[split_pt:][hot_dyn_te] > 0).astype(int),
        )
        r2_static_T = _ridge_r2(Xtr, T_flat[:split_pt, None], Xte, T_flat[split_pt:, None], alpha=10.0)
        r2_delta_T = _ridge_r2(Xtr, dT_flat[:split_pt, None], Xte, dT_flat[split_pt:, None], alpha=10.0)

        # 5) Spatial Isotherm Sweep (T_patch_max & T_patch_mean at key layers; full sweep at all layers!)
        sweep = _compute_spatial_pullback_stretch(
            H_grid, T_p_max, steel_p, ISOTHERM_SWEEP_K,
            n_null=n_null if l_idx in (0, 1, 2, 5, 7, 8) else 25,
            seed=100 + l_idx,
        )
        s1811 = sweep["1811"]
        s3134 = sweep["3134"]

        # 6) Adjacent-layer linear CKA (measures L5-L8 plateau similarity!)
        H_sub = H_steel[sub_cka_idx]
        if prev_H_sub is not None:
            adj_cka.append({"from": l_idx - 1, "to": l_idx, "linear_cka": _linear_cka(prev_H_sub, H_sub)})
        prev_H_sub = H_sub

        layer_stats.append({
            "layer": l_idx,
            "name": "patch_embed" if l_idx == 0 else f"block_{l_idx}",
            "effective_rank": round(eff_rank, 2),
            "participation_ratio": round(part_ratio, 2),
            "twonn_intrinsic_dim": id_twonn,
            "melt_vs_haz_fisher": round(fisher_mh, 4),
            "phase_linear_probe_acc": round(probe_acc, 4),
            "melt_linear_probe_recall": round(melt_recall, 4),
            "melt_linear_probe_f1": round(melt_f1, 4),
            "n_melt_test_patches": n_melt_te,
            "sign_dT_all_bal_acc": sign_all["bal_acc"],
            "sign_dT_all_fisher": sign_all["fisher"],
            "sign_dT_hot_bal_acc": sign_hot["bal_acc"],
            "r2_static_T": r2_static_T,
            "r2_delta_T": r2_delta_T,
            "raw_stretch_1811K": s1811["raw_stretch"],
            "sigma_pb_1811K": s1811["sigma_pb"],
            "dt_matched_sigma_pb_1811K": s1811["dt_matched_sigma_pb"],
            "z_gauss_1811K": s1811["z_score_gauss"],
            "sigma_pb_3134K": s3134["sigma_pb"],
            "z_gauss_3134K": s3134["z_score_gauss"],
            "isotherm_sweep": sweep,
        })

    # 7) 5D-Attractor SVD-to-Physics CCA on layers 0, 2, 5, 8
    cca_by_layer = {}
    for l_cca in (0, 2, 5, len(hiddens) - 1):
        if l_cca < len(hiddens):
            H_st = hiddens[l_cca].reshape(-1, hiddens[l_cca].shape[-1])[steel_flat]
            cca_by_layer[f"L{l_cca}"] = _compute_svd_physics_cca(H_st, phys_fields, split_pt)

    # 8) Exact Autograd Hutchinson Pullback Metric Tensor diagonal
    probe_layers = sorted(set(l for l in (0, 2, 5, 7, 8, len(model.blocks)) if l <= len(model.blocks)))
    hutch = _compute_hutchinson_pullback_tensor(
        model, snap, device, layers_to_probe=probe_layers, n_hutch=n_hutch, max_b=min(16, B)
    ) if run_hutchinson else {}

    return {
        "B_probe": B,
        "n_steel_patches_total": int(steel_flat.sum()),
        "n_melt_patches_total": int((y_phase == 2).sum()),
        "layer_stats": layer_stats,
        "adjacent_layer_cka": adj_cka,
        "svd_physics_cca": cca_by_layer,
        "hutchinson_pullback_tensor": hutch,
    }


@torch.no_grad()
def evaluate_layer_knockout(
    model: Mini3DPDETransformer,
    eval_data: dict,
    device: torch.device,
) -> dict:
    """Causal layer knockout testing whether the L5-L8 EffRank=4.93 plateau is prunable or essential!"""
    model.eval()
    configs = {
        "full_L1_8": set(),
        "skip_L8": {7},
        "skip_L7_8": {6, 7},
        "skip_L6_8": {5, 6, 7},
        "skip_L5_8": {4, 5, 6, 7},
        "ctrl_skip_L3_4": {2, 3},
        "ctrl_skip_L1_2": {0, 1},
    }
    T_gt = torch.from_numpy(eval_data["T"].astype(np.float32)).to(device)
    Q_gt = torch.from_numpy(eval_data["Q"].astype(np.float32)).to(device)
    M_gt = torch.from_numpy(eval_data["M"].astype(np.float32)).to(device)
    A_gt = torch.from_numpy(eval_data["A"].astype(np.float32)).to(device)
    B, Mp1 = T_gt.shape[0], T_gt.shape[1]
    n_steps = Mp1 - 1

    out = {}
    for name, skip_set in configs.items():
        T_cur = T_gt[:, 0].clone()
        rmses, ious, peaks, engs = [], [], [], []
        for m in range(n_steps):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                x_in = torch.stack([
                    (T_cur - T_AMB_K) / 2500.0,
                    Q_gt[:, m] / 1000.0,
                    M_gt,
                    A_gt / 6.0,
                ], dim=1)
                tok = model.patch_embed(x_in).permute(0, 2, 3, 4, 1)
                tok = (tok + model.pos_x + model.pos_y + model.pos_z).reshape(B, N_PATCHES, model.d_model)
                for idx_b, blk in enumerate(model.blocks):
                    if idx_b not in skip_set:
                        tok = blk(tok)
                tok = model.final_norm(tok)
                p_out = model.unpatch(tok).view(B, PX, PY, PZ, PATCH, PATCH, PATCH)
                delta_coarse = p_out.permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(B, 1, CX, CY, CZ)
                refine_in = torch.cat([delta_coarse, x_in], dim=1)
                delta_T = model.alpha_q * Q_gt[:, m] + (delta_coarse + 0.25 * model.local_refine(refine_in)).squeeze(1) * 1000.0
                T_cur = (M_gt * (T_cur + delta_T).clamp(T_AMB_K, 8000.0) + (1.0 - M_gt) * T_AMB_K).float()

            gt_m = T_gt[:, m + 1]
            steel = M_gt > 0.5
            rmses.append(float(torch.sqrt(((T_cur - gt_m)[steel] ** 2).mean())))
            pm, gm = (T_cur >= T_MELT_K) & steel, (gt_m >= T_MELT_K) & steel
            ious.append(float((pm & gm).sum()) / max(float((pm | gm).sum()), 1.0))
            peaks.append(float((T_cur.amax(dim=(1, 2, 3)) - gt_m.amax(dim=(1, 2, 3))).abs().mean()))
            hp = ((T_cur - T_AMB_K) * M_gt).sum(dim=(1, 2, 3))
            hg = ((gt_m - T_AMB_K) * M_gt).sum(dim=(1, 2, 3)).clamp(min=1.0)
            engs.append(float(((hp - hg).abs() / hg).mean() * 100.0))

        out[name] = {
            "skipped_block_indices": sorted(skip_set),
            "mean_rmse_K": round(float(np.mean(rmses)), 2),
            "final_rmse_K": round(rmses[-1], 2),
            "mean_melt_iou": round(float(np.mean(ious)), 4),
            "final_melt_iou": round(ious[-1], 4),
            "peak_T_mae_K": round(float(np.mean(peaks)), 2),
            "enthalpy_err_pct": round(float(np.mean(engs)), 2),
        }
    return out


def _save_deconfound_plots(results: dict, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        arms = list(results["arms"].keys())
        colors = {
            "A0_smooth_phase6x": "#1f77b4",
            "A1_smooth_uniform1x": "#7f7f7f",
            "A2_stefan_uniform1x": "#d62728",
            "A3_stefan_phase6x": "#ff7f0e",
            "A4_stefan_keyhole_unif1x": "#9467bd",
        }
        labels = {
            "A0_smooth_phase6x": "A0: Smooth + Phase 6x (Baseline)",
            "A1_smooth_uniform1x": "A1: Smooth + Uniform 1x (Null Ctrl)",
            "A2_stefan_uniform1x": "A2: Stefan L_f + Uniform 1x (H-TB1)",
            "A3_stefan_phase6x": "A3: Stefan L_f + Phase 6x",
            "A4_stefan_keyhole_unif1x": "A4: Stefan+Keyhole + Unif 1x (H-TB2)",
        }

        # Figure 1: 2x2 Deconfounding — Isotherm Sweep Sigma_PB, Hutchinson Pullback, Depth Profile, Operator Rotation
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)

        # Panel (a): Isotherm sweep dT-matched Sigma_PB^(L7)(T_c)
        ax = axes[0, 0]
        for arm in arms:
            ls = results["arms"][arm]["probe"]["layer_stats"]
            sw = ls[min(7, len(ls) - 1)]["isotherm_sweep"]
            xs, ys = [], []
            for tc in ISOTHERM_SWEEP_K:
                v = sw[str(int(tc))]["dt_matched_sigma_pb"]
                if v is not None:
                    xs.append(tc)
                    ys.append(v)
            ax.plot(xs, ys, "o-", lw=2.0, color=colors.get(arm, "black"), label=labels.get(arm, arm))
        ax.axvline(1811.0, color="crimson", ls="--", lw=1.2, alpha=0.7, label="T_melt = 1811 K")
        ax.axvline(3134.0, color="purple", ls=":", lw=1.2, alpha=0.7, label="T_boil = 3134 K")
        ax.axhline(1.0, color="gray", ls="-", lw=0.9, alpha=0.6)
        ax.set_title("(a) $|\\Delta T|$-Matched Spatial Pullback Stretch $\\Sigma_{PB}^{(L7)}(T_c)$")
        ax.set_xlabel("Isotherm Threshold $T_c$ (K)")
        ax.set_ylabel("$\\Sigma_{PB}$ (Crossing / $|\\Delta T|$-Matched Same-Phase)")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.3)

        # Panel (b): Exact Autograd Hutchinson Pullback Metric Tensor G_PB^(L7)(T)
        ax = axes[0, 1]
        for arm in arms:
            hutch = results["arms"][arm]["probe"].get("hutchinson_pullback_tensor", {})
            key = "L7" if "L7" in hutch else (list(hutch.keys())[-1] if hutch else None)
            if key:
                bins = hutch[key]["bins"]
                xs = [b["T_mid"] for b in bins if b["g_pb_norm"] is not None]
                ys = [b["g_pb_norm"] for b in bins if b["g_pb_norm"] is not None]
                ax.plot(xs, ys, "s-", lw=2.0, color=colors.get(arm, "black"), label=labels.get(arm, arm))
        ax.axvline(1811.0, color="crimson", ls="--", lw=1.2, alpha=0.7)
        ax.axvline(3134.0, color="purple", ls=":", lw=1.2, alpha=0.7)
        ax.axhline(1.0, color="gray", ls="-", lw=0.9, alpha=0.6)
        ax.set_title("(b) Exact Autograd Pullback Metric $G_{PB}^{(L7)}(T) / G_{cold}$")
        ax.set_xlabel("Voxel Temperature $T$ (K)")
        ax.set_ylabel("$\\|\\partial H^{(L7)}/\\partial T\\|_F$ (Normalized to Cold)")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.3)

        # Panel (c): Layer-wise dT-matched Sigma_PB(1811K) vs Depth (L0..L8)
        ax = axes[1, 0]
        for arm in arms:
            ls = results["arms"][arm]["probe"]["layer_stats"]
            xs = [g["layer"] for g in ls if g["dt_matched_sigma_pb_1811K"] is not None]
            ys = [g["dt_matched_sigma_pb_1811K"] for g in ls if g["dt_matched_sigma_pb_1811K"] is not None]
            ax.plot(xs, ys, "o-", lw=2.0, color=colors.get(arm, "black"), label=labels.get(arm, arm))
        ax.axhline(1.0, color="gray", ls="--", lw=1.0)
        ax.set_title("(c) Depth Evolution of $|\\Delta T|$-Matched $\\Sigma_{PB}^{(l)}(1811\\text{ K})$")
        ax.set_xlabel("Transformer Depth $l$ (0=PatchEmbed .. 8)")
        ax.set_ylabel("$\\Sigma_{PB}^{(l)}(1811\\text{ K})$")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.3)

        # Panel (d): State-to-Operator Rotation & Recall Paradox Check (B_probe=64)
        ax = axes[1, 1]
        ref_arm = "A2_stefan_uniform1x" if "A2_stefan_uniform1x" in results["arms"] else arms[0]
        ls = results["arms"][ref_arm]["probe"]["layer_stats"]
        layers = [g["layer"] for g in ls]
        ax.plot(layers, [g["melt_linear_probe_recall"] for g in ls], "o-", color="#d62728", lw=2.0, label="Static Melt Recall (T>=1811K)")
        ax.plot(layers, [g["r2_static_T"] for g in ls], "s--", color="#1f77b4", lw=2.0, label="Ridge $R^2(T)$ (Static State)")
        ax.plot(layers, [g["r2_delta_T"] for g in ls], "^-", color="#2ca02c", lw=2.2, label="Ridge $R^2(\\Delta T)$ (Operator)")
        sign_vals = [g["sign_dT_all_bal_acc"] if g["sign_dT_all_bal_acc"] is not None else np.nan for g in ls]
        ax.plot(layers, sign_vals, "d:", color="#ff7f0e", lw=2.0, label="sign($\\Delta T$) Bal. Acc")
        ax.set_title(f"(d) State-to-Operator Rotation ({ref_arm}, B_probe={results['arms'][ref_arm]['probe']['B_probe']})")
        ax.set_xlabel("Transformer Depth $l$")
        ax.set_ylabel("Score ($R^2$ / Recall / Bal. Acc)")
        ax.set_ylim(0.0, 1.05)
        ax.legend(fontsize=7.8, loc="lower right")
        ax.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "sprint1a_deconfound_pullback.png", bbox_inches="tight")
        plt.close(fig)

        # Figure 2: 5D-Attractor SVD-to-Physics CCA & L5-L8 Causal Knockout
        fig2, axes2 = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=160)
        # Left: Physics R^2 from Top-5 SVD modes at L5 across A0 & A2
        phys_keys = ["T_mean", "Q_src", "dT_dx", "grad_yz", "n_air", "Delta_T"]
        x_pos = np.arange(len(phys_keys))
        w = 0.35
        arm_left = "A0_smooth_phase6x" if "A0_smooth_phase6x" in results["arms"] else arms[0]
        arm_right = "A2_stefan_uniform1x" if "A2_stefan_uniform1x" in results["arms"] else arms[-1]
        cca0 = results["arms"][arm_left]["probe"]["svd_physics_cca"].get("L5", {}).get("phys_r2_from_top5_svd", {})
        cca2 = results["arms"][arm_right]["probe"]["svd_physics_cca"].get("L5", {}).get("phys_r2_from_top5_svd", {})
        axes2[0].bar(x_pos - w / 2, [cca0.get(k, 0.0) for k in phys_keys], w, color="#1f77b4", label=arm_left)
        axes2[0].bar(x_pos + w / 2, [cca2.get(k, 0.0) for k in phys_keys], w, color="#d62728", label=arm_right)
        axes2[0].set_xticks(x_pos)
        axes2[0].set_xticklabels(phys_keys, fontsize=8.5)
        axes2[0].set_ylabel("Held-out $R^2$ from Top-5 SVD Modes (L5)")
        axes2[0].set_title("(a) 5D-Attractor Anatomy: SVD-to-Physics Decoding")
        axes2[0].set_ylim(0.0, 1.05)
        axes2[0].legend(fontsize=8)
        axes2[0].grid(axis="y", alpha=0.3)

        # Right: L5-L8 Causal Layer Knockout on 15-step Rollout RMSE
        ko_key = arm_right if "knockout" in results["arms"][arm_right] else arm_left
        ko = results["arms"][ko_key].get("knockout", {})
        if ko:
            k_names = list(ko.keys())
            k_rmses = [ko[k]["mean_rmse_K"] for k in k_names]
            bar_cols = ["#2ca02c" if k == "full_L1_8" else ("#d62728" if k.startswith("ctrl_") else "#1f77b4") for k in k_names]
            axes2[1].bar(range(len(k_names)), k_rmses, color=bar_cols)
            axes2[1].set_xticks(range(len(k_names)))
            axes2[1].set_xticklabels(k_names, rotation=28, ha="right", fontsize=8)
            axes2[1].set_ylabel("15-Step Rollout Mean RMSE (K)")
            axes2[1].set_title(f"(b) Causal Layer Knockout ({ko_key})")
            for idx_k, v in enumerate(k_rmses):
                axes2[1].text(idx_k, v + 0.8, f"{v:.1f}K", ha="center", va="bottom", fontsize=7.5)
            axes2[1].grid(axis="y", alpha=0.3)

        fig2.tight_layout()
        fig2.savefig(out_dir / "sprint1a_attractor_knockout.png", bbox_inches="tight")
        plt.close(fig2)
    except Exception as e:
        print(f"  [Plot warning stage4c_deconfound]: {e}", flush=True)


def run_deconfound(
    out_dir: Path,
    n_train_traj: int = 160,
    n_eval_traj: int = 64,
    n_macro_steps: int = 15,
    epochs_step1: int = 20,
    epochs_pushforward: int = 8,
    batch_size: int = 24,
    d_model: int = 384,
    n_layers: int = 8,
    n_null: int = 100,
    n_hutch: int = 12,
    arms_subset: list[str] | None = None,
    force_torch: bool = False,
    seed: int = 4203,
    save_all_ckpts: bool = False,
    drive_sync_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    arm_specs = [
        ("A0_smooth_phase6x", "smooth", True, False),
        ("A1_smooth_uniform1x", "smooth", False, False),
        ("A2_stefan_uniform1x", "stefan", False, False),
        ("A3_stefan_phase6x", "stefan", True, False),
        ("A4_stefan_keyhole_unif1x", "stefan_keyhole", False, True),
    ]
    if arms_subset:
        arm_specs = [a for a in arm_specs if a[0] in arms_subset]

    # Cache datasets per (physics_mode, high_power_keyhole) so Smooth & Stefan are generated ONCE each!
    # Crucially, use identical schedules (seed / seed+5700) for Smooth & Stefan so the 2x2 comparison is paired!
    eval_seed = seed + 5700
    ds_cache: dict[tuple[str, bool], tuple[dict, dict]] = {}
    base_tr_sched = sample_pde_schedules(n_train_traj, seed=seed, high_power_keyhole=False)
    base_ev_sched = sample_pde_schedules(n_eval_traj, seed=eval_seed, high_power_keyhole=False)

    needed_keys = sorted(set((pm, hp) for _, pm, _, hp in arm_specs))
    for pm, hp in needed_keys:
        print(f"[Deconfound seed={seed}] Generating dataset physics={pm} (high_power={hp}, train={n_train_traj}, eval={n_eval_traj})...", flush=True)
        tr_sc = None if hp else base_tr_sched
        ev_sc = None if hp else base_ev_sched
        tr_d = generate_3d_pde_dataset(
            n_train_traj, n_macro_steps=n_macro_steps, seed=seed, physics_mode=pm,
            high_power_keyhole=hp, schedules_override=tr_sc, force_torch=force_torch,
        )
        ev_d = generate_3d_pde_dataset(
            n_eval_traj, n_macro_steps=n_macro_steps, seed=eval_seed, physics_mode=pm,
            high_power_keyhole=hp, schedules_override=ev_sc, force_torch=force_torch,
        )
        ds_cache[(pm, hp)] = (tr_d, ev_d)
        print(
            f"  Ready ({tr_d['backend']}) in {tr_d['gen_sec']+ev_d['gen_sec']:.1f}s | "
            f"eval peak_T={ev_d['peak_T_max_K']}K | melt_frac={ev_d['frac_traj_melt']} | boil_frac={ev_d['frac_traj_boil']}",
            flush=True,
        )

    arm_results = {}
    for arm_name, pm, phase_w, hp in arm_specs:
        print(f"\n=== [seed={seed}] Training & Probing {arm_name} (physics={pm}, phase_weighted={phase_w}) ===", flush=True)
        tr_d, ev_d = ds_cache[(pm, hp)]
        model, train_sec, hist = train_arm_model(
            tr_d, phase_weighted=phase_w, device=device,
            epochs_step1=epochs_step1, epochs_pushforward=epochs_pushforward,
            batch_size=batch_size, d_model=d_model, n_layers=n_layers, seed=seed,
        )
        rollout_metrics, _ = evaluate_autoregressive_rollout(model, ev_d, device)
        probe_res = deep_probe_arm(
            model, ev_d, device, max_b_probe=n_eval_traj, n_null=n_null, n_hutch=n_hutch, run_hutchinson=True
        )

        # Save checkpoints (A0/A1/A2 by default, or ALL 5 arms A0..A4 when save_all_ckpts=True for WP-A2/A5!)
        ko_res = None
        if save_all_ckpts or arm_name in ("A0_smooth_phase6x", "A2_stefan_uniform1x", "A1_smooth_uniform1x"):
            torch.save(model.state_dict(), out_dir / f"{arm_name}.pt")
        if arm_name in ("A0_smooth_phase6x", "A2_stefan_uniform1x", "A1_smooth_uniform1x"):
            ko_res = evaluate_layer_knockout(model, ev_d, device)

        l0 = probe_res["layer_stats"][0]
        l7 = probe_res["layer_stats"][min(7, len(probe_res["layer_stats"]) - 1)]
        print(
            f"  [{arm_name}] Rollout mean_RMSE={rollout_metrics['mean_rollout_rmse_K']}K, "
            f"MeltIoU={rollout_metrics['melt_iou_mean']:.4f} | "
            f"L0->L7 raw={l0['raw_stretch_1811K']}->{l7['raw_stretch_1811K']} | "
            f"dT-matched Sigma_PB(1811K)={l0['dt_matched_sigma_pb_1811K']}->{l7['dt_matched_sigma_pb_1811K']} (z={l7['z_gauss_1811K']}) | "
            f"MeltRecall(n={l7['n_melt_test_patches']})={l0['melt_linear_probe_recall']}->{l7['melt_linear_probe_recall']}",
            flush=True,
        )

        arm_entry = {
            "seed": seed,
            "physics_mode": pm,
            "phase_weighted": phase_w,
            "high_power_keyhole": hp,
            "train_sec": train_sec,
            "dataset_stats": {
                "backend": ev_d["backend"],
                "eval_peak_T_max_K": ev_d["peak_T_max_K"],
                "eval_frac_traj_melt": ev_d["frac_traj_melt"],
                "eval_frac_traj_boil": ev_d["frac_traj_boil"],
            },
            "rollout_eval": rollout_metrics,
            "probe": probe_res,
            "final_loss": hist[-1]["loss"] if hist else None,
        }
        if ko_res is not None:
            arm_entry["knockout"] = ko_res
        arm_results[arm_name] = arm_entry
        if drive_sync_dir is not None:
            (out_dir / f"{arm_name}_partial.json").write_text(json.dumps(arm_entry, indent=2), encoding="utf-8")
            sync_to_drive(out_dir, drive_sync_dir)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute 2x2 factorial contrast summary (Physics effect vs. Loss effect vs. Interaction)
    summary_2x2 = {}
    if all(k in arm_results for k in ("A0_smooth_phase6x", "A1_smooth_uniform1x", "A2_stefan_uniform1x", "A3_stefan_phase6x")):
        def _get_l7(arm_k, field):
            ls = arm_results[arm_k]["probe"]["layer_stats"]
            return ls[min(7, len(ls) - 1)][field]

        for metric in ("raw_stretch_1811K", "sigma_pb_1811K", "dt_matched_sigma_pb_1811K", "z_gauss_1811K"):
            v00 = _get_l7("A1_smooth_uniform1x", metric)
            v01 = _get_l7("A0_smooth_phase6x", metric)
            v10 = _get_l7("A2_stefan_uniform1x", metric)
            v11 = _get_l7("A3_stefan_phase6x", metric)
            if None not in (v00, v01, v10, v11):
                summary_2x2[metric] = {
                    "A1_smooth_unif": v00,
                    "A0_smooth_6x": v01,
                    "A2_stefan_unif": v10,
                    "A3_stefan_6x": v11,
                    "main_effect_physics_stefan": round(0.5 * ((v10 - v00) + (v11 - v01)), 4),
                    "main_effect_loss_6x": round(0.5 * ((v01 - v00) + (v11 - v10)), 4),
                    "interaction_physics_x_loss": round((v11 - v10) - (v01 - v00), 4),
                }

    results = {
        "seed": seed,
        "config": {
            "seed": seed,
            "n_train_traj": n_train_traj, "n_eval_traj": n_eval_traj,
            "n_macro_steps": n_macro_steps, "epochs_step1": epochs_step1,
            "epochs_pushforward": epochs_pushforward, "d_model": d_model,
            "n_layers": n_layers, "n_null": n_null, "n_hutch": n_hutch,
        },
        "total_sec": round(time.monotonic() - t_all, 1),
        "factorial_2x2_L7": summary_2x2,
        "arms": arm_results,
    }
    (out_dir / "stage4c_deconfound_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _save_deconfound_plots(results, out_dir)
    if drive_sync_dir is not None:
        sync_to_drive(out_dir, drive_sync_dir)
    print(f"\n=== SPRINT 1A PART A (seed={seed}): 2x2 FACTORIAL L7 SUMMARY ===", flush=True)
    print(json.dumps(summary_2x2, indent=2), flush=True)
    return results


def aggregate_deconfound_multiseed(seed_reports: dict[int, dict], out_dir: Path) -> dict:
    """Aggregate 5-seed deconfound reports into exact mean/std/95%-CI summary for Paper-Track A Table 1."""
    seeds_sorted = sorted(seed_reports.keys())
    all_arms = sorted({a for r in seed_reports.values() for a in r.get("arms", {}).keys()})
    arm_agg: dict[str, dict] = {}
    for arm in all_arms:
        sub = [seed_reports[s]["arms"][arm] for s in seeds_sorted if arm in seed_reports[s].get("arms", {})]
        l7s = [e["probe"]["layer_stats"][min(7, len(e["probe"]["layer_stats"]) - 1)] for e in sub]
        l8s = [e["probe"]["layer_stats"][-1] for e in sub]
        def _iso(l7_entry, temp_key, field):
            sw = l7_entry.get("isotherm_sweep", {})
            return sw.get(str(temp_key), {}).get(field)

        arm_agg[arm] = {
            "n_seeds": len(sub),
            "mean_rollout_rmse_K": summarize_seeds([e["rollout_eval"]["mean_rollout_rmse_K"] for e in sub]),
            "melt_iou_mean": summarize_seeds([e["rollout_eval"]["melt_iou_mean"] for e in sub]),
            "raw_stretch_1811K": summarize_seeds([l["raw_stretch_1811K"] for l in l7s]),
            "dt_matched_sigma_pb_1811K": summarize_seeds([l["dt_matched_sigma_pb_1811K"] for l in l7s]),
            "z_gauss_1811K": summarize_seeds([l["z_gauss_1811K"] for l in l7s]),
            "dt_matched_sigma_pb_2100K": summarize_seeds([_iso(l, 2100, "dt_matched_sigma_pb") for l in l7s]),
            "dt_matched_sigma_pb_3134K": summarize_seeds([_iso(l, 3134, "dt_matched_sigma_pb") for l in l7s]),
            "z_gauss_3134K": summarize_seeds([_iso(l, 3134, "z_score_gauss") for l in l7s]),
            "dt_matched_sigma_pb_3300K": summarize_seeds([_iso(l, 3300, "dt_matched_sigma_pb") for l in l7s]),
            "z_gauss_3300K": summarize_seeds([_iso(l, 3300, "z_score_gauss") for l in l7s]),
            "L8_effective_rank": summarize_seeds([l["effective_rank"] for l in l8s]),
            "L8_participation_ratio": summarize_seeds([l["participation_ratio"] for l in l8s]),
            "L8_twonn_intrinsic_dim": summarize_seeds([l["twonn_intrinsic_dim"] for l in l8s]),
            "L7_melt_recall": summarize_seeds([l["melt_linear_probe_recall"] for l in l7s]),
        }
        # Aggregate Hutchinson L7 pullback ridge around 1610-1810 K
        h_l7_mush = []
        for e in sub:
            hl7_obj = e["probe"].get("hutchinson_pullback_tensor", {}).get("L7", {})
            hl7_bins = hl7_obj.get("bins", []) if isinstance(hl7_obj, dict) else []
            vals = [b["g_pb_norm"] for b in hl7_bins if 1500.0 <= b.get("T_mid", 0.0) <= 1900.0 and b.get("g_pb_norm") is not None]
            if vals:
                h_l7_mush.append(max(vals))
        if h_l7_mush:
            arm_agg[arm]["hutchinson_L7_mush_peak"] = summarize_seeds(h_l7_mush)

    fac_agg = {}
    for metric in ("dt_matched_sigma_pb_1811K", "z_gauss_1811K"):
        phys_vals = [seed_reports[s]["factorial_2x2_L7"][metric]["main_effect_physics_stefan"]
                     for s in seeds_sorted if metric in seed_reports[s].get("factorial_2x2_L7", {})]
        loss_vals = [seed_reports[s]["factorial_2x2_L7"][metric]["main_effect_loss_6x"]
                     for s in seeds_sorted if metric in seed_reports[s].get("factorial_2x2_L7", {})]
        if phys_vals:
            fac_agg[metric] = {
                "main_effect_physics_stefan": summarize_seeds(phys_vals),
                "main_effect_loss_6x": summarize_seeds(loss_vals),
            }

    gate_check = {}
    if "A4_stefan_keyhole_unif1x" in arm_agg:
        a4 = arm_agg["A4_stefan_keyhole_unif1x"]
        gate_check = {
            "A4_sigma1811_gt_1_45": bool(a4["dt_matched_sigma_pb_1811K"]["mean"] is not None and a4["dt_matched_sigma_pb_1811K"]["mean"] > 1.45),
            "A4_z1811_gt_10": bool(a4["z_gauss_1811K"]["mean"] is not None and a4["z_gauss_1811K"]["mean"] > 10.0),
            "A4_sigma3134_or_3300_gt_1_30": bool(
                (a4["dt_matched_sigma_pb_3134K"]["mean"] or 0.0) > 1.30
                or (a4["dt_matched_sigma_pb_3300K"]["mean"] or 0.0) > 1.30
            ),
        }

    summary = {
        "seeds": seeds_sorted,
        "n_seeds": len(seeds_sorted),
        "arms": arm_agg,
        "factorial_2x2_L7": fac_agg,
        "wp_a1_gate_check": gate_check,
    }
    (out_dir / "wp_a1_deconfound_multiseed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/paper_track_a/sprint1a_deconfound"))
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--n-steps", type=int, default=15)
    ap.add_argument("--ep1", type=int, default=20)
    ap.add_argument("--ep2", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--n-hutch", type=int, default=12)
    ap.add_argument("--seed", type=int, default=4203)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--existing-seed-json", type=Path, default=None, help="Optional existing seed=4203 report JSON to merge into 5-seed CI.")
    ap.add_argument("--save-all-ckpts", action="store_true")
    ap.add_argument("--arms", type=str, nargs="+", default=None)
    ap.add_argument("--force-torch", action="store_true")
    ap.add_argument("--drive-sync-dir", type=Path, default=None)
    ap.add_argument("--auto-unassign", action="store_true")
    args = ap.parse_args()
    try:
        if args.seeds is None:
            run_deconfound(
                out_dir=args.out_dir, n_train_traj=args.n_train, n_eval_traj=args.n_eval,
                n_macro_steps=args.n_steps, epochs_step1=args.ep1, epochs_pushforward=args.ep2,
                d_model=args.d_model, n_layers=args.n_layers, n_null=args.n_null, n_hutch=args.n_hutch,
                arms_subset=args.arms, force_torch=args.force_torch, seed=args.seed,
                save_all_ckpts=args.save_all_ckpts, drive_sync_dir=args.drive_sync_dir,
            )
        else:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            seed_reports: dict[int, dict] = {}
            ex = load_json_if_exists(args.existing_seed_json)
            if ex is not None:
                ex_seed = int(ex.get("seed", 4203))
                seed_reports[ex_seed] = ex
                print(f"[Deconfound Multi-Seed] Loaded existing seed={ex_seed} from {args.existing_seed_json}", flush=True)
            for s in args.seeds:
                s_dir = args.out_dir / f"seed_{s}"
                s_drive = (args.drive_sync_dir / f"seed_{s}") if args.drive_sync_dir else None
                existing_run = s_dir / "stage4c_deconfound_report.json"
                if existing_run.exists():
                    print(f"[Deconfound Multi-Seed] Reusing completed seed={s} from {existing_run}", flush=True)
                    seed_reports[s] = json.loads(existing_run.read_text(encoding="utf-8"))
                    continue
                rep = run_deconfound(
                    out_dir=s_dir, n_train_traj=args.n_train, n_eval_traj=args.n_eval,
                    n_macro_steps=args.n_steps, epochs_step1=args.ep1, epochs_pushforward=args.ep2,
                    d_model=args.d_model, n_layers=args.n_layers, n_null=args.n_null, n_hutch=args.n_hutch,
                    arms_subset=args.arms, force_torch=args.force_torch, seed=s,
                    save_all_ckpts=args.save_all_ckpts, drive_sync_dir=s_drive,
                )
                seed_reports[s] = rep
                aggregate_deconfound_multiseed(seed_reports, args.out_dir)
                if args.drive_sync_dir is not None:
                    sync_to_drive(args.out_dir, args.drive_sync_dir)
            summary = aggregate_deconfound_multiseed(seed_reports, args.out_dir)
            if args.drive_sync_dir is not None:
                sync_to_drive(args.out_dir, args.drive_sync_dir)
            print("\n=== WP-A1 DECONFOUND MULTI-SEED SUMMARY ===", flush=True)
            print(json.dumps(summary["wp_a1_gate_check"], indent=2), flush=True)
    finally:
        maybe_unassign_colab(args.auto_unassign)


if __name__ == "__main__":
    main()

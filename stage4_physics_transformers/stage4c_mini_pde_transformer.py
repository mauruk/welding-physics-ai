"""Stage 4C: Mini-3D-PDE-Transformer + Representation-Geometry Probe.

Learns a 3D transient Goldak heat-conduction neural PDE operator with 20x temporal coarsening
(dt_macro = 0.80 s = 20 explicit Warp substeps in ONE Transformer forward pass!) over an active
(64 x 32 x 16) 3D welding voxel grid (dx = 2.0 mm -> 512 4x4x4 3D spatio-temporal patches):
- 8-layer Pre-Norm 3D-Patch PDE Transformer (d_model=384, nhead=8, ~14.7M params) + local 3D CNN
  anti-checkerboard refinement + exact air boundary clamping.
- Trained in 2 phases on live batched NVIDIA Warp 3D trajectories:
    Phase 1: Phase-weighted 1-step operator loss (6x weight on molten pool >= 1811 K, 3x on HAZ)
             + Global Thermal Enthalpy Conservation regularizer.
    Phase 2: 3-step Autoregressive Pushforward Rollout fine-tuning for multi-second stability.
- Evaluated on 15-step Autoregressive Rollouts (= 12.0 s continuous 3D welding!) on unseen trajectories.
- Built-in Representation-Geometry Probe across ALL 9 Transformer depths (l = 0..8), linking
  directly to Christoph Maurer's neuronale-representationen & boundary-prompt-topology research:
    * Effective Rank (spectral entropy rank) & Participation Ratio
    * TwoNN Intrinsic Dimension (Facco et al. 2017)
    * 3-Class Phase Linear Separability (Cold / HAZ / Melt) & Melt-Boundary Fisher Ratio / AUROC
    * Phase-Boundary Spatial Embedding Stretch Factor across the T = 1811 K solid-liquid boundary!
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

from warp_heat_solver import (
    NX, NY, NZ, DX_MM, DX_M, YC_MM, K_W_MK, RHO_CP, H_CONV, EPS_RAD, SIGMA_SB,
    T_AMB_K, T_MELT_K, T_HAZ_K, DT_S, R_DIFF, VARIANT_PHYSICS,
    WeldSchedule, _build_step_arrays, _get_static_geometry, _init_warp,
)

# Active 3D crop centered on the T-joint welding zone (divisible by patch=4!)
IX0, IX1 = 20, 84   # 64 voxels = 128 mm along seam
IY0, IY1 = 11, 43   # 32 voxels = 64 mm across web
IZ0, IZ1 = 0, 16    # 16 voxels = 32 mm vertical (base plate + lower web)
CX, CY, CZ = IX1 - IX0, IY1 - IY0, IZ1 - IZ0  # 64, 32, 16
PATCH = 4
PX, PY, PZ = CX // PATCH, CY // PATCH, CZ // PATCH  # 16, 8, 4 -> 512 3D patch tokens!
N_PATCHES = PX * PY * PZ
SUBSTEPS_PER_MACRO = 20  # 20 x 0.04 s = 0.80 s macro PDE jump!
DT_MACRO_S = SUBSTEPS_PER_MACRO * DT_S


def _sample_pde_schedules(n: int, seed: int) -> list[WeldSchedule]:
    rng = random.Random(seed)
    out = []
    variants = ["thin_sheet", "medium_steel", "structural"]
    for _ in range(n):
        v = rng.choice(variants)
        if v == "thin_sheet":
            I1, I2, U, vel = rng.uniform(145, 200), rng.uniform(130, 185), 19.0, rng.uniform(6.0, 9.5)
        elif v == "medium_steel":
            I1, I2, U, vel = rng.uniform(170, 240), rng.uniform(150, 215), 24.0, rng.uniform(5.2, 8.8)
        else:
            I1, I2, U, vel = rng.uniform(210, 285), rng.uniform(185, 255), 30.0, rng.uniform(4.5, 7.5)
        out.append(WeldSchedule(
            variant=v,
            h_web_mm=float(rng.choice([40, 50, 60])),
            seam_len_mm=120.0,
            voltage_v=U,
            I_front_start_a=I1 * rng.uniform(0.82, 1.0),
            I_front_steady_a=I1,
            ramp_front_s=rng.uniform(0.8, 2.5),
            v_front_mm_s=vel,
            dir_front=rng.choice([1.0, -1.0]),
            dwell_s=rng.uniform(1.6, 5.6),
            I_back_start_a=I2 * rng.uniform(0.82, 1.0),
            I_back_steady_a=I2,
            ramp_back_s=rng.uniform(0.8, 2.5),
            v_back_mm_s=vel,
            dir_back=rng.choice([1.0, -1.0]),
        ))
    return out


def generate_3d_pde_dataset(
    n_trajectories: int = 160,
    n_macro_steps: int = 16,
    seed: int = 4203,
    batch_chunk: int = 64,
) -> dict:
    """Generate real 3D Goldak transient trajectories using NVIDIA Warp (or PyTorch CPU fallback).

    Captures macro snapshots every 0.80 s (20 explicit substeps), starting across diverse phases
    (cold start, mid front seam, cooling dwell, preheated back seam) so the Transformer learns
    heating, conduction, convection/radiation cooling, AND dual-seam preheat interaction!
    """
    t0 = time.monotonic()
    schedules = _sample_pde_schedules(n_trajectories, seed=seed)
    use_warp = _init_warp()

    T_all = np.empty((n_trajectories, n_macro_steps + 1, CX, CY, CZ), dtype=np.float16)
    Q_all = np.empty((n_trajectories, n_macro_steps, CX, CY, CZ), dtype=np.float16)
    M_all = np.empty((n_trajectories, CX, CY, CZ), dtype=np.float16)
    A_all = np.empty((n_trajectories, CX, CY, CZ), dtype=np.float16)

    # Precompute crop coordinates on CPU/GPU for analytical integrated Goldak heat input Q_crop
    xs_c = (np.arange(IX0, IX1, dtype=np.float32) + 0.5) * DX_MM
    ys_c = (np.arange(IY0, IY1, dtype=np.float32) + 0.5) * DX_MM
    zs_c = (np.arange(IZ0, IZ1, dtype=np.float32) + 0.5) * DX_MM
    Xc, Yc, Zc = np.meshgrid(xs_c, ys_c, zs_c, indexing="ij")
    dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xc_t = torch.from_numpy(Xc).to(dev_t)[None]
    Yc_t = torch.from_numpy(Yc).to(dev_t)[None]
    Zc_t = torch.from_numpy(Zc).to(dev_t)[None]

    rng_off = random.Random(seed + 77)
    warp_sim_sec = 0.0

    for b0 in range(0, n_trajectories, batch_chunk):
        sub_sc = schedules[b0 : b0 + batch_chunk]
        B = len(sub_sc)
        max_steps, x_pos, y_pos, z_pos, dir_x, power_w, phase = _build_step_arrays(sub_sc)

        # Pick diverse starting macro offset per chunk (0%, 25%, 50% into weld cycle)
        need_steps = n_macro_steps * SUBSTEPS_PER_MACRO
        start_step = 0
        if max_steps > need_steps + 20:
            start_step = rng_off.choice([0, min(max_steps - need_steps - 1, 140), min(max_steps - need_steps - 1, 320)])
        end_step = min(max_steps, start_step + need_steps)
        actual_macros = (end_step - start_step) // SUBSTEPS_PER_MACRO

        mask_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
        n_air_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
        a_np = np.empty(B, dtype=np.float32)
        cf_np = np.empty(B, dtype=np.float32)
        cr_np = np.empty(B, dtype=np.float32)
        c_f_np = np.empty(B, dtype=np.float32)
        c_r_np = np.empty(B, dtype=np.float32)
        for b, sc in enumerate(sub_sc):
            vp = VARIANT_PHYSICS[sc.variant]
            mf, na, ns = _get_static_geometry(sc.variant, sc.h_web_mm)
            mask_np[b], n_air_np[b] = mf, na
            a, cf, cr = vp["a_mm"], vp["cf_mm"], vp["cr_mm"]
            a_np[b], cf_np[b], cr_np[b] = a, cf, cr
            c_f_np[b] = ns * 6.0 * math.sqrt(3.0) * 0.6 / (a * a * cf * (math.pi ** 1.5)) * 1e9
            c_r_np[b] = ns * 6.0 * math.sqrt(3.0) * 1.4 / (a * a * cr * (math.pi ** 1.5)) * 1e9

        M_all[b0 : b0 + B] = mask_np[:, IX0:IX1, IY0:IY1, IZ0:IZ1].astype(np.float16)
        A_all[b0 : b0 + B] = n_air_np[:, IX0:IX1, IY0:IY1, IZ0:IZ1].astype(np.float16)

        # Compute integrated analytical Goldak heat source dT_source over each macro step in PyTorch
        a_t = torch.from_numpy(a_np).to(dev_t)[:, None, None, None]
        cf_t = torch.from_numpy(cf_np).to(dev_t)[:, None, None, None]
        cr_t = torch.from_numpy(cr_np).to(dev_t)[:, None, None, None]
        c_f_t = torch.from_numpy(c_f_np).to(dev_t)[:, None, None, None]
        c_r_t = torch.from_numpy(c_r_np).to(dev_t)[:, None, None, None]
        mask_c_t = torch.from_numpy(mask_np[:, IX0:IX1, IY0:IY1, IZ0:IZ1]).to(dev_t)

        t_sim0 = time.perf_counter()
        if use_warp:
            import warp as wp
            from warp_heat_solver import _WARP_KERNEL
            dev = "cuda"
            T_a = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
            T_b = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
            T_mf = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
            T_mb = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
            mask_wp = wp.array(mask_np, dtype=float, device=dev)
            n_air_wp = wp.array(n_air_np, dtype=float, device=dev)
            a_wp, cf_wp, cr_wp = wp.array(a_np, dtype=float, device=dev), wp.array(cf_np, dtype=float, device=dev), wp.array(cr_np, dtype=float, device=dev)
            c_f_wp, c_r_wp = wp.array(c_f_np, dtype=float, device=dev), wp.array(c_r_np, dtype=float, device=dev)
            xp_all, yp_all, zp_all = wp.array(x_pos, dtype=float, device=dev), wp.array(y_pos, dtype=float, device=dev), wp.array(z_pos, dtype=float, device=dev)
            dx_all, pw_all, ph_all = wp.array(dir_x, dtype=float, device=dev), wp.array(power_w, dtype=float, device=dev), wp.array(phase, dtype=int, device=dev)

            # Warmup up to start_step
            for s in range(start_step):
                wp.launch(_WARP_KERNEL, dim=(B, NX, NY, NZ), inputs=[
                    T_a, T_b, T_mf, T_mb, mask_wp, n_air_wp,
                    xp_all[s], yp_all[s], zp_all[s], dx_all[s], pw_all[s], ph_all[s],
                    a_wp, cf_wp, cr_wp, c_f_wp, c_r_wp,
                ], device=dev)
                T_a, T_b = T_b, T_a

            wp.synchronize()
            T_all[b0 : b0 + B, 0] = T_a.numpy()[:, IX0:IX1, IY0:IY1, IZ0:IZ1].astype(np.float16)

            for m in range(n_macro_steps):
                s0 = start_step + m * SUBSTEPS_PER_MACRO
                q_acc = torch.zeros((B, CX, CY, CZ), device=dev_t, dtype=torch.float32)
                for sub in range(SUBSTEPS_PER_MACRO):
                    s = s0 + sub
                    if s < max_steps:
                        wp.launch(_WARP_KERNEL, dim=(B, NX, NY, NZ), inputs=[
                            T_a, T_b, T_mf, T_mb, mask_wp, n_air_wp,
                            xp_all[s], yp_all[s], zp_all[s], dx_all[s], pw_all[s], ph_all[s],
                            a_wp, cf_wp, cr_wp, c_f_wp, c_r_wp,
                        ], device=dev)
                        T_a, T_b = T_b, T_a
                        pw_s = torch.from_numpy(power_w[s]).to(dev_t)[:, None, None, None]
                        if float(pw_s.max()) > 0.0:
                            x0_s = torch.from_numpy(x_pos[s]).to(dev_t)[:, None, None, None]
                            y0_s = torch.from_numpy(y_pos[s]).to(dev_t)[:, None, None, None]
                            z0_s = torch.from_numpy(z_pos[s]).to(dev_t)[:, None, None, None]
                            dx_s = torch.from_numpy(dir_x[s]).to(dev_t)[:, None, None, None]
                            xi = (Xc_t - x0_s) * dx_s
                            dy = Yc_t - y0_s
                            dz = Zc_t - z0_s
                            c_u = torch.where(xi >= 0.0, cf_t, cr_t)
                            co = torch.where(xi >= 0.0, c_f_t, c_r_t)
                            r2 = (xi / c_u) ** 2 + (dy / a_t) ** 2 + (dz / a_t) ** 2
                            qv = torch.where(r2 < 6.0, co * pw_s * torch.exp(-3.0 * r2), torch.zeros_like(r2)) * mask_c_t
                            q_acc += (qv / RHO_CP) * DT_S
                wp.synchronize()
                T_all[b0 : b0 + B, m + 1] = T_a.numpy()[:, IX0:IX1, IY0:IY1, IZ0:IZ1].astype(np.float16)
                Q_all[b0 : b0 + B, m] = q_acc.cpu().numpy().astype(np.float16)
            del T_a, T_b, T_mf, T_mb, mask_wp, n_air_wp, xp_all, yp_all, zp_all, dx_all, pw_all, ph_all
        else:
            # Exact PyTorch solver fallback on cropped grid (fast for local CPU smoke tests!)
            mask_b = mask_c_t > 0.5
            n_air_c = torch.from_numpy(n_air_np[:, IX0:IX1, IY0:IY1, IZ0:IZ1]).to(dev_t)
            padded_m = F.pad(mask_c_t[:, None], (1, 1, 1, 1, 1, 1), value=0.0)[:, 0]
            T = torch.full((B, CX, CY, CZ), T_AMB_K, device=dev_t, dtype=torch.float32)
            T_all[b0 : b0 + B, 0] = T.cpu().numpy().astype(np.float16)
            for m in range(n_macro_steps):
                s0 = start_step + m * SUBSTEPS_PER_MACRO
                q_acc = torch.zeros((B, CX, CY, CZ), device=dev_t, dtype=torch.float32)
                for sub in range(SUBSTEPS_PER_MACRO):
                    s = min(s0 + sub, max_steps - 1)
                    Tp = F.pad(T[:, None], (1, 1, 1, 1, 1, 1), mode="replicate")[:, 0]
                    lap = (
                        padded_m[:, 2:, 1:-1, 1:-1] * (Tp[:, 2:, 1:-1, 1:-1] - T)
                        + padded_m[:, :-2, 1:-1, 1:-1] * (Tp[:, :-2, 1:-1, 1:-1] - T)
                        + padded_m[:, 1:-1, 2:, 1:-1] * (Tp[:, 1:-1, 2:, 1:-1] - T)
                        + padded_m[:, 1:-1, :-2, 1:-1] * (Tp[:, 1:-1, :-2, 1:-1] - T)
                        + padded_m[:, 1:-1, 1:-1, 2:] * (Tp[:, 1:-1, 1:-1, 2:] - T)
                        + padded_m[:, 1:-1, 1:-1, :-2] * (Tp[:, 1:-1, 1:-1, :-2] - T)
                    )
                    cool = (H_CONV * (T - T_AMB_K) + EPS_RAD * SIGMA_SB * (T ** 4 - T_AMB_K ** 4)) * n_air_c / (RHO_CP * DX_M)
                    Tn = T + R_DIFF * lap - cool * DT_S
                    pw_s = torch.from_numpy(power_w[s]).to(dev_t)[:, None, None, None]
                    if float(pw_s.max()) > 0.0:
                        x0_s = torch.from_numpy(x_pos[s]).to(dev_t)[:, None, None, None]
                        y0_s = torch.from_numpy(y_pos[s]).to(dev_t)[:, None, None, None]
                        z0_s = torch.from_numpy(z_pos[s]).to(dev_t)[:, None, None, None]
                        dx_s = torch.from_numpy(dir_x[s]).to(dev_t)[:, None, None, None]
                        xi = (Xc_t - x0_s) * dx_s
                        dy = Yc_t - y0_s
                        dz = Zc_t - z0_s
                        c_u = torch.where(xi >= 0.0, cf_t, cr_t)
                        co = torch.where(xi >= 0.0, c_f_t, c_r_t)
                        r2 = (xi / c_u) ** 2 + (dy / a_t) ** 2 + (dz / a_t) ** 2
                        dT_s = torch.where(r2 < 6.0, co * pw_s * torch.exp(-3.0 * r2), torch.zeros_like(r2)) * mask_c_t / RHO_CP * DT_S
                        Tn = Tn + dT_s
                        q_acc += dT_s
                    T = torch.where(mask_b, Tn.clamp(T_AMB_K, 8000.0), torch.tensor(T_AMB_K, device=dev_t))
                T_all[b0 : b0 + B, m + 1] = T.cpu().numpy().astype(np.float16)
                Q_all[b0 : b0 + B, m] = q_acc.cpu().numpy().astype(np.float16)
        warp_sim_sec += time.perf_counter() - t_sim0

    return {
        "T": T_all, "Q": Q_all, "M": M_all, "A": A_all,
        "backend": "nvidia_warp" if use_warp else "torch_fallback",
        "gen_sec": round(time.monotonic() - t0, 2),
        "sim_ms_per_traj": round((warp_sim_sec * 1000.0) / max(n_trajectories, 1), 2),
    }


class PDETransformerBlock(nn.Module):
    def __init__(self, d_model: int = 384, nhead: int = 8, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class Mini3DPDETransformer(nn.Module):
    """3D Spatio-Temporal Patch-PDE-Transformer (~14.7M params) for 20x-coarsened Goldak 3D heat."""

    def __init__(self, d_model: int = 384, nhead: int = 8, n_layers: int = 8, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers

        # 3D patchify: (B, 4, 64, 32, 16) -> (B, D, 16, 8, 4) -> 512 tokens
        self.patch_embed = nn.Conv3d(4, d_model, kernel_size=PATCH, stride=PATCH)
        # Factorized 3D learnable positional embeddings (x, y, z)
        self.pos_x = nn.Parameter(torch.randn(1, PX, 1, 1, d_model) * 0.02)
        self.pos_y = nn.Parameter(torch.randn(1, 1, PY, 1, d_model) * 0.02)
        self.pos_z = nn.Parameter(torch.randn(1, 1, 1, PZ, d_model) * 0.02)

        self.blocks = nn.ModuleList([PDETransformerBlock(d_model, nhead, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.unpatch = nn.Linear(d_model, PATCH ** 3)

        # Lightweight local 3D CNN residual refinement removes patch-seam artifacts!
        self.local_refine = nn.Sequential(
            nn.Conv3d(5, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(24, 1, kernel_size=3, padding=1),
        )
        # Physics residual skip weight for integrated adiabatic Goldak heat input Q_src
        self.alpha_q = nn.Parameter(torch.tensor(0.35))

    def forward(
        self,
        T_curr: torch.Tensor,
        Q_src: torch.Tensor,
        mask: torch.Tensor,
        n_air: torch.Tensor,
        return_hidden_states: bool = False,
    ):
        B = T_curr.shape[0]
        x_in = torch.stack([
            (T_curr - T_AMB_K) / 2500.0,
            Q_src / 1000.0,
            mask,
            n_air / 6.0,
        ], dim=1)  # (B, 4, 64, 32, 16)

        tok = self.patch_embed(x_in).permute(0, 2, 3, 4, 1)  # (B, 16, 8, 4, D)
        tok = (tok + self.pos_x + self.pos_y + self.pos_z).reshape(B, N_PATCHES, self.d_model)

        hidden_states = [tok.detach()] if return_hidden_states else None
        for blk in self.blocks:
            tok = blk(tok)
            if return_hidden_states:
                hidden_states.append(tok.detach())

        tok = self.final_norm(tok)
        p_out = self.unpatch(tok).view(B, PX, PY, PZ, PATCH, PATCH, PATCH)
        delta_coarse = p_out.permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(B, 1, CX, CY, CZ)

        refine_in = torch.cat([delta_coarse, x_in], dim=1)  # (B, 5, 64, 32, 16)
        delta_T = self.alpha_q * Q_src + (delta_coarse + 0.25 * self.local_refine(refine_in)).squeeze(1) * 1000.0

        # Physics-exact air boundary condition & positive physical temperature range
        T_next = mask * (T_curr + delta_T).clamp(T_AMB_K, 8000.0) + (1.0 - mask) * T_AMB_K
        if return_hidden_states:
            return T_next, hidden_states
        return T_next


def pde_physics_loss(T_pred: torch.Tensor, T_true: torch.Tensor, T_curr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Phase-weighted 3D temperature loss (6x melt pool, 3x HAZ) + thermal enthalpy conservation."""
    hot = torch.maximum(T_true, T_curr)
    w = torch.where(hot >= T_MELT_K, 6.0, torch.where(hot >= T_HAZ_K, 3.0, 1.0)) * mask
    err = (T_pred - T_true) / 1000.0
    l_field = (w * (F.smooth_l1_loss(T_pred / 1000.0, T_true / 1000.0, reduction="none", beta=0.05) + 0.5 * err.pow(2))).sum() / (w.sum() + 1e-6)

    # Global thermal enthalpy conservation across steel volume: mean(T_pred - T_curr) == mean(T_true - T_curr)
    steel_cnt = mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
    dH_pred = ((T_pred - T_curr) * mask).sum(dim=(1, 2, 3)) / steel_cnt / 1000.0
    dH_true = ((T_true - T_curr) * mask).sum(dim=(1, 2, 3)) / steel_cnt / 1000.0
    l_energy = F.l1_loss(dH_pred, dH_true)
    return l_field + 0.4 * l_energy


@torch.no_grad()
def evaluate_autoregressive_rollout(model: Mini3DPDETransformer, eval_data: dict, device: torch.device) -> tuple[dict, dict]:
    """Run full M-step autoregressive 3D rollouts (= 12+ s continuous welding!) on unseen trajectories."""
    model.eval()
    T_gt = torch.from_numpy(eval_data["T"].astype(np.float32)).to(device)  # (B, M+1, X, Y, Z)
    Q_gt = torch.from_numpy(eval_data["Q"].astype(np.float32)).to(device)  # (B, M, X, Y, Z)
    M_gt = torch.from_numpy(eval_data["M"].astype(np.float32)).to(device)
    A_gt = torch.from_numpy(eval_data["A"].astype(np.float32)).to(device)

    B, Mp1 = T_gt.shape[0], T_gt.shape[1]
    n_steps = Mp1 - 1
    T_cur = T_gt[:, 0].clone()
    preds = [T_cur.cpu().numpy()]

    step_rmse, step_iou, step_peak_mae, step_energy_err = [], [], [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for m in range(n_steps):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            T_cur = model(T_cur, Q_gt[:, m], M_gt, A_gt).float()
        preds.append(T_cur.cpu().numpy())

        gt_m = T_gt[:, m + 1]
        steel = M_gt > 0.5
        mse = ((T_cur - gt_m)[steel] ** 2).mean()
        step_rmse.append(round(float(torch.sqrt(mse)), 2))

        pm = (T_cur >= T_MELT_K) & steel
        gm = (gt_m >= T_MELT_K) & steel
        inter = float((pm & gm).sum())
        union = float((pm | gm).sum())
        step_iou.append(round(inter / max(union, 1.0), 4))

        pk_pred = T_cur.amax(dim=(1, 2, 3))
        pk_gt = gt_m.amax(dim=(1, 2, 3))
        step_peak_mae.append(round(float((pk_pred - pk_gt).abs().mean()), 2))

        h_pred = ((T_cur - T_AMB_K) * M_gt).sum(dim=(1, 2, 3))
        h_gt = ((gt_m - T_AMB_K) * M_gt).sum(dim=(1, 2, 3)).clamp(min=1.0)
        step_energy_err.append(round(float(((h_pred - h_gt).abs() / h_gt).mean() * 100.0), 2))

    if device.type == "cuda":
        torch.cuda.synchronize()
    rollout_ms_per_traj = (time.perf_counter() - t0) * 1000.0 / max(B, 1)

    metrics = {
        "n_eval_trajectories": B,
        "rollout_steps": n_steps,
        "physical_horizon_s": round(n_steps * DT_MACRO_S, 2),
        "rmse_step1_K": step_rmse[0],
        "rmse_step5_K": step_rmse[min(4, n_steps - 1)],
        "rmse_final_K": step_rmse[-1],
        "mean_rollout_rmse_K": round(float(np.mean(step_rmse)), 2),
        "melt_iou_step1": step_iou[0],
        "melt_iou_mean": round(float(np.mean(step_iou)), 4),
        "melt_iou_final": step_iou[-1],
        "peak_T_mae_mean_K": round(float(np.mean(step_peak_mae)), 2),
        "enthalpy_err_mean_pct": round(float(np.mean(step_energy_err)), 2),
        "transformer_rollout_ms_per_traj": round(rollout_ms_per_traj, 2),
        "warp_sim_ms_per_traj": eval_data["sim_ms_per_traj"],
        "speedup_vs_warp": round(eval_data["sim_ms_per_traj"] / max(rollout_ms_per_traj, 1e-3), 2),
        "per_step_rmse_K": step_rmse,
        "per_step_melt_iou": step_iou,
    }
    vis = {
        "gt_final": T_gt[0, -1].cpu().numpy(),
        "pred_final": preds[-1][0],
        "mask": M_gt[0].cpu().numpy(),
        "per_step_rmse_K": step_rmse,
        "per_step_melt_iou": step_iou,
    }
    return metrics, vis


def _twonn_intrinsic_dim(X: np.ndarray, max_points: int = 800) -> float:
    """TwoNN intrinsic dimension estimator (Facco et al., Scientific Reports 2017)."""
    if len(X) < 12:
        return 0.0
    if len(X) > max_points:
        idx = np.linspace(0, len(X) - 1, max_points, dtype=int)
        X = X[idx]
    X = X.astype(np.float64)
    # Break exact tie degeneracies on uniform cold patches with infinitesimal deterministic jitter
    rng_j = np.random.default_rng(42)
    scale = max(float(np.std(X)), 1e-6)
    X = X + rng_j.normal(0.0, 1e-5 * scale, size=X.shape)
    sq = np.sum(X * X, axis=1, keepdims=True)
    d2 = np.maximum(sq + sq.T - 2.0 * (X @ X.T), 0.0)
    np.fill_diagonal(d2, np.inf)
    part = np.partition(d2, 1, axis=1)[:, :2]
    r1 = np.sqrt(np.maximum(part[:, 0], 1e-12))
    r2 = np.sqrt(np.maximum(part[:, 1], 1e-12))
    mu = np.clip(r2 / r1, 1.0 + 1e-6, 1e6)
    mu_sorted = np.sort(mu)
    # Trim top 5% extreme outliers per Facco et al.
    k = max(10, int(len(mu_sorted) * 0.95))
    mu_s = mu_sorted[:k]
    F_emp = np.arange(1, k + 1, dtype=np.float64) / (len(mu_sorted) + 1.0)
    x_v = np.log(mu_s)
    y_v = -np.log(1.0 - F_emp)
    d_est = float(np.dot(x_v, y_v) / max(np.dot(x_v, x_v), 1e-12))
    return round(d_est, 3)


@torch.no_grad()
def probe_representation_geometry(model: Mini3DPDETransformer, eval_data: dict, device: torch.device) -> list[dict]:
    """Layer-wise Representation-Geometry Probe across the T = 1811 K solid-liquid phase boundary!

    Computes for EVERY Transformer depth l = 0..L:
      1) Effective Rank (spectral entropy rank) & Participation Ratio on active steel 3D patches
      2) TwoNN Intrinsic Dimension (Facco et al. 2017)
      3) Melt-vs-HAZ Fisher Discriminant Ratio & Ridge Linear Probe 3-Class Phase Accuracy (Cold/HAZ/Melt)
      4) Phase-Boundary Spatial Embedding Stretch Factor:
         mean ||h(p_i) - h(p_j)|| across adjacent 3D patches straddling T = 1811 K
         divided by mean ||h(p_i) - h(p_j)|| across adjacent interior steel patches!
    """
    model.eval()
    B_probe = min(12, eval_data["T"].shape[0])
    # Select an active molten-pool snapshot per trajectory so the 1811 K phase boundary is present
    n_m = eval_data["Q"].shape[1]
    T_slice = eval_data["T"][:B_probe, :n_m].astype(np.float32)
    best_steps = [int(np.argmax(T_slice[b].reshape(n_m, -1).max(axis=1))) for b in range(B_probe)]
    T_b = torch.from_numpy(np.stack([eval_data["T"][b, best_steps[b]] for b in range(B_probe)]).astype(np.float32)).to(device)
    Q_b = torch.from_numpy(np.stack([eval_data["Q"][b, best_steps[b]] for b in range(B_probe)]).astype(np.float32)).to(device)
    M_b = torch.from_numpy(eval_data["M"][:B_probe].astype(np.float32)).to(device)
    A_b = torch.from_numpy(eval_data["A"][:B_probe].astype(np.float32)).to(device)

    _, hiddens = model(T_b, Q_b, M_b, A_b, return_hidden_states=True)

    # Patch-level physical phase labels from T_b (B_probe, 16, 8, 4)
    T_patch_max = F.max_pool3d(T_b[:, None], kernel_size=PATCH, stride=PATCH)[:, 0].cpu().numpy()  # (B, 16, 8, 4)
    M_patch_max = F.max_pool3d(M_b[:, None], kernel_size=PATCH, stride=PATCH)[:, 0].cpu().numpy()
    steel_p = M_patch_max > 0.5
    # 0 = Cold (<900 K), 1 = HAZ (900..1811 K), 2 = Melt (>=1811 K)
    phase_3d = np.where(T_patch_max >= T_MELT_K, 2, np.where(T_patch_max >= T_HAZ_K, 1, 0))

    steel_flat = steel_p.reshape(-1)
    y_flat = phase_3d.reshape(-1)[steel_flat]
    warm_flat = (T_patch_max.reshape(-1)[steel_flat] > 310.0)
    # Train/test split across trajectories for zero-leakage linear probe
    n_steel_per_b = steel_p.reshape(B_probe, -1).sum(axis=1)
    split_pt = int(n_steel_per_b[: max(1, B_probe // 2)].sum())

    layer_stats = []
    for l_idx, H_t in enumerate(hiddens):
        H_np = H_t.float().cpu().numpy()                         # (B, 512, D)
        H_grid = H_np.reshape(B_probe, PX, PY, PZ, -1)           # (B, 16, 8, 4, D)
        H_steel = H_np.reshape(-1, H_np.shape[-1])[steel_flat]   # (N_steel, D)

        # 1) Spectral Effective Rank & Participation Ratio
        Hc = H_steel - H_steel.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(Hc, full_matrices=False)
        eig = sv ** 2
        p_eig = eig / max(float(eig.sum()), 1e-12)
        p_pos = p_eig[p_eig > 1e-12]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
        part_ratio = float((eig.sum() ** 2) / max(float((eig ** 2).sum()), 1e-12))

        # 2) TwoNN Intrinsic Dimension on thermally active steel manifold (avoids cold lattice degeneracy)
        H_active = H_steel[warm_flat] if int(warm_flat.sum()) >= 30 else H_steel
        id_twonn = _twonn_intrinsic_dim(H_active, max_points=700)

        # 3) Melt-vs-HAZ Fisher Discriminant Ratio & Class-Balanced Ridge Linear Probe
        melt_vecs = H_steel[y_flat == 2]
        haz_vecs = H_steel[y_flat == 1]
        if len(melt_vecs) >= 3 and len(haz_vecs) >= 3:
            mu_m, mu_h = melt_vecs.mean(axis=0), haz_vecs.mean(axis=0)
            sep_sq = float(np.sum((mu_m - mu_h) ** 2))
            var_w = float(np.mean(np.sum((melt_vecs - mu_m) ** 2, axis=1)) + np.mean(np.sum((haz_vecs - mu_h) ** 2, axis=1)))
            fisher = sep_sq / max(var_w, 1e-8)
        else:
            fisher = 0.0

        # Class-balanced closed-form ridge linear probe (Cold / HAZ / Melt) on held-out half of trajectories
        Xtr, Ytr = H_steel[:split_pt], y_flat[:split_pt]
        Xte, Yte = H_steel[split_pt:], y_flat[split_pt:]
        if len(Xtr) > 10 and len(Xte) > 10:
            Xtr_b = np.concatenate([Xtr, np.ones((len(Xtr), 1))], axis=1)
            Xte_b = np.concatenate([Xte, np.ones((len(Xte), 1))], axis=1)
            Yoh = np.eye(3)[Ytr]
            counts = np.bincount(Ytr, minlength=3).astype(np.float64)
            cls_w = len(Ytr) / np.maximum(3.0 * counts, 1.0)
            sw = cls_w[Ytr][:, None]
            W = np.linalg.solve((Xtr_b * sw).T @ Xtr_b + 5.0 * np.eye(Xtr_b.shape[1]), (Xtr_b * sw).T @ Yoh)
            pred_te = np.argmax(Xte_b @ W, axis=1)
            probe_acc = float(np.mean(pred_te == Yte))
            melt_mask_te = (Yte == 2)
            melt_recall = float(np.mean(pred_te[melt_mask_te] == 2)) if melt_mask_te.sum() > 0 else 0.0
        else:
            probe_acc, melt_recall = 0.0, 0.0

        # 4) Spatial Embedding Stretch Factor across the T = 1811 K Solid-Liquid Phase Boundary!
        boundary_jumps, interior_jumps = [], []
        for axis in (1, 2, 3):  # adjacent 3D patch pairs along X, Y, Z
            sl0 = [slice(None)] * 4
            sl1 = [slice(None)] * 4
            sl0[axis] = slice(0, -1)
            sl1[axis] = slice(1, None)
            t0_s, t1_s = tuple(sl0), tuple(sl1)
            both_steel = steel_p[t0_s] & steel_p[t1_s]
            if not np.any(both_steel):
                continue
            p0, p1 = phase_3d[t0_s], phase_3d[t1_s]
            cross_melt = both_steel & ((p0 == 2) ^ (p1 == 2))
            same_phase = both_steel & (p0 == p1)
            diffs = np.linalg.norm(H_grid[t0_s] - H_grid[t1_s], axis=-1)
            if np.any(cross_melt):
                boundary_jumps.append(float(diffs[cross_melt].mean()))
            if np.any(same_phase):
                interior_jumps.append(float(diffs[same_phase].mean()))

        b_jump = float(np.mean(boundary_jumps)) if boundary_jumps else 0.0
        i_jump = float(np.mean(interior_jumps)) if interior_jumps else 1.0
        stretch_ratio = b_jump / max(i_jump, 1e-8)

        layer_stats.append({
            "layer": l_idx,
            "name": "patch_embed" if l_idx == 0 else f"block_{l_idx}",
            "effective_rank": round(eff_rank, 2),
            "participation_ratio": round(part_ratio, 2),
            "twonn_intrinsic_dim": id_twonn,
            "melt_vs_haz_fisher": round(fisher, 4),
            "phase_linear_probe_acc": round(probe_acc, 4),
            "melt_linear_probe_recall": round(melt_recall, 4),
            "boundary_stretch_1811K": round(stretch_ratio, 3),
        })
    return layer_stats


def _save_stage4c_plots(vis: dict, geom_stats: list[dict], out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Plot 1: 3D Rollout Thermal Slice Comparison + Multi-Step Error Curves
        gt, pr, mk = vis["gt_final"], vis["pred_final"], vis["mask"]
        iz_surf = 2  # top surface of base plate (z=5 mm)
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), dpi=150)

        im0 = axes[0, 0].imshow(gt[:, :, iz_surf].T, origin="lower", cmap="inferno", vmin=293, vmax=3200, aspect="auto")
        axes[0, 0].contour(gt[:, :, iz_surf].T, levels=[1811.0], colors=["cyan"], linewidths=1.2)
        axes[0, 0].set_title("NVIDIA Warp 3D GT (Final Step, z=5mm, cyan=1811K)")
        plt.colorbar(im0, ax=axes[0, 0], label="T (K)")

        im1 = axes[0, 1].imshow(pr[:, :, iz_surf].T, origin="lower", cmap="inferno", vmin=293, vmax=3200, aspect="auto")
        axes[0, 1].contour(pr[:, :, iz_surf].T, levels=[1811.0], colors=["cyan"], linewidths=1.2)
        axes[0, 1].set_title("Mini-3D-PDE-Transformer Autoregressive Rollout")
        plt.colorbar(im1, ax=axes[0, 1], label="T (K)")

        err = np.abs(pr[:, :, iz_surf] - gt[:, :, iz_surf]) * mk[:, :, iz_surf]
        im2 = axes[1, 0].imshow(err.T, origin="lower", cmap="magma", vmin=0, vmax=250, aspect="auto")
        axes[1, 0].set_title("Absolute Error |T_pred - T_Warp| (K)")
        plt.colorbar(im2, ax=axes[1, 0], label="|dT| (K)")

        steps = np.arange(1, len(vis["per_step_rmse_K"]) + 1) * DT_MACRO_S
        ax_r = axes[1, 1]
        ax_r.plot(steps, vis["per_step_rmse_K"], "o-", color="#d62728", lw=2, label="3D Steel RMSE (K)")
        ax_r.set_xlabel("Autoregressive Rollout Time (s)")
        ax_r.set_ylabel("3D Steel RMSE (K)", color="#d62728")
        ax_r.grid(alpha=0.3)
        ax_i = ax_r.twinx()
        ax_i.plot(steps, vis["per_step_melt_iou"], "s--", color="#1f77b4", lw=2, label="3D Melt-Pool IoU (T>=1811K)")
        ax_i.set_ylabel("Melt-Pool 3D IoU", color="#1f77b4")
        ax_i.set_ylim(0.0, 1.05)
        ax_r.set_title("Autoregressive Stability Over Continuous Welding")
        fig.tight_layout()
        fig.savefig(out_dir / "stage4c_pde_rollout.png", bbox_inches="tight")
        plt.close(fig)

        # Plot 2: Layer-wise Representation Geometry across the 1811 K Solid-Liquid Phase Boundary!
        layers = [g["layer"] for g in geom_stats]
        fig2, ax2 = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
        ax2[0, 0].plot(layers, [g["effective_rank"] for g in geom_stats], "o-", color="#1f77b4", lw=2, label="Effective Rank")
        ax2[0, 0].plot(layers, [g["participation_ratio"] for g in geom_stats], "s--", color="#ff7f0e", lw=2, label="Participation Ratio")
        ax2[0, 0].set_title("Representation Dimensionality Across Depth")
        ax2[0, 0].set_xlabel("Transformer Layer (0=PatchEmbed .. L)")
        ax2[0, 0].legend(); ax2[0, 0].grid(alpha=0.3)

        ax2[0, 1].plot(layers, [g["twonn_intrinsic_dim"] for g in geom_stats], "o-", color="#2ca02c", lw=2)
        ax2[0, 1].set_title("TwoNN Intrinsic Dimension of 3D Steel Patches")
        ax2[0, 1].set_xlabel("Transformer Layer")
        ax2[0, 1].set_ylabel("Intrinsic Dim (d_TwoNN)"); ax2[0, 1].grid(alpha=0.3)

        ax2[1, 0].plot(layers, [g["boundary_stretch_1811K"] for g in geom_stats], "o-", color="#d62728", lw=2.2)
        ax2[1, 0].axhline(1.0, color="gray", ls="--", lw=1)
        ax2[1, 0].set_title("Phase-Boundary Spatial Embedding Stretch (T = 1811 K)")
        ax2[1, 0].set_xlabel("Transformer Layer")
        ax2[1, 0].set_ylabel("||dh_boundary|| / ||dh_interior||"); ax2[1, 0].grid(alpha=0.3)

        ax2[1, 1].plot(layers, [g["melt_vs_haz_fisher"] for g in geom_stats], "o-", color="#9467bd", lw=2, label="Melt vs HAZ Fisher Ratio")
        ax2_r = ax2[1, 1].twinx()
        ax2_r.plot(layers, [g["phase_linear_probe_acc"] * 100.0 for g in geom_stats], "s--", color="#17becf", lw=2, label="3-Phase Probe Acc (%)")
        ax2[1, 1].set_title("Solid/HAZ/Liquid Phase Separability Across Layers")
        ax2[1, 1].set_xlabel("Transformer Layer")
        ax2[1, 1].set_ylabel("Fisher Ratio", color="#9467bd")
        ax2_r.set_ylabel("Linear Probe Acc (%)", color="#17becf")
        ax2[1, 1].grid(alpha=0.3)

        fig2.tight_layout()
        fig2.savefig(out_dir / "stage4c_repr_geometry.png", bbox_inches="tight")
        plt.close(fig2)
    except Exception as e:
        print(f"  [Plot warning Stage 4C]: {e}", flush=True)


def train_stage4c(
    n_train_traj: int = 160,
    n_eval_traj: int = 24,
    n_macro_steps: int = 15,
    epochs_step1: int = 22,
    epochs_pushforward: int = 10,
    batch_size: int = 24,
    d_model: int = 384,
    n_layers: int = 8,
    out_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = out_dir or Path("/content/runs/stage4c_mini_pde_transformer")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Stage 4C Mini-PDE-Transformer] Generating {n_train_traj} train + {n_eval_traj} eval 3D Goldak trajectories ({n_macro_steps} steps x {DT_MACRO_S:.2f}s)...", flush=True)
    tr_data = generate_3d_pde_dataset(n_train_traj, n_macro_steps=n_macro_steps, seed=4203)
    ev_data = generate_3d_pde_dataset(n_eval_traj, n_macro_steps=n_macro_steps, seed=9903)
    print(f"  Data ready ({tr_data['backend']}) in {tr_data['gen_sec'] + ev_data['gen_sec']:.1f}s | {n_train_traj * n_macro_steps:,} 3D PDE transitions", flush=True)

    model = Mini3DPDETransformer(d_model=d_model, n_layers=n_layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Stage 4C Mini-PDE-Transformer] Parameters: {n_params/1e6:.2f}M (512 3D patches, 20x temporal coarsening) | device={device}", flush=True)

    T_tr = tr_data["T"]  # (N, M+1, 64, 32, 16) fp16
    Q_tr = tr_data["Q"]
    M_tr = tr_data["M"]
    A_tr = tr_data["A"]

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    total_epochs = epochs_step1 + epochs_pushforward
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_epochs, 1))

    # Build flat index of (traj_i, step_m) pairs for Phase 1
    pairs_1 = [(i, m) for i in range(n_train_traj) for m in range(n_macro_steps)]
    pairs_pf = [(i, m) for i in range(n_train_traj) for m in range(max(1, n_macro_steps - 2))]
    rng = random.Random(4203)
    t0 = time.monotonic()
    history = []

    # Phase 1: 1-Step 3D Operator Training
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
        if ep == 1 or ep % 5 == 0 or ep == epochs_step1:
            print(f"  [Phase 1: 1-step] Epoch {ep:2d}/{epochs_step1} | loss={avg_l:.5f} | {time.monotonic()-t0:.1f}s", flush=True)

    # Phase 2: 3-Step Autoregressive Pushforward Fine-Tuning
    k_roll = min(3, n_macro_steps)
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
                    sr = [min(s + r, n_macro_steps - 1) for s in sm]
                    Qb = torch.from_numpy(Q_tr[ti, sr].astype(np.float32)).to(device)
                    Tn = torch.from_numpy(T_tr[ti, [s + 1 for s in sr]].astype(np.float32)).to(device)
                    nxt = model(cur, Qb, Mb, Ab)
                    loss_pf = loss_pf + pde_physics_loss(nxt, Tn, cur, Mb) / k_roll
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
        if ep == 1 or ep % 5 == 0 or ep == epochs_pushforward:
            print(f"  [Phase 2: {k_roll}-step pushforward] Epoch {ep:2d}/{epochs_pushforward} | loss={avg_l:.5f} | {time.monotonic()-t0:.1f}s", flush=True)

    train_sec = time.monotonic() - t0
    rollout_metrics, vis = evaluate_autoregressive_rollout(model, ev_data, device)
    geom_stats = probe_representation_geometry(model, ev_data, device)

    torch.save(model.state_dict(), out_dir / "mini_3d_pde_transformer.pt")
    _save_stage4c_plots(vis, geom_stats, out_dir)

    report = {
        "model_params_M": round(n_params / 1e6, 2),
        "grid_shape": [CX, CY, CZ],
        "n_patches": N_PATCHES,
        "dt_macro_s": DT_MACRO_S,
        "temporal_coarsening_x": SUBSTEPS_PER_MACRO,
        "train_trajectories": n_train_traj,
        "train_sec": round(train_sec, 1),
        "rollout_eval": rollout_metrics,
        "representation_geometry_probe": geom_stats,
        "history": history,
    }
    (out_dir / "pde_transformer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== STAGE 4C MINI-3D-PDE-TRANSFORMER & REPRESENTATION-GEOMETRY SUMMARY ===", flush=True)
    print(json.dumps({
        "rollout": {k: v for k, v in rollout_metrics.items() if not isinstance(v, list)},
        "repr_geom_layer0_vs_mid_vs_last": [geom_stats[0], geom_stats[len(geom_stats) // 2], geom_stats[-1]],
    }, indent=2), flush=True)
    return report


if __name__ == "__main__":
    train_stage4c()

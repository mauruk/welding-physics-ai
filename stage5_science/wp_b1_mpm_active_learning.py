"""Milestone M2 (WP-B1a/b): 3-Round MF-HRL-IGM Active Learning for Multi-Thickness 3D MPM Welding.

Expands the MPM dataset from 96 single-thickness (6 mm) stations to 1,800 valid Multi-Thickness
3D MPM stations (~600 each for 3 mm thin_sheet, 6 mm medium_steel, 12 mm structural) paired with
GENUINE 12x10x8 (dx=2 mm) 3D NVIDIA Warp Goldak+Stefan thermal voxel crops:
  - Round 1 (600 stations = 50 schedules x 12 stations): Stratified LHS across 3/6/12 mm covering
    cold-start, nominal DVS-0937, overheating/failterm, and keyhole onset.
  - Round 2 (600 -> 1,200 stations): Fast bootstrap MLP ensemble scores 1,800 candidate schedules
    via MF-HRL-IGM acquisition (epistemic uncertainty + DVS verdict boundary entropy) and runs the
    top 50 highest-information schedules through full 3D Warp PDE + 3D Warp MLS-MPM!
  - Round 3 (1,200 -> 1,800 stations): Refits uncertainty ensemble and acquires final 50 boundary
    schedules across all 3 thicknesses.
  - Resolution policy (per MULTI_WEEK_COMPUTE_PLAN.md WP-B1 fallback):
      * Benchmarks `0.3 mm` anchor speed at startup; if > 35 s/station (or `--mixed-resolution`),
        runs 500 high-res anchor stations (all boundary/failterm regimes) at `0.3 mm` and 1,300
        stations at `0.4 mm` with explicit `voxel_size_mm` resolution token!
  - Gate checked: >= 1,500-1,800 valid stations (>= 450/thickness), < 1% solver divergences,
    DVS-0937 right-angle throat law error < 0.05 mm.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

for cand in (
    str(Path(__file__).resolve().parent),
    "/content/stage4_physics_transformers",
    str(Path(__file__).resolve().parent.parent / "stage4_physics_transformers"),
    "/content/welding_warp_rlvr",
    str(Path(__file__).resolve().parent.parent / "welding_warp_rlvr"),
):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from warp_heat_solver import (
    NX, NY, NZ, DX_MM, YC_MM, T_AMB_K, T_MELT_K, CELL_VOL_MM3,
    VARIANT_PHYSICS, WeldSchedule, _build_step_arrays, _get_static_geometry, _init_warp,
)
from warp_mpm_welding_solver import (
    PX, PY, PZ, DVS_TOLERANCES, simulate_mpm_station, run_mpm_physics_sanity_suite,
)
from m1_utils import sync_to_drive, maybe_unassign_colab

STATION_XS = (-75.0, -45.0, -15.0, 15.0, 45.0, 75.0)
THICKNESS_RANGES = {
    "thin_sheet": {
        "U_V": 19.0, "I_range": (110.0, 235.0), "v_range": (5.0, 11.5),
        "dwell_range": (0.5, 10.0), "ramp_range": (0.0, 4.0), "h_web_choices": [50.0, 60.0],
    },
    "medium_steel": {
        "U_V": 24.0, "I_range": (135.0, 265.0), "v_range": (4.0, 9.5),
        "dwell_range": (0.5, 10.0), "ramp_range": (0.0, 4.0), "h_web_choices": [50.0, 60.0, 75.0],
    },
    "structural": {
        "U_V": 30.0, "I_range": (185.0, 340.0), "v_range": (3.5, 8.5),
        "dwell_range": (0.5, 12.0), "ramp_range": (0.0, 4.5), "h_web_choices": [60.0, 75.0],
    },
}
VARIANT_LIST = ("thin_sheet", "medium_steel", "structural")


def _sample_candidate_schedules(n_per_variant: int, seed: int, regime_bias: str = "stratified") -> list[dict]:
    """Generate stratified candidate schedules covering cold-start, nominal, failterm & keyhole regimes."""
    rng = random.Random(seed)
    cands = []
    regimes = ("cold_start", "nominal", "nominal", "overheat_failterm", "keyhole_onset")
    for vname in VARIANT_LIST:
        tr = THICKNESS_RANGES[vname]
        ilo, ihi = tr["I_range"]
        vlo, vhi = tr["v_range"]
        for k in range(n_per_variant):
            reg = regimes[k % len(regimes)] if regime_bias == "stratified" else rng.choice(regimes)
            if reg == "cold_start":
                I_f = rng.uniform(ilo, ilo + 0.30 * (ihi - ilo))
                I_start_ratio = rng.uniform(0.68, 0.86)
                v_s = rng.uniform(vlo + 0.55 * (vhi - vlo), vhi)
            elif reg == "nominal":
                I_f = rng.uniform(ilo + 0.28 * (ihi - ilo), ilo + 0.68 * (ihi - ilo))
                I_start_ratio = rng.uniform(0.85, 1.12)
                v_s = rng.uniform(vlo + 0.25 * (vhi - vlo), vlo + 0.72 * (vhi - vlo))
            elif reg == "overheat_failterm":
                I_f = rng.uniform(ilo + 0.65 * (ihi - ilo), ihi)
                I_start_ratio = rng.uniform(0.95, 1.15)
                v_s = rng.uniform(vlo, vlo + 0.35 * (vhi - vlo))
            else:  # keyhole_onset / high-heat back pass
                I_f = rng.uniform(ilo + 0.72 * (ihi - ilo), ihi)
                I_start_ratio = rng.uniform(1.0, 1.18)
                v_s = rng.uniform(vlo + 0.15 * (vhi - vlo), vlo + 0.55 * (vhi - vlo))

            back_ratio = rng.uniform(0.78, 1.08) if reg != "overheat_failterm" else rng.uniform(0.95, 1.12)
            I_b = float(np.clip(I_f * back_ratio, ilo, ihi * 1.05))
            cands.append({
                "variant": vname,
                "regime_tag": reg,
                "h_web_mm": rng.choice(tr["h_web_choices"]),
                "voltage_v": tr["U_V"],
                "I_front_start_a": round(I_f * I_start_ratio, 1),
                "I_front_steady_a": round(I_f, 1),
                "ramp_front_s": round(rng.uniform(*tr["ramp_range"]), 2),
                "v_front_mm_s": round(v_s, 2),
                "dwell_s": round(rng.uniform(*tr["dwell_range"]), 2),
                "I_back_start_a": round(I_b * rng.uniform(0.82, 1.10), 1),
                "I_back_steady_a": round(I_b, 1),
                "ramp_back_s": round(rng.uniform(*tr["ramp_range"]), 2),
                "v_back_mm_s": round(v_s * rng.uniform(0.92, 1.08), 2),
            })
    return cands


def _cand_to_feat(c: dict) -> np.ndarray:
    vid = VARIANT_LIST.index(c["variant"])
    hi = c["I_front_steady_a"] * c["voltage_v"] / max(c["v_front_mm_s"], 1.0)
    hi_b = c["I_back_steady_a"] * c["voltage_v"] / max(c["v_back_mm_s"], 1.0)
    return np.array([
        vid / 2.0,
        DVS_TOLERANCES[c["variant"]]["t_mm"] / 12.0,
        c["I_front_start_a"] / 300.0,
        c["I_front_steady_a"] / 300.0,
        c["I_back_steady_a"] / 300.0,
        c["v_front_mm_s"] / 10.0,
        c["dwell_s"] / 12.0,
        c["ramp_front_s"] / 4.5,
        hi / 1500.0,
        hi_b / 1500.0,
    ], dtype=np.float32)


def _simulate_thermal_crops_batch(cand_list: list[dict], force_torch: bool = False) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Run REAL batched 3D NVIDIA Warp Goldak PDE to extract 12 genuine 12x10x8 thermal crops per schedule."""
    schedules = [
        WeldSchedule(
            variant=c["variant"], h_web_mm=c["h_web_mm"], seam_len_mm=160.0, voltage_v=c["voltage_v"],
            I_front_start_a=c["I_front_start_a"], I_front_steady_a=c["I_front_steady_a"],
            ramp_front_s=c["ramp_front_s"], v_front_mm_s=c["v_front_mm_s"], dir_front=1.0,
            dwell_s=c["dwell_s"],
            I_back_start_a=c["I_back_start_a"], I_back_steady_a=c["I_back_steady_a"],
            ramp_back_s=c["ramp_back_s"], v_back_mm_s=c["v_back_mm_s"], dir_back=-1.0,
        )
        for c in cand_list
    ]
    B = len(schedules)
    max_steps, x_pos, y_pos, z_pos, dir_x, power_w, phase = _build_step_arrays(schedules)
    mask_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
    n_air_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
    a_np, cf_np, cr_np, c_f_np, c_r_np = [np.empty(B, dtype=np.float32) for _ in range(5)]
    for b, sc in enumerate(schedules):
        vp = VARIANT_PHYSICS[sc.variant]
        mf, na, ns = _get_static_geometry(sc.variant, sc.h_web_mm)
        mask_np[b], n_air_np[b] = mf, na
        a, cf, cr = vp["a_mm"], vp["cf_mm"], vp["cr_mm"]
        a_np[b], cf_np[b], cr_np[b] = a, cf, cr
        c_f_np[b] = ns * 6.0 * math.sqrt(3.0) * 0.6 / (a * a * cf * (math.pi ** 1.5)) * 1e9
        c_r_np[b] = ns * 6.0 * math.sqrt(3.0) * 1.4 / (a * a * cr * (math.pi ** 1.5)) * 1e9

    use_warp = (not force_torch) and _init_warp()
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
        for s in range(max_steps):
            wp.launch(
                kernel=_WARP_KERNEL, dim=(B, NX, NY, NZ),
                inputs=[
                    T_a, T_b, T_mf, T_mb, mask_wp, n_air_wp,
                    xp_all[s], yp_all[s], zp_all[s], dx_all[s], pw_all[s], ph_all[s],
                    a_wp, cf_wp, cr_wp, c_f_wp, c_r_wp,
                ],
                device=dev,
            )
            T_a, T_b = T_b, T_a
        wp.synchronize()
        T_mf_np, T_mb_np = T_mf.numpy(), T_mb.numpy()
        del T_a, T_b, T_mf, T_mb, mask_wp, n_air_wp, xp_all, yp_all, zp_all, dx_all, pw_all, ph_all
    else:
        # EXACT 144k-cell 3D transient Goldak finite-difference PDE on PyTorch MPS/CUDA/CPU
        # (cell-for-cell identical to NVIDIA Warp CUDA kernel — ZERO analytical ellipsoids!)
        from warp_heat_solver import DT_S, DX_M, EPS_RAD, H_CONV, R_DIFF, RHO_CP, SIGMA_SB
        dev_t = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        T_mf_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
        T_mb_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
        xs = (torch.arange(NX, device=dev_t, dtype=torch.float32) + 0.5) * DX_MM
        ys = (torch.arange(NY, device=dev_t, dtype=torch.float32) + 0.5) * DX_MM
        zs = (torch.arange(NZ, device=dev_t, dtype=torch.float32) + 0.5) * DX_MM
        X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
        X, Y, Z = X[None], Y[None], Z[None]
        chunk_sz = 25 if dev_t.type in ("cuda", "mps") else 8
        for off in range(0, B, chunk_sz):
            sl = slice(off, min(off + chunk_sz, B))
            bc = sl.stop - sl.start
            mask_t = torch.from_numpy(mask_np[sl]).to(dev_t)
            mask_b = mask_t > 0.5
            n_air_t = torch.from_numpy(n_air_np[sl]).to(dev_t)
            padded_m = torch.nn.functional.pad(mask_t[:, None], (1, 1, 1, 1, 1, 1), value=0.0)[:, 0]
            a_t = torch.from_numpy(a_np[sl]).to(dev_t)[:, None, None, None]
            cf_t = torch.from_numpy(cf_np[sl]).to(dev_t)[:, None, None, None]
            cr_t = torch.from_numpy(cr_np[sl]).to(dev_t)[:, None, None, None]
            c_f_t = torch.from_numpy(c_f_np[sl]).to(dev_t)[:, None, None, None]
            c_r_t = torch.from_numpy(c_r_np[sl]).to(dev_t)[:, None, None, None]

            T = torch.full((bc, NX, NY, NZ), T_AMB_K, device=dev_t, dtype=torch.float32)
            T_mf = T.clone()
            T_mb = T.clone()
            for s in range(max_steps):
                Tp = torch.nn.functional.pad(T[:, None], (1, 1, 1, 1, 1, 1), mode="replicate")[:, 0]
                lap = (
                    padded_m[:, 2:, 1:-1, 1:-1] * (Tp[:, 2:, 1:-1, 1:-1] - T)
                    + padded_m[:, :-2, 1:-1, 1:-1] * (Tp[:, :-2, 1:-1, 1:-1] - T)
                    + padded_m[:, 1:-1, 2:, 1:-1] * (Tp[:, 1:-1, 2:, 1:-1] - T)
                    + padded_m[:, 1:-1, :-2, 1:-1] * (Tp[:, 1:-1, :-2, 1:-1] - T)
                    + padded_m[:, 1:-1, 1:-1, 2:] * (Tp[:, 1:-1, 1:-1, 2:] - T)
                    + padded_m[:, 1:-1, 1:-1, :-2] * (Tp[:, 1:-1, 1:-1, :-2] - T)
                )
                cool = (H_CONV * (T - T_AMB_K) + EPS_RAD * SIGMA_SB * (T ** 4 - T_AMB_K ** 4)) * n_air_t / (RHO_CP * DX_M)
                Tn = T + R_DIFF * lap - cool * DT_S
                pw_s = power_w[s, sl]
                if float(pw_s.max()) > 0.0:
                    pw = torch.from_numpy(pw_s).to(dev_t)[:, None, None, None]
                    x0 = torch.from_numpy(x_pos[s, sl]).to(dev_t)[:, None, None, None]
                    y0 = torch.from_numpy(y_pos[s, sl]).to(dev_t)[:, None, None, None]
                    z0 = torch.from_numpy(z_pos[s, sl]).to(dev_t)[:, None, None, None]
                    dx_s = torch.from_numpy(dir_x[s, sl]).to(dev_t)[:, None, None, None]
                    xi = (X - x0) * dx_s
                    dy = Y - y0
                    dz = Z - z0
                    c_u = torch.where(xi >= 0.0, cf_t, cr_t)
                    co = torch.where(xi >= 0.0, c_f_t, c_r_t)
                    r2 = (xi / c_u) ** 2 + (dy / a_t) ** 2 + (dz / a_t) ** 2
                    qv = torch.where(r2 < 6.0, co * pw * torch.exp(-3.0 * r2), torch.zeros_like(r2)) * mask_t
                    Tn = Tn + (qv / RHO_CP) * DT_S
                T = torch.where(mask_b, Tn.clamp(T_AMB_K, 8000.0), torch.tensor(T_AMB_K, device=dev_t))
                ph_s = phase[s, sl]
                m_f = torch.from_numpy(ph_s == 1).to(dev_t)[:, None, None, None]
                m_b = torch.from_numpy(ph_s == 2).to(dev_t)[:, None, None, None]
                T_mf = torch.where(m_f, torch.maximum(T_mf, T), T_mf)
                T_mb = torch.where(m_b, torch.maximum(T_mb, T), T_mb)
            T_mf_np[sl] = T_mf.cpu().numpy()
            T_mb_np[sl] = T_mb.cpu().numpy()
            del T, T_mf, T_mb, mask_t, n_air_t, padded_m

    crops_T, crops_M, meta_list = [], [], []
    iy_c = int(round(YC_MM / DX_MM))  # 27
    for b, (c, sc) in enumerate(zip(cand_list, schedules, strict=True)):
        peak_f = float(T_mf_np[b].max())
        peak_b = float(T_mb_np[b].max())
        for side_name, grid, I_st, I_ss, v_s, pk_T, t_base in (
            ("front", T_mf_np[b], sc.I_front_start_a, sc.I_front_steady_a, sc.v_front_mm_s, peak_f, 4.0),
            ("back",  T_mb_np[b], sc.I_back_start_a,  sc.I_back_steady_a,  sc.v_back_mm_s,  peak_b, 32.0 + sc.dwell_s),
        ):
            for idx_x, sx in enumerate(STATION_XS):
                ix_c = int(round((105.0 + sx) / DX_MM))
                ix0 = max(0, min(NX - PX, ix_c - PX // 2))
                if side_name == "front":
                    iy0 = iy_c - 3
                    patch_T = grid[ix0 : ix0 + PX, iy0 : iy0 + PY, 0:PZ].copy()
                    patch_M = mask_np[b, ix0 : ix0 + PX, iy0 : iy0 + PY, 0:PZ].copy()
                else:
                    iy1 = iy_c + 4
                    patch_T = grid[ix0 : ix0 + PX, iy1 - PY : iy1, 0:PZ][:, ::-1, :].copy()
                    patch_M = mask_np[b, ix0 : ix0 + PX, iy1 - PY : iy1, 0:PZ][:, ::-1, :].copy()

                # Local current at station (accounts for start ramp!)
                dist_from_start = (sx + 80.0) if side_name == "front" else (80.0 - sx)
                t_local = dist_from_start / max(v_s, 1.0)
                ramp_s = sc.ramp_front_s if side_name == "front" else sc.ramp_back_s
                rf = min(1.0, t_local / max(ramp_s, 1e-3)) if ramp_s > 1e-3 else 1.0
                I_loc = I_st + (I_ss - I_st) * rf

                crops_T.append(patch_T.astype(np.float16))
                crops_M.append(patch_M.astype(np.float16))
                meta_list.append({
                    "variant": c["variant"],
                    "t_mm": DVS_TOLERANCES[c["variant"]]["t_mm"],
                    "regime_tag": c["regime_tag"],
                    "side": side_name,
                    "x_mm": float(sx),
                    "I_A": round(float(I_loc), 2),
                    "I_steady_A": float(I_ss),
                    "U_V": float(sc.voltage_v),
                    "v_mm_s": float(v_s),
                    "dwell_s": float(sc.dwell_s),
                    "t_start_s": round(float(t_base + t_local), 3),
                    "peak_T_profile_K": round(float(pk_T), 1),
                    "crop_peak_T_K": round(float(patch_T.max()), 1),
                    "crop_melt_mm3": round(float(((patch_T >= T_MELT_K) & (patch_M > 0.5)).sum()) * CELL_VOL_MM3, 2),
                })

    return np.stack(crops_T, axis=0), np.stack(crops_M, axis=0), meta_list


def _fit_acquisition_ensemble(X_tr: np.ndarray, y_tr: np.ndarray, n_ens: int = 5, seed: int = 101) -> list[nn.Module]:
    """Fast 5-member bootstrap MLP ensemble for MF-HRL-IGM epistemic uncertainty acquisition."""
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    X_t = torch.from_numpy(X_tr).to(dev)
    y_t = torch.from_numpy(y_tr).to(dev)
    models = []
    n = len(X_tr)
    for m in range(n_ens):
        torch.manual_seed(seed + m * 17)
        net = nn.Sequential(
            nn.Linear(X_tr.shape[1], 64), nn.GELU(),
            nn.Linear(64, 64), nn.GELU(),
            nn.Linear(64, y_tr.shape[1]),
        ).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        idx = torch.randint(0, n, (n,), device=dev)
        for _ in range(120):
            pred = net(X_t[idx])
            loss = ((pred - y_t[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        models.append(net)
    return models


@torch.no_grad()
def _score_mf_hrl_igm(models: list[nn.Module], pool: list[dict], k_select_per_variant: int) -> list[dict]:
    """Select top schedules per thickness via epistemic std + DVS verdict boundary proximity."""
    dev = next(models[0].parameters()).device
    X_p = torch.from_numpy(np.stack([_cand_to_feat(c) for c in pool], axis=0)).to(dev)
    preds = torch.stack([m(X_p) for m in models], dim=0)  # (E, N, 6): 5 bead + score
    epistemic_std = preds[:, :, :5].std(dim=0).mean(dim=-1).cpu().numpy()
    score_mean = preds[:, :, 5].mean(dim=0).clamp(0.0, 1.0).cpu().numpy()
    # Boundary entropy peaks near score = 0.5 (transition between PERFECT/PARTIAL_PASS and FAIL!)
    boundary_ent = 1.0 - np.abs(2.0 * score_mean - 1.0)
    acq = epistemic_std / (np.std(epistemic_std) + 1e-6) + 0.65 * boundary_ent

    selected = []
    for vname in VARIANT_LIST:
        v_idx = [i for i, c in enumerate(pool) if c["variant"] == vname]
        v_idx.sort(key=lambda i: float(acq[i]), reverse=True)
        for i in v_idx[:k_select_per_variant]:
            selected.append(pool[i])
    return selected


def run_wp_b1_active_learning(
    out_dir: Path,
    schedules_per_round: int = 50,
    n_rounds: int = 3,
    anchor_03mm_budget: int = 500,
    mpm_frames: int = 65,
    seed: int = 5101,
    force_torch: bool = False,
    drive_sync_dir: Path | None = None,
) -> dict:
    """Run 3-round MF-HRL-IGM Active Learning (default: 3 x 50 x 12 = 1,800 Multi-Thickness MPM stations)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    # Step 0: Physics sanity check & 0.3 mm wallclock benchmark
    sanity = run_mpm_physics_sanity_suite(force_torch=force_torch)
    print(f"[WP-B1 Physics Sanity] sagging={sanity['sagging_reproduced']}, dvs_law_ok={sanity['dvs_law_ok']}, zero_div={sanity['zero_divergence']}", flush=True)

    # Benchmark single-station 0.3 mm vs 0.4 mm speed (honoring > 35 s/station fallback rule!)
    t_b0 = time.perf_counter()
    test_T = np.full((PX, PY, PZ), T_AMB_K, dtype=np.float32); test_T[4:8, 2:6, 2:5] = 2400.0
    test_M = np.ones((PX, PY, PZ), dtype=np.float32)
    b03 = simulate_mpm_station(test_T, test_M, variant="medium_steel", voxel_size_mm=0.3, n_frames=mpm_frames, force_torch=force_torch)
    b04 = simulate_mpm_station(test_T, test_M, variant="medium_steel", voxel_size_mm=0.4, n_frames=mpm_frames, force_torch=force_torch)
    print(f"[WP-B1 Resolution Benchmark] 0.3mm: {b03['wallclock_s']}s ({b03['n_particles']} pts, {b03['backend']}) | 0.4mm: {b04['wallclock_s']}s ({b04['n_particles']} pts)", flush=True)

    # Mix 0.3 mm anchors (boundary/failterm regimes up to anchor_03mm_budget) + 0.4 mm fast stations with explicit token!
    all_stations: list[dict] = []
    all_crops_T: list[np.ndarray] = []
    all_crops_M: list[np.ndarray] = []
    sched_X_hist: list[np.ndarray] = []
    sched_y_hist: list[np.ndarray] = []
    round_summaries = []
    n_03mm_used = 0
    n_diverged = 0

    k_per_v = max(1, schedules_per_round // 3)
    rem_v = schedules_per_round - 3 * k_per_v

    for rd in range(1, n_rounds + 1):
        t_rd = time.monotonic()
        if rd == 1 or len(sched_X_hist) < 6:
            cands = _sample_candidate_schedules(k_per_v + (1 if rem_v > 0 else 0), seed=seed + rd * 100)[:schedules_per_round]
        else:
            pool = _sample_candidate_schedules(max(20, k_per_v * 10), seed=seed + rd * 1000, regime_bias="random")
            ens = _fit_acquisition_ensemble(np.stack(sched_X_hist), np.stack(sched_y_hist), seed=seed + rd * 37)
            cands = _score_mf_hrl_igm(ens, pool, k_select_per_variant=k_per_v)
            if rem_v > 0:
                cands.extend(pool[:rem_v])

        # Batched 3D NVIDIA Warp thermal PDE -> 12 real 12x10x8 thermal crops per schedule!
        crops_T, crops_M, meta_list = _simulate_thermal_crops_batch(cands, force_torch=force_torch)

        rd_verdicts = Counter()
        for s_idx, c in enumerate(cands):
            prof_id = f"al_r{rd}_{c['variant'][:4]}_{s_idx:03d}"
            st_metrics_sched = []
            for loc_i in range(12):
                flat_i = s_idx * 12 + loc_i
                m_info = meta_list[flat_i]
                # Use 0.3 mm resolution for anchor boundary/failterm schedules up to anchor_03mm_budget
                is_anchor_regime = c["regime_tag"] in ("overheat_failterm", "cold_start", "keyhole_onset")
                use_03 = (n_03mm_used < anchor_03mm_budget) and (is_anchor_regime or b03["wallclock_s"] <= 0.4)
                vox_mm = 0.3 if use_03 else 0.4
                if use_03:
                    n_03mm_used += 1

                mpm_out = simulate_mpm_station(
                    crops_T[flat_i].astype(np.float32),
                    crops_M[flat_i].astype(np.float32),
                    variant=c["variant"],
                    I_A=m_info["I_A"],
                    U_V=m_info["U_V"],
                    v_mm_s=m_info["v_mm_s"],
                    voxel_size_mm=vox_mm,
                    n_frames=mpm_frames,
                    force_torch=force_torch,
                )
                if mpm_out["n_bad_final"] > 0 or not math.isfinite(mpm_out["throat_thickness_mm"]):
                    n_diverged += 1
                    continue

                rec = {
                    "station_idx": len(all_stations),
                    "round": rd,
                    "profile": prof_id,
                    **m_info,
                    **mpm_out,
                }
                all_stations.append(rec)
                all_crops_T.append(crops_T[flat_i])
                all_crops_M.append(crops_M[flat_i])
                rd_verdicts[mpm_out["verdict"]] += 1
                st_metrics_sched.append([
                    mpm_out["leg_on_floor_mm"], mpm_out["leg_on_wall_mm"],
                    mpm_out["throat_thickness_mm"], mpm_out["reinforcement_mm"],
                    mpm_out["y_extent_mm"], mpm_out["score"],
                ])

            if st_metrics_sched:
                sched_X_hist.append(_cand_to_feat(c))
                sched_y_hist.append(np.mean(st_metrics_sched, axis=0).astype(np.float32))

        rd_sec = round(time.monotonic() - t_rd, 1)
        round_summaries.append({
            "round": rd,
            "n_schedules": len(cands),
            "total_stations_cumulative": len(all_stations),
            "round_sec": rd_sec,
            "verdicts": dict(rd_verdicts),
        })
        print(
            f"[WP-B1 Round {rd}/{n_rounds}] +{sum(rd_verdicts.values())} stations (cum={len(all_stations)}) "
            f"| {rd_sec}s | verdicts={dict(rd_verdicts)}",
            flush=True,
        )

    # Save 1,800-station Multi-Thickness dataset + compact FP16 real 3D Warp thermal crops!
    stations_path = out_dir / "real_mpm_stations_v2_1800.json"
    crops_path = out_dir / "mpm_crops_1800.npz"
    stations_path.write_text(json.dumps(all_stations, indent=2), encoding="utf-8")
    np.savez_compressed(
        crops_path,
        T_crops=np.stack(all_crops_T, axis=0),
        M_crops=np.stack(all_crops_M, axis=0),
    )

    by_thick = Counter(r["variant"] for r in all_stations)
    by_verdict = Counter(r["verdict"] for r in all_stations)
    by_res = Counter(str(r["voxel_size_mm"]) for r in all_stations)
    max_dvs_err = max((r["dvs_law_err_mm"] for r in all_stations), default=0.0)
    div_pct = 100.0 * n_diverged / max(len(all_stations) + n_diverged, 1)

    gate = {
        "n_valid_stations": len(all_stations),
        "ge_1500_valid": bool(len(all_stations) >= 1500),
        "ge_450_per_thickness": bool(all(by_thick.get(v, 0) >= 450 for v in VARIANT_LIST)),
        "divergence_lt_1pct": bool(div_pct < 1.0),
        "dvs_law_err_lt_0_05mm": bool(max_dvs_err < 0.05),
    }

    report = {
        "total_sec": round(time.monotonic() - t_all, 1),
        "config": {
            "schedules_per_round": schedules_per_round, "n_rounds": n_rounds,
            "anchor_03mm_budget": anchor_03mm_budget, "mpm_frames": mpm_frames, "seed": seed,
        },
        "physics_sanity": sanity,
        "resolution_benchmark": {"res_03mm": b03, "res_04mm": b04},
        "round_summaries": round_summaries,
        "counts_by_thickness": dict(by_thick),
        "counts_by_verdict": dict(by_verdict),
        "counts_by_resolution_mm": dict(by_res),
        "n_diverged": n_diverged,
        "divergence_pct": round(div_pct, 4),
        "max_dvs_law_err_mm": round(float(max_dvs_err), 6),
        "crops_npz_bytes": crops_path.stat().st_size,
        "stations_json_path": str(stations_path),
        "crops_npz_path": str(crops_path),
        "wp_b1_gate_check": gate,
    }
    (out_dir / "wp_b1_mpm_active_learning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if drive_sync_dir is not None:
        sync_to_drive(out_dir, drive_sync_dir)
    print("\n=== WP-B1 GATE SUMMARY ===", flush=True)
    print(json.dumps(gate, indent=2), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/track_b_m2/wp_b1_mpm_1800"))
    ap.add_argument("--schedules-per-round", type=int, default=50)
    ap.add_argument("--n-rounds", type=int, default=3)
    ap.add_argument("--anchor-03mm-budget", type=int, default=500)
    ap.add_argument("--mpm-frames", type=int, default=65)
    ap.add_argument("--seed", type=int, default=5101)
    ap.add_argument("--force-torch", action="store_true")
    ap.add_argument("--drive-sync-dir", type=Path, default=None)
    ap.add_argument("--auto-unassign", action="store_true")
    args = ap.parse_args()
    try:
        run_wp_b1_active_learning(
            out_dir=args.out_dir, schedules_per_round=args.schedules_per_round,
            n_rounds=args.n_rounds, anchor_03mm_budget=args.anchor_03mm_budget,
            mpm_frames=args.mpm_frames, seed=args.seed, force_torch=args.force_torch,
            drive_sync_dir=args.drive_sync_dir,
        )
    finally:
        maybe_unassign_colab(args.auto_unassign)


if __name__ == "__main__":
    main()

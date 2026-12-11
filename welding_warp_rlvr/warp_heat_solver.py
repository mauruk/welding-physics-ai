"""Batched 3D Goldak Transient Heat Conduction Solver for PocketRL Stage 3 (Option A).

Primary GPU backend: NVIDIA Warp (`warp-lang`) batched 4D kernel over (B, nx=105, ny=55, nz=25),
dx = 2.0 mm (144,375 cells/env — matching Christoph Maurer's 144k-Grid newton_warp benchmark).
Calibrated against newton_warp/output-json/heat_field_hybrid_v4_summary.json:
  medium_steel (200 A front / 172 A back, 24 V, 6.3 mm/s) -> peak_T ~ 3007/3067 K,
  melt ~ 5512/5680 mm^3 (B/F = 1.03), HAZ/Melt ~ 2.04.

Includes an exact-equivalent PyTorch fallback for local CPU/MPS testing without CUDA Warp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

NX, NY, NZ = 105, 55, 25
DX_MM = 2.0
DX_M = 0.002
CELL_VOL_MM3 = DX_MM ** 3  # 8.0 mm^3
YC_MM = 55.0

# Calibrated S355 steel thermal properties (matching fem-heat-solver & hybrid_v4)
K_W_MK = 30.0
RHO_CP = 3.5e6
H_CONV = 40.0
EPS_RAD = 0.60
SIGMA_SB = 5.670374e-8
T_AMB_K = 293.15
T_MELT_K = 1811.0
T_HAZ_K = 900.0
DT_S = 0.04  # ~0.5 * CFL stability limit at dx=2mm
R_DIFF = (K_W_MK / RHO_CP) * DT_S / (DX_M * DX_M)
ETA_MAG = 0.80

# Per-variant Goldak double-ellipsoid radii & precomputed discrete normalization scales
VARIANT_PHYSICS = {
    "thin_sheet": {
        "t_eff_mm": 4.0, "a_mm": 3.6, "cf_mm": 3.2, "cr_mm": 6.8,
        "U_V": 19.0, "melt_band_mm3": (1100.0, 3200.0), "min_station_mm3": 32.0,
    },
    "medium_steel": {
        "t_eff_mm": 6.0, "a_mm": 4.5, "cf_mm": 4.0, "cr_mm": 8.5,
        "U_V": 24.0, "melt_band_mm3": (3800.0, 7200.0), "min_station_mm3": 96.0,
    },
    "structural": {
        "t_eff_mm": 12.0, "a_mm": 6.8, "cf_mm": 5.8, "cr_mm": 12.5,
        "U_V": 30.0, "melt_band_mm3": (5500.0, 12500.0), "min_station_mm3": 144.0,
    },
}

_STATIC_MASK_CACHE: dict[tuple[float, float], tuple[np.ndarray, np.ndarray, float]] = {}


def _get_static_geometry(variant: str, h_web_mm: float) -> tuple[np.ndarray, np.ndarray, float]:
    vp = VARIANT_PHYSICS[variant]
    t_eff = vp["t_eff_mm"]
    h_clamped = min(50.0, max(20.0, float(h_web_mm)))
    key = (t_eff, round(h_clamped, 1))
    if key in _STATIC_MASK_CACHE:
        return _STATIC_MASK_CACHE[key]

    xs = (np.arange(NX, dtype=np.float32) + 0.5) * DX_MM
    ys = (np.arange(NY, dtype=np.float32) + 0.5) * DX_MM
    zs = (np.arange(NZ, dtype=np.float32) + 0.5) * DX_MM
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    mask = (Z <= t_eff) | ((np.abs(Y - YC_MM) <= max(t_eff / 2.0, 2.0)) & (Z <= h_clamped))
    mask_f = mask.astype(np.float32)
    padded = np.pad(mask_f, 1, mode="constant", constant_values=0.0)
    n_nbrs = (
        padded[2:, 1:-1, 1:-1] + padded[:-2, 1:-1, 1:-1]
        + padded[1:-1, 2:, 1:-1] + padded[1:-1, :-2, 1:-1]
        + padded[1:-1, 1:-1, 2:] + padded[1:-1, 1:-1, :-2]
    )
    n_air = (6.0 - n_nbrs) * mask_f

    # Exact discrete normalization factor at seam center (zero per-step reduction needed!)
    a = vp["a_mm"]
    cf, cr = vp["cf_mm"], vp["cr_mm"]
    c_f = 6.0 * math.sqrt(3.0) * 0.6 / (a * a * cf * (math.pi ** 1.5)) * 1e9
    c_r = 6.0 * math.sqrt(3.0) * 1.4 / (a * a * cr * (math.pi ** 1.5)) * 1e9
    xi = X - 105.0
    dy = Y - (YC_MM + t_eff / 2.0)
    dz = Z - t_eff
    c_u = np.where(xi >= 0.0, cf, cr)
    co = np.where(xi >= 0.0, c_f, c_r)
    q0 = co * np.exp(-3.0 * ((xi / c_u) ** 2 + (dy / a) ** 2 + (dz / a) ** 2)) * mask_f
    norm_scale = float(1.0 / max(float(q0.sum()) * (DX_M ** 3), 1e-9))

    _STATIC_MASK_CACHE[key] = (mask_f, n_air.astype(np.float32), norm_scale)
    return _STATIC_MASK_CACHE[key]


@dataclass
class WeldSchedule:
    variant: str
    h_web_mm: float
    seam_len_mm: float
    voltage_v: float
    I_front_start_a: float
    I_front_steady_a: float
    ramp_front_s: float
    v_front_mm_s: float
    dir_front: float  # +1.0 or -1.0
    dwell_s: float
    I_back_start_a: float
    I_back_steady_a: float
    ramp_back_s: float
    v_back_mm_s: float
    dir_back: float   # +1.0 or -1.0


def _build_step_arrays(schedules: Sequence[WeldSchedule]):
    """Precompute per-step (n_steps, B) torch trajectory & Goldak power arrays on CPU."""
    B = len(schedules)
    step_counts = []
    for sc in schedules:
        vf = max(2.0, min(25.0, float(sc.v_front_mm_s)))
        vb = max(2.0, min(25.0, float(sc.v_back_mm_s)))
        dwell = max(0.0, min(20.0, float(sc.dwell_s)))
        nf = int(math.ceil(sc.seam_len_mm / vf / DT_S))
        nd = int(math.ceil(dwell / DT_S))
        nb = int(math.ceil(sc.seam_len_mm / vb / DT_S))
        step_counts.append((nf, nd, nb, vf, vb))

    max_steps = max(nf + nd + nb for nf, nd, nb, _, _ in step_counts)
    # Cap simulation length at 2400 steps (~96 s physical) to guarantee bounded wallclock
    max_steps = min(max_steps, 2400)

    x_pos = np.zeros((max_steps, B), dtype=np.float32)
    y_pos = np.zeros((max_steps, B), dtype=np.float32)
    z_pos = np.zeros((max_steps, B), dtype=np.float32)
    dir_x = np.ones((max_steps, B), dtype=np.float32)
    power_w = np.zeros((max_steps, B), dtype=np.float32)
    phase = np.zeros((max_steps, B), dtype=np.int32)  # 0=idle/dwell, 1=front, 2=back

    for b, (sc, (nf, nd, nb, vf, vb)) in enumerate(zip(schedules, step_counts)):
        vp = VARIANT_PHYSICS[sc.variant]
        t_eff = vp["t_eff_mm"]
        x0_lo = 105.0 - sc.seam_len_mm / 2.0
        x0_hi = 105.0 + sc.seam_len_mm / 2.0
        yf = YC_MM + t_eff / 2.0
        yb = YC_MM - t_eff / 2.0

        # Front seam
        for s in range(min(nf, max_steps)):
            ts = s * DT_S
            d = 1.0 if sc.dir_front >= 0 else -1.0
            x_pos[s, b] = (x0_lo + vf * ts) if d > 0 else (x0_hi - vf * ts)
            y_pos[s, b] = yf
            z_pos[s, b] = t_eff
            dir_x[s, b] = d
            frac = min(1.0, ts / max(float(sc.ramp_front_s), 0.05))
            I_cur = sc.I_front_start_a + (sc.I_front_steady_a - sc.I_front_start_a) * frac
            power_w[s, b] = max(0.0, ETA_MAG * sc.voltage_v * I_cur)
            phase[s, b] = 1

        # Back seam
        start_b = nf + nd
        for s_rel in range(nb):
            s = start_b + s_rel
            if s >= max_steps:
                break
            ts = s_rel * DT_S
            d = 1.0 if sc.dir_back >= 0 else -1.0
            x_pos[s, b] = (x0_lo + vb * ts) if d > 0 else (x0_hi - vb * ts)
            y_pos[s, b] = yb
            z_pos[s, b] = t_eff
            dir_x[s, b] = d
            frac = min(1.0, ts / max(float(sc.ramp_back_s), 0.05))
            I_cur = sc.I_back_start_a + (sc.I_back_steady_a - sc.I_back_start_a) * frac
            power_w[s, b] = max(0.0, ETA_MAG * sc.voltage_v * I_cur)
            phase[s, b] = 2

    return max_steps, x_pos, y_pos, z_pos, dir_x, power_w, phase


def _extract_metrics_numpy(T_mf: np.ndarray, T_mb: np.ndarray, schedules: Sequence[WeldSchedule]) -> list[dict]:
    """Compute physical 3D thermal & longitudinal station metrics for every env in batch."""
    B = len(schedules)
    ys = (np.arange(NY, dtype=np.float32) + 0.5) * DX_MM
    front_side = ys >= YC_MM  # (NY,)
    back_side = ys <= YC_MM
    results = []
    for b, sc in enumerate(schedules):
        mf_grid = T_mf[b]
        mb_grid = T_mb[b]
        tall = np.maximum(mf_grid, mb_grid)

        peak_f = float(mf_grid.max())
        peak_b = float(mb_grid.max())
        melt_f = float(((mf_grid >= T_MELT_K) & front_side[None, :, None]).sum()) * CELL_VOL_MM3
        melt_b = float(((mb_grid >= T_MELT_K) & back_side[None, :, None]).sum()) * CELL_VOL_MM3
        melt_all = float((tall >= T_MELT_K).sum()) * CELL_VOL_MM3
        haz_all = float(((tall >= T_HAZ_K) & (tall < T_MELT_K)).sum()) * CELL_VOL_MM3

        # 6 longitudinal stations spanning the seam
        x_lo = 105.0 - sc.seam_len_mm / 2.0 + 12.0
        x_hi = 105.0 + sc.seam_len_mm / 2.0 - 12.0
        st_xs = np.linspace(x_lo, x_hi, 6)
        st_f, st_b = [], []
        for sx in st_xs:
            ix = max(1, min(NX - 2, int(round(sx / DX_MM))))
            st_f.append(float(((mf_grid[ix - 1 : ix + 2] >= T_MELT_K) & front_side[None, :, None]).sum()) * CELL_VOL_MM3)
            st_b.append(float(((mb_grid[ix - 1 : ix + 2] >= T_MELT_K) & back_side[None, :, None]).sum()) * CELL_VOL_MM3)

        all_st = st_f + st_b
        mean_st = sum(all_st) / len(all_st)
        std_st = math.sqrt(sum((v - mean_st) ** 2 for v in all_st) / len(all_st))
        sym_err = abs(melt_b - melt_f) / max(melt_f, melt_b, 1.0)
        results.append({
            "peak_T_front_K": peak_f,
            "peak_T_back_K": peak_b,
            "peak_T_max_K": max(peak_f, peak_b),
            "melt_front_mm3": melt_f,
            "melt_back_mm3": melt_b,
            "melt_all_mm3": melt_all,
            "haz_all_mm3": haz_all,
            "haz_to_melt": haz_all / max(melt_all, 1.0),
            "sym_err": sym_err,
            "min_station_front_mm3": min(st_f),
            "min_station_back_mm3": min(st_b),
            "station_cv": std_st / max(mean_st, 1.0),
        })
    return results


# ---------------------- NVIDIA Warp GPU Backend ----------------------
_WARP_READY = None
_WARP_KERNEL = None


def _init_warp():
    global _WARP_READY, _WARP_KERNEL
    if _WARP_READY is not None:
        return _WARP_READY
    try:
        import warp as wp
        wp.init()
        if not wp.is_cuda_available():
            _WARP_READY = False
            return False

        @wp.kernel
        def goldak_step_kernel(
            T_in: wp.array4d(dtype=float),
            T_out: wp.array4d(dtype=float),
            T_max_f: wp.array4d(dtype=float),
            T_max_b: wp.array4d(dtype=float),
            mask: wp.array4d(dtype=float),
            n_air: wp.array4d(dtype=float),
            x_pos: wp.array(dtype=float),
            y_pos: wp.array(dtype=float),
            z_pos: wp.array(dtype=float),
            dir_x: wp.array(dtype=float),
            power_w: wp.array(dtype=float),
            phase: wp.array(dtype=int),
            a_arr: wp.array(dtype=float),
            cf_arr: wp.array(dtype=float),
            cr_arr: wp.array(dtype=float),
            c_f_arr: wp.array(dtype=float),
            c_r_arr: wp.array(dtype=float),
        ):
            b, ix, iy, iz = wp.tid()
            m = mask[b, ix, iy, iz]
            if m < 0.5:
                T_out[b, ix, iy, iz] = 293.15
                return

            tc = T_in[b, ix, iy, iz]
            lap = float(0.0)
            if ix + 1 < 105:
                lap += mask[b, ix + 1, iy, iz] * (T_in[b, ix + 1, iy, iz] - tc)
            if ix - 1 >= 0:
                lap += mask[b, ix - 1, iy, iz] * (T_in[b, ix - 1, iy, iz] - tc)
            if iy + 1 < 55:
                lap += mask[b, ix, iy + 1, iz] * (T_in[b, ix, iy + 1, iz] - tc)
            if iy - 1 >= 0:
                lap += mask[b, ix, iy - 1, iz] * (T_in[b, ix, iy - 1, iz] - tc)
            if iz + 1 < 25:
                lap += mask[b, ix, iy, iz + 1] * (T_in[b, ix, iy, iz + 1] - tc)
            if iz - 1 >= 0:
                lap += mask[b, ix, iy, iz - 1] * (T_in[b, ix, iy, iz - 1] - tc)

            tc2 = tc * tc
            tc4 = tc2 * tc2
            cool = (40.0 * (tc - 293.15) + 3.4022244e-8 * (tc4 - 7385940132.0)) * n_air[b, ix, iy, iz] / 7000.0
            tn = tc + 0.0857142857 * lap - cool * 0.04

            pw = power_w[b]
            if pw > 0.0:
                px = (float(ix) + 0.5) * 2.0
                py = (float(iy) + 0.5) * 2.0
                pz = (float(iz) + 0.5) * 2.0
                xi = (px - x_pos[b]) * dir_x[b]
                dy = py - y_pos[b]
                dz = pz - z_pos[b]
                a = a_arr[b]
                c_use = cf_arr[b] if xi >= 0.0 else cr_arr[b]
                coeff = c_f_arr[b] if xi >= 0.0 else c_r_arr[b]
                r2 = (xi / c_use) * (xi / c_use) + (dy / a) * (dy / a) + (dz / a) * (dz / a)
                if r2 < 6.0:
                    qv = coeff * pw * wp.exp(-3.0 * r2)
                    tn += (qv / 3.5e6) * 0.04

            tn = wp.clamp(tn, 293.15, 8000.0)
            T_out[b, ix, iy, iz] = tn
            ph = phase[b]
            if ph == 1:
                if tn > T_max_f[b, ix, iy, iz]:
                    T_max_f[b, ix, iy, iz] = tn
            elif ph == 2:
                if tn > T_max_b[b, ix, iy, iz]:
                    T_max_b[b, ix, iy, iz] = tn

        _WARP_KERNEL = goldak_step_kernel
        _WARP_READY = True
        return True
    except Exception:
        _WARP_READY = False
        return False


def _simulate_warp(schedules: Sequence[WeldSchedule]) -> list[dict]:
    import warp as wp

    B = len(schedules)
    max_steps, x_pos, y_pos, z_pos, dir_x, power_w, phase = _build_step_arrays(schedules)

    mask_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
    n_air_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
    a_np = np.empty(B, dtype=np.float32)
    cf_np = np.empty(B, dtype=np.float32)
    cr_np = np.empty(B, dtype=np.float32)
    c_f_np = np.empty(B, dtype=np.float32)
    c_r_np = np.empty(B, dtype=np.float32)

    for b, sc in enumerate(schedules):
        vp = VARIANT_PHYSICS[sc.variant]
        mf, na, ns = _get_static_geometry(sc.variant, sc.h_web_mm)
        mask_np[b] = mf
        n_air_np[b] = na
        a = vp["a_mm"]
        cf, cr = vp["cf_mm"], vp["cr_mm"]
        a_np[b], cf_np[b], cr_np[b] = a, cf, cr
        c_f_np[b] = ns * 6.0 * math.sqrt(3.0) * 0.6 / (a * a * cf * (math.pi ** 1.5)) * 1e9
        c_r_np[b] = ns * 6.0 * math.sqrt(3.0) * 1.4 / (a * a * cr * (math.pi ** 1.5)) * 1e9

    dev = "cuda"
    T_a = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
    T_b = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
    T_mf = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
    T_mb = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
    mask_wp = wp.array(mask_np, dtype=float, device=dev)
    n_air_wp = wp.array(n_air_np, dtype=float, device=dev)

    a_wp = wp.array(a_np, dtype=float, device=dev)
    cf_wp = wp.array(cf_np, dtype=float, device=dev)
    cr_wp = wp.array(cr_np, dtype=float, device=dev)
    c_f_wp = wp.array(c_f_np, dtype=float, device=dev)
    c_r_wp = wp.array(c_r_np, dtype=float, device=dev)

    # Pre-upload step schedules to GPU as 2D arrays? Using per-step slices copied once to small 1D buffers is negligible
    xp_all = wp.array(x_pos, dtype=float, device=dev)
    yp_all = wp.array(y_pos, dtype=float, device=dev)
    zp_all = wp.array(z_pos, dtype=float, device=dev)
    dx_all = wp.array(dir_x, dtype=float, device=dev)
    pw_all = wp.array(power_w, dtype=float, device=dev)
    ph_all = wp.array(phase, dtype=int, device=dev)

    for s in range(max_steps):
        wp.launch(
            kernel=_WARP_KERNEL,
            dim=(B, NX, NY, NZ),
            inputs=[
                T_a, T_b, T_mf, T_mb, mask_wp, n_air_wp,
                xp_all[s], yp_all[s], zp_all[s], dx_all[s], pw_all[s], ph_all[s],
                a_wp, cf_wp, cr_wp, c_f_wp, c_r_wp,
            ],
            device=dev,
        )
        T_a, T_b = T_b, T_a

    wp.synchronize()
    res = _extract_metrics_numpy(T_mf.numpy(), T_mb.numpy(), schedules)
    del T_a, T_b, T_mf, T_mb, mask_wp, n_air_wp, xp_all, yp_all, zp_all, dx_all, pw_all, ph_all
    return res


def _simulate_torch(schedules: Sequence[WeldSchedule]) -> list[dict]:
    import torch

    B = len(schedules)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    max_steps, x_pos, y_pos, z_pos, dir_x, power_w, phase = _build_step_arrays(schedules)

    mask_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
    n_air_np = np.empty((B, NX, NY, NZ), dtype=np.float32)
    a_np = np.empty(B, dtype=np.float32)
    cf_np = np.empty(B, dtype=np.float32)
    cr_np = np.empty(B, dtype=np.float32)
    c_f_np = np.empty(B, dtype=np.float32)
    c_r_np = np.empty(B, dtype=np.float32)

    for b, sc in enumerate(schedules):
        vp = VARIANT_PHYSICS[sc.variant]
        mf, na, ns = _get_static_geometry(sc.variant, sc.h_web_mm)
        mask_np[b] = mf
        n_air_np[b] = na
        a = vp["a_mm"]
        cf, cr = vp["cf_mm"], vp["cr_mm"]
        a_np[b], cf_np[b], cr_np[b] = a, cf, cr
        c_f_np[b] = ns * 6.0 * math.sqrt(3.0) * 0.6 / (a * a * cf * (math.pi ** 1.5)) * 1e9
        c_r_np[b] = ns * 6.0 * math.sqrt(3.0) * 1.4 / (a * a * cr * (math.pi ** 1.5)) * 1e9

    mask = torch.from_numpy(mask_np).to(dev)
    mask_b = mask > 0.5
    n_air = torch.from_numpy(n_air_np).to(dev)
    padded_m = torch.nn.functional.pad(mask[:, None], (1, 1, 1, 1, 1, 1), value=0.0)[:, 0]

    xs = (torch.arange(NX, device=dev, dtype=torch.float32) + 0.5) * DX_MM
    ys = (torch.arange(NY, device=dev, dtype=torch.float32) + 0.5) * DX_MM
    zs = (torch.arange(NZ, device=dev, dtype=torch.float32) + 0.5) * DX_MM
    X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
    X, Y, Z = X[None], Y[None], Z[None]

    a_t = torch.from_numpy(a_np).to(dev)[:, None, None, None]
    cf_t = torch.from_numpy(cf_np).to(dev)[:, None, None, None]
    cr_t = torch.from_numpy(cr_np).to(dev)[:, None, None, None]
    c_f_t = torch.from_numpy(c_f_np).to(dev)[:, None, None, None]
    c_r_t = torch.from_numpy(c_r_np).to(dev)[:, None, None, None]

    T = torch.full((B, NX, NY, NZ), T_AMB_K, device=dev, dtype=torch.float32)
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
        cool = (H_CONV * (T - T_AMB_K) + EPS_RAD * SIGMA_SB * (T ** 4 - T_AMB_K ** 4)) * n_air / (RHO_CP * DX_M)
        Tn = T + R_DIFF * lap - cool * DT_S

        pw = torch.from_numpy(power_w[s]).to(dev)[:, None, None, None]
        if float(pw.max()) > 0.0:
            x0 = torch.from_numpy(x_pos[s]).to(dev)[:, None, None, None]
            y0 = torch.from_numpy(y_pos[s]).to(dev)[:, None, None, None]
            z0 = torch.from_numpy(z_pos[s]).to(dev)[:, None, None, None]
            dx_s = torch.from_numpy(dir_x[s]).to(dev)[:, None, None, None]
            xi = (X - x0) * dx_s
            dy = Y - y0
            dz = Z - z0
            c_u = torch.where(xi >= 0.0, cf_t, cr_t)
            co = torch.where(xi >= 0.0, c_f_t, c_r_t)
            r2 = (xi / c_u) ** 2 + (dy / a_t) ** 2 + (dz / a_t) ** 2
            qv = torch.where(r2 < 6.0, co * pw * torch.exp(-3.0 * r2), torch.zeros_like(r2)) * mask
            Tn = Tn + (qv / RHO_CP) * DT_S

        T = torch.where(mask_b, Tn.clamp(T_AMB_K, 8000.0), torch.tensor(T_AMB_K, device=dev))
        ph = phase[s]
        for b in range(B):
            if ph[b] == 1:
                T_mf[b] = torch.maximum(T_mf[b], T[b])
            elif ph[b] == 2:
                T_mb[b] = torch.maximum(T_mb[b], T[b])

    return _extract_metrics_numpy(T_mf.cpu().numpy(), T_mb.cpu().numpy(), schedules)


def simulate_batch(schedules: Sequence[WeldSchedule], backend: str = "auto") -> list[dict]:
    """Run batched 3D Goldak heat conduction across all schedules simultaneously."""
    if not schedules:
        return []
    use_warp = (backend == "warp") or (backend == "auto" and _init_warp())
    if use_warp:
        return _simulate_warp(schedules)
    return _simulate_torch(schedules)

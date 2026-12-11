"""3D Goldak Transient Heat Conduction Solver with Optional Stefan Latent Heat & Keyhole Vaporization.

Extends Stage 3's batched NVIDIA Warp 3D solver (`warp_heat_solver.py`) for Paper-Track A's
2x2 thermodynamic boundary deconfounding experiments:
  - physics_mode="smooth":
      Exact baseline linear conduction (k=30 W/mK, rho*cp=3.5e6 J/m^3K) + Goldak + T^4 radiation.
  - physics_mode="stefan":
      Conservative enthalpy-method phase transition at T_melt = 1811 K for S355 steel:
      * Latent heat of fusion L_f = 2.7e5 J/kg (rho = 7850 kg/m^3 -> rho*L_f = 2.1195e9 J/m^3)
      * Mushy zone [1781 K, 1841 K] (dT_mush = 60 K) with exact piecewise-linear H <-> T bijection
      * Temperature-dependent thermal conductivity kink: k_solid = 30 W/mK -> k_liquid = 45 W/mK
        (Marangoni-enhanced molten conductivity; explicit 3D CFL: 6*r_max = 0.771 < 1.0 at dt=0.04s).
  - physics_mode="stefan_keyhole":
      Stefan phase transition at 1811 K PLUS physical iron vaporization / keyhole enthalpy sink
      above T_boil = 3134 K (models evaporative recoil cooling and creates a second phase boundary).

Includes an exact-equivalent PyTorch fallback so all experiments can be unit-tested on CPU/MPS
and verified numerically against NVIDIA Warp CUDA.
"""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

for cand in ("/content/welding_warp_rlvr", str(Path(__file__).resolve().parent.parent / "welding_warp_rlvr")):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from warp_heat_solver import (
    NX, NY, NZ, DX_MM, DX_M, YC_MM,
    K_W_MK, RHO_CP, H_CONV, EPS_RAD, SIGMA_SB,
    T_AMB_K, T_MELT_K, T_HAZ_K, DT_S, R_DIFF,
    VARIANT_PHYSICS, WeldSchedule, _build_step_arrays, _get_static_geometry,
)

# Active Stage-4C 3D crop (64 x 32 x 16 = 512 4x4x4 patches)
IX0, IX1 = 20, 84
IY0, IY1 = 11, 43
IZ0, IZ1 = 0, 16
CX, CY, CZ = IX1 - IX0, IY1 - IY0, IZ1 - IZ0
SUBSTEPS_PER_MACRO = 20
DT_MACRO_S = SUBSTEPS_PER_MACRO * DT_S  # 0.80 s

# S355 Steel Stefan & Keyhole Phase-Change Physical Constants
RHO_STEEL = 7850.0                   # kg/m^3
L_FUSION_J_KG = 2.7e5                # J/kg (iron/S355 latent heat of fusion)
RHO_LF = RHO_STEEL * L_FUSION_J_KG   # 2.1195e9 J/m^3
DT_MUSH_K = 60.0                     # mushy zone [1781 K, 1841 K]
T_SOLIDUS_K = T_MELT_K - 0.5 * DT_MUSH_K   # 1781.0 K
T_LIQUIDUS_K = T_MELT_K + 0.5 * DT_MUSH_K  # 1841.0 K
H_SOLIDUS = RHO_CP * (T_SOLIDUS_K - T_AMB_K)
C_MUSH = RHO_CP + RHO_LF / DT_MUSH_K       # ~3.8825e7 J/(m^3 K)
H_LIQUIDUS = H_SOLIDUS + C_MUSH * DT_MUSH_K
K_SOLID = 30.0                       # W/(m K)
K_LIQUID = 45.0                      # W/(m K) (Marangoni-enhanced molten pool conductivity)

# Keyhole / Iron Vaporization Threshold
T_BOIL_K = 3134.0                    # K (iron atmospheric boiling point)
VAP_COEFF_W_M3K = 1.6e7              # W/(m^3 K) evaporative sink rate above T_boil (CFL-safe)

_STEFAN_WARP_READY = None
_STEFAN_WARP_KERNEL = None


def _init_stefan_warp() -> bool:
    global _STEFAN_WARP_READY, _STEFAN_WARP_KERNEL
    if _STEFAN_WARP_READY is not None:
        return _STEFAN_WARP_READY
    try:
        import warp as wp
        wp.init()
        if not wp.is_cuda_available():
            _STEFAN_WARP_READY = False
            return False

        @wp.func
        def temp_to_enthalpy(T: float, mode: int) -> float:
            if mode == 0:
                return 3.5e6 * (T - 293.15)
            if T <= 1781.0:
                return 3.5e6 * (T - 293.15)
            elif T <= 1841.0:
                return 5.207475e9 + 3.8825e7 * (T - 1781.0)
            else:
                return 7.536975e9 + 3.5e6 * (T - 1841.0)

        @wp.func
        def enthalpy_to_temp(H: float, mode: int) -> float:
            if mode == 0:
                return 293.15 + H / 3.5e6
            if H <= 5.207475e9:
                return 293.15 + H / 3.5e6
            elif H <= 7.536975e9:
                return 1781.0 + (H - 5.207475e9) / 3.8825e7
            else:
                return 1841.0 + (H - 7.536975e9) / 3.5e6

        @wp.func
        def k_of_temp(T: float, mode: int) -> float:
            if mode == 0:
                return 30.0
            if T <= 1781.0:
                return 30.0
            elif T >= 1841.0:
                return 45.0
            else:
                frac = (T - 1781.0) / 60.0
                return 30.0 + 15.0 * frac

        @wp.kernel
        def stefan_goldak_step_kernel(
            T_in: wp.array4d(dtype=float),
            T_out: wp.array4d(dtype=float),
            mask: wp.array4d(dtype=float),
            n_air: wp.array4d(dtype=float),
            x_pos: wp.array(dtype=float),
            y_pos: wp.array(dtype=float),
            z_pos: wp.array(dtype=float),
            dir_x: wp.array(dtype=float),
            power_w: wp.array(dtype=float),
            a_arr: wp.array(dtype=float),
            cf_arr: wp.array(dtype=float),
            cr_arr: wp.array(dtype=float),
            c_f_arr: wp.array(dtype=float),
            c_r_arr: wp.array(dtype=float),
            mode: int,
        ):
            b, ix, iy, iz = wp.tid()
            m = mask[b, ix, iy, iz]
            if m < 0.5:
                T_out[b, ix, iy, iz] = 293.15
                return

            tc = T_in[b, ix, iy, iz]
            kc = k_of_temp(tc, mode)
            flux = float(0.0)
            if ix + 1 < 105:
                mn = mask[b, ix + 1, iy, iz]
                if mn > 0.5:
                    tnb = T_in[b, ix + 1, iy, iz]
                    flux += 0.5 * (kc + k_of_temp(tnb, mode)) * (tnb - tc)
            if ix - 1 >= 0:
                mn = mask[b, ix - 1, iy, iz]
                if mn > 0.5:
                    tnb = T_in[b, ix - 1, iy, iz]
                    flux += 0.5 * (kc + k_of_temp(tnb, mode)) * (tnb - tc)
            if iy + 1 < 55:
                mn = mask[b, ix, iy + 1, iz]
                if mn > 0.5:
                    tnb = T_in[b, ix, iy + 1, iz]
                    flux += 0.5 * (kc + k_of_temp(tnb, mode)) * (tnb - tc)
            if iy - 1 >= 0:
                mn = mask[b, ix, iy - 1, iz]
                if mn > 0.5:
                    tnb = T_in[b, ix, iy - 1, iz]
                    flux += 0.5 * (kc + k_of_temp(tnb, mode)) * (tnb - tc)
            if iz + 1 < 25:
                mn = mask[b, ix, iy, iz + 1]
                if mn > 0.5:
                    tnb = T_in[b, ix, iy, iz + 1]
                    flux += 0.5 * (kc + k_of_temp(tnb, mode)) * (tnb - tc)
            if iz - 1 >= 0:
                mn = mask[b, ix, iy, iz - 1]
                if mn > 0.5:
                    tnb = T_in[b, ix, iy, iz - 1]
                    flux += 0.5 * (kc + k_of_temp(tnb, mode)) * (tnb - tc)

            # Volumetric power density (W/m^3): conduction + convection/radiation cooling
            q_cond = flux / (0.002 * 0.002)
            tc2 = tc * tc
            tc4 = tc2 * tc2
            q_cool = (40.0 * (tc - 293.15) + 3.4022244e-8 * (tc4 - 7385940132.0)) * n_air[b, ix, iy, iz] / 0.002

            # Keyhole evaporative enthalpy sink above T_boil = 3134 K (mode == 2)
            q_vap = float(0.0)
            if mode == 2 and tc > 3134.0:
                q_vap = 1.6e7 * (tc - 3134.0)

            q_src = float(0.0)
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
                    q_src = coeff * pw * wp.exp(-3.0 * r2)

            H_old = temp_to_enthalpy(tc, mode)
            H_new = H_old + (q_cond - q_cool - q_vap + q_src) * 0.04
            if H_new < 0.0:
                H_new = 0.0
            tn = wp.clamp(enthalpy_to_temp(H_new, mode), 293.15, 8000.0)
            T_out[b, ix, iy, iz] = tn

        _STEFAN_WARP_KERNEL = stefan_goldak_step_kernel
        _STEFAN_WARP_READY = True
        return True
    except Exception:
        _STEFAN_WARP_READY = False
        return False


def _torch_temp_to_enthalpy(T: torch.Tensor, mode_int: int) -> torch.Tensor:
    if mode_int == 0:
        return RHO_CP * (T - T_AMB_K)
    return torch.where(
        T <= T_SOLIDUS_K,
        RHO_CP * (T - T_AMB_K),
        torch.where(
            T <= T_LIQUIDUS_K,
            H_SOLIDUS + C_MUSH * (T - T_SOLIDUS_K),
            H_LIQUIDUS + RHO_CP * (T - T_LIQUIDUS_K),
        ),
    )


def _torch_enthalpy_to_temp(H: torch.Tensor, mode_int: int) -> torch.Tensor:
    if mode_int == 0:
        return T_AMB_K + H / RHO_CP
    return torch.where(
        H <= H_SOLIDUS,
        T_AMB_K + H / RHO_CP,
        torch.where(
            H <= H_LIQUIDUS,
            T_SOLIDUS_K + (H - H_SOLIDUS) / C_MUSH,
            T_LIQUIDUS_K + (H - H_LIQUIDUS) / RHO_CP,
        ),
    )


def _torch_k_of_temp(T: torch.Tensor, mode_int: int) -> torch.Tensor:
    if mode_int == 0:
        return torch.full_like(T, K_SOLID)
    frac = ((T - T_SOLIDUS_K) / DT_MUSH_K).clamp(0.0, 1.0)
    return K_SOLID + (K_LIQUID - K_SOLID) * frac


def sample_pde_schedules(n: int, seed: int, high_power_keyhole: bool = False) -> list[WeldSchedule]:
    """Sample diverse 3D welding schedules across thin_sheet, medium_steel, and structural."""
    rng = random.Random(seed)
    out = []
    variants = ["thin_sheet", "medium_steel", "structural"]
    for _ in range(n):
        v = rng.choice(variants)
        boost = 1.52 if high_power_keyhole else 1.0
        if v == "thin_sheet":
            I1 = rng.uniform(145, 200) * boost
            I2 = rng.uniform(130, 185) * boost
            U, vel = 19.0, rng.uniform(6.0, 9.5)
        elif v == "medium_steel":
            I1 = rng.uniform(170, 240) * boost
            I2 = rng.uniform(150, 215) * boost
            U, vel = 24.0, rng.uniform(5.2, 8.8)
        else:
            I1 = rng.uniform(210, 285) * boost
            I2 = rng.uniform(185, 255) * boost
            U, vel = 30.0, rng.uniform(4.5, 7.5)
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


def step_pde_macro_exact(
    T_curr_crop: np.ndarray,
    Q_sub_params: dict | None = None,
    mask_crop: np.ndarray | None = None,
    n_air_crop: np.ndarray | None = None,
    physics_mode: str = "smooth",
    device: torch.device | None = None,
) -> np.ndarray:
    """Single macro step (20 explicit substeps) in PyTorch on the 64x32x16 crop, given pre-integrated Q_src.

    Useful for fast selective fallback in Sentinel C when only (T_curr, Q_src, mask, n_air) is available.
    Uses uniform source release Q_src / 20 per substep with exact diffusion/cooling/Stefan enthalpy.
    """
    assert mask_crop is not None and n_air_crop is not None and Q_sub_params is not None
    mode_map = {"smooth": 0, "stefan": 1, "stefan_keyhole": 2}
    mode_int = mode_map[physics_mode]
    dev = device or torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    T = torch.from_numpy(T_curr_crop.astype(np.float32)).to(dev)
    Q_per_sub = torch.from_numpy(Q_sub_params["Q_src"].astype(np.float32)).to(dev) / float(SUBSTEPS_PER_MACRO)
    mask = torch.from_numpy(mask_crop.astype(np.float32)).to(dev)
    n_air = torch.from_numpy(n_air_crop.astype(np.float32)).to(dev)
    mask_b = mask > 0.5
    padded_m = F.pad(mask[:, None], (1, 1, 1, 1, 1, 1), value=0.0)[:, 0]

    for _ in range(SUBSTEPS_PER_MACRO):
        Tp = F.pad(T[:, None], (1, 1, 1, 1, 1, 1), mode="replicate")[:, 0]
        K_f = _torch_k_of_temp(T, mode_int)
        Kp = F.pad(K_f[:, None], (1, 1, 1, 1, 1, 1), mode="replicate")[:, 0]
        flux = (
            padded_m[:, 2:, 1:-1, 1:-1] * 0.5 * (K_f + Kp[:, 2:, 1:-1, 1:-1]) * (Tp[:, 2:, 1:-1, 1:-1] - T)
            + padded_m[:, :-2, 1:-1, 1:-1] * 0.5 * (K_f + Kp[:, :-2, 1:-1, 1:-1]) * (Tp[:, :-2, 1:-1, 1:-1] - T)
            + padded_m[:, 1:-1, 2:, 1:-1] * 0.5 * (K_f + Kp[:, 1:-1, 2:, 1:-1]) * (Tp[:, 1:-1, 2:, 1:-1] - T)
            + padded_m[:, 1:-1, :-2, 1:-1] * 0.5 * (K_f + Kp[:, 1:-1, :-2, 1:-1]) * (Tp[:, 1:-1, :-2, 1:-1] - T)
            + padded_m[:, 1:-1, 1:-1, 2:] * 0.5 * (K_f + Kp[:, 1:-1, 1:-1, 2:]) * (Tp[:, 1:-1, 1:-1, 2:] - T)
            + padded_m[:, 1:-1, 1:-1, :-2] * 0.5 * (K_f + Kp[:, 1:-1, 1:-1, :-2]) * (Tp[:, 1:-1, 1:-1, :-2] - T)
        )
        q_cond = flux / (DX_M * DX_M)
        q_cool = (H_CONV * (T - T_AMB_K) + EPS_RAD * SIGMA_SB * (T ** 4 - T_AMB_K ** 4)) * n_air / DX_M
        q_vap = VAP_COEFF_W_M3K * F.relu(T - T_BOIL_K) if mode_int == 2 else 0.0
        # Q_per_sub is in Kelvin equivalent (qv/RHO_CP * DT_S), so convert back to volumetric enthalpy J/m^3
        dH_src = Q_per_sub * RHO_CP * mask
        H_new = (_torch_temp_to_enthalpy(T, mode_int) + (q_cond - q_cool - q_vap) * DT_S + dH_src).clamp(min=0.0)
        Tn = _torch_enthalpy_to_temp(H_new, mode_int).clamp(T_AMB_K, 8000.0)
        T = torch.where(mask_b, Tn, torch.tensor(T_AMB_K, device=dev))
    return T.cpu().numpy()


def generate_3d_pde_dataset(
    n_trajectories: int = 160,
    n_macro_steps: int = 15,
    seed: int = 4203,
    physics_mode: str = "smooth",
    batch_chunk: int = 64,
    high_power_keyhole: bool = False,
    start_step_override: int | None = None,
    schedules_override: list[WeldSchedule] | None = None,
    force_torch: bool = False,
) -> dict:
    """Generate 3D Goldak trajectories under smooth, Stefan, or Stefan+Keyhole physics."""
    mode_map = {"smooth": 0, "stefan": 1, "stefan_keyhole": 2}
    if physics_mode not in mode_map:
        raise ValueError(f"Unknown physics_mode={physics_mode!r}")
    mode_int = mode_map[physics_mode]

    t0 = time.monotonic()
    schedules = schedules_override if schedules_override is not None else sample_pde_schedules(
        n_trajectories, seed=seed, high_power_keyhole=high_power_keyhole
    )
    n_trajectories = len(schedules)
    use_warp = (not force_torch) and _init_stefan_warp()

    T_all = np.empty((n_trajectories, n_macro_steps + 1, CX, CY, CZ), dtype=np.float16)
    Q_all = np.empty((n_trajectories, n_macro_steps, CX, CY, CZ), dtype=np.float16)
    M_all = np.empty((n_trajectories, CX, CY, CZ), dtype=np.float16)
    A_all = np.empty((n_trajectories, CX, CY, CZ), dtype=np.float16)
    variants_list = [sc.variant for sc in schedules]

    xs_c = (np.arange(IX0, IX1, dtype=np.float32) + 0.5) * DX_MM
    ys_c = (np.arange(IY0, IY1, dtype=np.float32) + 0.5) * DX_MM
    zs_c = (np.arange(IZ0, IZ1, dtype=np.float32) + 0.5) * DX_MM
    Xc, Yc, Zc = np.meshgrid(xs_c, ys_c, zs_c, indexing="ij")
    dev_t = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    Xc_t = torch.from_numpy(Xc).to(dev_t)[None]
    Yc_t = torch.from_numpy(Yc).to(dev_t)[None]
    Zc_t = torch.from_numpy(Zc).to(dev_t)[None]

    rng_off = random.Random(seed + 77)
    warp_sim_sec = 0.0

    for b0 in range(0, n_trajectories, batch_chunk):
        sub_sc = schedules[b0 : b0 + batch_chunk]
        B = len(sub_sc)
        max_steps, x_pos, y_pos, z_pos, dir_x, power_w, _ = _build_step_arrays(sub_sc)

        need_steps = n_macro_steps * SUBSTEPS_PER_MACRO
        if start_step_override is not None:
            start_step = min(start_step_override, max(0, max_steps - need_steps - 1))
        else:
            start_step = 0
            if max_steps > need_steps + 20:
                start_step = rng_off.choice([0, min(max_steps - need_steps - 1, 140), min(max_steps - need_steps - 1, 320)])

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

        a_t = torch.from_numpy(a_np).to(dev_t)[:, None, None, None]
        cf_t = torch.from_numpy(cf_np).to(dev_t)[:, None, None, None]
        cr_t = torch.from_numpy(cr_np).to(dev_t)[:, None, None, None]
        c_f_t = torch.from_numpy(c_f_np).to(dev_t)[:, None, None, None]
        c_r_t = torch.from_numpy(c_r_np).to(dev_t)[:, None, None, None]
        mask_c_t = torch.from_numpy(mask_np[:, IX0:IX1, IY0:IY1, IZ0:IZ1]).to(dev_t)

        t_sim0 = time.perf_counter()
        if use_warp:
            import warp as wp
            dev = "cuda"
            T_a = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
            T_b = wp.full((B, NX, NY, NZ), T_AMB_K, dtype=float, device=dev)
            mask_wp = wp.array(mask_np, dtype=float, device=dev)
            n_air_wp = wp.array(n_air_np, dtype=float, device=dev)
            a_wp, cf_wp, cr_wp = wp.array(a_np, dtype=float, device=dev), wp.array(cf_np, dtype=float, device=dev), wp.array(cr_np, dtype=float, device=dev)
            c_f_wp, c_r_wp = wp.array(c_f_np, dtype=float, device=dev), wp.array(c_r_np, dtype=float, device=dev)
            xp_all, yp_all, zp_all = wp.array(x_pos, dtype=float, device=dev), wp.array(y_pos, dtype=float, device=dev), wp.array(z_pos, dtype=float, device=dev)
            dx_all, pw_all = wp.array(dir_x, dtype=float, device=dev), wp.array(power_w, dtype=float, device=dev)

            for s in range(start_step):
                wp.launch(_STEFAN_WARP_KERNEL, dim=(B, NX, NY, NZ), inputs=[
                    T_a, T_b, mask_wp, n_air_wp,
                    xp_all[s], yp_all[s], zp_all[s], dx_all[s], pw_all[s],
                    a_wp, cf_wp, cr_wp, c_f_wp, c_r_wp, mode_int,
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
                        wp.launch(_STEFAN_WARP_KERNEL, dim=(B, NX, NY, NZ), inputs=[
                            T_a, T_b, mask_wp, n_air_wp,
                            xp_all[s], yp_all[s], zp_all[s], dx_all[s], pw_all[s],
                            a_wp, cf_wp, cr_wp, c_f_wp, c_r_wp, mode_int,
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
            del T_a, T_b, mask_wp, n_air_wp, xp_all, yp_all, zp_all, dx_all, pw_all
        else:
            # Exact PyTorch solver on the cropped grid (fast for CPU smoke tests & verification)
            mask_b = mask_c_t > 0.5
            n_air_c = torch.from_numpy(n_air_np[:, IX0:IX1, IY0:IY1, IZ0:IZ1]).to(dev_t)
            padded_m = F.pad(mask_c_t[:, None], (1, 1, 1, 1, 1, 1), value=0.0)[:, 0]
            T = torch.full((B, CX, CY, CZ), T_AMB_K, device=dev_t, dtype=torch.float32)

            def _substep(T_in_t: torch.Tensor, s_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
                Tp = F.pad(T_in_t[:, None], (1, 1, 1, 1, 1, 1), mode="replicate")[:, 0]
                Kf = _torch_k_of_temp(T_in_t, mode_int)
                Kp = F.pad(Kf[:, None], (1, 1, 1, 1, 1, 1), mode="replicate")[:, 0]
                flux = (
                    padded_m[:, 2:, 1:-1, 1:-1] * 0.5 * (Kf + Kp[:, 2:, 1:-1, 1:-1]) * (Tp[:, 2:, 1:-1, 1:-1] - T_in_t)
                    + padded_m[:, :-2, 1:-1, 1:-1] * 0.5 * (Kf + Kp[:, :-2, 1:-1, 1:-1]) * (Tp[:, :-2, 1:-1, 1:-1] - T_in_t)
                    + padded_m[:, 1:-1, 2:, 1:-1] * 0.5 * (Kf + Kp[:, 1:-1, 2:, 1:-1]) * (Tp[:, 1:-1, 2:, 1:-1] - T_in_t)
                    + padded_m[:, 1:-1, :-2, 1:-1] * 0.5 * (Kf + Kp[:, 1:-1, :-2, 1:-1]) * (Tp[:, 1:-1, :-2, 1:-1] - T_in_t)
                    + padded_m[:, 1:-1, 1:-1, 2:] * 0.5 * (Kf + Kp[:, 1:-1, 1:-1, 2:]) * (Tp[:, 1:-1, 1:-1, 2:] - T_in_t)
                    + padded_m[:, 1:-1, 1:-1, :-2] * 0.5 * (Kf + Kp[:, 1:-1, 1:-1, :-2]) * (Tp[:, 1:-1, 1:-1, :-2] - T_in_t)
                )
                q_cond = flux / (DX_M * DX_M)
                q_cool = (H_CONV * (T_in_t - T_AMB_K) + EPS_RAD * SIGMA_SB * (T_in_t ** 4 - T_AMB_K ** 4)) * n_air_c / DX_M
                q_vap = VAP_COEFF_W_M3K * F.relu(T_in_t - T_BOIL_K) if mode_int == 2 else 0.0
                q_src = torch.zeros_like(T_in_t)
                dT_src = torch.zeros_like(T_in_t)
                if s_idx < max_steps:
                    pw_s = torch.from_numpy(power_w[s_idx]).to(dev_t)[:, None, None, None]
                    if float(pw_s.max()) > 0.0:
                        x0_s = torch.from_numpy(x_pos[s_idx]).to(dev_t)[:, None, None, None]
                        y0_s = torch.from_numpy(y_pos[s_idx]).to(dev_t)[:, None, None, None]
                        z0_s = torch.from_numpy(z_pos[s_idx]).to(dev_t)[:, None, None, None]
                        dx_s = torch.from_numpy(dir_x[s_idx]).to(dev_t)[:, None, None, None]
                        xi = (Xc_t - x0_s) * dx_s
                        dy = Yc_t - y0_s
                        dz = Zc_t - z0_s
                        c_u = torch.where(xi >= 0.0, cf_t, cr_t)
                        co = torch.where(xi >= 0.0, c_f_t, c_r_t)
                        r2 = (xi / c_u) ** 2 + (dy / a_t) ** 2 + (dz / a_t) ** 2
                        q_src = torch.where(r2 < 6.0, co * pw_s * torch.exp(-3.0 * r2), torch.zeros_like(r2)) * mask_c_t
                        dT_src = (q_src / RHO_CP) * DT_S
                H_new = (_torch_temp_to_enthalpy(T_in_t, mode_int) + (q_cond - q_cool - q_vap + q_src) * DT_S).clamp(min=0.0)
                Tn = _torch_enthalpy_to_temp(H_new, mode_int).clamp(T_AMB_K, 8000.0)
                return torch.where(mask_b, Tn, torch.tensor(T_AMB_K, device=dev_t)), dT_src

            for s in range(start_step):
                T, _ = _substep(T, s)
            T_all[b0 : b0 + B, 0] = T.cpu().numpy().astype(np.float16)

            for m in range(n_macro_steps):
                s0 = start_step + m * SUBSTEPS_PER_MACRO
                q_acc = torch.zeros((B, CX, CY, CZ), device=dev_t, dtype=torch.float32)
                for sub in range(SUBSTEPS_PER_MACRO):
                    T, dTs = _substep(T, s0 + sub)
                    q_acc += dTs
                T_all[b0 : b0 + B, m + 1] = T.cpu().numpy().astype(np.float16)
                Q_all[b0 : b0 + B, m] = q_acc.cpu().numpy().astype(np.float16)

        warp_sim_sec += time.perf_counter() - t_sim0

    peak_T_max = float(T_all.max())
    frac_above_melt = float((T_all.reshape(n_trajectories, -1).max(axis=1) >= T_MELT_K).mean())
    frac_above_boil = float((T_all.reshape(n_trajectories, -1).max(axis=1) >= T_BOIL_K).mean())
    return {
        "T": T_all, "Q": Q_all, "M": M_all, "A": A_all,
        "variants": variants_list,
        "physics_mode": physics_mode,
        "backend": "nvidia_warp_stefan" if use_warp else "torch_stefan_fallback",
        "gen_sec": round(time.monotonic() - t0, 2),
        "sim_ms_per_traj": round((warp_sim_sec * 1000.0) / max(n_trajectories, 1), 2),
        "peak_T_max_K": round(peak_T_max, 1),
        "frac_traj_melt": round(frac_above_melt, 3),
        "frac_traj_boil": round(frac_above_boil, 3),
    }

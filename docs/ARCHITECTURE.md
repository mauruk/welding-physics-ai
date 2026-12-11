# Architecture Overview: Welding Physics AI (Tracks A through D)

This repository contains the multi-physics solvers, neural operators, runtime safety shields, RLVR training scripts, ONNX WebGPU exporters, and verified JSON scorecards behind the four companion Welding Physics AI manuscripts.

## 1. Exact Multi-Physics Ground-Truth Solvers

| Layer | Module | Governing Physics | Discretization / Speed |
| :--- | :--- | :--- | :--- |
| **3D Transient Goldak/Stefan PDE** | `stage5_science/stefan_warp_solver.py`, `welding_warp_rlvr/warp_heat_solver.py` | Conservative enthalpy `dH/dt = div(k(T) grad T) + Q_Goldak - q_cool - q_vap` (`T_melt = 1811 K`, `T_boil = 3134 K`, S355 steel) | `105x55x25` / `104x56x24` (`dx = 2 mm`), batched NVIDIA Warp CUDA + PyTorch fallback |
| **Multi-Pass 4-Alloy 3D PDE** | `stage5_science/multipass_alloy_warp_solver.py` | Dynamic deposition `phi_dep`, exact `t_8/5` tracking, SI Kelvin Stefan bijection across `S355`, `Al 2219`, `S960QL`, `Inconel 718` | `64x32x16` (`dx = 2 mm`), `4,000` trajectories with `0` NaNs and `0.0078%` max energy error |
| **3D MLS-MPM Molten Bead** | `stage5_science/warp_mpm_welding_solver.py` | Gravity slumping (`g_z = -9.81 m/s^2`), surface tension, Marangoni shear, solidification locking, DVS-0937 fillet law `a = min(z_floor, z_wall)/sqrt(2)` | Local `12x10x8` 3D thermal crops, `0.3 mm` (`15,200` particles) and `0.4 mm` (`6,420` particles) |
| **3D Hex8 J2 Elastoplastic FEM** | `stage5_science/wp_c3_c4_stage4d_elastoplastic.py` | Matrix-free GPU inherent-strain thermo-elastoplasticity grounded in BAM Gleeble `S960QL` and Eurocode 3 `S355` yield curves | `950` T-joint cases, `100.0%` convergence `< 1e-6` (max residual `2.00e-7`) |
| **L0 Analytical 3D-SDF** | `stage5_science/stage4a_v21_sdf_sentinel.py` | Exact distance barrier for KUKA KR 210 torch trajectories against baseplate, web, and variable-width clamps | `0.062 ms` per replan (`1.0 mm` clamp halo) |

## 2. Neural Operators, Control & Runtime Safety Shields

- **Stage 4C (`stage4_physics_transformers/stage4c_mini_pde_transformer.py`, `stage5_science/stage4c_fullgrid_sentinel.py`):** 8-layer Pre-Norm 3D-Patch PDE Transformer (`14.33M` cropped `64x32x16`, `14.34M` full-grid `104x56x24` with FlashAttention `full_sdpa` at `6.09 ms/step`). Guarded by **Sentinel C** (decoupled Clean-PCA on `T_gt` + time-indexed conformal quantiles `q_alpha(t)` in `stage5_science/wp_a3c_horizon30_addon.py`).
- **Stage 4B (`stage5_science/wp_b2_stage4b_linearno_ens.py`, `stage5_science/wp_b2b_thin_sheet_4b_ens.py`):** `O(M)` `linearno_linear_mix` thickness-conditioned bead operator (`v1`: 5-fold on `1,800` stations; `v2`: 3-fold on `2,400` stations with `PROC_DIM_V3 = 17` adding `600` `3 mm` thin-sheet MIG stations). Guarded by **Sentinel B v2** (Pullback-Mahalanobis + heteroskedastic epistemic/aleatoric conformal gating).
- **Diff-MPC Bridge (`stage5_science/wp_b3_diff_mpc_bridge.py`):** Differentiable `4C -> 4B` coupling with LogSumExp time-max pooling, smooth mushy-zone mask, `dt = 0.04 s` cold-start micro-stepper, anti-sagging penalty, and ensemble trust region (`44.05 ms` median replanning).
- **Stage 4A v3 (`stage5_science/wp_b5_stage4a_v3_dpc.py`):** `8.33M` Action-Chunking Transformer with frozen-waypoint residual DPC head distilled from Diff-MPC, running true `1x` real-time trajectories at `4.373 ms/chunk` (`228.7 Hz`) with `0.0%` undetected OOD clamp collisions.
- **Multi-Fidelity RLVR Planners (`welding_warp_rlvr/wp_b4_thin_sheet_chirx.py`):** PocketRL `ActGRA` on `Qwen2.5-7B-Instruct` with tightened 3-stage thin-sheet melt-ceiling curriculum (`caps = [520, 340, 260] mm^3`, `q = [0.05, 0.02, 0.0]`), reaching `96.88%` Macro `strict_pass` (`310/320`), `98.75%` `Thin-Sheet-MIG`, `3.089 rad` Fisher-Rao separation, and `99.06%` Macro / `98.75%` Thin-Sheet DVS-0937 agreement (`317/317 = 100.0%` exact 3D MPM match via `4B-Ens v2`).
- **ThermoForge v2.1 & Stage 4D (`stage5_science/wp_c2_thermoforge_v21_chirx.py`, `stage5_science/wp_c3_c4_stage4d_elastoplastic.py`):** `77.86M` (`80M`-tier) dimensionless multi-alloy 3D PDE foundation model (`AdaLN-Zero` conditioning on `dt, Fo, Pe, Ste, T_s*, T_l*`, passing `5/5` gates across 3 seeds) plus `30.9M` `LinearNO-3D` elastoplastic surrogate driving `Pilgerschritt 2.0` back-step co-design (`-41.52%` mean angular distortion across `50` exact 3D FEM proofs).
- **Track D Systems (`stage5_science/wp_d1_weldworld_vla.py`, `wp_d2_onnx_export_and_parity.py`, `wp_d3_ai_welding_scientist.py`, `prepare_intel_welding_dataset.py`):** `8.91M` multimodal `WeldWorld-VLA` + Neural-PDE Kalman assimilator, training-free algebraic `Conv3d`-free ONNX exporter + standalone `webgpu_studio/welding-twin-v2.html`, and evolutionary `AI-Welding-Scientist v1` waveform discovery (`150` exact 3D Stefan proofs).

## 3. Repository Map

- `stage4_physics_transformers/`: Base Stage 4A/4B/4C models and unit suite.
- `stage5_science/`: Track A, B, C, and D physics solvers, training pipelines, audits, ONNX export, and interface contract tests.
- `welding_rlvr/`, `welding_arm_rlvr/`, `welding_warp_rlvr/`: Stages 1 through 3 and `WP-B4` RLVR reward verifiers, data generators, curriculum scripts, and YAML recipes.
- `webgpu_studio/`: Zero-server `welding-twin-v2.html` interactive 3D studio.
- `results/`: Path-scrubbed JSON scorecards from all 4 tracks (100% numeric match to published manuscripts).
- `docs/`: Architecture, reproduction guide, and Intel `arXiv:2409.02290` dataset adapter guide.

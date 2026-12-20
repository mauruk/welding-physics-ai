# Welding Physics AI

**Multi-physics neural operators, deconfounded representation geometry, differentiable control, verifiable reinforcement learning, programmatic PDE discovery, and zero-server WebGPU digital twins for 3D robotic arc welding.**

- **Live Zero-Server WebGPU 3D Studio:** https://www.maurer-christoph.de/ai/viz/welding/welding-twin-v2.html
- **Project Overview:** https://www.maurer-christoph.de/ai/welding.html
- **Model Weights, ONNX Binaries & MPM Datasets (Hugging Face Hub):** https://huggingface.co/mauruk/welding-physics-ai-artifacts *(staged for public release alongside arXiv preprints)*
- **Compute Accounting:** Frozen Tracks A–D release ledger: `879.77 CU` tracked cloud compute across Milestones M1–M5 (`+ 117.46 CU` Colab 90-day FIFO tranche adjustment from the `3,519.22 CU` M1 start balance; `2,521.99 CU` at Dec 16 Tracks A–D freeze). Subsequent exploratory Track E (`NVIDIA ALCHEMI`, Phases E0–E3/E1b) consumed `3.09 CU` on Colab `NVIDIA L4`, leaving `2,518.90 CU` live reserve (`0.00 CU/hr`, `0` active sessions as of 2026-12-20), paired with `0.00 CU` local Apple Silicon M5 Pro and local dual-RTX 6000 Ada workstation execution.
- **Preprint Release Manifest:** All 4 companion arXiv bundles (`A v2 -> B v3 -> C v2 -> D v1`) verified clean-room on 2026-12-16 with `30/30` live arXiv API citations (including Dec 16 concurrent `OLM` `arXiv:2612.22806` updates on Tracks C/D); see [`docs/ARXIV_PREPRINTS.md`](docs/ARXIV_PREPRINTS.md).
- **Licenses:** Code under [Apache-2.0](LICENSE); documentation, JSON scorecards, and companion datasets under [CC BY 4.0](LICENSE-DOCS-DATA).

---

## Four Companion Research Tracks

All four manuscripts follow a pre-registered, falsification-first protocol backed by exact 3D transient Goldak/Stefan GPU-PDEs (`144k` voxels), 3D Moving Least Squares Material Point Method (MLS-MPM) continuum beads, matrix-free 3D Hex8 `J2` thermo-elastoplastic FEM, and analytical 3D-SDF barriers. Every metric below is backed directly by the verified JSON scorecards and AutoSim summaries in [`results/`](results/).

| Track | Scope | Core Verified Results | Scorecard Source |
| :--- | :--- | :--- | :--- |
| **Paper-Track A v2** *(22 pp, 14 figs, 14 tables)* | Thermodynamic Boundary Topology & Self-Skeptical Physics AI | 5-seed `|Delta T|`-deconfounded Stefan pullback main effect `+0.3627` (`95%` CI `[0.0363, 0.6891]`), bimodal `1811 K` (`1.6203`) / `3134-3300 K` (`2.14-2.47`) stratification; multi-scale `TwoNN` 2D phase-surface law (`[2.15, 2.31]` at `2 mm` in `6/7` arms vs. `[2.84, 3.24]` at `8 mm`); causal Top-K `SAE-FNO` `6.48-6.99x` selective `1811 K` ablation; `H2-A1` straightening `-50.2%` curvature (`p=0.00181`); `L0` `0.062 ms` 3D-SDF + Conformal Sentinel A drives undetected `ood3` collisions `100.0% -> 0.0%` (`0/270`). | [`results/track_a/`](results/track_a/) |
| **Paper-Track B v3** *(11 pp, 6 figs, 7 tables)* | Multi-Fidelity Diff-MPC, Continuum MPM Active Learning, 3-Seed RLVR Curriculum & `1x` Real-Time DPC | `WP-B1` `1,800` multi-thickness (`3/6/12 mm`) MPM stations (`0.00%` divergence, `0.0000 mm` DVS law err); `WP-B2b` `2,400`-station `4B-LinearNO-Ens v2` (`0.1040 mm` OOF MAE, `95.62%` acc, `1.0000` true OOD thin-sheet burn-through AUROC); `WP-B3` RTI Diff-MPC (`44.05 ms`, `100.0%` cold-start, `0.0%` sagging); `WP-B4` tightened 3-stage `Qwen2.5-7B` RLVR across **3 seeds (`42/43/44`, `960` rollouts)**: **`86.98 +/- 19.07%`** Macro (`>= 75%` PASS), **`97.92 +/- 2.60%`** Thin-Sheet, `0.21 +/- 0.36%` teleport (`<= 0.5%` PASS), `2.711 +/- 0.560 rad` Fisher-Rao; peak **`seed=44` `99.06%` Macro (`317/320`), `100.0%` Thin & Structural, `0.00%` teleport, `H = 0.2120 nats` PASS** (`seed=42` `4B-Ens v2` 640-rollout re-score `99.06%` Macro / `98.75%` Thin with `317/317 = 100.0%` exact MPM GT match); `WP-B5` `8.33M` `1x` RT DPC (`100.0%` ID pass, `0.1167 mm` TCP, `228.7 Hz`, `0.0%` OOD collisions); `WP-A3c` Clean-PCA + Time-Indexed Conformal (`0/10` cascades, `2.17%` Smooth / `2.48%` Stefan fallback). | [`results/track_b/`](results/track_b/) |
| **Paper-Track C v2** *(11 pp, 4 figs, 6 tables; Dec 16 `OLM` sync)* | Multi-Alloy `ThermoForge v2.1/v2.2`, `Stage 4D` Pilgerschritt 2.0 Stretch, `AutoSim` Pilot B & `OLM` Comparison | `WP-C1` `4,000` 4-alloy 3D PDE trajectories (`S355`, `Al 2219`, `S960QL`, `Inconel 718`; `0` NaNs, `0.0078%` max energy err, `0.011%` Al 2219 parity); `WP-C2` `ThermoForge v2.1 80M` (`77.86M`, 3 seeds, `5/5` PASS: `23.94 +/- 1.33 K` ID RMSE, `1.403%` enthalpy, `0.8811` Melt-IoU, `13.22 K` Nyquist, `+36.66%` ZS); **`WP-C2b` (`ThermoForge v2.2` isolated per-alloy PEFT, `0.00 CU`, `8/8` PASS)**: Macro `31.33 +/- 2.09 K`, `1.449%` enthalpy, `0.8784` IoU (`S960QL 0.8568`, `Inconel 718 0.9000`); **`WP-C4c` Pilgerschritt 2.0 Stretch (`50` exact 3D Hex8 `J2` FEM proofs)**: **`55.00%` mean angular distortion reduction** (`1.4254 -> 0.6209 deg`, max `75.39%`, `>= 50%` PASS; no-kinetics `51.35%`; BAM `S960QL` **`63.73%`**; 3-seed `Stage 4D c4c` `0.00997 +/- 0.00085 deg` MAE, `10.94 ms`); **`AutoSim` Gate 1/2 Pilot B (`0.00 CU`)**: `V5` discovered nonlinear 2D Stefan enthalpy PDE reaching `1.811%` val enthalpy err (`27.4x` below persistence, `< 3.5%` PASS); Dec 16 comparative Related-Work positioning against concurrent `OLM` (`arXiv:2612.22806`). | [`results/track_c/`](results/track_c/), [`results/autosim/`](results/autosim/) |
| **Paper-Track D v1** *(9 pp, 3 figs, 4 tables; Dec 16 `OLM` sync)* | `WeldWorld-VLA`, Zero-Server WebGPU 3D Twin Studio, `AI-Welding-Scientist v1`, `AutoSim` Pilot A & `OLM` Comparison | `WP-D1` `8.91M` `WeldWorld-VLA` (`1.0000` dark / `0.9996` mean AUROC on 100% real 715-FPS `pulse700fps` HDF5 recordings; `-85.72%` penetration RMSE `0.6142 -> 0.0877 mm` via Neural-PDE Kalman assimilation; smoke-tested drop-in adapter for Intel `arXiv:2409.02290`); `WP-D2` `3.45 MB` FP16 `4B-LinearNO` (`0.00321 mm`, `7.74 ms` Metal GPU) + training-free `4.54 MB` `Conv3d`-free `4C` ONNX (`0` `Conv3d` ops, `0.00215 K`, `18.62 ms` GPU / `38.80 ms` CPU); `WP-D3` evolutionary waveform discovery (`150` exact 3D Stefan proofs: `+30.99%` speed, `0.964%` asymmetry, `100.0%` DVS/EN-1011, `-28.87%` `G/R`, S960QL `t_8/5 = 11.314 s`); **`AutoSim` Gate 1/2 Pilot A (`0.00 CU`, real 715-FPS `pulse700fps_arc_pool`)**: `V4` discovered 2D diffusion + decay + radial advection PDE reaching **`valRmse 0.1253`** (`-19.5%` vs persistence, within `2.5%` of hand-crafted `baseline_physics.py`); Dec 16 comparative positioning against `OLM-EnKF` (`arXiv:2612.22806`). | [`results/track_d/`](results/track_d/), [`results/autosim/`](results/autosim/) |

---

## Ongoing Extension: Track E Preview (`NVIDIA ALCHEMI` Atomistics, Phases E0–E3)

Extending the continuum stack downward to the atomic scale via `nvalchemi-toolkit 0.3.0` (Apache-2.0) + `cuEquivariance` (`3.09 CU` Colab `L4`, separate from the frozen Tracks A–D preprints; full summary & honest partial falsifications in [`docs/TRACK_E_ALCHEMI_SUMMARY.md`](docs/TRACK_E_ALCHEMI_SUMMARY.md) and path-scrubbed scorecards in [`results/track_e/`](results/track_e/)):

- **Phase E1b (`S960QL` H-Diffusion Closure, `4/4` PASS):** Stress-converged `bcc-Fe` (`max|P| = 0.00175 GPa`, `dV_H = +1.819 A^3`, `E_trap^vac = -0.653 eV`), `3/3` converged batched CI-NEB paths (`E_a^T->T = 0.0764 eV`, vacancy detrap `0.5024 eV`), and `100 ps` batched NVT MD Arrhenius fit **`R^2 = 0.9917`**, **`D_0 = 7.75e-8 m^2/s`** (`+7.2%` vs. exp.), **`E_a^MD = 0.0866 eV`**, yielding a **`902.5x`** Oriani 200 C bakeout retardation at `N_T = 1e-4`.
- **Phase E2 (Constitutive Curves, `4/5` PASS / honest partial falsification):** `L_f(Fe) = 279.1 kJ/kg` (`+3.4%`), `gamma_100(Fe/Al) < 5%`, while non-spin-polarized `medium-mpa-0` over-stiffens `0 K` `E_Fe = 256.6 GPa` (`+22.2%`) and under-predicts Curie softening.
- **Phase E3 (3-MLIP Audit, Equivariant LoRA & Distillation, `3/5` PASS / honest partial falsification):** `mace-matpes-r2scan-0` recovers `E_300K(Fe) = 214.23 GPa` (`+2.0%`); Equivariant LoRA (`2.75%` trainable) cuts melt force MAE `88.3 -> 44.1 meV/A`, whereas `small-0b2` distillation reached `1.40x` (`< 1.5x` gate). **No non-commercial ASL (`medium-omat-0`) weights are redistributed.**

---

## Honest Partial Falsifications & Scope Boundaries

Negative and qualified results are preserved alongside positive breakthroughs:

- **Multi-seed RLVR variance & 14B scaling collapse (Track B):** Across 3 seeds (`42/43/44`), `WP-B4` passes the macro (`86.98% >= 75%`), thin-sheet (`97.92%`), zero-teleport (`0.21% <= 0.5%`), and Fisher-Rao (`2.711 rad >= 0.35`) gates, with `seed=44` resolving both `seed=42` residual diagnostics (`0.00%` teleport, `H = 0.2120 nats`). However, `seed=43` (`65.00%` macro, `0.0%` Structural vs. `100.0%` Medium) documents a Stage-2-to-Stage-3 Structural/Medium oscillation under `kl_yaml_key: null`, while scaling directly to `Qwen2.5-14B` triggered rapid output Fisher-Rao collapse (`0.000 rad`), cancelling `32B`.
- **Fallback & diagnostic disclosures in `WP-C4c` (Track C):** On `2/50` extreme cases, Pilgerschritt 2.0 safely falls back (`0%` reduction) to preserve root-fusion compliance (`T_root >= 1500.6 C`). The raw run JSON recorded an uninitialized `1e9` sentinel on those 2 fallback rows in `surrogate_parity_deg`; `stage5_science/wp_c4c_pilgerschritt_stretch.py` fixes this directly by evaluating the surrogate on the baseline configuration (`L787`).
- **AutoSim Pilot A/B open targets (Tracks C & D):** In Pilot A (`pulse700fps_arc_pool`), discovered PDE `V4` cuts validation RMSE by `19.5%` (`0.1253`) while leaving `valOutageAuroc = 0.4333` and `valPeakIntensityMae = 0.5316` open for warm-started `--previous-kb` continuation. In Pilot B (`wp_c1_2d_meltpool`), `V5` passes the `< 3.5%` enthalpy gate (`1.811%`) while `valMeltIou = 0.090` reflects a `0.80 s` preheat offset compared to `ThermoForge v2.2` (`31.33 K`, `0.8784` IoU).
- **Real vs. synthetic multimodal benchmarks & data IP boundary (Track D):** `WP-D1`'s `pulse700fps` benchmark uses 100% real 715-FPS HDF5 camera frames (`t9_.h5` to `t12_.h5`), whereas the 11-class multimodal benchmark uses a pre-registered synthetic fallback pending gated Hugging Face approval of Intel's `arXiv:2409.02290` dataset (adapter ready in `stage5_science/prepare_intel_welding_dataset.py`; see [`docs/INTEL_DATASET_INTEGRATION.md`](docs/INTEL_DATASET_INTEGRATION.md)). Raw `pulse700fps` HDF5 video files are intentionally NOT included in this repository or in Hugging Face staging pending written third-party/partner IP clearance.
- **Legacy `orig96` domain boundary (Track B):** Zero-shot evaluation of real-crop `4B-LinearNO-Ens` on analytical-ellipsoid `orig96` yields `1.0734 mm` MAE, confirming that analytical ellipsoids and real 3D PDE thermal crops occupy distinct domains.

---

## Quickstart

```bash
# 1. Run physics contract & smoke tests locally (no GPU required)
PYTHONPATH=. pytest stage5_science/test_physics_interface_contract.py
PYTHONPATH=. python3 stage4_physics_transformers/test_stage4_suite.py
PYTHONPATH=. python3 stage5_science/wp_c4c_pilgerschritt_stretch.py --smoke --out-dir /tmp/smoke_wp_c4c
PYTHONPATH=. python3 stage5_science/prepare_intel_welding_dataset.py --smoke --out-dir /tmp/smoke_intel

# 2. Launch the zero-server 3D Welding Twin Studio locally
python3 -m http.server 8765 --directory webgpu_studio
# Open http://127.0.0.1:8765/welding-twin-v2.html
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) for the full module map, Hugging Face artifact download instructions, and reproduction commands.

---

## Citation

Use the GitHub **"Cite this repository"** widget (powered by [`CITATION.cff`](CITATION.cff)) or cite the companion arXiv preprints once announced.

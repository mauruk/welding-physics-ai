# Welding Physics AI

**Multi-physics neural operators, deconfounded representation geometry, differentiable control, verifiable reinforcement learning, and zero-server WebGPU digital twins for 3D robotic arc welding.**

- **Live Zero-Server WebGPU 3D Studio:** https://www.maurer-christoph.de/ai/viz/welding/welding-twin-v2.html
- **Project Overview:** https://www.maurer-christoph.de/ai/welding.html
- **Model Weights, ONNX Binaries & MPM Datasets (Hugging Face Hub):** https://huggingface.co/mauruk/welding-physics-ai-artifacts *(staged for public release alongside arXiv preprints)*
- **Licenses:** Code under [Apache-2.0](LICENSE); documentation, JSON scorecards, and companion datasets under [CC BY 4.0](LICENSE-DOCS-DATA).

---

## Four Companion Research Tracks

All four manuscripts follow a pre-registered, falsification-first protocol backed by exact 3D transient Goldak/Stefan GPU-PDEs (`144k` voxels), 3D Moving Least Squares Material Point Method (MLS-MPM) continuum beads, matrix-free 3D Hex8 `J2` thermo-elastoplastic FEM, and analytical 3D-SDF barriers. Every metric below is backed directly by the verified JSON scorecards in [`results/`](results/).

| Track | Scope | Core Verified Results | Scorecard Source |
| :--- | :--- | :--- | :--- |
| **Paper-Track A v2** *(22 pp, 14 figs, 14 tables)* | Thermodynamic Boundary Topology & Self-Skeptical Physics AI | 5-seed `|Delta T|`-deconfounded Stefan pullback main effect `+0.3627` (`95%` CI `[0.0363, 0.6891]`), bimodal `1811 K` (`1.6203`) / `3134-3300 K` (`2.14-2.47`) stratification; multi-scale `TwoNN` 2D phase-surface law (`[2.15, 2.31]` at `2 mm` in `6/7` arms vs. `[2.84, 3.24]` at `8 mm`); causal Top-K `SAE-FNO` `6.48-6.99x` selective `1811 K` ablation; `H2-A1` straightening `-50.2%` curvature (`p=0.00181`); `L0` `0.062 ms` 3D-SDF + Conformal Sentinel A drives undetected `ood3` collisions `100.0% -> 0.0%` (`0/270`). | [`results/track_a/`](results/track_a/) |
| **Paper-Track B v3** *(11 pp, 6 figs, 7 tables)* | Multi-Fidelity Diff-MPC, Continuum MPM Active Learning, RLVR Curriculum & `1x` Real-Time DPC | `WP-B1` `1,800` multi-thickness (`3/6/12 mm`) MPM stations (`0.00%` divergence, `0.0000 mm` DVS law err); `WP-B2b` `2,400`-station `4B-LinearNO-Ens v2` (`0.1040 mm` OOF MAE, `95.62%` acc, `1.0000` true OOD thin-sheet burn-through AUROC); `WP-B3` RTI Diff-MPC (`44.05 ms`, `100.0%` cold-start, `0.0%` sagging); `WP-B4` tightened 3-stage `Qwen2.5-7B` RLVR (`96.88%` Macro `310/320`, `98.75%` Thin-Sheet `79/80`, `3.089 rad` Fisher-Rao, `99.06%` Macro / `98.75%` Thin-Sheet `4B-Ens v2` with `317/317 = 100.0%` exact MPM GT match); `WP-B5` `8.33M` `1x` RT DPC (`100.0%` ID pass, `0.1167 mm` TCP, `228.7 Hz`, `0.0%` OOD collisions); `WP-A3c` Clean-PCA + Time-Indexed Conformal (`0/10` cascades, `2.17%` Smooth / `2.48%` Stefan fallback). | [`results/track_b/`](results/track_b/) |
| **Paper-Track C v2** *(9 pp, 4 figs, 5 tables; `17/17` primary gates PASS)* | Dimensionless Multi-Alloy `ThermoForge v2.1` & `Stage 4D` Pilgerschritt 2.0 Co-Design | `WP-C1` `4,000` 4-alloy 3D PDE trajectories (`S355`, `Al 2219`, `S960QL`, `Inconel 718`; `0` NaNs, `0.0078%` max energy err, `0.011%` Al 2219 parity); `WP-C2` `ThermoForge v2.1 80M` (`77.86M`, 3 seeds, `5/5` PASS: `23.94 +/- 1.33 K` ID RMSE, `1.403%` ID enthalpy err, `0.8811` Melt-IoU, `13.22 K` Nyquist `0.10 s` RMSE, `+36.66%` zero-shot gain, `1.660%` 16-shot enthalpy); `WP-C3/C4` `950` Hex8 `J2` FEM cases (`100%` conv `< 1e-6`), `30.9M` `Stage 4D` (`0.0058 deg` MAE, `10.81 ms`), `Pilgerschritt 2.0` `-41.52%` mean angular distortion (`1.4606 -> 0.8535 deg`, peak `51.97%`, `50/50` exact FEM verified). | [`results/track_c/`](results/track_c/) |
| **Paper-Track D v1** *(8 pp, 3 figs, 3 tables; `12/12` primary gates PASS)* | `WeldWorld-VLA`, Zero-Server WebGPU 3D Twin Studio & `AI-Welding-Scientist v1` | `WP-D1` `8.91M` `WeldWorld-VLA` (`1.0000` dark / `0.9996` mean AUROC on 100% real 715-FPS `pulse700fps` HDF5 recordings; `-85.72%` penetration RMSE `0.6142 -> 0.0877 mm` via Neural-PDE Kalman assimilation; smoke-tested drop-in adapter for Intel `arXiv:2409.02290`); `WP-D2` `3.45 MB` FP16 `4B-LinearNO` (`0.00321 mm`, `7.74 ms` Metal GPU) + training-free `4.54 MB` `Conv3d`-free `4C` ONNX (`0` `Conv3d` ops, `0.00215 K`, `18.62 ms` GPU / `38.80 ms` CPU); `WP-D3` evolutionary waveform discovery verified on `150` exact 3D Stefan proofs (`+30.99%` speed, `0.964%` asymmetry, `100.0%` DVS/EN-1011, `-28.87%` `G/R`, S960QL `t_8/5 = 11.314 s`). | [`results/track_d/`](results/track_d/) |

---

## Honest Partial Falsifications & Scope Boundaries

Negative and qualified results are preserved alongside positive breakthroughs:

- **Single-stage RLVR & 14B scaling collapse (Track B):** Single-stage `Qwen2.5-7B` stalled at `0.0%` thin-sheet `melt_ok` before the tightened 3-stage curriculum resolved it (`98.75%`), while scaling directly to `Qwen2.5-14B` triggered rapid output Fisher-Rao collapse (`0.000 rad`), cancelling the `32B` run. Two secondary diagnostics remain disclosed on the `96.88%` 7B run: `0.63%` (`2/320`) Structural teleport rollouts and Stage-3 within-regime determinism (`0.0020 nats` after Stage-2 recovery to `0.4997 nats`).
- **Pilgerschritt 2.0 stretch threshold (Track C):** Exact 3D FEM verification passes the `>= 35%` primary distortion-reduction gate cleanly (`41.52%` mean across `50` proofs), while exceeding the `>= 50%` stretch goal only on peak geometries (`51.97%` max).
- **Real vs. synthetic multimodal benchmarks (Track D):** `WP-D1`'s `pulse700fps` benchmark uses 100% real 715-FPS HDF5 camera frames (`t9_.h5` to `t12_.h5`), whereas the 11-class multimodal benchmark uses a pre-registered synthetic fallback pending gated Hugging Face approval of Intel's `arXiv:2409.02290` dataset (adapter ready in `stage5_science/prepare_intel_welding_dataset.py`; see [`docs/INTEL_DATASET_INTEGRATION.md`](docs/INTEL_DATASET_INTEGRATION.md)).
- **Legacy `orig96` domain boundary (Track B):** Zero-shot evaluation of real-crop `4B-LinearNO-Ens` on analytical-ellipsoid `orig96` yields `1.0734 mm` MAE, confirming that analytical ellipsoids and real 3D PDE thermal crops occupy distinct domains.

---

## Quickstart

```bash
# 1. Run physics contract & smoke tests locally (no GPU required)
PYTHONPATH=. pytest stage5_science/test_physics_interface_contract.py
PYTHONPATH=. python3 stage4_physics_transformers/test_stage4_suite.py
PYTHONPATH=. python3 stage5_science/prepare_intel_welding_dataset.py --smoke --out-dir /tmp/smoke_intel

# 2. Launch the zero-server 3D Welding Twin Studio locally
python3 -m http.server 8765 --directory webgpu_studio
# Open http://127.0.0.1:8765/welding-twin-v2.html
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) for the full module map, Hugging Face artifact download instructions, and reproduction commands.

---

## Citation

Use the GitHub **"Cite this repository"** widget (powered by [`CITATION.cff`](CITATION.cff)) or cite the companion arXiv preprints once announced.

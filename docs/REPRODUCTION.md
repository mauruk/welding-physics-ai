# Reproduction Guide

This guide explains how to run local smoke tests, inspect verified scorecards, download companion model/dataset artifacts from Hugging Face Hub, and reproduce individual work packages.

## 1. Environment Setup

Python `3.10+` with PyTorch `2.4+` (CUDA or Apple Silicon MPS; CPU works for unit/smoke tests):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy scipy pytest pyyaml onnx onnxruntime
```

Optional packages for full GPU-accelerated PDE/MPM generation and RLVR training:
- `warp-lang>=1.19.0` (NVIDIA Warp CUDA kernels for batched 3D Goldak/Stefan PDE and MLS-MPM)
- `pocketrl` and `vllm` (for `Qwen2.5-7B-Instruct` RLVR training in `welding_warp_rlvr/`)
- `huggingface_hub` (for downloading pretrained `.pt` checkpoints, `.onnx` studio binaries, and `real_mpm_stations_v3_2400.json`)

## 2. Fast Zero-GPU Smoke & Contract Verification

Run directly from the repository root (`PYTHONPATH=.`):

```bash
# Physics interface contract & SI unit guard tests
PYTHONPATH=. pytest stage5_science/test_physics_interface_contract.py

# Stage 4 neural architecture suite smoke tests
PYTHONPATH=. python3 stage4_physics_transformers/test_stage4_suite.py

# Track A Sprint 1B conformal Sentinel B verification (uses results/track_a/sprint1a_stage4b_sentinel_b_report.json)
PYTHONPATH=. python3 stage5_science/test_sprint1b.py

# Track B WP-B4 thin-sheet curriculum + dynamic reward-loader smoke test
PYTHONPATH=. python3 welding_warp_rlvr/wp_b4_thin_sheet_chirx.py --smoke --out-dir /tmp/smoke_wp_b4

# Track C ThermoForge v2.1 80M streaming LRU smoke test
PYTHONPATH=. python3 stage5_science/wp_c2_thermoforge_v21_chirx.py --smoke --out-dir /tmp/smoke_wp_c2_v21

# Track D Intel arXiv:2409.02290 multimodal dataset adapter smoke test
PYTHONPATH=. python3 stage5_science/prepare_intel_welding_dataset.py --smoke --out-dir /tmp/smoke_intel_adapter
```

## 3. Fetching Large Binary Artifacts (Hugging Face Hub)

Pretrained `.pt` checkpoints (`4B-LinearNO-Ens v1/v2`, `Stage 4A v3`, `Stage 4D LinearNO-3D`), WebGPU `.onnx` exports (`stage4b_linearno_fold0_fp16.onnx`, `stage4c_conv3d_free.onnx`), and MPM station datasets (`real_mpm_stations_v3_2400.json`, `mpm_crops_2400.npz`) are hosted separately on Hugging Face Hub to keep this Git repository lean (`< 25 MiB`):

```bash
export WELDING_ARTIFACTS_DIR="$PWD/artifacts"
huggingface-cli download mauruk/welding-physics-ai-artifacts --local-dir "$WELDING_ARTIFACTS_DIR"
```

After downloading artifacts, verify SHA-256 checksums against `MANIFEST.sha256` inside the downloaded directory, or run the ONNX parity export locally:

```bash
PYTHONPATH=. python3 stage5_science/wp_d2_onnx_export_and_parity.py \
  --m2-dir "$WELDING_ARTIFACTS_DIR/track_b" \
  --out-dir runs/wp_d2_webgpu_studio
```

## 4. Opening the Zero-Server WebGPU 3D Twin Studio Locally

`webgpu_studio/welding-twin-v2.html` makes zero external network requests and opens directly in any modern browser:

```bash
python3 -m http.server 8765 --directory webgpu_studio
# Open http://127.0.0.1:8765/welding-twin-v2.html
```

Live hosted preview: https://www.maurer-christoph.de/ai/viz/welding/welding-twin-v2.html

## 5. Intel Robotic Welding Multimodal Dataset (`arXiv:2409.02290`)

The real 4,040-sample Intel dataset is gated under the Intel Research Use License Agreement on Hugging Face. See [docs/INTEL_DATASET_INTEGRATION.md](INTEL_DATASET_INTEGRATION.md) for the verified dataset URL, license workflow, and drop-in `.npz` conversion commands for `stage5_science/wp_d1_weldworld_vla.py`.

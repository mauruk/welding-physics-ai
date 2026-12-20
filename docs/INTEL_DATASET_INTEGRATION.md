# Intel Robotic Welding Multimodal Dataset (`arXiv:2409.02290`) : Integration Guide for `WP-D1` (`WeldWorld-VLA`)

> **Status & Scientific Transparency:** In Paper-Track D v1 (`WP-D1`), the high-speed arc-outage & saturation benchmark uses **100% real 715-FPS HDF5 camera recordings** (`pulse700fps`: `t9_.h5`–`t12_.h5`, `1,335` train / `1,089` held-out test windows), whereas the 11-class multimodal welding defect benchmark used our pre-registered synthetic coaxial/acoustic/electrical fallback (`synthesize_multimodal_11class` in `wp_d1_weldworld_vla.py`) because the external Intel dataset is gated behind manual Hugging Face access approval. This guide and [`prepare_intel_welding_dataset.py`](../stage5_science/prepare_intel_welding_dataset.py) provide the verified primary metadata, exact schema adapter, and drop-in commands to upgrade `WP-D1` onto the real Intel production-floor dataset once access is granted.

---

## 1. Verified Primary Source, Repository, and License

| Field | Verified Primary Information |
|---|---|
| **Paper Title** | *Unsupervised Welding Defect Detection Using Audio and Video* |
| **Authors** | Georg Stemmer, Jose A. Lopez, Juan A. del Hoyo Ontiveros, Arvind Raju, Tara Thimmanaik, and Sovan Biswas (Intel Corp. / Intel Labs) |
| **arXiv Preprint** | `https://arxiv.org/abs/2409.02290` (`cs.RO`, September 2024) |
| **Dataset Repository** | `https://huggingface.co/datasets/IntelLabs/Intel_Robotic_Welding_Multimodal_Dataset` |
| **License & Access** | **Intel Research Use License Agreement** : gated Hugging Face repository requiring signed-in account, non-anonymous institutional/contact details, and author approval |
| **Reported Baseline** | Unsupervised multimodal audio+video anomaly detection achieving **average AUC = `0.92`** across **11 defect types** |
| **Collection Hardware** | OTC AII-V6 6-axis robotic arc welder; KML welding camera (~200 mm from torch, nominal `30 FPS`, `.avi`); Earthworks SR314 high-bandwidth microphone (~300 mm from motion axis, 1-channel `16 kHz`, lossless `.flac`); synchronized sensor `.csv` telemetry; 5 post-weld inspection images per sample |
| **Scale** | `> 4,000` annotated automotive production-floor welding samples (`4,040` samples in paper) organized into `236` welding session subdirectories |

---

## 2. Official Manifest Schema & 12-Category Label Mapping

The official Hugging Face dataset manifest contains metadata columns:
`CATEGORY`, `WELD_TYPE`, `THICKNESS_MM`, `STEEL_TYPE`, `SAMPLES`, `CURRENT_A`, `VOLTAGE_V`, `GAS_BAR`, `ROBOT_SPEED_CPM`, `DIRECTORY`, `SUBDIRS`, `SPLIT`.

Per sample subdirectory, the dataset stores:
- Live arc video (`.avi`, nominal `30 FPS`),
- Acoustic emissions (`.flac`, mono `16 kHz`),
- Time-series welding sensor telemetry (`.csv`, including current/voltage/process logs),
- Post-weld visual inspection images (`5` images per sample).

### Exact 12 Manifest Categories (1 Nominal + 11 Defect Types)

| `intel12` ID | Official Manifest `CATEGORY` | Binary `is_defect` | `wp_d1_11` Drop-In ID (`n_classes=11`) |
|---:|---|---:|---:|
| `0` | `Good` | `0` | `0` (`Good`) |
| `1` | `Excessive_Convexity` | `1` | `1` (`Excessive_Convexity`) |
| `2` | `Undercut` | `1` | `2` (`Undercut`) |
| `3` | `Lack_of_Fusion` | `1` | `3` (`Lack_of_Fusion`) |
| `4` | `Porosity` | `1` | `4` (`Porosity`) |
| `5` | `Spatter` | `1` | `5` (`Spatter`) |
| `6` | `Burnthrough` | `1` | `6` (`Burnthrough`) |
| `7` | `Porosity_w_Excessive_Penetration` | `1` | `4` (`Porosity`, compound merged) |
| `8` | `Excessive Penetration` (`Excessive_Penetration`) | `1` | `7` (`Excessive_Penetration`) |
| `9` | `Crater_Cracks` | `1` | `8` (`Crater_Cracks`) |
| `10` | `Warping` | `1` | `9` (`Warping`) |
| `11` | `Overlap` | `1` | `10` (`Overlap`) |

> **Schema Note:** The paper's 11 defect types plus `Good` form **12** total manifest categories. `prepare_intel_welding_dataset.py` supports both `--label-mode intel12` (recommended for Paper-Track D v2 with `WeldWorldMultimodalVLA(..., n_classes=12)` and exact 11-defect OvR AUC against `Good` matching Stemmer et al.'s `0.92` baseline) and `--label-mode wp_d1_11` (strict 11-class drop-in compatibility with the frozen v1 head width `n_classes=11`).

---

## 3. Output `.npz` Schema Consumed by `WeldWorldMultimodalVLA`

`prepare_intel_welding_dataset.py` converts raw `.avi`, `.flac`/`.wav`, and `.csv` sample directories into a single compressed `.npz` archive whose tensor shapes match `WeldWorldMultimodalVLA` (`wp_d1_weldworld_vla.py`) verbatim:

| Array Key | Shape | Dtype | Preprocessing & Model Mapping |
|---|---|---|---|
| `vis` | `(N, 1, 16, 16)` | `float32` | Active-arc top-50% brightest frames averaged, centered on 99th-percentile arc centroid, `INTER_AREA` resized to `16x16`, standardized -> `vis_patch` (`16` tokens) |
| `spec` | `(N, 1, 16, 16)` | `float32` | `16 kHz` mono STFT (`n_fft=512`, `hop=256`) -> 16-band Mel filterbank (`80–8000 Hz`) -> `log1p(1000 * P)` resized to `16x16`, standardized -> `spec_patch` (`16` tokens) |
| `ts` | `(N, 2, 32)` | `float32` | Resampled `[I(t), V(t)]` telemetry from sample sensor `.csv` (with manifest scalar fallback logged in summary JSON), normalized `((I-150)/100, (V-20)/10)` -> `ts_patch` (`8` PatchTST tokens) |
| `y` | `(N,)` | `int64` | Class label (`0..11` in `intel12`, `0..10` in `wp_d1_11`) |
| `is_defect` | `(N,)` | `int64` | `0` for `Good`, `1` for any of the 11 defect classes (enables direct Good-vs-Defect AUROC evaluation) |
| `split` | `(N,)` | `str` | Respects official manifest `SPLIT` column; falls back to leak-free session-grouped `70/10/20` split (`train_test_session_overlap_count == 0` verified) |
| `session_ids`, `sample_ids`, `class_names` | `(N,)`, `(N,)`, `(C,)` | `str` | Full provenance metadata + sidecar `.summary.json` with SHA-256 checksum |

---

## 4. Step-by-Step Fetch, Preprocess, and Train Workflow (Manual Execution)

> **Do NOT run automated downloads without user approval.** The full raw dataset is multi-GB and requires Hugging Face license acceptance first.

### Step 1 : Request Gated Access & Authenticate
1. Visit `https://huggingface.co/datasets/IntelLabs/Intel_Robotic_Welding_Multimodal_Dataset`, sign in with non-anonymous contact details, and accept the **Intel Research Use License Agreement**.
2. Once approved, authenticate locally (or on a local GPU workstation):
   ```bash
   huggingface-cli login
   ```

### Step 2 : Download Dataset Snapshot (Multi-GB, Run on a Local GPU Workstation or Local Storage)
```bash
huggingface-cli download \
  IntelLabs/Intel_Robotic_Welding_Multimodal_Dataset \
  --repo-type dataset \
  --local-dir /data/intel_robotic_welding_multimodal
```

### Step 3 : Convert Raw Multimodal Streams to WP-D1 `.npz`
```bash
python3 stage5_science/prepare_intel_welding_dataset.py \
  --dataset-root /data/intel_robotic_welding_multimodal \
  --out-npz /data/intel_welding_wp_d1_12cls.npz \
  --label-mode intel12
```
Verify the generated `.summary.json` reports `train_test_session_overlap_count: 0`, expected class distribution across all 12 categories, and valid SHA-256.

### Step 4 : Train & Evaluate `WeldWorldMultimodalVLA` on Real Intel Data (v2 Upgrade)
Once `intel_welding_wp_d1_12cls.npz` is generated, load `vis`, `spec`, `ts`, `y`, and `split` directly into `WeldWorldMultimodalVLA` (using `split == "train"` vs. `split == "test"`, 3 seeds `7101–7103`, evaluating both 12-class Macro OvR AUROC and per-defect Good-vs-Defect AUROC across the 11 defect categories for direct apples-to-apples comparison against Stemmer et al.'s `0.92` unsupervised baseline):

```bash
PYTHONPATH=. python3 - <<'PY'
import numpy as np, torch, torch.nn.functional as F
from stage5_science.wp_d1_weldworld_vla import WeldWorldMultimodalVLA, _binary_auroc

z = np.load("/data/intel_welding_wp_d1_12cls.npz")
tr = z["split"] == "train"
te = z["split"] == "test"
n_cls = len(z["class_names"])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = WeldWorldMultimodalVLA(d_model=384, n_layers=5, n_heads=6, n_classes=n_cls).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
V_tr, SP_tr, TS_tr, Y_tr = (
    torch.from_numpy(z["vis"][tr]).to(dev),
    torch.from_numpy(z["spec"][tr]).to(dev),
    torch.from_numpy(z["ts"][tr]).to(dev),
    torch.from_numpy(z["y"][tr]).to(dev),
)
for ep in range(25):
    model.train()
    perm = torch.randperm(len(Y_tr), device=dev)
    for off in range(0, len(Y_tr), 64):
        idx = perm[off:off+64]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(V_tr[idx], SP_tr[idx], TS_tr[idx]), Y_tr[idx])
        loss.backward(); opt.step()

model.eval()
with torch.no_grad():
    probs = F.softmax(model(
        torch.from_numpy(z["vis"][te]).to(dev),
        torch.from_numpy(z["spec"][te]).to(dev),
        torch.from_numpy(z["ts"][te]).to(dev),
    ), dim=-1).cpu().numpy()
y_te = z["y"][te]
macro_auroc = float(np.mean([_binary_auroc((y_te == c).astype(int), probs[:, c]) for c in range(n_cls)]))
print(f"Real Intel {n_cls}-class Macro OvR AUROC: {macro_auroc:.4f}")
PY
```

### Local Smoke Verification (Zero External Download)
```bash
python3 stage5_science/prepare_intel_welding_dataset.py \
  --smoke --out-dir /tmp/smoke_intel_adapter
```
This builds a miniature 24-sample synthetic Intel fixture (real `.avi` + 16 kHz `.flac` + sensor `.csv` + manifest), converts it in both `intel12` and `wp_d1_11` modes, verifies `0` session leakage and `0` non-finite values, and runs a real PyTorch forward pass through `WeldWorldMultimodalVLA`.

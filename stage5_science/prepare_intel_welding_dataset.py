"""Intel Robotic Welding Multimodal Dataset (arXiv:2409.02290) Preprocessor & WP-D1 Adapter.

Converts the official Hugging Face dataset
`IntelLabs/Intel_Robotic_Welding_Multimodal_Dataset` (Stemmer et al., 2024, arXiv:2409.02290;
236 welding sessions, >4,000 samples, 12 manifest categories = Good + 11 defect types;
.avi 30 FPS welding video + 16 kHz 1-ch .flac audio + time-series sensor .csv)
into the exact `.npz` tensor schema consumed by `WeldWorldMultimodalVLA` in
`wp_d1_weldworld_vla.py`:

  - `vis`:       (N, 1, 16, 16) float32  — normalized coaxial arc ROI frame descriptor
  - `spec`:      (N, 1, 16, 16) float32  — normalized 16-Mel x 16-frame log acoustic spectrogram
  - `ts`:        (N, 2, 32)     float32  — normalized [I(t), V(t)] electrical telemetry (PatchTST)
  - `y`:         (N,)           int64    — class index (12-class `intel12` or 11-class `wp_d1_11`)
  - `is_defect`: (N,)           int64    — binary anomaly flag (0=Good, 1=Defect)
  - `split`:     (N,)           str      — session-grouped train/val/test split (zero session leakage)
  - `session_ids`, `sample_ids`, `class_names`

Uses only NumPy, SciPy, stdlib `csv`/`wave`/`subprocess`, OpenCV (`cv2`), and optional `ffmpeg`
for lossless `.flac` decoding (zero `pandas` or `librosa` dependency).

Usage:
  # Local smoke test (creates a synthetic Intel-format fixture, converts it, and verifies
  # drop-in forward-pass compatibility with `WeldWorldMultimodalVLA` from `wp_d1_weldworld_vla.py`):
  python3 prepare_intel_welding_dataset.py --smoke --out-dir /tmp/smoke_intel_adapter

  # Real dataset conversion (after requesting access on Hugging Face and downloading locally):
  python3 prepare_intel_welding_dataset.py \
      --dataset-root /path/to/Intel_Robotic_Welding_Multimodal_Dataset \
      --out-npz /path/to/intel_welding_wp_d1.npz \
      --label-mode intel12
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import signal


# Official 12 manifest CATEGORY values from Hugging Face dataset card
# (`IntelLabs/Intel_Robotic_Welding_Multimodal_Dataset`, arXiv:2409.02290):
# 1 nominal class (`Good`) + 11 defect categories.
INTEL_12_CLASSES: tuple[str, ...] = (
    "Good",
    "Excessive_Convexity",
    "Undercut",
    "Lack_of_Fusion",
    "Porosity",
    "Spatter",
    "Burnthrough",
    "Porosity_w_Excessive_Penetration",
    "Excessive_Penetration",
    "Crater_Cracks",
    "Warping",
    "Overlap",
)

# Compatibility 11-class view matching `WeldWorldMultimodalVLA(n_classes=11)` drop-in
# without changing model head width: merges compound `Porosity_w_Excessive_Penetration`
# into `Porosity` (recorded explicitly in output metadata).
WP_D1_11_COMPAT_CLASSES: tuple[str, ...] = (
    "Good",
    "Excessive_Convexity",
    "Undercut",
    "Lack_of_Fusion",
    "Porosity",
    "Spatter",
    "Burnthrough",
    "Excessive_Penetration",
    "Crater_Cracks",
    "Warping",
    "Overlap",
)

# Canonical string normalization for raw manifest CATEGORY labels
_CATEGORY_ALIASES: dict[str, str] = {
    "good": "Good",
    "normal": "Good",
    "nominal": "Good",
    "excessive_convexity": "Excessive_Convexity",
    "excessive convexity": "Excessive_Convexity",
    "undercut": "Undercut",
    "lack_of_fusion": "Lack_of_Fusion",
    "lack of fusion": "Lack_of_Fusion",
    "porosity": "Porosity",
    "spatter": "Spatter",
    "burnthrough": "Burnthrough",
    "burn_through": "Burnthrough",
    "burn through": "Burnthrough",
    "porosity_w_excessive_penetration": "Porosity_w_Excessive_Penetration",
    "porosity w/ep": "Porosity_w_Excessive_Penetration",
    "porosity_w_ep": "Porosity_w_Excessive_Penetration",
    "excessive_penetration": "Excessive_Penetration",
    "excessive penetration": "Excessive_Penetration",
    "crater_cracks": "Crater_Cracks",
    "crater cracks": "Crater_Cracks",
    "crater_crack": "Crater_Cracks",
    "warping": "Warping",
    "overlap": "Overlap",
}

_CURRENT_COL_KEYS = ("current_a", "current", "weld_current", "arc_current", "i_a", "i")
_VOLTAGE_COL_KEYS = ("voltage_v", "voltage", "weld_voltage", "arc_voltage", "u_v", "v_v", "v", "u")


def canonicalize_category(raw: str) -> str:
    """Normalize raw manifest CATEGORY strings (handling spaces/underscores/case)."""
    cleaned = " ".join(raw.strip().split())
    low = cleaned.lower()
    if low in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[low]
    underscored = low.replace(" ", "_").replace("/", "_")
    if underscored in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[underscored]
    raise ValueError(f"Unrecognized Intel welding category: {raw!r}")


def map_category_to_id(canonical_cat: str, label_mode: str) -> int:
    """Map canonical Intel category name to integer class ID for chosen label mode."""
    if label_mode == "intel12":
        return INTEL_12_CLASSES.index(canonical_cat)
    if label_mode == "wp_d1_11":
        if canonical_cat == "Porosity_w_Excessive_Penetration":
            canonical_cat = "Porosity"
        return WP_D1_11_COMPAT_CLASSES.index(canonical_cat)
    raise ValueError(f"Unsupported label_mode={label_mode!r}; expected 'intel12' or 'wp_d1_11'.")


def _standardize_2d(arr: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-std normalization with safe floor for constant arrays."""
    a = np.asarray(arr, dtype=np.float32)
    mu = float(np.mean(a))
    sd = float(np.std(a))
    if sd < 1e-6:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - mu) / sd).astype(np.float32)


def extract_video_feature_16x16(video_path: Path, max_frames: int = 48) -> np.ndarray:
    """Extract a (16, 16) float32 arc-centered grayscale descriptor from an `.avi` video.

    Samples up to `max_frames` frames across the active arc window, centers a square crop
    around the peak-intensity weld-pool centroid, averages the active arc morphology, and
    resizes with area interpolation to `16x16` matching `WeldWorldMultimodalVLA.vis_patch`.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[np.ndarray] = []
    if total > 0 and total > max_frames:
        indices = np.linspace(0, total - 1, max_frames, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                frames.append(gray.astype(np.float32))
    else:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            frames.append(gray.astype(np.float32))
    cap.release()
    if not frames:
        raise RuntimeError(f"Video contained zero readable frames: {video_path}")

    stack = np.stack(frames, axis=0)  # (T, H, W)
    # Prefer top-50% brightest frames (active arc) to avoid pre/post-arc dark tails
    frame_energy = stack.mean(axis=(1, 2))
    thr = float(np.median(frame_energy))
    active = stack[frame_energy >= thr]
    mean_img = active.mean(axis=0) if len(active) > 0 else stack.mean(axis=0)

    h, w = mean_img.shape
    # Center square ROI around brightest 99th-percentile arc region
    p99 = float(np.percentile(mean_img, 99.0))
    hot_y, hot_x = np.where(mean_img >= p99)
    cy = int(np.mean(hot_y)) if len(hot_y) > 0 else h // 2
    cx = int(np.mean(hot_x)) if len(hot_x) > 0 else w // 2
    half = max(8, min(h, w) // 2)
    y0 = max(0, min(h - 2 * half, cy - half)) if 2 * half <= h else 0
    x0 = max(0, min(w - 2 * half, cx - half)) if 2 * half <= w else 0
    y1 = min(h, y0 + 2 * half)
    x1 = min(w, x0 + 2 * half)
    roi = mean_img[y0:y1, x0:x1]
    resized = cv2.resize(roi, (16, 16), interpolation=cv2.INTER_AREA)
    return _standardize_2d(resized)


def _read_audio_mono_16k(audio_path: Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load mono float32 audio from `.wav` (stdlib) or `.flac` (soundfile or ffmpeg CLI)."""
    suffix = audio_path.suffix.lower()
    if suffix == ".wav":
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            y = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise RuntimeError(f"Unsupported WAV sample width {sw} in {audio_path}")
        if n_ch > 1:
            y = y.reshape(-1, n_ch).mean(axis=1)
        if sr != target_sr and len(y) > 0:
            n_out = max(1, int(round(len(y) * target_sr / sr)))
            y = signal.resample(y, n_out).astype(np.float32)
            sr = target_sr
        return y, sr

    # Try optional soundfile first if installed
    try:
        import soundfile as sf  # type: ignore

        y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != target_sr and len(y) > 0:
            n_out = max(1, int(round(len(y) * target_sr / sr)))
            y = signal.resample(y, n_out).astype(np.float32)
            sr = target_sr
        return y.astype(np.float32), sr
    except ImportError:
        pass

    # Fallback to ffmpeg CLI (standard for lossless .flac on macOS & Linux)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            f"Cannot decode {audio_path.name}: neither `soundfile` nor `ffmpeg` is available."
        )
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed decoding {audio_path}: {proc.stderr.decode('utf-8', 'ignore')}")
    y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return y, target_sr


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(n_fft: int, sr: int, n_mels: int = 16, fmin: float = 80.0, fmax: float | None = None) -> np.ndarray:
    """Pure-NumPy triangular Mel filterbank `(n_mels, n_fft // 2 + 1)`."""
    if fmax is None:
        fmax = sr / 2.0
    mels = np.linspace(_hz_to_mel(np.array([fmin]))[0], _hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        f_l = max(0, min(n_freqs - 1, f_l))
        f_c = max(f_l + 1, min(n_freqs - 1, f_c))
        f_r = max(f_c + 1, min(n_freqs, f_r))
        for k in range(f_l, f_c):
            fb[m - 1, k] = (k - f_l) / max(1, f_c - f_l)
        for k in range(f_c, f_r):
            fb[m - 1, k] = (f_r - k) / max(1, f_r - f_c)
    return fb


def extract_audio_mel_16x16(audio_path: Path, target_sr: int = 16000) -> np.ndarray:
    """Compute a normalized `(16, 16)` log-Mel spectrogram matching `WeldWorldMultimodalVLA.spec_patch`."""
    y, sr = _read_audio_mono_16k(audio_path, target_sr=target_sr)
    if len(y) < 256:
        y = np.pad(y, (0, max(0, 512 - len(y))))
    n_fft = 512
    hop = 256
    _, _, Zxx = signal.stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    power = (np.abs(Zxx) ** 2).astype(np.float32)  # (F, T)
    fb = _build_mel_filterbank(n_fft=n_fft, sr=sr, n_mels=16, fmin=80.0, fmax=sr / 2.0)
    mel_spec = np.matmul(fb, power)  # (16, T)
    log_mel = np.log1p(np.maximum(mel_spec, 0.0) * 1e3).astype(np.float32)
    resized = cv2.resize(log_mel, (16, 16), interpolation=cv2.INTER_AREA)
    return _standardize_2d(resized)


def _resample_1d(arr: np.ndarray, target_len: int = 32) -> np.ndarray:
    """Linearly resample a 1D signal to `target_len` points."""
    a = np.asarray(arr, dtype=np.float32)
    if len(a) == 0:
        return np.zeros(target_len, dtype=np.float32)
    if len(a) == 1:
        return np.full(target_len, float(a[0]), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, len(a), dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    return np.interp(x_new, x_old, a).astype(np.float32)


def _find_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    norm_map = {name.strip().lower().replace(" ", "_"): name for name in fieldnames}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    # Substring fallback (e.g. "welding_current_amp")
    for k_norm, orig in norm_map.items():
        for cand in candidates:
            if len(cand) >= 4 and cand in k_norm:
                return orig
    return None


def extract_sensor_ts_2x32(
    sensor_csv: Path | None,
    fallback_current_a: float | None = None,
    fallback_voltage_v: float | None = None,
) -> tuple[np.ndarray, bool]:
    """Extract normalized `(2, 32)` `[I(t), V(t)]` electrical tensor for `PatchTST`.

    Returns `(ts_2x32, used_fallback_scalars)`.
    """
    curr_vals: list[float] = []
    volt_vals: list[float] = []
    if sensor_csv is not None and sensor_csv.is_file():
        with sensor_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                c_col = _find_column(list(reader.fieldnames), _CURRENT_COL_KEYS)
                v_col = _find_column(list(reader.fieldnames), _VOLTAGE_COL_KEYS)
                for row in reader:
                    if c_col and row.get(c_col) not in (None, ""):
                        try:
                            curr_vals.append(float(row[c_col]))
                        except ValueError:
                            pass
                    if v_col and row.get(v_col) not in (None, ""):
                        try:
                            volt_vals.append(float(row[v_col]))
                        except ValueError:
                            pass

    used_fallback = False
    if curr_vals:
        i_seq = _resample_1d(np.array(curr_vals, dtype=np.float32), 32)
    else:
        used_fallback = True
        i_seq = np.full(32, float(fallback_current_a or 0.0), dtype=np.float32)

    if volt_vals:
        v_seq = _resample_1d(np.array(volt_vals, dtype=np.float32), 32)
    else:
        used_fallback = True
        v_seq = np.full(32, float(fallback_voltage_v or 0.0), dtype=np.float32)

    # Physically scaled normalization matching typical GMAW operating envelope (0..300 A, 0..35 V)
    # combined with fluctuation preservation (unlike per-channel z-score, preserves mean DC shift!).
    i_norm = (i_seq - 150.0) / 100.0
    v_norm = (v_seq - 20.0) / 10.0
    ts = np.stack([i_norm, v_norm], axis=0).astype(np.float32)
    return ts, used_fallback


def _locate_sample_files(sample_dir: Path) -> tuple[Path | None, Path | None, Path | None]:
    """Find the `.avi` video, `.flac`/`.wav` audio, and sensor `.csv` inside a sample folder."""
    vids = sorted(p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() in (".avi", ".mp4", ".mkv"))
    auds = sorted(p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() in (".flac", ".wav"))
    csvs = sorted(
        p for p in sample_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".csv" and "manifest" not in p.name.lower()
    )
    return (vids[0] if vids else None), (auds[0] if auds else None), (csvs[0] if csvs else None)


def _discover_manifest(dataset_root: Path, manifest_path: Path | None) -> Path:
    if manifest_path is not None:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Specified manifest not found: {manifest_path}")
        return manifest_path
    for cand in ("manifest.csv", "metadata.csv", "dataset_manifest.csv", "labels.csv"):
        p = dataset_root / cand
        if p.is_file():
            return p
    csvs = sorted(dataset_root.glob("*.csv"))
    if len(csvs) == 1:
        return csvs[0]
    raise FileNotFoundError(
        f"No manifest CSV found under {dataset_root}. Pass --manifest explicitly."
    )


def _parse_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    try:
        return float(val.strip())
    except ValueError:
        return None


def _assign_session_splits(session_ids: list[str], raw_splits: list[str], seed: int = 7100) -> list[str]:
    """Respect manifest SPLIT if populated; otherwise build leak-free session-grouped 80/10/10 split."""
    valid_raw = {"train", "val", "valid", "validation", "test"}
    cleaned = [s.strip().lower() for s in raw_splits]
    if all(s in valid_raw for s in cleaned) and any(s == "test" for s in cleaned):
        norm = {"valid": "val", "validation": "val"}
        return [norm.get(s, s) for s in cleaned]

    uniq = sorted(set(session_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n = len(uniq)
    n_test = max(1, int(round(0.20 * n))) if n >= 2 else 0
    n_val = max(1, int(round(0.10 * n))) if n >= 3 else 0
    test_set = {uniq[i] for i in perm[:n_test]}
    val_set = {uniq[i] for i in perm[n_test : n_test + n_val]}
    out = []
    for sid in session_ids:
        if sid in test_set:
            out.append("test")
        elif sid in val_set:
            out.append("val")
        else:
            out.append("train")
    return out


def convert_intel_dataset(
    dataset_root: Path,
    out_npz: Path,
    manifest_path: Path | None = None,
    label_mode: str = "intel12",
    max_samples: int | None = None,
    seed: int = 7100,
) -> dict[str, Any]:
    """Convert an Intel Robotic Welding Multimodal Dataset directory into WP-D1 `.npz` format."""
    manifest = _discover_manifest(dataset_root, manifest_path)
    class_names = INTEL_12_CLASSES if label_mode == "intel12" else WP_D1_11_COMPAT_CLASSES

    vis_list: list[np.ndarray] = []
    spec_list: list[np.ndarray] = []
    ts_list: list[np.ndarray] = []
    y_list: list[int] = []
    defect_list: list[int] = []
    session_list: list[str] = []
    sample_list: list[str] = []
    raw_split_list: list[str] = []

    skipped_missing_media = 0
    ts_fallback_count = 0

    with manifest.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty manifest header in {manifest}")

        for row_idx, row in enumerate(reader):
            if max_samples is not None and len(y_list) >= max_samples:
                break
            raw_cat = (row.get("CATEGORY") or row.get("category") or "").strip()
            if not raw_cat:
                continue
            canon_cat = canonicalize_category(raw_cat)
            label_id = map_category_to_id(canon_cat, label_mode=label_mode)
            is_defect = 0 if canon_cat == "Good" else 1

            dir_str = (row.get("DIRECTORY") or row.get("directory") or "").strip()
            subdirs_str = (row.get("SUBDIRS") or row.get("subdirs") or "").strip()
            split_str = (row.get("SPLIT") or row.get("split") or "").strip()
            fallback_i = _parse_float(row.get("CURRENT_A") or row.get("current_a"))
            fallback_v = _parse_float(row.get("VOLTAGE_V") or row.get("voltage_v"))

            session_dir = dataset_root / dir_str if dir_str else dataset_root
            if not session_dir.is_dir():
                skipped_missing_media += 1
                continue

            # Resolve individual sample directories listed in SUBDIRS or directly inside session_dir
            sample_dirs: list[Path] = []
            if subdirs_str:
                for token in subdirs_str.replace(";", ",").split(","):
                    t = token.strip()
                    if not t:
                        continue
                    cand = session_dir / t
                    if cand.is_dir():
                        sample_dirs.append(cand)
            else:
                # Either session_dir itself contains media, or its immediate child folders are samples
                v0, a0, _ = _locate_sample_files(session_dir)
                if v0 is not None or a0 is not None:
                    sample_dirs.append(session_dir)
                else:
                    sample_dirs.extend(sorted(p for p in session_dir.iterdir() if p.is_dir()))

            for sdir in sample_dirs:
                if max_samples is not None and len(y_list) >= max_samples:
                    break
                vid_p, aud_p, csv_p = _locate_sample_files(sdir)
                if vid_p is None or aud_p is None:
                    skipped_missing_media += 1
                    continue
                vis_feat = extract_video_feature_16x16(vid_p)
                spec_feat = extract_audio_mel_16x16(aud_p)
                ts_feat, used_fb = extract_sensor_ts_2x32(csv_p, fallback_i, fallback_v)
                if used_fb:
                    ts_fallback_count += 1

                vis_list.append(vis_feat[None, :, :])   # (1, 16, 16)
                spec_list.append(spec_feat[None, :, :]) # (1, 16, 16)
                ts_list.append(ts_feat)                 # (2, 32)
                y_list.append(label_id)
                defect_list.append(is_defect)
                session_list.append(dir_str or sdir.parent.name or f"row_{row_idx}")
                sample_list.append(f"{dir_str}/{sdir.name}" if dir_str else sdir.name)
                raw_split_list.append(split_str)

    if not y_list:
        raise RuntimeError(f"Zero valid multimodal samples extracted from {dataset_root} (manifest: {manifest}).")

    vis_arr = np.stack(vis_list, axis=0).astype(np.float32)
    spec_arr = np.stack(spec_list, axis=0).astype(np.float32)
    ts_arr = np.stack(ts_list, axis=0).astype(np.float32)
    y_arr = np.array(y_list, dtype=np.int64)
    is_def_arr = np.array(defect_list, dtype=np.int64)
    splits_arr = np.array(_assign_session_splits(session_list, raw_split_list, seed=seed))
    sessions_arr = np.array(session_list)
    samples_arr = np.array(sample_list)
    classes_arr = np.array(class_names)

    # Strict finite-value and session-isolation invariants
    for name, arr in (("vis", vis_arr), ("spec", spec_arr), ("ts", ts_arr)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in output tensor `{name}`.")
    tr_sess = set(sessions_arr[splits_arr == "train"])
    te_sess = set(sessions_arr[splits_arr == "test"])
    session_overlap = sorted(tr_sess.intersection(te_sess))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        vis=vis_arr,
        spec=spec_arr,
        ts=ts_arr,
        y=y_arr,
        is_defect=is_def_arr,
        split=splits_arr,
        session_ids=sessions_arr,
        sample_ids=samples_arr,
        class_names=classes_arr,
    )

    sha256 = hashlib.sha256(out_npz.read_bytes()).hexdigest()
    class_counts = {class_names[c]: int(np.sum(y_arr == c)) for c in range(len(class_names))}
    split_counts = {sp: int(np.sum(splits_arr == sp)) for sp in ("train", "val", "test")}

    summary = {
        "source_dataset": "IntelLabs/Intel_Robotic_Welding_Multimodal_Dataset",
        "source_paper": "arXiv:2409.02290",
        "label_mode": label_mode,
        "n_classes": len(class_names),
        "class_names": list(class_names),
        "n_samples": int(len(y_arr)),
        "shapes": {
            "vis": list(vis_arr.shape),
            "spec": list(spec_arr.shape),
            "ts": list(ts_arr.shape),
            "y": list(y_arr.shape),
        },
        "class_counts": class_counts,
        "split_counts": split_counts,
        "train_test_session_overlap_count": len(session_overlap),
        "skipped_missing_media": skipped_missing_media,
        "ts_scalar_fallback_count": ts_fallback_count,
        "out_npz": str(out_npz),
        "out_npz_sha256": sha256,
    }
    summary_path = out_npz.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Self-Contained Local Smoke Test (Synthetic Intel-Format Directory Fixture)
# ---------------------------------------------------------------------------
def _create_synthetic_intel_fixture(fixture_root: Path, seed: int = 7109) -> Path:
    """Create a realistic miniature Intel-schema directory tree (.avi + .flac/.wav + .csv + manifest.csv)."""
    rng = np.random.default_rng(seed)
    fixture_root.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")

    manifest_path = fixture_root / "manifest.csv"
    fieldnames = [
        "CATEGORY",
        "WELD_TYPE",
        "THICKNESS_MM",
        "STEEL_TYPE",
        "SAMPLES",
        "CURRENT_A",
        "VOLTAGE_V",
        "GAS_BAR",
        "ROBOT_SPEED_CPM",
        "DIRECTORY",
        "SUBDIRS",
        "SPLIT",
    ]

    rows: list[dict[str, Any]] = []
    # Two sessions per category (24 samples total): session 0 -> train, session 1 -> test
    for c_idx, cat in enumerate(INTEL_12_CLASSES):
        for s_rep, split_name in ((0, "train"), (1, "test")):
            sess_name = f"session_{c_idx:02d}_{s_rep}"
            sample_name = f"sample_{c_idx:02d}_{s_rep:02d}"
            sdir = fixture_root / sess_name / sample_name
            sdir.mkdir(parents=True, exist_ok=True)

            # 1) Synthetic 30 FPS .avi video (12 frames, 64x64 BGR) with class-specific arc blob
            vid_path = sdir / f"{sample_name}.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 30.0, (64, 64))
            yy, xx = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing="ij")
            for f_i in range(12):
                cx = 0.08 * math.sin(0.5 * f_i + c_idx)
                cy = 0.05 * math.cos(0.4 * f_i + c_idx)
                rad = 0.25 + 0.015 * c_idx
                blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (rad ** 2)))
                img_u8 = np.clip((blob * 220.0 + rng.normal(0, 8.0, size=(64, 64))), 0, 255).astype(np.uint8)
                bgr = np.stack([img_u8, img_u8, img_u8], axis=-1)
                writer.write(bgr)
            writer.release()

            # 2) Synthetic 16 kHz mono audio (.flac via ffmpeg if available, else .wav)
            sr = 16000
            t = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
            f0 = 320.0 + 180.0 * c_idx
            wav_sig = 0.45 * np.sin(2.0 * math.pi * f0 * t) + 0.08 * rng.normal(0.0, 1.0, size=t.shape)
            pcm16 = np.clip(wav_sig * 32767.0, -32768, 32767).astype(np.int16)
            wav_path = sdir / f"{sample_name}.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())
            if ffmpeg_bin is not None:
                flac_path = sdir / f"{sample_name}.flac"
                proc = subprocess.run(
                    [ffmpeg_bin, "-nostdin", "-v", "error", "-y", "-i", str(wav_path), str(flac_path)],
                    capture_output=True,
                    check=False,
                )
                if proc.returncode == 0 and flac_path.is_file():
                    wav_path.unlink()

            # 3) Synthetic time-series sensor .csv (Current & Voltage telemetry)
            sensor_path = sdir / f"{sample_name}_sensor.csv"
            base_i = 175.0 + 6.0 * c_idx
            base_v = 21.0 + 0.4 * c_idx
            with sensor_path.open("w", encoding="utf-8", newline="") as sf:
                sw = csv.writer(sf)
                sw.writerow(["timestamp_s", "CURRENT_A", "VOLTAGE_V", "GAS_BAR"])
                for k in range(64):
                    tk = k / 64.0
                    i_k = base_i + 12.0 * math.sin(2.0 * math.pi * (2.0 + 0.3 * c_idx) * tk) + float(rng.normal(0, 1.5))
                    v_k = base_v + 1.2 * math.cos(2.0 * math.pi * (2.0 + 0.3 * c_idx) * tk) + float(rng.normal(0, 0.2))
                    sw.writerow([f"{tk:.4f}", f"{i_k:.2f}", f"{v_k:.2f}", "1.50"])

            # Include realistic space variant in manifest for `Excessive Penetration`
            cat_manifest = "Excessive Penetration" if cat == "Excessive_Penetration" else cat
            rows.append(
                {
                    "CATEGORY": cat_manifest,
                    "WELD_TYPE": "fillet",
                    "THICKNESS_MM": "3.0",
                    "STEEL_TYPE": "mild_steel",
                    "SAMPLES": "1",
                    "CURRENT_A": f"{base_i:.1f}",
                    "VOLTAGE_V": f"{base_v:.1f}",
                    "GAS_BAR": "1.5",
                    "ROBOT_SPEED_CPM": "45.0",
                    "DIRECTORY": sess_name,
                    "SUBDIRS": sample_name,
                    "SPLIT": split_name,
                }
            )

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return manifest_path


def run_smoke_test(out_dir: Path) -> dict[str, Any]:
    """Run full synthetic Intel fixture conversion and verify WeldWorldMultimodalVLA compatibility."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="intel_fixture_") as tmp:
        fixture_root = Path(tmp) / "intel_mock"
        _create_synthetic_intel_fixture(fixture_root)

        npz_12 = out_dir / "intel_smoke_12cls.npz"
        sum_12 = convert_intel_dataset(fixture_root, npz_12, label_mode="intel12")

        npz_11 = out_dir / "intel_smoke_11cls_wpd1.npz"
        sum_11 = convert_intel_dataset(fixture_root, npz_11, label_mode="wp_d1_11")

    # Verify exact drop-in forward pass with WeldWorldMultimodalVLA (read-only import!)
    import torch

    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    from wp_d1_weldworld_vla import WeldWorldMultimodalVLA

    z11 = np.load(npz_11, allow_pickle=False)
    vla11 = WeldWorldMultimodalVLA(d_model=64, n_layers=2, n_heads=4, n_classes=11).eval()
    with torch.no_grad():
        logits11 = vla11(
            torch.from_numpy(z11["vis"]),
            torch.from_numpy(z11["spec"]),
            torch.from_numpy(z11["ts"]),
        )
    assert logits11.shape == (24, 11), f"Unexpected 11-class logits shape: {logits11.shape}"
    assert torch.isfinite(logits11).all(), "Non-finite logits in 11-class compatibility pass"

    z12 = np.load(npz_12, allow_pickle=False)
    vla12 = WeldWorldMultimodalVLA(d_model=64, n_layers=2, n_heads=4, n_classes=12).eval()
    with torch.no_grad():
        logits12 = vla12(
            torch.from_numpy(z12["vis"]),
            torch.from_numpy(z12["spec"]),
            torch.from_numpy(z12["ts"]),
        )
    assert logits12.shape == (24, 12), f"Unexpected 12-class logits shape: {logits12.shape}"
    assert sum_12["train_test_session_overlap_count"] == 0, "Session leakage detected!"
    assert sum_11["train_test_session_overlap_count"] == 0, "Session leakage detected!"

    res = {
        "smoke_status": "PASS",
        "intel12": sum_12,
        "wp_d1_11": sum_11,
        "vla_forward_shapes": {
            "intel12_logits": list(logits12.shape),
            "wp_d1_11_logits": list(logits11.shape),
        },
    }
    print("SMOKE_OK prepare_intel_welding_dataset:", json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Intel Robotic Welding Multimodal Dataset (arXiv:2409.02290) to WP-D1 .npz schema."
    )
    parser.add_argument("--dataset-root", type=Path, default=None, help="Root folder of downloaded Intel dataset.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional explicit manifest CSV path.")
    parser.add_argument("--out-npz", type=Path, default=Path("intel_welding_wp_d1.npz"), help="Output .npz path.")
    parser.add_argument(
        "--label-mode",
        type=str,
        choices=("intel12", "wp_d1_11"),
        default="intel12",
        help="`intel12` preserves all 12 official categories; `wp_d1_11` merges compound porosity for 11-class drop-in.",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for quick subset conversion.")
    parser.add_argument("--seed", type=int, default=7100, help="RNG seed for fallback session-grouped split.")
    parser.add_argument("--smoke", action="store_true", help="Run local self-contained smoke test on synthetic fixture.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/smoke_intel_adapter"),
        help="Output directory for --smoke artifacts.",
    )
    args = parser.parse_args()

    if args.smoke:
        run_smoke_test(args.out_dir)
        return

    if args.dataset_root is None:
        parser.error("--dataset-root is required unless --smoke is set.")

    summary = convert_intel_dataset(
        dataset_root=args.dataset_root,
        out_npz=args.out_npz,
        manifest_path=args.manifest,
        label_mode=args.label_mode,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

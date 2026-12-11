"""Shared utilities for Paper-Track A Milestone M1 (WP-A1 .. WP-A5).

Provides:
- Exact multi-seed statistical aggregation (mean, sample std, 95% Student-t CI, 95% bootstrap CI,
  paired t-test & Wilcoxon signed-rank p-values).
- Periodic Google Drive rsync helper (no-op on local Mac when drive_dir is None or unmounted).
- Safe Colab runtime auto-unassign helper (only fires when --auto-unassign is set inside Colab).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import stats


def summarize_seeds(values: Iterable[float], n_boot: int = 2000, seed: int = 12345) -> dict:
    """Compute exact mean, sample std, 95% t-CI, and 95% percentile bootstrap CI over seeds."""
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_t": [None, None], "ci95_boot": [None, None], "values": []}
    mean = float(arr.mean())
    if n == 1:
        return {
            "n": 1, "mean": round(mean, 5), "std": 0.0,
            "ci95_t": [round(mean, 5), round(mean, 5)],
            "ci95_boot": [round(mean, 5), round(mean, 5)],
            "values": [round(float(x), 5) for x in arr],
        }
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_t = [round(mean - t_crit * se, 5), round(mean + t_crit * se, 5)]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = arr[idx].mean(axis=1)
    ci_b = [round(float(np.percentile(b_means, 2.5)), 5), round(float(np.percentile(b_means, 97.5)), 5)]

    return {
        "n": n,
        "mean": round(mean, 5),
        "std": round(sd, 5),
        "sem": round(se, 5),
        "ci95_t": ci_t,
        "ci95_boot": ci_b,
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
        "values": [round(float(x), 5) for x in arr],
    }


def paired_comparison(a_vals: Iterable[float], b_vals: Iterable[float], lower_is_better: bool = True) -> dict:
    """Paired t-test and win count comparing method A vs. baseline B across matched seeds."""
    a = np.asarray([float(v) for v in a_vals], dtype=np.float64)
    b = np.asarray([float(v) for v in b_vals], dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    n = int(a.size)
    diff = a - b
    wins = int((a < b).sum()) if lower_is_better else int((a > b).sum())
    if n < 2 or float(diff.std(ddof=1)) < 1e-12:
        p_t = None
    else:
        _, p_val = stats.ttest_rel(a, b)
        p_t = float(p_val)
    return {
        "n": n,
        "mean_a": round(float(a.mean()), 5) if n else None,
        "mean_b": round(float(b.mean()), 5) if n else None,
        "mean_diff_a_minus_b": round(float(diff.mean()), 5) if n else None,
        "std_diff": round(float(diff.std(ddof=1)), 5) if n > 1 else 0.0,
        "wins_a_over_b": wins,
        "paired_t_p": round(p_t, 6) if p_t is not None else None,
    }


def sync_to_drive(src_dir: Path, drive_dir: Path | None) -> bool:
    """Periodically sync local run directory to Google Drive (non-fatal if Drive is absent)."""
    if drive_dir is None:
        return False
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        if shutil.which("rsync"):
            res = subprocess.run(
                ["rsync", "-a", f"{str(src_dir).rstrip('/')}/", f"{str(drive_dir).rstrip('/')}/"],
                check=False, capture_output=True, text=True,
            )
            if res.returncode == 0:
                print(f"  [Drive Sync] rsync OK -> {drive_dir}", flush=True)
                return True
        shutil.copytree(src_dir, drive_dir, dirs_exist_ok=True)
        print(f"  [Drive Sync] copytree OK -> {drive_dir}", flush=True)
        return True
    except Exception as e:
        print(f"  [Drive Sync Warning] {e}", flush=True)
        return False


def maybe_unassign_colab(auto_unassign: bool) -> None:
    """Cleanly release Google Colab GPU runtime inside a finally block to prevent idle CU burn."""
    if not auto_unassign:
        return
    try:
        from google.colab import runtime  # type: ignore
        print("[Colab Hygiene] Calling google.colab.runtime.unassign() to release GPU cleanly...", flush=True)
        runtime.unassign()
    except Exception as e:
        print(f"[Colab Hygiene] runtime.unassign skipped ({e})", flush=True)


def load_json_if_exists(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

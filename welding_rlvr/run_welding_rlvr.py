"""End-to-end PocketRL Welding RLVR runner for Google Colab (A100/G4/H100).

Runs:
1. Baseline evaluation of Qwen/Qwen2.5-7B-Instruct on 90 held-out GMAW tasks (3 categories x 30, 4 samples)
2. 30 ActGRA RLVR updates with Christoph's GA-BP + EN 1011-1 physics reward (+ Peak VRAM monitoring)
3. Post-training evaluation on the identical 90 held-out tasks
4. Detailed Before vs. After summary (Shaped Reward, Strict Engineering Pass Rate, mean B/H/Q error) + 2x2 plot
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/content/welding_rlvr")
from welding_rewards import score_single

WORK_DIR = Path("/content/welding_rlvr")
RECIPE = WORK_DIR / "welding-7b.yaml"
EVAL_DATA = WORK_DIR / "welding_eval.jsonl"
RUN_DIR = Path("/content/runs/welding-7b-actgra")
BASE_EVAL_OUT = Path("/content/runs/welding_base_eval.jsonl")
TRAINED_EVAL_OUT = Path("/content/runs/welding_trained_eval.jsonl")
DRIVE_BACKUP = Path("/content/drive/MyDrive/pocketrl_runs/welding-7b-actgra")


def run_streamed(cmd, poll_vram=False):
    peak_mib = {"value": 0.0}
    stop_event = threading.Event()

    def poll():
        while not stop_event.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip().splitlines()[0]
                peak_mib["value"] = max(peak_mib["value"], float(out))
            except Exception:
                pass
            stop_event.wait(0.5)

    t = None
    if poll_vram:
        t = threading.Thread(target=poll, daemon=True)
        t.start()

    print(">>> Running:", " ".join(str(x) for x in cmd), flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [str(x) for x in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    finally:
        if t is not None:
            stop_event.set()
            t.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {cmd}")
    return peak_mib["value"] / 1024.0, elapsed


def analyze_eval(eval_jsonl: Path, ref_rows: list[dict]) -> dict:
    records = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_ds = defaultdict(list)
    for rec in records:
        ref = ref_rows[rec["row"]]
        rew, strict_pass, diag = score_single(
            rec["completion"],
            ref["target_width_mm"],
            ref["target_height_mm"],
            ref["tol_width_mm"],
            ref["tol_height_mm"],
            ref["q_min_kj_mm"],
            ref["q_max_kj_mm"],
            ref["min_speed_cm_min"],
        )
        by_ds[rec["dataset"]].append({
            "reward": rew,
            "strict_pass": 1.0 if strict_pass else 0.0,
            "valid_json": 0.0 if diag.get("reason") == "invalid_json" else 1.0,
            "in_bounds": 0.0 if diag.get("reason") in ("invalid_json", "out_of_bounds") else 1.0,
            "b_err": diag.get("b_err"),
            "h_err": diag.get("h_err"),
            "q_arith_err": diag.get("q_arith_err"),
        })

    summary = {}
    for ds, items in sorted(by_ds.items()):
        n = len(items)
        b_errs = [x["b_err"] for x in items if x["b_err"] is not None]
        h_errs = [x["h_err"] for x in items if x["h_err"] is not None]
        q_errs = [x["q_arith_err"] for x in items if x["q_arith_err"] is not None]
        summary[ds] = {
            "n_samples": n,
            "shaped_reward": sum(x["reward"] for x in items) / n,
            "strict_pass_rate": sum(x["strict_pass"] for x in items) / n,
            "valid_json_rate": sum(x["valid_json"] for x in items) / n,
            "in_bounds_rate": sum(x["in_bounds"] for x in items) / n,
            "mean_b_err_mm": sum(b_errs) / len(b_errs) if b_errs else None,
            "mean_h_err_mm": sum(h_errs) / len(h_errs) if h_errs else None,
            "mean_q_arith_err": sum(q_errs) / len(q_errs) if q_errs else None,
        }
    all_ds = list(summary.values())
    summary["MACRO_AVG"] = {
        "n_samples": sum(d["n_samples"] for d in all_ds),
        "shaped_reward": sum(d["shaped_reward"] for d in all_ds) / len(all_ds),
        "strict_pass_rate": sum(d["strict_pass_rate"] for d in all_ds) / len(all_ds),
        "valid_json_rate": sum(d["valid_json_rate"] for d in all_ds) / len(all_ds),
        "in_bounds_rate": sum(d["in_bounds_rate"] for d in all_ds) / len(all_ds),
        "mean_b_err_mm": sum(d["mean_b_err_mm"] for d in all_ds if d["mean_b_err_mm"] is not None) / len(all_ds),
        "mean_h_err_mm": sum(d["mean_h_err_mm"] for d in all_ds if d["mean_h_err_mm"] is not None) / len(all_ds),
        "mean_q_arith_err": sum(d["mean_q_arith_err"] for d in all_ds if d["mean_q_arith_err"] is not None) / len(all_ds),
    }
    return summary


def main():
    ref_rows = [json.loads(line) for line in EVAL_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded {len(ref_rows)} held-out Welding eval rows.", flush=True)

    # 1. Baseline eval
    print("\n=== [1/3] Baseline Evaluation (Qwen2.5-7B-Instruct) ===", flush=True)
    _, base_sec = run_streamed([
        "pocketrl", "eval", RECIPE,
        "--gpus", "1",
        "--data", EVAL_DATA,
        "--backend", "auto",
        "--samples", "4",
        "--temperature", "1.0",
        "--seed", "42",
        "--output", BASE_EVAL_OUT,
    ])
    base_summary = analyze_eval(BASE_EVAL_OUT, ref_rows)
    print(f"Baseline eval finished in {base_sec:.1f}s:", flush=True)
    print(json.dumps(base_summary, indent=2), flush=True)

    # 2. Training (30 ActGRA updates)
    print("\n=== [2/3] PocketRL ActGRA Training (30 Updates, Welding GA-BP + EN 1011-1) ===", flush=True)
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    peak_vram_gib, train_sec = run_streamed([
        "pocketrl", "train", RECIPE,
        "--gpus", "1",
        "--method", "actgra",
        "--rollout-backend", "auto",
        "--output", RUN_DIR,
    ], poll_vram=True)
    print(f"Training finished in {train_sec/60:.1f} min | Peak VRAM: {peak_vram_gib:.2f} GiB", flush=True)

    # 3. Post-training eval
    print("\n=== [3/3] Post-Training Evaluation (step-000030) ===", flush=True)
    _, post_sec = run_streamed([
        "pocketrl", "eval", RECIPE,
        "--gpus", "1",
        "--checkpoint", RUN_DIR,
        "--data", EVAL_DATA,
        "--backend", "auto",
        "--samples", "4",
        "--temperature", "1.0",
        "--seed", "42",
        "--output", TRAINED_EVAL_OUT,
    ])
    post_summary = analyze_eval(TRAINED_EVAL_OUT, ref_rows)

    print("\n================ WELDING RLVR: VORHER vs. NACHHER ================", flush=True)
    print(f"{'Kategorie':16s} | {'Base Pass':>9s} -> {'RLVR Pass':>9s} ({'Delta':>8s}) | {'Base Rew':>8s} -> {'RLVR Rew':>8s} | {'B_err(mm)':>14s} | {'H_err(mm)':>14s}", flush=True)
    print("-" * 108, flush=True)
    for ds in ("WPS-Design", "Fehlerkorrektur", "Produktivitaet", "MACRO_AVG"):
        b, p = base_summary[ds], post_summary[ds]
        dp = (p["strict_pass_rate"] - b["strict_pass_rate"]) * 100
        b_str = f"{(b['mean_b_err_mm'] or 0):.2f} -> {(p['mean_b_err_mm'] or 0):.2f}"
        h_str = f"{(b['mean_h_err_mm'] or 0):.2f} -> {(p['mean_h_err_mm'] or 0):.2f}"
        print(
            f"{ds:16s} | {b['strict_pass_rate']*100:8.1f}% -> {p['strict_pass_rate']*100:8.1f}% ({dp:+7.1f}pp) | "
            f"{b['shaped_reward']:8.3f} -> {p['shaped_reward']:8.3f} | {b_str:>14s} | {h_str:>14s}",
            flush=True,
        )

    # Save JSON report + Plot
    report = {
        "peak_vram_gib": round(peak_vram_gib, 3),
        "train_sec": round(train_sec, 2),
        "base_eval_sec": round(base_sec, 2),
        "post_eval_sec": round(post_sec, 2),
        "base_summary": base_summary,
        "post_summary": post_summary,
    }
    (RUN_DIR / "welding_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
        mrows = [json.loads(l) for l in (RUN_DIR / "metrics.jsonl").read_text().splitlines() if l.strip()]
        rds = [r["round"] for r in mrows]
        rews = [r["reward"] for r in mrows]
        lens = [r["completions/mean_length"] for r in mrows]
        secs = [r["seconds"] for r in mrows]

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].plot(rds, rews, marker="o", markersize=3)
        axes[0].set_title("Welding RLVR Reward (ActGRA)")
        axes[0].set_xlabel("Update")
        axes[0].set_ylabel("Mean Shaped Reward")
        axes[0].grid(alpha=0.3)

        cats = ["WPS-Design", "Fehlerkorrektur", "Produktivitaet", "MACRO_AVG"]
        x = list(range(len(cats)))
        w = 0.35
        axes[1].bar([i - w/2 for i in x], [base_summary[c]["strict_pass_rate"]*100 for c in cats], width=w, label="Base 7B")
        axes[1].bar([i + w/2 for i in x], [post_summary[c]["strict_pass_rate"]*100 for c in cats], width=w, label="PocketRL 7B")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(cats, rotation=15, ha="right")
        axes[1].set_ylabel("Strict Pass Rate (%)")
        axes[1].set_title("Vorher vs. Nachher (Strict Pass)")
        axes[1].legend()
        axes[1].grid(axis="y", alpha=0.3)

        axes[2].plot(rds, lens, color="tab:orange")
        axes[2].set_title(f"Mean Length (Ø {sum(secs)/len(secs):.1f}s/step)")
        axes[2].set_xlabel("Update")
        axes[2].set_ylabel("Tokens")
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(RUN_DIR / "welding_rlvr_summary.png", dpi=150)
        print("Saved plot:", RUN_DIR / "welding_rlvr_summary.png", flush=True)
    except Exception as e:
        print("Plot skipped:", e, flush=True)

    # Sync logs, report, evals, and checkpoint to Google Drive if mounted
    if Path("/content/drive/MyDrive").is_dir():
        DRIVE_BACKUP.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE_EVAL_OUT, DRIVE_BACKUP / BASE_EVAL_OUT.name)
        shutil.copy2(TRAINED_EVAL_OUT, DRIVE_BACKUP / TRAINED_EVAL_OUT.name)
        subprocess.run(["rsync", "-ah", f"{RUN_DIR}/", f"{DRIVE_BACKUP}/"], check=True)
        print("Synced Welding RLVR run & checkpoint to Google Drive:", DRIVE_BACKUP, flush=True)


if __name__ == "__main__":
    main()

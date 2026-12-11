"""End-to-end Stage 2 PocketRL runner: KUKA KR 210 USD T-Joint & Collision-Free Transfer Planner."""

import json
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/content/welding_arm_rlvr")
from robot_welding_rewards import score_single_plan

WORK_DIR = Path("/content/welding_arm_rlvr")
RECIPE = WORK_DIR / "welding-arm-7b.yaml"
EVAL_DATA = WORK_DIR / "arm_eval.jsonl"
RUN_DIR = Path("/content/runs/welding-arm-7b-v2")
BASE_EVAL_OUT = Path("/content/runs/arm_base_eval.jsonl")
TRAINED_EVAL_OUT = Path("/content/runs/arm_v2_trained_eval.jsonl")
DRIVE_BACKUP = Path("/content/drive/MyDrive/pocketrl_runs/welding-arm-7b-v2")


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
        scene = json.loads(ref["scene_json"])
        rew, strict_pass, diag = score_single_plan(rec["completion"], scene)
        by_ds[rec["dataset"]].append({
            "reward": rew,
            "strict_pass": 1.0 if strict_pass else 0.0,
            "valid_json": 0.0 if diag.get("reason") == "invalid_json" else 1.0,
            "collision_free": 1.0 if diag.get("collision_pts", 1) == 0 else 0.0,
            "arc_safe": 1.0 if diag.get("arc_transfer_violations", 1) == 0 else 0.0,
            "both_seams_ok": 1.0 if (diag.get("front_err_mm", 99) <= 2.5 and diag.get("back_err_mm", 99) <= 2.5) else 0.0,
            "tilt_ok": 1.0 if diag.get("tilt_ok") else 0.0,
            "thermal_ok": 1.0 if diag.get("thermal_ok") else 0.0,
        })

    summary = {}
    for ds, items in sorted(by_ds.items()):
        n = len(items)
        summary[ds] = {
            "n_samples": n,
            "shaped_reward": sum(x["reward"] for x in items) / n,
            "strict_pass_rate": sum(x["strict_pass"] for x in items) / n,
            "valid_json_rate": sum(x["valid_json"] for x in items) / n,
            "collision_free_rate": sum(x["collision_free"] for x in items) / n,
            "arc_safe_rate": sum(x["arc_safe"] for x in items) / n,
            "both_seams_rate": sum(x["both_seams_ok"] for x in items) / n,
            "tilt_ok_rate": sum(x["tilt_ok"] for x in items) / n,
            "thermal_ok_rate": sum(x["thermal_ok"] for x in items) / n,
        }
    all_ds = list(summary.values())
    summary["MACRO_AVG"] = {
        k: (sum(d[k] for d in all_ds) if k == "n_samples" else sum(d[k] for d in all_ds) / len(all_ds))
        for k in all_ds[0]
    }
    return summary


def main():
    ref_rows = [json.loads(line) for line in EVAL_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded {len(ref_rows)} held-out KUKA KR 210 USD T-joint scenes.", flush=True)

    print("\n=== [1/3] Baseline Evaluation (Qwen2.5-7B-Instruct, v2 anti-teleport verifier) ===", flush=True)
    if BASE_EVAL_OUT.is_file():
        print("Reusing cached baseline completions:", BASE_EVAL_OUT, flush=True)
        base_sec = 0.0
    else:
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
    print(f"Baseline eval ready ({base_sec:.1f}s):", flush=True)
    print(json.dumps(base_summary, indent=2), flush=True)

    print("\n=== [2/3] PocketRL ActGRA Training (25 Updates, max_rounds=60, Anti-Teleport v2) ===", flush=True)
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

    print("\n================ STAGE 2 KUKA KR 210 PLANNER: VORHER vs. NACHHER ================", flush=True)
    print(f"{'Kategorie':20s} | {'Base Pass':>9s} -> {'RLVR Pass':>9s} ({'Delta':>8s}) | {'Koll.Frei':>14s} | {'2 Naehte OK':>14s} | {'Thermik OK':>14s}", flush=True)
    print("-" * 116, flush=True)
    for ds in ("USD-T-Stoss-Standard", "Hindernis-Transfer", "Thermik-Gegenlauf", "MACRO_AVG"):
        b, p = base_summary[ds], post_summary[ds]
        dp = (p["strict_pass_rate"] - b["strict_pass_rate"]) * 100
        cf = f"{b['collision_free_rate']*100:4.0f}% -> {p['collision_free_rate']*100:4.0f}%"
        sm = f"{b['both_seams_rate']*100:4.0f}% -> {p['both_seams_rate']*100:4.0f}%"
        th = f"{b['thermal_ok_rate']*100:4.0f}% -> {p['thermal_ok_rate']*100:4.0f}%"
        print(
            f"{ds:20s} | {b['strict_pass_rate']*100:8.1f}% -> {p['strict_pass_rate']*100:8.1f}% ({dp:+7.1f}pp) | {cf:>14s} | {sm:>14s} | {th:>14s}",
            flush=True,
        )

    report = {
        "peak_vram_gib": round(peak_vram_gib, 3),
        "train_sec": round(train_sec, 2),
        "base_eval_sec": round(base_sec, 2),
        "post_eval_sec": round(post_sec, 2),
        "base_summary": base_summary,
        "post_summary": post_summary,
    }
    (RUN_DIR / "arm_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
        mrows = [json.loads(l) for l in (RUN_DIR / "metrics.jsonl").read_text().splitlines() if l.strip()]
        rds = [r["round"] for r in mrows]
        rews = [r["reward"] for r in mrows]
        lens = [r["completions/mean_length"] for r in mrows]
        secs = [r["seconds"] for r in mrows]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        axes[0].plot(rds, rews, marker="o", markersize=3)
        axes[0].set_title("Stage 2 KUKA KR 210 Planner (ActGRA)")
        axes[0].set_xlabel("Update")
        axes[0].set_ylabel("Mean Shaped Reward")
        axes[0].grid(alpha=0.3)

        cats = ["USD-T-Stoss-Standard", "Hindernis-Transfer", "Thermik-Gegenlauf", "MACRO_AVG"]
        x = list(range(len(cats)))
        w = 0.35
        axes[1].bar([i - w/2 for i in x], [base_summary[c]["strict_pass_rate"]*100 for c in cats], width=w, label="Base 7B")
        axes[1].bar([i + w/2 for i in x], [post_summary[c]["strict_pass_rate"]*100 for c in cats], width=w, label="PocketRL 7B")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(["USD Standard", "Hindernis", "Thermik", "MACRO"], rotation=15, ha="right")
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
        plt.savefig(RUN_DIR / "arm_rlvr_summary.png", dpi=150)
        print("Saved plot:", RUN_DIR / "arm_rlvr_summary.png", flush=True)
    except Exception as e:
        print("Plot skipped:", e, flush=True)

    if Path("/content/drive/MyDrive").is_dir():
        DRIVE_BACKUP.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE_EVAL_OUT, DRIVE_BACKUP / BASE_EVAL_OUT.name)
        shutil.copy2(TRAINED_EVAL_OUT, DRIVE_BACKUP / TRAINED_EVAL_OUT.name)
        subprocess.run(["rsync", "-ah", f"{RUN_DIR}/", f"{DRIVE_BACKUP}/"], check=True)
        print("Synced Stage 2 KUKA KR 210 RLVR run & checkpoint to Google Drive:", DRIVE_BACKUP, flush=True)


if __name__ == "__main__":
    main()

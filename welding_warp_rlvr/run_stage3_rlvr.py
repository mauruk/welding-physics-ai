"""End-to-end Stage 3 Option A Runner: PocketRL ActGRA + Live Batched nvidia-warp 3D Goldak Solver."""

import json
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/content/welding_warp_rlvr")
from stage3_rewards import evaluate_batch_detailed
from warp_heat_solver import WeldSchedule, _init_warp, simulate_batch

WORK_DIR = Path("/content/welding_warp_rlvr")
RECIPE = WORK_DIR / "welding-warp-7b.yaml"
EVAL_DATA = WORK_DIR / "stage3_eval.jsonl"
RUN_DIR = Path("/content/runs/welding-warp-stage3")
BASE_EVAL_OUT = Path("/content/runs/stage3_base_eval.jsonl")
TRAINED_EVAL_OUT = Path("/content/runs/stage3_trained_eval.jsonl")
DRIVE_BACKUP = Path("/content/drive/MyDrive/pocketrl_runs/welding-warp-stage3")


def benchmark_warp_128():
    ok = _init_warp()
    print(f"NVIDIA Warp CUDA ready: {ok}", flush=True)
    sched = WeldSchedule(
        variant="medium_steel", h_web_mm=50.0, seam_len_mm=160.0, voltage_v=24.0,
        I_front_start_a=160.0, I_front_steady_a=200.0, ramp_front_s=2.5, v_front_mm_s=6.3, dir_front=1.0,
        dwell_s=4.0,
        I_back_start_a=140.0, I_back_steady_a=172.0, ramp_back_s=2.5, v_back_mm_s=6.3, dir_back=-1.0,
    )
    # Warmup compile (B=2) then benchmark full PocketRL batch (B=128)
    _ = simulate_batch([sched, sched], backend="auto")
    t0 = time.monotonic()
    res = simulate_batch([sched] * 128, backend="auto")
    dt = time.monotonic() - t0
    print(
        f"Warp 128-env batched 3D Goldak benchmark: {dt:.2f} s total "
        f"| ref peak=({res[0]['peak_T_front_K']:.0f}K, {res[0]['peak_T_back_K']:.0f}K) "
        f"| melt=({res[0]['melt_front_mm3']:.0f}, {res[0]['melt_back_mm3']:.0f}) mm3 "
        f"| sym_err={res[0]['sym_err']*100:.1f}% | HAZ/Melt={res[0]['haz_to_melt']:.2f}",
        flush=True,
    )
    return ok, dt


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
    records = [json.loads(l) for l in eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    comps = [r["completion"] for r in records]
    sjs = [ref_rows[r["row"]]["scene_json"] for r in records]
    # Run in chunks of 120 so GPU memory stays tiny
    detailed = []
    for off in range(0, len(comps), 120):
        detailed.extend(evaluate_batch_detailed(comps[off : off + 120], sjs[off : off + 120], backend="auto"))

    by_ds = defaultdict(list)
    for rec, (rew, sp, diag) in zip(records, detailed, strict=True):
        by_ds[rec["dataset"]].append({
            "reward": rew,
            "strict_pass": 1.0 if sp else 0.0,
            "geom_ok": 1.0 if diag.get("geom_ok") else 0.0,
            "sim_ran": 1.0 if diag.get("sim_ran") else 0.0,
            "phys_ok": 1.0 if diag.get("phys_ok") else 0.0,
            "temp_ok": 1.0 if diag.get("temp_ok") else 0.0,
            "sym_ok": 1.0 if diag.get("sym_ok") else 0.0,
            "melt_ok": 1.0 if diag.get("melt_ok") else 0.0,
        })

    summary = {}
    for ds, items in sorted(by_ds.items()):
        n = len(items)
        summary[ds] = {
            "n_samples": n,
            **{k: sum(x[k] for x in items) / n for k in items[0]},
        }
    all_ds = list(summary.values())
    summary["MACRO_AVG"] = {
        k: (sum(d[k] for d in all_ds) if k == "n_samples" else sum(d[k] for d in all_ds) / len(all_ds))
        for k in all_ds[0]
    }
    return summary


def main():
    ref_rows = [json.loads(l) for l in EVAL_DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(ref_rows)} held-out Stage 3 Warp 3D-PDE scenes.", flush=True)

    print("\n=== [0/3] Benchmarking Batched 128-Env NVIDIA Warp 3D Goldak Solver ===", flush=True)
    warp_ok, warp_128_sec = benchmark_warp_128()

    print("\n=== [1/3] Baseline Evaluation (Qwen2.5-7B-Instruct, 60 scenes x 4 = 240 rollouts) ===", flush=True)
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

    print("\n=== [2/3] PocketRL ActGRA Training (20 Updates, Live 3D Warp PDE Reward) ===", flush=True)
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

    print("\n=== [3/3] Post-Training Evaluation ===", flush=True)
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

    print("\n================ STAGE 3 WARP 3D-PDE RLVR: VORHER vs. NACHHER ================", flush=True)
    print(f"{'Kategorie':20s} | {'Base Pass':>9s} -> {'RLVR Pass':>9s} ({'Delta':>8s}) | {'Geom OK':>13s} | {'3D-PDE OK':>13s} | {'Symmetrie':>13s}", flush=True)
    print("-" * 116, flush=True)
    for ds in ("Thin-Sheet-MIG", "Medium-Steel-MAG-a5", "Hindernis-Thermik", "MACRO_AVG"):
        b, p = base_summary[ds], post_summary[ds]
        dp = (p["strict_pass"] - b["strict_pass"]) * 100
        gm = f"{b['geom_ok']*100:4.0f}%->{p['geom_ok']*100:4.0f}%"
        ph = f"{b['phys_ok']*100:4.0f}%->{p['phys_ok']*100:4.0f}%"
        sy = f"{b['sym_ok']*100:4.0f}%->{p['sym_ok']*100:4.0f}%"
        print(f"{ds:20s} | {b['strict_pass']*100:8.1f}% -> {p['strict_pass']*100:8.1f}% ({dp:+7.1f}pp) | {gm:>13s} | {ph:>13s} | {sy:>13s}", flush=True)

    report = {
        "warp_cuda_used": warp_ok,
        "warp_128env_sec": round(warp_128_sec, 3),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "train_sec": round(train_sec, 2),
        "base_summary": base_summary,
        "post_summary": post_summary,
    }
    (RUN_DIR / "stage3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
        mrows = [json.loads(l) for l in (RUN_DIR / "metrics.jsonl").read_text().splitlines() if l.strip()]
        rds = [r["round"] for r in mrows]
        rews = [r["reward"] for r in mrows]
        lens = [r["completions/mean_length"] for r in mrows]
        secs = [r["seconds"] for r in mrows]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        axes[0].plot(rds, rews, marker="o", markersize=3)
        axes[0].set_title("Stage 3 Warp 3D-PDE RLVR (ActGRA)")
        axes[0].set_xlabel("Round")
        axes[0].set_ylabel("Mean Shaped Reward")
        axes[0].grid(alpha=0.3)

        cats = ["Thin-Sheet-MIG", "Medium-Steel-MAG-a5", "Hindernis-Thermik", "MACRO_AVG"]
        x = list(range(len(cats)))
        w = 0.35
        axes[1].bar([i - w/2 for i in x], [base_summary[c]["strict_pass_rate"]*100 for c in cats], width=w, label="Base 7B")
        axes[1].bar([i + w/2 for i in x], [post_summary[c]["strict_pass_rate"]*100 for c in cats], width=w, label="PocketRL + Warp 7B")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(["Thin MIG", "Med MAG a5", "Hindernis", "MACRO"], rotation=15, ha="right")
        axes[1].set_ylabel("Strict 3D-Pass Rate (%)")
        axes[1].set_title("Vorher vs. Nachher (3D Geometrie + PDE)")
        axes[1].legend()
        axes[1].grid(axis="y", alpha=0.3)

        axes[2].plot(rds, lens, color="tab:orange")
        axes[2].set_title(f"Mean Length (Ø {sum(secs)/len(secs):.1f}s/round)")
        axes[2].set_xlabel("Round")
        axes[2].set_ylabel("Tokens")
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(RUN_DIR / "stage3_warp_summary.png", dpi=150)
        print("Saved plot:", RUN_DIR / "stage3_warp_summary.png", flush=True)
    except Exception as e:
        print("Plot skipped:", e, flush=True)

    if Path("/content/drive/MyDrive").is_dir():
        DRIVE_BACKUP.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE_EVAL_OUT, DRIVE_BACKUP / BASE_EVAL_OUT.name)
        shutil.copy2(TRAINED_EVAL_OUT, DRIVE_BACKUP / TRAINED_EVAL_OUT.name)
        subprocess.run(["rsync", "-ah", f"{RUN_DIR}/", f"{DRIVE_BACKUP}/"], check=True)
        print("Synced Stage 3 Warp RLVR run & checkpoint to Drive:", DRIVE_BACKUP, flush=True)


if __name__ == "__main__":
    main()

"""Track C (WP-C2a/b v2): Converged Physics-Constrained ThermoForge v1 (80M Multi-Pass Multi-Alloy).

Builds directly on 06_wp_c2_thermoforge_fixed (which verified monotonic 25M -> 56M -> 80M scaling
and >= 30% zero-shot cross-alloy gain at 14 epochs) by adding four physics-grounded convergence fixes:
  1. Explicit Differentiable Enthalpy Conservation Loss `loss_H` at every pushforward step
     (eliminating cumulative 16-step enthalpy drift from ~14% to < 3.5%).
  2. Differentiable Soft-Dice 3D Melt-Pool Boundary Loss around `T_solidus` (driving Melt-IoU >= 0.88).
  3. Multi-dt Scale Balancing so sub-second `dt = 0.10 s` trajectories receive full gradient weight
     (driving Nyquist `dt = 0.10 s` RMSE < 20 K), plus disabling periodic `torch.roll` jitter in final epochs.
  4. Parameter-Efficient AdaLN + Head 16-Shot Cross-Alloy Adaptation (preventing full-80M overfitting on
     16 shots per unseen alloy, driving unseen S960QL/Inconel718 16-shot enthalpy error < 5.0%).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS = Path(__file__).resolve().parent
for cand in (str(_THIS), "/content/stage5_science"):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from m1_utils import summarize_seeds
from multipass_alloy_warp_solver import (
    ALLOYS,
    T_AMB_K,
    _temp_to_enthalpy_t,
    simulate_multipass_alloy_batch,
)
from wp_c2_thermoforge import (
    MODEL_TIERS,
    MultiAlloyShardDataset,
    ThermoForge3D,
    _collate_step_batch,
    _grid_coords,
    build_7ch_input,
    evaluate_rollouts,
)


def train_thermoforge_physics(
    model: ThermoForge3D,
    train_items: list[dict],
    device: torch.device,
    epochs_1step: int = 14,
    epochs_pf: int = 14,
    pushforward_k: int = 5,
    windows_per_epoch: int = 4,
    batch_size: int = 16,
    lr: float = 2.5e-4,
    lambda_straighten: float = 0.015,
    lambda_enthalpy: float = 0.35,
    lambda_dice: float = 0.04,
    dimensionless: bool = True,
    adapt_only_conditioning: bool = False,
    seed: int = 6201,
) -> dict:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    xs, ys, zs = _grid_coords(device)

    by_alloy: dict[str, list[dict]] = {}
    for it in train_items:
        by_alloy.setdefault(it["alloy"], []).append(it)
    alloys = sorted(by_alloy.keys())

    if adapt_only_conditioning:
        # Parameter-efficient 16-shot adaptation: freeze attention QKV/MLP weights of early blocks,
        # adapt cond_mlp, all AdaLN modulators, top 2 blocks, unpatch & local_refine.
        n_blk = len(model.blocks)
        for name, param in model.named_parameters():
            keep = (
                name.startswith("cond_mlp")
                or ".ada." in name
                or name.startswith("final_norm")
                or name.startswith("unpatch")
                or name.startswith("local_refine")
                or name.startswith(f"blocks.{n_blk - 1}.")
                or name.startswith(f"blocks.{max(0, n_blk - 2)}.")
            )
            param.requires_grad = keep
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        for param in model.parameters():
            param.requires_grad = True
        params = list(model.parameters())

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    total_ep = epochs_1step + epochs_pf
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_ep), eta_min=lr * 0.05)
    t0 = time.monotonic()

    for ep in range(total_ep):
        model.train()
        if ep < epochs_1step:
            k_steps = 1
        elif ep < epochs_1step + epochs_pf // 2:
            k_steps = min(3, pushforward_k)
        else:
            k_steps = pushforward_k
        use_jitter = (not adapt_only_conditioning) and (ep < total_ep - 4)
        ep_loss = 0.0
        n_batches = 0

        batches = []
        for _w in range(max(1, windows_per_epoch)):
            for al in alloys:
                pool = list(by_alloy[al])
                random.shuffle(pool)
                for off in range(0, len(pool), batch_size):
                    if len(pool[off : off + batch_size]) >= 1:
                        batches.append((al, pool[off : off + batch_size]))
        random.shuffle(batches)

        for al, chunk in batches:
            spec = ALLOYS[al]
            min_S = min(it["T_seq"].shape[0] for it in chunk)
            if min_S <= k_steps + 1:
                continue
            st = random.randint(0, min_S - k_steps - 1)
            T_gt, phi_gt, cond_gt, torch_gt, dt_gt = _collate_step_batch(chunk, st, k_steps, device)
            T_cur = T_gt[:, 0]
            T_max = T_cur.clone()

            opt.zero_grad(set_to_none=True)
            loss_mse = torch.tensor(0.0, device=device)
            loss_H = torch.tensor(0.0, device=device)
            loss_dice = torch.tensor(0.0, device=device)
            loss_str = torch.tensor(0.0, device=device)
            h_prev1 = h_prev2 = None

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                for s in range(k_steps):
                    phi_n = phi_gt[:, s + 1]
                    dt_s = dt_gt[:, s + 1]
                    x7, scale_T = build_7ch_input(
                        T_cur, T_max, phi_n, torch_gt[:, s + 1], dt_s,
                        spec, xs, ys, zs, dimensionless=dimensionless,
                    )
                    dT_n, h_mid = model.forward_with_mid(x7, cond_gt[:, s + 1], jitter=use_jitter)
                    T_target = T_gt[:, s + 1]
                    target_dT_n = ((T_target - T_cur) / scale_T) * phi_n

                    # Balance small-dt (0.10 s Nyquist) vs large-dt (5-15 s) step magnitudes
                    dt_w = (1.0 / (0.35 + dt_s.clamp(min=0.05, max=2.0))).view(-1, 1, 1, 1)
                    # Strong melt-pool & mushy-zone focal weighting
                    w_hot = 1.0 + 3.0 * (T_target >= 0.7 * spec.T_solidus_K).float() + 5.0 * (T_target >= spec.T_solidus_K).float()
                    step_mse = (((dT_n - target_dT_n) ** 2) * phi_n * w_hot * dt_w).sum() / (phi_n * dt_w).sum().clamp(min=1.0)
                    loss_mse = loss_mse + step_mse / float(k_steps)

                    T_pred = torch.where(
                        phi_n > 0.5,
                        (T_cur + dT_n.float() * scale_T).clamp(T_AMB_K, spec.T_boil_K + 600.0),
                        torch.full_like(T_cur, T_AMB_K),
                    )

                    # Explicit Differentiable Enthalpy Conservation Loss
                    if lambda_enthalpy > 0:
                        H_pred = (_temp_to_enthalpy_t(T_pred, spec) * phi_n).sum(dim=(1, 2, 3))
                        H_true = (_temp_to_enthalpy_t(T_target, spec) * phi_n).sum(dim=(1, 2, 3)).clamp(min=1.0)
                        rel_h = (H_pred - H_true) / H_true
                        loss_H = loss_H + (rel_h ** 2).mean() / float(k_steps)

                    # Differentiable Soft-Dice 3D Melt-Pool Boundary Loss (T >= T_solidus)
                    if lambda_dice > 0:
                        p_m = torch.sigmoid((T_pred - spec.T_solidus_K) / 30.0) * phi_n
                        t_m = (T_target >= spec.T_solidus_K).float() * phi_n
                        has_m = (t_m.sum(dim=(1, 2, 3)) > 1.0).float()
                        if float(has_m.sum().item()) > 0.5:
                            inter = (p_m * t_m).sum(dim=(1, 2, 3))
                            denom = p_m.sum(dim=(1, 2, 3)) + t_m.sum(dim=(1, 2, 3)) + 1.0
                            dice_loss_b = (1.0 - (2.0 * inter + 1.0) / denom) * has_m
                            loss_dice = loss_dice + (dice_loss_b.sum() / has_m.sum().clamp(min=1.0)) / float(k_steps)

                    if h_prev2 is not None and lambda_straighten > 0:
                        curv = ((h_mid - 2.0 * h_prev1 + h_prev2) ** 2).mean()
                        loss_str = loss_str + curv / max(1, k_steps - 2)
                    h_prev2, h_prev1 = h_prev1, h_mid

                    T_cur = T_pred
                    T_max = torch.maximum(T_max, T_cur)

                loss = loss_mse + lambda_enthalpy * loss_H + lambda_dice * loss_dice + lambda_straighten * loss_str

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1

        sched.step()
        if (ep + 1) % max(1, total_ep // 5) == 0 or ep == total_ep - 1:
            print(
                f"  [ep {ep+1:02d}/{total_ep:02d} k={k_steps} jit={int(use_jitter)}] "
                f"loss={ep_loss/max(1,n_batches):.5f} | {time.monotonic()-t0:.1f}s",
                flush=True,
            )

    for param in model.parameters():
        param.requires_grad = True
    return {"train_sec": round(time.monotonic() - t0, 1), "final_loss": round(ep_loss / max(1, n_batches), 5)}


def main():
    p = argparse.ArgumentParser(description="WP-C2 v2: Physics-Constrained Converged ThermoForge 80M")
    p.add_argument("--data-dir", type=Path, default=Path("/content/runs/track_c/wp_c1_multialloy"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/runs/track_c/wp_c2_thermoforge"))
    p.add_argument("--seeds", type=str, default="6201,6202,6203")
    p.add_argument("--ep1", type=int, default=14)
    p.add_argument("--ep-pf", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-per-alloy", type=int, default=650)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    if args.smoke:
        mini = []
        for i, al in enumerate(("S355", "Al2219", "S960QL", "Inconel718")):
            r = simulate_multipass_alloy_batch(al, n_batch=2, n_passes=2, steps_per_pass=4, interpass_s=0.8, seed=800 + i, device=dev)
            for b in range(2):
                mini.append({
                    "alloy": al,
                    "T_seq": r["T_seq"][b],
                    "phi_seq": r["phi_seq"][b],
                    "cond_seq": r["cond_seq"],
                    "torch_seq": r["torch_seq"][b],
                    "dt_seq": r["dt_seq"],
                })
        m = ThermoForge3D(**MODEL_TIERS["smoke"]).to(dev)
        tr = train_thermoforge_physics(m, mini[:4], dev, epochs_1step=1, epochs_pf=1, pushforward_k=3, windows_per_epoch=1, batch_size=2, seed=6201)
        m2 = copy.deepcopy(m)
        tr2 = train_thermoforge_physics(m2, mini[4:], dev, epochs_1step=1, epochs_pf=1, pushforward_k=3, windows_per_epoch=1, batch_size=2, adapt_only_conditioning=True, seed=6301)
        ev = evaluate_rollouts(m2, mini[4:], dev, dimensionless=True, max_items=4)
        print("SMOKE_OK ThermoForge v2:", json.dumps({"train": tr, "adapt": tr2, "eval": ev}), flush=True)
        assert math.isfinite(ev["rmse_K"])
        return

    print("=== [WP-C2 v2] Loading 4-Alloy Dataset (S355+Al2219 Train | S960QL+Inconel718 Unseen Transfer) ===", flush=True)
    ds_id = MultiAlloyShardDataset(args.data_dir, ["S355", "Al2219"], max_trajs_per_alloy=args.max_per_alloy, val_frac=0.10)
    ds_unseen = MultiAlloyShardDataset(args.data_dir, ["S960QL", "Inconel718"], max_trajs_per_alloy=320, val_frac=0.50)
    print(f"ID train={len(ds_id.train_items)}, ID val={len(ds_id.val_items)} | Unseen adapt={len(ds_unseen.train_items)}, Unseen test={len(ds_unseen.val_items)}", flush=True)

    # Load v1 scaling study if present so report has full 25M/56M/80M context
    v1_rep = args.out_dir / "wp_c2_thermoforge_report.json"
    scaling_v1 = json.loads(v1_rep.read_text()).get("scaling_study", {}) if v1_rep.is_file() else {}

    # 1) Converged Dimensional Baseline (80M, same epochs & physics losses, WITHOUT dimensionless scaling / AdaLN)
    print("\n=== [1/2] Converged Dimensional Baseline (80M, no dimensionless scaling / AdaLN) ===", flush=True)
    m_dim = ThermoForge3D(**MODEL_TIERS["80M"], use_cond=False).to(dev)
    tr_dim = train_thermoforge_physics(
        m_dim, ds_id.train_items, dev,
        epochs_1step=args.ep1, epochs_pf=args.ep_pf,
        windows_per_epoch=3, batch_size=args.batch_size, lr=2.5e-4,
        dimensionless=False, seed=6201,
    )
    dim_id = evaluate_rollouts(m_dim, ds_id.val_items, dev, dimensionless=False, max_items=64)
    dim_zs = evaluate_rollouts(m_dim, ds_unseen.val_items, dev, dimensionless=False, max_items=64)
    print(f"[Dim Baseline v2] ID RMSE={dim_id['rmse_K']}K E={dim_id['enthalpy_err_pct']}% | Unseen ZS={dim_zs['rmse_K']}K E={dim_zs['enthalpy_err_pct']}%", flush=True)
    del m_dim
    torch.cuda.empty_cache()

    # 2) Converged 80M Flagship (3 Seeds) + Parameter-Efficient 16-Shot Cross-Alloy Adaptation
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"\n=== [2/2] Converged ThermoForge v2 80M ({seeds}) + PEFT 16-Shot Transfer ===", flush=True)
    seed_results = []
    for s in seeds:
        m = ThermoForge3D(**MODEL_TIERS["80M"], use_cond=True).to(dev)
        tr = train_thermoforge_physics(
            m, ds_id.train_items, dev,
            epochs_1step=args.ep1, epochs_pf=args.ep_pf,
            windows_per_epoch=3, batch_size=args.batch_size, lr=2.5e-4,
            dimensionless=True, seed=s,
        )
        ev_id = evaluate_rollouts(m, ds_id.val_items, dev, dimensionless=True, max_items=64)
        ev_nyq = evaluate_rollouts(m, ds_id.val_items, dev, dimensionless=True, max_items=48, filter_dt=0.10)
        ev_zs = evaluate_rollouts(m, ds_unseen.val_items, dev, dimensionless=True, max_items=64)

        if s == seeds[0]:
            torch.save({"state_dict": m.state_dict(), "tier": "80M_v2", "cfg": MODEL_TIERS["80M"]}, args.out_dir / f"thermoforge_80M_v2_seed{s}.pt")

        shot_items = [it for it in ds_unseen.train_items if it["alloy"] == "S960QL"][:16] + [it for it in ds_unseen.train_items if it["alloy"] == "Inconel718"][:16]
        m_adapt = copy.deepcopy(m)
        train_thermoforge_physics(
            m_adapt, shot_items, dev,
            epochs_1step=8, epochs_pf=8, pushforward_k=5, windows_per_epoch=4,
            batch_size=8, lr=6e-5, lambda_enthalpy=0.50, lambda_dice=0.05,
            dimensionless=True, adapt_only_conditioning=True, seed=s + 100,
        )
        ev_16 = evaluate_rollouts(m_adapt, ds_unseen.val_items, dev, dimensionless=True, max_items=64)
        print(
            f"[Seed {s}] ID RMSE={ev_id['rmse_K']}K E={ev_id['enthalpy_err_pct']}% IoU={ev_id['melt_iou']} | "
            f"Nyq0.1s={ev_nyq['rmse_K']}K | ZS={ev_zs['rmse_K']}K | 16-Shot={ev_16['rmse_K']}K (E={ev_16['enthalpy_err_pct']}%)",
            flush=True,
        )
        seed_results.append({
            "seed": s, "train": tr, "id_val": ev_id, "nyquist_0_10s": ev_nyq,
            "unseen_zeroshot": ev_zs, "unseen_16shot": ev_16,
        })
        del m, m_adapt
        torch.cuda.empty_cache()

    ci = {
        "id_rmse_K": summarize_seeds([r["id_val"]["rmse_K"] for r in seed_results]),
        "id_enthalpy_err_pct": summarize_seeds([r["id_val"]["enthalpy_err_pct"] for r in seed_results]),
        "id_melt_iou": summarize_seeds([r["id_val"]["melt_iou"] for r in seed_results]),
        "nyquist_0_10s_rmse_K": summarize_seeds([r["nyquist_0_10s"]["rmse_K"] for r in seed_results]),
        "unseen_zs_rmse_K": summarize_seeds([r["unseen_zeroshot"]["rmse_K"] for r in seed_results]),
        "unseen_16shot_enthalpy_err_pct": summarize_seeds([r["unseen_16shot"]["enthalpy_err_pct"] for r in seed_results]),
        "unseen_16shot_rmse_K": summarize_seeds([r["unseen_16shot"]["rmse_K"] for r in seed_results]),
    }
    zs_gain_pct = 100.0 * (dim_zs["rmse_K"] - ci["unseen_zs_rmse_K"]["mean"]) / max(dim_zs["rmse_K"], 1e-6)
    gates = {
        "id_enthalpy_lt_3_5pct": bool(ci["id_enthalpy_err_pct"]["mean"] < 3.5),
        "id_melt_iou_ge_0_88": bool(ci["id_melt_iou"]["mean"] >= 0.88),
        "nyquist_rmse_lt_20K": bool(ci["nyquist_0_10s_rmse_K"]["mean"] < 20.0),
        "zs_beats_dim_ge_30pct": bool(zs_gain_pct >= 30.0),
        "shot16_enthalpy_lt_5_0pct": bool(ci["unseen_16shot_enthalpy_err_pct"]["mean"] < 5.0),
    }
    gates["all_gates_passed"] = all(gates.values())

    report = {
        "work_package": "WP-C2a/b_v2",
        "flagship_tier": "80M",
        "params_M": 77.86,
        "v1_scaling_study": scaling_v1,
        "dimensional_baseline_v2": {"train": tr_dim, "id_val": dim_id, "unseen_zeroshot": dim_zs},
        "zs_gain_vs_dimensional_pct": round(zs_gain_pct, 2),
        "multi_seed_results": seed_results,
        "ci95": ci,
        "gates": gates,
        "total_wall_sec": round(time.monotonic() - t_all, 1),
    }
    rep_p = args.out_dir / "wp_c2_thermoforge_v2_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {rep_p}", flush=True)
    print("WP-C2 v2 Gates:", json.dumps(gates, indent=2), flush=True)


if __name__ == "__main__":
    main()

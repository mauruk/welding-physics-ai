"""Track C (WP-C2b v2.2 chirx): Isolated Per-Alloy 16-Shot PEFT for ThermoForge v2.1 (80M, 77.86M).

Scientific Motivation:
  In WP-C2 v2.1 (Night-Shift #1, 3 seeds 6201-6203 on local GPU workstation, 0.00 CU), ThermoForge v2.1 passed all
  5/5 primary gates, but joint 16-shot PEFT (mixing 16 S960QL + 16 Inconel718 trajectories into one
  shared adapter) revealed a classic two-alloy gradient-interference trade-off:
    - S960QL (HSLA steel, k_s=34 W/(m*K)):  Zero-shot Melt-IoU 0.8587 -> Joint PEFT 0.6991 (-0.1596)
    - Inconel718 (Ni superalloy, k_s=18):   Zero-shot Melt-IoU 0.4658 -> Joint PEFT 0.8288 (+0.3630)

WP-C2b Fix:
  Loads the already-trained 3-seed (6201-6203) 77.86M ThermoForge v2.1 checkpoints directly from
  Night-Shift #1 (zero retraining of the shared trunk!) and compares:
    1. Zero-shot unseen transfer (base checkpoint parity verification)
    2. Joint 16-shot PEFT baseline (16 S960QL + 16 Inconel718 mixed in one adapter)
    3. Isolated Per-Alloy 16-shot PEFT (two independent frozen-trunk adapters cloned from base:
       one adapted solely on 16 S960QL trajectories, one solely on 16 Inconel718 trajectories),
       plus an optional LR sensitivity sweep (e.g. lr=2e-5 vs 5e-5).

  Verifies bit-exact frozen-trunk invariance and deep-copy adapter isolation (mutating adapter A
  leaves the base trunk and adapter B bit-identical), saves lightweight per-alloy PEFT adapter
  deltas, and emits `wp_c2b_per_alloy_peft_report.json` with 95% CIs and pass gates:
    - S960QL Melt-IoU >= 0.85
    - Inconel718 Melt-IoU >= 0.82
    - Enthalpy relative error < 3.5% (both alloys and macro)

Usage:
  Local 0-CU smoke test (CPU/MPS, < 15 s):
    uv run --with torch --with numpy python3 stage5_science/wp_c2b_per_alloy_peft_chirx.py \\
      --smoke --out-dir /tmp/wp_c2b_smoke

  Live local GPU workstation run (GPU 0, ~5-8 min across 3 seeds):
    python3 stage5_science/wp_c2b_per_alloy_peft_chirx.py \\
      --data-dir artifacts/track_c/wp_c1_multialloy \\
      --ckpt-dir artifacts/track_c/wp_c2_thermoforge_v21 \\
      --out-dir runs/track_c/wp_c2b_per_alloy_peft
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS = Path(__file__).resolve().parent
for cand in (str(_THIS), "/content/stage5_science"):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from m1_utils import summarize_seeds
from wp_c2_thermoforge import MODEL_TIERS, ThermoForge3D, evaluate_rollouts
from wp_c2_thermoforge_v21_chirx import (
    FULL_4K_UNSEEN_CAPS,
    StreamingMultiAlloyShardDataset,
    _generate_smoke_shards,
    train_thermoforge_v21,
)

UNSEEN_ALLOYS: tuple[str, str] = ("S960QL", "Inconel718")

# Verified Night-Shift #1 v2.1 reference numbers (3 seeds 6201-6203)
V21_REFERENCE: dict[str, dict[str, dict[str, float]]] = {
    "unseen_zeroshot": {
        "S960QL": {"rmse_K": 35.49, "enthalpy_err_pct": 1.058, "melt_iou": 0.8587},
        "Inconel718": {"rmse_K": 47.71, "enthalpy_err_pct": 2.193, "melt_iou": 0.4658},
    },
    "unseen_joint_16shot": {
        "S960QL": {"rmse_K": 50.88, "enthalpy_err_pct": 1.909, "melt_iou": 0.6991},
        "Inconel718": {"rmse_K": 30.01, "enthalpy_err_pct": 1.411, "melt_iou": 0.8288},
    },
}


def peft_param_names(model: ThermoForge3D) -> set[str]:
    """Exact PEFT parameter set matching `wp_c2_thermoforge_v21_chirx.py` lines 353-364."""
    n_blk = len(model.blocks)
    keep_names: set[str] = set()
    for name, _ in model.named_parameters():
        keep = (
            name.startswith("cond_mlp")
            or ".ada." in name
            or name.startswith("final_norm")
            or name.startswith("unpatch")
            or name.startswith("local_refine")
            or name.startswith(f"blocks.{n_blk - 1}.")
            or name.startswith(f"blocks.{max(0, n_blk - 2)}.")
        )
        if keep:
            keep_names.add(name)
    return keep_names


def peft_param_stats(model: ThermoForge3D) -> dict[str, Any]:
    keep = peft_param_names(model)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for n, p in model.named_parameters() if n in keep)
    frozen = total - trainable
    return {
        "total_params": int(total),
        "total_params_M": round(total / 1e6, 3),
        "peft_trainable_params": int(trainable),
        "peft_trainable_params_M": round(trainable / 1e6, 3),
        "peft_trainable_pct": round(100.0 * trainable / max(1, total), 2),
        "frozen_trunk_params": int(frozen),
        "frozen_trunk_params_M": round(frozen / 1e6, 3),
    }


def snapshot_state_cpu(model: ThermoForge3D) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def frozen_trunk_sha256(model: ThermoForge3D) -> str:
    """Deterministic SHA-256 over all frozen (non-PEFT) trunk tensors."""
    keep = peft_param_names(model)
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name in keep:
            continue
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def extract_peft_state_dict(model: ThermoForge3D) -> dict[str, torch.Tensor]:
    keep = peft_param_names(model)
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keep}


def verify_adapter_isolation(
    base_snapshot_cpu: dict[str, torch.Tensor],
    base_model: ThermoForge3D,
    adapter_a: ThermoForge3D,
    adapter_b: ThermoForge3D,
    check_mutation_probe: bool = False,
) -> dict[str, Any]:
    """Verify:
    1. `base_model` stayed bit-identical to pre-adapt `base_snapshot_cpu`.
    2. All frozen trunk tensors in `adapter_a` and `adapter_b` stayed bit-identical to `base_snapshot_cpu`.
    3. `adapter_a` and `adapter_b` share zero tensor storage pointers and diverged on PEFT weights.
    4. (Optional in smoke) Mutating a PEFT weight in a clone of `adapter_a` leaves `base_model` and
       `adapter_b` bit-identical.
    """
    keep = peft_param_names(base_model)
    base_sd = base_model.state_dict()
    sd_a = adapter_a.state_dict()
    sd_b = adapter_b.state_dict()

    base_unchanged = True
    frozen_a_identical = True
    frozen_b_identical = True
    shared_ptrs = 0
    peft_a_changed_tensors = 0
    peft_b_changed_tensors = 0
    peft_ab_diff_tensors = 0

    for name, ref_cpu in base_snapshot_cpu.items():
        b_cpu = base_sd[name].detach().cpu()
        a_cpu = sd_a[name].detach().cpu()
        c_cpu = sd_b[name].detach().cpu()

        if not torch.equal(ref_cpu, b_cpu):
            base_unchanged = False

        # Distinct tensor storage check across base, adapter_a, adapter_b
        ptrs = {base_sd[name].data_ptr(), sd_a[name].data_ptr(), sd_b[name].data_ptr()}
        if len(ptrs) < 3:
            shared_ptrs += 1

        if name not in keep:
            if not torch.equal(ref_cpu, a_cpu):
                frozen_a_identical = False
            if not torch.equal(ref_cpu, c_cpu):
                frozen_b_identical = False
        else:
            if not torch.equal(ref_cpu, a_cpu):
                peft_a_changed_tensors += 1
            if not torch.equal(ref_cpu, c_cpu):
                peft_b_changed_tensors += 1
            if not torch.equal(a_cpu, c_cpu):
                peft_ab_diff_tensors += 1

    mutation_probe_ok = True
    if check_mutation_probe:
        probe_a = copy.deepcopy(adapter_a)
        first_peft = sorted(keep)[0]
        with torch.no_grad():
            probe_a.state_dict()[first_peft].add_(123.456)
        if not torch.equal(base_snapshot_cpu[first_peft], base_model.state_dict()[first_peft].detach().cpu()):
            mutation_probe_ok = False
        if not torch.equal(sd_b[first_peft].detach().cpu(), adapter_b.state_dict()[first_peft].detach().cpu()):
            mutation_probe_ok = False
        if torch.equal(probe_a.state_dict()[first_peft].detach().cpu(), adapter_b.state_dict()[first_peft].detach().cpu()):
            mutation_probe_ok = False
        del probe_a

    all_ok = (
        base_unchanged
        and frozen_a_identical
        and frozen_b_identical
        and shared_ptrs == 0
        and peft_a_changed_tensors > 0
        and peft_b_changed_tensors > 0
        and peft_ab_diff_tensors > 0
        and mutation_probe_ok
    )
    return {
        "base_unchanged": base_unchanged,
        "frozen_a_identical": frozen_a_identical,
        "frozen_b_identical": frozen_b_identical,
        "shared_storage_ptrs": shared_ptrs,
        "peft_a_changed_tensors": peft_a_changed_tensors,
        "peft_b_changed_tensors": peft_b_changed_tensors,
        "peft_ab_diff_tensors": peft_ab_diff_tensors,
        "mutation_probe_ok": mutation_probe_ok,
        "all_ok": all_ok,
    }


def _combine_per_alloy_evals(ev_by_alloy: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Combine individual per-alloy `evaluate_rollouts` dicts into the exact v2.1 aggregate layout."""
    per_alloy: dict[str, dict[str, Any]] = {}
    n_total = 0
    w_rmse = 0.0
    w_eng = 0.0
    w_iou = 0.0
    for al in UNSEEN_ALLOYS:
        sub = ev_by_alloy[al]["per_alloy"][al]
        per_alloy[al] = sub
        n_al = int(sub["n"])
        n_total += n_al
        w_rmse += float(sub["rmse_K"]) * n_al
        w_eng += float(sub["enthalpy_err_pct"]) * n_al
        w_iou += float(sub["melt_iou"]) * n_al
    denom = float(max(1, n_total))
    return {
        "n_total": n_total,
        "rmse_K": round(w_rmse / denom, 2),
        "enthalpy_err_pct": round(w_eng / denom, 3),
        "melt_iou": round(w_iou / denom, 4),
        "per_alloy": per_alloy,
    }


def _is_finite_eval(ev: dict[str, Any]) -> bool:
    for k in ("rmse_K", "enthalpy_err_pct", "melt_iou"):
        if not math.isfinite(float(ev[k])):
            return False
    for al_sub in ev.get("per_alloy", {}).values():
        for k in ("rmse_K", "enthalpy_err_pct", "melt_iou"):
            if not math.isfinite(float(al_sub[k])):
                return False
    return True


def _load_v21_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[ThermoForge3D, dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = payload.get("cfg", MODEL_TIERS["80M"])
    model = ThermoForge3D(**cfg, use_cond=True).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload


def _summarize_mode_across_seeds(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean/std/95% CI across seeds for macro + S960QL + Inconel718 metrics."""
    out: dict[str, Any] = {
        "macro_rmse_K": summarize_seeds([e["rmse_K"] for e in entries]),
        "macro_enthalpy_err_pct": summarize_seeds([e["enthalpy_err_pct"] for e in entries]),
        "macro_melt_iou": summarize_seeds([e["melt_iou"] for e in entries]),
        "per_alloy": {},
    }
    for al in UNSEEN_ALLOYS:
        out["per_alloy"][al] = {
            "rmse_K": summarize_seeds([e["per_alloy"][al]["rmse_K"] for e in entries]),
            "enthalpy_err_pct": summarize_seeds([e["per_alloy"][al]["enthalpy_err_pct"] for e in entries]),
            "melt_iou": summarize_seeds([e["per_alloy"][al]["melt_iou"] for e in entries]),
        }
    return out


def _evaluate_gates(
    iso_ci: dict[str, Any],
    joint_ci: dict[str, Any],
    zero_nans: bool,
    isolation_ok: bool,
) -> dict[str, bool]:
    s960_iou = float(iso_ci["per_alloy"]["S960QL"]["melt_iou"]["mean"])
    in718_iou = float(iso_ci["per_alloy"]["Inconel718"]["melt_iou"]["mean"])
    s960_e = float(iso_ci["per_alloy"]["S960QL"]["enthalpy_err_pct"]["mean"])
    in718_e = float(iso_ci["per_alloy"]["Inconel718"]["enthalpy_err_pct"]["mean"])
    macro_e = float(iso_ci["macro_enthalpy_err_pct"]["mean"])
    joint_s960_iou = float(joint_ci["per_alloy"]["S960QL"]["melt_iou"]["mean"])

    gates = {
        "s960ql_melt_iou_ge_0_85": bool(s960_iou >= 0.85),
        "in718_melt_iou_ge_0_82": bool(in718_iou >= 0.82),
        "s960ql_enthalpy_lt_3_5pct": bool(s960_e < 3.5),
        "in718_enthalpy_lt_3_5pct": bool(in718_e < 3.5),
        "macro_enthalpy_lt_3_5pct": bool(macro_e < 3.5),
        "beats_joint_s960ql_iou": bool(s960_iou > joint_s960_iou),
        "zero_nans": bool(zero_nans),
        "adapter_isolation_verified": bool(isolation_ok),
    }
    gates["all_primary_gates_passed"] = bool(
        gates["s960ql_melt_iou_ge_0_85"]
        and gates["in718_melt_iou_ge_0_82"]
        and gates["s960ql_enthalpy_lt_3_5pct"]
        and gates["in718_enthalpy_lt_3_5pct"]
        and gates["macro_enthalpy_lt_3_5pct"]
        and gates["zero_nans"]
        and gates["adapter_isolation_verified"]
    )
    return gates


def _parse_lr_list(raw: str) -> list[float]:
    vals = []
    for tok in raw.split(","):
        tok = tok.strip()
        if tok:
            v = float(tok)
            if v <= 0.0:
                raise ValueError(f"Learning rate must be positive, got {v}")
            vals.append(v)
    if not vals:
        raise ValueError("LR list cannot be empty")
    return vals


def _run_smoke(out_dir: Path, dev: torch.device) -> None:
    """Fast local 0-CU end-to-end smoke test (< 15 s on Mac CPU/MPS):
    - Creates synthetic WP-C1 4-alloy shards + a synthetic `smoke`-tier ThermoForge checkpoint
    - Reloads the checkpoint cleanly from disk
    - Runs Zero-Shot, Joint PEFT, and Isolated Per-Alloy PEFT (S960QL & Inconel718)
    - Asserts exact frozen-trunk bit-identity + adapter A/B mutation isolation + zero NaNs
    - Emits `wp_c2b_per_alloy_peft_smoke_report.json`
    """
    t0 = time.monotonic()
    print(f"=== [WP-C2b Per-Alloy PEFT SMOKE] Device={dev} | out={out_dir} ===", flush=True)

    # Confirm flagship 80M PEFT param budget (zero GPU memory allocated)
    m80 = ThermoForge3D(**MODEL_TIERS["80M"], use_cond=True)
    stats_80m = peft_param_stats(m80)
    del m80
    assert abs(stats_80m["total_params_M"] - 77.86) < 0.05, f"Unexpected 80M count: {stats_80m}"

    smoke_shards = out_dir / "_smoke_shards"
    smoke_ckpts = out_dir / "_smoke_ckpts"
    smoke_ckpts.mkdir(parents=True, exist_ok=True)
    _generate_smoke_shards(smoke_shards, dev)

    ds_unseen = StreamingMultiAlloyShardDataset(
        smoke_shards, list(UNSEEN_ALLOYS), val_frac=0.50, max_cached_shards=4
    )
    assert len(ds_unseen.train_refs) >= 2 and len(ds_unseen.val_refs) >= 2

    # Save a synthetic ThermoForge checkpoint mimicking `thermoforge_80M_v21_seed6201.pt`
    torch.manual_seed(6201)
    m_init = ThermoForge3D(**MODEL_TIERS["smoke"], use_cond=True).to(dev)
    val_items = ds_unseen.materialize_refs(ds_unseen.val_refs, max_per_alloy=4)
    ev_init = evaluate_rollouts(m_init, val_items, dev, dimensionless=True, max_items=4)
    ckpt_p = smoke_ckpts / "thermoforge_smoke_v21_seed6201.pt"
    torch.save(
        {
            "state_dict": m_init.state_dict(),
            "tier": "smoke_v21",
            "seed": 6201,
            "cfg": MODEL_TIERS["smoke"],
            "unseen_zeroshot": ev_init,
        },
        ckpt_p,
    )
    del m_init

    # 1) Reload checkpoint cleanly from disk & verify bit-exact zero-shot parity
    m_base, payload = _load_v21_checkpoint(ckpt_p, dev)
    base_snap = snapshot_state_cpu(m_base)
    trunk_sha = frozen_trunk_sha256(m_base)
    ev_zs = evaluate_rollouts(m_base, val_items, dev, dimensionless=True, max_items=4)
    assert abs(ev_zs["rmse_K"] - payload["unseen_zeroshot"]["rmse_K"]) < 1e-2, (
        f"Checkpoint reload mismatch: {ev_zs} vs {payload['unseen_zeroshot']}"
    )

    refs_by_alloy = {al: [r for r in ds_unseen.train_refs if r.alloy == al] for al in UNSEEN_ALLOYS}
    val_by_alloy = {al: [it for it in val_items if it["alloy"] == al] for al in UNSEEN_ALLOYS}
    joint_refs = refs_by_alloy["S960QL"] + refs_by_alloy["Inconel718"]

    # 2) Joint PEFT baseline
    m_joint = copy.deepcopy(m_base)
    tr_joint = train_thermoforge_v21(
        m_joint, ds_unseen, joint_refs, dev,
        epochs_1step=1, epochs_pf=1, max_pushforward_k=2,
        windows_per_epoch=1, batch_size=2, lr=5e-5, warmup_epochs=0,
        adapt_only_conditioning=True, use_ema=False, seed=6301,
    )
    ev_joint = evaluate_rollouts(m_joint, val_items, dev, dimensionless=True, max_items=4)

    # 3) Isolated Per-Alloy PEFT (S960QL and Inconel718 independently)
    m_s960 = copy.deepcopy(m_base)
    tr_s960 = train_thermoforge_v21(
        m_s960, ds_unseen, refs_by_alloy["S960QL"], dev,
        epochs_1step=1, epochs_pf=1, max_pushforward_k=2,
        windows_per_epoch=1, batch_size=2, lr=5e-5, warmup_epochs=0,
        adapt_only_conditioning=True, use_ema=False, seed=6401,
    )
    m_in718 = copy.deepcopy(m_base)
    tr_in718 = train_thermoforge_v21(
        m_in718, ds_unseen, refs_by_alloy["Inconel718"], dev,
        epochs_1step=1, epochs_pf=1, max_pushforward_k=2,
        windows_per_epoch=1, batch_size=2, lr=5e-5, warmup_epochs=0,
        adapt_only_conditioning=True, use_ema=False, seed=6501,
    )

    # Strict adapter deep-copy & frozen-trunk bit-identity verification!
    iso_check = verify_adapter_isolation(base_snap, m_base, m_s960, m_in718, check_mutation_probe=True)
    assert iso_check["all_ok"], f"Adapter isolation check FAILED: {iso_check}"

    ev_s960 = evaluate_rollouts(m_s960, val_by_alloy["S960QL"], dev, dimensionless=True, max_items=4)
    ev_in718 = evaluate_rollouts(m_in718, val_by_alloy["Inconel718"], dev, dimensionless=True, max_items=4)
    ev_iso = _combine_per_alloy_evals({"S960QL": ev_s960, "Inconel718": ev_in718})

    # Verify adapter-only state_dict save & reload onto frozen trunk
    adapter_p = out_dir / "peft_adapter_S960QL_smoke.pt"
    torch.save(
        {
            "alloy": "S960QL",
            "trunk_sha256": trunk_sha,
            "peft_state_dict": extract_peft_state_dict(m_s960),
        },
        adapter_p,
    )
    reloaded = copy.deepcopy(m_base)
    ad_payload = torch.load(adapter_p, map_location="cpu", weights_only=False)
    assert ad_payload["trunk_sha256"] == trunk_sha
    reloaded.load_state_dict(ad_payload["peft_state_dict"], strict=False)
    ev_reload = evaluate_rollouts(reloaded, val_by_alloy["S960QL"], dev, dimensionless=True, max_items=4)
    assert abs(ev_reload["rmse_K"] - ev_s960["rmse_K"]) < 1e-3, (
        f"PEFT adapter reload parity failed: {ev_reload} vs {ev_s960}"
    )

    for tag, ev in (("zeroshot", ev_zs), ("joint", ev_joint), ("isolated", ev_iso)):
        assert _is_finite_eval(ev), f"Non-finite smoke eval for {tag}: {ev}"

    rep = {
        "status": "SMOKE_OK",
        "device": str(dev),
        "flagship_80M_peft_stats": stats_80m,
        "smoke_model_peft_stats": peft_param_stats(m_base),
        "trunk_sha256": trunk_sha,
        "adapter_isolation": iso_check,
        "adapter_reload_parity_ok": True,
        "eval_zeroshot": ev_zs,
        "eval_joint": ev_joint,
        "eval_isolated": ev_iso,
        "train_sec": {
            "joint": tr_joint["train_sec"],
            "S960QL": tr_s960["train_sec"],
            "Inconel718": tr_in718["train_sec"],
        },
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    rep_p = out_dir / "wp_c2b_per_alloy_peft_smoke_report.json"
    rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        "SMOKE_OK WP-C2b Per-Alloy PEFT:",
        json.dumps(
            {
                "flagship_80M_total_M": stats_80m["total_params_M"],
                "flagship_80M_peft_M": stats_80m["peft_trainable_params_M"],
                "flagship_80M_peft_pct": stats_80m["peft_trainable_pct"],
                "adapter_isolation_ok": iso_check["all_ok"],
                "adapter_reload_parity_ok": True,
                "zs_rmse_K": ev_zs["rmse_K"],
                "joint_rmse_K": ev_joint["rmse_K"],
                "isolated_rmse_K": ev_iso["rmse_K"],
                "wall_sec": rep["wall_sec"],
                "report": str(rep_p),
            }
        ),
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="WP-C2b v2.2 chirx: Isolated Per-Alloy 16-Shot PEFT on ThermoForge v2.1 80M checkpoints"
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("artifacts/track_c/wp_c1_multialloy"),
        help="Directory holding WP-C1 unseen alloy shards (S960QL/, Inconel718/)",
    )
    p.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("artifacts/track_c/wp_c2_thermoforge_v21"),
        help="Directory holding Night-Shift #1 thermoforge_80M_v21_seed{6201..6203}.pt checkpoints",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/track_c/wp_c2b_per_alloy_peft"),
    )
    p.add_argument("--seeds", type=str, default="6201,6202,6203")
    p.add_argument("--shots", type=int, default=16, help="Few-shot trajectories per unseen alloy (default 16)")
    p.add_argument("--ep1", type=int, default=10, help="1-step PEFT epochs (matches v2.1 default 10)")
    p.add_argument("--ep-pf", type=int, default=10, help="Pushforward PEFT epochs (matches v2.1 default 10)")
    p.add_argument("--max-k", type=int, default=5, help="Max pushforward k during PEFT (matches v2.1 default 5)")
    p.add_argument("--windows-per-epoch", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5, help="Primary matched PEFT LR (matches v2.1 default 5e-5)")
    p.add_argument(
        "--sweep-lrs",
        type=str,
        default="2e-5,5e-5",
        help="Comma-separated LR sweep for isolated per-alloy PEFT (must include primary --lr or runs both)",
    )
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--lambda-l1", type=float, default=0.12)
    p.add_argument("--lambda-enthalpy-1step", type=float, default=0.04)
    p.add_argument("--lambda-enthalpy-pf", type=float, default=0.08)
    p.add_argument("--lambda-dice", type=float, default=0.005)
    p.add_argument("--lambda-straighten", type=float, default=0.008)
    p.add_argument("--eval-max-per-alloy", type=int, default=64)
    p.add_argument("--shard-cache-shards", type=int, default=16)
    p.add_argument("--save-adapters", action="store_true", default=True)
    p.add_argument("--no-save-adapters", action="store_false", dest="save_adapters")
    p.add_argument("--resume", action="store_true", help="Reuse completed per-seed JSONs in out-dir")
    p.add_argument("--smoke", action="store_true", help="Fast CPU/MPS local smoke test (0 CU)")
    args = p.parse_args()

    dev = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        _run_smoke(args.out_dir, dev)
        return

    t_all = time.monotonic()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    sweep_lrs = _parse_lr_list(args.sweep_lrs)
    if not any(abs(x - args.lr) < 1e-12 for x in sweep_lrs):
        sweep_lrs.append(args.lr)
    sweep_lrs = sorted(set(sweep_lrs))

    print(
        f"=== [WP-C2b Per-Alloy PEFT chirx] Device={dev} | seeds={seeds} | shots={args.shots} | "
        f"primary_lr={args.lr:.1e} | sweep_lrs={[f'{x:.1e}' for x in sweep_lrs]} ===",
        flush=True,
    )

    # Exact same split seed & caps as `wp_c2_thermoforge_v21_chirx.py` lines 697-713
    ds_unseen = StreamingMultiAlloyShardDataset(
        args.data_dir,
        list(UNSEEN_ALLOYS),
        max_trajs_by_alloy=FULL_4K_UNSEEN_CAPS,
        val_frac=0.50,
        max_cached_shards=args.shard_cache_shards,
    )
    if not ds_unseen.train_refs or not ds_unseen.val_refs:
        raise FileNotFoundError(
            f"Missing WP-C1 unseen shards (S960QL/, Inconel718/) under {args.data_dir}"
        )

    unseen_val_items = ds_unseen.materialize_refs(
        ds_unseen.val_refs, max_per_alloy=args.eval_max_per_alloy
    )
    val_by_alloy = {
        al: [it for it in unseen_val_items if it["alloy"] == al] for al in UNSEEN_ALLOYS
    }
    shot_refs_by_alloy = {
        al: [r for r in ds_unseen.train_refs if r.alloy == al][: args.shots]
        for al in UNSEEN_ALLOYS
    }
    joint_shot_refs = shot_refs_by_alloy["S960QL"] + shot_refs_by_alloy["Inconel718"]
    print(
        f"Dataset indexed: val={len(unseen_val_items)} "
        f"(S960QL={len(val_by_alloy['S960QL'])}, Inconel718={len(val_by_alloy['Inconel718'])}), "
        f"shots_per_alloy={{S960QL:{len(shot_refs_by_alloy['S960QL'])}, "
        f"Inconel718:{len(shot_refs_by_alloy['Inconel718'])}}}",
        flush=True,
    )

    # Pre-check all Night-Shift #1 checkpoints exist before starting
    for s in seeds:
        ck = args.ckpt_dir / f"thermoforge_80M_v21_seed{s}.pt"
        if not ck.is_file():
            raise FileNotFoundError(
                f"Expected Night-Shift #1 checkpoint missing: {ck}. Verify --ckpt-dir."
            )

    adapters_dir = args.out_dir / "adapters"
    if args.save_adapters:
        adapters_dir.mkdir(parents=True, exist_ok=True)

    peft_stats_ref: dict[str, Any] | None = None
    seed_results: list[dict[str, Any]] = []
    all_finite = True
    all_isolated = True

    for s in seeds:
        s_json = args.out_dir / f"wp_c2b_seed{s}.json"
        if args.resume and s_json.is_file():
            print(f"[RESUME] Reusing completed seed {s} from {s_json}", flush=True)
            cached = json.loads(s_json.read_text(encoding="utf-8"))
            seed_results.append(cached)
            continue

        ck = args.ckpt_dir / f"thermoforge_80M_v21_seed{s}.pt"
        print(f"\n--- Seed {s}: Loading {ck.name} ---", flush=True)
        m_base, payload = _load_v21_checkpoint(ck, dev)
        if peft_stats_ref is None:
            peft_stats_ref = peft_param_stats(m_base)
        base_snap = snapshot_state_cpu(m_base)
        trunk_sha = frozen_trunk_sha256(m_base)

        # 1) Zero-shot parity verification directly from loaded checkpoint
        ev_zs = evaluate_rollouts(
            m_base, unseen_val_items, dev, dimensionless=True, max_items=args.eval_max_per_alloy
        )
        all_finite = all_finite and _is_finite_eval(ev_zs)
        saved_zs = payload.get("unseen_zeroshot")
        zs_parity_delta_K = (
            round(abs(float(ev_zs["rmse_K"]) - float(saved_zs["rmse_K"])), 3)
            if isinstance(saved_zs, dict) and "rmse_K" in saved_zs
            else None
        )
        print(
            f"  [Zero-Shot] S960QL={ev_zs['per_alloy']['S960QL']} | "
            f"IN718={ev_zs['per_alloy']['Inconel718']} | parity_delta={zs_parity_delta_K}K",
            flush=True,
        )

        # 2) Joint 16-shot PEFT baseline (matched exact v2.1 recipe)
        m_joint = copy.deepcopy(m_base)
        tr_joint = train_thermoforge_v21(
            m_joint, ds_unseen, joint_shot_refs, dev,
            epochs_1step=args.ep1, epochs_pf=args.ep_pf, max_pushforward_k=args.max_k,
            windows_per_epoch=args.windows_per_epoch, batch_size=args.batch_size, lr=args.lr,
            warmup_epochs=args.warmup_epochs, lambda_l1=args.lambda_l1,
            lambda_enthalpy_1step=args.lambda_enthalpy_1step,
            lambda_enthalpy_pf=args.lambda_enthalpy_pf,
            lambda_dice=args.lambda_dice, lambda_straighten=args.lambda_straighten,
            dimensionless=True, adapt_only_conditioning=True, use_ema=False, seed=s + 100,
        )
        ev_joint = evaluate_rollouts(
            m_joint, unseen_val_items, dev, dimensionless=True, max_items=args.eval_max_per_alloy
        )
        all_finite = all_finite and _is_finite_eval(ev_joint)
        print(
            f"  [Joint 16-Shot lr={args.lr:.1e}] "
            f"S960QL IoU={ev_joint['per_alloy']['S960QL']['melt_iou']} (E={ev_joint['per_alloy']['S960QL']['enthalpy_err_pct']}%) | "
            f"IN718 IoU={ev_joint['per_alloy']['Inconel718']['melt_iou']} (E={ev_joint['per_alloy']['Inconel718']['enthalpy_err_pct']}%)",
            flush=True,
        )
        del m_joint
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 3) Isolated Per-Alloy 16-shot PEFT across LR sweep
        isolated_by_lr: dict[str, dict[str, Any]] = {}
        for lr_val in sweep_lrs:
            lr_key = f"lr_{lr_val:.1e}"
            m_s960 = copy.deepcopy(m_base)
            tr_s960 = train_thermoforge_v21(
                m_s960, ds_unseen, shot_refs_by_alloy["S960QL"], dev,
                epochs_1step=args.ep1, epochs_pf=args.ep_pf, max_pushforward_k=args.max_k,
                windows_per_epoch=args.windows_per_epoch, batch_size=args.batch_size, lr=lr_val,
                warmup_epochs=args.warmup_epochs, lambda_l1=args.lambda_l1,
                lambda_enthalpy_1step=args.lambda_enthalpy_1step,
                lambda_enthalpy_pf=args.lambda_enthalpy_pf,
                lambda_dice=args.lambda_dice, lambda_straighten=args.lambda_straighten,
                dimensionless=True, adapt_only_conditioning=True, use_ema=False, seed=s + 200,
            )
            m_in718 = copy.deepcopy(m_base)
            tr_in718 = train_thermoforge_v21(
                m_in718, ds_unseen, shot_refs_by_alloy["Inconel718"], dev,
                epochs_1step=args.ep1, epochs_pf=args.ep_pf, max_pushforward_k=args.max_k,
                windows_per_epoch=args.windows_per_epoch, batch_size=args.batch_size, lr=lr_val,
                warmup_epochs=args.warmup_epochs, lambda_l1=args.lambda_l1,
                lambda_enthalpy_1step=args.lambda_enthalpy_1step,
                lambda_enthalpy_pf=args.lambda_enthalpy_pf,
                lambda_dice=args.lambda_dice, lambda_straighten=args.lambda_straighten,
                dimensionless=True, adapt_only_conditioning=True, use_ema=False, seed=s + 300,
            )

            iso_check = verify_adapter_isolation(
                base_snap, m_base, m_s960, m_in718, check_mutation_probe=False
            )
            all_isolated = all_isolated and bool(iso_check["all_ok"])

            ev_s960 = evaluate_rollouts(
                m_s960, val_by_alloy["S960QL"], dev, dimensionless=True, max_items=args.eval_max_per_alloy
            )
            ev_in718 = evaluate_rollouts(
                m_in718, val_by_alloy["Inconel718"], dev, dimensionless=True, max_items=args.eval_max_per_alloy
            )
            ev_iso = _combine_per_alloy_evals({"S960QL": ev_s960, "Inconel718": ev_in718})
            all_finite = all_finite and _is_finite_eval(ev_iso)

            adapter_paths: dict[str, str] = {}
            if args.save_adapters:
                for al_name, m_al in (("S960QL", m_s960), ("Inconel718", m_in718)):
                    ap = adapters_dir / f"peft_{al_name}_seed{s}_{lr_key}.pt"
                    torch.save(
                        {
                            "alloy": al_name,
                            "seed": s,
                            "lr": lr_val,
                            "shots": args.shots,
                            "base_checkpoint": str(ck),
                            "trunk_sha256": trunk_sha,
                            "peft_state_dict": extract_peft_state_dict(m_al),
                        },
                        ap,
                    )
                    adapter_paths[al_name] = str(ap)

            print(
                f"  [Isolated 16-Shot {lr_key}] "
                f"S960QL RMSE={ev_iso['per_alloy']['S960QL']['rmse_K']}K E={ev_iso['per_alloy']['S960QL']['enthalpy_err_pct']}% IoU={ev_iso['per_alloy']['S960QL']['melt_iou']} | "
                f"IN718 RMSE={ev_iso['per_alloy']['Inconel718']['rmse_K']}K E={ev_iso['per_alloy']['Inconel718']['enthalpy_err_pct']}% IoU={ev_iso['per_alloy']['Inconel718']['melt_iou']} | "
                f"iso_ok={iso_check['all_ok']}",
                flush=True,
            )
            isolated_by_lr[lr_key] = {
                "lr": lr_val,
                "eval": ev_iso,
                "train_sec": {"S960QL": tr_s960["train_sec"], "Inconel718": tr_in718["train_sec"]},
                "adapter_isolation": iso_check,
                "adapter_paths": adapter_paths,
            }
            del m_s960, m_in718
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        primary_lr_key = f"lr_{args.lr:.1e}"
        s_entry = {
            "seed": s,
            "base_checkpoint": str(ck),
            "trunk_sha256": trunk_sha,
            "zs_parity_delta_K": zs_parity_delta_K,
            "unseen_zeroshot": ev_zs,
            "joint_16shot": ev_joint,
            "joint_train_sec": tr_joint["train_sec"],
            "isolated_primary_lr_key": primary_lr_key,
            "isolated_16shot": isolated_by_lr[primary_lr_key]["eval"],
            "isolated_by_lr": isolated_by_lr,
        }
        s_json.write_text(json.dumps(s_entry, indent=2) + "\n", encoding="utf-8")
        seed_results.append(s_entry)
        del m_base, base_snap
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Re-aggregate finite & isolation flags cleanly even under --resume
    for r in seed_results:
        all_finite = all_finite and _is_finite_eval(r["unseen_zeroshot"]) and _is_finite_eval(r["joint_16shot"])
        for entry in r["isolated_by_lr"].values():
            all_finite = all_finite and _is_finite_eval(entry["eval"])
            all_isolated = all_isolated and bool(entry["adapter_isolation"]["all_ok"])

    ci_zs = _summarize_mode_across_seeds([r["unseen_zeroshot"] for r in seed_results])
    ci_joint = _summarize_mode_across_seeds([r["joint_16shot"] for r in seed_results])
    ci_isolated_by_lr: dict[str, Any] = {}
    gates_by_lr: dict[str, dict[str, bool]] = {}
    for lr_val in sweep_lrs:
        lr_key = f"lr_{lr_val:.1e}"
        ci_lr = _summarize_mode_across_seeds([r["isolated_by_lr"][lr_key]["eval"] for r in seed_results])
        ci_isolated_by_lr[lr_key] = ci_lr
        gates_by_lr[lr_key] = _evaluate_gates(ci_lr, ci_joint, all_finite, all_isolated)

    primary_lr_key = f"lr_{args.lr:.1e}"
    primary_ci = ci_isolated_by_lr[primary_lr_key]
    primary_gates = gates_by_lr[primary_lr_key]

    report = {
        "work_package": "WP-C2b_per_alloy_peft_v2.2_chirx",
        "device": str(dev),
        "seeds": seeds,
        "peft_param_stats": peft_stats_ref,
        "hyperparams": {
            "shots_per_alloy": args.shots,
            "ep1": args.ep1,
            "ep_pf": args.ep_pf,
            "max_k": args.max_k,
            "windows_per_epoch": args.windows_per_epoch,
            "batch_size": args.batch_size,
            "primary_lr": args.lr,
            "sweep_lrs": sweep_lrs,
            "warmup_epochs": args.warmup_epochs,
            "lambda_l1": args.lambda_l1,
            "lambda_enthalpy_1step": args.lambda_enthalpy_1step,
            "lambda_enthalpy_pf": args.lambda_enthalpy_pf,
            "lambda_dice": args.lambda_dice,
            "lambda_straighten": args.lambda_straighten,
            "eval_max_per_alloy": args.eval_max_per_alloy,
        },
        "v21_nightshift1_reference": V21_REFERENCE,
        "dataset_summary": {
            "unseen": ds_unseen.counts_by_alloy,
            "cache_stats": ds_unseen.cache_stats(),
        },
        "multi_seed_results": seed_results,
        "ci95": {
            "unseen_zeroshot": ci_zs,
            "joint_16shot": ci_joint,
            "isolated_primary": primary_ci,
            "isolated_by_lr": ci_isolated_by_lr,
        },
        "primary_lr_key": primary_lr_key,
        "gates": primary_gates,
        "gates_by_lr": gates_by_lr,
        "total_wall_sec": round(time.monotonic() - t_all, 1),
    }

    rep_p = args.out_dir / "wp_c2b_per_alloy_peft_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {rep_p}", flush=True)
    print(f"WP-C2b Primary ({primary_lr_key}) Gates:", json.dumps(primary_gates, indent=2), flush=True)
    if len(gates_by_lr) > 1:
        print("WP-C2b Sweep Gates:", json.dumps(gates_by_lr, indent=2), flush=True)


if __name__ == "__main__":
    main()

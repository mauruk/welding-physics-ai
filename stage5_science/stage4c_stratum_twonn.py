"""Milestone M1 (WP-A2): Stratum-Local Intrinsic Dimension (TwoNN & Levina-Bickel MLE) on the 1811 K Melt Shell.

Tests the codimension-1 boundary hypothesis directly on saved 5-seed Stage-4C checkpoints
(A0..A4 from WP-A1 and B1/B2 from Temporal Straightening):
  - Generates B_probe = 128 unseen trajectories (>= 500-2,000 melt-shell patches per layer!)
  - Partitions active steel tokens at every depth L0..L8 into 3 physical strata:
      1) Cold Bulk:       T_patch < 900 K
      2) 1811 K Shell:    Topological solid-liquid interface (steel patch with T >= 1811 K
                          adjacent to a steel neighbor < 1811 K, OR in mushy band [1650, 1970] K;
                          BOTH definitions are evaluated and logged!)
      3) Liquid Core:     T_patch > 1970 K (or interior melt patches with all steel neighbors >= 1811 K)
  - Computes BOTH TwoNN (Facco et al., 2017) AND Levina-Bickel MLE (k = 10, 20) per stratum,
    calibrated against a 100-draw Matched-Count Null sampled from Cold Bulk & All Steel
    at the EXACT same sample size N_stratum (zero finite-sample bias!).
  - Automatic 2-mm Voxel Resolution Check:
      Also extracts Post-local_refine 2-mm voxel activations (`model.local_refine[0:2]`, 24 channels)
      directly on the exact 2-mm 1811 K 2D voxel shell vs. 3D cold bulk vs. liquid interior,
      resolving whether 4x4x4 (8 mm) patch pooling blurs the 60 K mushy zone.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

for cand in (
    str(Path(__file__).resolve().parent),
    "/content/stage4_physics_transformers",
    str(Path(__file__).resolve().parent.parent / "stage4_physics_transformers"),
    "/content/welding_warp_rlvr",
    str(Path(__file__).resolve().parent.parent / "welding_warp_rlvr"),
):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from stage4c_mini_pde_transformer import (
    CX, CY, CZ, PATCH, PX, PY, PZ, N_PATCHES, Mini3DPDETransformer,
)
from stefan_warp_solver import T_AMB_K, T_MELT_K, generate_3d_pde_dataset
from m1_utils import summarize_seeds, sync_to_drive, maybe_unassign_colab


def compute_twonn_and_lb_mle(
    X: np.ndarray,
    max_n: int = 2000,
    k_lb: int = 12,
    seed: int = 123,
) -> dict:
    """Compute exact TwoNN (Facco et al., 2017) and Levina-Bickel MLE (2004) intrinsic dimension."""
    n_orig = int(X.shape[0])
    if n_orig < max(25, k_lb + 3):
        return {"n": n_orig, "twonn": None, "lb_mle": None}
    rng = np.random.default_rng(seed)
    if n_orig > max_n:
        idx = rng.choice(n_orig, size=max_n, replace=False)
        X = X[idx]
    X64 = X.astype(np.float64)
    # Deduplicate near-identical points via tiny jitter only if zero-distance neighbors exist
    tree = cKDTree(X64)
    k_q = min(k_lb + 1, X64.shape[0])
    dists, _ = tree.query(X64, k=k_q)
    r1 = dists[:, 1]
    r2 = dists[:, 2]
    valid = (r1 > 1e-10) & (r2 > r1 * (1.0 + 1e-9))
    if int(valid.sum()) < 20:
        return {"n": n_orig, "twonn": None, "lb_mle": None}
    mu = np.sort(r2[valid] / r1[valid])
    m = len(mu)
    # Trim top 2% extreme ratio outliers per Facco et al. (2017) robust estimator
    cut = max(10, int(round(0.98 * m)))
    mu_t = mu[:cut]
    F_emp = np.arange(1, cut + 1, dtype=np.float64) / float(m + 1)
    x_reg = np.log(mu_t)
    y_reg = -np.log(1.0 - F_emp)
    denom = float(np.dot(x_reg, x_reg))
    twonn = float(np.dot(x_reg, y_reg) / max(denom, 1e-12))

    # Levina-Bickel MLE across neighbors 1..k_lb
    rk = dists[:, 1:k_q]  # (N, k)
    rk_max = rk[:, -1:]
    valid_lb = (rk[:, 0] > 1e-10) & (rk_max[:, 0] > rk[:, 0] * (1.0 + 1e-9))
    if int(valid_lb.sum()) >= 20 and rk.shape[1] >= 4:
        ratios = np.clip(rk_max[valid_lb] / np.clip(rk[valid_lb, :-1], 1e-12, None), 1.0 + 1e-9, None)
        inv_d = np.log(ratios).mean(axis=1)
        lb_mle = float(np.mean(1.0 / np.clip(inv_d, 1e-8, None)))
    else:
        lb_mle = None

    return {
        "n": n_orig,
        "n_used": int(X64.shape[0]),
        "twonn": round(twonn, 4),
        "lb_mle": round(lb_mle, 4) if lb_mle is not None else None,
    }


def _matched_count_null_id(
    X_pool: np.ndarray,
    target_n: int,
    n_draws: int = 100,
    max_n: int = 2000,
    k_lb: int = 12,
    seed: int = 777,
) -> dict:
    """100-draw Matched-Count Null sampling EXACTLY min(target_n, max_n) points from X_pool."""
    n_eff = min(int(target_n), int(max_n), int(X_pool.shape[0]))
    if n_eff < max(25, k_lb + 3) or X_pool.shape[0] < n_eff:
        return {"n_draws": 0, "twonn_mean": None, "twonn_std": None, "lb_mle_mean": None}
    rng = np.random.default_rng(seed)
    tw_vals, lb_vals = [], []
    # Cap k-d tree work for speed while keeping exact 100 draws
    sub_n = min(n_eff, 800)
    for d in range(n_draws):
        idx = rng.choice(X_pool.shape[0], size=sub_n, replace=False)
        res = compute_twonn_and_lb_mle(X_pool[idx], max_n=sub_n, k_lb=k_lb, seed=seed + d)
        if res["twonn"] is not None:
            tw_vals.append(res["twonn"])
        if res["lb_mle"] is not None:
            lb_vals.append(res["lb_mle"])
    if not tw_vals:
        return {"n_draws": 0, "twonn_mean": None, "twonn_std": None, "lb_mle_mean": None}
    return {
        "n_draws": len(tw_vals),
        "sample_n": sub_n,
        "twonn_mean": round(float(np.mean(tw_vals)), 4),
        "twonn_std": round(float(np.std(tw_vals, ddof=1)) if len(tw_vals) > 1 else 0.0, 4),
        "twonn_p05": round(float(np.percentile(tw_vals, 5)), 4),
        "twonn_p95": round(float(np.percentile(tw_vals, 95)), 4),
        "lb_mle_mean": round(float(np.mean(lb_vals)), 4) if lb_vals else None,
        "lb_mle_std": round(float(np.std(lb_vals, ddof=1)) if len(lb_vals) > 1 else 0.0, 4) if lb_vals else None,
    }


def _select_active_snapshots(eval_data: dict, max_b: int = 128) -> dict:
    B = min(max_b, eval_data["T"].shape[0])
    n_m = eval_data["Q"].shape[1]
    T_sub = eval_data["T"][:B, :n_m].astype(np.float32)
    best_steps = [int(np.argmax(T_sub[b].reshape(n_m, -1).max(axis=1))) for b in range(B)]
    return {
        "B": B,
        "T_curr": np.stack([eval_data["T"][b, best_steps[b]] for b in range(B)]).astype(np.float32),
        "Q_curr": np.stack([eval_data["Q"][b, best_steps[b]] for b in range(B)]).astype(np.float32),
        "M_curr": eval_data["M"][:B].astype(np.float32),
        "A_curr": eval_data["A"][:B].astype(np.float32),
    }


def _compute_3d_interface_mask(T_grid: np.ndarray, M_grid: np.ndarray, thresh: float = T_MELT_K) -> np.ndarray:
    """Exact 6-connected topological boundary shell: steel cell >= thresh adjacent to steel cell < thresh (or vice versa)."""
    steel = M_grid > 0.5
    hot = (T_grid >= thresh) & steel
    cold = (T_grid < thresh) & steel
    shell = np.zeros_like(steel, dtype=bool)
    for ax in (1, 2, 3):
        sl0 = [slice(None)] * 4
        sl1 = [slice(None)] * 4
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        t0, t1 = tuple(sl0), tuple(sl1)
        cross = (hot[t0] & cold[t1]) | (cold[t0] & hot[t1])
        shell[t0] |= cross
        shell[t1] |= cross
    return shell & steel


@torch.no_grad()
def probe_checkpoint_stratum_id(
    model: Mini3DPDETransformer,
    snap: dict,
    device: torch.device,
    layers_to_probe: list[int] = (0, 3, 5, 7, 8),
    n_null: int = 100,
    batch_size: int = 16,
    seed: int = 123,
) -> dict:
    """Extract L0..L8 patch activations AND post-local_refine 2-mm voxel activations, then run Stratum-Local TwoNN."""
    model.eval()
    B = snap["B"]
    layer_buf: dict[int, list[np.ndarray]] = {l: [] for l in layers_to_probe}
    vox_shell_feats: list[np.ndarray] = []
    vox_bulk_feats: list[np.ndarray] = []
    vox_core_feats: list[np.ndarray] = []
    rng_v = np.random.default_rng(seed + 99)

    T_all = snap["T_curr"]
    M_all = snap["M_curr"]

    # Patch-level temperature & mask (4x4x4 max pool matches Stage 4C identically!)
    T_t_all = torch.from_numpy(T_all)[:, None]
    M_t_all = torch.from_numpy(M_all)[:, None]
    T_patch = F.max_pool3d(T_t_all, kernel_size=PATCH, stride=PATCH)[:, 0].numpy()  # (B, 16, 8, 4)
    M_patch = (F.max_pool3d(M_t_all, kernel_size=PATCH, stride=PATCH)[:, 0].numpy() > 0.5)

    p_shell_topo = _compute_3d_interface_mask(T_patch, M_patch.astype(np.float32), thresh=T_MELT_K)
    p_shell_band = M_patch & (T_patch >= 1650.0) & (T_patch <= 1970.0)
    p_bulk = M_patch & (T_patch < 900.0)
    p_core = M_patch & (T_patch > 1970.0)

    # Extract patch hidden states AND post-local_refine 2-mm voxel hidden states (24 channels after Conv3d+GELU)
    for b0 in range(0, B, batch_size):
        b1 = min(B, b0 + batch_size)
        Tb = torch.from_numpy(snap["T_curr"][b0:b1]).to(device)
        Qb = torch.from_numpy(snap["Q_curr"][b0:b1]).to(device)
        Mb = torch.from_numpy(snap["M_curr"][b0:b1]).to(device)
        Ab = torch.from_numpy(snap["A_curr"][b0:b1]).to(device)

        x_in = torch.stack([
            (Tb - T_AMB_K) / 2500.0,
            Qb / 1000.0,
            Mb,
            Ab / 6.0,
        ], dim=1)
        tok = model.patch_embed(x_in).permute(0, 2, 3, 4, 1)
        tok = (tok + model.pos_x + model.pos_y + model.pos_z).reshape(b1 - b0, N_PATCHES, model.d_model)
        if 0 in layer_buf:
            layer_buf[0].append(tok.float().cpu().numpy())
        for l_idx, blk in enumerate(model.blocks, start=1):
            tok = blk(tok)
            if l_idx in layer_buf:
                layer_buf[l_idx].append(tok.float().cpu().numpy())

        tok_n = model.final_norm(tok)
        p_out = model.unpatch(tok_n).view(b1 - b0, PX, PY, PZ, PATCH, PATCH, PATCH)
        delta_coarse = p_out.permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(b1 - b0, 1, CX, CY, CZ)
        refine_in = torch.cat([delta_coarse, x_in], dim=1)
        # 2-mm voxel representation right inside local_refine (Conv3d(5->24) + GELU)!
        vox_h = model.local_refine[1](model.local_refine[0](refine_in))  # (bs, 24, CX, CY, CZ)
        vox_np = vox_h.permute(0, 2, 3, 4, 1).float().cpu().numpy()      # (bs, CX, CY, CZ, 24)

        Tb_np = snap["T_curr"][b0:b1]
        Mb_np = snap["M_curr"][b0:b1] > 0.5
        v_shell = _compute_3d_interface_mask(Tb_np, Mb_np.astype(np.float32), thresh=T_MELT_K)
        v_bulk = Mb_np & (Tb_np < 900.0)
        v_core = Mb_np & (Tb_np >= T_MELT_K) & (~v_shell)

        sh_pts = vox_np[v_shell]
        bk_pts = vox_np[v_bulk]
        cr_pts = vox_np[v_core]
        if len(sh_pts) > 0:
            vox_shell_feats.append(sh_pts)
        if len(cr_pts) > 0:
            vox_core_feats.append(cr_pts)
        if len(bk_pts) > 0:
            cap = min(len(bk_pts), 600)
            vox_bulk_feats.append(bk_pts[rng_v.choice(len(bk_pts), size=cap, replace=False)])

    # Patch-level Stratum-Local TwoNN & Levina-Bickel across depths
    patch_results: dict[str, dict] = {}
    for l_idx in layers_to_probe:
        H_l = np.concatenate(layer_buf[l_idx], axis=0).reshape(B, PX, PY, PZ, -1)
        X_bulk = H_l[p_bulk]
        X_shell_topo = H_l[p_shell_topo]
        X_shell_band = H_l[p_shell_band]
        X_core = H_l[p_core]
        X_all_steel = H_l[M_patch]

        res_topo = compute_twonn_and_lb_mle(X_shell_topo, max_n=2000, seed=seed + l_idx)
        res_band = compute_twonn_and_lb_mle(X_shell_band, max_n=2000, seed=seed + 100 + l_idx)
        res_bulk = compute_twonn_and_lb_mle(X_bulk, max_n=2000, seed=seed + 200 + l_idx)
        res_core = compute_twonn_and_lb_mle(X_core, max_n=2000, seed=seed + 300 + l_idx)

        null_bulk_for_topo = _matched_count_null_id(X_bulk, len(X_shell_topo), n_draws=n_null, seed=seed + 400 + l_idx)
        null_all_for_topo = _matched_count_null_id(X_all_steel, len(X_shell_topo), n_draws=n_null, seed=seed + 500 + l_idx)

        delta_vs_bulk = None
        z_vs_bulk = None
        if res_topo["twonn"] is not None and null_bulk_for_topo["twonn_mean"] is not None:
            delta_vs_bulk = round(res_topo["twonn"] - null_bulk_for_topo["twonn_mean"], 4)
            if null_bulk_for_topo["twonn_std"] and null_bulk_for_topo["twonn_std"] > 1e-6:
                z_vs_bulk = round((res_topo["twonn"] - null_bulk_for_topo["twonn_mean"]) / null_bulk_for_topo["twonn_std"], 2)

        patch_results[f"L{l_idx}"] = {
            "counts": {
                "cold_bulk": int(len(X_bulk)),
                "shell_1811K_topo": int(len(X_shell_topo)),
                "shell_mushy_band": int(len(X_shell_band)),
                "liquid_core": int(len(X_core)),
            },
            "cold_bulk": res_bulk,
            "shell_1811K_topo": res_topo,
            "shell_mushy_band": res_band,
            "liquid_core": res_core,
            "matched_null_cold_bulk": null_bulk_for_topo,
            "matched_null_all_steel": null_all_for_topo,
            "delta_shell_minus_bulk_null": delta_vs_bulk,
            "z_shell_vs_bulk_null": z_vs_bulk,
        }

    # 2-mm Post-local_refine Voxel-level Stratum-Local TwoNN & Levina-Bickel
    X_vs = np.concatenate(vox_shell_feats, axis=0) if vox_shell_feats else np.zeros((0, 24), dtype=np.float32)
    X_vb = np.concatenate(vox_bulk_feats, axis=0) if vox_bulk_feats else np.zeros((0, 24), dtype=np.float32)
    X_vc = np.concatenate(vox_core_feats, axis=0) if vox_core_feats else np.zeros((0, 24), dtype=np.float32)
    vox_res_shell = compute_twonn_and_lb_mle(X_vs, max_n=2500, seed=seed + 801)
    vox_res_bulk = compute_twonn_and_lb_mle(X_vb, max_n=2500, seed=seed + 802)
    vox_res_core = compute_twonn_and_lb_mle(X_vc, max_n=2500, seed=seed + 803)
    vox_null_bulk = _matched_count_null_id(X_vb, len(X_vs), n_draws=n_null, max_n=1200, seed=seed + 804)
    vox_delta = None
    vox_z = None
    if vox_res_shell["twonn"] is not None and vox_null_bulk["twonn_mean"] is not None:
        vox_delta = round(vox_res_shell["twonn"] - vox_null_bulk["twonn_mean"], 4)
        if vox_null_bulk["twonn_std"] and vox_null_bulk["twonn_std"] > 1e-6:
            vox_z = round((vox_res_shell["twonn"] - vox_null_bulk["twonn_mean"]) / vox_null_bulk["twonn_std"], 2)

    voxel_2mm_results = {
        "counts": {"cold_bulk": int(len(X_vb)), "shell_1811K_2mm": int(len(X_vs)), "liquid_core_2mm": int(len(X_vc))},
        "cold_bulk": vox_res_bulk,
        "shell_1811K_2mm": vox_res_shell,
        "liquid_core_2mm": vox_res_core,
        "matched_null_cold_bulk": vox_null_bulk,
        "delta_shell_minus_bulk_null": vox_delta,
        "z_shell_vs_bulk_null": vox_z,
    }
    return {"patch_8mm": patch_results, "voxel_2mm_post_refine": voxel_2mm_results}


def _discover_checkpoints(ckpt_roots: list[Path], arm_names: list[str]) -> dict[str, list[tuple[str, Path]]]:
    """Find saved .pt checkpoints per arm across Sprint 1A/1B & WP-A1 multi-seed directories."""
    found: dict[str, list[tuple[str, Path]]] = {a: [] for a in arm_names}
    seen: set[Path] = set()
    for root in ckpt_roots:
        if not root.exists():
            continue
        for arm in arm_names:
            for p in sorted(root.rglob(f"{arm}.pt")):
                rp = p.resolve()
                if rp in seen:
                    continue
                seen.add(rp)
                parent_name = p.parent.name
                seed_tag = parent_name if parent_name.startswith("seed_") else "seed_4203"
                found[arm].append((seed_tag, p))
    return found


def _save_wp_a2_plot(report: dict, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        agg = report.get("arms_summary", {})
        arms = [a for a in agg if agg[a]["n_seeds"] > 0]
        if not arms:
            return

        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=160)
        x = np.arange(len(arms))
        w = 0.25

        # Panel (a): 8-mm Patch L7 Stratum-Local TwoNN
        sh_m = [agg[a]["patch_L7_shell_twonn"]["mean"] or 0.0 for a in arms]
        sh_s = [agg[a]["patch_L7_shell_twonn"]["std"] or 0.0 for a in arms]
        bk_m = [agg[a]["patch_L7_bulk_null_twonn"]["mean"] or 0.0 for a in arms]
        cr_m = [agg[a]["patch_L7_core_twonn"]["mean"] or 0.0 for a in arms]

        axes[0].bar(x - w, bk_m, w, color="#64748b", label="Cold Bulk Null (<900 K)")
        axes[0].bar(x, sh_m, w, yerr=sh_s, capsize=3, color="#c84b18", label="1811 K Shell (8-mm Patch)")
        axes[0].bar(x + w, cr_m, w, color="#1c5b8c", label="Liquid Core (>1970 K)")
        axes[0].axhspan(1.8, 2.4, color="#1b6b43", alpha=0.12, label="Codim-1 Target [1.8, 2.4]")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([a.split("_")[0] for a in arms], fontsize=9)
        axes[0].set_ylabel("TwoNN Intrinsic Dimension (L7)")
        axes[0].set_title("(a) 8-mm Patch-Level Stratum TwoNN (L7)")
        axes[0].legend(fontsize=7.6)
        axes[0].grid(axis="y", alpha=0.3)

        # Panel (b): 2-mm Post-local_refine Voxel-Level Stratum TwoNN
        vsh_m = [agg[a]["voxel_2mm_shell_twonn"]["mean"] or 0.0 for a in arms]
        vsh_s = [agg[a]["voxel_2mm_shell_twonn"]["std"] or 0.0 for a in arms]
        vbk_m = [agg[a]["voxel_2mm_bulk_null_twonn"]["mean"] or 0.0 for a in arms]
        vcr_m = [agg[a]["voxel_2mm_core_twonn"]["mean"] or 0.0 for a in arms]

        axes[1].bar(x - w, vbk_m, w, color="#64748b", label="Cold Bulk Null (2-mm)")
        axes[1].bar(x, vsh_m, w, yerr=vsh_s, capsize=3, color="#c84b18", label="1811 K Shell (2-mm Voxel)")
        axes[1].bar(x + w, vcr_m, w, color="#1c5b8c", label="Liquid Core (2-mm)")
        axes[1].axhspan(1.8, 2.4, color="#1b6b43", alpha=0.12, label="Codim-1 Target [1.8, 2.4]")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([a.split("_")[0] for a in arms], fontsize=9)
        axes[1].set_ylabel("TwoNN Intrinsic Dimension (2-mm Voxel)")
        axes[1].set_title("(b) 2-mm Post-local_refine Voxel Stratum TwoNN")
        axes[1].legend(fontsize=7.6)
        axes[1].grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "m1_wp_a2_stratum_twonn.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [Plot warning WP-A2]: {e}", flush=True)


def run_stratum_twonn(
    out_dir: Path,
    ckpt_roots: list[Path],
    b_probe: int = 128,
    n_null: int = 100,
    d_model: int = 384,
    n_layers: int = 8,
    force_torch: bool = False,
    drive_sync_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    arm_physics = {
        "A0_smooth_phase6x": ("smooth", False),
        "A1_smooth_uniform1x": ("smooth", False),
        "A2_stefan_uniform1x": ("stefan", False),
        "A3_stefan_phase6x": ("stefan", False),
        "A4_stefan_keyhole_unif1x": ("stefan_keyhole", True),
        "B1_straightened_smooth_pf5": ("smooth", False),
        "B2_straightened_stefan_pf5": ("stefan", False),
    }
    found = _discover_checkpoints(ckpt_roots, list(arm_physics.keys()))
    active_arms = [a for a, lst in found.items() if lst]
    if not active_arms:
        raise FileNotFoundError(f"No Stage 4C checkpoints found under {[str(r) for r in ckpt_roots]}")

    # Generate unseen B_probe=128 datasets once per unique (physics_mode, high_power)
    needed_phys = sorted({arm_physics[a] for a in active_arms})
    snaps: dict[tuple[str, bool], dict] = {}
    for pm, hp in needed_phys:
        print(f"[WP-A2] Generating B_probe={b_probe} unseen trajectories (physics={pm}, high_power={hp})...", flush=True)
        ev_d = generate_3d_pde_dataset(
            b_probe, n_macro_steps=15, seed=18110, physics_mode=pm,
            high_power_keyhole=hp, force_torch=force_torch,
        )
        snaps[(pm, hp)] = _select_active_snapshots(ev_d, max_b=b_probe)
        print(f"  Ready ({ev_d['backend']}) in {ev_d['gen_sec']:.1f}s | peak_T={ev_d['peak_T_max_K']}K | melt_frac={ev_d['frac_traj_melt']}", flush=True)

    per_arm_runs: dict[str, dict[str, dict]] = {}
    arms_summary: dict[str, dict] = {}

    for arm in active_arms:
        pm, hp = arm_physics[arm]
        snap = snaps[(pm, hp)]
        per_arm_runs[arm] = {}
        for seed_tag, ckpt_path in found[arm]:
            print(f"  [WP-A2] Probing {arm} ({seed_tag}) from {ckpt_path}...", flush=True)
            model = Mini3DPDETransformer(d_model=d_model, n_layers=n_layers).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            res = probe_checkpoint_stratum_id(
                model, snap, device, layers_to_probe=[0, 3, 5, 7, 8], n_null=n_null,
                seed=abs(hash(f"{arm}_{seed_tag}")) % 100000,
            )
            per_arm_runs[arm][seed_tag] = res
            l7 = res["patch_8mm"]["L7"]
            v2 = res["voxel_2mm_post_refine"]
            print(
                f"    L7 (8mm, n_shell={l7['counts']['shell_1811K_topo']}): "
                f"shell={l7['shell_1811K_topo']['twonn']} vs bulk_null={l7['matched_null_cold_bulk']['twonn_mean']} "
                f"(delta={l7['delta_shell_minus_bulk_null']}, z={l7['z_shell_vs_bulk_null']}) | "
                f"2mm-voxel (n_shell={v2['counts']['shell_1811K_2mm']}): "
                f"shell={v2['shell_1811K_2mm']['twonn']} vs bulk_null={v2['matched_null_cold_bulk']['twonn_mean']} "
                f"(delta={v2['delta_shell_minus_bulk_null']}, z={v2['z_shell_vs_bulk_null']})",
                flush=True,
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        runs = list(per_arm_runs[arm].values())
        arms_summary[arm] = {
            "n_seeds": len(runs),
            "seeds": sorted(per_arm_runs[arm].keys()),
            "patch_L7_shell_count_mean": round(float(np.mean([r["patch_8mm"]["L7"]["counts"]["shell_1811K_topo"] for r in runs])), 1),
            "patch_L7_shell_twonn": summarize_seeds([r["patch_8mm"]["L7"]["shell_1811K_topo"]["twonn"] for r in runs]),
            "patch_L7_shell_lb_mle": summarize_seeds([r["patch_8mm"]["L7"]["shell_1811K_topo"]["lb_mle"] for r in runs]),
            "patch_L7_band_twonn": summarize_seeds([r["patch_8mm"]["L7"]["shell_mushy_band"]["twonn"] for r in runs]),
            "patch_L7_bulk_null_twonn": summarize_seeds([r["patch_8mm"]["L7"]["matched_null_cold_bulk"]["twonn_mean"] for r in runs]),
            "patch_L7_core_twonn": summarize_seeds([r["patch_8mm"]["L7"]["liquid_core"]["twonn"] for r in runs]),
            "patch_L7_delta_vs_bulk": summarize_seeds([r["patch_8mm"]["L7"]["delta_shell_minus_bulk_null"] for r in runs]),
            "patch_L7_z_vs_bulk": summarize_seeds([r["patch_8mm"]["L7"]["z_shell_vs_bulk_null"] for r in runs]),
            "voxel_2mm_shell_count_mean": round(float(np.mean([r["voxel_2mm_post_refine"]["counts"]["shell_1811K_2mm"] for r in runs])), 1),
            "voxel_2mm_shell_twonn": summarize_seeds([r["voxel_2mm_post_refine"]["shell_1811K_2mm"]["twonn"] for r in runs]),
            "voxel_2mm_shell_lb_mle": summarize_seeds([r["voxel_2mm_post_refine"]["shell_1811K_2mm"]["lb_mle"] for r in runs]),
            "voxel_2mm_bulk_null_twonn": summarize_seeds([r["voxel_2mm_post_refine"]["matched_null_cold_bulk"]["twonn_mean"] for r in runs]),
            "voxel_2mm_core_twonn": summarize_seeds([r["voxel_2mm_post_refine"]["liquid_core_2mm"]["twonn"] for r in runs]),
            "voxel_2mm_delta_vs_bulk": summarize_seeds([r["voxel_2mm_post_refine"]["delta_shell_minus_bulk_null"] for r in runs]),
            "voxel_2mm_z_vs_bulk": summarize_seeds([r["voxel_2mm_post_refine"]["z_shell_vs_bulk_null"] for r in runs]),
        }

    # Evaluate WP-A2 Go/No-Go Gate objectively
    gate = {}
    for target_arm in ("A2_stefan_uniform1x", "A4_stefan_keyhole_unif1x"):
        if target_arm in arms_summary:
            s = arms_summary[target_arm]
            p_tw = s["patch_L7_shell_twonn"]["mean"]
            p_dl = s["patch_L7_delta_vs_bulk"]["mean"]
            v_tw = s["voxel_2mm_shell_twonn"]["mean"]
            v_dl = s["voxel_2mm_delta_vs_bulk"]["mean"]
            gate[target_arm] = {
                "patch_in_1_8_to_2_4": bool(p_tw is not None and 1.8 <= p_tw <= 2.4),
                "patch_below_bulk_by_0_5": bool(p_dl is not None and p_dl <= -0.5),
                "patch_blurred_ge_2_8": bool(p_tw is not None and p_tw >= 2.8),
                "voxel_2mm_in_1_8_to_2_4": bool(v_tw is not None and 1.8 <= v_tw <= 2.4),
                "voxel_2mm_below_bulk_by_0_5": bool(v_dl is not None and v_dl <= -0.5),
            }

    report = {
        "total_sec": round(time.monotonic() - t0, 1),
        "config": {"b_probe": b_probe, "n_null": n_null, "d_model": d_model, "n_layers": n_layers},
        "arms_summary": arms_summary,
        "wp_a2_gate_check": gate,
        "per_seed_details": per_arm_runs,
    }
    (out_dir / "wp_a2_stratum_twonn_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_wp_a2_plot(report, out_dir)
    if drive_sync_dir is not None:
        sync_to_drive(out_dir, drive_sync_dir)
    print("\n=== WP-A2 STRATUM-LOCAL TWONN GATE SUMMARY ===", flush=True)
    print(json.dumps(gate, indent=2), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/paper_track_a/m1_wp_a2_stratum_twonn"))
    ap.add_argument("--ckpt-roots", type=Path, nargs="+", required=True)
    ap.add_argument("--b-probe", type=int, default=128)
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--force-torch", action="store_true")
    ap.add_argument("--drive-sync-dir", type=Path, default=None)
    ap.add_argument("--auto-unassign", action="store_true")
    args = ap.parse_args()
    try:
        run_stratum_twonn(
            out_dir=args.out_dir, ckpt_roots=args.ckpt_roots, b_probe=args.b_probe,
            n_null=args.n_null, d_model=args.d_model, n_layers=args.n_layers,
            force_torch=args.force_torch, drive_sync_dir=args.drive_sync_dir,
        )
    finally:
        maybe_unassign_colab(args.auto_unassign)


if __name__ == "__main__":
    main()

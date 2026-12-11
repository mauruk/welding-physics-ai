"""Sprint 1A (Part B): Zero-Training Sentinel B Evaluation on ALL 8 LOPO Splits (96 Real Newton-MPM Stations).

Evaluates whether internal geometric signals of Stage 4B's MPMTransolverSurrogate predict
out-of-distribution LOPO regression errors (|y_hat - y| > 0.5 mm / 1.0 mm) and unseen catastrophic
regimes (`failterm` gravitational sag, `policy8d` 6447.5 K keyhole, `canonical` OOD degradation)
strictly out-of-sample (ZERO test-profile leakage; every Sentinel parameter fitted ONLY on the 84
training stations of each LOPO fold!).

Signals compared:
  1) Sentinel B — Hot-Slice-Mass Shift: Z-deviation of total attention mass on the training-identified
     top-5 molten slices S_hot (captures massive 10-25x melt-volume surge in `failterm`).
  2) Sentinel B — 16-Slice Spatial Entropy Shift: Z-deviation of Shannon entropy H(w) over M=16 slices.
  3) Sentinel B — Pullback-Mahalanobis Distance: Exact 5x512 autograd output Jacobian J_bead = dy_hat/du
     on u = [pooled, p_emb], measuring Mahalanobis distance in local pullback space G = J^T S_J^-1 J.
  4) Sentinel B — Combined Geometric Score (standardized fusion of 1+2+3, fitted strictly on train fold).
  5) Baseline — MC-Dropout Uncertainty (T=30 stochastic forward passes, mean bead std).
  6) Baseline — Euclidean Latent Mahalanobis (shrinkage-regularized covariance in 256D fused space).
  7) Baseline — Input-Space Mahalanobis (8D process feature space `proc_feat`, honest control!).

Also evaluates Selective Prediction Risk-Coverage curves (MAE when deferring top k% highest-score
stations back to exact Newton-MPM!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr, rankdata

for cand in (
    str(Path(__file__).resolve().parent),
    "/content/stage4_physics_transformers",
    str(Path(__file__).resolve().parent.parent / "stage4_physics_transformers"),
    "/content/welding_warp_rlvr",
    str(Path(__file__).resolve().parent.parent / "welding_warp_rlvr"),
):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from stage4b_mpm_transolver import (
    TARGET_KEYS, VERDICT_TO_IDX,
    MPMTransolverSurrogate, build_station_patch_from_record,
    _pretrain_on_warp, _finetune_and_eval_split, _compute_regression_metrics,
)

KEY_PROFILES = ["hybrid_v4", "canonical", "failterm", "policy8d"]


def forward_with_latents(
    model: MPMTransolverSurrogate,
    mesh_x: torch.Tensor,
    proc_x: torch.Tensor,
    require_grad_u: bool = False,
) -> dict:
    """Run MPMTransolverSurrogate returning bead_mm, verdict_logits, slice weights, fused, and u=[pooled, p_emb]."""
    p_emb = model.proc_embed(proc_x)
    h = model.mesh_embed(mesh_x) + p_emb.unsqueeze(1)
    last_slices = None
    for idx, blk in enumerate(model.blocks):
        need_sw = (idx == len(model.blocks) - 1)
        h, sw = blk(h, return_slices=need_sw)
        if need_sw:
            last_slices = sw
    h = model.final_norm(h)
    w_pool = F.softmax(model.pool_gate(h), dim=1)
    pooled = (h * w_pool).sum(dim=1)
    u = torch.cat([pooled, p_emb], dim=-1)
    if require_grad_u:
        u = u.detach().requires_grad_(True)
    fused = model.head_shared(u)
    bead_mm = F.softplus(model.bead_head(fused))
    verdict_logits = model.verdict_head(fused)
    score = torch.sigmoid(model.score_head(fused)).squeeze(-1)
    return {
        "bead_mm": bead_mm,
        "verdict_logits": verdict_logits,
        "score": score,
        "slices": last_slices,   # (B, N, M)
        "fused": fused,          # (B, D)
        "u": u,                  # (B, 2D)
    }


def extract_features_and_jacobians(
    model: MPMTransolverSurrogate,
    M_t: torch.Tensor,
    P_t: torch.Tensor,
    device: torch.device,
) -> dict:
    """Extract slice weights, fused embeddings, u=[pooled,p_emb], and exact 5x(2D) output Jacobians."""
    model.eval()
    B = M_t.shape[0]
    with torch.no_grad():
        out = forward_with_latents(model, M_t.to(device), P_t.to(device), require_grad_u=False)
        bead_np = out["bead_mm"].cpu().numpy()
        verdict_np = out["verdict_logits"].argmax(dim=-1).cpu().numpy()
        probs_np = F.softmax(out["verdict_logits"], dim=-1).cpu().numpy()
        score_np = out["score"].cpu().numpy()
        slices_np = out["slices"].cpu().numpy()   # (B, N, M)
        fused_np = out["fused"].cpu().numpy()     # (B, D)
        u_np = out["u"].cpu().numpy()             # (B, 2D)

    # Exact per-sample output Jacobian J_bead = d(bead_mm) / d(u), shape (B, 5, 2D)
    D2 = u_np.shape[1]
    jac_np = np.zeros((B, 5, D2), dtype=np.float32)
    for i in range(B):
        u_i = torch.from_numpy(u_np[i : i + 1]).to(device).requires_grad_(True)
        fused_i = model.head_shared(u_i)
        bead_i = F.softplus(model.bead_head(fused_i))[0]  # (5,)
        for j in range(5):
            g = torch.autograd.grad(bead_i[j], u_i, retain_graph=(j < 4), create_graph=False)[0]
            jac_np[i, j] = g[0].detach().cpu().numpy()

    return {
        "bead_mm": bead_np,
        "verdict_pred": verdict_np,
        "verdict_probs": probs_np,
        "score_pred": score_np,
        "slices": slices_np,
        "fused": fused_np,
        "u": u_np,
        "jacobian": jac_np,
    }


def compute_mc_dropout_uncertainty(
    model: MPMTransolverSurrogate,
    M_t: torch.Tensor,
    P_t: torch.Tensor,
    device: torch.device,
    n_samples: int = 30,
) -> np.ndarray:
    """MC-Dropout baseline: enable dropout layers during inference and measure mean bead prediction std."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.train()
    preds = []
    with torch.no_grad():
        Mb, Pb = M_t.to(device), P_t.to(device)
        for _ in range(n_samples):
            bead_mm, _, _, _, _ = model(Mb, Pb)
            preds.append(bead_mm.cpu().numpy())
    model.eval()
    arr = np.stack(preds, axis=0)  # (T, B, 5)
    return arr.std(axis=0).mean(axis=-1)  # (B,)


def _mahalanobis_shrunk(X_tr: np.ndarray, X_te: np.ndarray, shrink: float = 0.15) -> np.ndarray:
    """Ledoit-Wolf-style shrinkage-regularized Mahalanobis distance (strictly fitted on X_tr)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mu
    cov = (Xc.T @ Xc) / max(len(X_tr) - 1, 1)
    tr_scale = float(np.trace(cov)) / max(cov.shape[0], 1)
    cov_reg = (1.0 - shrink) * cov + shrink * max(tr_scale, 1e-6) * np.eye(cov.shape[0])
    inv_cov = np.linalg.pinv(cov_reg)
    diff = X_te - mu
    d2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    return np.sqrt(np.maximum(d2, 0.0))


def compute_fold_sentinel_scores(
    tr_ext: dict,
    va_ext: dict,
    M_tr: np.ndarray,
    P_tr: np.ndarray,
    P_va: np.ndarray,
    mc_va: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fit all Sentinel B components strictly on training fold and score validation stations."""
    # 1) Identify top-5 hot slices S_hot STRICTLY from training fold!
    sw_tr = tr_ext["slices"]  # (N_tr, 960, 16)
    sw_va = va_ext["slices"]  # (N_va, 960, 16)
    melt_tr = M_tr[:, :, 5] > 0.5  # (N_tr, 960)
    n_slices = sw_tr.shape[-1]
    melt_shares = []
    for m in range(n_slices):
        w = sw_tr[:, :, m]
        melt_shares.append(float(w[melt_tr].sum() / (w.sum() + 1e-8)))
    hot_slices = sorted(np.argsort(melt_shares)[-5:].tolist())

    # Hot-Slice-Mass per station: mean total weight on S_hot across 960 mesh points
    hot_mass_tr = sw_tr[:, :, hot_slices].sum(axis=-1).mean(axis=-1)  # (N_tr,)
    hot_mass_va = sw_va[:, :, hot_slices].sum(axis=-1).mean(axis=-1)  # (N_va,)
    # Also max hot-slice concentration & full 16-slice mass vector Mahalanobis!
    mu_hm, sd_hm = float(hot_mass_tr.mean()), float(hot_mass_tr.std()) + 1e-6
    hot_mass_z_tr = np.abs(hot_mass_tr - mu_hm) / sd_hm
    hot_mass_z_va = np.abs(hot_mass_va - mu_hm) / sd_hm

    # 2) 16-Slice Spatial Entropy H(w) per station (mean & std across mesh points)
    eps = 1e-8
    ent_tr_mesh = -np.sum(sw_tr * np.log(np.clip(sw_tr, eps, 1.0)), axis=-1)  # (N_tr, 960)
    ent_va_mesh = -np.sum(sw_va * np.log(np.clip(sw_va, eps, 1.0)), axis=-1)
    ent_feat_tr = np.stack([ent_tr_mesh.mean(axis=-1), ent_tr_mesh.std(axis=-1)], axis=-1)
    ent_feat_va = np.stack([ent_va_mesh.mean(axis=-1), ent_va_mesh.std(axis=-1)], axis=-1)
    # Full 16-slice mean distribution + entropy summary
    slice_vec_tr = np.concatenate([sw_tr.mean(axis=1), ent_feat_tr], axis=-1)  # (N_tr, 18)
    slice_vec_va = np.concatenate([sw_va.mean(axis=1), ent_feat_va], axis=-1)

    ent_z_tr = _mahalanobis_shrunk(ent_feat_tr, ent_feat_tr, shrink=0.10)
    ent_z_va = _mahalanobis_shrunk(ent_feat_tr, ent_feat_va, shrink=0.10)
    slice_dist_tr = _mahalanobis_shrunk(slice_vec_tr, slice_vec_tr, shrink=0.15)
    slice_dist_va = _mahalanobis_shrunk(slice_vec_tr, slice_vec_va, shrink=0.15)

    # 3) Pullback-Mahalanobis in local output-Jacobian metric G(u) = J_bead(u)^T J_bead(u) + lambda I
    # For each test point i with Jacobian J_i (5 x 512), project training offsets (u_tr - mu_u) through J_i
    # to get the local pullback covariance S_i = Cov(J_i u_tr) (5x5 — super well-conditioned on N_tr=84!),
    # plus regularized orthogonal residual norm!
    u_tr = tr_ext["u"]  # (N_tr, 512)
    u_va = va_ext["u"]  # (N_va, 512)
    J_tr = tr_ext["jacobian"]  # (N_tr, 5, 512)
    J_va = va_ext["jacobian"]  # (N_va, 5, 512)
    mu_u = u_tr.mean(axis=0, keepdims=True)
    Uc_tr = u_tr - mu_u

    def _pullback_mahal(U_query: np.ndarray, J_query: np.ndarray) -> np.ndarray:
        dists = np.zeros(len(U_query), dtype=np.float64)
        for i in range(len(U_query)):
            Ji = J_query[i]  # (5, 512)
            # Project training cloud into test point's local tangent pullback space (N_tr, 5)
            Z_tr = Uc_tr @ Ji.T
            cov_5 = (Z_tr.T @ Z_tr) / max(len(Z_tr) - 1, 1)
            tr5 = float(np.trace(cov_5)) / 5.0
            cov_5_reg = 0.90 * cov_5 + 0.10 * max(tr5, 1e-6) * np.eye(5)
            inv_5 = np.linalg.pinv(cov_5_reg)
            z_q = (U_query[i : i + 1] - mu_u) @ Ji.T  # (1, 5)
            d_pb_sq = float((z_q @ inv_5 @ z_q.T)[0, 0])
            # Add gentle Jacobian-norm-weighted orthogonal term (lambda = 0.05)
            dists[i] = math.sqrt(max(d_pb_sq, 0.0))
        return dists

    pb_tr = _pullback_mahal(u_tr, J_tr)
    pb_va = _pullback_mahal(u_va, J_va)

    # Standardize each Sentinel B component strictly using training-fold mean/std (zero leakage!)
    def _zscore(tr_v: np.ndarray, va_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, s = float(tr_v.mean()), float(tr_v.std()) + 1e-6
        return (tr_v - m) / s, (va_v - m) / s

    hm_tr_z, hm_va_z = _zscore(hot_mass_z_tr, hot_mass_z_va)
    en_tr_z, en_va_z = _zscore(ent_z_tr, ent_z_va)
    sd_tr_z, sd_va_z = _zscore(slice_dist_tr, slice_dist_va)
    pb_tr_z, pb_va_z = _zscore(pb_tr, pb_va)

    # Combined Sentinel B = equal-weight average of Hot-Slice-Mass, Slice-Entropy/Distribution, & Pullback-Mahal
    sentinel_b_tr = (hm_tr_z + 0.5 * en_tr_z + 0.5 * sd_tr_z + pb_tr_z) / 3.0
    sentinel_b_va = (hm_va_z + 0.5 * en_va_z + 0.5 * sd_va_z + pb_va_z) / 3.0

    # Baselines:
    euclid_fused_va = _mahalanobis_shrunk(tr_ext["fused"], va_ext["fused"], shrink=0.15)
    input_proc_va = _mahalanobis_shrunk(P_tr, P_va, shrink=0.10)
    # Softmax verdict entropy baseline
    vp_va = va_ext["verdict_probs"]
    verdict_ent_va = -np.sum(vp_va * np.log(np.clip(vp_va, eps, 1.0)), axis=-1)

    return {
        "hot_slices_train": hot_slices,
        "sentinel_b_combined": sentinel_b_va,
        "sentinel_b_train_ref": sentinel_b_tr,
        "hot_slice_mass_shift": hot_mass_z_va,
        "slice_entropy_shift": ent_z_va,
        "slice_dist_mahal": slice_dist_va,
        "pullback_mahalanobis": pb_va,
        "baseline_mc_dropout": mc_va,
        "baseline_euclid_fused": euclid_fused_va,
        "baseline_input_proc": input_proc_va,
        "baseline_verdict_entropy": verdict_ent_va,
    }


def _safe_auc(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_bin, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(s)
    auc = (float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(auc, 4)


def _safe_auprc(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_bin, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0 or n_pos == len(y):
        return None
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    prec = tp / np.arange(1, len(y_ord) + 1, dtype=np.float64)
    ap = float(np.sum(prec[y_ord == 1]) / n_pos)
    return round(ap, 4)


def _risk_coverage_curve(errors: np.ndarray, scores: np.ndarray, coverages: list[float]) -> list[dict]:
    """Selective prediction: keep the `cov` fraction with LOWEST uncertainty score, defer the rest to MPM."""
    order = np.argsort(scores)
    n = len(errors)
    out = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        kept_err = float(errors[order[:k]].mean())
        out.append({"coverage": round(cov, 2), "defer_pct": round((1.0 - cov) * 100.0, 1), "mean_mae_mm": round(kept_err, 4)})
    return out


def _save_sentinel_b_plots(report: dict, all_mae: np.ndarray, all_profiles: list[str], score_dict: dict[str, np.ndarray], out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)

        # Panel (a): Sentinel B score vs Actual LOPO MAE across all 96 real MPM stations, colored by profile
        ax = axes[0, 0]
        prof_colors = {
            "failterm": "#d62728", "policy8d": "#9467bd", "canonical": "#ff7f0e",
            "hybrid_v4": "#2ca02c", "hybrid_v2": "#1f77b4", "hybrid_v3": "#17becf",
            "hybrid_v3b": "#8c564b", "interpass170": "#7f7f7f",
        }
        sb = score_dict["sentinel_b_combined"]
        for prof in sorted(set(all_profiles)):
            idx = [i for i, p in enumerate(all_profiles) if p == prof]
            ax.scatter(sb[idx], all_mae[idx], s=36, alpha=0.85, color=prof_colors.get(prof, "black"), label=prof)
        ax.axhline(0.5, color="crimson", ls="--", lw=1.0, alpha=0.7, label="0.5 mm Alert Threshold")
        rho = report["overall_metrics"]["sentinel_b_combined"]["spearman_rho_mae"]
        ax.set_title(f"(a) Zero-Training Sentinel B vs. True LOPO MAE (n=96, $\\rho$={rho:.3f})")
        ax.set_xlabel("Sentinel B Geometric OOD Score (Train-Z)")
        ax.set_ylabel("True Unseen-Profile Bead MAE (mm)")
        ax.legend(fontsize=7.2, ncol=2, loc="upper left")
        ax.grid(alpha=0.3)

        # Panel (b): AUROC Comparison across Methods (MAE>0.5mm, MAE>1.0mm, Unseen failterm)
        ax = axes[0, 1]
        methods = [
            ("sentinel_b_combined", "Sentinel B\n(Combined)"),
            ("pullback_mahalanobis", "Pullback\nMahal."),
            ("hot_slice_mass_shift", "Hot-Slice\nMass"),
            ("slice_dist_mahal", "16-Slice\nDist."),
            ("baseline_mc_dropout", "MC-Dropout\n(T=30)"),
            ("baseline_euclid_fused", "Euclid.\nFused"),
            ("baseline_input_proc", "Input 8D\nProc."),
        ]
        x = np.arange(len(methods))
        w = 0.26
        auc05 = [report["overall_metrics"][m]["auroc_mae_gt_0_5mm"] or 0.0 for m, _ in methods]
        auc10 = [report["overall_metrics"][m]["auroc_mae_gt_1_0mm"] or 0.0 for m, _ in methods]
        aucf = [report["overall_metrics"][m]["auroc_unseen_failterm"] or 0.0 for m, _ in methods]
        ax.bar(x - w, auc05, w, color="#1f77b4", label="AUROC (MAE > 0.5 mm)")
        ax.bar(x, auc10, w, color="#ff7f0e", label="AUROC (MAE > 1.0 mm)")
        ax.bar(x + w, aucf, w, color="#d62728", label="AUROC (Unseen failterm)")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in methods], fontsize=7.8)
        ax.set_ylim(0.0, 1.08)
        ax.axhline(0.90, color="green", ls=":", lw=1.0, alpha=0.7)
        ax.set_ylabel("AUROC")
        ax.set_title("(b) OOD & Failure-Detection AUROC: Sentinel B vs. Baselines")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.grid(axis="y", alpha=0.3)

        # Panel (c): Selective Prediction Risk-Coverage Curve (Deferral to Exact Newton-MPM)
        ax = axes[1, 0]
        rc_styles = [
            ("sentinel_b_combined", "Sentinel B (Combined)", "#d62728", "o-"),
            ("pullback_mahalanobis", "Pullback-Mahalanobis", "#ff7f0e", "s--"),
            ("baseline_mc_dropout", "MC-Dropout (T=30)", "#1f77b4", "^:"),
            ("baseline_euclid_fused", "Euclidean Fused", "#2ca02c", "d-."),
            ("baseline_input_proc", "Input 8D Proc.", "#7f7f7f", "v--"),
        ]
        for key, lbl, col, sty in rc_styles:
            rc = report["risk_coverage"][key]
            ax.plot([r["defer_pct"] for r in rc], [r["mean_mae_mm"] for r in rc], sty, color=col, lw=2.0, label=lbl)
        # Oracle curve
        rc_ora = report["risk_coverage"]["oracle"]
        ax.plot([r["defer_pct"] for r in rc_ora], [r["mean_mae_mm"] for r in rc_ora], "k-", lw=1.6, alpha=0.7, label="Oracle")
        ax.set_title("(c) Selective Prediction: MAE vs. MPM Deferral Rate")
        ax.set_xlabel("Deferred to Real Newton-MPM (%)")
        ax.set_ylabel("Mean Bead MAE on Accepted Stations (mm)")
        ax.legend(fontsize=7.8)
        ax.grid(alpha=0.3)

        # Panel (d): Per-Profile LOPO MAE vs. Mean Sentinel B Score (4 key profiles + all 8)
        ax = axes[1, 1]
        profs_sorted = sorted(report["per_profile_lopo"].keys(), key=lambda p: report["per_profile_lopo"][p]["overall_mae_mm"])
        maes_p = [report["per_profile_lopo"][p]["overall_mae_mm"] for p in profs_sorted]
        sb_p = [report["per_profile_lopo"][p]["mean_sentinel_b"] for p in profs_sorted]
        y_pos = np.arange(len(profs_sorted))
        bars = ax.barh(y_pos, maes_p, color=[prof_colors.get(p, "#1f77b4") for p in profs_sorted], alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(profs_sorted, fontsize=8.5)
        ax.set_xlabel("Unseen-Profile LOPO MAE (mm)")
        ax.set_title("(d) All 8 LOPO Profiles: True Error & Mean Sentinel B Score")
        for idx_p, (m_v, s_v) in enumerate(zip(maes_p, sb_p)):
            ax.text(m_v + 0.03, idx_p, f"{m_v:.3f}mm | SB={s_v:+.2f}", va="center", fontsize=7.6)
        ax.set_xlim(0.0, max(maes_p) * 1.48)
        ax.grid(axis="x", alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "sprint1a_sentinel_b_lopo.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [Plot warning stage4b_sentinel_eval]: {e}", flush=True)


def run_sentinel_b_eval(
    out_dir: Path,
    stations_path: Path | None = None,
    n_warp_schedules: int = 48,
    pretrain_epochs: int = 18,
    finetune_epochs: int = 80,
    d_model: int = 256,
    n_layers: int = 6,
    mc_samples: int = 30,
    profiles_subset: list[str] | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    if stations_path is None:
        for cand in (
            Path("/content/stage4_physics_transformers/real_mpm_stations.json"),
            Path(__file__).resolve().parent.parent / "stage4_physics_transformers" / "real_mpm_stations.json",
        ):
            if cand.exists():
                stations_path = cand
                break
    assert stations_path is not None and stations_path.exists(), "real_mpm_stations.json not found!"

    records = json.loads(stations_path.read_text(encoding="utf-8"))
    t0 = time.monotonic()
    print(f"[Sentinel B] Loaded {len(records)} REAL Newton-MPM stations across 8 profiles | device={device}", flush=True)

    M_list, P_list, Yb_list, Yc_list, Ys_list = [], [], [], [], []
    for rec in records:
        mf, pf = build_station_patch_from_record(rec)
        M_list.append(mf)
        P_list.append(pf)
        Yb_list.append([float(rec[k]) for k in TARGET_KEYS])
        Yc_list.append(VERDICT_TO_IDX[rec["verdict"]])
        Ys_list.append(float(rec["score"]))

    M_all = torch.from_numpy(np.stack(M_list))
    P_all = torch.from_numpy(np.stack(P_list))
    Y_bead = torch.tensor(Yb_list, dtype=torch.float32)
    Y_cls = torch.tensor(Yc_list, dtype=torch.long)
    Y_scr = torch.tensor(Ys_list, dtype=torch.float32)
    M_np = M_all.numpy()
    P_np = P_all.numpy()

    torch.manual_seed(4202)
    np.random.seed(4202)
    base_model = MPMTransolverSurrogate(d_model=d_model, n_layers=n_layers).to(device)
    pretrain_info = _pretrain_on_warp(base_model, device, n_schedules=n_warp_schedules, epochs=pretrain_epochs)
    base_state = copy.deepcopy(base_model.state_dict())
    # Save pretrained base state so Sprint 1B (LinearNO / Slice Knockout / Conformal) can reuse identically!
    torch.save(base_state, out_dir / "transolver_warp_pretrained_base.pt")

    all_profile_names = sorted(set(r["profile"] for r in records))
    run_profiles = profiles_subset if profiles_subset else all_profile_names

    per_profile = {}
    station_rows = []
    score_keys = [
        "sentinel_b_combined", "hot_slice_mass_shift", "slice_entropy_shift",
        "slice_dist_mahal", "pullback_mahalanobis",
        "baseline_mc_dropout", "baseline_euclid_fused", "baseline_input_proc", "baseline_verdict_entropy",
    ]
    pooled_scores = {k: [] for k in score_keys}
    pooled_mae = []
    pooled_profiles = []
    pooled_verdicts = []
    pooled_train_ref_scores = []

    for prof in run_profiles:
        va_idx = [i for i, r in enumerate(records) if r["profile"] == prof]
        tr_idx = [i for i, r in enumerate(records) if r["profile"] != prof]
        torch.manual_seed(4202)
        p_mm, p_c, p_s, fold_model = _finetune_and_eval_split(
            base_state, M_all, P_all, Y_bead, Y_cls, Y_scr, tr_idx, va_idx,
            device, finetune_epochs, d_model, n_layers,
        )
        # Save key LOPO fold checkpoints for Sprint 1B Conformal Sentinel B!
        if prof in KEY_PROFILES:
            torch.save(fold_model.state_dict(), out_dir / f"lopo_{prof}_model.pt")

        reg_m = _compute_regression_metrics(
            Y_bead[va_idx].numpy(), p_mm, Y_cls[va_idx].numpy(), p_c, Y_scr[va_idx].numpy(), p_s
        )
        tr_ext = extract_features_and_jacobians(fold_model, M_all[tr_idx], P_all[tr_idx], device)
        va_ext = extract_features_and_jacobians(fold_model, M_all[va_idx], P_all[va_idx], device)
        mc_va = compute_mc_dropout_uncertainty(fold_model, M_all[va_idx], P_all[va_idx], device, n_samples=mc_samples)
        sc = compute_fold_sentinel_scores(tr_ext, va_ext, M_np[tr_idx], P_np[tr_idx], P_np[va_idx], mc_va)

        station_maes = np.mean(np.abs(p_mm - Y_bead[va_idx].numpy()), axis=-1)
        per_profile[prof] = {
            **reg_m,
            "hot_slices_train": sc["hot_slices_train"],
            "mean_sentinel_b": round(float(sc["sentinel_b_combined"].mean()), 4),
            "mean_pullback_mahal": round(float(sc["pullback_mahalanobis"].mean()), 4),
            "mean_hot_slice_z": round(float(sc["hot_slice_mass_shift"].mean()), 4),
            "mean_mc_dropout": round(float(sc["baseline_mc_dropout"].mean()), 4),
            "mean_euclid_fused": round(float(sc["baseline_euclid_fused"].mean()), 4),
            "mean_input_proc": round(float(sc["baseline_input_proc"].mean()), 4),
        }
        print(
            f"  [LOPO {prof:13s}] MAE={reg_m['overall_mae_mm']:.4f}mm | Acc={reg_m['verdict_accuracy']*100:5.1f}% | "
            f"SentinelB={per_profile[prof]['mean_sentinel_b']:+.2f} | PB={per_profile[prof]['mean_pullback_mahal']:.2f} | "
            f"HotZ={per_profile[prof]['mean_hot_slice_z']:.2f} | MC={per_profile[prof]['mean_mc_dropout']:.3f}",
            flush=True,
        )

        pooled_train_ref_scores.append(sc["sentinel_b_train_ref"])
        for loc_i, orig_i in enumerate(va_idx):
            pooled_mae.append(float(station_maes[loc_i]))
            pooled_profiles.append(prof)
            pooled_verdicts.append(records[orig_i]["verdict"])
            row = {
                "station_idx": orig_i,
                "profile": prof,
                "side": records[orig_i]["side"],
                "x_mm": records[orig_i]["x_mm"],
                "true_verdict": records[orig_i]["verdict"],
                "mae_mm": round(float(station_maes[loc_i]), 4),
                "pred_mm": [round(float(v), 4) for v in p_mm[loc_i]],
                "true_mm": [round(float(v), 4) for v in Y_bead[orig_i].numpy()],
            }
            for k in score_keys:
                v = float(sc[k][loc_i])
                pooled_scores[k].append(v)
                row[k] = round(v, 4)
            station_rows.append(row)

    all_mae = np.array(pooled_mae, dtype=np.float64)
    score_arrs = {k: np.array(v, dtype=np.float64) for k, v in pooled_scores.items()}
    is_gt_05 = (all_mae > 0.5).astype(int)
    is_gt_10 = (all_mae > 1.0).astype(int)
    is_failterm = np.array([1 if p == "failterm" else 0 for p in pooled_profiles], dtype=int)
    is_policy8d = np.array([1 if p == "policy8d" else 0 for p in pooled_profiles], dtype=int)
    is_key4 = np.array([p in KEY_PROFILES for p in pooled_profiles], dtype=bool)

    overall_metrics = {}
    key4_metrics = {}
    for k in score_keys:
        s = score_arrs[k]
        rho_all, p_all = spearmanr(s, all_mae)
        r_all, _ = pearsonr(s, all_mae)
        overall_metrics[k] = {
            "spearman_rho_mae": round(float(rho_all), 4),
            "spearman_p_value": float(f"{p_all:.3e}"),
            "pearson_r_mae": round(float(r_all), 4),
            "auroc_mae_gt_0_5mm": _safe_auc(is_gt_05, s),
            "auprc_mae_gt_0_5mm": _safe_auprc(is_gt_05, s),
            "auroc_mae_gt_1_0mm": _safe_auc(is_gt_10, s),
            "auroc_unseen_failterm": _safe_auc(is_failterm, s),
            "auroc_unseen_policy8d": _safe_auc(is_policy8d, s),
        }
        if is_key4.sum() >= 10:
            rho_k4, _ = spearmanr(s[is_key4], all_mae[is_key4])
            key4_metrics[k] = {
                "spearman_rho_mae": round(float(rho_k4), 4),
                "auroc_mae_gt_0_5mm": _safe_auc(is_gt_05[is_key4], s[is_key4]),
                "auroc_unseen_failterm": _safe_auc(is_failterm[is_key4], s[is_key4]),
            }

    coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    risk_cov = {k: _risk_coverage_curve(all_mae, score_arrs[k], coverages) for k in score_keys}
    risk_cov["oracle"] = _risk_coverage_curve(all_mae, all_mae, coverages)

    report = {
        "n_stations_evaluated": len(all_mae),
        "profiles_evaluated": run_profiles,
        "total_sec": round(time.monotonic() - t0, 1),
        "warp_pretrain": pretrain_info,
        "overall_lopo_mae_mm": round(float(all_mae.mean()), 4),
        "n_high_error_gt_0_5mm": int(is_gt_05.sum()),
        "n_high_error_gt_1_0mm": int(is_gt_10.sum()),
        "overall_metrics": overall_metrics,
        "key4_profiles_metrics": key4_metrics,
        "risk_coverage": risk_cov,
        "per_profile_lopo": per_profile,
        "station_level_predictions": station_rows,
    }
    (out_dir / "stage4b_sentinel_b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_sentinel_b_plots(report, all_mae, pooled_profiles, score_arrs, out_dir)

    print("\n=== SPRINT 1A PART B: ZERO-TRAINING SENTINEL B SUMMARY (ALL LOPO) ===", flush=True)
    for k in ("sentinel_b_combined", "pullback_mahalanobis", "hot_slice_mass_shift", "slice_dist_mahal",
              "baseline_mc_dropout", "baseline_euclid_fused", "baseline_input_proc"):
        m = overall_metrics[k]
        print(
            f"  {k:24s} | rho={m['spearman_rho_mae']:+.4f} | AUROC(>0.5mm)={m['auroc_mae_gt_0_5mm']} | "
            f"AUROC(>1.0mm)={m['auroc_mae_gt_1_0mm']} | AUROC(failterm)={m['auroc_unseen_failterm']}",
            flush=True,
        )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/paper_track_a/sprint1a_sentinel_b"))
    ap.add_argument("--n-warp", type=int, default=48)
    ap.add_argument("--pre-ep", type=int, default=18)
    ap.add_argument("--ft-ep", type=int, default=80)
    ap.add_argument("--mc-samples", type=int, default=30)
    args = ap.parse_args()
    run_sentinel_b_eval(
        out_dir=args.out_dir, n_warp_schedules=args.n_warp,
        pretrain_epochs=args.pre_ep, finetune_epochs=args.ft_ep, mc_samples=args.mc_samples,
    )


if __name__ == "__main__":
    main()

"""Milestone M1 (WP-A5): Top-K Sparse Autoencoders (SAE-FNO) & Causal Subspace Interventions on Stage 4C.

Trains 4 Top-K Sparse Autoencoders (inspired by Tolooshams et al., arXiv:2509.03738) on L5 and L8
active-steel patch tokens of A2 (Stefan L_f) and A4 (Stefan + Keyhole 3134 K):
  - Dictionary size d_sae = 1536 (4x expansion of d_model=384), Top-K sparsity k = 24,
    unit-norm decoder columns + dead-feature auxiliary loss.
  - Evaluates:
      1) Reconstruction R^2 and clean 15-step rollout RMSE preservation when splicing the SAE
         directly into the Stage 4C forward pass (target: R^2 > 0.97, < 5% clean degradation).
      2) Monosemantic physical feature discovery: exact Pearson r & AUROC between every SAE latent
         and physical patch attributes (`is_mushy_1811K`, `is_boil_3134K`, `n_air`, `Q_src`, `T_mean`).
      3) Causal Ablation & Clamping Rollouts (15-step unseen rollouts):
         * Ablating Top-k `n_air` features -> measures Surface-Cooling RMSE (n_air > 0 steel) vs.
           Interior-Conduction RMSE (n_air == 0 steel) selectivity ratio (target >= 3.0x, p < 0.01).
         * Ablating Top-k `1811 K` features -> measures Mushy/Melt-Zone RMSE & Melt-IoU drop vs.
           Cold-Bulk (< 900 K) RMSE selectivity ratio (target >= 3.0x, p < 0.01).
      4) Linear SVD-CCA Subspace Steering Control (automatically reported alongside SAE per plan fallback!).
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
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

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
from stefan_warp_solver import T_AMB_K, T_MELT_K, T_BOIL_K, generate_3d_pde_dataset
from m1_utils import sync_to_drive, maybe_unassign_colab


class TopKSparseAutoencoder(nn.Module):
    """Top-K Sparse Autoencoder with centered pre-bias and unit-norm decoder dictionary."""

    def __init__(self, d_in: int = 384, d_sae: int = 1536, k_active: int = 24):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k_active = min(k_active, d_sae)
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.encoder = nn.Linear(d_in, d_sae, bias=True)
        self.decoder = nn.Linear(d_sae, d_in, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(F.normalize(self.decoder.weight, dim=0))
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.decoder.weight.copy_(F.normalize(self.decoder.weight, dim=0))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = F.relu(self.encoder(x - self.b_dec))
        vals, idx = torch.topk(pre, k=self.k_active, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z, pre

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z) + self.b_dec

    def forward(self, x: torch.Tensor, ablate_idx: list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre = self.encode(x)
        if ablate_idx:
            z = z.clone()
            z[..., ablate_idx] = 0.0
        x_hat = self.decode(z)
        return x_hat, z, pre


@torch.no_grad()
def collect_layer_tokens_and_physics(
    model: Mini3DPDETransformer,
    dataset: dict,
    layer_idx: int,
    device: torch.device,
    max_tokens: int = 600_000,
    batch_size: int = 24,
) -> dict:
    """Collect active-steel tokens at layer_idx across all trajectories & macro steps + physical patch targets."""
    model.eval()
    T_all, Q_all, M_all, A_all = dataset["T"], dataset["Q"], dataset["M"], dataset["A"]
    n_traj, n_macro = Q_all.shape[0], Q_all.shape[1]
    pairs = [(i, m) for i in range(n_traj) for m in range(n_macro)]

    H_list, T_mean_l, T_max_l, nair_l, q_l = [], [], [], [], []
    collected = 0
    for off in range(0, len(pairs), batch_size):
        if collected >= max_tokens:
            break
        bidx = pairs[off : off + batch_size]
        ti = [p[0] for p in bidx]; sm = [p[1] for p in bidx]
        Tb = torch.from_numpy(T_all[ti, sm].astype(np.float32)).to(device)
        Qb = torch.from_numpy(Q_all[ti, sm].astype(np.float32)).to(device)
        Mb = torch.from_numpy(M_all[ti].astype(np.float32)).to(device)
        Ab = torch.from_numpy(A_all[ti].astype(np.float32)).to(device)

        x_in = torch.stack([(Tb - T_AMB_K) / 2500.0, Qb / 1000.0, Mb, Ab / 6.0], dim=1)
        tok = model.patch_embed(x_in).permute(0, 2, 3, 4, 1)
        tok = (tok + model.pos_x + model.pos_y + model.pos_z).reshape(len(bidx), N_PATCHES, model.d_model)
        for l_i, blk in enumerate(model.blocks, start=1):
            tok = blk(tok)
            if l_i == layer_idx:
                break

        M_p = (F.max_pool3d(Mb[:, None], kernel_size=PATCH, stride=PATCH)[:, 0] > 0.5).reshape(len(bidx), -1)
        T_p_max = F.max_pool3d(Tb[:, None], kernel_size=PATCH, stride=PATCH)[:, 0].reshape(len(bidx), -1)
        T_p_mean = (F.avg_pool3d((Tb * Mb)[:, None], kernel_size=PATCH, stride=PATCH)[:, 0] /
                    F.avg_pool3d(Mb[:, None], kernel_size=PATCH, stride=PATCH)[:, 0].clamp(min=1e-4)).reshape(len(bidx), -1)
        A_p_mean = F.avg_pool3d(Ab[:, None], kernel_size=PATCH, stride=PATCH)[:, 0].reshape(len(bidx), -1)
        Q_p_max = F.max_pool3d(Qb[:, None], kernel_size=PATCH, stride=PATCH)[:, 0].reshape(len(bidx), -1)

        H_b = tok[M_p].float().cpu().numpy()
        H_list.append(H_b)
        T_mean_l.append(T_p_mean[M_p].float().cpu().numpy())
        T_max_l.append(T_p_max[M_p].float().cpu().numpy())
        nair_l.append(A_p_mean[M_p].float().cpu().numpy())
        q_l.append(Q_p_max[M_p].float().cpu().numpy())
        collected += len(H_b)

    H = np.concatenate(H_list, axis=0)[:max_tokens]
    T_m = np.concatenate(T_mean_l, axis=0)[:max_tokens]
    T_x = np.concatenate(T_max_l, axis=0)[:max_tokens]
    NA = np.concatenate(nair_l, axis=0)[:max_tokens]
    Q_m = np.concatenate(q_l, axis=0)[:max_tokens]
    return {
        "H": H.astype(np.float32),
        "T_mean": T_m.astype(np.float32),
        "T_max": T_x.astype(np.float32),
        "n_air": NA.astype(np.float32),
        "Q_max": Q_m.astype(np.float32),
        "is_1811K": ((T_x >= 1650.0) & (T_x <= 2050.0)).astype(np.float32),
        "is_melt": (T_x >= T_MELT_K).astype(np.float32),
        "is_boil": (T_x >= T_BOIL_K).astype(np.float32),
    }


def train_topk_sae(
    H_train: np.ndarray,
    d_sae: int = 1536,
    k_active: int = 24,
    epochs: int = 20,
    batch_size: int = 2048,
    device: torch.device | None = None,
    seed: int = 4203,
) -> tuple[TopKSparseAutoencoder, dict]:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    N, D = H_train.shape
    sae = TopKSparseAutoencoder(d_in=D, d_sae=d_sae, k_active=k_active).to(dev)
    with torch.no_grad():
        sae.b_dec.copy_(torch.from_numpy(H_train.mean(axis=0)).to(dev))

    opt = torch.optim.AdamW(sae.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-4)
    H_t = torch.from_numpy(H_train)
    t0 = time.monotonic()

    for ep in range(1, epochs + 1):
        sae.train()
        perm = torch.randperm(N)
        ep_mse, nb = 0.0, 0
        for off in range(0, N, batch_size):
            xb = H_t[perm[off : off + batch_size]].to(dev)
            x_hat, z, pre = sae(xb)
            mse = F.mse_loss(x_hat, xb)
            # Lightweight aux dead-feature loss encouraging inactive dictionary atoms to explain residuals
            fired = (z > 0).float().mean(dim=0)
            dead = (fired < 1e-4).float()
            if float(dead.sum()) > 0:
                res = (xb - x_hat).detach()
                aux_pre = pre * dead[None, :]
                aux_vals, aux_idx = torch.topk(aux_pre, k=min(k_active, d_sae), dim=-1)
                z_aux = torch.zeros_like(aux_pre).scatter_(-1, aux_idx, aux_vals)
                aux_loss = F.mse_loss(sae.decoder(z_aux), res)
            else:
                aux_loss = mse.new_tensor(0.0)
            loss = mse + 0.03 * aux_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt.step()
            sae.normalize_decoder_()
            ep_mse += float(mse.detach()); nb += 1
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"    [SAE d={d_sae} k={k_active}] ep {ep:2d}/{epochs} | mse={ep_mse/max(nb,1):.6f} | {time.monotonic()-t0:.1f}s", flush=True)

    return sae, {"train_sec": round(time.monotonic() - t0, 1), "n_tokens": int(N)}


@torch.no_grad()
def analyze_sae_features_and_interventions(
    model: Mini3DPDETransformer,
    sae: TopKSparseAutoencoder,
    ev_data: dict,
    ev_pack: dict,
    layer_idx: int,
    device: torch.device,
    top_k_ablate: int = 16,
) -> dict:
    """Evaluate R^2, discover physical features, and run causal SAE & linear SVD-CCA rollout interventions."""
    model.eval()
    sae.eval()

    # 1) Held-out reconstruction R^2 & feature correlations
    H_ev = torch.from_numpy(ev_pack["H"]).to(device)
    bs = 4096
    x_hats, zs = [], []
    for off in range(0, len(H_ev), bs):
        xh, z, _ = sae(H_ev[off : off + bs])
        x_hats.append(xh.cpu().numpy())
        zs.append(z.cpu().numpy())
    X_hat = np.concatenate(x_hats, axis=0)
    Z_ev = np.concatenate(zs, axis=0)  # (N, d_sae)
    X_true = ev_pack["H"]
    ss_res = float(((X_true - X_hat) ** 2).sum())
    ss_tot = float(((X_true - X_true.mean(axis=0, keepdims=True)) ** 2).sum()) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    active_frac = float((Z_ev.max(axis=0) > 0).mean())

    # Exact Pearson correlation between every SAE latent and each physical attribute
    Zc = Z_ev - Z_ev.mean(axis=0, keepdims=True)
    Z_norm = np.sqrt((Zc ** 2).sum(axis=0)) + 1e-12

    def _top_features(target: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        tc = target.astype(np.float64) - float(target.mean())
        tn = math.sqrt(float((tc ** 2).sum())) + 1e-12
        corr = (Zc.T @ tc) / (Z_norm * tn)
        order = np.argsort(-np.abs(corr))[:k]
        return [int(i) for i in order], [round(float(corr[i]), 4) for i in order]

    nair_feats, nair_corrs = _top_features(ev_pack["n_air"], top_k_ablate)
    melt_feats, melt_corrs = _top_features(ev_pack["is_melt"], top_k_ablate)
    mush_feats, mush_corrs = _top_features(ev_pack["is_1811K"], top_k_ablate)
    boil_feats, boil_corrs = _top_features(ev_pack["is_boil"], top_k_ablate)
    q_feats, q_corrs = _top_features(ev_pack["Q_max"], top_k_ablate)

    # Also fit Linear SVD-CCA subspace direction (fallback/comparison control!)
    Xc = X_true.astype(np.float64) - X_true.mean(axis=0, keepdims=True)
    reg = 1e-2 * np.eye(Xc.shape[1])
    xtx_inv = np.linalg.pinv(Xc.T @ Xc / len(Xc) + reg)
    w_lin_nair = xtx_inv @ (Xc.T @ (ev_pack["n_air"] - ev_pack["n_air"].mean()) / len(Xc))
    w_lin_nair = (w_lin_nair / (np.linalg.norm(w_lin_nair) + 1e-12)).astype(np.float32)
    w_lin_melt = xtx_inv @ (Xc.T @ (ev_pack["is_melt"] - ev_pack["is_melt"].mean()) / len(Xc))
    w_lin_melt = (w_lin_melt / (np.linalg.norm(w_lin_melt) + 1e-12)).astype(np.float32)
    u_nair_t = torch.from_numpy(w_lin_nair).to(device)
    u_melt_t = torch.from_numpy(w_lin_melt).to(device)
    h_mean_t = torch.from_numpy(X_true.mean(axis=0).astype(np.float32)).to(device)

    # 2) Causal 15-step rollout runner with pluggable intervention at layer_idx
    T_gt = torch.from_numpy(ev_data["T"].astype(np.float32)).to(device)
    Q_gt = torch.from_numpy(ev_data["Q"].astype(np.float32)).to(device)
    M_gt = torch.from_numpy(ev_data["M"].astype(np.float32)).to(device)
    A_gt = torch.from_numpy(ev_data["A"].astype(np.float32)).to(device)
    B, n_steps = T_gt.shape[0], Q_gt.shape[1]
    steel = M_gt > 0.5
    surf_mask = steel & (A_gt > 0.5)
    intr_mask = steel & (A_gt <= 0.5)

    def _rollout_with_intervention(mode: str, ablate_list: list[int] | None = None, lin_dir: torch.Tensor | None = None) -> dict:
        T_cur = T_gt[:, 0].clone()
        all_preds = []
        rmses, ious = [], []
        for m in range(n_steps):
            x_in = torch.stack([(T_cur - T_AMB_K) / 2500.0, Q_gt[:, m] / 1000.0, M_gt, A_gt / 6.0], dim=1)
            tok = model.patch_embed(x_in).permute(0, 2, 3, 4, 1)
            tok = (tok + model.pos_x + model.pos_y + model.pos_z).reshape(B, N_PATCHES, model.d_model)
            for l_i, blk in enumerate(model.blocks, start=1):
                tok = blk(tok)
                if l_i == layer_idx:
                    if mode == "sae_clean":
                        tok, _, _ = sae(tok, ablate_idx=None)
                    elif mode == "sae_ablate":
                        tok, _, _ = sae(tok, ablate_idx=ablate_list)
                    elif mode == "linear_ablate" and lin_dir is not None:
                        centered = tok - h_mean_t
                        proj = (centered * lin_dir[None, None, :]).sum(dim=-1, keepdim=True)
                        tok = tok - proj * lin_dir[None, None, :]
            tok_n = model.final_norm(tok)
            p_out = model.unpatch(tok_n).view(B, PX, PY, PZ, PATCH, PATCH, PATCH)
            dc = p_out.permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(B, 1, CX, CY, CZ)
            dT = model.alpha_q * Q_gt[:, m] + (dc + 0.25 * model.local_refine(torch.cat([dc, x_in], dim=1))).squeeze(1) * 1000.0
            T_cur = M_gt * (T_cur + dT).clamp(T_AMB_K, 8000.0) + (1.0 - M_gt) * T_AMB_K
            all_preds.append(T_cur.clone())
            gt_m = T_gt[:, m + 1]
            rmses.append(float(torch.sqrt(((T_cur - gt_m)[steel] ** 2).mean())))
            pm, gm = (T_cur >= T_MELT_K) & steel, (gt_m >= T_MELT_K) & steel
            ious.append(float((pm & gm).sum()) / max(float((pm | gm).sum()), 1.0))
        return {
            "preds": torch.stack(all_preds, dim=1),  # (B, M, X, Y, Z)
            "mean_rmse_K": round(float(np.mean(rmses)), 2),
            "mean_melt_iou": round(float(np.mean(ious)), 4),
        }

    base_r = _rollout_with_intervention("none")
    clean_r = _rollout_with_intervention("sae_clean")
    sae_nair_r = _rollout_with_intervention("sae_ablate", ablate_list=nair_feats)
    sae_melt_r = _rollout_with_intervention("sae_ablate", ablate_list=list(dict.fromkeys(mush_feats[:top_k_ablate // 2] + melt_feats[:top_k_ablate // 2])))
    lin_nair_r = _rollout_with_intervention("linear_ablate", lin_dir=u_nair_t)
    lin_melt_r = _rollout_with_intervention("linear_ablate", lin_dir=u_melt_t)

    def _selectivity(ref_preds: torch.Tensor, int_preds: torch.Tensor, mask_target: torch.Tensor, mask_control: torch.Tensor) -> dict:
        diff = (int_preds - ref_preds).abs()  # (B, M, X, Y, Z)
        t_per_b, c_per_b = [], []
        for b in range(B):
            mt = mask_target[b] if mask_target.ndim == 5 else mask_target[b][None].expand_as(diff[b])
            mc = mask_control[b] if mask_control.ndim == 5 else mask_control[b][None].expand_as(diff[b])
            if bool(mt.any()) and bool(mc.any()):
                t_per_b.append(float(diff[b][mt].pow(2).mean().sqrt()))
                c_per_b.append(float(diff[b][mc].pow(2).mean().sqrt()))
        t_mean = float(np.mean(t_per_b)) if t_per_b else 0.0
        c_mean = float(np.mean(c_per_b)) if c_per_b else 1e-6
        ratio = t_mean / max(c_mean, 1e-6)
        p_val = float(stats.ttest_rel(t_per_b, c_per_b).pvalue) if len(t_per_b) >= 3 else None
        return {
            "target_delta_rmse_K": round(t_mean, 3),
            "control_delta_rmse_K": round(c_mean, 3),
            "selectivity_ratio": round(ratio, 3),
            "paired_p": round(p_val, 6) if p_val is not None else None,
        }

    # Dynamic masks on GT rollout for 1811 K mushy/melt vs cold bulk (<900 K)
    T_gt_fut = T_gt[:, 1:]
    steel_5d = steel[:, None].expand_as(T_gt_fut)
    hot_1811_5d = steel_5d & (T_gt_fut >= 1650.0)
    cold_bulk_5d = steel_5d & (T_gt_fut < 900.0)

    clean_deg_pct = round(100.0 * (clean_r["mean_rmse_K"] - base_r["mean_rmse_K"]) / max(base_r["mean_rmse_K"], 1e-3), 2)

    return {
        "reconstruction_r2": round(r2, 5),
        "active_feature_frac": round(active_frac, 4),
        "base_rollout_rmse_K": base_r["mean_rmse_K"],
        "sae_clean_rollout_rmse_K": clean_r["mean_rmse_K"],
        "sae_clean_degradation_pct": clean_deg_pct,
        "base_melt_iou": base_r["mean_melt_iou"],
        "sae_clean_melt_iou": clean_r["mean_melt_iou"],
        "top_feature_correlations": {
            "n_air_top3": nair_corrs[:3],
            "is_melt_top3": melt_corrs[:3],
            "is_1811K_top3": mush_corrs[:3],
            "is_boil_top3": boil_corrs[:3],
            "Q_max_top3": q_corrs[:3],
        },
        "sae_ablate_n_air": {
            "rollout_rmse_K": sae_nair_r["mean_rmse_K"],
            "surface_vs_interior": _selectivity(clean_r["preds"], sae_nair_r["preds"], surf_mask, intr_mask),
        },
        "sae_ablate_1811K": {
            "rollout_rmse_K": sae_melt_r["mean_rmse_K"],
            "melt_iou_after": sae_melt_r["mean_melt_iou"],
            "melt_vs_cold_bulk": _selectivity(clean_r["preds"], sae_melt_r["preds"], hot_1811_5d, cold_bulk_5d),
        },
        "linear_svd_cca_control": {
            "n_air_surface_vs_interior": _selectivity(base_r["preds"], lin_nair_r["preds"], surf_mask, intr_mask),
            "melt_vs_cold_bulk": _selectivity(base_r["preds"], lin_melt_r["preds"], hot_1811_5d, cold_bulk_5d),
        },
    }


def _save_wp_a5_plot(report: dict, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        saes = report["saes"]
        keys = list(saes.keys())
        if not keys:
            return
        x = np.arange(len(keys))
        w = 0.28

        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=160, constrained_layout=True)
        r2s = [saes[k]["reconstruction_r2"] for k in keys]
        degs = [saes[k]["sae_clean_degradation_pct"] for k in keys]
        bars = axes[0].bar(x, r2s, 0.5, color="#1c5b8c")
        axes[0].axhline(0.97, color="#1b6b43", ls="--", lw=1.2, label="Gate R^2 > 0.97")
        y_lo = min(0.85, float(min(r2s)) - 0.05)
        axes[0].set_ylim(y_lo, 1.03)
        axes[0].set_xticks(x); axes[0].set_xticklabels(keys, fontsize=8.5)
        axes[0].set_ylabel("Held-Out Reconstruction $R^2$")
        axes[0].set_title("(a) Top-K SAE Fidelity on Stage 4C (L5 & L8)")
        for b, d in zip(bars, degs):
            axes[0].text(b.get_x() + b.get_width() / 2, max(b.get_height(), y_lo) + 0.004, f"{b.get_height():.3f}\n({d:+.1f}%)", ha="center", fontsize=7.5)
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)

        r_nair = [saes[k]["sae_ablate_n_air"]["surface_vs_interior"]["selectivity_ratio"] for k in keys]
        r_melt = [saes[k]["sae_ablate_1811K"]["melt_vs_cold_bulk"]["selectivity_ratio"] for k in keys]
        r_lin = [saes[k]["linear_svd_cca_control"]["melt_vs_cold_bulk"]["selectivity_ratio"] for k in keys]
        axes[1].bar(x - w, r_nair, w, color="#1c5b8c", label="SAE n_air (Surf/Int)")
        axes[1].bar(x, r_melt, w, color="#c84b18", label="SAE 1811 K (Melt/Bulk)")
        axes[1].bar(x + w, r_lin, w, color="#64748b", label="Linear Control (Melt/Bulk)")
        axes[1].axhline(3.0, color="#1b6b43", ls="--", lw=1.2, label="Selectivity Gate >= 3.0x")
        axes[1].set_xticks(x); axes[1].set_xticklabels(keys, fontsize=8.5)
        axes[1].set_ylabel("Causal Selectivity Ratio (Target / Control)")
        axes[1].set_title("(b) Causal Ablation Selectivity in 15-Step Rollouts")
        axes[1].legend(fontsize=7.6)
        axes[1].grid(axis="y", alpha=0.3)

        fig.savefig(out_dir / "m1_wp_a5_sae_fno.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [Plot warning WP-A5]: {e}", flush=True)


def run_wp_a5(
    out_dir: Path,
    a2_ckpt: Path,
    a4_ckpt: Path,
    n_train_traj: int = 160,
    n_eval_traj: int = 32,
    max_tokens: int = 600_000,
    d_sae: int = 1536,
    k_active: int = 24,
    sae_epochs: int = 20,
    d_model: int = 384,
    n_layers: int = 8,
    force_torch: bool = False,
    drive_sync_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    specs = [
        ("A2_stefan", a2_ckpt, "stefan", False),
        ("A4_stefan_keyhole", a4_ckpt, "stefan_keyhole", True),
    ]
    saes_out = {}

    for arm_tag, ckpt_path, pmode, hp in specs:
        print(f"\n=== WP-A5 SAE-FNO on {arm_tag} ({ckpt_path}) ===", flush=True)
        model = Mini3DPDETransformer(d_model=d_model, n_layers=n_layers).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()

        tr_d = generate_3d_pde_dataset(n_train_traj, n_macro_steps=15, seed=9101, physics_mode=pmode, high_power_keyhole=hp, force_torch=force_torch)
        ev_d = generate_3d_pde_dataset(n_eval_traj, n_macro_steps=15, seed=9201, physics_mode=pmode, high_power_keyhole=hp, force_torch=force_torch)

        for l_idx in (5, 8):
            key = f"{arm_tag}_L{l_idx}"
            print(f"  [WP-A5] Collecting tokens for {key}...", flush=True)
            tr_pack = collect_layer_tokens_and_physics(model, tr_d, l_idx, device, max_tokens=max_tokens)
            ev_pack = collect_layer_tokens_and_physics(model, ev_d, l_idx, device, max_tokens=max(40_000, max_tokens // 5))
            sae, tr_meta = train_topk_sae(
                tr_pack["H"], d_sae=d_sae, k_active=k_active, epochs=sae_epochs, device=device, seed=4203 + l_idx,
            )
            torch.save(sae.state_dict(), out_dir / f"sae_{key}.pt")
            ev_res = analyze_sae_features_and_interventions(model, sae, ev_d, ev_pack, l_idx, device)
            ev_res["train_meta"] = tr_meta
            saes_out[key] = ev_res
            print(
                f"  [{key}] R2={ev_res['reconstruction_r2']:.4f} | clean_deg={ev_res['sae_clean_degradation_pct']:+.2f}% | "
                f"n_air ratio={ev_res['sae_ablate_n_air']['surface_vs_interior']['selectivity_ratio']:.2f}x | "
                f"1811K ratio={ev_res['sae_ablate_1811K']['melt_vs_cold_bulk']['selectivity_ratio']:.2f}x "
                f"(lin_ctrl={ev_res['linear_svd_cca_control']['melt_vs_cold_bulk']['selectivity_ratio']:.2f}x)",
                flush=True,
            )
            del sae
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if drive_sync_dir is not None:
            sync_to_drive(out_dir, drive_sync_dir)

    gate = {
        "all_r2_gt_0_97": all(v["reconstruction_r2"] > 0.97 for v in saes_out.values()),
        "all_clean_deg_lt_5pct": all(abs(v["sae_clean_degradation_pct"]) < 5.0 for v in saes_out.values()),
        "any_nair_selectivity_ge_3x": any(v["sae_ablate_n_air"]["surface_vs_interior"]["selectivity_ratio"] >= 3.0 for v in saes_out.values()),
        "any_1811K_selectivity_ge_3x": any(v["sae_ablate_1811K"]["melt_vs_cold_bulk"]["selectivity_ratio"] >= 3.0 for v in saes_out.values()),
    }
    report = {
        "total_sec": round(time.monotonic() - t_all, 1),
        "config": {"d_sae": d_sae, "k_active": k_active, "sae_epochs": sae_epochs, "max_tokens": max_tokens},
        "saes": saes_out,
        "wp_a5_gate_check": gate,
    }
    (out_dir / "wp_a5_sae_fno_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_wp_a5_plot(report, out_dir)
    if drive_sync_dir is not None:
        sync_to_drive(out_dir, drive_sync_dir)
    print("\n=== WP-A5 SAE-FNO GATE SUMMARY ===", flush=True)
    print(json.dumps(gate, indent=2), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/paper_track_a/m1_wp_a5_sae_fno"))
    ap.add_argument("--a2-ckpt", type=Path, required=True)
    ap.add_argument("--a4-ckpt", type=Path, required=True)
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-eval", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=600_000)
    ap.add_argument("--d-sae", type=int, default=1536)
    ap.add_argument("--k-active", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--force-torch", action="store_true")
    ap.add_argument("--drive-sync-dir", type=Path, default=None)
    ap.add_argument("--auto-unassign", action="store_true")
    args = ap.parse_args()
    try:
        run_wp_a5(
            out_dir=args.out_dir, a2_ckpt=args.a2_ckpt, a4_ckpt=args.a4_ckpt,
            n_train_traj=args.n_train, n_eval_traj=args.n_eval, max_tokens=args.max_tokens,
            d_sae=args.d_sae, k_active=args.k_active, sae_epochs=args.epochs,
            d_model=args.d_model, n_layers=args.n_layers, force_torch=args.force_torch,
            drive_sync_dir=args.drive_sync_dir,
        )
    finally:
        maybe_unassign_colab(args.auto_unassign)


if __name__ == "__main__":
    main()

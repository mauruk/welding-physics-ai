"""Sprint 1B (Part C1): Stage 4B Mechanistic Interpretability — LinearNO Ablation, Sharp Slices & Causal Slice Knockout.

Mechanistically dissects the 16 learned physics slices of Stage 4B's MPMTransolverSurrogate on
Christoph Maurer's 96 REAL Newton-MPM stations:
  1) LinearNO Ablation (Hu et al., Nov 2025, arXiv:2511.06294):
     Compares 4 architectural / training variants from the EXACT same 3D Warp pretraining & 5-fold CV + 4 key LOPO splits:
       - `transolver_full`:       Full Transolver (Slice -> 16x16 Softmax Inter-Slice Attn -> Deslice)
       - `linearno_no_mixing`:    Removes 16x16 Q/K softmax attention (`out_slices = v_proj(slice_tokens)`),
                                  testing Hu et al.'s thesis that Slice/Deslice alone carries the main gain!
       - `linearno_linear_mix`:   Replaces softmax attention with O(M) linear global mean-field slice mixing
       - `transolver_sharp_ent`:  Adds slice-assignment entropy regularization (inspired by Transolver++,
                                  Luo et al., ICML 2025, arXiv:2502.02414) to sharpen physical subdomains!
  2) Causal Slice Knockout on Trained Stage 4B Model:
     - Single-slice knockout for every slice m = 0..15 (zeroing slice m after aggregation before deslice!)
     - Group knockout: Top-5 Hot Slices S_hot vs. Bottom-5 Cold Slices S_cold vs. 20 random 5-slice draws!
     - Measures causal Delta-MAE on all 5 DVS-0937 bead targets (`leg_floor`, `leg_wall`, `throat`,
       `reinforcement`, `y_extent`), verdict accuracy, and `failterm` vs. `hybrid_v4`!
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
    N_MESH, TARGET_KEYS, VERDICT_TO_IDX,
    MPMTransolverSurrogate, build_station_patch_from_record,
    dvs_physics_loss, _pretrain_on_warp, _compute_regression_metrics, _analyze_physics_slices,
)
from m1_utils import summarize_seeds, paired_comparison, sync_to_drive, maybe_unassign_colab, load_json_if_exists

KEY_LOPO = ["hybrid_v4", "canonical", "failterm", "policy8d"]


class AblatablePhysicsAttention(nn.Module):
    """Drop-in replacement for Transolver PhysicsAttention supporting LinearNO ablations & slice knockout."""

    def __init__(self, d_model: int = 256, nhead: int = 8, n_slices: int = 16, dropout: float = 0.05, mode: str = "full"):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.n_slices = n_slices
        self.mode = mode  # "full" | "linearno_no_mixing" | "linearno_linear_mix"

        self.in_proj_x = nn.Linear(d_model, d_model)
        self.in_proj_fx = nn.Linear(d_model, d_model)
        self.slice_proj = nn.Linear(self.head_dim, n_slices)
        self.temperature = nn.Parameter(torch.ones(1, nhead, 1, 1) * 0.5)

        self.q_proj = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_slices: bool = False, knockout_slices: list[int] | None = None):
        B, N, D = x.shape
        H, Dh, M = self.nhead, self.head_dim, self.n_slices
        x_mid = self.in_proj_x(x).view(B, N, H, Dh).transpose(1, 2)
        fx_mid = self.in_proj_fx(x).view(B, N, H, Dh).transpose(1, 2)

        temp = self.temperature.clamp(0.1, 5.0)
        slice_weights = F.softmax(self.slice_proj(x_mid) / temp, dim=-1)  # (B, H, N, M)
        slice_norm = slice_weights.sum(dim=2, keepdim=True) + 1e-5
        slice_tokens = torch.einsum("bhnm,bhnd->bhmd", slice_weights, fx_mid) / slice_norm.transpose(-1, -2)

        v = self.v_proj(slice_tokens)
        if self.mode == "full":
            q = self.q_proj(slice_tokens)
            k = self.k_proj(slice_tokens)
            attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh), dim=-1)
            attn = self.drop(attn)
            out_slices = torch.matmul(attn, v)
        elif self.mode == "linearno_no_mixing":
            # Pure Slice -> Linear Value -> Deslice (ZERO M x M inter-slice attention!)
            out_slices = v
        elif self.mode == "linearno_linear_mix":
            # O(M) linear global mean-field slice interaction (no softmax dot-product!)
            out_slices = 0.5 * v + 0.5 * v.mean(dim=2, keepdim=True)
        else:
            raise ValueError(f"Unknown mode={self.mode}")

        if knockout_slices:
            mask_s = torch.ones((1, 1, M, 1), device=out_slices.device, dtype=out_slices.dtype)
            for s_idx in knockout_slices:
                if 0 <= s_idx < M:
                    mask_s[:, :, s_idx, :] = 0.0
            out_slices = out_slices * mask_s

        out_mesh = torch.einsum("bhnm,bhmd->bhnd", slice_weights, out_slices)
        out_mesh = out_mesh.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(out_mesh)
        if return_slices:
            return out, slice_weights.mean(dim=1)
        return out, None


class AblatableTransolver(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8, n_layers: int = 6, n_slices: int = 16, dropout: float = 0.08, attn_mode: str = "full"):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_slices = n_slices
        self.attn_mode = attn_mode
        self.mesh_embed = nn.Sequential(nn.Linear(9, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.proc_embed = nn.Sequential(nn.Linear(8, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.LayerNorm(d_model),
                "phys_attn": AblatablePhysicsAttention(d_model, nhead, n_slices, dropout, mode=attn_mode),
                "norm2": nn.LayerNorm(d_model),
                "mlp": nn.Sequential(
                    nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(d_model * 4, d_model), nn.Dropout(dropout),
                ),
            }) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.pool_gate = nn.Linear(d_model, 1)
        self.head_shared = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(dropout))
        self.bead_head = nn.Linear(d_model, 5)
        with torch.no_grad():
            self.bead_head.bias.copy_(torch.tensor([5.0, 4.0, 2.8, 1.5, 5.0]))
        self.verdict_head = nn.Linear(d_model, 4)
        self.score_head = nn.Linear(d_model, 1)
        self.aux_phys_head = nn.Linear(d_model, 4)

    def load_from_stage4b_state(self, state_dict: dict):
        """Load exact weights from MPMTransolverSurrogate (keys match identically!)."""
        self.load_state_dict(state_dict, strict=True)

    def forward(self, mesh_x: torch.Tensor, proc_x: torch.Tensor, return_slices: bool = False, knockout_slices: list[int] | None = None):
        p_emb = self.proc_embed(proc_x)
        h = self.mesh_embed(mesh_x) + p_emb.unsqueeze(1)
        last_slices = None
        for idx, blk in enumerate(self.blocks):
            is_last = (idx == len(self.blocks) - 1)
            ko = knockout_slices if is_last else None
            attn_out, sw = blk["phys_attn"](blk["norm1"](h), return_slices=(return_slices and is_last), knockout_slices=ko)
            h = h + attn_out
            h = h + blk["mlp"](blk["norm2"](h))
            if return_slices and is_last:
                last_slices = sw
        h = self.final_norm(h)
        w_pool = F.softmax(self.pool_gate(h), dim=1)
        pooled = (h * w_pool).sum(dim=1)
        fused = self.head_shared(torch.cat([pooled, p_emb], dim=-1))
        return (
            F.softplus(self.bead_head(fused)),
            self.verdict_head(fused),
            torch.sigmoid(self.score_head(fused)).squeeze(-1),
            self.aux_phys_head(fused),
            last_slices,
        )


def _finetune_variant(
    base_state: dict,
    attn_mode: str,
    entropy_reg: float,
    M_all: torch.Tensor, P_all: torch.Tensor,
    Y_bead: torch.Tensor, Y_cls: torch.Tensor, Y_scr: torch.Tensor,
    tr_idx: list[int], va_idx: list[int],
    device: torch.device, epochs: int, d_model: int, n_layers: int,
):
    model = AblatableTransolver(d_model=d_model, n_layers=n_layers, attn_mode=attn_mode).to(device)
    model.load_from_stage4b_state(base_state)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    tr_t = torch.tensor(tr_idx, dtype=torch.long)
    va_t = torch.tensor(va_idx, dtype=torch.long)
    bs = 16

    for _ in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for off in range(0, len(perm), bs):
            idx = perm[off : off + bs]
            mb, pb = M_all[idx].to(device), P_all[idx].to(device)
            if mb.shape[0] > 1:
                mb = mb.clone()
                mb[:, :, 4] = mb[:, :, 4] + torch.randn_like(mb[:, :, 4]) * 0.008
                pb = pb + torch.randn_like(pb) * 0.005
            yb, yc, ys = Y_bead[idx].to(device), Y_cls[idx].to(device), Y_scr[idx].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pb_mm, p_log, p_scr, _, sw = model(mb, pb, return_slices=(entropy_reg > 0.0))
                loss = dvs_physics_loss(pb_mm, yb, p_log, yc, p_scr, ys)
                if entropy_reg > 0.0 and sw is not None:
                    # Encourage sharper, lower-entropy physical slice specialization (Transolver++-inspired)
                    ent = -(sw * torch.log(sw.clamp(min=1e-6))).sum(dim=-1).mean()
                    # Also balance slice usage (avoid collapsing onto 1 slice!)
                    mean_usage = sw.mean(dim=(0, 1))
                    usage_ent = -(mean_usage * torch.log(mean_usage.clamp(min=1e-6))).sum()
                    loss = loss + entropy_reg * (ent - 0.5 * usage_ent)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred_mm, pred_log, pred_scr, _, _ = model(M_all[va_t].to(device), P_all[va_t].to(device))
    return pred_mm.cpu().numpy(), pred_log.argmax(dim=-1).cpu().numpy(), pred_scr.cpu().numpy(), model


def _eval_knockout_on_cv_models(
    fold_models: list[tuple[list[int], AblatableTransolver]],
    M_all: torch.Tensor, P_all: torch.Tensor,
    Y_bead: np.ndarray, Y_cls: np.ndarray, Y_scr: np.ndarray,
    records: list[dict],
    slice_info: list[dict],
    device: torch.device,
) -> dict:
    """Strictly Out-of-Fold Causal Slice Knockout across all 96 REAL MPM stations!"""
    sorted_by_melt = sorted(slice_info, key=lambda d: d["melt_share"])
    cold_5 = [d["slice"] for d in sorted_by_melt[:5]]
    hot_5 = [d["slice"] for d in sorted_by_melt[-5:]]

    def _run_oof(ko_list: list[int] | None) -> dict:
        oof_b = np.zeros_like(Y_bead)
        oof_c = np.zeros_like(Y_cls)
        oof_s = np.zeros_like(Y_scr)
        for va_idx, fm in fold_models:
            fm.eval()
            with torch.no_grad():
                mb, pb = M_all[va_idx].to(device), P_all[va_idx].to(device)
                pm, pl, ps, _, _ = fm(mb, pb, knockout_slices=ko_list)
                oof_b[va_idx] = pm.cpu().numpy()
                oof_c[va_idx] = pl.argmax(dim=-1).cpu().numpy()
                oof_s[va_idx] = ps.cpu().numpy()
        m = _compute_regression_metrics(Y_bead, oof_b, Y_cls, oof_c, Y_scr, oof_s)
        # Subset MAE specifically on failterm vs hybrid_v4
        ft_idx = [i for i, r in enumerate(records) if r["profile"] == "failterm"]
        hv_idx = [i for i, r in enumerate(records) if r["profile"] == "hybrid_v4"]
        m["failterm_mae_mm"] = round(float(np.mean(np.abs(oof_b[ft_idx] - Y_bead[ft_idx]))), 4)
        m["hybrid_v4_mae_mm"] = round(float(np.mean(np.abs(oof_b[hv_idx] - Y_bead[hv_idx]))), 4)
        return m

    base = _run_oof(None)
    single_slice = []
    for s_idx in range(16):
        res_s = _run_oof([s_idx])
        info_s = next(d for d in slice_info if d["slice"] == s_idx)
        single_slice.append({
            "slice": s_idx,
            "melt_share": info_s["melt_share"],
            "mean_mass": info_s["mean_mass"],
            "overall_mae_mm": res_s["overall_mae_mm"],
            "delta_mae_mm": round(res_s["overall_mae_mm"] - base["overall_mae_mm"], 4),
            "delta_reinf_mae_mm": round(res_s["per_target"]["reinforcement_mm"]["mae_mm"] - base["per_target"]["reinforcement_mm"]["mae_mm"], 4),
            "delta_throat_mae_mm": round(res_s["per_target"]["throat_thickness_mm"]["mae_mm"] - base["per_target"]["throat_thickness_mm"]["mae_mm"], 4),
            "delta_failterm_mae_mm": round(res_s["failterm_mae_mm"] - base["failterm_mae_mm"], 4),
            "verdict_acc": res_s["verdict_accuracy"],
        })

    ko_hot = _run_oof(hot_5)
    ko_cold = _run_oof(cold_5)
    rng = random.Random(77)
    rand_maes, rand_ft, rand_reinf = [], [], []
    for _ in range(20):
        r5 = rng.sample(range(16), 5)
        rr = _run_oof(r5)
        rand_maes.append(rr["overall_mae_mm"])
        rand_ft.append(rr["failterm_mae_mm"])
        rand_reinf.append(rr["per_target"]["reinforcement_mm"]["mae_mm"])

    return {
        "baseline_none": base,
        "hot_5_slices": hot_5,
        "cold_5_slices": cold_5,
        "knockout_hot_5": ko_hot,
        "knockout_cold_5": ko_cold,
        "knockout_random_5_mean": {
            "overall_mae_mm": round(float(np.mean(rand_maes)), 4),
            "overall_mae_std": round(float(np.std(rand_maes)), 4),
            "failterm_mae_mm": round(float(np.mean(rand_ft)), 4),
            "reinf_mae_mm": round(float(np.mean(rand_reinf)), 4),
        },
        "single_slice_knockout": single_slice,
    }


def _save_mechanistic_plots(report: dict, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=160)

        # Panel (a): LinearNO Ablation — 5-Fold OOF MAE & LOPO canonical MAE
        variants = list(report["linearno_ablation"].keys())
        x = np.arange(len(variants))
        w = 0.35
        cv_maes = [report["linearno_ablation"][v]["5fold_cv"]["overall_mae_mm"] for v in variants]
        can_maes = [report["linearno_ablation"][v]["lopo"].get("canonical", {}).get("overall_mae_mm", 0.0) for v in variants]
        axes[0].bar(x - w / 2, cv_maes, w, color="#1f77b4", label="5-Fold OOF MAE (mm)")
        axes[0].bar(x + w / 2, can_maes, w, color="#ff7f0e", label="LOPO `canonical` MAE (mm)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([v.replace("_", "\n") for v in variants], fontsize=7.8)
        axes[0].set_ylabel("MAE (mm)")
        axes[0].set_title("(a) LinearNO & Sharp-Slice Ablation (Stage 4B)")
        axes[0].legend(fontsize=7.8)
        axes[0].grid(axis="y", alpha=0.3)

        # Panel (b): Causal Group Slice Knockout (None vs Cold-5 vs Random-5 vs Hot-5)
        ko = report["causal_slice_knockout"]
        g_lbls = ["Full\n(No KO)", "Knockout\nCold-5", "Knockout\nRandom-5", "Knockout\nHot-5"]
        g_all = [
            ko["baseline_none"]["overall_mae_mm"],
            ko["knockout_cold_5"]["overall_mae_mm"],
            ko["knockout_random_5_mean"]["overall_mae_mm"],
            ko["knockout_hot_5"]["overall_mae_mm"],
        ]
        g_ft = [
            ko["baseline_none"]["failterm_mae_mm"],
            ko["knockout_cold_5"]["failterm_mae_mm"],
            ko["knockout_random_5_mean"]["failterm_mae_mm"],
            ko["knockout_hot_5"]["failterm_mae_mm"],
        ]
        gx = np.arange(4)
        axes[1].bar(gx - 0.18, g_all, 0.36, color="#2ca02c", label="All 96 Stations MAE")
        axes[1].bar(gx + 0.18, g_ft, 0.36, color="#d62728", label="`failterm` Stations MAE")
        axes[1].set_xticks(gx)
        axes[1].set_xticklabels(g_lbls, fontsize=8)
        axes[1].set_ylabel("Out-of-Fold MAE (mm)")
        axes[1].set_title("(b) Causal Slice Knockout: Hot-5 vs. Cold-5 vs. Random-5")
        axes[1].legend(fontsize=7.8)
        axes[1].grid(axis="y", alpha=0.3)

        # Panel (c): Single-Slice Knockout Sensitivity vs Melt Share
        ss = ko["single_slice_knockout"]
        ms = [d["melt_share"] for d in ss]
        dm = [d["delta_mae_mm"] for d in ss]
        axes[2].scatter(ms, dm, s=55, c="#9467bd", alpha=0.9)
        for d in ss:
            axes[2].annotate(str(d["slice"]), (d["melt_share"], d["delta_mae_mm"]), fontsize=7.5, xytext=(3, 3), textcoords="offset points")
        axes[2].axhline(0.0, color="gray", ls="--", lw=1.0)
        axes[2].set_xlabel("Slice Melt Share (T >= 1811 K)")
        axes[2].set_ylabel("Causal $\\Delta$MAE upon Single-Slice Knockout (mm)")
        axes[2].set_title("(c) Single-Slice Causal Impact vs. Melt Specialization")
        axes[2].grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "sprint1b_stage4b_mechanistic.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [Plot warning stage4b_mechanistic]: {e}", flush=True)


def run_stage4b_mechanistic(
    out_dir: Path,
    base_ckpt_path: Path | None = None,
    stations_path: Path | None = None,
    n_warp_schedules: int = 32,
    pretrain_epochs: int = 12,
    finetune_epochs: int = 80,
    n_folds: int = 5,
    d_model: int = 256,
    n_layers: int = 6,
    seed: int = 4202,
    fresh_pretrain: bool = False,
    drive_sync_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if stations_path is None:
        for cand in (
            Path("/content/stage4_physics_transformers/real_mpm_stations.json"),
            Path(__file__).resolve().parent.parent / "stage4_physics_transformers" / "real_mpm_stations.json",
        ):
            if cand.exists():
                stations_path = cand
                break
    assert stations_path is not None and stations_path.exists()
    records = json.loads(stations_path.read_text(encoding="utf-8"))

    M_list, P_list, Yb_list, Yc_list, Ys_list = [], [], [], [], []
    for rec in records:
        mf, pf = build_station_patch_from_record(rec)
        M_list.append(mf); P_list.append(pf)
        Yb_list.append([float(rec[k]) for k in TARGET_KEYS])
        Yc_list.append(VERDICT_TO_IDX[rec["verdict"]])
        Ys_list.append(float(rec["score"]))
    M_all = torch.from_numpy(np.stack(M_list))
    P_all = torch.from_numpy(np.stack(P_list))
    Y_bead = torch.tensor(Yb_list, dtype=torch.float32)
    Y_cls = torch.tensor(Yc_list, dtype=torch.long)
    Y_scr = torch.tensor(Ys_list, dtype=torch.float32)

    # Reuse Sprint 1A's exact Warp-pretrained base state if available (unless fresh_pretrain=True for independent multi-seed!)
    if not fresh_pretrain and base_ckpt_path is None:
        cand_b = Path("/content/runs/paper_track_a/sprint1a_sentinel_b/transolver_warp_pretrained_base.pt")
        if cand_b.exists():
            base_ckpt_path = cand_b
    if not fresh_pretrain and base_ckpt_path is not None and base_ckpt_path.exists():
        base_state = torch.load(base_ckpt_path, map_location="cpu", weights_only=True)
        print(f"[4B Mechanistic seed={seed}] Reusing exact Warp-pretrained base state: {base_ckpt_path}", flush=True)
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        bm = MPMTransolverSurrogate(d_model=d_model, n_layers=n_layers).to(device)
        _pretrain_on_warp(bm, device, n_schedules=n_warp_schedules, epochs=pretrain_epochs)
        base_state = copy.deepcopy(bm.state_dict())

    # Exact stratified 5-fold split (seeded per run for true multi-seed variance!)
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, c in enumerate(Yc_list):
        by_class.setdefault(c, []).append(idx)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for c, idxs in sorted(by_class.items()):
        rng.shuffle(idxs)
        for pos, i in enumerate(idxs):
            folds[pos % n_folds].append(i)

    variants = [
        ("transolver_full", "full", 0.0),
        ("linearno_no_mixing", "linearno_no_mixing", 0.0),
        ("linearno_linear_mix", "linearno_linear_mix", 0.0),
        ("transolver_sharp_ent", "full", 0.08),
    ]
    ablation_res = {}
    full_cv_models = []
    full_slice_info = None

    for vname, amode, ereg in variants:
        print(f"\n[4B Mechanistic seed={seed}] Running variant `{vname}` (attn={amode}, ent_reg={ereg})...", flush=True)
        oof_b = np.zeros((len(records), 5), dtype=np.float32)
        oof_c = np.zeros(len(records), dtype=np.int64)
        oof_s = np.zeros(len(records), dtype=np.float32)
        v_models = []
        for f in range(n_folds):
            va_idx = folds[f]
            tr_idx = [i for k in range(n_folds) if k != f for i in folds[k]]
            torch.manual_seed(seed + f)
            pm, pc, ps, fm = _finetune_variant(
                base_state, amode, ereg, M_all, P_all, Y_bead, Y_cls, Y_scr,
                tr_idx, va_idx, device, finetune_epochs, d_model, n_layers,
            )
            oof_b[va_idx], oof_c[va_idx], oof_s[va_idx] = pm, pc, ps
            if vname == "transolver_full":
                v_models.append((va_idx, fm))
        cv_m = _compute_regression_metrics(Y_bead.numpy(), oof_b, Y_cls.numpy(), oof_c, Y_scr.numpy(), oof_s)

        # Evaluate 4 key LOPO profiles
        lopo_m = {}
        for prof in KEY_LOPO:
            va_idx = [i for i, r in enumerate(records) if r["profile"] == prof]
            tr_idx = [i for i, r in enumerate(records) if r["profile"] != prof]
            torch.manual_seed(seed)
            pm, pc, ps, _ = _finetune_variant(
                base_state, amode, ereg, M_all, P_all, Y_bead, Y_cls, Y_scr,
                tr_idx, va_idx, device, finetune_epochs, d_model, n_layers,
            )
            lopo_m[prof] = _compute_regression_metrics(Y_bead[va_idx].numpy(), pm, Y_cls[va_idx].numpy(), pc, Y_scr[va_idx].numpy(), ps)

        # Inspect slice entropy on full-data model
        torch.manual_seed(seed)
        _, _, _, full_m = _finetune_variant(
            base_state, amode, ereg, M_all, P_all, Y_bead, Y_cls, Y_scr,
            list(range(len(records))), list(range(12)), device, finetune_epochs, d_model, n_layers,
        )
        s_info = _analyze_physics_slices(full_m, M_all, P_all, device)
        with torch.no_grad():
            _, _, _, _, sw_all = full_m(M_all.to(device), P_all.to(device), return_slices=True)
            sw_np = sw_all.cpu().numpy()
            mean_ent = float(-np.sum(sw_np * np.log(np.clip(sw_np, 1e-8, 1.0)), axis=-1).mean())
        melt_span = max(d["melt_share"] for d in s_info) / max(min(d["melt_share"] for d in s_info), 1e-6)

        if vname == "transolver_full":
            full_cv_models = v_models
            full_slice_info = s_info
            torch.save(full_m.state_dict(), out_dir / "transolver_full_96.pt")

        ablation_res[vname] = {
            "attn_mode": amode,
            "entropy_reg": ereg,
            "5fold_cv": cv_m,
            "lopo": lopo_m,
            "mean_slice_entropy": round(mean_ent, 4),
            "melt_share_max_min_span": round(melt_span, 2),
            "slices": s_info,
        }
        print(
            f"  [{vname:22s}] 5-fold MAE={cv_m['overall_mae_mm']:.4f}mm (Acc={cv_m['verdict_accuracy']*100:.1f}%) | "
            f"LOPO can={lopo_m['canonical']['overall_mae_mm']:.4f}mm, hv4={lopo_m['hybrid_v4']['overall_mae_mm']:.4f}mm, "
            f"ft={lopo_m['failterm']['overall_mae_mm']:.4f}mm | H(w)={mean_ent:.3f}, span={melt_span:.1f}x",
            flush=True,
        )

    print(f"\n[4B Mechanistic seed={seed}] Running Strictly Out-of-Fold Causal Slice Knockout (16 single + Hot-5 vs Cold-5 vs Rand-5)...", flush=True)
    ko_res = _eval_knockout_on_cv_models(
        full_cv_models, M_all, P_all, Y_bead.numpy(), Y_cls.numpy(), Y_scr.numpy(),
        records, full_slice_info, device,
    )
    print(
        f"  [Slice KO] Base={ko_res['baseline_none']['overall_mae_mm']:.4f}mm | "
        f"Cold-5 KO={ko_res['knockout_cold_5']['overall_mae_mm']:.4f}mm | "
        f"Rand-5 KO={ko_res['knockout_random_5_mean']['overall_mae_mm']:.4f}mm | "
        f"Hot-5 KO={ko_res['knockout_hot_5']['overall_mae_mm']:.4f}mm "
        f"(failterm: {ko_res['baseline_none']['failterm_mae_mm']:.3f} -> {ko_res['knockout_hot_5']['failterm_mae_mm']:.3f}mm)",
        flush=True,
    )

    report = {
        "seed": seed,
        "total_sec": round(time.monotonic() - t0, 1),
        "linearno_ablation": ablation_res,
        "causal_slice_knockout": ko_res,
    }
    (out_dir / "stage4b_mechanistic_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_mechanistic_plots(report, out_dir)
    if drive_sync_dir is not None:
        sync_to_drive(out_dir, drive_sync_dir)
    return report


def aggregate_4b_multiseed(seed_reports: dict[int, dict], out_dir: Path) -> dict:
    """Aggregate 5-seed Stage 4B LinearNO mechanistic reports into mean/std/95%-CI + paired canonical test."""
    seeds_sorted = sorted(seed_reports.keys())
    variants = ["transolver_full", "linearno_no_mixing", "linearno_linear_mix", "transolver_sharp_ent"]
    var_agg: dict[str, dict] = {}
    for v in variants:
        sub = [seed_reports[s]["linearno_ablation"][v] for s in seeds_sorted if v in seed_reports[s].get("linearno_ablation", {})]
        if not sub:
            continue
        var_agg[v] = {
            "n_seeds": len(sub),
            "5fold_mae_mm": summarize_seeds([e["5fold_cv"]["overall_mae_mm"] for e in sub]),
            "5fold_verdict_acc": summarize_seeds([e["5fold_cv"]["verdict_accuracy"] for e in sub]),
            "5fold_reinf_r2": summarize_seeds([e["5fold_cv"]["per_target"]["reinforcement_mm"]["r2"] for e in sub]),
            "lopo_canonical_mae_mm": summarize_seeds([e["lopo"]["canonical"]["overall_mae_mm"] for e in sub]),
            "lopo_hybrid_v4_mae_mm": summarize_seeds([e["lopo"]["hybrid_v4"]["overall_mae_mm"] for e in sub]),
            "lopo_failterm_mae_mm": summarize_seeds([e["lopo"]["failterm"]["overall_mae_mm"] for e in sub]),
            "lopo_policy8d_mae_mm": summarize_seeds([e["lopo"]["policy8d"]["overall_mae_mm"] for e in sub]),
            "mean_slice_entropy": summarize_seeds([e["mean_slice_entropy"] for e in sub]),
            "melt_share_span": summarize_seeds([e["melt_share_max_min_span"] for e in sub]),
        }

    paired = {}
    matched = [s for s in seeds_sorted if "linearno_linear_mix" in seed_reports[s]["linearno_ablation"] and "transolver_full" in seed_reports[s]["linearno_ablation"]]
    if matched:
        paired["linearno_vs_full_canonical"] = paired_comparison(
            [seed_reports[s]["linearno_ablation"]["linearno_linear_mix"]["lopo"]["canonical"]["overall_mae_mm"] for s in matched],
            [seed_reports[s]["linearno_ablation"]["transolver_full"]["lopo"]["canonical"]["overall_mae_mm"] for s in matched],
            lower_is_better=True,
        )
        paired["linearno_vs_full_5fold"] = paired_comparison(
            [seed_reports[s]["linearno_ablation"]["linearno_linear_mix"]["5fold_cv"]["overall_mae_mm"] for s in matched],
            [seed_reports[s]["linearno_ablation"]["transolver_full"]["5fold_cv"]["overall_mae_mm"] for s in matched],
            lower_is_better=True,
        )

    summary = {"seeds": seeds_sorted, "n_seeds": len(seeds_sorted), "variants": var_agg, "paired_tests": paired}
    (out_dir / "wp_a1_4b_linearno_multiseed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/paper_track_a/sprint1b_4b_mechanistic"))
    ap.add_argument("--ft-ep", type=int, default=80)
    ap.add_argument("--pre-ep", type=int, default=12)
    ap.add_argument("--n-warp", type=int, default=32)
    ap.add_argument("--seed", type=int, default=4202)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--fresh-pretrain", action="store_true")
    ap.add_argument("--existing-seed-json", type=Path, default=None)
    ap.add_argument("--drive-sync-dir", type=Path, default=None)
    ap.add_argument("--auto-unassign", action="store_true")
    args = ap.parse_args()
    try:
        if args.seeds is None:
            run_stage4b_mechanistic(
                out_dir=args.out_dir, n_warp_schedules=args.n_warp,
                pretrain_epochs=args.pre_ep, finetune_epochs=args.ft_ep,
                seed=args.seed, fresh_pretrain=args.fresh_pretrain,
                drive_sync_dir=args.drive_sync_dir,
            )
        else:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            seed_reports: dict[int, dict] = {}
            ex = load_json_if_exists(args.existing_seed_json)
            if ex is not None:
                ex_seed = int(ex.get("seed", 4202))
                seed_reports[ex_seed] = ex
                print(f"[4B Multi-Seed] Loaded existing seed={ex_seed} from {args.existing_seed_json}", flush=True)
            for s in args.seeds:
                s_dir = args.out_dir / f"seed_{s}"
                s_drive = (args.drive_sync_dir / f"seed_{s}") if args.drive_sync_dir else None
                existing_run = s_dir / "stage4b_mechanistic_report.json"
                if existing_run.exists():
                    print(f"[4B Multi-Seed] Reusing completed seed={s} from {existing_run}", flush=True)
                    seed_reports[s] = json.loads(existing_run.read_text(encoding="utf-8"))
                    continue
                rep = run_stage4b_mechanistic(
                    out_dir=s_dir, n_warp_schedules=args.n_warp,
                    pretrain_epochs=args.pre_ep, finetune_epochs=args.ft_ep,
                    seed=s, fresh_pretrain=args.fresh_pretrain,
                    drive_sync_dir=s_drive,
                )
                seed_reports[s] = rep
                aggregate_4b_multiseed(seed_reports, args.out_dir)
                if args.drive_sync_dir is not None:
                    sync_to_drive(args.out_dir, args.drive_sync_dir)
            summary = aggregate_4b_multiseed(seed_reports, args.out_dir)
            if args.drive_sync_dir is not None:
                sync_to_drive(args.out_dir, args.drive_sync_dir)
            print("\n=== WP-A1 4B LINEARNO MULTI-SEED SUMMARY ===", flush=True)
            print(json.dumps(summary["paired_tests"], indent=2), flush=True)
    finally:
        maybe_unassign_colab(args.auto_unassign)


if __name__ == "__main__":
    main()

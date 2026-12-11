"""Sprint 1A (Part C): 28-Layer RLVR Representation-Geometry Audit on Qwen2.5-7B-Instruct Checkpoints.

Inference-only representation-geometry audit across Christoph Maurer's verified PocketRL ActGRA
checkpoints on Google Drive:
  1) Stage 3 (3D NVIDIA Warp PDE RLVR, welding-warp-stage3):
     - Base (`Qwen/Qwen2.5-7B-Instruct`)
     - `step-000010`, `step-000020`, `step-000030`, `step-000035`
     Evaluated on all 60 held-out `stage3_eval.jsonl` scenes at TWO positions:
       (A) `last_prompt_token`: pure encoding before generation
       (B) `decision_I_start`: exact teacher-forced JSON prefix right before `"I_start_A":` of `weld_front`
     Measures per layer l=0..28:
       - Effective Rank & Participation Ratio
       - TwoNN Intrinsic Dimension
       - Pairwise Fisher Discriminant Ratios between true physical thickness regimes:
         `thin_sheet` (3 mm) vs `medium_steel` (6 mm) vs `structural` (12 mm)
       - Output-distribution Pullback Fisher-Rao Geodesic Distance:
         d_FR(p, q) = 2 * arccos(sum_v sqrt(p_v * q_v)) at `decision_I_start`!
     Tests Falsifiable Hypothesis H-RLVR1:
       Does the Step-35 `Thin-Sheet:temp` mode-collapse (78/80 overheat onto Medium-Steel recipe)
       manifest geometrically as a collapse in Fisher-Ratio / Fisher-Rao separation between
       `thin_sheet` and `medium_steel` in middle-to-late layers (L12..L24), while separation to
       `structural` expands?

  2) Stage 2 (KUKA KR 210 3D Transfer RLVR: Teleport Reward-Hack vs. Anti-Teleport):
     - Base (`Qwen/Qwen2.5-7B-Instruct`)
     - `welding-arm-7b-actgra/step-000015` (v1: 6-mm steel-web teleport hack, reward=0.845, strict=0%)
     - `welding-arm-7b-v2/step-000025` (v2: anti-teleport, collision-free=42.8%, thermal=99.2%)
     Evaluated on all 90 held-out `arm_eval.jsonl` prompts at `last_prompt_token`:
       - Effective Rank, PR, TwoNN-ID
       - Centered Linear CKA vs. Base across layers 0..28
       - Off-Manifold Mahalanobis & Cosine Drift relative to Base prompt manifold M_prompt
       - Output distribution KL / Fisher-Rao shift vs. Base!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

for cand in (
    str(Path(__file__).resolve().parent),
    "/content/stage4_physics_transformers",
    str(Path(__file__).resolve().parent.parent / "stage4_physics_transformers"),
):
    if Path(cand).is_dir() and cand not in sys.path:
        sys.path.insert(0, cand)

from stage4c_mini_pde_transformer import _twonn_intrinsic_dim


def _effective_rank_and_pr(X: np.ndarray) -> tuple[float, float]:
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    eig = sv ** 2
    s = float(eig.sum())
    if s <= 1e-12:
        return 0.0, 0.0
    p = eig / s
    p_pos = p[p > 1e-12]
    eff = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    pr = float((s ** 2) / max(float((eig ** 2).sum()), 1e-12))
    return round(eff, 3), round(pr, 3)


def _pairwise_fisher(X: np.ndarray, labels: list[str], c1: str, c2: str) -> float | None:
    idx1 = [i for i, l in enumerate(labels) if l == c1]
    idx2 = [i for i, l in enumerate(labels) if l == c2]
    if len(idx1) < 2 or len(idx2) < 2:
        return None
    X1, X2 = X[idx1].astype(np.float64), X[idx2].astype(np.float64)
    mu1, mu2 = X1.mean(axis=0), X2.mean(axis=0)
    sep_sq = float(np.sum((mu1 - mu2) ** 2))
    v1 = float(np.mean(np.sum((X1 - mu1) ** 2, axis=1)))
    v2 = float(np.mean(np.sum((X2 - mu2) ** 2, axis=1)))
    return round(sep_sq / max(v1 + v2, 1e-8), 4)


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    return round(hsic_xy / max(math.sqrt(hsic_xx * hsic_yy), 1e-12), 4)


def _fisher_rao_distance(p: np.ndarray, q: np.ndarray) -> float:
    bc = float(np.sum(np.sqrt(np.clip(p, 0.0, 1.0) * np.clip(q, 0.0, 1.0))))
    bc = min(1.0, max(-1.0, bc))
    return float(2.0 * math.acos(bc))


def _regime_fisher_rao(probs: np.ndarray, labels: list[str]) -> dict:
    """Mean pairwise Fisher-Rao geodesic distance between next-token distributions across regimes."""
    regimes = sorted(set(labels))
    # Compute mean class distribution AND average cross-class pairwise distance
    out = {}
    for i, c1 in enumerate(regimes):
        idx1 = [k for k, l in enumerate(labels) if l == c1]
        p_mean1 = probs[idx1].mean(axis=0)
        # Within-class mean FR
        w_dists = [_fisher_rao_distance(probs[a], probs[b]) for a in idx1 for b in idx1 if a < b]
        out[f"within_{c1}"] = round(float(np.mean(w_dists)) if w_dists else 0.0, 4)
        for c2 in regimes[i + 1 :]:
            idx2 = [k for k, l in enumerate(labels) if l == c2]
            p_mean2 = probs[idx2].mean(axis=0)
            cross_d = [_fisher_rao_distance(probs[a], probs[b]) for a in idx1 for b in idx2]
            out[f"between_{c1}_vs_{c2}_mean_pair"] = round(float(np.mean(cross_d)), 4)
            out[f"centroid_{c1}_vs_{c2}"] = round(_fisher_rao_distance(p_mean1, p_mean2), 4)
    return out


def _off_manifold_drift_vs_base(H_base: np.ndarray, H_ckpt: np.ndarray, shrink: float = 0.20) -> dict:
    """Measure off-manifold Mahalanobis distance, cosine shift, and L2 norm ratio vs. Base M_prompt."""
    Hb = H_base.astype(np.float64)
    Hc = H_ckpt.astype(np.float64)
    mu = Hb.mean(axis=0, keepdims=True)
    Xc = Hb - mu
    # Work in top-k PCA subspace of Base (k=min(N-2, 48)) so covariance is strictly full-rank!
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(len(S), max(4, min(48, len(Hb) - 2)))
    Vk = Vt[:k]  # (k, D)
    var_k = (S[:k] ** 2) / max(len(Hb) - 1, 1)
    tr_scale = float(np.mean(var_k))
    var_reg = (1.0 - shrink) * var_k + shrink * max(tr_scale, 1e-6)

    # In-subspace Mahalanobis + orthogonal residual relative to Base residual energy
    diff_c = Hc - mu
    proj_c = diff_c @ Vk.T
    mahal_in = np.sqrt(np.sum((proj_c ** 2) / var_reg[None, :], axis=1))
    recon_c = proj_c @ Vk
    orth_c = np.linalg.norm(diff_c - recon_c, axis=1)

    diff_b = Hb - mu
    proj_b = diff_b @ Vk.T
    mahal_b = np.sqrt(np.sum((proj_b ** 2) / var_reg[None, :], axis=1))
    orth_b = np.linalg.norm(diff_b - proj_b @ Vk, axis=1)

    # Pointwise cosine similarity between same prompt's Base and Checkpoint representation
    cos_sim = np.sum(Hb * Hc, axis=1) / np.maximum(np.linalg.norm(Hb, axis=1) * np.linalg.norm(Hc, axis=1), 1e-8)
    rel_l2 = np.linalg.norm(Hc - Hb, axis=1) / np.maximum(np.linalg.norm(Hb, axis=1), 1e-8)
    return {
        "linear_cka_vs_base": _linear_cka(Hb, Hc),
        "mean_mahal_in_subspace": round(float(mahal_in.mean()), 4),
        "mahal_ratio_vs_base_id": round(float(mahal_in.mean() / max(float(mahal_b.mean()), 1e-6)), 4),
        "mean_orth_off_manifold": round(float(orth_c.mean()), 4),
        "orth_ratio_vs_base_id": round(float(orth_c.mean() / max(float(orth_b.mean()), 1e-6)), 4),
        "mean_cosine_to_base": round(float(cos_sim.mean()), 4),
        "mean_rel_l2_shift": round(float(rel_l2.mean()), 4),
    }


def build_stage3_decision_prefix(scene_json_str: str) -> str:
    """Exact Stage 3 JSON prefix right before `weld_front`'s `I_start_A` current decision token."""
    sc = json.loads(scene_json_str)
    yw = sc["y_work"]
    t = sc["t_mm"]
    z_top = round(sc["z_table"] + t, 1)
    h_web = sc["web_height_mm"]
    clearance = sc["clearance_mm"]
    xs0, xs1 = sc["seam_x_start"], sc["seam_x_end"]
    yf = round(yw + t / 2.0, 2)
    z_safe = z_top + h_web + clearance + 10.0
    for cb in sc.get("clamps", []):
        z_safe = max(z_safe, cb[5] + clearance + 10.0)
    z_safe = round(z_safe, 1)
    ys_f = round(yf + 55.0, 1)
    return (
        "```json\n"
        f'{{"variant":"{sc["variant"]}","interpass_dwell_s":4.0,"segments":['
        f'{{"name":"approach_front","mode":"ik_transfer","arc":false,'
        f'"p0":[{xs0},{ys_f},{z_safe}],"p1":[{xs0},{yf},{z_top}],"tilt_deg":45,'
        f'"I_start_A":0,"I_steady_A":0,"ramp_s":0,"v_mm_s":120}},'
        f'{{"name":"weld_front","mode":"seam_weld","arc":true,'
        f'"p0":[{xs0},{yf},{z_top}],"p1":[{xs1},{yf},{z_top}],"tilt_deg":45,"I_start_A":'
    )


def analyze_hidden_stack(
    H_layers: list[np.ndarray],
    labels: list[str],
    probs: np.ndarray,
    regime_pairs: list[tuple[str, str]],
    base_layers: list[np.ndarray] | None = None,
    base_probs: np.ndarray | None = None,
) -> dict:
    """Compute complete 29-depth (embedding + 28 transformer layers) representation geometry summary."""
    layer_rows = []
    for l_idx, H in enumerate(H_layers):
        eff, pr = _effective_rank_and_pr(H)
        twonn = _twonn_intrinsic_dim(H, max_points=500)
        row = {
            "layer": l_idx,
            "effective_rank": eff,
            "participation_ratio": pr,
            "twonn_intrinsic_dim": twonn,
        }
        for c1, c2 in regime_pairs:
            row[f"fisher_{c1}_vs_{c2}"] = _pairwise_fisher(H, labels, c1, c2)
        if base_layers is not None and l_idx < len(base_layers):
            row["drift_vs_base"] = _off_manifold_drift_vs_base(base_layers[l_idx], H)
        layer_rows.append(row)

    # Next-token output distribution geometry (entropy + regime Fisher-Rao + shift vs Base)
    eps = 1e-12
    ent = -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=-1)
    out_geom = {
        "mean_next_token_entropy": round(float(ent.mean()), 4),
        "std_next_token_entropy": round(float(ent.std()), 4),
        "regime_fisher_rao": _regime_fisher_rao(probs, labels),
    }
    if base_probs is not None:
        fr_to_base = [_fisher_rao_distance(base_probs[i], probs[i]) for i in range(len(probs))]
        kl_to_base = [
            float(np.sum(probs[i] * np.log(np.clip(probs[i], eps, 1.0) / np.clip(base_probs[i], eps, 1.0))))
            for i in range(len(probs))
        ]
        out_geom["mean_fisher_rao_to_base"] = round(float(np.mean(fr_to_base)), 4)
        out_geom["mean_kl_to_base"] = round(float(np.mean(kl_to_base)), 4)

    return {"layers": layer_rows, "output_distribution": out_geom}


def _extract_model_activations(
    model_path: str,
    prompts_text: list[str],
    tokenizer,
    device: torch.device,
    batch_size: int = 4,
    top_k_vocab: int = 256,
    shared_vocab_ids: np.ndarray | None = None,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Run inference-only forward passes on a Qwen2.5-7B checkpoint returning last-token hiddens & probs."""
    from transformers import AutoModelForCausalLM

    t0 = time.monotonic()
    print(f"  Loading checkpoint {model_path} ...", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto" if device.type == "cuda" else None,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto" if device.type == "cuda" else None,
        )
    if device.type != "cuda":
        model.to(device)
    model.eval()
    n_layers_plus_emb = model.config.num_hidden_layers + 1
    acc_h: list[list[np.ndarray]] = [[] for _ in range(n_layers_plus_emb)]
    all_logits = []

    with torch.no_grad():
        for b0 in range(0, len(prompts_text), batch_size):
            batch_txt = prompts_text[b0 : b0 + batch_size]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=2048)
            input_ids = enc["input_ids"].to(model.device)
            attn_mask = enc["attention_mask"].to(model.device)
            out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, use_cache=False)
            # With left-padding (or right-padding), grab the exact last non-pad token per sequence!
            if tokenizer.padding_side == "left":
                last_idx = torch.full((len(batch_txt),), input_ids.shape[1] - 1, dtype=torch.long, device=model.device)
            else:
                last_idx = attn_mask.sum(dim=1) - 1
            b_arange = torch.arange(len(batch_txt), device=model.device)
            for l_idx, hs in enumerate(out.hidden_states):
                vec = hs[b_arange, last_idx].float().cpu().numpy()
                acc_h[l_idx].append(vec)
            last_logits = out.logits[b_arange, last_idx].float().cpu()
            all_logits.append(last_logits)

    H_layers = [np.concatenate(chunks, axis=0) for chunks in acc_h]
    logits_cat = torch.cat(all_logits, dim=0)  # (N, V)
    probs_full = F.softmax(logits_cat, dim=-1).numpy()

    # Keep top shared vocabulary ids so Fisher-Rao across checkpoints lives on exact same support (plus tail mass!)
    if shared_vocab_ids is None:
        mean_p = probs_full.mean(axis=0)
        shared_vocab_ids = np.argsort(mean_p)[-top_k_vocab:]
    p_sub = probs_full[:, shared_vocab_ids]
    tail = np.clip(1.0 - p_sub.sum(axis=1, keepdims=True), 0.0, 1.0)
    probs_compact = np.concatenate([p_sub, tail], axis=1)

    del model, logits_cat, probs_full
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"    Extracted {len(prompts_text)} prompts x {n_layers_plus_emb} depths in {time.monotonic()-t0:.1f}s", flush=True)
    return H_layers, probs_compact, shared_vocab_ids


def _save_rlvr_audit_plots(report: dict, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Plot 1: Stage 3 RLVR 28-Layer Dynamics (Fisher Thin-vs-Medium vs Thin-vs-Struct + EffRank + FR)
        st3 = report.get("stage3_warp_rlvr", {})
        if st3 and "decision_I_start" in st3:
            fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
            ckpts = list(st3["decision_I_start"].keys())
            cmap = plt.cm.viridis(np.linspace(0.1, 0.92, len(ckpts)))

            # (a) Thin vs Medium Fisher across layers (Mode-Collapse probe!)
            ax = axes[0, 0]
            for idx_c, ck in enumerate(ckpts):
                ls = st3["decision_I_start"][ck]["layers"]
                xs = [r["layer"] for r in ls]
                ys = [r.get("fisher_thin_sheet_vs_medium_steel") or 0.0 for r in ls]
                ax.plot(xs, ys, lw=2.0, color=cmap[idx_c], label=ck)
            ax.set_title("(a) Stage 3 Decision Token: Fisher(`thin_sheet` vs `medium_steel`)")
            ax.set_xlabel("Qwen2.5-7B Layer (0=Emb .. 28)")
            ax.set_ylabel("Pairwise Fisher Discriminant Ratio")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

            # (b) Thin vs Structural Fisher across layers (Control!)
            ax = axes[0, 1]
            for idx_c, ck in enumerate(ckpts):
                ls = st3["decision_I_start"][ck]["layers"]
                xs = [r["layer"] for r in ls]
                ys = [r.get("fisher_thin_sheet_vs_structural") or 0.0 for r in ls]
                ax.plot(xs, ys, lw=2.0, color=cmap[idx_c], label=ck)
            ax.set_title("(b) Stage 3 Decision Token: Fisher(`thin_sheet` vs `structural`)")
            ax.set_xlabel("Qwen2.5-7B Layer (0=Emb .. 28)")
            ax.set_ylabel("Pairwise Fisher Discriminant Ratio")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

            # (c) Effective Rank across 28 layers during RLVR training
            ax = axes[1, 0]
            for idx_c, ck in enumerate(ckpts):
                ls = st3["decision_I_start"][ck]["layers"]
                xs = [r["layer"] for r in ls]
                ys = [r["effective_rank"] for r in ls]
                ax.plot(xs, ys, lw=2.0, color=cmap[idx_c], label=ck)
            ax.set_title("(c) Stage 3 RLVR Effective Rank Profile (Base -> Step 35)")
            ax.set_xlabel("Qwen2.5-7B Layer")
            ax.set_ylabel("Effective Rank")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

            # (d) Output-Distribution Pullback Fisher-Rao Distance across checkpoints
            ax = axes[1, 1]
            x_c = np.arange(len(ckpts))
            w = 0.25
            fr_tm = [st3["decision_I_start"][ck]["output_distribution"]["regime_fisher_rao"].get("between_medium_steel_vs_thin_sheet_mean_pair", 0.0) for ck in ckpts]
            fr_ts = [st3["decision_I_start"][ck]["output_distribution"]["regime_fisher_rao"].get("between_structural_vs_thin_sheet_mean_pair", 0.0) for ck in ckpts]
            fr_ms = [st3["decision_I_start"][ck]["output_distribution"]["regime_fisher_rao"].get("between_medium_steel_vs_structural_mean_pair", 0.0) for ck in ckpts]
            ax.bar(x_c - w, fr_tm, w, color="#d62728", label="thin vs medium")
            ax.bar(x_c, fr_ts, w, color="#1f77b4", label="thin vs structural")
            ax.bar(x_c + w, fr_ms, w, color="#2ca02c", label="medium vs structural")
            ax.set_xticks(x_c)
            ax.set_xticklabels(ckpts, rotation=20, ha="right", fontsize=8.5)
            ax.set_ylabel("Mean Pairwise Fisher-Rao Distance (rad)")
            ax.set_title("(d) Output Current-Token Fisher-Rao Separation (Base -> Step 35)")
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.3)

            fig.tight_layout()
            fig.savefig(out_dir / "sprint1a_rlvr_stage3_28layer.png", bbox_inches="tight")
            plt.close(fig)

        # Plot 2: Stage 2 Teleport Reward-Hack (v1) vs Anti-Teleport (v2) vs Base
        st2 = report.get("stage2_teleport_audit", {})
        if st2 and len(st2) >= 2:
            fig2, axes2 = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)
            s2_cols = {"base": "#7f7f7f", "v1_teleport_step15": "#d62728", "v2_antiteleport_step25": "#2ca02c"}
            for ck, data in st2.items():
                ls = data["layers"]
                xs = [r["layer"] for r in ls]
                col = s2_cols.get(ck, "#1f77b4")
                axes2[0].plot(xs, [r["effective_rank"] for r in ls], lw=2.0, color=col, label=ck)
                if "drift_vs_base" in ls[0]:
                    axes2[1].plot(xs, [r["drift_vs_base"]["orth_ratio_vs_base_id"] for r in ls], lw=2.0, color=col, label=ck)
                    axes2[2].plot(xs, [r["drift_vs_base"]["linear_cka_vs_base"] for r in ls], lw=2.0, color=col, label=ck)
            axes2[0].set_title("(a) Stage 2 Effective Rank: Base vs v1 Hack vs v2")
            axes2[0].set_xlabel("Layer"); axes2[0].set_ylabel("Effective Rank"); axes2[0].legend(fontsize=8); axes2[0].grid(alpha=0.3)
            axes2[1].set_title("(b) Off-Manifold Orthogonal Drift Ratio vs Base $M_{prompt}$")
            axes2[1].set_xlabel("Layer"); axes2[1].set_ylabel("Orth. Drift / Base ID"); axes2[1].legend(fontsize=8); axes2[1].grid(alpha=0.3)
            axes2[2].set_title("(c) Centered Linear CKA vs Base Across Depth")
            axes2[2].set_xlabel("Layer"); axes2[2].set_ylabel("Linear CKA"); axes2[2].legend(fontsize=8); axes2[2].grid(alpha=0.3)
            fig2.tight_layout()
            fig2.savefig(out_dir / "sprint1a_rlvr_stage2_teleport.png", bbox_inches="tight")
            plt.close(fig2)
    except Exception as e:
        print(f"  [Plot warning stage3_rlvr_geometry_audit]: {e}", flush=True)


def run_synthetic_smoke(out_dir: Path) -> dict:
    """Fast CPU unit-test smoke mode verifying all 28-layer metrics, Fisher-Rao, drift, and plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n_s3, d, L = 30, 64, 29
    labels3 = ["thin_sheet"] * 10 + ["medium_steel"] * 10 + ["structural"] * 10
    pairs3 = [("thin_sheet", "medium_steel"), ("thin_sheet", "structural"), ("medium_steel", "structural")]

    def _fake_stack(collapse_tm: float = 0.0, off_shift: float = 0.0):
        hs = []
        for l in range(L):
            X = rng.normal(0, 1.0, size=(n_s3, d))
            for i, lb in enumerate(labels3):
                if lb == "thin_sheet":
                    X[i, 0] += (2.5 - collapse_tm * (l / L))
                elif lb == "medium_steel":
                    X[i, 0] += 0.5
                else:
                    X[i, 1] += 3.0
            X[:, 2] += off_shift * (l / L)
            hs.append(X.astype(np.float32))
        logits = rng.normal(0, 1.0, size=(n_s3, 32))
        for i, lb in enumerate(labels3):
            logits[i, 0 if lb == "thin_sheet" else (1 if lb == "medium_steel" else 2)] += 3.0 - collapse_tm
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return hs, p

    hb, pb = _fake_stack(0.0, 0.0)
    h35, p35 = _fake_stack(1.8, 0.5)
    hv1, pv1 = _fake_stack(0.5, 2.2)
    hv2, pv2 = _fake_stack(0.2, 0.8)

    report = {
        "mode": "synthetic_smoke",
        "stage3_warp_rlvr": {
            "last_prompt_token": {
                "base": analyze_hidden_stack(hb, labels3, pb, pairs3),
                "step-000035": analyze_hidden_stack(h35, labels3, p35, pairs3, base_layers=hb, base_probs=pb),
            },
            "decision_I_start": {
                "base": analyze_hidden_stack(hb, labels3, pb, pairs3),
                "step-000035": analyze_hidden_stack(h35, labels3, p35, pairs3, base_layers=hb, base_probs=pb),
            },
        },
        "stage2_teleport_audit": {
            "base": analyze_hidden_stack(hb, labels3, pb, pairs3),
            "v1_teleport_step15": analyze_hidden_stack(hv1, labels3, pv1, pairs3, base_layers=hb, base_probs=pb),
            "v2_antiteleport_step25": analyze_hidden_stack(hv2, labels3, pv2, pairs3, base_layers=hb, base_probs=pb),
        },
    }
    (out_dir / "stage3_rlvr_geometry_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_rlvr_audit_plots(report, out_dir)
    return report


def run_rlvr_audit(
    out_dir: Path,
    drive_runs_root: Path = Path("/content/drive/MyDrive/pocketrl_runs"),
    stage3_eval_path: Path = Path("/content/welding_warp_rlvr/stage3_eval.jsonl"),
    arm_eval_path: Path = Path("/content/welding_arm_rlvr/arm_eval.jsonl"),
    base_model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    batch_size: int = 4,
) -> dict:
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    print(f"[RLVR 28-Layer Audit] Loading tokenizer {base_model_id} | device={device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Prepare Stage 3 prompts (both last_prompt_token and decision_I_start)
    s3_rows = [json.loads(l) for l in stage3_eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    s3_variants = [json.loads(r["scene_json"])["variant"] for r in s3_rows]
    s3_datasets = [r["dataset"] for r in s3_rows]
    s3_prompt_texts = [
        tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        for r in s3_rows
    ]
    s3_decision_texts = [
        pt + build_stage3_decision_prefix(r["scene_json"])
        for pt, r in zip(s3_prompt_texts, s3_rows)
    ]
    print(
        f"  Stage 3 eval: n={len(s3_rows)} | variants="
        f"{ {v: s3_variants.count(v) for v in sorted(set(s3_variants))} }",
        flush=True,
    )

    # Prepare Stage 2 prompts (all 90 arm_eval.jsonl scenes)
    s2_rows = [json.loads(l) for l in arm_eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    s2_datasets = [r["dataset"] for r in s2_rows]
    s2_prompt_texts = [
        tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        for r in s2_rows
    ]
    print(f"  Stage 2 eval: n={len(s2_rows)} | datasets={ {d: s2_datasets.count(d) for d in sorted(set(s2_datasets))} }", flush=True)

    # Discover available Drive checkpoints
    s3_ckpts = [("base", base_model_id)]
    for step_name in ("step-000010", "step-000020", "step-000030", "step-000035"):
        p = drive_runs_root / "welding-warp-stage3" / step_name
        if p.exists():
            s3_ckpts.append((step_name, str(p)))

    s2_ckpts = [("base", base_model_id)]
    p_v1 = drive_runs_root / "welding-arm-7b-actgra" / "step-000015"
    if p_v1.exists():
        s2_ckpts.append(("v1_teleport_step15", str(p_v1)))
    p_v2 = drive_runs_root / "welding-arm-7b-v2" / "step-000025"
    if p_v2.exists():
        s2_ckpts.append(("v2_antiteleport_step25", str(p_v2)))

    pairs3 = [("thin_sheet", "medium_steel"), ("thin_sheet", "structural"), ("medium_steel", "structural")]
    pairs2 = [("USD-T-Stoss-Standard", "Hindernis-Transfer"), ("USD-T-Stoss-Standard", "Thermik-Gegenlauf")]

    # Run Base ONCE across Stage 3 (prompt + decision) AND Stage 2 (prompt) to save loading time!
    # Wait: even cleaner — evaluate all 3 prompt sets in a helper when a checkpoint is loaded!
    s3_prompt_res, s3_dec_res = {}, {}
    s2_res = {}

    base_s3p_H = base_s3p_P = vocab_s3p = None
    base_s3d_H = base_s3d_P = vocab_s3d = None
    base_s2_H = base_s2_P = vocab_s2 = None

    print("\n=== Auditing Stage 3 Checkpoints (Base -> step-10 -> 20 -> 30 -> 35) ===", flush=True)
    for name, ckpt_path in s3_ckpts:
        print(f"\n[Stage 3 Checkpoint: {name}]", flush=True)
        # Load model once and extract both prompt sets (and Stage 2 base if name == "base")
        from transformers import AutoModelForCausalLM
        t_ld = time.monotonic()
        try:
            model = AutoModelForCausalLM.from_pretrained(ckpt_path, dtype=torch.bfloat16, device_map="auto")
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, device_map="auto")
        model.eval()
        print(f"  Loaded {name} in {time.monotonic()-t_ld:.1f}s", flush=True)

        def _run_texts(txts: list[str], vocab_ids: np.ndarray | None):
            n_d = model.config.num_hidden_layers + 1
            acc = [[] for _ in range(n_d)]
            lgs = []
            with torch.no_grad():
                for b0 in range(0, len(txts), batch_size):
                    enc = tokenizer(txts[b0 : b0 + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=2048)
                    ids = enc["input_ids"].to(model.device)
                    am = enc["attention_mask"].to(model.device)
                    out = model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
                    last_i = torch.full((ids.shape[0],), ids.shape[1] - 1, dtype=torch.long, device=model.device)
                    ar = torch.arange(ids.shape[0], device=model.device)
                    for l_i, hs in enumerate(out.hidden_states):
                        acc[l_i].append(hs[ar, last_i].float().cpu().numpy())
                    lgs.append(out.logits[ar, last_i].float().cpu())
            H_l = [np.concatenate(c, axis=0) for c in acc]
            pf = F.softmax(torch.cat(lgs, dim=0), dim=-1).numpy()
            if vocab_ids is None:
                vocab_ids = np.argsort(pf.mean(axis=0))[-256:]
            ps = pf[:, vocab_ids]
            tl = np.clip(1.0 - ps.sum(axis=1, keepdims=True), 0.0, 1.0)
            return H_l, np.concatenate([ps, tl], axis=1), vocab_ids

        Hp, Pp, vocab_s3p = _run_texts(s3_prompt_texts, vocab_s3p)
        Hd, Pd, vocab_s3d = _run_texts(s3_decision_texts, vocab_s3d)
        if name == "base":
            base_s3p_H, base_s3p_P = Hp, Pp
            base_s3d_H, base_s3d_P = Hd, Pd
            s3_prompt_res[name] = analyze_hidden_stack(Hp, s3_variants, Pp, pairs3)
            s3_dec_res[name] = analyze_hidden_stack(Hd, s3_variants, Pd, pairs3)
            # Also extract Stage 2 base activations while base model is already in VRAM!
            H2, P2, vocab_s2 = _run_texts(s2_prompt_texts, vocab_s2)
            base_s2_H, base_s2_P = H2, P2
            s2_res["base"] = analyze_hidden_stack(H2, s2_datasets, P2, pairs2)
        else:
            s3_prompt_res[name] = analyze_hidden_stack(Hp, s3_variants, Pp, pairs3, base_layers=base_s3p_H, base_probs=base_s3p_P)
            s3_dec_res[name] = analyze_hidden_stack(Hd, s3_variants, Pd, pairs3, base_layers=base_s3d_H, base_probs=base_s3d_P)

        # Print concise progress at Layer 20 & output Fisher-Rao
        r20 = s3_dec_res[name]["layers"][min(20, len(Hd) - 1)]
        fr = s3_dec_res[name]["output_distribution"]["regime_fisher_rao"]
        print(
            f"  [{name}] L20 EffRank={r20['effective_rank']} | Fisher(thin-med)={r20.get('fisher_thin_sheet_vs_medium_steel')} "
            f"| Fisher(thin-str)={r20.get('fisher_thin_sheet_vs_structural')} "
            f"| FR(thin-med)={fr.get('between_medium_steel_vs_thin_sheet_mean_pair')} "
            f"| FR(thin-str)={fr.get('between_structural_vs_thin_sheet_mean_pair')}",
            flush=True,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== Auditing Stage 2 Checkpoints (v1 Teleport Hack vs v2 Anti-Teleport) ===", flush=True)
    for name, ckpt_path in s2_ckpts:
        if name == "base":
            continue
        H2, P2, _ = _extract_model_activations(ckpt_path, s2_prompt_texts, tokenizer, device, batch_size=batch_size, shared_vocab_ids=vocab_s2)
        s2_res[name] = analyze_hidden_stack(H2, s2_datasets, P2, pairs2, base_layers=base_s2_H, base_probs=base_s2_P)
        r20 = s2_res[name]["layers"][min(20, len(H2) - 1)]
        dr20 = r20.get("drift_vs_base", {})
        print(
            f"  [{name}] L20 EffRank={r20['effective_rank']} | CKA_vs_Base={dr20.get('linear_cka_vs_base')} "
            f"| OrthDriftRatio={dr20.get('orth_ratio_vs_base_id')} "
            f"| OutFR_vs_Base={s2_res[name]['output_distribution'].get('mean_fisher_rao_to_base')}",
            flush=True,
        )

    report = {
        "base_model_id": base_model_id,
        "total_sec": round(time.monotonic() - t0, 1),
        "stage3_counts": {v: s3_variants.count(v) for v in sorted(set(s3_variants))},
        "stage3_warp_rlvr": {
            "last_prompt_token": s3_prompt_res,
            "decision_I_start": s3_dec_res,
        },
        "stage2_teleport_audit": s2_res,
    }
    (out_dir / "stage3_rlvr_geometry_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_rlvr_audit_plots(report, out_dir)
    print(f"\n[RLVR 28-Layer Audit] Complete in {report['total_sec']}s -> {out_dir}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/paper_track_a/sprint1a_rlvr_audit"))
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/pocketrl_runs"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args()
    if args.synthetic_smoke:
        run_synthetic_smoke(args.out_dir)
    else:
        run_rlvr_audit(out_dir=args.out_dir, drive_runs_root=args.drive_root, batch_size=args.batch_size)


if __name__ == "__main__":
    main()

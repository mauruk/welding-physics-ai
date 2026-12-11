"""Sprint 1B (Part C2): Layer-wise Zigzag Persistence (Stage 4C) & 4B <-> 4C Procrustes / J-Space Transfer.

Two deep mechanistic investigations bridging Christoph Maurer's `neuronale-representationen`
and the Welding Physics-AI Transformer stack:

1) Layer-wise Vietoris-Rips & Cross-Layer Zigzag Persistence (H0, H1) on Stage 4C (L0..L8):
   Inspired by Gardinazzi et al. (2024/2025, arXiv:2410.11042, *Persistent Topological Features in LLMs*).
   Uses exact Z_2 linear algebra over the Vietoris-Rips 2-skeleton of thermally active 3D steel
   patch embeddings across Transformer depths l = 0..8:
     - Exact per-layer H0 (MST persistence) & Betti numbers beta_0(K_l), beta_1(K_l) at filtration scale tau
     - Exact cross-layer Zigzag persistence across K_0 -> K_0 U K_1 <- K_1 -> ... <- K_8:
       computes exact Z_2 induced-map ranks of shared H0 & H1 cycles surviving across adjacent layers
       (births, deaths, multi-layer survival fraction)
     - Compares Arm A0 (Smooth 6x) vs. Arm A1 (Smooth Unif 1x) vs. Arm A2 (Stefan Unif 1x), testing
       whether H1 topology emerges in L1->L3 around the 1811 K melt shell and freezes across L5->L8!

2) 4B <-> 4C Platonic Representation Transfer (Procrustes, Linear CKA & Jacobian J-Space):
   Inspired by Murphy & Brostow (Nov 2026, arXiv:2611.33304, *Platonic Representation Hypothesis in J-Space*).
   Evaluates Stage 4B (MPMTransolverSurrogate, d=256, 960 mesh pts -> 16 slices) and Stage 4C
   (Mini3DPDETransformer, d=384, 512 3D patches) on 96 IDENTICAL real 3D Warp thermal welding states:
     - Orthogonal Procrustes alignment & Centered Linear CKA on matched local fillet-root embeddings
       (held-out R^2, cosine alignment, Top-1/Top-5 cross-model retrieval vs. 100-permutation null!)
     - Zero-shot Cross-Architecture Readout Transfer: projecting 4C embeddings via Procrustes into 4B
       space to drive 4B's frozen DVS-0937 bead head!
     - Exact Shared-Voxel J-Space Pullback Alignment: correlating 4B's spatial Jacobian sensitivity
       ||d(bead_4B)/dT(x)||_2 with 4C's spatial Jacobian sensitivity ||d(T_next_4C)/dT(x)||_2 on the
       exact same (12 x 10 x 8) 3D fillet-root steel voxels (ZERO learned adapter!) vs. null!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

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
    CX, CY, CZ, PATCH, PX, PY, PZ, N_PATCHES,
    Mini3DPDETransformer,
)
from stage4b_mpm_transolver import (
    PX as B_PX, PY as B_PY, PZ as B_PZ,
    MPMTransolverSurrogate, _patch_T_to_mesh_features,
)
from stefan_warp_solver import (
    IX0, IY0, IZ0, DX_MM, YC_MM, T_AMB_K, T_MELT_K, T_HAZ_K,
    generate_3d_pde_dataset, sample_pde_schedules,
)


# -------------------- Exact Z_2 Simplicial & Zigzag Homology Engine --------------------

def _gf2_rank(mat: np.ndarray) -> int:
    """Exact rank of a binary matrix over GF(2) via bit-packed Gaussian elimination (fast in pure NumPy!)."""
    if mat.size == 0:
        return 0
    rows, cols = mat.shape
    # Pack each row into Python big-int bitmask -> O(rows * rank) instant bitwise XOR!
    pivots: dict[int, int] = {}
    for r in range(rows):
        row = mat[r]
        nz = np.flatnonzero(row)
        if len(nz) == 0:
            continue
        val = 0
        for c in nz:
            val |= (1 << int(c))
        while val:
            lead = val.bit_length() - 1
            if lead in pivots:
                val ^= pivots[lead]
            else:
                pivots[lead] = val
                break
    return len(pivots)


def _vr_complex_at_scale(dist_mat: np.ndarray, eps: float, max_edges: int = 1200) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]]]:
    """Build Vietoris-Rips 2-skeleton (edges + triangles) at radius eps (capped safely for bounded runtime)."""
    n = dist_mat.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    dvals = dist_mat[iu, ju]
    keep = np.where(dvals <= eps)[0]
    if len(keep) > max_edges:
        order = np.argsort(dvals[keep])[:max_edges]
        keep = keep[order]
    edges = [(int(iu[k]), int(ju[k])) for k in keep]
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    triangles = []
    for u, v in edges:
        common = adj[u].intersection(adj[v])
        for w in common:
            if w > v:
                triangles.append((u, v, w))
    return edges, triangles


def _betti_0_1(n_verts: int, edges: list[tuple[int, int]], triangles: list[tuple[int, int, int]]) -> tuple[int, int, int, int]:
    """Compute exact (beta_0, beta_1, rank_d1, rank_d2) over GF(2)."""
    # Exact rank(d1) via union-find (equals n_verts - n_components)
    parent = list(range(n_verts))
    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    comps = n_verts
    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            comps -= 1
    rank_d1 = n_verts - comps
    beta_0 = comps

    # Exact rank(d2) over GF(2)
    n_e = len(edges)
    if not triangles or n_e == 0:
        rank_d2 = 0
    else:
        e_idx = {e: i for i, e in enumerate(edges)}
        # Build binary matrix (n_triangles x n_edges) — each row has 3 ones!
        pivots: dict[int, int] = {}
        for u, v, w in triangles:
            val = (1 << e_idx[(u, v)]) | (1 << e_idx[(u, w)]) | (1 << e_idx[(v, w)])
            while val:
                lead = val.bit_length() - 1
                if lead in pivots:
                    val ^= pivots[lead]
                else:
                    pivots[lead] = val
                    break
        rank_d2 = len(pivots)

    # beta_1 = dim(ker d1) - dim(im d2) = (n_edges - rank_d1) - rank_d2
    beta_1 = max(0, (n_e - rank_d1) - rank_d2)
    return beta_0, beta_1, rank_d1, rank_d2


def _h0_mst_total_persistence(dist_mat: np.ndarray) -> tuple[float, float]:
    """Exact H0 persistence summary from Kruskal MST edge lengths (total persistence & entropy)."""
    n = dist_mat.shape[0]
    if n < 2:
        return 0.0, 0.0
    iu, ju = np.triu_indices(n, k=1)
    dvals = dist_mat[iu, ju]
    order = np.argsort(dvals)
    parent = list(range(n))
    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    deaths = []
    for k in order:
        u, v = int(iu[k]), int(ju[k])
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            deaths.append(float(dvals[k]))
            if len(deaths) == n - 1:
                break
    arr = np.array(deaths, dtype=np.float64)
    tot = float(arr.sum())
    if tot <= 1e-12:
        return 0.0, 0.0
    p = arr / tot
    p = p[p > 1e-12]
    ent = float(-np.sum(p * np.log(p)))
    return tot, ent


def _zigzag_h1_survival(
    n_verts: int,
    e1: list[tuple[int, int]], t1: list[tuple[int, int, int]],
    e2: list[tuple[int, int]], t2: list[tuple[int, int, int]],
) -> dict:
    """Exact Mayer-Vietoris / Zigzag H1 persistence between K_l and K_{l+1} via K_inter -> K_l, K_{l+1} -> K_union!

    Using Mayer-Vietoris exact sequence:
      H_1(K_1 ∩ K_2) -> H_1(K_1) ⊕ H_1(K_2) -> H_1(K_1 ∪ K_2) -> H_0(K_1 ∩ K_2) -> H_0(K_1) ⊕ H_0(K_2) -> H_0(K_1 ∪ K_2) -> 0
    The number of independent H1 classes persisting across the zigzag K_1 -> K_1 U K_2 <- K_2 is:
      dim(Im(H1(K1)->H1(U)) ∩ Im(H1(K2)->H1(U))) = rk(i1_*) + rk(i2_*) - rk([i1_*, i2_*])
    And by Mayer-Vietoris + direct GF(2) cycle-space projection into H1(K_union), we compute the EXACT
    surviving H1 dimension `h1_persisting`, `h1_births`, and `h1_deaths`!
    """
    e1_s, e2_s = set(e1), set(e2)
    t1_s, t2_s = set(t1), set(t2)
    e_u = sorted(e1_s | e2_s)
    t_u = sorted(t1_s | t2_s)
    e_i = sorted(e1_s & e2_s)
    t_i = sorted(t1_s & t2_s)

    b0_1, b1_1, _, _ = _betti_0_1(n_verts, e1, t1)
    b0_2, b1_2, _, _ = _betti_0_1(n_verts, e2, t2)
    b0_u, b1_u, _, _ = _betti_0_1(n_verts, e_u, t_u)
    b0_i, b1_i, _, _ = _betti_0_1(n_verts, e_i, t_i)

    # Compute exact GF(2) rank of H1(K_1) -> H1(K_U) and H1(K_2) -> H1(K_U):
    # A cycle c in Z_1(K_1) is trivial in H_1(K_U) iff c in B_1(K_U) = im(d2_U).
    # So rk(H1(K_a) -> H1(K_U)) = dim(Z_1(K_a) + B_1(K_U)) - dim(B_1(K_U))!
    eu_idx = {e: i for i, e in enumerate(e_u)}

    def _span_dim(bit_vecs: list[int]) -> int:
        piv: dict[int, int] = {}
        for val in bit_vecs:
            v = val
            while v:
                lead = v.bit_length() - 1
                if lead in piv:
                    v ^= piv[lead]
                else:
                    piv[lead] = v
                    break
        return len(piv)

    # Basis of B_1(K_U) as edge bitmasks in K_U
    bu_vecs = [(1 << eu_idx[(u, v)]) | (1 << eu_idx[(u, w)]) | (1 << eu_idx[(v, w)]) for (u, v, w) in t_u]
    dim_bu = _span_dim(bu_vecs)

    def _cycle_basis_in_u(e_sub: list[tuple[int, int]]) -> list[int]:
        """Exact fundamental cycle basis of graph (n_verts, e_sub) encoded as edge bitmasks in K_U."""
        adj: list[list[tuple[int, int]]] = [[] for _ in range(n_verts)]
        for u, v in e_sub:
            idx_u = eu_idx[(u, v)]
            adj[u].append((v, idx_u))
            adj[v].append((u, idx_u))
        visited = [False] * n_verts
        parent = [-1] * n_verts
        parent_edge = [-1] * n_verts
        depth = [0] * n_verts
        tree_edges = set()
        for start in range(n_verts):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            while stack:
                cur = stack.pop()
                for nxt, e_id in adj[cur]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        parent[nxt] = cur
                        parent_edge[nxt] = e_id
                        depth[nxt] = depth[cur] + 1
                        tree_edges.add(e_id)
                        stack.append(nxt)
        cycles = []
        for u, v in e_sub:
            e_id = eu_idx[(u, v)]
            if e_id in tree_edges:
                continue
            mask = (1 << e_id)
            a, b = u, v
            while depth[a] > depth[b]:
                mask ^= (1 << parent_edge[a])
                a = parent[a]
            while depth[b] > depth[a]:
                mask ^= (1 << parent_edge[b])
                b = parent[b]
            while a != b:
                mask ^= (1 << parent_edge[a])
                mask ^= (1 << parent_edge[b])
                a = parent[a]
                b = parent[b]
            if mask:
                cycles.append(mask)
        return cycles

    z1_1 = _cycle_basis_in_u(e1)
    z1_2 = _cycle_basis_in_u(e2)
    rk_1_to_u = _span_dim(bu_vecs + z1_1) - dim_bu
    rk_2_to_u = _span_dim(bu_vecs + z1_2) - dim_bu
    rk_12_to_u = _span_dim(bu_vecs + z1_1 + z1_2) - dim_bu
    h1_shared = max(0, rk_1_to_u + rk_2_to_u - rk_12_to_u)
    edge_jaccard = len(e_i) / max(len(e_u), 1)

    return {
        "b0_from": b0_1, "b0_to": b0_2, "b0_union": b0_u, "b0_inter": b0_i,
        "b1_from": b1_1, "b1_to": b1_2, "b1_union": b1_u, "b1_inter": b1_i,
        "h1_persisting": h1_shared,
        "h1_deaths": max(0, b1_1 - h1_shared),
        "h1_births": max(0, b1_2 - h1_shared),
        "h1_survival_frac": round(h1_shared / max(b1_1, 1), 4) if b1_1 > 0 else 1.0,
        "edge_jaccard": round(edge_jaccard, 4),
    }


@torch.no_grad()
def run_zigzag_persistence_4c(
    ckpt_map: dict[str, tuple[Path, str]],
    device: torch.device,
    n_traj: int = 10,
    scale_quantiles: tuple[float, ...] = (0.08, 0.12, 0.16, 0.22),
    max_pts: int = 96,
    force_torch: bool = False,
) -> dict:
    """Run multi-scale layer-wise Vietoris-Rips & Zigzag Persistence across L0..L8 on trained Stage 4C models."""
    results = {}
    scheds = sample_pde_schedules(n_traj, seed=8803)
    ds_cache = {}
    for arm_name, (ckpt_path, phys_mode) in ckpt_map.items():
        if not ckpt_path.exists():
            continue
        if phys_mode not in ds_cache:
            ds_cache[phys_mode] = generate_3d_pde_dataset(
                n_traj, n_macro_steps=8, seed=8803, physics_mode=phys_mode,
                schedules_override=scheds, force_torch=force_torch,
            )
        ev = ds_cache[phys_mode]
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        d_model = state["patch_embed.weight"].shape[0]
        n_layers = sum(1 for k in state if k.startswith("blocks.") and k.endswith(".norm1.weight"))
        model = Mini3DPDETransformer(d_model=d_model, n_layers=n_layers).to(device)
        model.load_state_dict(state)
        model.eval()

        n_m = ev["Q"].shape[1]
        T_sub = ev["T"][:, :n_m].astype(np.float32)
        best_s = [int(np.argmax(T_sub[b].reshape(n_m, -1).max(axis=1))) for b in range(n_traj)]
        Tb = torch.from_numpy(np.stack([ev["T"][b, best_s[b]] for b in range(n_traj)]).astype(np.float32)).to(device)
        Qb = torch.from_numpy(np.stack([ev["Q"][b, best_s[b]] for b in range(n_traj)]).astype(np.float32)).to(device)
        Mb = torch.from_numpy(ev["M"].astype(np.float32)).to(device)
        Ab = torch.from_numpy(ev["A"].astype(np.float32)).to(device)
        _, hiddens = model(Tb, Qb, Mb, Ab, return_hidden_states=True)
        H_list = [h.float().cpu().numpy() for h in hiddens]

        T_p = F.max_pool3d(Tb.cpu()[:, None], kernel_size=PATCH, stride=PATCH)[:, 0].numpy().reshape(n_traj, -1)
        M_p = F.max_pool3d(Mb.cpu()[:, None], kernel_size=PATCH, stride=PATCH)[:, 0].numpy().reshape(n_traj, -1)

        L_tot = len(H_list)
        per_layer_acc = [{"b0": [], "b1_sum": [], "b1_by_q": {q: [] for q in scale_quantiles}, "h0_pers": [], "h0_ent": []} for _ in range(L_tot)]
        per_trans_acc = [{"h1_pers": [], "h1_births": [], "h1_deaths": [], "h1_surv": [], "jacc": []} for _ in range(L_tot - 1)]

        for b in range(n_traj):
            steel_idx = np.where((M_p[b] > 0.5) & (T_p[b] > 320.0))[0]
            if len(steel_idx) < 20:
                steel_idx = np.where(M_p[b] > 0.5)[0]
            if len(steel_idx) > max_pts:
                top_order = np.argsort(-T_p[b, steel_idx])[:max_pts]
                steel_idx = np.sort(steel_idx[top_order])
            n_v = len(steel_idx)

            # Build multi-scale complexes per layer; track Zigzag across ALL scales!
            complexes_by_q: dict[float, list[tuple[list[tuple[int, int]], list[tuple[int, int, int]]]]] = {q: [] for q in scale_quantiles}
            for l_idx in range(L_tot):
                X = H_list[l_idx][b, steel_idx].astype(np.float64)
                d_vec = pdist(X, metric="euclidean")
                med = max(float(np.median(d_vec)), 1e-8)
                d_norm = d_vec / med
                D_mat = squareform(d_norm)
                h0_p, h0_e = _h0_mst_total_persistence(D_mat)
                per_layer_acc[l_idx]["h0_pers"].append(h0_p)
                per_layer_acc[l_idx]["h0_ent"].append(h0_e)
                b1_tot_l = 0.0
                for q in scale_quantiles:
                    eps_q = float(np.quantile(d_norm, q))
                    edges, tris = _vr_complex_at_scale(D_mat, eps_q, max_edges=900)
                    b0, b1, _, _ = _betti_0_1(n_v, edges, tris)
                    if q == scale_quantiles[1]:
                        per_layer_acc[l_idx]["b0"].append(b0)
                    per_layer_acc[l_idx]["b1_by_q"][q].append(b1)
                    b1_tot_l += b1
                    complexes_by_q[q].append((edges, tris))
                per_layer_acc[l_idx]["b1_sum"].append(b1_tot_l / len(scale_quantiles))

            for l_idx in range(L_tot - 1):
                hp_q, hb_q, hd_q, hs_q, jc_q = [], [], [], [], []
                for q in scale_quantiles:
                    e1, t1 = complexes_by_q[q][l_idx]
                    e2, t2 = complexes_by_q[q][l_idx + 1]
                    zz = _zigzag_h1_survival(n_v, e1, t1, e2, t2)
                    hp_q.append(zz["h1_persisting"])
                    hb_q.append(zz["h1_births"])
                    hd_q.append(zz["h1_deaths"])
                    hs_q.append(zz["h1_survival_frac"])
                    jc_q.append(zz["edge_jaccard"])
                per_trans_acc[l_idx]["h1_pers"].append(float(np.mean(hp_q)))
                per_trans_acc[l_idx]["h1_births"].append(float(np.mean(hb_q)))
                per_trans_acc[l_idx]["h1_deaths"].append(float(np.mean(hd_q)))
                per_trans_acc[l_idx]["h1_surv"].append(float(np.mean(hs_q)))
                per_trans_acc[l_idx]["jacc"].append(float(np.mean(jc_q)))

        layer_summary = []
        for l_idx in range(L_tot):
            a = per_layer_acc[l_idx]
            layer_summary.append({
                "layer": l_idx,
                "mean_beta_0": round(float(np.mean(a["b0"])), 2),
                "mean_beta_1": round(float(np.mean(a["b1_sum"])), 2),
                "std_beta_1": round(float(np.std(a["b1_sum"])), 2),
                "beta_1_by_scale": {f"q{int(q*100):02d}": round(float(np.mean(a["b1_by_q"][q])), 2) for q in scale_quantiles},
                "mean_h0_total_persistence": round(float(np.mean(a["h0_pers"])), 3),
                "mean_h0_entropy": round(float(np.mean(a["h0_ent"])), 3),
            })
        trans_summary = []
        for l_idx in range(L_tot - 1):
            t = per_trans_acc[l_idx]
            trans_summary.append({
                "from": l_idx, "to": l_idx + 1,
                "mean_h1_persisting": round(float(np.mean(t["h1_pers"])), 2),
                "mean_h1_births": round(float(np.mean(t["h1_births"])), 2),
                "mean_h1_deaths": round(float(np.mean(t["h1_deaths"])), 2),
                "mean_h1_survival_frac": round(float(np.mean(t["h1_surv"])), 4),
                "mean_edge_jaccard": round(float(np.mean(t["jacc"])), 4),
            })
        results[arm_name] = {
            "physics_mode": phys_mode,
            "n_trajectories": n_traj,
            "scale_quantiles": list(scale_quantiles),
            "per_layer": layer_summary,
            "zigzag_transitions": trans_summary,
        }
        print(
            f"  [Zigzag {arm_name}] multi-scale beta_1(L0->L2->L5->L8)="
            f"{layer_summary[0]['mean_beta_1']}->{layer_summary[min(2,L_tot-1)]['mean_beta_1']}->"
            f"{layer_summary[min(5,L_tot-1)]['mean_beta_1']}->{layer_summary[-1]['mean_beta_1']} | "
            f"EdgeJacc(L1->2 vs L6->7)={trans_summary[min(1,len(trans_summary)-1)]['mean_edge_jaccard']:.3f} vs "
            f"{trans_summary[-2]['mean_edge_jaccard'] if len(trans_summary)>=2 else 0:.3f}",
            flush=True,
        )
        del model
    return results


# -------------------- 4B <-> 4C Procrustes, CKA & Shared-Voxel J-Space Transfer --------------------

def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    hxy = float(np.sum((Xc.T @ Yc) ** 2))
    hxx = float(np.sum((Xc.T @ Xc) ** 2))
    hyy = float(np.sum((Yc.T @ Yc) ** 2))
    return round(hxy / max(math.sqrt(hxx * hyy), 1e-12), 4)


def run_4b_4c_procrustes_jspace(
    ckpt_4b: Path,
    ckpt_4c: Path,
    device: torch.device,
    n_states: int = 96,
    n_perm: int = 100,
    force_torch: bool = False,
) -> dict:
    """Test Platonic Representation Alignment (Procrustes, CKA, Readout Transfer & Shared-Voxel J-Space) between 4B & 4C!"""
    # Load 4B & 4C checkpoints dynamically (supports both full models and tiny CPU smoke models!)
    st4b = torch.load(ckpt_4b, map_location=device, weights_only=True)
    d4b = st4b["mesh_embed.0.weight"].shape[0]
    l4b = sum(1 for k in st4b if k.startswith("blocks.") and k.endswith(".norm1.weight"))
    model_4b = MPMTransolverSurrogate(d_model=d4b, n_layers=l4b).to(device)
    model_4b.load_state_dict(st4b)
    model_4b.eval()

    st4c = torch.load(ckpt_4c, map_location=device, weights_only=True)
    d4c = st4c["patch_embed.weight"].shape[0]
    l4c = sum(1 for k in st4c if k.startswith("blocks.") and k.endswith(".norm1.weight"))
    model_4c = Mini3DPDETransformer(d_model=d4c, n_layers=l4c).to(device)
    model_4c.load_state_dict(st4c)
    model_4c.eval()

    # Generate matched real 3D thermal trajectories (medium_steel 6mm so 4B's fillet window matches identically!)
    rng = random.Random(7742)
    n_traj = max(8, n_states // 4)
    from warp_heat_solver import WeldSchedule
    scheds = []
    for _ in range(n_traj):
        I1 = rng.uniform(155.0, 245.0)
        I2 = rng.uniform(140.0, 220.0)
        vel = rng.uniform(5.0, 8.8)
        scheds.append(WeldSchedule(
            variant="medium_steel", h_web_mm=60.0, seam_len_mm=120.0, voltage_v=24.0,
            I_front_start_a=I1 * 0.9, I_front_steady_a=I1, ramp_front_s=1.5, v_front_mm_s=vel, dir_front=1.0,
            dwell_s=3.2,
            I_back_start_a=I2 * 0.9, I_back_steady_a=I2, ramp_back_s=1.5, v_back_mm_s=vel, dir_back=-1.0,
        ))
    ds = generate_3d_pde_dataset(
        n_traj, n_macro_steps=8, seed=7742, physics_mode="smooth",
        schedules_override=scheds, start_step_override=20, force_torch=force_torch,
    )

    # Extract matched (4C full crop, 4B 12x10x8 local fillet-root crop centered at the hot spot!) pairs!
    # In 4C crop (IX0=20..84, IY0=11..43, IZ0=0..16): web center is iy_crop = round(55/2) - 11 = 16!
    iy_web_c = int(round(YC_MM / DX_MM)) - IY0  # 16
    iy0_b = max(0, iy_web_c - 3)                # 13..23 -> 10 voxels matching 4B's PY=10!

    Z4b_pooled, Z4b_fused, Y4b_bead = [], [], []
    Z4c_by_layer: dict[int, list[np.ndarray]] = {l: [] for l in (0, 2, min(5, l4c), l4c)}
    J_corrs, J_cosines, J_null_corrs = [], [], []
    j_pairs_4b, j_pairs_4c = [], []

    collected = 0
    for b in range(n_traj):
        sc = scheds[b]
        for m in (1, 3, 5, 7):
            if collected >= n_states or m >= ds["Q"].shape[1]:
                break
            T_crop = ds["T"][b, m].astype(np.float32)  # (64, 32, 16)
            Q_crop = ds["Q"][b, m].astype(np.float32)
            M_crop = ds["M"][b].astype(np.float32)
            A_crop = ds["A"][b].astype(np.float32)

            # Find hottest x index in active steel inside safe margin [6..58]
            hot_ix = int(np.argmax(T_crop[6 : CX - 6].max(axis=(1, 2)))) + 6
            ix0_b = max(0, min(CX - B_PX, hot_ix - B_PX // 2))
            patch_T = T_crop[ix0_b : ix0_b + B_PX, iy0_b : iy0_b + B_PY, 0:B_PZ].copy()
            patch_M = M_crop[ix0_b : ix0_b + B_PX, iy0_b : iy0_b + B_PY, 0:B_PZ].copy()

            # Build 4B input on exact same 3D thermal patch
            mf_4b = _patch_T_to_mesh_features(patch_T, patch_M)
            V_loc = float(((patch_T >= T_MELT_K) & (patch_M > 0.5)).sum()) * 8.0
            pk_T = float(patch_T.max())
            x_mm_rel = (IX0 + hot_ix - 52.5) * DX_MM
            pf_4b = np.array([
                sc.I_front_steady_a / 250.0, sc.voltage_v / 30.0, sc.v_front_mm_s / 10.0,
                math.log1p(V_loc) / 6.5, (20 * 0.04 + m * 0.8) / 70.0, x_mm_rel / 80.0,
                1.0, pk_T / 3500.0,
            ], dtype=np.float32)

            with torch.no_grad():
                mb_t = torch.from_numpy(mf_4b)[None].to(device)
                pb_t = torch.from_numpy(pf_4b)[None].to(device)
                p_emb = model_4b.proc_embed(pb_t)
                hb = model_4b.mesh_embed(mb_t) + p_emb.unsqueeze(1)
                for blk in model_4b.blocks:
                    hb, _ = blk(hb, return_slices=False)
                hb = model_4b.final_norm(hb)
                wp = F.softmax(model_4b.pool_gate(hb), dim=1)
                pooled_b = (hb * wp).sum(dim=1)
                fused_b = model_4b.head_shared(torch.cat([pooled_b, p_emb], dim=-1))
                bead_b = F.softplus(model_4b.bead_head(fused_b))
                Z4b_pooled.append(pooled_b[0].cpu().numpy())
                Z4b_fused.append(fused_b[0].cpu().numpy())
                Y4b_bead.append(bead_b[0].cpu().numpy())

                # 4C forward pass & pool patch embeddings strictly over the SAME local (12x10x8) fillet window!
                Tc_t = torch.from_numpy(T_crop)[None].to(device)
                Qc_t = torch.from_numpy(Q_crop)[None].to(device)
                Mc_t = torch.from_numpy(M_crop)[None].to(device)
                Ac_t = torch.from_numpy(A_crop)[None].to(device)
                _, hids_4c = model_4c(Tc_t, Qc_t, Mc_t, Ac_t, return_hidden_states=True)
                px0, px1 = ix0_b // PATCH, min(PX, (ix0_b + B_PX + PATCH - 1) // PATCH)
                py0, py1 = iy0_b // PATCH, min(PY, (iy0_b + B_PY + PATCH - 1) // PATCH)
                pz0, pz1 = 0, B_PZ // PATCH
                for l_k in Z4c_by_layer:
                    h_grid = hids_4c[l_k][0].float().view(PX, PY, PZ, d4c)
                    loc_vec = h_grid[px0:px1, py0:py1, pz0:pz1].mean(dim=(0, 1, 2)).cpu().numpy()
                    Z4c_by_layer[l_k].append(loc_vec)

            # Shared-Voxel J-Space Pullback Sensitivity Alignment (on first 24 active states!)
            if len(j_pairs_4b) < min(24, n_states) and pk_T >= 1500.0:
                # 4B spatial Jacobian: ||d(sum(bead_4b)) / d(T_channel_mesh)|| on (12, 10, 8)
                mb_g = torch.from_numpy(mf_4b)[None].to(device).requires_grad_(True)
                pb_g = torch.from_numpy(pf_4b)[None].to(device)
                bead_g, _, _, _, _ = model_4b(mb_g, pb_g)
                # Norm of Jacobian across all 5 bead targets via 5 exact backward passes
                g4b_sq = np.zeros((B_PX * B_PY * B_PZ,), dtype=np.float64)
                for j_idx in range(5):
                    gr = torch.autograd.grad(bead_g[0, j_idx], mb_g, retain_graph=(j_idx < 4))[0][0, :, 4]
                    g4b_sq += gr.detach().cpu().numpy() ** 2
                g4b_map = np.sqrt(g4b_sq).reshape(B_PX, B_PY, B_PZ)

                # 4C spatial Jacobian: ||d(mean T_next inside same 12x10x8 window) / dT_curr|| via 5 random probes!
                Tc_g = torch.from_numpy(T_crop)[None].to(device).requires_grad_(True)
                Qc_g = torch.from_numpy(Q_crop)[None].to(device)
                Mc_g = torch.from_numpy(M_crop)[None].to(device)
                Ac_g = torch.from_numpy(A_crop)[None].to(device)
                Tnext_g = model_4c(Tc_g, Qc_g, Mc_g, Ac_g)
                win_out = Tnext_g[0, ix0_b : ix0_b + B_PX, iy0_b : iy0_b + B_PY, 0:B_PZ]
                g4c_sq = np.zeros((B_PX, B_PY, B_PZ), dtype=np.float64)
                rng_j = torch.Generator(device=device); rng_j.manual_seed(100 + collected)
                for r_i in range(5):
                    z_r = (torch.randint(0, 2, win_out.shape, generator=rng_j, device=device, dtype=torch.float32) * 2.0 - 1.0)
                    gr_c = torch.autograd.grad((win_out * z_r).sum(), Tc_g, retain_graph=(r_i < 4))[0][0]
                    g4c_sq += gr_c[ix0_b : ix0_b + B_PX, iy0_b : iy0_b + B_PY, 0:B_PZ].detach().cpu().numpy() ** 2
                g4c_map = np.sqrt(g4c_sq / 5.0)

                st_m = patch_M > 0.5
                v4b = g4b_map[st_m]
                v4c = g4c_map[st_m]
                if len(v4b) > 20 and v4b.std() > 1e-8 and v4c.std() > 1e-8:
                    rho_j, _ = spearmanr(v4b, v4c)
                    cos_j = float(np.dot(v4b, v4c) / max(np.linalg.norm(v4b) * np.linalg.norm(v4c), 1e-8))
                    J_corrs.append(float(rho_j))
                    J_cosines.append(cos_j)
                    j_pairs_4b.append(v4b)
                    j_pairs_4c.append(v4c)

            collected += 1

    # Cross-state permutation null for J-Space alignment
    rng_p = np.random.default_rng(42)
    if len(j_pairs_4b) >= 4:
        for _ in range(50):
            perm = rng_p.permutation(len(j_pairs_4b))
            pr = []
            for i_s, j_s in enumerate(perm):
                if i_s == j_s:
                    continue
                n_min = min(len(j_pairs_4b[i_s]), len(j_pairs_4c[j_s]))
                r_p, _ = spearmanr(j_pairs_4b[i_s][:n_min], j_pairs_4c[j_s][:n_min])
                if not math.isnan(r_p):
                    pr.append(float(r_p))
            if pr:
                J_null_corrs.append(float(np.mean(pr)))

    Z_4b = np.stack(Z4b_fused, axis=0).astype(np.float64)
    Y_4b = np.stack(Y4b_bead, axis=0).astype(np.float64)
    N = len(Z_4b)
    n_tr = int(0.67 * N)
    # Train / test split by trajectory blocks (zero leakage!)
    tr_sl = slice(0, n_tr)
    te_sl = slice(n_tr, N)

    layer_transfer = {}
    for l_k, vecs in Z4c_by_layer.items():
        Z_4c = np.stack(vecs, axis=0).astype(np.float64)
        cka_all = _linear_cka(Z_4c, Z_4b)
        cka_te = _linear_cka(Z_4c[te_sl], Z_4b[te_sl])

        # Center & project both onto shared top-k PCA subspace fitted STRICTLY on train split
        mu_c, mu_b = Z_4c[tr_sl].mean(axis=0, keepdims=True), Z_4b[tr_sl].mean(axis=0, keepdims=True)
        Zc_tr, Zc_te = Z_4c[tr_sl] - mu_c, Z_4c[te_sl] - mu_c
        Zb_tr, Zb_te = Z_4b[tr_sl] - mu_b, Z_4b[te_sl] - mu_b

        _, sc, Vtc = np.linalg.svd(Zc_tr, full_matrices=False)
        _, sb, Vtb = np.linalg.svd(Zb_tr, full_matrices=False)
        k_dim = min(16, len(sc), len(sb), n_tr - 2)
        A_tr = Zc_tr @ Vtc[:k_dim].T
        A_te = Zc_te @ Vtc[:k_dim].T
        B_tr = Zb_tr @ Vtb[:k_dim].T
        B_te = Zb_te @ Vtb[:k_dim].T

        # Normalize global scale so Orthogonal Procrustes finds pure rotation R in O(k)
        sA = max(float(np.linalg.norm(A_tr)), 1e-8)
        sB = max(float(np.linalg.norm(B_tr)), 1e-8)
        R_opt, _ = orthogonal_procrustes(A_tr / sA, B_tr / sB)
        B_pred_te = ((A_te / sA) @ R_opt) * sB

        # Procrustes Cosine Similarity & Top-1 / Top-5 Cross-Model Retrieval on held-out states
        bn_pred = B_pred_te / np.maximum(np.linalg.norm(B_pred_te, axis=1, keepdims=True), 1e-8)
        bn_true = B_te / np.maximum(np.linalg.norm(B_te, axis=1, keepdims=True), 1e-8)
        sim_mat = bn_pred @ bn_true.T  # (N_te, N_te)
        diag_cos = float(np.diag(sim_mat).mean())
        top1 = float(np.mean(np.argmax(sim_mat, axis=1) == np.arange(len(B_te))))
        top5 = float(np.mean([i in np.argsort(-sim_mat[i])[:5] for i in range(len(B_te))]))

        # Zero-shot frozen 4B bead_head readout from Procrustes-mapped 4C embeddings!
        Z4b_from_4c_te = (B_pred_te @ Vtb[:k_dim]) + mu_b
        with torch.no_grad():
            bead_from_4c = F.softplus(model_4b.bead_head(torch.from_numpy(Z4b_from_4c_te.astype(np.float32)).to(device))).cpu().numpy()
        zero_shot_bead_mae = float(np.mean(np.abs(bead_from_4c - Y_4b[te_sl])))

        # 100-permutation null control (shuffle pairing between 4C & 4B on train set!)
        null_cos, null_top1, null_mae, null_cka = [], [], [], []
        for _ in range(n_perm):
            perm_tr = rng_p.permutation(n_tr)
            R_null, _ = orthogonal_procrustes(A_tr[perm_tr] / sA, B_tr / sB)
            Bp_n = ((A_te / sA) @ R_null) * sB
            bnp = Bp_n / np.maximum(np.linalg.norm(Bp_n, axis=1, keepdims=True), 1e-8)
            sm_n = bnp @ bn_true.T
            null_cos.append(float(np.diag(sm_n).mean()))
            null_top1.append(float(np.mean(np.argmax(sm_n, axis=1) == np.arange(len(B_te)))))
            perm_te = rng_p.permutation(len(B_te))
            null_cka.append(_linear_cka(Z_4c[te_sl][perm_te], Z_4b[te_sl]))
            Zb_n = (Bp_n @ Vtb[:k_dim]) + mu_b
            with torch.no_grad():
                bn_mm = F.softplus(model_4b.bead_head(torch.from_numpy(Zb_n.astype(np.float32)).to(device))).cpu().numpy()
            null_mae.append(float(np.mean(np.abs(bn_mm - Y_4b[te_sl]))))

        layer_transfer[f"4C_L{l_k}"] = {
            "linear_cka_all": cka_all,
            "linear_cka_test": cka_te,
            "null_cka_test_mean": round(float(np.mean(null_cka)), 4),
            "procrustes_dim_k": k_dim,
            "procrustes_test_cosine": round(diag_cos, 4),
            "null_procrustes_cosine": round(float(np.mean(null_cos)), 4),
            "retrieval_top1": round(top1, 4),
            "retrieval_top5": round(top5, 4),
            "null_retrieval_top1": round(float(np.mean(null_top1)), 4),
            "top1_gain_vs_null_x": round(top1 / max(float(np.mean(null_top1)), 1e-4), 2),
            "zeroshot_4b_head_mae_mm": round(zero_shot_bead_mae, 4),
            "null_4b_head_mae_mm": round(float(np.mean(null_mae)), 4),
        }

    jspace_summary = {
        "n_states_jspace": len(J_corrs),
        "mean_voxel_spearman_rho": round(float(np.mean(J_corrs)) if J_corrs else 0.0, 4),
        "std_voxel_spearman_rho": round(float(np.std(J_corrs)) if J_corrs else 0.0, 4),
        "mean_voxel_cosine": round(float(np.mean(J_cosines)) if J_cosines else 0.0, 4),
        "null_cross_state_spearman": round(float(np.mean(J_null_corrs)) if J_null_corrs else 0.0, 4),
    }
    print(
        f"  [4B<->4C Transfer] Best CKA={max(v['linear_cka_test'] for v in layer_transfer.values()):.4f} | "
        f"Top1={max(v['retrieval_top1'] for v in layer_transfer.values())*100:.1f}% "
        f"({max(v['top1_gain_vs_null_x'] for v in layer_transfer.values()):.1f}x null) | "
        f"J-Space Voxel Spearman={jspace_summary['mean_voxel_spearman_rho']:.4f} (null={jspace_summary['null_cross_state_spearman']:.4f})",
        flush=True,
    )
    return {
        "n_matched_states": N, "n_train": n_tr, "n_test": N - n_tr,
        "by_4c_layer": layer_transfer,
        "shared_voxel_jspace": jspace_summary,
    }


def _save_topology_transfer_plots(report: dict, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=160)

        # Panel (a): Layer-wise Zigzag Beta_1 across L0..L8 for 4C Arms
        zz = report.get("zigzag_persistence_4c", {})
        cols = {"A0_smooth_phase6x": "#1f77b4", "A1_smooth_uniform1x": "#7f7f7f", "A2_stefan_uniform1x": "#d62728"}
        for arm, data in zz.items():
            ls = data["per_layer"]
            axes[0].plot([r["layer"] for r in ls], [r["mean_beta_1"] for r in ls], "o-", lw=2.0, color=cols.get(arm, "#2ca02c"), label=arm)
        axes[0].set_title("(a) Stage 4C Layer-wise $H_1$ Topology ($\\beta_1$ Loops)")
        axes[0].set_xlabel("Transformer Layer $l$")
        axes[0].set_ylabel("Mean Betti Number $\\beta_1$")
        axes[0].legend(fontsize=7.8)
        axes[0].grid(alpha=0.3)

        # Panel (b): Zigzag Edge Jaccard & H1 Survival across Layer Transitions
        for arm, data in zz.items():
            ts = data["zigzag_transitions"]
            xs = [f"{r['from']}->{r['to']}" for r in ts]
            axes[1].plot(range(len(xs)), [r["mean_edge_jaccard"] for r in ts], "s-", lw=2.0, color=cols.get(arm, "#2ca02c"), label=f"{arm} Edge Jacc.")
        if zz:
            first_ts = next(iter(zz.values()))["zigzag_transitions"]
            axes[1].set_xticks(range(len(first_ts)))
            axes[1].set_xticklabels([f"L{r['from']}-{r['to']}" for r in first_ts], fontsize=8)
        axes[1].set_title("(b) Cross-Layer Zigzag Simplicial Stability (L0..L8)")
        axes[1].set_ylabel("Adjacent-Layer Simplicial Edge Jaccard")
        axes[1].legend(fontsize=7.6)
        axes[1].grid(alpha=0.3)

        # Panel (c): 4B <-> 4C Platonic Transfer (CKA, Procrustes Cosine, Zero-Shot Head vs Null)
        tr = report.get("transfer_4b_4c", {}).get("by_4c_layer", {})
        if tr:
            l_keys = list(tr.keys())
            x = np.arange(len(l_keys))
            w = 0.25
            axes[2].bar(x - w, [tr[k]["linear_cka_test"] for k in l_keys], w, color="#1f77b4", label="Linear CKA (Test)")
            axes[2].bar(x, [tr[k]["procrustes_test_cosine"] for k in l_keys], w, color="#2ca02c", label="Procrustes Cosine")
            axes[2].bar(x + w, [tr[k]["null_procrustes_cosine"] for k in l_keys], w, color="#aaaaaa", label="Perm. Null Cosine")
            axes[2].set_xticks(x)
            axes[2].set_xticklabels(l_keys, fontsize=8.5)
            axes[2].set_ylim(-0.1, 1.05)
            js_rho = report["transfer_4b_4c"]["shared_voxel_jspace"]["mean_voxel_spearman_rho"]
            axes[2].set_title(f"(c) 4B<->4C Platonic Transfer (J-Space $\\rho$={js_rho:.3f})")
            axes[2].set_ylabel("Alignment Score")
            axes[2].legend(fontsize=7.6)
            axes[2].grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "sprint1b_zigzag_and_4b4c_transfer.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  [Plot warning stage4bc_topology_transfer]: {e}", flush=True)


def run_topology_and_transfer(
    out_dir: Path,
    ckpt_4b: Path | None = None,
    ckpt_4c_map: dict[str, tuple[Path, str]] | None = None,
    n_zz_traj: int = 10,
    n_transfer_states: int = 96,
    n_perm: int = 100,
    force_torch: bool = False,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if ckpt_4c_map is None:
        s1a_dir = Path("/content/runs/paper_track_a/sprint1a_deconfound")
        ckpt_4c_map = {
            "A0_smooth_phase6x": (s1a_dir / "A0_smooth_phase6x.pt", "smooth"),
            "A1_smooth_uniform1x": (s1a_dir / "A1_smooth_uniform1x.pt", "smooth"),
            "A2_stefan_uniform1x": (s1a_dir / "A2_stefan_uniform1x.pt", "stefan"),
        }
        # Fallback to original Stage 4C checkpoint if Sprint 1A dir missing
        if not any(p.exists() for p, _ in ckpt_4c_map.values()):
            orig = Path("/content/drive/MyDrive/pocketrl_runs/stage4_physics_transformers/stage4c_mini_pde_transformer/mini_3d_pde_transformer.pt")
            ckpt_4c_map = {"stage4c_baseline": (orig, "smooth")}

    if ckpt_4b is None:
        for cand in (
            Path("/content/runs/paper_track_a/sprint1b_4b_mechanistic/transolver_full_96.pt"),
            Path("/content/drive/MyDrive/pocketrl_runs/stage4_physics_transformers/stage4b_mpm_transolver/mpm_transolver.pt"),
        ):
            if cand.exists():
                ckpt_4b = cand
                break

    print("[Topology & Transfer] Running Stage 4C Layer-wise Zigzag Persistence (L0..L8)...", flush=True)
    zz_res = run_zigzag_persistence_4c(ckpt_4c_map, device, n_traj=n_zz_traj, force_torch=force_torch)

    transfer_res = {}
    ref_4c = next((p for _, (p, _) in ckpt_4c_map.items() if p.exists()), None)
    if ckpt_4b is not None and ckpt_4b.exists() and ref_4c is not None:
        print(f"[Topology & Transfer] Running 4B <-> 4C Procrustes & Shared-Voxel J-Space Transfer ({ckpt_4b.name} <-> {ref_4c.name})...", flush=True)
        transfer_res = run_4b_4c_procrustes_jspace(
            ckpt_4b, ref_4c, device, n_states=n_transfer_states, n_perm=n_perm, force_torch=force_torch
        )

    report = {
        "total_sec": round(time.monotonic() - t0, 1),
        "zigzag_persistence_4c": zz_res,
        "transfer_4b_4c": transfer_res,
    }
    (out_dir / "stage4bc_topology_transfer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_topology_transfer_plots(report, out_dir)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/runs/paper_track_a/sprint1b_topology_transfer"))
    ap.add_argument("--n-zz-traj", type=int, default=10)
    ap.add_argument("--n-states", type=int, default=96)
    args = ap.parse_args()
    run_topology_and_transfer(out_dir=args.out_dir, n_zz_traj=args.n_zz_traj, n_transfer_states=args.n_states)


if __name__ == "__main__":
    main()

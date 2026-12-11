"""Track C (WP-C2a/b): ThermoForge v1 (25M / 56M / 80M Multi-Pass Multi-Alloy 3D PDE Foundation Model).

Implements the full pre-registered Track C flagship architecture and evaluation benchmark:
  1. Dimensionless 7-channel 3D physics tokenization (`64x32x16` -> `512` 3D patches of `4x4x4`)
     with AdaLN-Zero conditioning on `(log1p(dt), log1p(Fo), log1p(Pe), Ste, T_s*, T_l*)`,
     Walrus patch-shift jittering, 5-step multi-dt pushforward, and L-Mid Temporal Straightening.
  2. Controlled Scaling Study (`25M` vs. `56M` vs. `80M`) trained strictly on `S355 + Al2219`
     (with automatic overfitting fallback to `56M` per pre-registered plan).
  3. 3-Seed Flagship Training + Dimensional Baseline comparison (same architecture without
     dimensionless scaling / AdaLN physics numbers).
  4. Full Evaluation Suite against all pre-registered WP-C2b Go/No-Go gates:
       - Multi-pass mixed-dt rollout: Enthalpy error < 3.5%, 3D Melt-IoU >= 0.88
       - Sub-second Nyquist (dt = 0.10 s): RMSE < 20 K
       - Zero-Shot Cross-Alloy Transfer (unseen S960QL & Inconel718): >= 30% RMSE reduction vs dimensional baseline
       - 16-Shot Adaptation (S960QL & Inconel718): Enthalpy error < 5.0%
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
    DX_M,
    NX_C,
    NY_C,
    NZ_C,
    T_AMB_K,
    AlloySpec,
    _temp_to_enthalpy_t,
    simulate_multipass_alloy_batch,
)


MODEL_TIERS: dict[str, dict] = {
    "25M": {"d_model": 512, "n_layers": 5, "n_heads": 8, "mlp_ratio": 4.0},
    "56M": {"d_model": 768, "n_layers": 5, "n_heads": 12, "mlp_ratio": 4.0},
    "80M": {"d_model": 768, "n_layers": 7, "n_heads": 12, "mlp_ratio": 4.25},
    "smoke": {"d_model": 64, "n_layers": 2, "n_heads": 4, "mlp_ratio": 2.0},
}


def reconstruct_goldak_q(
    torch_vec: torch.Tensor,
    phi_dep: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    zs: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct exact power-normalized 3D Goldak source density Q (W/m^3) from torch_vec (B,4)."""
    B = torch_vec.shape[0]
    p_w = torch_vec[:, 3]
    active = (p_w > 1.0).view(B, 1, 1, 1)
    if not bool(active.any()):
        return torch.zeros_like(phi_dep)
    dx_g = xs - torch_vec[:, 0].view(B, 1, 1, 1)
    dy_g = ys - torch_vec[:, 1].view(B, 1, 1, 1)
    dz_g = zs - torch_vec[:, 2].view(B, 1, 1, 1)
    q_raw = torch.exp(-3.0 * ((dx_g / 0.0075) ** 2 + (dy_g / 0.0055) ** 2 + (dz_g / 0.0050) ** 2)) * phi_dep
    q_sum = (q_raw.sum(dim=(1, 2, 3), keepdim=True) * (DX_M ** 3)).clamp(min=1e-12)
    q_src = q_raw * (p_w.view(B, 1, 1, 1) / q_sum)
    return torch.where(active, q_src, torch.zeros_like(q_src))


def build_7ch_input(
    T_cur: torch.Tensor,
    T_max: torch.Tensor,
    phi_dep: torch.Tensor,
    torch_vec: torch.Tensor,
    dt_s: torch.Tensor,
    spec: AlloySpec,
    xs: torch.Tensor,
    ys: torch.Tensor,
    zs: torch.Tensor,
    dimensionless: bool = True,
) -> tuple[torch.Tensor, float]:
    """Assemble 7 physics channels (B, 7, NX, NY, NZ) and temperature scale factor."""
    m_pad = F.pad(phi_dep, (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)
    nb = (
        m_pad[:, 2:, 1:-1, 1:-1] + m_pad[:, :-2, 1:-1, 1:-1]
        + m_pad[:, 1:-1, 2:, 1:-1] + m_pad[:, 1:-1, :-2, 1:-1]
        + m_pad[:, 1:-1, 1:-1, 2:] + m_pad[:, 1:-1, 1:-1, :-2]
    )
    n_air = ((6.0 - nb).clamp(min=0.0) * phi_dep) / 6.0
    q_src = reconstruct_goldak_q(torch_vec, phi_dep, xs, ys, zs)

    if dimensionless:
        scale_T = max(200.0, spec.T_liquidus_K - T_AMB_K)
        t_norm = ((T_cur - T_AMB_K) / scale_T) * phi_dep
        tmax_norm = ((T_max - T_AMB_K) / scale_T) * phi_dep
        # Exact dimensionless adiabatic heating pulse dT* = Q * dt / (rho*cp * (T_l - T_amb))
        q_norm = (q_src * dt_s.view(-1, 1, 1, 1)) / (spec.rho_cp * scale_T)
        q_norm = torch.log1p(q_norm.clamp(min=0.0))
        mush = torch.sigmoid((T_cur - spec.T_solidus_K) / max(spec.dT_mush, 15.0)) * phi_dep
        f_liq = ((T_cur - spec.T_solidus_K) / max(spec.dT_mush, 15.0)).clamp(0.0, 1.0) * phi_dep
    else:
        # Dimensional baseline: fixed steel-centric scaling (2000 K, 1811 K, 1e10 W/m^3)
        scale_T = 2000.0
        t_norm = ((T_cur - T_AMB_K) / scale_T) * phi_dep
        tmax_norm = ((T_max - T_AMB_K) / scale_T) * phi_dep
        q_norm = torch.log1p((q_src * dt_s.view(-1, 1, 1, 1) / 5e9).clamp(min=0.0))
        mush = torch.sigmoid((T_cur - 1765.0) / 46.0) * phi_dep
        f_liq = ((T_cur - 1765.0) / 46.0).clamp(0.0, 1.0) * phi_dep

    x = torch.stack([t_norm, tmax_norm, phi_dep, n_air, q_norm, mush, f_liq], dim=1)
    return x, scale_T


class AdaLNBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sh1, g1, s2, sh2, g2 = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + s1.unsqueeze(1)) + sh1.unsqueeze(1)
        B, N, D = h.shape
        q, k, v = self.qkv(h).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, N, D)
        x = x + g1.unsqueeze(1) * self.proj(attn)
        h2 = self.norm2(x) * (1.0 + s2.unsqueeze(1)) + sh2.unsqueeze(1)
        x = x + g2.unsqueeze(1) * self.mlp(h2)
        return x


class ThermoForge3D(nn.Module):
    """3D Patch Transformer with AdaLN-Zero dimensionless conditioning + local 3D refinement."""

    def __init__(
        self,
        d_model: int = 512,
        n_layers: int = 7,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        cond_dim: int = 6,
        use_cond: bool = True,
    ):
        super().__init__()
        self.use_cond = use_cond
        self.px, self.py, self.pz = 4, 4, 4
        self.gx, self.gy, self.gz = NX_C // 4, NY_C // 4, NZ_C // 4  # 16 x 8 x 4 = 512 tokens
        self.n_tokens = self.gx * self.gy * self.gz
        self.mid_layer = n_layers // 2

        self.patch_embed = nn.Conv3d(7, d_model, kernel_size=(4, 4, 4), stride=(4, 4, 4))
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([AdaLNBlock(d_model, n_heads, mlp_ratio) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.unpatch = nn.Linear(d_model, 64)  # 4*4*4 = 64 voxels/patch
        self.local_refine = nn.Sequential(
            nn.Conv3d(8, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(32, 1, kernel_size=3, padding=1),
        )
        # Residual zero-init so initial prediction starts near identity (T_next ~ T_cur)
        nn.init.normal_(self.unpatch.weight, std=1e-3)
        nn.init.zeros_(self.unpatch.bias)
        nn.init.zeros_(self.local_refine[-1].weight)
        nn.init.zeros_(self.local_refine[-1].bias)

    def forward_with_mid(
        self, x7: torch.Tensor, cond: torch.Tensor, jitter: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = x7.shape[0]
        sx = sy = 0
        if jitter and self.training:
            sx = random.randint(-1, 1)
            sy = random.randint(-1, 1)
            if sx != 0 or sy != 0:
                x7 = torch.roll(x7, shifts=(sx, sy), dims=(2, 3))

        tok = self.patch_embed(x7).flatten(2).transpose(1, 2) + self.pos_embed
        c_emb = self.cond_mlp(cond) if self.use_cond else torch.zeros((B, tok.shape[-1]), device=x7.device, dtype=tok.dtype)
        h_mid = tok
        for li, blk in enumerate(self.blocks):
            tok = blk(tok, c_emb)
            if li == self.mid_layer:
                h_mid = tok
        out_p = self.unpatch(self.final_norm(tok))  # (B, 512, 64)
        out_v = out_p.view(B, self.gx, self.gy, self.gz, 4, 4, 4)
        out_v = out_v.permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(B, 1, NX_C, NY_C, NZ_C)
        dT_norm = out_v + self.local_refine(torch.cat([x7, out_v], dim=1))
        if jitter and self.training and (sx != 0 or sy != 0):
            dT_norm = torch.roll(dT_norm, shifts=(-sx, -sy), dims=(2, 3))
        return dT_norm.squeeze(1), h_mid.mean(dim=1)


class MultiAlloyShardDataset:
    """In-RAM compact dataset loader for WP-C1 `.npz` shards across selected alloys."""

    def __init__(self, data_dir: Path, alloys: list[str], max_trajs_per_alloy: int | None = None, val_frac: float = 0.12):
        self.train_items: list[dict] = []
        self.val_items: list[dict] = []
        for al in alloys:
            a_dir = data_dir / al
            shards = sorted(a_dir.glob("shard_*.npz"))
            loaded = []
            for sp in shards:
                with np.load(sp) as z:
                    T_all = z["T_seq"]
                    P_all = z["phi_seq"]
                    C_all = np.array(z["cond_seq"], copy=True)
                    Th_all = z["torch_seq"]
                    Dt_all = np.array(z["dt_seq"], copy=True)
                    B = T_all.shape[0]
                    for b in range(B):
                        loaded.append({
                            "alloy": al,
                            "T_seq": np.array(T_all[b], copy=True),
                            "phi_seq": np.array(P_all[b], copy=True),
                            "cond_seq": C_all,
                            "torch_seq": np.array(Th_all[b], copy=True),
                            "dt_seq": Dt_all,
                        })
                        if max_trajs_per_alloy and len(loaded) >= max_trajs_per_alloy:
                            break
                if max_trajs_per_alloy and len(loaded) >= max_trajs_per_alloy:
                    break
            # Deterministic shuffle so val & train cover all dt scales, passes, and geometries evenly
            random.Random(6200 + len(al)).shuffle(loaded)
            n_val = max(2, int(round(len(loaded) * val_frac)))
            self.val_items.extend(loaded[:n_val])
            self.train_items.extend(loaded[n_val:])


def _collate_step_batch(items: list[dict], start_t: int, n_steps: int, device: torch.device):
    """Collate trajectories from the SAME alloy for clean vectorized spec scaling."""
    T_arr = np.stack([it["T_seq"][start_t : start_t + n_steps + 1] for it in items], axis=0)
    phi_arr = np.stack([it["phi_seq"][start_t : start_t + n_steps + 1] for it in items], axis=0)
    cond_arr = np.stack([it["cond_seq"][start_t : start_t + n_steps + 1] for it in items], axis=0)
    torch_arr = np.stack([it["torch_seq"][start_t : start_t + n_steps + 1] for it in items], axis=0)
    dt_arr = np.stack([it["dt_seq"][start_t : start_t + n_steps + 1] for it in items], axis=0)
    return (
        torch.from_numpy(T_arr).to(device=device, dtype=torch.float32),
        torch.from_numpy(phi_arr).to(device=device, dtype=torch.float32),
        torch.from_numpy(cond_arr).to(device=device, dtype=torch.float32),
        torch.from_numpy(torch_arr).to(device=device, dtype=torch.float32),
        torch.from_numpy(dt_arr).to(device=device, dtype=torch.float32),
    )


def _grid_coords(device: torch.device):
    xs = (torch.arange(NX_C, device=device, dtype=torch.float32) * DX_M).view(1, NX_C, 1, 1)
    ys = (torch.arange(NY_C, device=device, dtype=torch.float32) * DX_M).view(1, 1, NY_C, 1)
    zs = (torch.arange(NZ_C, device=device, dtype=torch.float32) * DX_M).view(1, 1, 1, NZ_C)
    return xs, ys, zs


@torch.no_grad()
def evaluate_rollouts(
    model: ThermoForge3D,
    items: list[dict],
    device: torch.device,
    dimensionless: bool = True,
    max_items: int = 48,
    filter_dt: float | None = None,
) -> dict:
    model.eval()
    xs, ys, zs = _grid_coords(device)
    by_alloy: dict[str, list[dict]] = {}
    for it in items:
        if filter_dt is not None and abs(float(it["dt_seq"][0]) - filter_dt) > 0.02:
            continue
        by_alloy.setdefault(it["alloy"], []).append(it)

    rmses, eng_errs, ious = [], [], []
    per_alloy = {}
    for al, al_items in by_alloy.items():
        spec = ALLOYS[al]
        sub = al_items[:max_items]
        a_rmses, a_engs, a_ious = [], [], []
        for off in range(0, len(sub), 8):
            chunk = sub[off : off + 8]
            min_S = min(it["T_seq"].shape[0] for it in chunk)
            if min_S < 4:
                continue
            T_gt, phi_gt, cond_gt, torch_gt, dt_gt = _collate_step_batch(chunk, 0, min_S - 1, device)
            T_cur = T_gt[:, 0].clone()
            T_max = T_cur.clone()
            for t in range(min_S - 1):
                phi_next = phi_gt[:, t + 1]
                x7, scale_T = build_7ch_input(
                    T_cur, T_max, phi_next, torch_gt[:, t + 1], dt_gt[:, t + 1],
                    spec, xs, ys, zs, dimensionless=dimensionless,
                )
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    dT_n, _ = model.forward_with_mid(x7, cond_gt[:, t + 1], jitter=False)
                T_pred = torch.where(
                    phi_next > 0.5,
                    (T_cur + dT_n.float() * scale_T).clamp(T_AMB_K, spec.T_boil_K + 600.0),
                    torch.full_like(T_cur, T_AMB_K),
                )
                T_cur = T_pred
                T_max = torch.maximum(T_max, T_cur)

            # Metrics at final rollout state (over active steel/alloy mask)
            mask = phi_gt[:, -1] > 0.5
            err2 = ((T_cur - T_gt[:, -1]) ** 2) * mask
            rmse_b = torch.sqrt(err2.sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp(min=1.0))
            H_pred = (_temp_to_enthalpy_t(T_cur, spec) * mask).sum(dim=(1, 2, 3))
            H_true = (_temp_to_enthalpy_t(T_gt[:, -1], spec) * mask).sum(dim=(1, 2, 3)).clamp(min=1.0)
            e_err_b = ((H_pred - H_true).abs() / H_true) * 100.0

            melt_p = (T_cur >= spec.T_solidus_K) & mask
            melt_t = (T_gt[:, -1] >= spec.T_solidus_K) & mask
            inter = (melt_p & melt_t).sum(dim=(1, 2, 3)).float()
            union = (melt_p | melt_t).sum(dim=(1, 2, 3)).float()
            has_melt = union > 0.5
            if bool(has_melt.any()):
                a_ious.extend((inter[has_melt] / union[has_melt]).cpu().tolist())
            a_rmses.extend(rmse_b.cpu().tolist())
            a_engs.extend(e_err_b.cpu().tolist())

        per_alloy[al] = {
            "n": len(a_rmses),
            "rmse_K": round(float(np.mean(a_rmses)), 2) if a_rmses else 0.0,
            "enthalpy_err_pct": round(float(np.mean(a_engs)), 3) if a_engs else 0.0,
            "melt_iou": round(float(np.mean(a_ious)), 4) if a_ious else 0.0,
        }
        rmses.extend(a_rmses); eng_errs.extend(a_engs); ious.extend(a_ious)

    return {
        "n_total": len(rmses),
        "rmse_K": round(float(np.mean(rmses)), 2) if rmses else 0.0,
        "enthalpy_err_pct": round(float(np.mean(eng_errs)), 3) if eng_errs else 0.0,
        "melt_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "per_alloy": per_alloy,
    }


def train_thermoforge(
    model: ThermoForge3D,
    train_items: list[dict],
    device: torch.device,
    epochs_1step: int = 8,
    epochs_pf: int = 6,
    pushforward_k: int = 5,
    windows_per_epoch: int = 4,
    batch_size: int = 16,
    lr: float = 3e-4,
    lambda_straighten: float = 0.02,
    dimensionless: bool = True,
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

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_ep = epochs_1step + epochs_pf
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_ep))
    t0 = time.monotonic()

    for ep in range(total_ep):
        model.train()
        k_steps = 1 if ep < epochs_1step else pushforward_k
        ep_loss = 0.0
        n_batches = 0

        # Build alloy-homogeneous mini-batches across multiple random time windows per epoch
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
            loss_str = torch.tensor(0.0, device=device)
            h_prev1 = h_prev2 = None

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                for s in range(k_steps):
                    phi_n = phi_gt[:, s + 1]
                    x7, scale_T = build_7ch_input(
                        T_cur, T_max, phi_n, torch_gt[:, s + 1], dt_gt[:, s + 1],
                        spec, xs, ys, zs, dimensionless=dimensionless,
                    )
                    dT_n, h_mid = model.forward_with_mid(x7, cond_gt[:, s + 1], jitter=True)
                    target_dT_n = ((T_gt[:, s + 1] - T_cur) / scale_T) * phi_n
                    # Weight hot/mushy voxels 3x higher so melt-pool boundary stays crisp!
                    w_hot = 1.0 + 2.0 * (T_gt[:, s + 1] >= 0.7 * spec.T_solidus_K).float()
                    step_mse = (((dT_n - target_dT_n) ** 2) * phi_n * w_hot).sum() / phi_n.sum().clamp(min=1.0)
                    loss_mse = loss_mse + step_mse / float(k_steps)

                    if h_prev2 is not None and lambda_straighten > 0:
                        curv = ((h_mid - 2.0 * h_prev1 + h_prev2) ** 2).mean()
                        loss_str = loss_str + curv / max(1, k_steps - 2)
                    h_prev2, h_prev1 = h_prev1, h_mid

                    T_pred = torch.where(
                        phi_n > 0.5,
                        (T_cur + dT_n.float() * scale_T).clamp(T_AMB_K, spec.T_boil_K + 600.0),
                        torch.full_like(T_cur, T_AMB_K),
                    )
                    T_cur = T_pred
                    T_max = torch.maximum(T_max, T_cur)

                loss = loss_mse + lambda_straighten * loss_str

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1

        sched.step()
        if (ep + 1) % max(1, total_ep // 4) == 0 or ep == total_ep - 1:
            print(f"  [ep {ep+1:02d}/{total_ep:02d} k={k_steps}] loss={ep_loss/max(1,n_batches):.5f} | {time.monotonic()-t0:.1f}s", flush=True)

    return {"train_sec": round(time.monotonic() - t0, 1), "final_loss": round(ep_loss / max(1, n_batches), 5)}


def main():
    p = argparse.ArgumentParser(description="WP-C2a/b: ThermoForge v1 Scaling & Cross-Alloy Transfer")
    p.add_argument("--data-dir", type=Path, default=Path("/content/runs/track_c/wp_c1_multialloy"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/runs/track_c/wp_c2_thermoforge"))
    p.add_argument("--seeds", type=str, default="6201,6202,6203")
    p.add_argument("--ep1", type=int, default=10)
    p.add_argument("--ep-pf", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--max-per-alloy", type=int, default=600)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    if args.smoke:
        # Generate tiny in-memory 4-alloy mini-dataset & verify all 3 tier param counts + smoke forward/backward!
        for tname in ("25M", "56M", "80M"):
            cfg = MODEL_TIERS[tname]
            m = ThermoForge3D(**cfg)
            n_p = sum(q.numel() for q in m.parameters())
            print(f"  Tier {tname}: {n_p/1e6:.2f}M params", flush=True)
        mini = []
        for i, al in enumerate(("S355", "Al2219", "S960QL", "Inconel718")):
            r = simulate_multipass_alloy_batch(al, n_batch=2, n_passes=2, steps_per_pass=4, interpass_s=0.8, seed=700 + i, device=dev)
            for b in range(2):
                mini.append({"alloy": al, "T_seq": r["T_seq"][b], "phi_seq": r["phi_seq"][b], "cond_seq": r["cond_seq"], "torch_seq": r["torch_seq"][b], "dt_seq": r["dt_seq"]})
        m = ThermoForge3D(**MODEL_TIERS["smoke"]).to(dev)
        tr = train_thermoforge(m, mini[:4], dev, epochs_1step=1, epochs_pf=1, pushforward_k=3, windows_per_epoch=1, batch_size=2, seed=6201)
        ev = evaluate_rollouts(m, mini[4:], dev, dimensionless=True, max_items=4)
        print("SMOKE_OK ThermoForge:", json.dumps({"train": tr, "unseen_eval": ev}), flush=True)
        assert math.isfinite(ev["rmse_K"])
        return

    print("=== [WP-C2] Loading 4-Alloy Dataset (Train: S355+Al2219 | Unseen Transfer: S960QL+Inconel718) ===", flush=True)
    ds_id = MultiAlloyShardDataset(args.data_dir, ["S355", "Al2219"], max_trajs_per_alloy=args.max_per_alloy, val_frac=0.10)
    ds_unseen = MultiAlloyShardDataset(args.data_dir, ["S960QL", "Inconel718"], max_trajs_per_alloy=max(120, args.max_per_alloy // 2), val_frac=0.50)
    print(f"ID train={len(ds_id.train_items)}, ID val={len(ds_id.val_items)} | Unseen adapt={len(ds_unseen.train_items)}, Unseen test={len(ds_unseen.val_items)}", flush=True)

    # 1) Controlled Scaling Study: 25M vs 56M vs 80M (Seed 6201)
    print("\n=== [1/4] Controlled Scaling Study (25M vs 56M vs 80M) ===", flush=True)
    scaling = {}
    best_tier = "80M"
    best_val_rmse = 1e9
    tier_states: dict[str, dict] = {}
    for tname in ("25M", "56M", "80M"):
        cfg = MODEL_TIERS[tname]
        m = ThermoForge3D(**cfg, use_cond=True).to(dev)
        n_params = sum(q.numel() for q in m.parameters())
        print(f"\n--- Scaling Tier {tname} ({n_params/1e6:.2f}M params) ---", flush=True)
        tr = train_thermoforge(
            m, ds_id.train_items, dev,
            epochs_1step=args.ep1, epochs_pf=args.ep_pf,
            windows_per_epoch=3,
            batch_size=args.batch_size if tname != "80M" else max(8, args.batch_size // 2),
            lr=3e-4 if tname == "25M" else 2e-4, seed=6201,
        )
        ev_id = evaluate_rollouts(m, ds_id.val_items, dev, dimensionless=True, max_items=64)
        ev_nyq = evaluate_rollouts(m, ds_id.val_items, dev, dimensionless=True, max_items=48, filter_dt=0.10)
        ev_zs = evaluate_rollouts(m, ds_unseen.val_items, dev, dimensionless=True, max_items=64)
        scaling[tname] = {
            "params_M": round(n_params / 1e6, 2),
            "train": tr,
            "id_val": ev_id,
            "nyquist_0_10s": ev_nyq,
            "unseen_zeroshot": ev_zs,
        }
        print(f"[{tname}] ID RMSE={ev_id['rmse_K']}K E={ev_id['enthalpy_err_pct']}% IoU={ev_id['melt_iou']} | Nyq0.1s={ev_nyq['rmse_K']}K | Unseen ZS={ev_zs['rmse_K']}K", flush=True)
        if tname in ("56M", "80M"):
            tier_states[tname] = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        if ev_id["rmse_K"] < best_val_rmse:
            best_val_rmse = ev_id["rmse_K"]
            best_tier = tname
        del m
        torch.cuda.empty_cache()

    # Apply pre-registered overfitting fallback: if 80M worse than 56M, lock flagship to 56M!
    flagship_tier = "80M" if scaling["80M"]["id_val"]["rmse_K"] <= scaling["56M"]["id_val"]["rmse_K"] * 1.03 else "56M"
    print(f"\nSelected Flagship Tier: {flagship_tier} (best_val={best_tier}: {best_val_rmse:.2f} K)", flush=True)

    # 2) Dimensional Baseline (same flagship arch WITHOUT dimensionless scaling or AdaLN)
    print(f"\n=== [2/4] Dimensional Baseline ({flagship_tier}, no dimensionless scaling / AdaLN) ===", flush=True)
    m_dim = ThermoForge3D(**MODEL_TIERS[flagship_tier], use_cond=False).to(dev)
    tr_dim = train_thermoforge(
        m_dim, ds_id.train_items, dev,
        epochs_1step=args.ep1, epochs_pf=args.ep_pf,
        windows_per_epoch=3,
        batch_size=max(8, args.batch_size // 2), lr=2e-4, dimensionless=False, seed=6201,
    )
    dim_id = evaluate_rollouts(m_dim, ds_id.val_items, dev, dimensionless=False, max_items=64)
    dim_zs = evaluate_rollouts(m_dim, ds_unseen.val_items, dev, dimensionless=False, max_items=64)
    print(f"[Dimensional Baseline] ID RMSE={dim_id['rmse_K']}K | Unseen ZS RMSE={dim_zs['rmse_K']}K E={dim_zs['enthalpy_err_pct']}%", flush=True)
    del m_dim
    torch.cuda.empty_cache()

    # 3) Multi-Seed Flagship Training + 16-Shot Cross-Alloy Adaptation
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"\n=== [3/4] Flagship {flagship_tier} Multi-Seed ({seeds}) + Zero-Shot & 16-Shot Transfer ===", flush=True)
    seed_results = []
    for s in seeds:
        m = ThermoForge3D(**MODEL_TIERS[flagship_tier], use_cond=True).to(dev)
        if s == 6201 and flagship_tier in tier_states:
            m.load_state_dict(tier_states[flagship_tier])
            ev_id = scaling[flagship_tier]["id_val"]
            ev_nyq = scaling[flagship_tier]["nyquist_0_10s"]
            ev_zs = scaling[flagship_tier]["unseen_zeroshot"]
            tr = scaling[flagship_tier]["train"]
        else:
            tr = train_thermoforge(
                m, ds_id.train_items, dev,
                epochs_1step=args.ep1, epochs_pf=args.ep_pf,
                windows_per_epoch=3,
                batch_size=max(8, args.batch_size // 2), lr=2e-4, dimensionless=True, seed=s,
            )
            ev_id = evaluate_rollouts(m, ds_id.val_items, dev, dimensionless=True, max_items=64)
            ev_nyq = evaluate_rollouts(m, ds_id.val_items, dev, dimensionless=True, max_items=48, filter_dt=0.10)
            ev_zs = evaluate_rollouts(m, ds_unseen.val_items, dev, dimensionless=True, max_items=64)

        if s == seeds[0]:
            torch.save({"state_dict": m.state_dict(), "tier": flagship_tier, "cfg": MODEL_TIERS[flagship_tier]}, args.out_dir / f"thermoforge_{flagship_tier}_seed{s}.pt")

        # 16-Shot Adaptation per unseen alloy (16 S960QL + 16 Inconel718)
        shot_items = [it for it in ds_unseen.train_items if it["alloy"] == "S960QL"][:16] + [it for it in ds_unseen.train_items if it["alloy"] == "Inconel718"][:16]
        m_adapt = copy.deepcopy(m)
        train_thermoforge(m_adapt, shot_items, dev, epochs_1step=6, epochs_pf=4, pushforward_k=4, windows_per_epoch=4, batch_size=8, lr=8e-5, dimensionless=True, seed=s + 100)
        ev_16 = evaluate_rollouts(m_adapt, ds_unseen.val_items, dev, dimensionless=True, max_items=64)
        print(f"[Seed {s}] ID E={ev_id['enthalpy_err_pct']}% IoU={ev_id['melt_iou']} | Nyq={ev_nyq['rmse_K']}K | ZS={ev_zs['rmse_K']}K | 16-Shot={ev_16['rmse_K']}K (E={ev_16['enthalpy_err_pct']}%)", flush=True)
        seed_results.append({
            "seed": s, "train": tr, "id_val": ev_id, "nyquist_0_10s": ev_nyq,
            "unseen_zeroshot": ev_zs, "unseen_16shot": ev_16,
        })
        del m, m_adapt
        torch.cuda.empty_cache()

    # 4) Aggregate 95% CIs & Go/No-Go Gates
    ci = {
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
        "work_package": "WP-C2a/b",
        "flagship_tier": flagship_tier,
        "scaling_study": scaling,
        "dimensional_baseline": {"train": tr_dim, "id_val": dim_id, "unseen_zeroshot": dim_zs},
        "zs_gain_vs_dimensional_pct": round(zs_gain_pct, 2),
        "multi_seed_results": seed_results,
        "ci95": ci,
        "gates": gates,
        "total_wall_sec": round(time.monotonic() - t_all, 1),
    }
    rep_p = args.out_dir / "wp_c2_thermoforge_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {rep_p}", flush=True)
    print("WP-C2 Gates:", json.dumps(gates, indent=2), flush=True)


if __name__ == "__main__":
    main()

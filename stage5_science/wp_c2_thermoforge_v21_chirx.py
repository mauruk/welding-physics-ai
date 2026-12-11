"""Track C (WP-C2 v2.1 chirx): Converged Full-4k Physics-Balanced ThermoForge (80M, 77.86M params).

Root-cause diagnosis of WP-C2 v2 Colab partial falsification (650 trajs/alloy, 28 epochs):
  - v2 passed 2/5 gates (+38.20% zero-shot RMSE gain vs dim baseline, 3.994% PEFT 16-shot cross-alloy
    enthalpy) and jumped Melt-IoU +23 pp (0.613 -> 0.842, peak 0.872), but left 3 ID gates open:
      * ID Enthalpy: 7.44% vs < 3.5% (S355 4.3-5.7%, Al2219 8.6-12.4%)
      * ID Melt-IoU: 0.842 (peak 0.872) vs >= 0.88
      * Nyquist dt=0.10 s RMSE: 41.65 K (vs 29.26 K in v1!) vs < 20 K
  - Why v2 degraded Nyquist RMSE (29.3 -> 41.7 K) and spiked 50x at epoch 15 (k=1 -> k=3):
      1. Loss-scale mismatch: lambda_dice * loss_dice (~0.04 * 0.15 = 0.0060) was ~8-10x larger than
         dimensionless step_mse (~0.0007) and ~40x larger than dt=0.10 s MSE, drowning fine temperature fidelity.
      2. Unbounded quadratic enthalpy loss (rel_h^2) + abrupt k=1->k=3 jump without LR warmup caused
         50x loss spikes at ep 15 (0.42-0.57), destabilizing Seed 6202 (IoU 0.793, E 9.07%).
      3. Under-training on 1,170 ID trajs x 28 ep (vs Full-4k: 1,500 S355 + 1,100 Al2219 = 2,600 ID trajs
         + 700 S960QL + 700 Inconel718 unseen transfer trajs, 60 epochs on chirx RTX 6000 Ada at 0.00 CU/h).

WP-C2 v2.1 fixes (strictly preserving the 77.86M 80M ThermoForge3D architecture & all 5 pre-registered gates):
  1. Memory-safe StreamingMultiAlloyShardDataset with bounded LRU shard cache, alloy/dt-stratified split,
     and shard-locality batching for Full-4k (4,000 trajectories without multi-copy RAM bloat).
  2. Calibrated 1:1 loss balance: properly normalized focal MSE + SmoothL1 temperature residual with
     sub-second Nyquist dt weighting `(0.40 / dt)^0.75`, bounded SmoothL1 enthalpy conservation (including
     final-step cumulative rollout emphasis for Al2219/S355), and gently ramped Soft-Dice (`lambda_dice=0.004`,
     10x lower than v2, activated after initial temperature convergence with sharpened tau=25->18 K).
  3. Linear LR warmup (4 ep) + cosine decay + smooth 5-stage pushforward curriculum (k=1->2->3->5->7 over
     60 epochs) + late-epoch jitter disable + Exponential Moving Average (EMA, decay=0.992) weights.
  4. Parameter-efficient AdaLN + top-2-block 16-shot cross-alloy adaptation preserving < 5.0% enthalpy pass.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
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
    ThermoForge3D,
    _grid_coords,
    build_7ch_input,
    evaluate_rollouts,
)

# Full-4k WP-C1 target alloy allocation (1500 + 1100 + 700 + 700 = 4000)
FULL_4K_ID_CAPS: dict[str, int] = {"S355": 1500, "Al2219": 1100}
FULL_4K_UNSEEN_CAPS: dict[str, int] = {"S960QL": 700, "Inconel718": 700}


@dataclass(frozen=True)
class ShardItemRef:
    alloy: str
    shard_path: Path
    local_idx: int
    n_steps: int
    dt0: float


class StreamingMultiAlloyShardDataset:
    """Memory-safe shard-indexed dataset with bounded LRU cache and alloy/dt-stratified train/val split."""

    def __init__(
        self,
        data_dir: Path,
        alloys: list[str],
        max_trajs_by_alloy: dict[str, int | None] | None = None,
        val_frac: float = 0.10,
        max_cached_shards: int = 32,
        split_seed_base: int = 6200,
    ):
        self.data_dir = Path(data_dir)
        self.alloys = list(alloys)
        self.max_cached_shards = max(2, int(max_cached_shards))
        self._cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

        self.train_refs: list[ShardItemRef] = []
        self.val_refs: list[ShardItemRef] = []
        self.counts_by_alloy: dict[str, dict[str, int]] = {}

        for al in self.alloys:
            a_dir = self.data_dir / al
            shards = sorted(a_dir.glob("shard_*.npz"))
            cap = None if max_trajs_by_alloy is None else max_trajs_by_alloy.get(al)
            refs: list[ShardItemRef] = []
            for sp in shards:
                with np.load(sp) as z:
                    t_shape = z["T_seq"].shape
                    b_cnt, n_steps = int(t_shape[0]), int(t_shape[1])
                    dt0 = float(z["dt_seq"][0])
                for b in range(b_cnt):
                    refs.append(ShardItemRef(alloy=al, shard_path=sp, local_idx=b, n_steps=n_steps, dt0=dt0))
                    if cap is not None and cap > 0 and len(refs) >= cap:
                        break
                if cap is not None and cap > 0 and len(refs) >= cap:
                    break

            # Stratified deterministic split by (alloy, dt0) so Nyquist dt=0.10 s is evenly represented
            by_dt: dict[float, list[ShardItemRef]] = {}
            for r in refs:
                by_dt.setdefault(round(r.dt0, 2), []).append(r)

            rng = random.Random(split_seed_base + sum(ord(ch) for ch in al))
            al_train: list[ShardItemRef] = []
            al_val: list[ShardItemRef] = []
            for dt_key in sorted(by_dt.keys()):
                bucket = list(by_dt[dt_key])
                rng.shuffle(bucket)
                if len(bucket) <= 1:
                    al_train.extend(bucket)
                    continue
                nv = max(1, int(round(len(bucket) * val_frac)))
                nv = min(nv, len(bucket) - 1)
                al_val.extend(bucket[:nv])
                al_train.extend(bucket[nv:])

            rng.shuffle(al_train)
            rng.shuffle(al_val)
            self.train_refs.extend(al_train)
            self.val_refs.extend(al_val)
            self.counts_by_alloy[al] = {
                "total": len(refs),
                "train": len(al_train),
                "val": len(al_val),
                "val_nyquist_0_10s": sum(1 for r in al_val if abs(r.dt0 - 0.10) <= 0.02),
            }

    def _load_shard(self, shard_path: Path) -> dict[str, np.ndarray]:
        cached = self._cache.get(shard_path)
        if cached is not None:
            self.cache_hits += 1
            self._cache.move_to_end(shard_path)
            return cached
        self.cache_misses += 1
        with np.load(shard_path) as z:
            data = {
                "T_seq": np.array(z["T_seq"], copy=True),
                "phi_seq": np.array(z["phi_seq"], copy=True),
                "cond_seq": np.array(z["cond_seq"], copy=True),
                "torch_seq": np.array(z["torch_seq"], copy=True),
                "dt_seq": np.array(z["dt_seq"], copy=True),
            }
        self._cache[shard_path] = data
        while len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return data

    def clear_cache(self) -> None:
        self._cache.clear()

    def collate_refs(
        self, refs: list[ShardItemRef], start_t: int, n_steps: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load just the `[start_t : start_t + n_steps + 1]` temporal slice for an alloy-homogeneous batch."""
        t_list, p_list, c_list, th_list, dt_list = [], [], [], [], []
        sl = slice(start_t, start_t + n_steps + 1)
        for r in refs:
            sh = self._load_shard(r.shard_path)
            t_list.append(sh["T_seq"][r.local_idx, sl])
            p_list.append(sh["phi_seq"][r.local_idx, sl])
            c_list.append(sh["cond_seq"][sl])
            th_list.append(sh["torch_seq"][r.local_idx, sl])
            dt_list.append(sh["dt_seq"][sl])
        return (
            torch.from_numpy(np.stack(t_list, axis=0)).to(device=device, dtype=torch.float32),
            torch.from_numpy(np.stack(p_list, axis=0)).to(device=device, dtype=torch.float32),
            torch.from_numpy(np.stack(c_list, axis=0)).to(device=device, dtype=torch.float32),
            torch.from_numpy(np.stack(th_list, axis=0)).to(device=device, dtype=torch.float32),
            torch.from_numpy(np.stack(dt_list, axis=0)).to(device=device, dtype=torch.float32),
        )

    def materialize_refs(
        self,
        refs: list[ShardItemRef],
        max_per_alloy: int | None = None,
        filter_dt: float | None = None,
    ) -> list[dict]:
        """Materialize a bounded subset (e.g. val or 16-shot adapt) into `evaluate_rollouts` dict format."""
        out: list[dict] = []
        seen_per_alloy: dict[str, int] = {}
        for r in refs:
            if filter_dt is not None and abs(r.dt0 - filter_dt) > 0.02:
                continue
            cnt = seen_per_alloy.get(r.alloy, 0)
            if max_per_alloy is not None and cnt >= max_per_alloy:
                continue
            sh = self._load_shard(r.shard_path)
            out.append({
                "alloy": r.alloy,
                "T_seq": np.array(sh["T_seq"][r.local_idx], copy=True),
                "phi_seq": np.array(sh["phi_seq"][r.local_idx], copy=True),
                "cond_seq": np.array(sh["cond_seq"], copy=True),
                "torch_seq": np.array(sh["torch_seq"][r.local_idx], copy=True),
                "dt_seq": np.array(sh["dt_seq"], copy=True),
            })
            seen_per_alloy[r.alloy] = cnt + 1
        return out

    def cache_stats(self) -> dict:
        total = self.cache_hits + self.cache_misses
        return {
            "max_cached_shards": self.max_cached_shards,
            "current_cached": len(self._cache),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate_pct": round(100.0 * self.cache_hits / max(1, total), 2),
        }


def _build_shard_local_batches(
    refs: list[ShardItemRef],
    batch_size: int,
    windows_per_epoch: int,
    rng: random.Random,
    shard_group_size: int = 8,
) -> list[tuple[str, list[ShardItemRef]]]:
    """Build alloy-homogeneous mini-batches with shard locality so the LRU shard cache stays >90% hot."""
    by_alloy_shard: dict[str, dict[Path, list[ShardItemRef]]] = {}
    for r in refs:
        by_alloy_shard.setdefault(r.alloy, {}).setdefault(r.shard_path, []).append(r)

    alloys = sorted(by_alloy_shard.keys())
    batches: list[tuple[str, list[ShardItemRef]]] = []
    for _w in range(max(1, windows_per_epoch)):
        alloy_queues: dict[str, list[list[ShardItemRef]]] = {}
        for al in alloys:
            shard_paths = list(by_alloy_shard[al].keys())
            rng.shuffle(shard_paths)
            al_batches: list[list[ShardItemRef]] = []
            # Mix trajectories within groups of `shard_group_size` shards -> diverse dt/pass batches + sequential I/O!
            for g0 in range(0, len(shard_paths), max(1, shard_group_size)):
                pool: list[ShardItemRef] = []
                for sp in shard_paths[g0 : g0 + max(1, shard_group_size)]:
                    pool.extend(by_alloy_shard[al][sp])
                rng.shuffle(pool)
                for off in range(0, len(pool), batch_size):
                    chunk = pool[off : off + batch_size]
                    if chunk:
                        al_batches.append(chunk)
            alloy_queues[al] = al_batches

        # Interleave alloys across the epoch so S355 and Al2219 gradients alternate cleanly
        max_len = max((len(q) for q in alloy_queues.values()), default=0)
        for idx in range(max_len):
            order = list(alloys)
            rng.shuffle(order)
            for al in order:
                if idx < len(alloy_queues[al]):
                    batches.append((al, alloy_queues[al][idx]))
    return batches


def _schedule_k_steps(ep: int, epochs_1step: int, epochs_pf: int, max_pushforward_k: int) -> int:
    """Smooth 5-stage pushforward schedule: k=1 -> 2 -> 3 -> 5 -> max_pushforward_k (eliminates ep-15 shock)."""
    if ep < epochs_1step or epochs_pf <= 0:
        return 1
    frac = (ep - epochs_1step) / float(max(1, epochs_pf))
    if frac < 0.20:
        k = 2
    elif frac < 0.45:
        k = 3
    elif frac < 0.75:
        k = 5
    else:
        k = max_pushforward_k
    return max(1, min(k, max_pushforward_k))


class ModelEMA:
    """Lightweight Exponential Moving Average wrapper reducing multi-seed rollout oscillation."""

    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        # Ramp effective decay smoothly during initial EMA updates
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model.state_dict().items():
            if not torch.is_floating_point(v):
                self.shadow[k].copy_(v)
            else:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> None:
        state = {
            k: v.to(dtype=p.dtype, device=p.device)
            for (k, p), (_, v) in zip(model.state_dict().items(), self.shadow.items(), strict=True)
        }
        model.load_state_dict(state)


def train_thermoforge_v21(
    model: ThermoForge3D,
    dataset: StreamingMultiAlloyShardDataset,
    train_refs: list[ShardItemRef],
    device: torch.device,
    epochs_1step: int = 20,
    epochs_pf: int = 40,
    max_pushforward_k: int = 7,
    windows_per_epoch: int = 2,
    batch_size: int = 16,
    lr: float = 2.0e-4,
    warmup_epochs: int = 4,
    lambda_l1: float = 0.15,
    lambda_enthalpy_1step: float = 0.020,
    lambda_enthalpy_pf: float = 0.045,
    lambda_dice: float = 0.004,
    lambda_straighten: float = 0.010,
    dimensionless: bool = True,
    adapt_only_conditioning: bool = False,
    use_ema: bool = True,
    ema_decay: float = 0.992,
    seed: int = 6201,
) -> dict:
    """Physics-balanced v2.1 training loop with warmup+cosine LR, smooth k=1->2->3->5->7 curriculum, and EMA."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    xs, ys, zs = _grid_coords(device)

    if adapt_only_conditioning:
        # Parameter-efficient 16-shot adaptation (verified 3.994% < 5.0% in v2)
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

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2, betas=(0.9, 0.95))
    total_ep = max(1, epochs_1step + epochs_pf)
    warm_ep = min(max(1, warmup_epochs), max(1, total_ep // 4)) if total_ep >= 4 else 0

    def _lr_mult(ep_idx: int) -> float:
        if warm_ep > 0 and ep_idx < warm_ep:
            return 0.10 + 0.90 * float(ep_idx + 1) / float(warm_ep)
        prog = float(ep_idx - warm_ep) / float(max(1, total_ep - warm_ep))
        prog = min(1.0, max(0.0, prog))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    ema = ModelEMA(model, decay=ema_decay) if (use_ema and not adapt_only_conditioning) else None
    t0 = time.monotonic()

    last_metrics = {"total": 0.0, "field": 0.0, "enthalpy": 0.0, "dice": 0.0, "straighten": 0.0}
    loss_history: list[dict] = []

    for ep in range(total_ep):
        model.train()
        k_target = _schedule_k_steps(ep, epochs_1step, epochs_pf, max_pushforward_k)
        # Disable periodic Walrus patch-shift jitter in final polish window so boundary edges stay razor sharp
        polish_tail = max(2, min(10, total_ep // 6))
        use_jitter = (not adapt_only_conditioning) and (ep < total_ep - polish_tail)

        # Calibrated ramp for Soft-Dice: wait for initial temperature field alignment, then gently sharpen
        if adapt_only_conditioning:
            dice_w = lambda_dice
            dice_tau = 22.0
        else:
            dice_start = max(1, int(round(0.15 * total_ep)))
            dice_ramp = max(1, int(round(0.25 * total_ep)))
            dice_alpha = min(1.0, max(0.0, (ep - dice_start + 1) / float(dice_ramp)))
            dice_w = lambda_dice * dice_alpha
            dice_tau = 18.0 if ep >= total_ep - polish_tail else 25.0

        enth_w = lambda_enthalpy_1step if k_target == 1 else lambda_enthalpy_pf

        batches = _build_shard_local_batches(
            train_refs, batch_size=batch_size, windows_per_epoch=windows_per_epoch, rng=rng
        )
        ep_tot = ep_fld = ep_h = ep_d = ep_s = 0.0
        n_batches = 0

        for al, chunk in batches:
            spec = ALLOYS[al]
            min_S = min(r.n_steps for r in chunk)
            k_steps = min(k_target, min_S - 2)
            if k_steps < 1:
                continue
            st = rng.randint(0, min_S - k_steps - 1)
            T_gt, phi_gt, cond_gt, torch_gt, dt_gt = dataset.collate_refs(chunk, st, k_steps, device)
            T_cur = T_gt[:, 0]
            T_max = T_cur.clone()

            opt.zero_grad(set_to_none=True)
            loss_field = torch.tensor(0.0, device=device)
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

                    # 1) Sub-second Nyquist dt balancing + properly normalized focal MSE + SmoothL1 residual
                    dt_w = (0.40 / dt_s.clamp(min=0.08, max=4.0)).pow(0.75).view(-1, 1, 1, 1)
                    w_hot = (
                        1.0
                        + 1.5 * (T_target >= 0.70 * spec.T_solidus_K).float()
                        + 2.5 * (T_target >= spec.T_solidus_K).float()
                    )
                    weight = phi_n * w_hot * dt_w
                    denom_w = weight.sum().clamp(min=1.0)
                    err_n = dT_n - target_dT_n
                    step_mse = ((err_n ** 2) * weight).sum() / denom_w
                    step_l1 = (F.smooth_l1_loss(dT_n, target_dT_n, reduction="none", beta=0.02) * weight).sum() / denom_w
                    loss_field = loss_field + (step_mse + lambda_l1 * step_l1) / float(k_steps)

                    T_pred = torch.where(
                        phi_n > 0.5,
                        (T_cur + dT_n.float() * scale_T).clamp(T_AMB_K, spec.T_boil_K + 600.0),
                        torch.full_like(T_cur, T_AMB_K),
                    )

                    # 2) Bounded SmoothL1 Enthalpy Conservation Loss (2x emphasis on final rollout step)
                    if enth_w > 0.0:
                        H_pred = (_temp_to_enthalpy_t(T_pred, spec) * phi_n).sum(dim=(1, 2, 3))
                        H_true = (_temp_to_enthalpy_t(T_target, spec) * phi_n).sum(dim=(1, 2, 3)).clamp(min=1.0)
                        rel_h = (H_pred - H_true) / H_true
                        step_h = F.smooth_l1_loss(rel_h, torch.zeros_like(rel_h), beta=0.03)
                        step_mult = 2.0 if (k_steps > 1 and s == k_steps - 1) else 1.0
                        step_denom = float(k_steps + (1 if k_steps > 1 else 0))
                        loss_H = loss_H + step_h * (step_mult / step_denom)

                    # 3) Calibrated Soft-Dice 3D Melt-Pool Boundary Loss (matched 1:1 to field loss)
                    if dice_w > 0.0:
                        p_m = torch.sigmoid((T_pred - spec.T_solidus_K) / dice_tau) * phi_n
                        t_m = (T_target >= spec.T_solidus_K).float() * phi_n
                        has_m = (t_m.sum(dim=(1, 2, 3)) > 1.0).float()
                        if float(has_m.sum().item()) > 0.5:
                            inter = (p_m * t_m).sum(dim=(1, 2, 3))
                            denom = p_m.sum(dim=(1, 2, 3)) + t_m.sum(dim=(1, 2, 3)) + 1.0
                            dice_b = (1.0 - (2.0 * inter + 1.0) / denom) * has_m
                            loss_dice = loss_dice + (dice_b.sum() / has_m.sum().clamp(min=1.0)) / float(k_steps)

                    # 4) L-Mid Temporal Straightening during pushforward
                    if h_prev2 is not None and lambda_straighten > 0.0:
                        curv = ((h_mid - 2.0 * h_prev1 + h_prev2) ** 2).mean()
                        loss_str = loss_str + curv / max(1, k_steps - 2)
                    h_prev2, h_prev1 = h_prev1, h_mid

                    T_cur = T_pred
                    T_max = torch.maximum(T_max, T_cur)

                loss = loss_field + enth_w * loss_H + dice_w * loss_dice + lambda_straighten * loss_str

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if ema is not None and ep >= warm_ep:
                ema.update(model)

            ep_tot += float(loss.item())
            ep_fld += float(loss_field.item())
            ep_h += float((enth_w * loss_H).item())
            ep_d += float((dice_w * loss_dice).item())
            ep_s += float((lambda_straighten * loss_str).item())
            n_batches += 1

        sched.step()
        inv_n = 1.0 / max(1, n_batches)
        last_metrics = {
            "total": round(ep_tot * inv_n, 6),
            "field": round(ep_fld * inv_n, 6),
            "enthalpy": round(ep_h * inv_n, 6),
            "dice": round(ep_d * inv_n, 6),
            "straighten": round(ep_s * inv_n, 6),
        }
        cur_lr = opt.param_groups[0]["lr"]
        if (ep + 1) % max(1, total_ep // 10) == 0 or ep == total_ep - 1:
            rec = {
                "epoch": ep + 1,
                "k_steps": k_target,
                "jitter": int(use_jitter),
                "lr": round(cur_lr, 7),
                **last_metrics,
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }
            loss_history.append(rec)
            print(
                f"  [ep {ep+1:02d}/{total_ep:02d} k={k_target} jit={int(use_jitter)} lr={cur_lr:.2e}] "
                f"tot={last_metrics['total']:.5f} (fld={last_metrics['field']:.5f} "
                f"H={last_metrics['enthalpy']:.5f} dice={last_metrics['dice']:.5f}) | "
                f"{rec['elapsed_sec']:.1f}s",
                flush=True,
            )

    if ema is not None and ema.updates > 0:
        ema.copy_to(model)

    for param in model.parameters():
        param.requires_grad = True
    return {
        "train_sec": round(time.monotonic() - t0, 1),
        "final_loss": last_metrics["total"],
        "final_loss_components": last_metrics,
        "ema_updates": ema.updates if ema is not None else 0,
        "loss_history": loss_history,
    }


def _generate_smoke_shards(shard_root: Path, dev: torch.device) -> None:
    """Write compact 4-alloy synthetic `.npz` shards to verify the streaming shard loader end-to-end."""
    for i, al in enumerate(("S355", "Al2219", "S960QL", "Inconel718")):
        a_dir = shard_root / al
        a_dir.mkdir(parents=True, exist_ok=True)
        for sh_idx, dt_val in enumerate((0.10, 0.40)):
            r = simulate_multipass_alloy_batch(
                al,
                n_batch=2,
                n_passes=2,
                geometry_mode="waam_wall" if (i == 3 and sh_idx == 1) else "tjoint_multipass",
                dt_macro_s=dt_val,
                steps_per_pass=3,
                interpass_s=0.6,
                seed=9100 + i * 10 + sh_idx,
                device=dev,
            )
            np.savez(
                a_dir / f"shard_{sh_idx:04d}.npz",
                T_seq=r["T_seq"],
                phi_seq=r["phi_seq"],
                cond_seq=r["cond_seq"],
                torch_seq=r["torch_seq"],
                dt_seq=r["dt_seq"],
            )


def main():
    p = argparse.ArgumentParser(description="WP-C2 v2.1 chirx: Full-4k Converged Physics-Balanced ThermoForge 80M")
    p.add_argument("--data-dir", type=Path, default=Path.home() / "runs/track_c/wp_c1_multialloy")
    p.add_argument("--out-dir", type=Path, default=Path.home() / "runs/track_c/wp_c2_thermoforge_v21")
    p.add_argument("--seeds", type=str, default="6201,6202,6203")
    p.add_argument("--ep1", type=int, default=20, help="1-step warmup/alignment epochs (default 20)")
    p.add_argument("--ep-pf", type=int, default=40, help="Progressive pushforward epochs k=2->3->5->7 (default 40)")
    p.add_argument("--max-k", type=int, default=7, help="Maximum pushforward horizon k (default 7)")
    p.add_argument("--windows-per-epoch", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--warmup-epochs", type=int, default=4)
    p.add_argument("--lambda-l1", type=float, default=0.15)
    p.add_argument("--lambda-enthalpy-1step", type=float, default=0.020)
    p.add_argument("--lambda-enthalpy-pf", type=float, default=0.045)
    p.add_argument("--lambda-dice", type=float, default=0.004)
    p.add_argument("--lambda-straighten", type=float, default=0.010)
    p.add_argument("--ema-decay", type=float, default=0.992)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--shard-cache-shards", type=int, default=32, help="Bounded LRU shard cache size")
    p.add_argument("--max-s355", type=int, default=1500)
    p.add_argument("--max-al2219", type=int, default=1100)
    p.add_argument("--max-s960ql", type=int, default=700)
    p.add_argument("--max-inconel718", type=int, default=700)
    p.add_argument("--eval-max-per-alloy", type=int, default=64)
    p.add_argument("--skip-dim-baseline", action="store_true")
    p.add_argument("--resume", action="store_true", help="Reuse completed per-seed JSONs/checkpoints in out-dir")
    p.add_argument("--smoke", action="store_true", help="Fast CPU/MPS end-to-end smoke test (0 CU)")
    args = p.parse_args()

    dev = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    if args.smoke:
        print(f"=== [WP-C2 v2.1 SMOKE] Device={dev} | Verifying 80M param count + streaming shards + v2.1 training ===", flush=True)
        m_80 = ThermoForge3D(**MODEL_TIERS["80M"], use_cond=True)
        params_80m = round(sum(q.numel() for q in m_80.parameters()) / 1e6, 2)
        del m_80
        assert abs(params_80m - 77.86) < 0.05, f"Unexpected 80M param count: {params_80m}M"

        smoke_shards = args.out_dir / "_smoke_shards"
        _generate_smoke_shards(smoke_shards, dev)
        ds_id = StreamingMultiAlloyShardDataset(
            smoke_shards, ["S355", "Al2219"], val_frac=0.50, max_cached_shards=3
        )
        ds_unseen = StreamingMultiAlloyShardDataset(
            smoke_shards, ["S960QL", "Inconel718"], val_frac=0.50, max_cached_shards=3
        )
        assert len(ds_id.train_refs) >= 2 and len(ds_id.val_refs) >= 2
        assert len(ds_unseen.train_refs) >= 2 and len(ds_unseen.val_refs) >= 2

        m = ThermoForge3D(**MODEL_TIERS["smoke"], use_cond=True).to(dev)
        tr = train_thermoforge_v21(
            m, ds_id, ds_id.train_refs, dev,
            epochs_1step=1, epochs_pf=1, max_pushforward_k=3,
            windows_per_epoch=2, batch_size=2, lr=3e-4, warmup_epochs=1,
            use_ema=not args.no_ema, ema_decay=0.95, seed=6201,
        )
        id_val_items = ds_id.materialize_refs(ds_id.val_refs, max_per_alloy=4)
        nyq_val_items = ds_id.materialize_refs(ds_id.val_refs, max_per_alloy=4, filter_dt=0.10)
        unseen_val_items = ds_unseen.materialize_refs(ds_unseen.val_refs, max_per_alloy=4)

        ev_id = evaluate_rollouts(m, id_val_items, dev, dimensionless=True, max_items=4)
        ev_nyq = evaluate_rollouts(m, nyq_val_items, dev, dimensionless=True, max_items=4, filter_dt=0.10)
        ev_zs = evaluate_rollouts(m, unseen_val_items, dev, dimensionless=True, max_items=4)

        m_adapt = copy.deepcopy(m)
        tr_adapt = train_thermoforge_v21(
            m_adapt, ds_unseen, ds_unseen.train_refs, dev,
            epochs_1step=1, epochs_pf=1, max_pushforward_k=3,
            windows_per_epoch=1, batch_size=2, lr=6e-5, warmup_epochs=0,
            adapt_only_conditioning=True, use_ema=False, seed=6301,
        )
        ev_16 = evaluate_rollouts(m_adapt, unseen_val_items, dev, dimensionless=True, max_items=4)

        for tag, ev in (("id_val", ev_id), ("nyq_0_10s", ev_nyq), ("unseen_zs", ev_zs), ("unseen_16shot", ev_16)):
            assert ev["n_total"] >= 1, f"Empty eval set for {tag}: {ev}"
            assert math.isfinite(ev["rmse_K"]) and math.isfinite(ev["enthalpy_err_pct"]), f"Non-finite {tag}: {ev}"

        smoke_rep = {
            "status": "SMOKE_OK",
            "device": str(dev),
            "flagship_80M_params_M": params_80m,
            "id_counts": ds_id.counts_by_alloy,
            "unseen_counts": ds_unseen.counts_by_alloy,
            "cache_stats_id": ds_id.cache_stats(),
            "train": tr,
            "adapt": tr_adapt,
            "eval_id": ev_id,
            "eval_nyquist_0_10s": ev_nyq,
            "eval_unseen_zs": ev_zs,
            "eval_unseen_16shot": ev_16,
            "wall_sec": round(time.monotonic() - t_all, 2),
        }
        rep_p = args.out_dir / "wp_c2_thermoforge_v21_smoke_report.json"
        rep_p.write_text(json.dumps(smoke_rep, indent=2), encoding="utf-8")
        print("SMOKE_OK ThermoForge v2.1:", json.dumps({
            "params_80M": params_80m,
            "id_rmse_K": ev_id["rmse_K"],
            "nyq_rmse_K": ev_nyq["rmse_K"],
            "zs_rmse_K": ev_zs["rmse_K"],
            "adapt_rmse_K": ev_16["rmse_K"],
            "cache_hit_pct": ds_id.cache_stats()["hit_rate_pct"],
            "wall_sec": smoke_rep["wall_sec"],
            "report": str(rep_p),
        }), flush=True)
        return

    print("=== [WP-C2 v2.1 chirx] Indexing Full-4k Streaming 4-Alloy Dataset ===", flush=True)
    id_caps = {"S355": args.max_s355, "Al2219": args.max_al2219}
    unseen_caps = {"S960QL": args.max_s960ql, "Inconel718": args.max_inconel718}
    ds_id = StreamingMultiAlloyShardDataset(
        args.data_dir, ["S355", "Al2219"],
        max_trajs_by_alloy=id_caps, val_frac=0.10, max_cached_shards=args.shard_cache_shards,
    )
    ds_unseen = StreamingMultiAlloyShardDataset(
        args.data_dir, ["S960QL", "Inconel718"],
        max_trajs_by_alloy=unseen_caps, val_frac=0.50, max_cached_shards=max(8, args.shard_cache_shards // 2),
    )
    print(f"ID counts: {json.dumps(ds_id.counts_by_alloy)}", flush=True)
    print(f"Unseen counts: {json.dumps(ds_unseen.counts_by_alloy)}", flush=True)
    if not ds_id.train_refs or not ds_unseen.val_refs:
        raise FileNotFoundError(f"Missing WP-C1 shards in {args.data_dir}. Run multipass_alloy_warp_solver.py --n-trajs 4000 first!")

    # Materialize compact eval splits once (128 ID val, up to 96 Nyquist val, 128 Unseen test)
    id_val_items = ds_id.materialize_refs(ds_id.val_refs, max_per_alloy=args.eval_max_per_alloy)
    nyq_val_items = ds_id.materialize_refs(ds_id.val_refs, max_per_alloy=args.eval_max_per_alloy, filter_dt=0.10)
    unseen_val_items = ds_unseen.materialize_refs(ds_unseen.val_refs, max_per_alloy=args.eval_max_per_alloy)
    shot_refs = (
        [r for r in ds_unseen.train_refs if r.alloy == "S960QL"][:16]
        + [r for r in ds_unseen.train_refs if r.alloy == "Inconel718"][:16]
    )
    print(
        f"Materialized eval splits: ID val={len(id_val_items)}, Nyquist 0.10s val={len(nyq_val_items)}, "
        f"Unseen test={len(unseen_val_items)}, 16-shot adapt={len(shot_refs)}",
        flush=True,
    )

    # 1) Converged Dimensional Baseline (80M, same v2.1 recipe, WITHOUT dimensionless scaling / AdaLN)
    dim_cache_p = args.out_dir / "dim_baseline_v21.json"
    if args.skip_dim_baseline:
        # Reference v2 Colab dimensional baseline (132.70 K unseen ZS) if explicitly skipped
        dim_entry = {
            "skipped": True,
            "reference_v2_colab_unseen_zs_rmse_K": 132.70,
            "unseen_zeroshot": {"rmse_K": 132.70},
        }
    elif args.resume and dim_cache_p.is_file():
        print(f"[RESUME] Reusing cached dimensional baseline from {dim_cache_p}", flush=True)
        dim_entry = json.loads(dim_cache_p.read_text(encoding="utf-8"))
    else:
        print("\n=== [1/2] Full-4k Dimensional Baseline v2.1 (80M, no dimensionless scaling / AdaLN) ===", flush=True)
        m_dim = ThermoForge3D(**MODEL_TIERS["80M"], use_cond=False).to(dev)
        tr_dim = train_thermoforge_v21(
            m_dim, ds_id, ds_id.train_refs, dev,
            epochs_1step=args.ep1, epochs_pf=args.ep_pf, max_pushforward_k=args.max_k,
            windows_per_epoch=args.windows_per_epoch, batch_size=args.batch_size, lr=args.lr,
            warmup_epochs=args.warmup_epochs, lambda_l1=args.lambda_l1,
            lambda_enthalpy_1step=args.lambda_enthalpy_1step, lambda_enthalpy_pf=args.lambda_enthalpy_pf,
            lambda_dice=args.lambda_dice, lambda_straighten=args.lambda_straighten,
            dimensionless=False, use_ema=not args.no_ema, ema_decay=args.ema_decay, seed=6201,
        )
        dim_id = evaluate_rollouts(m_dim, id_val_items, dev, dimensionless=False, max_items=args.eval_max_per_alloy)
        dim_zs = evaluate_rollouts(m_dim, unseen_val_items, dev, dimensionless=False, max_items=args.eval_max_per_alloy)
        print(
            f"[Dim Baseline v2.1] ID RMSE={dim_id['rmse_K']}K E={dim_id['enthalpy_err_pct']}% IoU={dim_id['melt_iou']} | "
            f"Unseen ZS={dim_zs['rmse_K']}K E={dim_zs['enthalpy_err_pct']}%",
            flush=True,
        )
        dim_entry = {"train": tr_dim, "id_val": dim_id, "unseen_zeroshot": dim_zs}
        dim_cache_p.write_text(json.dumps(dim_entry, indent=2), encoding="utf-8")
        del m_dim
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    dim_zs_rmse = float(dim_entry["unseen_zeroshot"]["rmse_K"])

    # 2) Converged 80M Flagship v2.1 (3 Seeds) + PEFT 16-Shot Cross-Alloy Adaptation
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"\n=== [2/2] Converged ThermoForge v2.1 80M Full-4k ({seeds}) + PEFT 16-Shot Transfer ===", flush=True)
    seed_results = []
    for s in seeds:
        s_json = args.out_dir / f"thermoforge_80M_v21_seed{s}.json"
        s_ckpt = args.out_dir / f"thermoforge_80M_v21_seed{s}.pt"
        if args.resume and s_json.is_file():
            print(f"[RESUME] Reusing completed seed {s} from {s_json}", flush=True)
            seed_results.append(json.loads(s_json.read_text(encoding="utf-8")))
            continue

        print(f"\n--- Training Seed {s} ({args.ep1}+{args.ep_pf}={args.ep1+args.ep_pf} ep, max_k={args.max_k}) ---", flush=True)
        m = ThermoForge3D(**MODEL_TIERS["80M"], use_cond=True).to(dev)
        tr = train_thermoforge_v21(
            m, ds_id, ds_id.train_refs, dev,
            epochs_1step=args.ep1, epochs_pf=args.ep_pf, max_pushforward_k=args.max_k,
            windows_per_epoch=args.windows_per_epoch, batch_size=args.batch_size, lr=args.lr,
            warmup_epochs=args.warmup_epochs, lambda_l1=args.lambda_l1,
            lambda_enthalpy_1step=args.lambda_enthalpy_1step, lambda_enthalpy_pf=args.lambda_enthalpy_pf,
            lambda_dice=args.lambda_dice, lambda_straighten=args.lambda_straighten,
            dimensionless=True, use_ema=not args.no_ema, ema_decay=args.ema_decay, seed=s,
        )
        ev_id = evaluate_rollouts(m, id_val_items, dev, dimensionless=True, max_items=args.eval_max_per_alloy)
        ev_nyq = evaluate_rollouts(m, nyq_val_items, dev, dimensionless=True, max_items=args.eval_max_per_alloy, filter_dt=0.10)
        ev_zs = evaluate_rollouts(m, unseen_val_items, dev, dimensionless=True, max_items=args.eval_max_per_alloy)

        torch.save(
            {
                "state_dict": m.state_dict(),
                "tier": "80M_v21",
                "seed": s,
                "cfg": MODEL_TIERS["80M"],
                "id_val": ev_id,
                "nyquist_0_10s": ev_nyq,
                "unseen_zeroshot": ev_zs,
            },
            s_ckpt,
        )

        # PEFT 16-Shot Cross-Alloy Adaptation (16 S960QL + 16 Inconel718)
        m_adapt = copy.deepcopy(m)
        tr_16 = train_thermoforge_v21(
            m_adapt, ds_unseen, shot_refs, dev,
            epochs_1step=10, epochs_pf=10, max_pushforward_k=5,
            windows_per_epoch=4, batch_size=8, lr=5e-5, warmup_epochs=2,
            lambda_l1=0.12, lambda_enthalpy_1step=0.04, lambda_enthalpy_pf=0.08,
            lambda_dice=0.005, lambda_straighten=0.008,
            dimensionless=True, adapt_only_conditioning=True, use_ema=False, seed=s + 100,
        )
        ev_16 = evaluate_rollouts(m_adapt, unseen_val_items, dev, dimensionless=True, max_items=args.eval_max_per_alloy)

        print(
            f"[Seed {s}] ID RMSE={ev_id['rmse_K']}K E={ev_id['enthalpy_err_pct']}% IoU={ev_id['melt_iou']} | "
            f"Nyq0.1s={ev_nyq['rmse_K']}K | ZS={ev_zs['rmse_K']}K | "
            f"16-Shot={ev_16['rmse_K']}K (E={ev_16['enthalpy_err_pct']}%, IoU={ev_16['melt_iou']})",
            flush=True,
        )
        s_res = {
            "seed": s,
            "checkpoint": str(s_ckpt),
            "train": tr,
            "adapt_16shot_train": tr_16,
            "id_val": ev_id,
            "nyquist_0_10s": ev_nyq,
            "unseen_zeroshot": ev_zs,
            "unseen_16shot": ev_16,
        }
        s_json.write_text(json.dumps(s_res, indent=2), encoding="utf-8")
        seed_results.append(s_res)
        del m, m_adapt
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    ci = {
        "id_rmse_K": summarize_seeds([r["id_val"]["rmse_K"] for r in seed_results]),
        "id_enthalpy_err_pct": summarize_seeds([r["id_val"]["enthalpy_err_pct"] for r in seed_results]),
        "id_melt_iou": summarize_seeds([r["id_val"]["melt_iou"] for r in seed_results]),
        "nyquist_0_10s_rmse_K": summarize_seeds([r["nyquist_0_10s"]["rmse_K"] for r in seed_results]),
        "unseen_zs_rmse_K": summarize_seeds([r["unseen_zeroshot"]["rmse_K"] for r in seed_results]),
        "unseen_16shot_enthalpy_err_pct": summarize_seeds([r["unseen_16shot"]["enthalpy_err_pct"] for r in seed_results]),
        "unseen_16shot_rmse_K": summarize_seeds([r["unseen_16shot"]["rmse_K"] for r in seed_results]),
        "unseen_16shot_melt_iou": summarize_seeds([r["unseen_16shot"]["melt_iou"] for r in seed_results]),
    }
    zs_gain_pct = 100.0 * (dim_zs_rmse - ci["unseen_zs_rmse_K"]["mean"]) / max(dim_zs_rmse, 1e-6)
    gates = {
        "id_enthalpy_lt_3_5pct": bool(ci["id_enthalpy_err_pct"]["mean"] < 3.5),
        "id_melt_iou_ge_0_88": bool(ci["id_melt_iou"]["mean"] >= 0.88),
        "nyquist_rmse_lt_20K": bool(ci["nyquist_0_10s_rmse_K"]["mean"] < 20.0),
        "zs_beats_dim_ge_30pct": bool(zs_gain_pct >= 30.0),
        "shot16_enthalpy_lt_5_0pct": bool(ci["unseen_16shot_enthalpy_err_pct"]["mean"] < 5.0),
    }
    gates["all_gates_passed"] = all(gates.values())

    report = {
        "work_package": "WP-C2a/b_v2.1_chirx",
        "flagship_tier": "80M",
        "params_M": 77.86,
        "device": str(dev),
        "hyperparams": {
            "ep1": args.ep1,
            "ep_pf": args.ep_pf,
            "max_k": args.max_k,
            "windows_per_epoch": args.windows_per_epoch,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "warmup_epochs": args.warmup_epochs,
            "lambda_l1": args.lambda_l1,
            "lambda_enthalpy_1step": args.lambda_enthalpy_1step,
            "lambda_enthalpy_pf": args.lambda_enthalpy_pf,
            "lambda_dice": args.lambda_dice,
            "lambda_straighten": args.lambda_straighten,
            "use_ema": not args.no_ema,
            "ema_decay": args.ema_decay,
            "shard_cache_shards": args.shard_cache_shards,
        },
        "dataset_summary": {
            "id": ds_id.counts_by_alloy,
            "unseen": ds_unseen.counts_by_alloy,
            "cache_stats_id": ds_id.cache_stats(),
            "cache_stats_unseen": ds_unseen.cache_stats(),
        },
        "v2_colab_reference": {
            "id_enthalpy_err_pct": 7.437,
            "id_melt_iou": 0.84173,
            "nyquist_0_10s_rmse_K": 41.653,
            "zs_gain_vs_dimensional_pct": 38.20,
            "unseen_16shot_enthalpy_err_pct": 3.994,
        },
        "dimensional_baseline_v21": dim_entry,
        "zs_gain_vs_dimensional_pct": round(zs_gain_pct, 2),
        "multi_seed_results": seed_results,
        "ci95": ci,
        "gates": gates,
        "total_wall_sec": round(time.monotonic() - t_all, 1),
    }
    rep_p = args.out_dir / "wp_c2_thermoforge_v21_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {rep_p}", flush=True)
    print("WP-C2 v2.1 Gates:", json.dumps(gates, indent=2), flush=True)


if __name__ == "__main__":
    main()

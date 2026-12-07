#!/usr/bin/env python3
"""PyTorch GPU trainer for Shidare NNUE v3/v4 (SHIDNN01 version 3, or 4 for SCReLU / l2=64).

The model and its virtual factorizers are in nnue_v3_model.py, the torch-free SHIDNN01
quantizer/writer in shidare_tools/nnue_v3.py and the .sdata loader binding in shidare_tools/sdata.py.

Training runs in up to two stages:
  S1 (--warmup-epochs; factorized models trained from scratch only): virtual factorizers, FT bias and
     the MLP, with the king-bucket-specific FT_spec frozen and left out of the forward pass.
  S2: all weights including FT_spec; early stopping (--patience) and SWA (--swa-epochs) apply here.
Every validation improvement exports the model to --output (and --checkpoint).

Loss:
  BCEWithLogits(pred_logit, eval_weight * sigmoid(score_cp/600) + (1-eval_weight) * wdl)
  + cp_loss_weight * Huber(pred_logit, score_cp/600, delta=2.0)

Provenance: <output>.manifest.json freezes the settings and the SHA-256 of the data, the loader
library, a --resume checkpoint and this trainer's code; a different configuration for the same output
is refused unless --force is given.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from nnue_v3_model import KREL_FEATURES, KZONE_FEATURES, ShidareNnueV3, export
from shidare_tools import sdata
from shidare_tools.files import (changed_sources, code_fingerprint, digest_file, digest_files, frozen_manifest,
                                 write_json)
from shidare_tools.nnue_v3 import BUCKETS, EVAL_SCALE

LOG = '[train_nnue_gpu]'


def search_eval_weight(buckets, opening, endgame):
    """Interpolate by the engine's material phase (0 at startpos, 7 at the highest phase)."""
    if endgame is None:
        return opening
    return opening + buckets.float() * ((endgame - opening) / (BUCKETS - 1))


def compute_loss(
    pred_logit: torch.Tensor,
    score_cp: torch.Tensor,
    game_wdl: torch.Tensor,
    eval_weight: float | torch.Tensor,
    cp_loss_weight: float,
    loss_type: str = "bce",
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    eval_wdl = torch.sigmoid(score_cp / EVAL_SCALE)
    target = eval_weight * eval_wdl + (1.0 - eval_weight) * game_wdl
    if loss_type == "sf25":
        pred_wdl = torch.sigmoid(pred_logit)
        elem_loss = torch.pow((pred_wdl - target).abs() + 1e-7, 2.5)
    elif loss_type == "wdl_mse":
        pred_wdl = torch.sigmoid(pred_logit)
        elem_loss = (pred_wdl - target).pow(2)
    else:
        elem_loss = F.binary_cross_entropy_with_logits(pred_logit, target, reduction="none")
    if sample_weight is not None:
        main_loss = (elem_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)
    else:
        main_loss = elem_loss.mean()
    if cp_loss_weight > 0.0:
        cp_anchor = F.huber_loss(pred_logit, score_cp / EVAL_SCALE, delta=2.0)
        loss = main_loss + cp_loss_weight * cp_anchor
    else:
        loss = main_loss
    cp_mae = (pred_logit * EVAL_SCALE - score_cp).abs().mean()
    return loss, cp_mae


def niche_sample_weights(buckets: torch.Tensor, scores: torch.Tensor, niche_mode: str) -> torch.Tensor | None:
    """生態学・多ニッチ亜種育成用の選択圧重み。standard なら None（一様）。"""
    if niche_mode == "aggressive":
        # 急戦・終盤寄せ合い特化亜種: 終盤バケットと勝敗が動く急所局面を重視。
        b_w = 0.70 + 0.14 * buckets.float()
        s_w = 1.0 + 0.35 * torch.sigmoid((scores.abs() - 350.0) / 200.0)
        return b_w * s_w
    if niche_mode == "defensive":
        # 堅陣・持久戦・均衡局面特化亜種: 序中盤と接戦局面の正確な大局観を重視。
        b_w = 1.35 - 0.10 * buckets.float()
        s_w = 1.0 + 0.45 * torch.exp(-(scores / 450.0).pow(2))
        return b_w * s_w
    return None


def load_sidecars(paths, dtype, cols=1):
    """各 .sdata に対応する mmap サイドカー配列のリストを返す（'-' や空文字は None）。"""
    if not paths:
        return None
    arrays = []
    for p in paths:
        if not p or p == "-":
            arrays.append(None)
        else:
            arr = np.memmap(p, dtype=dtype, mode="r")
            if cols > 1:
                arr = arr.reshape(-1, cols)
            arrays.append(arr)
    return arrays


def gather_sidecar(sidecars, refs: np.ndarray, cols: int = 1):
    """packed refs=(file_idx<<40 | rec_idx) からサイドカー値と有効マスクを高速抽出する。"""
    n = len(refs)
    out = np.zeros((n, cols) if cols > 1 else (n,), dtype=np.float32)
    mask = np.zeros(n, dtype=np.float32)
    fidxs = (refs >> np.uint64(40)).astype(np.int64)
    ridxs = (refs & np.uint64((1 << 40) - 1)).astype(np.int64)
    for fi, arr in enumerate(sidecars):
        if arr is None:
            continue
        sel = (fidxs == fi)
        if np.any(sel):
            idx = ridxs[sel]
            valid = idx < len(arr)
            if np.any(valid):
                pos = np.flatnonzero(sel)[valid]
                out[pos] = arr[idx[valid]].astype(np.float32)
                mask[pos] = 1.0
    return out, mask


@dataclass
class Stage:
    name: str        # 'S1' (FT_spec frozen) or 'S2' (all weights)
    epochs: range    # 1-based epoch numbers
    use_spec: bool


def plan_stages(epochs, warmup_epochs):
    stages = [Stage('S1', range(1, min(warmup_epochs, epochs) + 1), False),
              Stage('S2', range(warmup_epochs + 1, epochs + 1), True)]
    return [stage for stage in stages if stage.epochs]


@dataclass
class Optimizers:
    main: torch.optim.Optimizer
    schedule: object
    spec: torch.optim.Optimizer = None   # FT_spec has its own AdamW (eps damps rare features); S2 only
    spec_schedule: object = None

    def zero_grad(self):
        for optimizer in (self.main, self.spec):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

    def step(self):
        for optimizer in (self.main, self.spec):
            if optimizer is not None:
                optimizer.step()

    def advance_schedule(self):
        for schedule in (self.schedule, self.spec_schedule):
            if schedule is not None:
                schedule.step()

    @property
    def lr(self):
        return (self.main if self.spec is None else self.spec).param_groups[0]["lr"]


def build_optimizers(model, stage, args, steps_per_epoch, warmup_epochs):
    shared, delta = model.shared_mlp_parameters(), model.delta_mlp_parameters()
    if stage.name == 'S1':
        main = torch.optim.AdamW(
            [
                {"params": model.factorizer_parameters() + [model.ft_bias], "lr": args.base_lr, "weight_decay": 0.0},
                {"params": shared, "lr": args.base_lr * 0.6, "weight_decay": 1e-5},
                {"params": delta, "lr": args.base_lr * 0.4, "weight_decay": 1e-4},
            ],
            betas=(0.9, 0.999),
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            main, T_max=max(1, steps_per_epoch * warmup_epochs), eta_min=args.lr * 0.5
        )
        return Optimizers(main, schedule)

    joint_from_scratch = (warmup_epochs == 0) and (not args.resume)
    bias_lr = args.lr if joint_from_scratch else args.lr * 0.35
    shared_lr = args.lr * 0.6 if joint_from_scratch else args.lr * 0.35
    delta_lr = args.lr * 0.4 if joint_from_scratch else args.lr * 0.5
    fact_lr = args.lr if joint_from_scratch else args.lr * 0.20
    groups = [
        {"params": [model.ft_bias], "lr": bias_lr, "weight_decay": 0.0},
        {"params": shared, "lr": shared_lr, "weight_decay": 1e-5},
        {"params": delta, "lr": delta_lr, "weight_decay": 1e-4},
    ]
    if model.ft_base is not None:
        groups.append({"params": model.factorizer_parameters(), "lr": fact_lr, "weight_decay": 0.0})
    main = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    spec = torch.optim.AdamW(
        [{"params": [model.ft_spec.weight], "lr": args.spec_lr, "weight_decay": 0.0}],
        betas=(0.9, 0.999),
        eps=args.spec_eps,
    )
    total_steps = max(1, steps_per_epoch * max(1, args.epochs - warmup_epochs))
    warmup_steps = (int(steps_per_epoch * max(0.0, args.stage2_warmup_frac))
                    if (warmup_epochs > 0 or joint_from_scratch) else 0)
    min_ratio = args.min_lr / max(1e-12, args.lr)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(0.05, float(step + 1) / float(warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return Optimizers(main, torch.optim.lr_scheduler.LambdaLR(main, lr_lambda),
                      spec, torch.optim.lr_scheduler.LambdaLR(spec, lr_lambda))


def to_device(batch, device):
    """(stm_idx, stm_off, nstm_idx, nstm_off, buckets, scores, wdls) as device tensors."""
    return tuple(torch.from_numpy(array).to(device, non_blocking=True) for array in batch)


class DidPairPool:
    """Counterfactual (good_leaf, bad_leaf) pair pool for Econometric DiD relative-margin training."""

    def __init__(self, lib, good_path: str, bad_path: str, meta_path: str):
        meta = np.fromfile(meta_path, dtype=np.float32).reshape(-1, 3)  # [good_sign, bad_sign, delta_ref_cp]
        self.good_sign = meta[:, 0].astype(np.float32)
        self.bad_sign = meta[:, 1].astype(np.float32)
        self.delta_ref = meta[:, 2].astype(np.float32)
        self.count = len(meta)
        self.g_stm, self.g_nstm, self.g_bkt = self._load_all(lib, good_path)
        self.b_stm, self.b_nstm, self.b_bkt = self._load_all(lib, bad_path)
        if len(self.g_bkt) != self.count or len(self.b_bkt) != self.count:
            raise ValueError(f"DiD pair count mismatch: meta={self.count}, good={len(self.g_bkt)}, bad={len(self.b_bkt)}")

    @staticmethod
    def _load_all(lib, path: str):
        stm_list, nstm_list, bkts = [], [], []
        with sdata.SdataReader(lib, [path], 4096, False, 0, 0, 0) as r:
            for batch in r.batches(prefetch=1):
                si, so, ni, no, bk = batch[0], batch[1], batch[2], batch[3], batch[4]
                m = len(bk)
                for i in range(m):
                    s0, s1 = int(so[i]), (int(so[i + 1]) if i + 1 < m else len(si))
                    n0, n1 = int(no[i]), (int(no[i + 1]) if i + 1 < m else len(ni))
                    stm_list.append(si[s0:s1].copy())
                    nstm_list.append(ni[n0:n1].copy())
                bkts.append(bk.copy())
        return stm_list, nstm_list, np.concatenate(bkts) if bkts else np.empty(0, dtype=np.int64)

    @staticmethod
    def _pack(stm_list, nstm_list, bkts, idxs, device):
        s_parts, n_parts = [], []
        s_off = np.empty(len(idxs), dtype=np.int64)
        n_off = np.empty(len(idxs), dtype=np.int64)
        sc = nc = 0
        for j, k in enumerate(idxs):
            s_off[j] = sc
            n_off[j] = nc
            a = stm_list[k]
            b = nstm_list[k]
            s_parts.append(a)
            n_parts.append(b)
            sc += len(a)
            nc += len(b)
        return (
            torch.from_numpy(np.concatenate(s_parts)).to(device, non_blocking=True),
            torch.from_numpy(s_off).to(device, non_blocking=True),
            torch.from_numpy(np.concatenate(n_parts)).to(device, non_blocking=True),
            torch.from_numpy(n_off).to(device, non_blocking=True),
            torch.from_numpy(bkts[idxs]).to(device, non_blocking=True),
        )

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device):
        idxs = rng.integers(0, self.count, size=min(batch_size, self.count))
        good = self._pack(self.g_stm, self.g_nstm, self.g_bkt, idxs, device)
        bad = self._pack(self.b_stm, self.b_nstm, self.b_bkt, idxs, device)
        gs = torch.from_numpy(self.good_sign[idxs]).to(device, non_blocking=True)
        bs = torch.from_numpy(self.bad_sign[idxs]).to(device, non_blocking=True)
        dr = torch.from_numpy(self.delta_ref[idxs]).to(device, non_blocking=True)
        return good, bad, gs, bs, dr


def train_epoch(model, reader, optimizers, stage, args, device, rg_sidecars=None, pinn_sidecars=None,
                td_sidecars=None, tempo_sidecars=None, midgraph_sidecars=None, bucket_sidecars=None,
                did_pool=None, did_rng=None):
    """One pass over the shuffled training set; returns (mean loss, mean cp MAE, positions)."""
    use_fact = model.ft_base is not None
    decay_every = max(1, 32768 // args.batch_size)
    need_opp = bool(tempo_sidecars and args.tempo_loss_weight > 0.0)
    need_aux = bool(rg_sidecars or pinn_sidecars or midgraph_sidecars or need_opp)
    model.train()
    loss_sum = mae_sum = 0.0
    count = 0
    for step, batch in enumerate(reader.batches(prefetch=4), 1):
        refs = batch[7] if len(batch) > 7 else None
        stm_i, stm_o, nstm_i, nstm_o, buckets, scores, wdls = to_device(batch[:7], device)
        if bucket_sidecars and refs is not None:
            bkt_np, bkt_mask = gather_sidecar(bucket_sidecars, refs, cols=1)
            if np.any(bkt_mask > 0.5):
                bkt_t = torch.from_numpy(bkt_np.astype(np.int64)).to(device, non_blocking=True)
                m_t = torch.from_numpy(bkt_mask > 0.5).to(device, non_blocking=True)
                buckets = torch.where(m_t, bkt_t, buckets)
        train_scores = scores
        if td_sidecars and refs is not None and args.td_blend > 0.0:
            td_np, td_mask_np = gather_sidecar(td_sidecars, refs, cols=1)
            td_mask = torch.from_numpy(td_mask_np).to(device, non_blocking=True)
            if td_mask.sum().item() > 0.5:
                td_t = torch.from_numpy(td_np).to(device, non_blocking=True)
                blend = float(args.td_blend) * td_mask
                train_scores = (1.0 - blend) * scores + blend * td_t
        optimizers.zero_grad()
        if need_aux:
            pred, aux = model(stm_i, stm_o, nstm_i, nstm_o, buckets, use_spec=stage.use_spec,
                              use_bucket_deltas=True, return_aux=True, return_opp=need_opp)
        else:
            pred = model(stm_i, stm_o, nstm_i, nstm_o, buckets, use_spec=stage.use_spec, use_bucket_deltas=True)
            aux = {}
        weight = search_eval_weight(buckets, args.eval_weight, args.endgame_eval_weight)
        sw = niche_sample_weights(buckets, train_scores, args.niche_mode)
        loss, mae = compute_loss(pred, train_scores, wdls, weight, args.cp_loss_weight, args.loss_type, sample_weight=sw)
        if rg_sidecars and refs is not None and "rg_beta" in aux and args.rg_loss_weight > 0.0:
            shallow_np, mask_np = gather_sidecar(rg_sidecars, refs, cols=1)
            mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
            if mask_t.sum().item() > 0.5:
                shallow_t = torch.from_numpy(shallow_np).to(device, non_blocking=True)
                beta_target = (scores - shallow_t).clamp(-900.0, 900.0) / EVAL_SCALE
                rg_elem = F.huber_loss(aux["rg_beta"], beta_target, delta=1.5, reduction="none")
                loss = loss + args.rg_loss_weight * ((rg_elem * mask_t).sum() / mask_t.sum().clamp_min(1.0))
        if pinn_sidecars and refs is not None and "pinn" in aux and args.pinn_loss_weight > 0.0:
            pinn_np, mask_np = gather_sidecar(pinn_sidecars, refs, cols=2)
            mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
            if mask_t.sum().item() > 0.5:
                pinn_t = torch.from_numpy(pinn_np).to(device, non_blocking=True)
                pinn_elem = F.huber_loss(aux["pinn"], pinn_t, delta=1.0, reduction="none").mean(dim=1)
                loss = loss + args.pinn_loss_weight * ((pinn_elem * mask_t).sum() / mask_t.sum().clamp_min(1.0))
        if midgraph_sidecars and refs is not None and "midgraph" in aux and args.midgraph_loss_weight > 0.0:
            mg_np, mask_np = gather_sidecar(midgraph_sidecars, refs, cols=4)
            mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
            if mask_t.sum().item() > 0.5:
                mg_t = torch.from_numpy(mg_np).to(device, non_blocking=True)
                mg_elem = F.huber_loss(aux["midgraph"], mg_t, delta=1.0, reduction="none").mean(dim=1)
                loss = loss + args.midgraph_loss_weight * ((mg_elem * mask_t).sum() / mask_t.sum().clamp_min(1.0))
        if need_opp and refs is not None and "opp_pred" in aux:
            opp_np, mask_np = gather_sidecar(tempo_sidecars, refs, cols=1)
            valid_np = mask_np * (opp_np > -30000.0).astype(np.float32)
            mask_t = torch.from_numpy(valid_np).to(device, non_blocking=True)
            if mask_t.sum().item() > 0.5:
                opp_t = torch.from_numpy(opp_np).to(device, non_blocking=True)
                opp_pred = aux["opp_pred"]
                opp_bce = F.binary_cross_entropy_with_logits(opp_pred, torch.sigmoid(opp_t / EVAL_SCALE), reduction="none")
                tempo_pred = 0.5 * (pred + opp_pred)
                tempo_tgt = 0.5 * (scores + opp_t) / EVAL_SCALE
                tempo_hub = F.huber_loss(tempo_pred, tempo_tgt, delta=1.0, reduction="none")
                t_elem = 0.5 * opp_bce + 0.5 * tempo_hub
                loss = loss + args.tempo_loss_weight * ((t_elem * mask_t).sum() / mask_t.sum().clamp_min(1.0))
        if did_pool is not None and args.did_loss_weight > 0.0:
            good_b, bad_b, gs, bs, dr = did_pool.sample_batch(args.did_batch_size, did_rng, device)
            p_good = model(*good_b, use_spec=stage.use_spec, use_bucket_deltas=True)
            p_bad = model(*bad_b, use_spec=stage.use_spec, use_bucket_deltas=True)
            delta_pred_cp = (gs * p_good - bs * p_bad) * EVAL_SCALE
            margin = torch.clamp(0.5 * dr, min=40.0, max=250.0)
            did_rank = F.softplus(-(delta_pred_cp - margin) / float(args.did_tau)).mean()
            did_reg = F.huber_loss((delta_pred_cp - dr) / EVAL_SCALE, torch.zeros_like(dr), delta=1.5)
            loss = loss + args.did_loss_weight * (0.65 * did_rank + 0.35 * did_reg)
        loss.backward()
        if (optimizers.spec is not None and stage.use_spec and args.spec_psqt_grad_scale != 1.0
                and model.ft_spec.weight.grad is not None):
            model.ft_spec.weight.grad[:, args.l1_half :].mul_(args.spec_psqt_grad_scale)
        optimizers.step()
        if step % decay_every == 0:
            if use_fact:
                apply_decoupled_decay(model, optimizers, stage, args, decay_every)
            model.clamp_weights_()
        optimizers.advance_schedule()
        n = len(batch[4])
        loss_sum += float(loss.item()) * n
        mae_sum += float(mae.item()) * n
        count += n
    model.clamp_weights_()
    return loss_sum / max(1, count), mae_sum / max(1, count), count


def apply_decoupled_decay(model, optimizers, stage, args, steps):
    """L2 shrinkage of FT_krel / FT_kzone (and FT_spec in S2), applied every `steps` steps."""
    with torch.no_grad():
        # In S1 the factorizers are the first parameter group, in S2 the last.
        ft_lr = optimizers.main.param_groups[-1 if stage.use_spec else 0]["lr"]
        if args.krel_wd > 0.0:
            model.ft_krel.weight[:KREL_FEATURES].mul_(max(0.0, 1.0 - steps * ft_lr * args.krel_wd))
        if model.ft_kzone is not None and args.kzone_wd > 0.0:
            model.ft_kzone.weight[:KZONE_FEATURES].mul_(max(0.0, 1.0 - steps * ft_lr * args.kzone_wd))
        if stage.use_spec and args.spec_wd > 0.0 and optimizers.spec is not None:
            spec_lr = optimizers.spec.param_groups[0]["lr"]
            model.ft_spec.weight.mul_(max(0.0, 1.0 - steps * spec_lr * args.spec_wd))


def evaluate(model, reader, use_spec, args, device, rg_sidecars=None, pinn_sidecars=None, bucket_sidecars=None):
    """Mean validation (loss, cp MAE) in file order; (0, 0) without validation data."""
    if reader.count <= 0:
        return 0.0, 0.0
    reader.reset()
    model.eval()
    loss_sum = mae_sum = 0.0
    count = 0
    with torch.no_grad():
        for batch in reader.batches(prefetch=2):
            refs = batch[7] if len(batch) > 7 else None
            stm_i, stm_o, nstm_i, nstm_o, buckets, scores, wdls = to_device(batch[:7], device)
            if bucket_sidecars and refs is not None:
                bkt_np, bkt_mask = gather_sidecar(bucket_sidecars, refs, cols=1)
                if np.any(bkt_mask > 0.5):
                    bkt_t = torch.from_numpy(bkt_np.astype(np.int64)).to(device, non_blocking=True)
                    m_t = torch.from_numpy(bkt_mask > 0.5).to(device, non_blocking=True)
                    buckets = torch.where(m_t, bkt_t, buckets)
            pred = model(stm_i, stm_o, nstm_i, nstm_o, buckets, use_spec=use_spec, use_bucket_deltas=True)
            weight = search_eval_weight(buckets, args.eval_weight, args.endgame_eval_weight)
            loss, mae = compute_loss(pred, scores, wdls, weight, args.cp_loss_weight, args.loss_type)
            n = len(batch[4])
            loss_sum += float(loss.item()) * n
            mae_sum += float(mae.item()) * n
            count += n
    return loss_sum / max(1, count), mae_sum / max(1, count)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def average_states(states):
    """Element-wise mean of floating-point tensors (SWA); other tensors come from the first state."""
    result = {}
    for key, first in states[0].items():
        if first.is_floating_point():
            total = first.double().clone()
            for state in states[1:]:
                total.add_(state[key].double())
            result[key] = (total / float(len(states))).to(first.dtype)
        else:
            result[key] = first.clone()
    return result


def provenance(args, library):
    sources = digest_files([*args.data, library, *([args.resume] if args.resume else [])])
    sources.update(code_fingerprint(__file__))
    settings = {k: v for k, v in vars(args).items() if k != 'force'}
    settings.update(data=[str(Path(path).resolve()) for path in args.data], sdata_lib=str(Path(library).resolve()))
    return dict(schema_version=1, settings=settings, sources=sources,
                torch_version=torch.__version__, numpy_version=np.__version__)


def train(args):
    for weight in (args.eval_weight, args.endgame_eval_weight):
        if weight is not None and not 0.0 <= weight <= 1.0:
            raise ValueError('Search eval weights must be in [0, 1]')
    if args.data_weights is not None and (len(args.data_weights) != len(args.data)
            or not all(math.isfinite(w) and w >= 0.0 for w in args.data_weights) or not any(args.data_weights)):
        raise ValueError('--data-weights needs one nonnegative finite multiplier per file and positive total weight')
    output = Path(args.output)
    library = Path(args.sdata_lib) if args.sdata_lib else sdata.default_library()
    manifest = provenance(args, library)
    manifest_path = output.with_name(output.name + '.manifest.json')
    if args.force:
        write_json(manifest_path, manifest)
    else:
        try:
            frozen_manifest(manifest_path, manifest)
        except ValueError as error:
            raise ValueError(f'{error}; choose a new --output or use --force') from None

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    use_fact = not args.no_factorizer
    use_kzone = use_fact and (not args.no_kzone)
    warmup_epochs = args.warmup_epochs if (use_fact and not args.resume) else 0

    rg_sidecars = load_sidecars(args.rg_sidecars, np.int16, cols=1)
    pinn_sidecars = load_sidecars(args.pinn_sidecars, np.float32, cols=2)
    td_sidecars = load_sidecars(args.td_sidecars, np.int16, cols=1)
    tempo_sidecars = load_sidecars(args.tempo_sidecars, np.int16, cols=1)
    midgraph_sidecars = load_sidecars(args.midgraph_sidecars, np.float32, cols=4)
    bucket_sidecars = load_sidecars(args.bucket_sidecars, np.uint8, cols=1)
    need_refs = bool(rg_sidecars or pinn_sidecars or td_sidecars or tempo_sidecars or midgraph_sidecars or bucket_sidecars)
    if rg_sidecars and len(rg_sidecars) != len(args.data):
        raise ValueError('--rg-sidecars must have one entry per --data file (use "-" for files without sidecar)')
    if pinn_sidecars and len(pinn_sidecars) != len(args.data):
        raise ValueError('--pinn-sidecars must have one entry per --data file (use "-" for files without sidecar)')
    if td_sidecars and len(td_sidecars) != len(args.data):
        raise ValueError('--td-sidecars must have one entry per --data file (use "-" for files without sidecar)')
    if tempo_sidecars and len(tempo_sidecars) != len(args.data):
        raise ValueError('--tempo-sidecars must have one entry per --data file (use "-" for files without sidecar)')
    if midgraph_sidecars and len(midgraph_sidecars) != len(args.data):
        raise ValueError('--midgraph-sidecars must have one entry per --data file (use "-" for files without sidecar)')

    lib = sdata.load_library(library)
    did_pool = None
    did_rng = np.random.default_rng(args.seed + 777)
    if args.did_good_sdata and args.did_bad_sdata and args.did_meta_f32:
        did_pool = DidPairPool(lib, args.did_good_sdata, args.did_bad_sdata, args.did_meta_f32)
        print(f"{LOG} loaded DiD pair pool: {did_pool.count:,} counterfactual pairs (weight={args.did_loss_weight})", flush=True)
    with sdata.SdataReader(lib, args.data, args.batch_size, False, args.val_percent, args.mirror_prob,
                           args.seed, weights=args.data_weights, return_refs=need_refs) as train_data, \
            sdata.SdataReader(lib, args.data, args.batch_size, True, args.val_percent, 0,
                              args.seed + 1, return_refs=need_refs) as val_data:
        fact_desc = "base+krel+kzone+king" if use_kzone else "base+krel+king"
        print(
            f"{LOG} device={device} l1_half={args.l1_half} l2={args.l2} act={args.activation} "
            f"rg={bool(rg_sidecars)} pinn={bool(pinn_sidecars)} td={bool(td_sidecars)}({args.td_blend}) "
            f"tempo={bool(tempo_sidecars)}({args.tempo_loss_weight}) midgraph={bool(midgraph_sidecars)} "
            f"did={did_pool.count if did_pool else 0} niche={args.niche_mode} "
            f"factorizer={use_fact}({fact_desc}) "
            f"train={train_data.count:,} val={val_data.count:,} batch={args.batch_size} "
            f"epochs={args.epochs} (warmup={warmup_epochs}) base_lr={args.base_lr} lr={args.lr} "
            f"spec_lr={args.spec_lr} spec_eps={args.spec_eps} spec_wd={args.spec_wd} "
            f"eval_w={args.eval_weight} cp_w={args.cp_loss_weight} loss={args.loss_type} swa={args.swa_epochs}",
            flush=True,
        )
        if train_data.count == 0:
            raise RuntimeError("No training positions loaded!")

        model = ShidareNnueV3(
            l1_half=args.l1_half,
            use_factorizer=use_fact,
            l1_dropout=args.l1_dropout,
            use_kzone=use_kzone,
            l2=args.l2,
            activation=args.activation,
            rg_head=bool(rg_sidecars),
            pinn_head=bool(pinn_sidecars),
            midgraph_head=bool(midgraph_sidecars),
        ).to(device)
        if args.resume:
            ckpt = torch.load(args.resume, map_location=device, weights_only=True)
            missing, unexpected = model.load_state_dict(
                ckpt["model"], strict=not (rg_sidecars or pinn_sidecars or midgraph_sidecars))
            print(f"{LOG} resumed weights from {args.resume} (missing={len(missing)}, unexpected={len(unexpected)})",
                  flush=True)

        def save(use_spec, epoch, val_loss, **extra):
            """Export the model (and the checkpoint) after a validation improvement."""
            info = export(model, output, use_spec=use_spec, use_bucket_deltas=True,
                          contact_buckets=args.contact_buckets)
            if args.checkpoint:
                Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "l1_half": args.l1_half, "use_factorizer": use_fact,
                            "use_kzone": use_kzone, "epoch": epoch, "val_loss": val_loss, "use_spec": use_spec,
                            "use_bucket_deltas": True, **extra}, args.checkpoint)
            return info

        steps_per_epoch = max(1, (train_data.count + args.batch_size - 1) // args.batch_size)
        best_val_loss = float("inf")
        best_stage1_state = None
        swa_pool: list[tuple[float, dict]] = []  # (val_loss, cpu state) of the best S2 epochs
        history = []
        export_info = {}
        start = time.perf_counter()
        for stage in plan_stages(args.epochs, warmup_epochs):
            if stage.name == 'S2' and warmup_epochs > 0:
                if best_stage1_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_stage1_state.items()})
                    best_stage1_state = None
                    print(f"{LOG} Stage 2: restored best Stage 1 weights (val_loss={best_val_loss:.6f}) "
                          f"and unfroze HalfKA_hm FT_spec (eps={args.spec_eps}, lr={args.spec_lr})...", flush=True)
                else:
                    print(f"{LOG} Stage 2: unfreezing HalfKA_hm king-specific FT_spec...", flush=True)
            optimizers = build_optimizers(model, stage, args, steps_per_epoch, warmup_epochs)
            no_improve_epochs = 0
            for epoch in stage.epochs:
                epoch_start = time.perf_counter()
                train_data.shuffle(args.seed + epoch * 10007)
                train_loss, train_mae, trained = train_epoch(
                    model, train_data, optimizers, stage, args, device, rg_sidecars, pinn_sidecars,
                    td_sidecars, tempo_sidecars, midgraph_sidecars, bucket_sidecars, did_pool, did_rng)
                val_loss, val_mae = ((train_loss, train_mae) if val_data.count <= 0
                                     else evaluate(model, val_data, stage.use_spec, args, device,
                                                   rg_sidecars, pinn_sidecars, bucket_sidecars))
                elapsed = time.perf_counter() - epoch_start
                pos_per_sec = trained / max(1e-6, elapsed)
                improved = val_loss < best_val_loss
                if stage.use_spec and args.swa_epochs >= 2:
                    if len(swa_pool) < args.swa_epochs or val_loss < swa_pool[-1][0]:
                        swa_pool.append((val_loss, cpu_state(model)))
                        swa_pool.sort(key=lambda item: item[0])
                        del swa_pool[args.swa_epochs:]
                if improved:
                    best_val_loss = val_loss
                    no_improve_epochs = 0
                    if not stage.use_spec:
                        best_stage1_state = cpu_state(model)
                    export_info = save(stage.use_spec, epoch, val_loss)
                elif stage.use_spec:
                    no_improve_epochs += 1

                history.append({"epoch": epoch, "stage": stage.name, "train_loss": train_loss,
                                "train_mae": train_mae, "val_loss": val_loss, "val_mae": val_mae,
                                "lr": optimizers.lr, "pos_per_sec": pos_per_sec, "best": improved})
                spec_ft_rms = float(model.ft_spec.weight[:, : args.l1_half].detach().pow(2).mean().sqrt().item())
                spec_psqt_rms = float(model.ft_spec.weight[:, args.l1_half :].detach().pow(2).mean().sqrt().item())
                print(
                    f"[{stage.name}] epoch {epoch:3d}/{args.epochs} "
                    f"train_loss={train_loss:.6f} (mae={train_mae:.1f}cp) "
                    f"val_loss={val_loss:.6f} (mae={val_mae:.1f}cp) "
                    f"spec_rms={spec_ft_rms:.4f}/{spec_psqt_rms:.4f} "
                    f"lr={optimizers.lr:.2e} {pos_per_sec:,.0f} pos/s ({elapsed:.1f}s)"
                    + (" *BEST*" if improved else ""),
                    flush=True,
                )
                if stage.use_spec and args.patience > 0 and no_improve_epochs >= args.patience:
                    print(f"{LOG} early stopping after {no_improve_epochs} Stage 2 epochs without val improvement",
                          flush=True)
                    break

        swa_used = False
        if len(swa_pool) >= 2:
            model.load_state_dict({k: v.to(device) for k, v in average_states([s for _, s in swa_pool]).items()})
            model.clamp_weights_()
            swa_val_loss, swa_val_mae = evaluate(model, val_data, True, args, device, bucket_sidecars=bucket_sidecars)
            print(f"[SWA] averaged top-{len(swa_pool)} epochs: val_loss={swa_val_loss:.6f} "
                  f"(mae={swa_val_mae:.1f}cp) vs best_single={best_val_loss:.6f}", flush=True)
            if swa_val_loss < best_val_loss:
                best_val_loss = swa_val_loss
                swa_used = True
                export_info = save(True, -len(swa_pool), swa_val_loss, swa=True)
                print(f"[SWA] *NEW BEST* exported SWA model -> {args.output}", flush=True)

        if not output.exists():
            export_info = export(model, output, contact_buckets=args.contact_buckets)
        total_time = time.perf_counter() - start
        changed = changed_sources({path: digest for path, digest in manifest['sources'].items()
                                   if not args.checkpoint or path != str(Path(args.checkpoint).resolve())})
        if changed:
            raise RuntimeError(f'Training inputs or code changed during training: {changed}')
        summary = {
            "output": args.output,
            "l1_half": args.l1_half,
            "train_positions": train_data.count,
            "train_positions_per_file": train_data.file_epoch_counts,
            "val_positions": val_data.count,
            "epochs": args.epochs,
            "best_val_loss": best_val_loss,
            "swa_used": swa_used,
            "total_seconds": total_time,
            "export": export_info,
            "history": history,
            "manifest": str(manifest_path),
            "model_sha256": digest_file(output),
        }
    print(
        f"{LOG} DONE in {total_time:.1f}s best_val_loss={best_val_loss:.6f} "
        f"bytes={export_info['bytes']:,} clipped_ft={export_info['clipped_ft']} "
        f"clipped_fc={export_info['clipped_fc']}",
        flush=True,
    )
    if args.summary_json:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def argument_parser():
    parser = argparse.ArgumentParser(description="Train Shidare NNUE v3/v4 on CUDA GPU")
    parser.add_argument("--data", nargs="+", required=True, help="One or more .sdata files")
    parser.add_argument("--data-weights", nargs="+", type=float,
                        help="Per-file training draws per epoch as multiples of training positions "
                             "(e.g. 0.5 1 2). Validation visits every held-out record once.")
    parser.add_argument("--output", required=True, help="Output .nnue (SHIDNN01 v3/v4) path")
    parser.add_argument("--checkpoint", default="", help="Optional .pt checkpoint output path")
    parser.add_argument("--resume", default="", help="Optional .pt checkpoint to resume from")
    parser.add_argument("--sdata-lib", default="", help="Path to libshidare_sdata.so")
    parser.add_argument("--l1-half", type=int, default=256, help="FT half width (64..1024, step 64)")
    parser.add_argument("--l2", type=int, default=32, choices=[32, 64], help="FC1 output width (32 or 64)")
    parser.add_argument("--activation", choices=["pairwise", "screlu"], default="pairwise", help="L1 activation (pairwise=v3, screlu=v4)")
    parser.add_argument("--epochs", type=int, default=14, help="Total training epochs")
    parser.add_argument("--warmup-epochs", type=int, default=4, help="Stage 1 epochs (FT_base + FT_krel + FT_king + shared MLP)")
    parser.add_argument("--batch-size", type=int, default=4096, help="Mini-batch size")
    parser.add_argument("--base-lr", type=float, default=4e-3, help="Stage 1 LR")
    parser.add_argument("--lr", type=float, default=8e-4, help="Stage 2 LR")
    parser.add_argument("--min-lr", type=float, default=2e-5, help="Final cosine LR")
    parser.add_argument("--eval-weight", type=float, default=0.90, help="Blend weight on search eval vs WDL (0..1)")
    parser.add_argument("--endgame-eval-weight", type=float,
                        help="Search eval weight at material bucket 7, interpolated from --eval-weight at bucket 0")
    parser.add_argument("--cp-loss-weight", type=float, default=0.10, help="Huber CP anchor weight")
    parser.add_argument("--loss-type", choices=["bce", "wdl_mse", "sf25"], default="bce", help="Primary WDL loss")
    parser.add_argument("--val-percent", type=int, default=5, help="Percent of games held out for validation")
    parser.add_argument("--mirror-prob", type=int, default=50, help="Horizontal mirror augmentation %%")
    parser.add_argument("--no-factorizer", action="store_true", help="Disable virtual factorizers")
    parser.add_argument("--no-kzone", action="store_true", help="Disable FT_kzone virtual factorizer")
    parser.add_argument("--krel-wd", type=float, default=0.08, help="Decoupled L2 shrinkage on FT_krel")
    parser.add_argument("--kzone-wd", type=float, default=0.20, help="Decoupled L2 shrinkage on FT_kzone")
    parser.add_argument("--spec-wd", type=float, default=3.0, help="Decoupled L2 shrinkage on FT_spec")
    parser.add_argument("--spec-lr", type=float, default=3e-4, help="Stage 2 / joint LR for FT_spec")
    parser.add_argument("--spec-eps", type=float, default=1e-3, help="AdamW eps for FT_spec (frequency damping)")
    parser.add_argument("--spec-psqt-grad-scale", type=float, default=1.0, help="Scale factor on FT_spec PSQT grad to match FT grad scale")
    parser.add_argument("--stage2-warmup-frac", type=float, default=0.15, help="Linear LR warmup fraction of 1 epoch")
    parser.add_argument("--l1-dropout", type=float, default=0.0, help="Dropout on Pairwise-CReLU L1 output")
    parser.add_argument("--swa-epochs", type=int, default=0, help="Average top-K best validation checkpoints at end (0=disabled)")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience in Stage 2 (0=disabled)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rg-sidecars", nargs="+", help="Per-file int16 shallow-eval sidecar paths ('-' to mask) for SHIDNN01 v5 RG head")
    parser.add_argument("--rg-loss-weight", type=float, default=0.15, help="Huber loss weight for RG beta head")
    parser.add_argument("--pinn-sidecars", nargs="+", help="Per-file float32x2 king-percolation sidecar paths ('-' to mask) for PINN aux head")
    parser.add_argument("--pinn-loss-weight", type=float, default=0.05, help="Huber loss weight for PINN percolation aux head")
    parser.add_argument("--td-sidecars", nargs="+", help="Per-file int16 Retrace TD(lambda) target sidecars ('-' to mask)")
    parser.add_argument("--td-blend", type=float, default=0.0, help="Blend factor on TD(lambda) targets during training (0..1)")
    parser.add_argument("--tempo-sidecars", nargs="+", help="Per-file int16 opposite-STM score sidecars (-32768=skip, '-'=mask)")
    parser.add_argument("--tempo-loss-weight", type=float, default=0.0, help="No-arbitrage opposite-STM + tempo shadow-price loss weight")
    parser.add_argument("--midgraph-sidecars", nargs="+", help="Per-file float32x4 midgame graph invariant sidecars ('-' to mask)")
    parser.add_argument("--midgraph-loss-weight", type=float, default=0.0, help="Midgame graph auxiliary distillation Huber loss weight")
    parser.add_argument("--did-good-sdata", default="", help="Good-branch PV-leaf .sdata for DiD pairwise contrastive loss")
    parser.add_argument("--did-bad-sdata", default="", help="Bad-branch PV-leaf .sdata aligned 1:1 with --did-good-sdata")
    parser.add_argument("--did-meta-f32", default="", help="float32[N,3] (good_sign, bad_sign, delta_ref_cp) for DiD pairs")
    parser.add_argument("--did-loss-weight", type=float, default=0.0, help="Econometric DiD pairwise loss weight")
    parser.add_argument("--did-batch-size", type=int, default=256, help="Counterfactual pairs sampled per training step")
    parser.add_argument("--did-tau", type=float, default=250.0, help="Softplus temperature (cp) for DiD ranking loss")
    parser.add_argument("--bucket-sidecars", nargs="+", help="Per-file uint8 override bucket sidecars (e.g. contact buckets for v6)")
    parser.add_argument("--contact-buckets", action="store_true", help="Export SHIDNN01 v6 with contact order-parameter phase buckets")
    parser.add_argument("--niche-mode", choices=["standard", "aggressive", "defensive"], default="standard",
                        help="Ecological niche selection pressure for multi-species coevolution training")
    parser.add_argument("--summary-json", default="", help="Optional JSON summary output path")
    parser.add_argument("--force", action="store_true", help="Replace a frozen manifest with a different configuration")
    return parser


if __name__ == "__main__":
    train(argument_parser().parse_args())

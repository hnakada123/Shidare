#!/usr/bin/env python3
"""MultiPV Sibling Contrastive + Virtual Factorizer QAT NNUE Trainer for Shidare (SHIDNN01 v3).

Combines:
1. All-pairs sibling difference & Softmax ListNet ranking loss over qsearch-settled MultiPV leaves (canceling root board-bias noise).
2. Bounded horizon-surprise weighting (1 + alpha * tanh(|s0 - root_qsearch| / 120)) without target-score censoring.
3. Optional training-only Auxiliary Policy Heads (destination square, origin/drop, piece action) discarded at .nnue export.
4. Virtual residual factorizers (Base + KRel, with optional KZone and low-rank Tucker factor) folded losslessly into the
   SHIDNN01 v3 FT table on export (zero C++ inference overhead, bit-exact v3 compatibility).
5. Dual-stream interleaved anchor batching (including non-quiet stand_pat protection and endgame TD/anti-entering-king data)
   with explicit step-1 L2 gradient-norm diagnostics and WiSE-FT weight-space interpolation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'tools') not in sys.path:
    sys.path.insert(0, str(REPO / 'tools'))

from shidare_tools import sdata
from shidare_tools.nnue import format as fmt
from shidare_tools.nnue.model import KREL_FEATURES, KZONE_FEATURES, build_factorizer_maps

CP = fmt.EVAL_SCALE  # 600.0
CLIP = 127.0 / fmt.FT_SCALE
LIM = dict(
    ft=fmt.FT_WEIGHT_LIMIT / fmt.FT_SCALE * 0.999,
    bias=fmt.FT_BIAS_LIMIT / fmt.FT_SCALE * 0.97,
    psqt=fmt.PSQT_LIMIT / (CP * fmt.PSQT_SCALE) * 0.9,
    fc=fmt.FC_WEIGHT_LIMIT / fmt.WEIGHT_SCALE,
    fc3=fmt.FC3_WEIGHT_LIMIT / (CP * fmt.WEIGHT_SCALE),
)

PAIR_I = (0, 0, 0, 1, 1, 2)
PAIR_J = (1, 2, 3, 2, 3, 3)


def rounded(w: torch.Tensor, scale: float) -> torch.Tensor:
    return w + (torch.round(w * scale) / scale - w).detach()


def floored(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.floor(x * 128.0 + 1e-3) / 128.0 - x).detach()


class ContrastiveQatNet(nn.Module):
    """SHIDNN01 v3 QAT model with virtual factorizer and optional training-only Auxiliary Policy Heads."""
    fc1_scale = fmt.WEIGHT_SCALE

    def __init__(self, network: fmt.Network, factorize: bool = True, use_kzone: bool = False, low_rank: int = 0):
        super().__init__()
        self.exact = True
        self.ft_int = None
        self.factorize = factorize
        self.use_kzone = factorize and use_kzone
        self.low_rank = low_rank if factorize else 0
        self.l1 = network.l1
        self.activation = network.activation
        self.l2 = network.l2
        width = network.l1 + fmt.BUCKETS

        if factorize:
            _, krel, _, kzone = build_factorizer_maps()
            self.register_buffer('krel_map', torch.from_numpy(krel), persistent=False)
            self.base = nn.Parameter(torch.zeros(fmt.FEATURES_PER_KING, width))
            self.krel = nn.Parameter(torch.zeros(KREL_FEATURES + 1, width))
            if self.use_kzone:
                self.register_buffer('kzone_map', torch.from_numpy(kzone), persistent=False)
                self.kzone = nn.Parameter(torch.zeros(KZONE_FEATURES + 1, width))
            else:
                self.kzone = None
            if self.low_rank > 0:
                u_init = torch.empty(fmt.KING_BUCKETS, self.low_rank)
                nn.init.orthogonal_(u_init, gain=0.20)
                self.u_king = nn.Parameter(u_init)
                self.v_feat = nn.Parameter(torch.zeros(fmt.FEATURES_PER_KING, self.low_rank, width))
            else:
                self.u_king = None
                self.v_feat = None

        table = np.concatenate([
            network.ft_weights.astype(np.float32) / fmt.FT_SCALE,
            network.psqt.astype(np.float32) / (CP * fmt.PSQT_SCALE),
        ], axis=1)
        self.ft = nn.EmbeddingBag.from_pretrained(torch.from_numpy(table), freeze=False, mode='sum')
        p = lambda a, s: nn.Parameter(torch.from_numpy(a.astype(np.float32) / s))
        hidden = fmt.FT_SCALE * fmt.WEIGHT_SCALE
        self.ft_bias = p(network.ft_bias, fmt.FT_SCALE)
        self.fc1_w = p(network.fc1_weights, fmt.WEIGHT_SCALE)
        self.fc1_b = p(network.fc1_bias, hidden)
        self.fc2_w = p(network.fc2_weights, fmt.WEIGHT_SCALE)
        self.fc2_b = p(network.fc2_bias, hidden)
        self.fc3_w = p(network.fc3_weights, CP * fmt.WEIGHT_SCALE)
        self.fc3_b = p(network.fc3_bias, CP * fmt.FT_SCALE * fmt.WEIGHT_SCALE)

        fc1_in = fmt.fc1_inputs(self.l1, self.activation)
        self.aux_to = nn.Linear(fc1_in, 81)
        self.aux_from = nn.Linear(fc1_in, 88)
        self.aux_act = nn.Linear(fc1_in, 28)

    def _low_rank_table(self) -> torch.Tensor | None:
        if not self.factorize or self.u_king is None or self.v_feat is None:
            return None
        return torch.einsum('kr,frd->kfd', self.u_king, self.v_feat).reshape(fmt.FEATURES, -1)

    def prepare(self, train: bool):
        if not self.exact:
            self.ft_int = None
            return
        with torch.no_grad():
            if self.ft_int is None:
                self.ft_int = torch.empty_like(self.ft.weight)
            table = self.ft_int.detach()
            if self.factorize:
                torch.index_select(self.krel, 0, self.krel_map, out=table)
                if self.use_kzone and self.kzone is not None:
                    table.add_(self.kzone[self.kzone_map])
                table.view(fmt.KING_BUCKETS, fmt.FEATURES_PER_KING, -1).add_(self.base)
                lr_tbl = self._low_rank_table()
                if lr_tbl is not None:
                    table.add_(lr_tbl)
                table.add_(self.ft.weight).mul_(128.0)
            else:
                torch.mul(self.ft.weight, 128.0, out=table)
            table[:, :self.l1].round_()
            table.mul_(1.0 / 128.0)
        self.ft_int = table.requires_grad_(train)
        self.ft_int.grad = None

    def take_grad(self):
        if self.ft_int is not None and self.ft_int.grad is not None:
            grad = self.ft_int.grad
            self.ft.weight.grad = grad
            if self.factorize:
                grad_kf = grad.view(fmt.KING_BUCKETS, fmt.FEATURES_PER_KING, -1)
                self.base.grad = grad_kf.sum(0)
                self.krel.grad = torch.zeros_like(self.krel).index_add_(0, self.krel_map, grad)
                self.krel.grad[KREL_FEATURES] = 0.0
                if self.use_kzone and self.kzone is not None:
                    self.kzone.grad = torch.zeros_like(self.kzone).index_add_(0, self.kzone_map, grad)
                    self.kzone.grad[KZONE_FEATURES] = 0.0
                if self.u_king is not None and self.v_feat is not None:
                    self.u_king.grad = torch.einsum('kfd,frd->kr', grad_kf, self.v_feat.detach())
                    self.v_feat.grad = torch.einsum('kr,kfd->frd', self.u_king.detach(), grad_kf)
            self.ft_int.grad = None

    @torch.no_grad()
    def fold_(self):
        if self.factorize:
            self.krel.data[KREL_FEATURES].zero_()
            self.ft.weight.view(fmt.KING_BUCKETS, fmt.FEATURES_PER_KING, -1).add_(self.base)
            self.ft.weight.add_(self.krel[self.krel_map])
            if self.use_kzone and self.kzone is not None:
                self.kzone.data[KZONE_FEATURES].zero_()
                self.ft.weight.add_(self.kzone[self.kzone_map])
                self.kzone.zero_()
            lr_tbl = self._low_rank_table()
            if lr_tbl is not None:
                self.ft.weight.add_(lr_tbl)
                self.v_feat.zero_()
            self.base.zero_()
            self.krel.zero_()

    def side(self, idx: torch.Tensor, off: torch.Tensor):
        table = self.ft_int if self.exact else self.ft.weight
        raw = F.embedding_bag(idx, table, off, mode='sum')
        bias = rounded(self.ft_bias, 128.0) if self.exact else self.ft_bias
        ft = (raw[:, :self.l1] + bias).clamp(0.0, CLIP)
        if self.activation == 'pairwise':
            ft = ft[:, :self.l1 // 2] * ft[:, self.l1 // 2:]
        else:
            ft = ft * ft
        return (floored(ft) if self.exact else ft), raw[:, self.l1:]

    def forward_with_l1(self, si, so, ni, no, bucket, num_roots: int = 0):
        s, sp = self.side(si, so)
        n, np_ = self.side(ni, no)
        x = torch.cat([s, n], 1)
        rows = torch.arange(len(bucket), device=bucket.device)
        w1 = rounded(self.fc1_w, self.fc1_scale) if self.exact else self.fc1_w
        w2 = rounded(self.fc2_w, fmt.WEIGHT_SCALE) if self.exact else self.fc2_w
        cut = floored if self.exact else (lambda v: v)
        h = cut(F.linear(x, w1.reshape(-1, x.shape[1]), self.fc1_b.reshape(-1))
                .view(len(bucket), 8, -1)[rows, bucket]).clamp(0.0, CLIP)
        h = cut(F.linear(h, w2.reshape(-1, h.shape[1]), self.fc2_b.reshape(-1))
                .view(len(bucket), 8, -1)[rows, bucket]).clamp(0.0, CLIP)
        out = (h * self.fc3_w[bucket]).sum(1) + self.fc3_b[bucket] + (sp - np_)[rows, bucket]
        root_l1 = x[:num_roots] if num_roots > 0 else None
        return out, root_l1

    def forward(self, si, so, ni, no, bucket):
        out, _ = self.forward_with_l1(si, so, ni, no, bucket, 0)
        return out

    def policy_logits(self, root_l1: torch.Tensor):
        normed = root_l1 * (1.0 / CLIP)
        return self.aux_to(normed), self.aux_from(normed), self.aux_act(normed)

    @torch.no_grad()
    def clamp_(self):
        self.ft.weight[:, :self.l1].clamp_(-LIM['ft'], LIM['ft'])
        self.ft.weight[:, self.l1:].clamp_(-LIM['psqt'], LIM['psqt'])
        self.ft_bias.clamp_(-LIM['bias'], LIM['bias'])
        self.fc1_w.clamp_(-LIM['fc'], LIM['fc'])
        self.fc2_w.clamp_(-LIM['fc'], LIM['fc'])
        self.fc3_w.clamp_(-LIM['fc3'], LIM['fc3'])
        if self.factorize:
            self.krel.data[KREL_FEATURES].zero_()
            if self.use_kzone and self.kzone is not None:
                self.kzone.data[KZONE_FEATURES].zero_()

    def network(self):
        a = lambda t: t.detach().cpu().numpy().astype(np.float64)
        table = a(self.ft.weight)
        weights = dict(
            ft_bias=a(self.ft_bias),
            ft_weights=table[:, :self.l1],
            psqt=table[:, self.l1:],
            fc1_w=a(self.fc1_w),
            fc1_b=a(self.fc1_b),
            fc2_w=a(self.fc2_w),
            fc2_b=a(self.fc2_b),
            fc3_w=a(self.fc3_w),
            fc3_b=a(self.fc3_b),
        )
        return fmt.quantize(weights, self.activation)


def anchor_loss_fn(pred: torch.Tensor, score_cp: torch.Tensor, wdl: torch.Tensor,
                   wdl_weight: float, cp_weight: float) -> torch.Tensor:
    target = (1.0 - wdl_weight) * torch.sigmoid(score_cp / CP) + wdl_weight * wdl
    loss = F.binary_cross_entropy_with_logits(pred, target)
    if cp_weight > 0.0:
        loss = loss + cp_weight * F.huber_loss(pred, score_cp / CP, delta=2.0)
    return loss


def mpv_contrastive_loss_fn(
    net: ContrastiveQatNet,
    mb: dict[str, np.ndarray],
    device: torch.device,
    *,
    diff_weight: float,
    list_weight: float,
    root_cal_weight: float,
    policy_weight: float,
    surprise_alpha: float,
    mpv_gate_cp: float,
    detach_aux: bool,
    cp_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    G = int(mb['num_groups'])
    si = torch.from_numpy(mb['stm_idx']).to(device, non_blocking=True)
    so = torch.from_numpy(mb['stm_off']).to(device, non_blocking=True)
    ni = torch.from_numpy(mb['nstm_idx']).to(device, non_blocking=True)
    no = torch.from_numpy(mb['nstm_off']).to(device, non_blocking=True)
    buckets = torch.from_numpy(mb['buckets']).to(device, non_blocking=True)

    root_scores = torch.from_numpy(mb['root_scores']).to(device, non_blocking=True)
    root_wdls = torch.from_numpy(mb['root_wdls']).to(device, non_blocking=True)
    root_qsearches = torch.from_numpy(mb['root_qsearches']).to(device, non_blocking=True)
    child_counts = torch.from_numpy(mb['child_counts']).to(device, non_blocking=True)
    child_pos_idx = torch.from_numpy(mb['child_pos_idx']).to(device, non_blocking=True)
    child_signs = torch.from_numpy(mb['child_signs']).to(device, non_blocking=True)
    child_scores = torch.from_numpy(mb['child_scores']).to(device, non_blocking=True)
    best_from_drop = torch.from_numpy(mb['best_from_drop']).to(device, non_blocking=True) if policy_weight > 0.0 else None
    best_action = torch.from_numpy(mb['best_action']).to(device, non_blocking=True) if policy_weight > 0.0 else None
    child_to_sq = torch.from_numpy(mb['child_to_sq']).to(device, non_blocking=True) if policy_weight > 0.0 else None

    pred_all, root_l1 = net.forward_with_l1(si, so, ni, no, buckets, num_roots=(G if policy_weight > 0.0 else 0))
    pred_roots = pred_all[:G]
    v_hat = pred_all[child_pos_idx] * child_signs
    s_logit = child_scores * (1.0 / CP)

    slots = torch.arange(4, device=device).unsqueeze(0)
    valid = slots < child_counts.unsqueeze(1)

    if surprise_alpha > 0.0:
        surp = (root_scores - root_qsearches).abs()
        w_g = 1.0 + surprise_alpha * torch.tanh(surp * (1.0 / 120.0))
    else:
        w_g = torch.ones(G, device=device)
    if mpv_gate_cp > 0.0:
        w_g = w_g * torch.sigmoid((mpv_gate_cp - root_scores.abs()) * (1.0 / 120.0))
    w_g = w_g / w_g.mean().clamp_min(1e-6)

    # 1. All-pairs sibling differential loss
    pi = torch.tensor(PAIR_I, device=device)
    pj = torch.tensor(PAIR_J, device=device)
    pair_valid = valid[:, pi] & valid[:, pj]

    dv_pred = v_hat[:, pi] - v_hat[:, pj]
    dv_targ = s_logit[:, pi] - s_logit[:, pj]

    dwdl_pred = torch.sigmoid(v_hat[:, pi]) - torch.sigmoid(v_hat[:, pj])
    dwdl_targ = torch.sigmoid(s_logit[:, pi]) - torch.sigmoid(s_logit[:, pj])

    mid_focus = 1.0 / (1.0 + (root_scores.unsqueeze(1) * (1.0 / 900.0)).pow(2))
    pair_err = 4.0 * (dwdl_pred - dwdl_targ).pow(2) + 0.50 * mid_focus * F.huber_loss(
        dv_pred, dv_targ, reduction='none', delta=0.5)
    pair_w = w_g.unsqueeze(1) * pair_valid.float()
    loss_diff = (pair_err * pair_w).sum() / pair_w.sum().clamp_min(1.0)

    # 2. Softmax ListNet ranking KL loss over valid MultiPV siblings
    tau_cp = torch.clamp(0.12 * root_scores.abs(), min=45.0).unsqueeze(1)
    neg_inf = torch.tensor(-1e9, device=device)
    targ_logits = torch.where(valid, child_scores / tau_cp, neg_inf)
    pred_logits = torch.where(valid, (v_hat * CP) / tau_cp, neg_inf)
    p_targ = F.softmax(targ_logits, dim=1)
    log_p_pred = F.log_softmax(pred_logits, dim=1)
    log_p_targ = F.log_softmax(targ_logits, dim=1)
    kl_per_g = (p_targ * (log_p_targ - log_p_pred)).sum(dim=1) * (45.0 / CP)
    loss_list = (kl_per_g * w_g).mean()

    # 3. Calibration anchor on quiet root & settled leaves
    root_t = torch.sigmoid(root_scores * (1.0 / CP))
    root_per_g = F.binary_cross_entropy_with_logits(pred_roots, root_t, reduction='none')
    if cp_weight > 0.0:
        root_per_g = root_per_g + cp_weight * F.huber_loss(
            pred_roots, root_scores * (1.0 / CP), reduction='none', delta=2.0)
    loss_root_cal = (root_per_g * w_g).mean()

    leaf_bce_raw = F.binary_cross_entropy_with_logits(
        v_hat, torch.sigmoid(s_logit), reduction='none') * valid.float()
    leaf_w = w_g.unsqueeze(1) * valid.float()
    leaf_bce = (leaf_bce_raw * w_g.unsqueeze(1)).sum() / leaf_w.sum().clamp_min(1.0)
    loss_cal = 0.70 * loss_root_cal + 0.30 * leaf_bce

    # 4. Auxiliary Policy Heads (only computed when policy_weight > 0)
    if policy_weight > 0.0 and root_l1 is not None:
        l1_in = root_l1.detach() if detach_aux else root_l1
        logits_to, logits_from, logits_act = net.policy_logits(l1_in)
        soft_to_dist = torch.zeros((G, 81), device=device)
        soft_to_dist.scatter_add_(1, child_to_sq, p_targ * valid.float())
        soft_to_dist = soft_to_dist / soft_to_dist.sum(dim=1, keepdim=True).clamp_min(1e-6)
        loss_pol_to = -(soft_to_dist * F.log_softmax(logits_to, dim=1)).sum(dim=1).mean()
        loss_pol_from = F.cross_entropy(logits_from, best_from_drop)
        loss_pol_act = F.cross_entropy(logits_act, best_action)
        loss_aux = loss_pol_to + 0.5 * loss_pol_from + 0.5 * loss_pol_act
    else:
        loss_aux = torch.zeros((), device=device)

    total = (diff_weight * loss_diff +
             list_weight * loss_list +
             root_cal_weight * loss_cal +
             policy_weight * loss_aux)
    stats = {
        'diff': float(loss_diff.detach()),
        'list': float(loss_list.detach()),
        'cal': float(loss_cal.detach()),
        'aux': float(loss_aux.detach()),
    }
    return total, stats


@torch.no_grad()
def evaluate_sdata(net: ContrastiveQatNet, reader: sdata.SdataReader, device: torch.device) -> tuple[float, float]:
    reader.reset()
    net.eval()
    net.prepare(False)
    se = bce = 0.0
    n = 0
    for batch in reader.batches(prefetch=2, reuse_buffers=True):
        si, so, ni, no, b, score, _ = (torch.from_numpy(x).to(device) for x in batch[:7])
        t = torch.sigmoid(score / CP)
        pred = net(si, so, ni, no, b)
        se += float((torch.sigmoid(pred) - t).pow(2).sum())
        bce += float(F.binary_cross_entropy_with_logits(pred, t, reduction='sum'))
        n += len(b)
    net.train()
    return math.sqrt(se / max(1, n)), bce / max(1, n)


@torch.no_grad()
def evaluate_mpv(net: ContrastiveQatNet, reader: sdata.MpvReader, device: torch.device) -> dict[str, float]:
    """Evaluate 1-ply+qsearch move-selection Top-1 accuracy, pairwise accuracy, and cp search regret."""
    reader.reset()
    net.eval()
    net.prepare(False)

    total_g = top1_ok = 0
    mid_g = mid_top1_ok = 0
    pair_n = pair_ok = 0
    regret_sum = mid_regret_sum = 0.0

    pi = torch.tensor(PAIR_I, device=device)
    pj = torch.tensor(PAIR_J, device=device)

    for mb in reader.batches():
        G = int(mb['num_groups'])
        si = torch.from_numpy(mb['stm_idx']).to(device)
        so = torch.from_numpy(mb['stm_off']).to(device)
        ni = torch.from_numpy(mb['nstm_idx']).to(device)
        no = torch.from_numpy(mb['nstm_off']).to(device)
        buckets = torch.from_numpy(mb['buckets']).to(device)
        child_counts = torch.from_numpy(mb['child_counts']).to(device)
        child_pos_idx = torch.from_numpy(mb['child_pos_idx']).to(device)
        child_signs = torch.from_numpy(mb['child_signs']).to(device)
        child_scores = torch.from_numpy(mb['child_scores']).to(device)

        pred_all = net(si, so, ni, no, buckets)
        v_hat_cp = pred_all[child_pos_idx] * child_signs * CP
        slots = torch.arange(4, device=device).unsqueeze(0)
        valid = slots < child_counts.unsqueeze(1)
        masked_v = torch.where(valid, v_hat_cp, torch.tensor(-1e9, device=device))

        chosen = masked_v.argmax(dim=1)
        chosen_true_cp = child_scores[torch.arange(G, device=device), chosen]
        best_true_cp = child_scores[:, 0]
        regret = (best_true_cp - chosen_true_cp).clamp_min(0.0)

        gap01 = child_scores[:, 0] - child_scores[:, 1]
        nontrivial = gap01 >= 15.0
        if nontrivial.any():
            total_g += int(nontrivial.sum())
            top1_ok += int((chosen[nontrivial] == 0).sum())
            regret_sum += float(regret[nontrivial].sum())

        mid_mask = (best_true_cp.abs() <= 800.0) & (gap01 >= 20.0) & (gap01 <= 200.0)
        if mid_mask.any():
            mid_g += int(mid_mask.sum())
            mid_top1_ok += int((chosen[mid_mask] == 0).sum())
            mid_regret_sum += float(regret[mid_mask].sum())

        p_valid = valid[:, pi] & valid[:, pj] & ((child_scores[:, pi] - child_scores[:, pj]) >= 20.0)
        if p_valid.any():
            pair_n += int(p_valid.sum())
            pair_ok += int(((v_hat_cp[:, pi] > v_hat_cp[:, pj]) & p_valid).sum())

    net.train()
    return {
        'top1_acc': round(100.0 * top1_ok / max(1, total_g), 3),
        'mid_top1_acc': round(100.0 * mid_top1_ok / max(1, mid_g), 3),
        'pair20_acc': round(100.0 * pair_ok / max(1, pair_n), 3),
        'regret_cp': round(regret_sum / max(1, total_g), 2),
        'mid_regret_cp': round(mid_regret_sum / max(1, mid_g), 2),
    }


def blend_folded_states(init_state: dict[str, torch.Tensor],
                        fine_state: dict[str, torch.Tensor],
                        alpha: float) -> dict[str, torch.Tensor]:
    zero_keys = {'base', 'krel', 'kzone', 'v_feat'}
    out = {}
    for k, v_fine in fine_state.items():
        if k in zero_keys:
            out[k] = torch.zeros_like(v_fine)
        elif k.startswith('aux_') or k == 'u_king':
            out[k] = v_fine.clone()
        elif v_fine.is_floating_point() and k in init_state:
            out[k] = torch.lerp(init_state[k], v_fine, alpha)
        else:
            out[k] = v_fine.clone()
    return out


def argument_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True)
    p.add_argument('--resume', default='')
    p.add_argument('--anchor-data', nargs='+', required=True)
    p.add_argument('--anchor-weights', nargs='+', type=float, required=True)
    p.add_argument('--mpv-data', nargs='+', required=True)
    p.add_argument('--mpv-weights', nargs='+', type=float, default=None)
    p.add_argument('--mpv-val', required=True)
    p.add_argument('--val', nargs='+', default=[])
    p.add_argument('--output', required=True)
    p.add_argument('--lib', default=str(REPO / 'build-avx2/libshidare_sdata.so'))
    p.add_argument('--steps', type=int, default=2600)
    p.add_argument('--anchor-batch', type=int, default=16384)
    p.add_argument('--mpv-group-batch', type=int, default=640)
    p.add_argument('--lr', type=float, default=3.5e-5)
    p.add_argument('--head-lr', type=float, default=8.5e-5)
    p.add_argument('--table-lr', type=float, default=7.0e-5)
    p.add_argument('--aux-lr', type=float, default=1.5e-3)
    p.add_argument('--min-lr', type=float, default=2.0e-6)
    p.add_argument('--warmup', type=int, default=180)
    p.add_argument('--aux-freeze-steps', type=int, default=300)
    p.add_argument('--no-factorize', action='store_true')
    p.add_argument('--use-kzone', action='store_true')
    p.add_argument('--low-rank', type=int, default=0)
    p.add_argument('--anchor-weight', type=float, default=1.0)
    p.add_argument('--diff-weight', type=float, default=0.085)
    p.add_argument('--list-weight', type=float, default=0.025)
    p.add_argument('--root-cal-weight', type=float, default=0.045)
    p.add_argument('--policy-weight', type=float, default=0.0)
    p.add_argument('--surprise-alpha', type=float, default=0.75)
    p.add_argument('--mpv-gate-cp', type=float, default=0.0)
    p.add_argument('--cp-weight', type=float, default=0.08)
    p.add_argument('--ema', type=float, default=0.997)
    p.add_argument('--ema-start-frac', type=float, default=0.40)
    p.add_argument('--report', type=int, default=200)
    p.add_argument('--val-every', type=int, default=2)
    p.add_argument('--seed', type=int, default=20270101)
    p.add_argument('--wiseft-alphas', nargs='+', type=float, default=[1.0, 0.85, 0.70])
    return p


def main(args: argparse.Namespace | None = None):
    a = args if args is not None else argument_parser().parse_args()
    torch.manual_seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lib = sdata.load_library(a.lib)
    initial = fmt.read(a.init)
    net = ContrastiveQatNet(initial, factorize=not a.no_factorize,
                            use_kzone=a.use_kzone, low_rank=a.low_rank).to(device)
    if a.resume:
        net.load_state_dict(torch.load(a.resume, map_location=device, weights_only=True), strict=False)
        net.fold_()
    init_folded_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    vals = [(Path(v).name, sdata.SdataReader(lib, [v], 16384, False, 0, 0, 1)) for v in a.val]
    mpv_val_reader = sdata.MpvReader(lib, [a.mpv_val], 1024, validation=False, val_percent=0, mirror_prob_pct=0, seed=1)

    try:
        print(f'[contrastive_qat] device={device} {json.dumps(vars(a), ensure_ascii=False)}', flush=True)
        base_mpv = evaluate_mpv(net, mpv_val_reader, device)
        print(f'[contrastive_qat] step 0 mpv_val ({mpv_val_reader.count} grps): {base_mpv}', flush=True)
        baseline_metrics = {'mpv_val': base_mpv, 'sdata_val': {}}
        for name, reader in vals:
            rmse, bce = evaluate_sdata(net, reader, device)
            baseline_metrics['sdata_val'][name] = {'rmse': round(rmse, 5), 'bce': round(bce, 6)}
            print(f'[contrastive_qat] step 0 {name}: rmse={rmse:.5f} bce={bce:.6f}', flush=True)

        table_names = {'base', 'krel', 'kzone', 'u_king', 'v_feat'}
        aux_names = {n for n, _ in net.named_parameters() if n.startswith('aux_')}
        tables = [q for n, q in net.named_parameters() if n in table_names]
        aux_params = [q for n, q in net.named_parameters() if n in aux_names]
        heads = [q for n, q in net.named_parameters() if n not in table_names and n not in aux_names and n != 'ft.weight']

        groups = [
            dict(params=[net.ft.weight], lr=a.lr),
            dict(params=heads, lr=a.head_lr),
        ]
        if tables:
            groups.append(dict(params=tables, lr=a.table_lr))
        if aux_params and a.policy_weight > 0.0:
            groups.append(dict(params=aux_params, lr=a.aux_lr))
        opt = torch.optim.Adam(groups, betas=(0.9, 0.999), eps=1e-7)

        def scale(step: int) -> float:
            if step < a.warmup:
                return max(0.02, (step + 1) / max(1, a.warmup))
            x = (step - a.warmup) / max(1, a.steps - a.warmup)
            low = a.min_lr / a.lr
            return low + (1.0 - low) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, x)))

        schedule = torch.optim.lr_scheduler.LambdaLR(opt, scale)
        ema = None
        ema_start = int(a.steps * a.ema_start_frac)
        start = time.perf_counter()
        step = total_pos = win_steps = 0
        win_anc = win_diff = win_list = win_aux = 0.0

        with sdata.SdataStream(lib, a.anchor_data, a.anchor_batch, weights=a.anchor_weights,
                               mirror_prob_pct=50, seed=a.seed, threads=2, ring=3) as anc_stream, \
                sdata.MpvStream(lib, a.mpv_data, a.mpv_group_batch, weights=a.mpv_weights,
                                mirror_prob_pct=50, seed=a.seed + 99, threads=2, ring=3) as mpv_stream:
            anc_iter = iter(anc_stream)
            mpv_iter = iter(mpv_stream)
            print(f'[contrastive_qat] anchor_records={anc_stream.total_records:,} mpv_groups={mpv_stream.total_groups:,}',
                  flush=True)

            while step < a.steps:
                ab = next(anc_iter)
                mb = next(mpv_iter)

                net.prepare(True)
                opt.zero_grad(set_to_none=True)

                asi, aso, ani, ano, abuck, ascore, awdl = (
                    torch.from_numpy(x).to(device, non_blocking=True) for x in ab[:7]
                )
                loss_anc = a.anchor_weight * anchor_loss_fn(
                    net(asi, aso, ani, ano, abuck), ascore, awdl, 0.0, a.cp_weight)
                loss_anc.backward()
                if step == 0:
                    anc_ft_gn = float(net.ft_int.grad.norm())
                    anc_fc_gn = float(sum(
                        p.grad.norm().pow(2) for n, p in net.named_parameters()
                        if n.startswith('fc') and p.grad is not None
                    ).sqrt())

                detach_aux = step < a.aux_freeze_steps
                loss_mpv, mstats = mpv_contrastive_loss_fn(
                    net, mb, device,
                    diff_weight=a.diff_weight,
                    list_weight=a.list_weight,
                    root_cal_weight=a.root_cal_weight,
                    policy_weight=a.policy_weight,
                    surprise_alpha=a.surprise_alpha,
                    mpv_gate_cp=a.mpv_gate_cp,
                    detach_aux=detach_aux,
                    cp_weight=a.cp_weight,
                )
                loss_mpv.backward()
                if step == 0:
                    tot_ft_gn = float(net.ft_int.grad.norm())
                    tot_fc_gn = float(sum(
                        p.grad.norm().pow(2) for n, p in net.named_parameters()
                        if n.startswith('fc') and p.grad is not None
                    ).sqrt())
                    print(f'[contrastive_qat] step 1 grad_norms: anc_ft={anc_ft_gn:.6f} tot_ft={tot_ft_gn:.6f} '
                          f'anc_fc={anc_fc_gn:.6f} tot_fc={tot_fc_gn:.6f}', flush=True)

                net.take_grad()
                opt.step()
                schedule.step()

                step += 1
                win_steps += 1
                total_pos += len(ab[4]) + len(mb['buckets'])
                win_anc += float(loss_anc.detach())
                win_diff += mstats['diff']
                win_list += mstats['list']
                win_aux += mstats['aux']

                if step % 4 == 0:
                    net.clamp_()
                if a.ema > 0.0 and step >= ema_start and step % 2 == 0:
                    with torch.no_grad():
                        if ema is None:
                            ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
                        else:
                            decay2 = 1.0 - (a.ema ** 2)
                            for k, v in net.state_dict().items():
                                if v.is_floating_point():
                                    ema[k].lerp_(v, decay2)

                if step % a.report == 0 or step == a.steps:
                    sec = time.perf_counter() - start
                    denom = max(1, win_steps)
                    line = (f'[contrastive_qat] step {step}/{a.steps} '
                            f'anc={win_anc/denom:.5f} diff={win_diff/denom:.5f} '
                            f'list={win_list/denom:.5f} aux={win_aux/denom:.4f} '
                            f'lr={opt.param_groups[0]["lr"]:.2e} '
                            f'{total_pos / max(1e-6, sec):,.0f} pos/s {sec:.0f}s')
                    win_steps = 0
                    win_anc = win_diff = win_list = win_aux = 0.0
                    if step % (a.report * a.val_every) == 0 or step == a.steps:
                        mv = evaluate_mpv(net, mpv_val_reader, device)
                        line += (f' | mpv top1={mv["top1_acc"]:.2f}% mid_top1={mv["mid_top1_acc"]:.2f}% '
                                 f'pair20={mv["pair20_acc"]:.2f}% mid_reg={mv["mid_regret_cp"]:.1f}cp')
                        for name, reader in vals:
                            rmse, _ = evaluate_sdata(net, reader, device)
                            line += f' | {name} rmse={rmse:.5f}'
                    print(line, flush=True)

        base_state = ema if ema is not None else {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(base_state)
        net.fold_()
        net.clamp_()
        fine_folded = {k: v.detach().clone() for k, v in net.state_dict().items()}
        torch.save({k: v.cpu() for k, v in fine_folded.items()}, a.output + '.pt')

        out_base = Path(a.output)
        stem = out_base.with_suffix('')
        results_summary = {'baseline_F5': baseline_metrics, 'exports': {}}

        for alpha in a.wiseft_alphas:
            blended = blend_folded_states(init_folded_state, fine_folded, alpha)
            net.load_state_dict(blended)
            net.clamp_()
            mv = evaluate_mpv(net, mpv_val_reader, device)
            smetrics = {}
            for name, reader in vals:
                rmse, bce = evaluate_sdata(net, reader, device)
                smetrics[name] = {'rmse': round(rmse, 5), 'bce': round(bce, 6)}
            tag = 'full' if abs(alpha - 1.0) < 1e-6 else f'w{int(round(alpha * 100)):02d}'
            out_nnue = out_base if tag == 'full' else Path(f'{stem}_{tag}.nnue')
            network, clipped_ft, clipped_fc = net.network()
            info = fmt.write(out_nnue, network)
            results_summary['exports'][tag] = {
                'alpha': alpha,
                'path': str(out_nnue),
                'bytes': info['bytes'],
                'crc32': info['crc32'],
                'clipped_ft': clipped_ft,
                'clipped_fc': clipped_fc,
                'mpv_val': mv,
                'sdata_val': smetrics,
            }
            print(f'[contrastive_qat] exported {tag} (alpha={alpha:.2f}) -> {out_nnue.name} '
                  f'clipped={clipped_ft}/{clipped_fc} mpv={mv} sdata={smetrics}', flush=True)

        summary_path = Path(f'{stem}_summary.json')
        summary_path.write_text(json.dumps(results_summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    finally:
        mpv_val_reader.close()
        for _, reader in vals:
            reader.close()


if __name__ == '__main__':
    main()

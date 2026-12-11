"""PyTorch model for Shidare NNUE v3/v4 training (SHIDNN01 v3/v4).

HalfKA_hm (104,098 features = 46 horizontally-mirrored king buckets x 2,263 features)
plus virtual factorizers folded exactly into SHIDNN01 weights on export.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import format as nnue_fmt
from .format import BUCKETS, FEATURES, FEATURES_PER_KING, KING_BUCKETS, L3

KREL_FEATURES = 27 * 17 * 17  # 7,803 (dr in -8..+8, dc in -8..+8)
KING_ZONES = 6  # 3 rank zones (enemy/mid/own) x 2 mirrored file zones (center/edge)
KZONE_FEATURES = KING_ZONES * FEATURES_PER_KING  # 13,578

# Quantization ceilings derived directly from SHIDNN01 engine integer limits.
FT_CLIP = 127.0 / nnue_fmt.FT_SCALE
FT_WEIGHT_MAX = nnue_fmt.FT_WEIGHT_LIMIT / nnue_fmt.FT_SCALE
FT_BIAS_MAX = nnue_fmt.FT_BIAS_LIMIT / nnue_fmt.FT_SCALE
PSQT_MAX = nnue_fmt.PSQT_LIMIT / (nnue_fmt.EVAL_SCALE * nnue_fmt.PSQT_SCALE)
FC_WEIGHT_MAX = nnue_fmt.FC_WEIGHT_LIMIT / nnue_fmt.WEIGHT_SCALE
FC3_WEIGHT_MAX = nnue_fmt.FC3_WEIGHT_LIMIT / (nnue_fmt.EVAL_SCALE * nnue_fmt.WEIGHT_SCALE)

# Leave a small rounding margin below the integer ceiling when summing folded virtual tables.
_FT_BUDGET = FT_WEIGHT_MAX * 0.985
_FT_BIAS_CLAMP = FT_BIAS_MAX * 0.97
_PSQT_BUDGET = PSQT_MAX * 0.90


def build_factorizer_maps() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact static index maps from HalfKA_hm feature f (0..104097) to virtual factorizers."""
    base_map = np.empty(FEATURES, dtype=np.int64)
    krel_map = np.full(FEATURES, KREL_FEATURES, dtype=np.int64)    # padding_idx = KREL_FEATURES
    king_map = np.full(FEATURES, KING_BUCKETS, dtype=np.int64)     # padding_idx = KING_BUCKETS
    kzone_map = np.full(FEATURES, KZONE_FEATURES, dtype=np.int64)  # padding_idx = KZONE_FEATURES
    for kb in range(KING_BUCKETS):
        f0 = kb * FEATURES_PER_KING
        base_map[f0 : f0 + FEATURES_PER_KING] = np.arange(FEATURES_PER_KING, dtype=np.int64)
        king_map[f0 + 26 * 81 : f0 + 27 * 81] = kb
        if kb < KING_BUCKETS - 1:
            kr = kb // 5
            kc = (kb % 5) + 4
            kzone = (kr // 3) * 2 + (0 if kc <= 5 else 1)
            kzone_map[f0 : f0 + FEATURES_PER_KING] = (
                kzone * FEATURES_PER_KING + np.arange(FEATURES_PER_KING, dtype=np.int64)
            )
            for plane in range(27):
                p0 = f0 + plane * 81
                for psq in range(81):
                    pr = psq // 9
                    pc = psq % 9
                    dr = (pr - kr) + 8
                    dc = (pc - kc) + 8
                    krel_map[p0 + psq] = plane * 289 + dr * 17 + dc
    return base_map, krel_map, king_map, kzone_map


class ShidareNnueV3(nn.Module):
    def __init__(
        self,
        l1_half: int = 256,
        use_factorizer: bool = True,
        l1_dropout: float = 0.0,
        use_kzone: bool = True,
        l2: int = nnue_fmt.L2,
        activation: str = 'pairwise',
    ):
        super().__init__()
        if not (nnue_fmt.L1_MIN <= l1_half <= nnue_fmt.L1_MAX and l1_half % nnue_fmt.L1_STEP == 0):
            raise ValueError(f'Unsupported l1_half={l1_half}')
        if l2 not in nnue_fmt.L2_SIZES:
            raise ValueError(f'Unsupported l2={l2}')
        if activation not in nnue_fmt.ACTIVATIONS:
            raise ValueError(f'Unsupported activation={activation}')
        self.l1_half = l1_half
        self.l2 = l2
        self.activation = activation
        self.fc1_in = nnue_fmt.fc1_inputs(l1_half, activation)
        self.use_factorizer = use_factorizer
        self.use_kzone = use_kzone and use_factorizer
        self.l1_dropout = l1_dropout
        joint_dim = l1_half + 1 + BUCKETS  # [FT (l1) | PSQT_shared (1) | PSQT_delta (8)]

        self.ft_spec = nn.EmbeddingBag(FEATURES, l1_half + BUCKETS, mode='sum')
        if use_factorizer:
            base_m, krel_m, king_m, kzone_m = build_factorizer_maps()
            self.register_buffer('base_map', torch.from_numpy(base_m))
            self.register_buffer('krel_map', torch.from_numpy(krel_m))
            self.register_buffer('king_map', torch.from_numpy(king_m))
            self.register_buffer('kzone_map', torch.from_numpy(kzone_m))
            self.ft_base = nn.EmbeddingBag(FEATURES_PER_KING, joint_dim, mode='sum')
            self.ft_krel = nn.EmbeddingBag(KREL_FEATURES + 1, joint_dim, mode='sum', padding_idx=KREL_FEATURES)
            self.ft_king = nn.EmbeddingBag(KING_BUCKETS + 1, joint_dim, mode='sum', padding_idx=KING_BUCKETS)
            self.ft_kzone = (
                nn.EmbeddingBag(KZONE_FEATURES + 1, joint_dim, mode='sum', padding_idx=KZONE_FEATURES)
                if self.use_kzone
                else None
            )
        else:
            self.ft_base = None
            self.ft_krel = None
            self.ft_king = None
            self.ft_kzone = None
        self.ft_bias = nn.Parameter(torch.zeros(l1_half))

        self.fc1_w_shared = nn.Parameter(torch.empty(l2, self.fc1_in))
        self.fc1_b_shared = nn.Parameter(torch.zeros(l2))
        self.fc2_w_shared = nn.Parameter(torch.empty(L3, l2))
        self.fc2_b_shared = nn.Parameter(torch.zeros(L3))
        self.fc3_w_shared = nn.Parameter(torch.empty(L3))
        self.fc3_b_shared = nn.Parameter(torch.zeros(1))

        self.fc1_w_delta = nn.Parameter(torch.zeros(BUCKETS, l2, self.fc1_in))
        self.fc1_b_delta = nn.Parameter(torch.zeros(BUCKETS, l2))
        self.fc2_w_delta = nn.Parameter(torch.zeros(BUCKETS, L3, l2))
        self.fc2_b_delta = nn.Parameter(torch.zeros(BUCKETS, L3))
        self.fc3_w_delta = nn.Parameter(torch.zeros(BUCKETS, L3))
        self.fc3_b_delta = nn.Parameter(torch.zeros(BUCKETS))

        self._init_weights()

    def architecture_metadata(self) -> dict:
        return {
            'l1_half': self.l1_half,
            'l2': self.l2,
            'activation': self.activation,
            'use_factorizer': self.use_factorizer,
            'use_kzone': self.use_kzone,
        }

    def factorizer_parameters(self) -> list:
        if self.ft_base is None:
            return []
        params = [self.ft_base.weight, self.ft_krel.weight, self.ft_king.weight]
        if self.ft_kzone is not None:
            params.append(self.ft_kzone.weight)
        return params

    def shared_mlp_parameters(self) -> list:
        return [self.fc1_w_shared, self.fc1_b_shared, self.fc2_w_shared, self.fc2_b_shared,
                self.fc3_w_shared, self.fc3_b_shared]

    def delta_mlp_parameters(self) -> list:
        return [self.fc1_w_delta, self.fc1_b_delta, self.fc2_w_delta, self.fc2_b_delta,
                self.fc3_w_delta, self.fc3_b_delta]

    def _init_weights(self):
        with torch.no_grad():
            if self.ft_base is not None:
                nn.init.normal_(self.ft_base.weight[:, : self.l1_half], mean=0.0, std=0.04)
                self.ft_base.weight[:, self.l1_half :].zero_()
                nn.init.normal_(self.ft_krel.weight[:KREL_FEATURES, : self.l1_half], mean=0.0, std=0.03)
                self.ft_krel.weight[:KREL_FEATURES, self.l1_half :].zero_()
                self.ft_krel.weight[KREL_FEATURES].zero_()
                self.ft_king.weight.zero_()
                if self.ft_kzone is not None:
                    self.ft_kzone.weight.zero_()
                self.ft_spec.weight.zero_()
            else:
                nn.init.normal_(self.ft_spec.weight[:, : self.l1_half], mean=0.0, std=0.05)
                self.ft_spec.weight[:, self.l1_half :].zero_()
            self.ft_bias.fill_(0.1)

            nn.init.kaiming_uniform_(self.fc1_w_shared, a=math.sqrt(5))
            self.fc1_w_shared.mul_(0.5)
            nn.init.kaiming_uniform_(self.fc2_w_shared, a=math.sqrt(5))
            self.fc2_w_shared.mul_(0.5)
            nn.init.uniform_(self.fc3_w_shared, -0.05, 0.05)
            self.fc1_b_shared.zero_()
            self.fc2_b_shared.zero_()
            self.fc3_b_shared.zero_()

    def effective_heads(self, use_bucket_deltas: bool = True):
        if use_bucket_deltas:
            fc1_w = self.fc1_w_shared.unsqueeze(0) + self.fc1_w_delta
            fc1_b = self.fc1_b_shared.unsqueeze(0) + self.fc1_b_delta
            fc2_w = self.fc2_w_shared.unsqueeze(0) + self.fc2_w_delta
            fc2_b = self.fc2_b_shared.unsqueeze(0) + self.fc2_b_delta
            fc3_w = self.fc3_w_shared.unsqueeze(0) + self.fc3_w_delta
            fc3_b = self.fc3_b_shared + self.fc3_b_delta
        else:
            fc1_w = self.fc1_w_shared.unsqueeze(0).expand(BUCKETS, -1, -1)
            fc1_b = self.fc1_b_shared.unsqueeze(0).expand(BUCKETS, -1)
            fc2_w = self.fc2_w_shared.unsqueeze(0).expand(BUCKETS, -1, -1)
            fc2_b = self.fc2_b_shared.unsqueeze(0).expand(BUCKETS, -1)
            fc3_w = self.fc3_w_shared.unsqueeze(0).expand(BUCKETS, -1)
            fc3_b = self.fc3_b_shared.expand(BUCKETS)
        return fc1_w, fc1_b, fc2_w, fc2_b, fc3_w, fc3_b

    def clamp_weights_(self):
        """Quantization-aware weight clamping derived from SHIDNN01 integer limits."""
        with torch.no_grad():
            if self.ft_base is not None:
                # Partition _FT_BUDGET (<= FT_WEIGHT_LIMIT / FT_SCALE) across folded virtual tables.
                ft_base_lim = _FT_BUDGET * 0.27
                ft_krel_lim = _FT_BUDGET * 0.27
                ft_kzone_lim = _FT_BUDGET * 0.20 if self.ft_kzone is not None else 0.0
                ft_king_lim = _FT_BUDGET * 0.085
                ft_spec_lim = _FT_BUDGET - (ft_base_lim + ft_krel_lim + ft_kzone_lim + ft_king_lim)

                self.ft_base.weight[:, : self.l1_half].clamp_(-ft_base_lim, ft_base_lim)
                self.ft_krel.weight[:KREL_FEATURES, : self.l1_half].clamp_(-ft_krel_lim, ft_krel_lim)
                self.ft_krel.weight[KREL_FEATURES].zero_()
                if self.ft_kzone is not None:
                    self.ft_kzone.weight[:KZONE_FEATURES, : self.l1_half].clamp_(-ft_kzone_lim, ft_kzone_lim)
                    self.ft_kzone.weight[KZONE_FEATURES].zero_()
                self.ft_king.weight[:KING_BUCKETS, : self.l1_half].clamp_(-ft_king_lim, ft_king_lim)
                self.ft_king.weight[KING_BUCKETS].zero_()
                self.ft_spec.weight[:, : self.l1_half].clamp_(-ft_spec_lim, ft_spec_lim)

                # Partition _PSQT_BUDGET across shared+delta virtual PSQT tables.
                self.ft_base.weight[:, self.l1_half :].clamp_(-_PSQT_BUDGET * 0.30, _PSQT_BUDGET * 0.30)
                self.ft_krel.weight[:KREL_FEATURES, self.l1_half :].clamp_(-_PSQT_BUDGET * 0.22, _PSQT_BUDGET * 0.22)
                if self.ft_kzone is not None:
                    self.ft_kzone.weight[:KZONE_FEATURES, self.l1_half :].clamp_(
                        -_PSQT_BUDGET * 0.18, _PSQT_BUDGET * 0.18)
                self.ft_king.weight[:KING_BUCKETS, self.l1_half :].clamp_(-_PSQT_BUDGET * 0.15, _PSQT_BUDGET * 0.15)
                self.ft_spec.weight[:, self.l1_half :].clamp_(-_PSQT_BUDGET * 0.22, _PSQT_BUDGET * 0.22)
            else:
                self.ft_spec.weight[:, : self.l1_half].clamp_(-_FT_BUDGET, _FT_BUDGET)
                self.ft_spec.weight[:, self.l1_half :].clamp_(-_PSQT_BUDGET, _PSQT_BUDGET)
            self.ft_bias.clamp_(-_FT_BIAS_CLAMP, _FT_BIAS_CLAMP)

            self.fc1_w_shared.clamp_(-FC_WEIGHT_MAX * 0.75, FC_WEIGHT_MAX * 0.75)
            self.fc1_w_delta.clamp_(-FC_WEIGHT_MAX * 0.25, FC_WEIGHT_MAX * 0.25)
            self.fc2_w_shared.clamp_(-FC_WEIGHT_MAX * 0.75, FC_WEIGHT_MAX * 0.75)
            self.fc2_w_delta.clamp_(-FC_WEIGHT_MAX * 0.25, FC_WEIGHT_MAX * 0.25)
            self.fc3_w_shared.clamp_(-FC3_WEIGHT_MAX * 0.75, FC3_WEIGHT_MAX * 0.75)
            self.fc3_w_delta.clamp_(-FC3_WEIGHT_MAX * 0.25, FC3_WEIGHT_MAX * 0.25)

    def _lookup_perspective(
        self, idx: torch.Tensor, off: torch.Tensor, use_spec: bool, use_bucket_deltas: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ft_base is not None:
            idx64 = idx.long()
            raw = (
                self.ft_base(self.base_map[idx64], off)
                + self.ft_krel(self.krel_map[idx64], off)
                + self.ft_king(self.king_map[idx64], off)
            )
            if self.ft_kzone is not None:
                raw = raw + self.ft_kzone(self.kzone_map[idx64], off)
            ft = raw[:, : self.l1_half] + self.ft_bias
            psqt = raw[:, self.l1_half : self.l1_half + 1].expand(-1, BUCKETS)
            if use_bucket_deltas:
                psqt = psqt + raw[:, self.l1_half + 1 :]
            if use_spec:
                spec = self.ft_spec(idx, off)
                ft = ft + spec[:, : self.l1_half]
                psqt = psqt + spec[:, self.l1_half :]
            return ft, psqt
        spec = self.ft_spec(idx, off)
        return spec[:, : self.l1_half] + self.ft_bias, spec[:, self.l1_half :]

    def forward(
        self,
        stm_idx: torch.Tensor,
        stm_off: torch.Tensor,
        nstm_idx: torch.Tensor,
        nstm_off: torch.Tensor,
        buckets: torch.Tensor,
        use_spec: bool = True,
        use_bucket_deltas: bool = True,
    ):
        bsz = buckets.shape[0]
        half = self.l1_half // 2

        stm_ft, stm_psqt = self._lookup_perspective(stm_idx, stm_off, use_spec, use_bucket_deltas)
        nstm_ft, nstm_psqt = self._lookup_perspective(nstm_idx, nstm_off, use_spec, use_bucket_deltas)

        if self.activation == 'screlu':
            s_c = torch.clamp(stm_ft, 0.0, FT_CLIP)
            n_c = torch.clamp(nstm_ft, 0.0, FT_CLIP)
            s_act, n_act = s_c * s_c, n_c * n_c
        else:
            s_a = torch.clamp(stm_ft[:, :half], 0.0, FT_CLIP)
            s_b = torch.clamp(stm_ft[:, half:], 0.0, FT_CLIP)
            n_a = torch.clamp(nstm_ft[:, :half], 0.0, FT_CLIP)
            n_b = torch.clamp(nstm_ft[:, half:], 0.0, FT_CLIP)
            s_act, n_act = s_a * s_b, n_a * n_b
        l1 = torch.cat([s_act, n_act], dim=1)
        if self.l1_dropout > 0.0 and self.training:
            l1 = F.dropout(l1, p=self.l1_dropout, training=True)

        row_idx = torch.arange(bsz, device=buckets.device)
        if not use_bucket_deltas:
            h1 = torch.clamp(F.linear(l1, self.fc1_w_shared, self.fc1_b_shared), 0.0, FT_CLIP)
            h2 = torch.clamp(F.linear(h1, self.fc2_w_shared, self.fc2_b_shared), 0.0, FT_CLIP)
            nn_out = F.linear(h2, self.fc3_w_shared.unsqueeze(0), self.fc3_b_shared).squeeze(-1)
            psqt_out = (stm_psqt - nstm_psqt)[:, 0]
            return psqt_out + nn_out

        fc1_w, fc1_b, fc2_w, fc2_b, fc3_w, fc3_b = self.effective_heads(True)
        fc1_w_flat = fc1_w.reshape(BUCKETS * self.l2, self.fc1_in)
        fc1_b_flat = fc1_b.reshape(-1)
        fc2_w_flat = fc2_w.reshape(BUCKETS * L3, self.l2)
        fc2_b_flat = fc2_b.reshape(-1)

        fc1_all = F.linear(l1, fc1_w_flat, fc1_b_flat)
        h1 = torch.clamp(fc1_all.view(bsz, BUCKETS, self.l2)[row_idx, buckets], 0.0, FT_CLIP)

        fc2_all = F.linear(h1, fc2_w_flat, fc2_b_flat)
        h2 = torch.clamp(fc2_all.view(bsz, BUCKETS, L3)[row_idx, buckets], 0.0, FT_CLIP)

        nn_out = (h2 * fc3_w[buckets]).sum(dim=1) + fc3_b[buckets]
        psqt_out = (stm_psqt - nstm_psqt)[row_idx, buckets]
        return psqt_out + nn_out

    def folded_weights(self, use_spec: bool = True, use_bucket_deltas: bool = True) -> dict:
        """Fold the virtual factorizers and shared heads into float64 SHIDNN01 weights."""
        l1 = self.l1_half

        def array(tensor):
            return tensor.detach().cpu().numpy().astype(np.float64)

        def collapse_joint(arr: np.ndarray) -> np.ndarray:
            psqt_delta = arr[:, l1 + 1 :] if use_bucket_deltas else np.zeros((arr.shape[0], BUCKETS))
            return np.concatenate([arr[:, :l1], arr[:, l1 : l1 + 1] + psqt_delta], axis=1)

        with torch.no_grad():
            folded = array(self.ft_spec.weight).copy() if use_spec else np.zeros((FEATURES, l1 + BUCKETS))
            if self.ft_base is not None:
                wb = collapse_joint(array(self.ft_base.weight))
                wk = collapse_joint(array(self.ft_krel.weight))
                wk[KREL_FEATURES] = 0.0
                wking = collapse_joint(array(self.ft_king.weight))
                wking[KING_BUCKETS] = 0.0
                folded += wb[self.base_map.cpu().numpy()] + wk[self.krel_map.cpu().numpy()] + \
                    wking[self.king_map.cpu().numpy()]
                if self.ft_kzone is not None:
                    wkz = collapse_joint(array(self.ft_kzone.weight))
                    wkz[KZONE_FEATURES] = 0.0
                    folded += wkz[self.kzone_map.cpu().numpy()]
            heads = [array(t) for t in self.effective_heads(use_bucket_deltas)]
        return dict(ft_bias=array(self.ft_bias), ft_weights=folded[:, :l1], psqt=folded[:, l1:],
                    **dict(zip(('fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'fc3_w', 'fc3_b'), heads)))


def export(model: ShidareNnueV3, output_path, use_spec: bool = True, use_bucket_deltas: bool = True) -> dict:
    """Write the folded, quantized SHIDNN01 v3/v4 file; returns {bytes, crc32, clipped_ft, clipped_fc}."""
    network, clipped_ft, clipped_fc = nnue_fmt.quantize(model.folded_weights(use_spec, use_bucket_deltas),
                                                        model.activation)
    return dict(nnue_fmt.write(Path(output_path), network), clipped_ft=clipped_ft, clipped_fc=clipped_fc)

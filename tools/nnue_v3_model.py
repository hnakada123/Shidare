"""PyTorch model for Shidare NNUE v3/v4 training (tools/train_nnue_gpu.py).

HalfKA_hm (104,098 features = 46 horizontally-mirrored king buckets x 2,263 features)
plus virtual factorizers that are folded into the exact SHIDNN01 weights on export:
  FT_base (2,263): universal (piece, square) and (hand, slot)
  FT_krel (7,803): king-relative (piece_plane, pr - kr, pc - kc)
  FT_kzone (6 x 2,263): 3 rank zones x 2 mirrored file zones of the own king
  FT_king (46): own king square bias folded into the enemy-king plane
  FT_spec (104,098): full king-bucket-specific HalfKA_hm weights
-> FT(104,098 -> l1_half) + Pairwise ClippedReLU (v3) or SCReLU (v4)
-> FC1(-> l2) -> CReLU -> FC2(l2 -> 32) -> CReLU -> FC3(32 -> 1) x 8 phase buckets
+ direct PSQT(104,098 -> 8 phase buckets); the MLP is a shared trunk plus per-bucket deltas.
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shidare_tools import nnue_v3
from shidare_tools.nnue_v3 import BUCKETS, FEATURES, FEATURES_PER_KING, KING_BUCKETS, L3

KREL_FEATURES = 27 * 17 * 17  # 7,803 (dr in -8..+8, dc in -8..+8)
KING_ZONES = 6  # 3 rank zones (enemy/mid/own) x 2 mirrored file zones (center/edge)
KZONE_FEATURES = KING_ZONES * FEATURES_PER_KING  # 13,578
FT_CLIP = 127.0 / nnue_v3.FT_SCALE  # float activation ceiling matching the int8 FT output
FC_WEIGHT_MAX = nnue_v3.FC_WEIGHT_LIMIT / nnue_v3.WEIGHT_SCALE
FC3_WEIGHT_MAX = nnue_v3.FC3_WEIGHT_LIMIT / (nnue_v3.EVAL_SCALE * nnue_v3.WEIGHT_SCALE)


def build_factorizer_maps() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact static index maps from HalfKA_hm feature f (0..104097) to virtual factorizers."""
    base_map = np.empty(FEATURES, dtype=np.int64)
    krel_map = np.full(FEATURES, KREL_FEATURES, dtype=np.int64)    # padding_idx = KREL_FEATURES
    king_map = np.full(FEATURES, KING_BUCKETS, dtype=np.int64)     # padding_idx = KING_BUCKETS
    kzone_map = np.full(FEATURES, KZONE_FEATURES, dtype=np.int64)  # padding_idx = KZONE_FEATURES
    for kb in range(KING_BUCKETS):
        f0 = kb * FEATURES_PER_KING
        base_map[f0 : f0 + FEATURES_PER_KING] = np.arange(FEATURES_PER_KING, dtype=np.int64)
        # Fold own-king bias onto the enemy-king plane (plane 26, exactly 1 per legal position).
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
        l2: int = nnue_v3.L2,
        activation: str = "pairwise",
        rg_head: bool = False,
        pinn_head: bool = False,
        midgraph_head: bool = False,
    ):
        super().__init__()
        if not (nnue_v3.L1_MIN <= l1_half <= nnue_v3.L1_MAX and l1_half % nnue_v3.L1_STEP == 0):
            raise ValueError(f"Unsupported l1_half={l1_half}")
        if l2 not in nnue_v3.L2_SIZES:
            raise ValueError(f"Unsupported l2={l2}")
        if activation not in nnue_v3.ACTIVATIONS:
            raise ValueError(f"Unsupported activation={activation}")
        self.l1_half = l1_half
        self.l2 = l2
        self.activation = activation
        self.rg_head = rg_head
        self.pinn_head = pinn_head
        self.midgraph_head = midgraph_head
        self.fc1_in = nnue_v3.fc1_inputs(l1_half, activation)
        self.use_factorizer = use_factorizer
        self.use_kzone = use_kzone and use_factorizer
        self.l1_dropout = l1_dropout
        joint_dim = l1_half + 1 + BUCKETS  # [FT (l1) | PSQT_shared (1) | PSQT_delta (8)]

        self.ft_spec = nn.EmbeddingBag(FEATURES, l1_half + BUCKETS, mode="sum")
        if use_factorizer:
            base_m, krel_m, king_m, kzone_m = build_factorizer_maps()
            self.register_buffer("base_map", torch.from_numpy(base_m))
            self.register_buffer("krel_map", torch.from_numpy(krel_m))
            self.register_buffer("king_map", torch.from_numpy(king_m))
            self.register_buffer("kzone_map", torch.from_numpy(kzone_m))
            self.ft_base = nn.EmbeddingBag(FEATURES_PER_KING, joint_dim, mode="sum")
            self.ft_krel = nn.EmbeddingBag(KREL_FEATURES + 1, joint_dim, mode="sum", padding_idx=KREL_FEATURES)
            self.ft_king = nn.EmbeddingBag(KING_BUCKETS + 1, joint_dim, mode="sum", padding_idx=KING_BUCKETS)
            self.ft_kzone = (
                nn.EmbeddingBag(KZONE_FEATURES + 1, joint_dim, mode="sum", padding_idx=KZONE_FEATURES)
                if self.use_kzone
                else None
            )
        else:
            self.ft_base = None
            self.ft_krel = None
            self.ft_king = None
            self.ft_kzone = None
        self.ft_bias = nn.Parameter(torch.zeros(l1_half))

        # Shared MLP trunk across all 8 phase buckets + per-bucket residual deltas.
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
        if self.rg_head:
            self.rg_w_shared = nn.Parameter(torch.zeros(L3))
            self.rg_b_shared = nn.Parameter(torch.zeros(1))
            self.rg_w_delta = nn.Parameter(torch.zeros(BUCKETS, L3))
            self.rg_b_delta = nn.Parameter(torch.zeros(BUCKETS))
        else:
            self.rg_w_shared = self.rg_b_shared = self.rg_w_delta = self.rg_b_delta = None
        if self.pinn_head:
            # 浸透理論（有効コンダクタンス）PINN 補助ヘッド: 学習時のみ使用し、推論時は切り離す（コスト0）。
            self.pinn_linear = nn.Linear(L3, 2)
        else:
            self.pinn_linear = None
        if self.midgraph_head:
            # ネットワーク科学・中盤戦線グラフ不変量（4次元）補助ヘッド: 学習時のみ使用し推論コスト0。
            self.midgraph_linear = nn.Linear(L3, 4)
        else:
            self.midgraph_linear = None

        self._init_weights()

    def factorizer_parameters(self) -> list:
        if self.ft_base is None:
            return []
        params = [self.ft_base.weight, self.ft_krel.weight, self.ft_king.weight]
        if self.ft_kzone is not None:
            params.append(self.ft_kzone.weight)
        return params

    def shared_mlp_parameters(self) -> list:
        params = [self.fc1_w_shared, self.fc1_b_shared, self.fc2_w_shared, self.fc2_b_shared,
                  self.fc3_w_shared, self.fc3_b_shared]
        if self.rg_head:
            params += [self.rg_w_shared, self.rg_b_shared]
        if self.pinn_head:
            params += list(self.pinn_linear.parameters())
        if self.midgraph_head:
            params += list(self.midgraph_linear.parameters())
        return params

    def delta_mlp_parameters(self) -> list:
        params = [self.fc1_w_delta, self.fc1_b_delta, self.fc2_w_delta, self.fc2_b_delta,
                  self.fc3_w_delta, self.fc3_b_delta]
        if self.rg_head:
            params += [self.rg_w_delta, self.rg_b_delta]
        return params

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
        """Quantization-aware weight clamping matching the SHIDNN01 v3 integer limits."""
        with torch.no_grad():
            if self.ft_base is not None:
                # Max folded FT sum: 1.6 + 1.6 + 1.2 + 0.5 + 1.0 = 5.9 -> *128 = 755 <= 767.
                self.ft_base.weight[:, : self.l1_half].clamp_(-1.6, 1.6)
                self.ft_krel.weight[:KREL_FEATURES, : self.l1_half].clamp_(-1.6, 1.6)
                self.ft_krel.weight[KREL_FEATURES].zero_()
                if self.ft_kzone is not None:
                    self.ft_kzone.weight[:KZONE_FEATURES, : self.l1_half].clamp_(-1.2, 1.2)
                    self.ft_kzone.weight[KZONE_FEATURES].zero_()
                self.ft_king.weight[:KING_BUCKETS, : self.l1_half].clamp_(-0.5, 0.5)
                self.ft_king.weight[KING_BUCKETS].zero_()
                spec_ft_lim = 1.0 if self.ft_kzone is not None else 2.0
                self.ft_spec.weight[:, : self.l1_half].clamp_(-spec_ft_lim, spec_ft_lim)

                self.ft_base.weight[:, self.l1_half :].clamp_(-8.0, 8.0)
                self.ft_krel.weight[:KREL_FEATURES, self.l1_half :].clamp_(-6.0, 6.0)
                if self.ft_kzone is not None:
                    self.ft_kzone.weight[:KZONE_FEATURES, self.l1_half :].clamp_(-5.0, 5.0)
                self.ft_king.weight[:KING_BUCKETS, self.l1_half :].clamp_(-4.0, 4.0)
                self.ft_spec.weight[:, self.l1_half :].clamp_(-6.0, 6.0)
            else:
                self.ft_spec.weight[:, : self.l1_half].clamp_(-5.9, 5.9)
                self.ft_spec.weight[:, self.l1_half :].clamp_(-24.0, 24.0)
            self.ft_bias.clamp_(-15.5, 15.5)

            self.fc1_w_shared.clamp_(-FC_WEIGHT_MAX * 0.75, FC_WEIGHT_MAX * 0.75)
            self.fc1_w_delta.clamp_(-FC_WEIGHT_MAX * 0.25, FC_WEIGHT_MAX * 0.25)
            self.fc2_w_shared.clamp_(-FC_WEIGHT_MAX * 0.75, FC_WEIGHT_MAX * 0.75)
            self.fc2_w_delta.clamp_(-FC_WEIGHT_MAX * 0.25, FC_WEIGHT_MAX * 0.25)
            self.fc3_w_shared.clamp_(-FC3_WEIGHT_MAX * 0.75, FC3_WEIGHT_MAX * 0.75)
            self.fc3_w_delta.clamp_(-FC3_WEIGHT_MAX * 0.25, FC3_WEIGHT_MAX * 0.25)
            if self.rg_head:
                self.rg_w_shared.clamp_(-FC3_WEIGHT_MAX * 0.75, FC3_WEIGHT_MAX * 0.75)
                self.rg_w_delta.clamp_(-FC3_WEIGHT_MAX * 0.25, FC3_WEIGHT_MAX * 0.25)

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
        return_aux: bool = False,
        return_opp: bool = False,
    ):
        bsz = buckets.shape[0]
        half = self.l1_half // 2

        stm_ft, stm_psqt = self._lookup_perspective(stm_idx, stm_off, use_spec, use_bucket_deltas)
        nstm_ft, nstm_psqt = self._lookup_perspective(nstm_idx, nstm_off, use_spec, use_bucket_deltas)

        if self.activation == "screlu":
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
        main_out = psqt_out + nn_out
        if not return_aux and not return_opp:
            return main_out
        aux = {}
        if return_opp:
            l1_opp = torch.cat([n_act, s_act], dim=1)
            opp_fc1 = F.linear(l1_opp, fc1_w_flat, fc1_b_flat)
            opp_h1 = torch.clamp(opp_fc1.view(bsz, BUCKETS, self.l2)[row_idx, buckets], 0.0, FT_CLIP)
            opp_fc2 = F.linear(opp_h1, fc2_w_flat, fc2_b_flat)
            opp_h2 = torch.clamp(opp_fc2.view(bsz, BUCKETS, L3)[row_idx, buckets], 0.0, FT_CLIP)
            opp_nn = (opp_h2 * fc3_w[buckets]).sum(dim=1) + fc3_b[buckets]
            aux["opp_pred"] = (nstm_psqt - stm_psqt)[row_idx, buckets] + opp_nn
        if self.rg_head:
            rg_w = self.rg_w_shared.unsqueeze(0) + self.rg_w_delta
            rg_b = self.rg_b_shared + self.rg_b_delta
            aux["rg_beta"] = (h2 * rg_w[buckets]).sum(dim=1) + rg_b[buckets]
        if self.pinn_head:
            aux["pinn"] = self.pinn_linear(h2)
        if self.midgraph_head:
            aux["midgraph"] = self.midgraph_linear(h2)
        return main_out, aux

    def folded_weights(self, use_spec: bool = True, use_bucket_deltas: bool = True) -> dict:
        """Fold the virtual factorizers and shared heads into float64 SHIDNN01 weights (nnue_v3.quantize)."""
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
            extra = {}
            if self.rg_head:
                rg_w = (self.rg_w_shared.unsqueeze(0) + self.rg_w_delta) if use_bucket_deltas else self.rg_w_shared.unsqueeze(0).expand(BUCKETS, -1)
                rg_b = (self.rg_b_shared + self.rg_b_delta) if use_bucket_deltas else self.rg_b_shared.expand(BUCKETS)
                extra = dict(rg_w=array(rg_w), rg_b=array(rg_b))
        return dict(ft_bias=array(self.ft_bias), ft_weights=folded[:, :l1], psqt=folded[:, l1:],
                    **dict(zip(('fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'fc3_w', 'fc3_b'), heads)), **extra)


def export(model: ShidareNnueV3, output_path, use_spec: bool = True, use_bucket_deltas: bool = True,
           contact_buckets: bool = False) -> dict:
    """Write the folded, quantized SHIDNN01 v3/v4/v5/v6 file; returns {bytes, crc32, clipped_ft, clipped_fc}."""
    network, clipped_ft, clipped_fc = nnue_v3.quantize(model.folded_weights(use_spec, use_bucket_deltas),
                                                       model.activation, contact_buckets=contact_buckets)
    return dict(nnue_v3.write(Path(output_path), network), clipped_ft=clipped_ft, clipped_fc=clipped_fc)

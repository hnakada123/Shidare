#!/usr/bin/env python3
"""PyTorch GPU trainer for Shidare NNUE v3 (SHIDNN01 version 3).

Architecture:
  HalfKA_hm (104,098 features = 46 horizontally-mirrored king buckets x 2,263 features)
  + Multi-level Virtual Factorizers (100% folded into SHIDNN01 v3 on export, zero C++ cost):
      1) FT_base (2,263): universal (piece, square) and (hand, slot)
      2) FT_krel (7,803): king-relative (piece_plane, pr - kr, pc - kc) for 45x castle/attack efficiency
      3) FT_king (46):    own king square bias folded into the enemy-king plane
      4) FT_spec (104,098): full king-bucket-specific HalfKA_hm weights
  -> FT(104,098 -> l1_half) + Pairwise ClippedReLU -> [stm, nstm] (l1_half)
  -> FC1(l1_half -> 32) -> CReLU -> FC2(32 -> 32) -> CReLU -> FC3(32 -> 1) x 8 phase buckets
  + Direct PSQT(104,098 -> 8 phase buckets) + Shared Phase-Bucket Base Heads (folded on export)

Loss:
  BCEWithLogits(pred_logit, eval_weight * sigmoid(score_cp/600) + (1-eval_weight) * wdl)
  + cp_loss_weight * Huber(pred_logit, score_cp/600, delta=2.0)
"""

import argparse
import ctypes
import json
import math
import os
import queue
import struct
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K_KING_BUCKETS = 46
K_FEATURES_PER_KING = 27 * 81 + 76  # 2,263
K_FEATURES = K_KING_BUCKETS * K_FEATURES_PER_KING  # 104,098
K_KREL_FEATURES = 27 * 17 * 17  # 7,803 (dr in -8..+8, dc in -8..+8)
K_KING_ZONES = 6  # 3 rank zones (enemy/mid/own) x 2 mirrored file zones (center/edge)
K_KZONE_FEATURES = K_KING_ZONES * K_FEATURES_PER_KING  # 13,578
K_L2 = 32
K_L3 = 32
K_BUCKETS = 8
K_FT_SCALE = 128.0
K_WEIGHT_SCALE = 64.0
K_PSQT_SCALE = 128.0
K_EVAL_SCALE = 600.0


def build_factorizer_maps() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact static index maps from HalfKA_hm feature f (0..104097) to virtual factorizers."""
    base_map = np.empty(K_FEATURES, dtype=np.int64)
    krel_map = np.full(K_FEATURES, K_KREL_FEATURES, dtype=np.int64)    # padding_idx = K_KREL_FEATURES
    king_map = np.full(K_FEATURES, K_KING_BUCKETS, dtype=np.int64)     # padding_idx = K_KING_BUCKETS
    kzone_map = np.full(K_FEATURES, K_KZONE_FEATURES, dtype=np.int64)  # padding_idx = K_KZONE_FEATURES
    for kb in range(K_KING_BUCKETS):
        f0 = kb * K_FEATURES_PER_KING
        base_map[f0 : f0 + K_FEATURES_PER_KING] = np.arange(K_FEATURES_PER_KING, dtype=np.int64)
        # Fold own-king bias onto the enemy-king plane (plane 26, exactly 1 per legal position).
        king_map[f0 + 26 * 81 : f0 + 27 * 81] = kb
        if kb < 45:
            kr = kb // 5
            kc = (kb % 5) + 4
            kzone = (kr // 3) * 2 + (0 if kc <= 5 else 1)
            kzone_map[f0 : f0 + K_FEATURES_PER_KING] = (
                kzone * K_FEATURES_PER_KING + np.arange(K_FEATURES_PER_KING, dtype=np.int64)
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


class SdataLib:
    def __init__(self, lib_path: str):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.sdata_open.argtypes = [
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        self.lib.sdata_open.restype = ctypes.c_void_p
        self.lib.sdata_close.argtypes = [ctypes.c_void_p]
        self.lib.sdata_count.argtypes = [ctypes.c_void_p]
        self.lib.sdata_count.restype = ctypes.c_uint64
        self.lib.sdata_reset.argtypes = [ctypes.c_void_p]
        self.lib.sdata_shuffle.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self.lib.sdata_next_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.sdata_next_batch.restype = ctypes.c_int


class SdataBatchIterator:
    """Prefetching C++-backed batch iterator over one or more .sdata files."""

    def __init__(
        self,
        sdata_lib: SdataLib,
        paths: list[str],
        batch_size: int,
        is_val: bool,
        val_percent: int,
        mirror_prob_pct: int,
        seed: int,
    ):
        self.lib = sdata_lib.lib
        c_paths = (ctypes.c_char_p * len(paths))(*[p.encode("utf-8") for p in paths])
        self.handle = self.lib.sdata_open(
            c_paths, len(paths), 1 if is_val else 0, val_percent, seed
        )
        self.count = int(self.lib.sdata_count(self.handle))
        self.batch_size = batch_size
        self.mirror_prob_pct = mirror_prob_pct
        self.max_indices = batch_size * 64

    def close(self):
        if self.handle:
            self.lib.sdata_close(self.handle)
            self.handle = None

    def shuffle(self, seed: int):
        self.lib.sdata_shuffle(self.handle, seed)

    def reset(self):
        self.lib.sdata_reset(self.handle)

    def _read_one_batch(self):
        stm_idx = np.empty(self.max_indices, dtype=np.int32)
        stm_off = np.empty(self.batch_size, dtype=np.int64)
        nstm_idx = np.empty(self.max_indices, dtype=np.int32)
        nstm_off = np.empty(self.batch_size, dtype=np.int64)
        buckets = np.empty(self.batch_size, dtype=np.int64)
        scores = np.empty(self.batch_size, dtype=np.float32)
        wdls = np.empty(self.batch_size, dtype=np.float32)
        out_stm_len = ctypes.c_int32(0)
        out_nstm_len = ctypes.c_int32(0)
        n = self.lib.sdata_next_batch(
            self.handle,
            self.batch_size,
            self.mirror_prob_pct,
            0,
            stm_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            stm_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            nstm_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            nstm_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.max_indices,
            ctypes.byref(out_stm_len),
            ctypes.byref(out_nstm_len),
            buckets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wdls.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if n <= 0:
            return None
        return (
            stm_idx[: out_stm_len.value],
            stm_off[:n],
            nstm_idx[: out_nstm_len.value],
            nstm_off[:n],
            buckets[:n],
            scores[:n],
            wdls[:n],
        )

    def iter_batches(self, prefetch: int = 4):
        q: queue.Queue = queue.Queue(maxsize=prefetch)
        sentinel = object()
        stop_flag = threading.Event()

        def producer():
            try:
                while not stop_flag.is_set():
                    batch = self._read_one_batch()
                    if batch is None:
                        break
                    q.put(batch)
            finally:
                q.put(sentinel)

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                yield item
        finally:
            stop_flag.set()
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            thread.join()


class ShidareNnueV3(nn.Module):
    def __init__(
        self,
        l1_half: int = 256,
        use_factorizer: bool = True,
        l1_dropout: float = 0.0,
        use_kzone: bool = True,
        l2: int = K_L2,
        activation: str = "pairwise",
    ):
        super().__init__()
        if l1_half < 64 or l1_half > 1024 or l1_half % 64 != 0:
            raise ValueError(f"Unsupported l1_half={l1_half}")
        if l2 not in (32, 64):
            raise ValueError(f"Unsupported l2={l2}")
        if activation not in ("pairwise", "screlu"):
            raise ValueError(f"Unsupported activation={activation}")
        self.l1_half = l1_half
        self.l2 = l2
        self.activation = activation
        self.fc1_in = l1_half * 2 if activation == "screlu" else l1_half
        self.use_factorizer = use_factorizer
        self.use_kzone = use_kzone and use_factorizer
        self.l1_dropout = l1_dropout
        joint_dim = l1_half + 1 + K_BUCKETS  # [FT (l1) | PSQT_shared (1) | PSQT_delta (8)]

        self.ft_spec = nn.EmbeddingBag(K_FEATURES, l1_half + K_BUCKETS, mode="sum")
        if use_factorizer:
            base_m, krel_m, king_m, kzone_m = build_factorizer_maps()
            self.register_buffer("base_map", torch.from_numpy(base_m))
            self.register_buffer("krel_map", torch.from_numpy(krel_m))
            self.register_buffer("king_map", torch.from_numpy(king_m))
            self.register_buffer("kzone_map", torch.from_numpy(kzone_m))
            self.ft_base = nn.EmbeddingBag(K_FEATURES_PER_KING, joint_dim, mode="sum")
            self.ft_krel = nn.EmbeddingBag(
                K_KREL_FEATURES + 1, joint_dim, mode="sum", padding_idx=K_KREL_FEATURES
            )
            self.ft_king = nn.EmbeddingBag(
                K_KING_BUCKETS + 1, joint_dim, mode="sum", padding_idx=K_KING_BUCKETS
            )
            self.ft_kzone = (
                nn.EmbeddingBag(
                    K_KZONE_FEATURES + 1, joint_dim, mode="sum", padding_idx=K_KZONE_FEATURES
                )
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
        self.fc2_w_shared = nn.Parameter(torch.empty(K_L3, l2))
        self.fc2_b_shared = nn.Parameter(torch.zeros(K_L3))
        self.fc3_w_shared = nn.Parameter(torch.empty(K_L3))
        self.fc3_b_shared = nn.Parameter(torch.zeros(1))

        self.fc1_w_delta = nn.Parameter(torch.zeros(K_BUCKETS, l2, self.fc1_in))
        self.fc1_b_delta = nn.Parameter(torch.zeros(K_BUCKETS, l2))
        self.fc2_w_delta = nn.Parameter(torch.zeros(K_BUCKETS, K_L3, l2))
        self.fc2_b_delta = nn.Parameter(torch.zeros(K_BUCKETS, K_L3))
        self.fc3_w_delta = nn.Parameter(torch.zeros(K_BUCKETS, K_L3))
        self.fc3_b_delta = nn.Parameter(torch.zeros(K_BUCKETS))

        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            if self.ft_base is not None:
                nn.init.normal_(self.ft_base.weight[:, : self.l1_half], mean=0.0, std=0.04)
                self.ft_base.weight[:, self.l1_half :].zero_()
                nn.init.normal_(self.ft_krel.weight[:K_KREL_FEATURES, : self.l1_half], mean=0.0, std=0.03)
                self.ft_krel.weight[:K_KREL_FEATURES, self.l1_half :].zero_()
                self.ft_krel.weight[K_KREL_FEATURES].zero_()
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
            fc1_w = self.fc1_w_shared.unsqueeze(0).expand(K_BUCKETS, -1, -1)
            fc1_b = self.fc1_b_shared.unsqueeze(0).expand(K_BUCKETS, -1)
            fc2_w = self.fc2_w_shared.unsqueeze(0).expand(K_BUCKETS, -1, -1)
            fc2_b = self.fc2_b_shared.unsqueeze(0).expand(K_BUCKETS, -1)
            fc3_w = self.fc3_w_shared.unsqueeze(0).expand(K_BUCKETS, -1)
            fc3_b = self.fc3_b_shared.expand(K_BUCKETS)
        return fc1_w, fc1_b, fc2_w, fc2_b, fc3_w, fc3_b

    def clamp_weights_(self):
        """Quantization-aware weight clamping matching SHIDNN01 v3 exact integer limits."""
        with torch.no_grad():
            if self.ft_base is not None:
                # Max folded FT sum: 1.6 + 1.6 + 1.2 + 0.5 + 1.0 = 5.9 -> *128 = 755 <= 767.
                self.ft_base.weight[:, : self.l1_half].clamp_(-1.6, 1.6)
                self.ft_krel.weight[:K_KREL_FEATURES, : self.l1_half].clamp_(-1.6, 1.6)
                self.ft_krel.weight[K_KREL_FEATURES].zero_()
                if self.ft_kzone is not None:
                    self.ft_kzone.weight[:K_KZONE_FEATURES, : self.l1_half].clamp_(-1.2, 1.2)
                    self.ft_kzone.weight[K_KZONE_FEATURES].zero_()
                self.ft_king.weight[:K_KING_BUCKETS, : self.l1_half].clamp_(-0.5, 0.5)
                self.ft_king.weight[K_KING_BUCKETS].zero_()
                spec_ft_lim = 1.0 if self.ft_kzone is not None else 2.0
                self.ft_spec.weight[:, : self.l1_half].clamp_(-spec_ft_lim, spec_ft_lim)

                self.ft_base.weight[:, self.l1_half :].clamp_(-8.0, 8.0)
                self.ft_krel.weight[:K_KREL_FEATURES, self.l1_half :].clamp_(-6.0, 6.0)
                if self.ft_kzone is not None:
                    self.ft_kzone.weight[:K_KZONE_FEATURES, self.l1_half :].clamp_(-5.0, 5.0)
                self.ft_king.weight[:K_KING_BUCKETS, self.l1_half :].clamp_(-4.0, 4.0)
                self.ft_spec.weight[:, self.l1_half :].clamp_(-6.0, 6.0)
            else:
                self.ft_spec.weight[:, : self.l1_half].clamp_(-5.9, 5.9)
                self.ft_spec.weight[:, self.l1_half :].clamp_(-24.0, 24.0)
            self.ft_bias.clamp_(-15.5, 15.5)

            w_lim = 127.0 / K_WEIGHT_SCALE
            self.fc1_w_shared.clamp_(-w_lim * 0.75, w_lim * 0.75)
            self.fc1_w_delta.clamp_(-w_lim * 0.25, w_lim * 0.25)
            self.fc2_w_shared.clamp_(-w_lim * 0.75, w_lim * 0.75)
            self.fc2_w_delta.clamp_(-w_lim * 0.25, w_lim * 0.25)

            fc3_lim = 16384.0 / (K_EVAL_SCALE * K_WEIGHT_SCALE)
            self.fc3_w_shared.clamp_(-fc3_lim * 0.75, fc3_lim * 0.75)
            self.fc3_w_delta.clamp_(-fc3_lim * 0.25, fc3_lim * 0.25)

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
            psqt = raw[:, self.l1_half : self.l1_half + 1].expand(-1, K_BUCKETS)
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
    ) -> torch.Tensor:
        bsz = buckets.shape[0]
        half = self.l1_half // 2
        clip_max = 127.0 / K_FT_SCALE

        stm_ft, stm_psqt = self._lookup_perspective(stm_idx, stm_off, use_spec, use_bucket_deltas)
        nstm_ft, nstm_psqt = self._lookup_perspective(nstm_idx, nstm_off, use_spec, use_bucket_deltas)

        if self.activation == "screlu":
            s_c = torch.clamp(stm_ft, 0.0, clip_max)
            n_c = torch.clamp(nstm_ft, 0.0, clip_max)
            l1 = torch.cat([s_c * s_c, n_c * n_c], dim=1)
        else:
            s_a = torch.clamp(stm_ft[:, :half], 0.0, clip_max)
            s_b = torch.clamp(stm_ft[:, half:], 0.0, clip_max)
            n_a = torch.clamp(nstm_ft[:, :half], 0.0, clip_max)
            n_b = torch.clamp(nstm_ft[:, half:], 0.0, clip_max)
            l1 = torch.cat([s_a * s_b, n_a * n_b], dim=1)
        if self.l1_dropout > 0.0 and self.training:
            l1 = F.dropout(l1, p=self.l1_dropout, training=True)

        row_idx = torch.arange(bsz, device=buckets.device)
        if not use_bucket_deltas:
            h1 = torch.clamp(F.linear(l1, self.fc1_w_shared, self.fc1_b_shared), 0.0, clip_max)
            h2 = torch.clamp(F.linear(h1, self.fc2_w_shared, self.fc2_b_shared), 0.0, clip_max)
            nn_out = F.linear(h2, self.fc3_w_shared.unsqueeze(0), self.fc3_b_shared).squeeze(-1)
            psqt_out = (stm_psqt - nstm_psqt)[:, 0]
            return psqt_out + nn_out

        fc1_w, fc1_b, fc2_w, fc2_b, fc3_w, fc3_b = self.effective_heads(True)
        fc1_all = F.linear(l1, fc1_w.reshape(K_BUCKETS * self.l2, self.fc1_in), fc1_b.reshape(-1))
        h1 = torch.clamp(fc1_all.view(bsz, K_BUCKETS, self.l2)[row_idx, buckets], 0.0, clip_max)

        fc2_all = F.linear(h1, fc2_w.reshape(K_BUCKETS * K_L3, self.l2), fc2_b.reshape(-1))
        h2 = torch.clamp(fc2_all.view(bsz, K_BUCKETS, K_L3)[row_idx, buckets], 0.0, clip_max)

        nn_out = (h2 * fc3_w[buckets]).sum(dim=1) + fc3_b[buckets]
        psqt_out = (stm_psqt - nstm_psqt)[row_idx, buckets]
        return psqt_out + nn_out


def export_shidnn01_v3(
    model: ShidareNnueV3, output_path: str, use_spec: bool = True, use_bucket_deltas: bool = True
) -> dict:
    """Fold all virtual factorizers & shared bucket heads into exact SHIDNN01 v3 weights."""
    l1 = model.l1_half
    with torch.no_grad():
        if use_spec:
            w_folded = model.ft_spec.weight.detach().cpu().numpy().astype(np.float64).copy()
        else:
            w_folded = np.zeros((K_FEATURES, l1 + K_BUCKETS), dtype=np.float64)

        if model.ft_base is not None:
            def collapse_joint(arr: np.ndarray) -> np.ndarray:
                ft_part = arr[:, :l1]
                psqt_shared = arr[:, l1 : l1 + 1]
                psqt_delta = arr[:, l1 + 1 :] if use_bucket_deltas else np.zeros((arr.shape[0], K_BUCKETS))
                return np.concatenate([ft_part, psqt_shared + psqt_delta], axis=1)

            wb = collapse_joint(model.ft_base.weight.detach().cpu().numpy().astype(np.float64))
            wk = collapse_joint(model.ft_krel.weight.detach().cpu().numpy().astype(np.float64))
            wk[K_KREL_FEATURES] = 0.0
            wking = collapse_joint(model.ft_king.weight.detach().cpu().numpy().astype(np.float64))
            wking[K_KING_BUCKETS] = 0.0

            base_m = model.base_map.cpu().numpy()
            krel_m = model.krel_map.cpu().numpy()
            king_m = model.king_map.cpu().numpy()
            w_folded += wb[base_m] + wk[krel_m] + wking[king_m]
            if model.ft_kzone is not None:
                wkz = collapse_joint(model.ft_kzone.weight.detach().cpu().numpy().astype(np.float64))
                wkz[K_KZONE_FEATURES] = 0.0
                kzone_m = model.kzone_map.cpu().numpy()
                w_folded += wkz[kzone_m]

        ft_bias_f = model.ft_bias.detach().cpu().numpy().astype(np.float64)
        ft_w_f = w_folded[:, :l1]
        psqt_w_f = w_folded[:, l1:]

        ft_bias_q = np.clip(np.rint(ft_bias_f * K_FT_SCALE), -2047, 2047).astype(np.int16)
        ft_w_q = np.clip(np.rint(ft_w_f * K_FT_SCALE), -767, 767).astype(np.int16)
        psqt_w_q = np.clip(
            np.rint(psqt_w_f * (K_EVAL_SCALE * K_PSQT_SCALE)), -2097152, 2097152
        ).astype(np.int32)

        fc1_w, fc1_b, fc2_w, fc2_b, fc3_w, fc3_b = model.effective_heads(use_bucket_deltas)
        fc1_b_f = fc1_b.detach().cpu().numpy().astype(np.float64)
        fc1_w_f = fc1_w.detach().cpu().numpy().astype(np.float64)
        fc2_b_f = fc2_b.detach().cpu().numpy().astype(np.float64)
        fc2_w_f = fc2_w.detach().cpu().numpy().astype(np.float64)
        fc3_b_f = fc3_b.detach().cpu().numpy().astype(np.float64)
        fc3_w_f = fc3_w.detach().cpu().numpy().astype(np.float64)

        parts = [
            ft_bias_q.astype("<i2").tobytes(),
            ft_w_q.astype("<i2").tobytes(),
            psqt_w_q.astype("<i4").tobytes(),
        ]
        clipped_ft = int(np.sum(np.abs(np.rint(ft_w_f * K_FT_SCALE)) > 767))
        clipped_fc = 0
        for b in range(K_BUCKETS):
            b1 = np.clip(
                np.rint(fc1_b_f[b] * (K_FT_SCALE * K_WEIGHT_SCALE)), -2000000, 2000000
            ).astype("<i4")
            w1_raw = np.rint(fc1_w_f[b] * K_WEIGHT_SCALE)
            clipped_fc += int(np.sum(np.abs(w1_raw) > 127))
            w1 = np.clip(w1_raw, -127, 127).astype("<i1")

            b2 = np.clip(
                np.rint(fc2_b_f[b] * (K_FT_SCALE * K_WEIGHT_SCALE)), -2000000, 2000000
            ).astype("<i4")
            w2_raw = np.rint(fc2_w_f[b] * K_WEIGHT_SCALE)
            clipped_fc += int(np.sum(np.abs(w2_raw) > 127))
            w2 = np.clip(w2_raw, -127, 127).astype("<i1")

            b3 = int(
                np.clip(
                    np.rint(fc3_b_f[b] * (K_EVAL_SCALE * K_FT_SCALE * K_WEIGHT_SCALE)),
                    -100000000,
                    100000000,
                )
            )
            w3_raw = np.rint(fc3_w_f[b] * (K_EVAL_SCALE * K_WEIGHT_SCALE))
            clipped_fc += int(np.sum(np.abs(w3_raw) > 16384))
            w3 = np.clip(w3_raw, -16384, 16384).astype("<i2")

            parts.extend(
                [b1.tobytes(), w1.tobytes(), b2.tobytes(), w2.tobytes(), struct.pack("<i", b3), w3.tobytes()]
            )
        parts.append(struct.pack("<i", 0))

    payload = b"".join(parts)
    act_code = 1 if model.activation == "screlu" else 0
    is_v4 = (act_code != 0) or (model.l2 != K_L2)
    version = 4 if is_v4 else 3
    dims = model.l2 | (K_L3 << 8) | (K_BUCKETS << 16) | (act_code << 24)
    scales = int(K_FT_SCALE) | (int(K_WEIGHT_SCALE) << 16)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = b"SHIDNN01" + struct.pack(
        "<7I", version, K_FEATURES, l1, dims, scales, len(payload), crc
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(payload)
    os.replace(tmp_path, output_path)
    return {
        "bytes": len(header) + len(payload),
        "crc32": crc,
        "clipped_ft": clipped_ft,
        "clipped_fc": clipped_fc,
    }


def compute_loss(
    pred_logit: torch.Tensor,
    score_cp: torch.Tensor,
    game_wdl: torch.Tensor,
    eval_weight: float,
    cp_loss_weight: float,
    loss_type: str = "bce",
) -> tuple[torch.Tensor, torch.Tensor]:
    eval_wdl = torch.sigmoid(score_cp / K_EVAL_SCALE)
    target = eval_weight * eval_wdl + (1.0 - eval_weight) * game_wdl
    if loss_type == "sf25":
        pred_wdl = torch.sigmoid(pred_logit)
        main_loss = torch.pow((pred_wdl - target).abs() + 1e-7, 2.5).mean()
    elif loss_type == "wdl_mse":
        pred_wdl = torch.sigmoid(pred_logit)
        main_loss = F.mse_loss(pred_wdl, target)
    else:
        main_loss = F.binary_cross_entropy_with_logits(pred_logit, target)
    if cp_loss_weight > 0.0:
        cp_anchor = F.huber_loss(pred_logit, score_cp / K_EVAL_SCALE, delta=2.0)
        loss = main_loss + cp_loss_weight * cp_anchor
    else:
        loss = main_loss
    cp_mae = (pred_logit * K_EVAL_SCALE - score_cp).abs().mean()
    return loss, cp_mae


def find_default_sdata_lib() -> str:
    root = Path(__file__).resolve().parent.parent
    for candidate in [
        root / "build-avx2" / "libshidare_sdata.so",
        root / "build" / "libshidare_sdata.so",
    ]:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError("libshidare_sdata.so not found in build-avx2/ or build/")


def main():
    parser = argparse.ArgumentParser(description="Train Shidare NNUE v3 on CUDA GPU")
    parser.add_argument("--data", nargs="+", required=True, help="One or more .sdata files")
    parser.add_argument("--output", required=True, help="Output .nnue (SHIDNN01 v3) path")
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
    parser.add_argument("--summary-json", default="", help="Optional JSON summary output path")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    lib_path = args.sdata_lib or find_default_sdata_lib()
    sdata_lib = SdataLib(lib_path)
    use_fact = not args.no_factorizer
    use_kzone = use_fact and (not args.no_kzone)
    warmup_epochs = args.warmup_epochs if (use_fact and not args.resume) else 0

    train_iter = SdataBatchIterator(
        sdata_lib,
        args.data,
        args.batch_size,
        is_val=False,
        val_percent=args.val_percent,
        mirror_prob_pct=args.mirror_prob,
        seed=args.seed,
    )
    val_iter = SdataBatchIterator(
        sdata_lib,
        args.data,
        args.batch_size,
        is_val=True,
        val_percent=args.val_percent,
        mirror_prob_pct=0,
        seed=args.seed + 1,
    )

    fact_desc = "base+krel+kzone+king" if use_kzone else "base+krel+king"
    print(
        f"[train_nnue_gpu] device={device} l1_half={args.l1_half} l2={args.l2} act={args.activation} "
        f"factorizer={use_fact}({fact_desc}) "
        f"train={train_iter.count:,} val={val_iter.count:,} batch={args.batch_size} "
        f"epochs={args.epochs} (warmup={warmup_epochs}) base_lr={args.base_lr} lr={args.lr} "
        f"spec_lr={args.spec_lr} spec_eps={args.spec_eps} spec_wd={args.spec_wd} "
        f"eval_w={args.eval_weight} cp_w={args.cp_loss_weight} loss={args.loss_type} swa={args.swa_epochs}",
        flush=True,
    )
    if train_iter.count == 0:
        raise RuntimeError("No training positions loaded!")

    model = ShidareNnueV3(
        l1_half=args.l1_half,
        use_factorizer=use_fact,
        l1_dropout=args.l1_dropout,
        use_kzone=use_kzone,
        l2=args.l2,
        activation=args.activation,
    ).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"[train_nnue_gpu] resumed weights from {args.resume}", flush=True)

    steps_per_epoch = max(1, (train_iter.count + args.batch_size - 1) // args.batch_size)
    decay_every = max(1, 32768 // args.batch_size)
    shared_mlp = [
        model.fc1_w_shared,
        model.fc1_b_shared,
        model.fc2_w_shared,
        model.fc2_b_shared,
        model.fc3_w_shared,
        model.fc3_b_shared,
    ]
    delta_mlp = [
        model.fc1_w_delta,
        model.fc1_b_delta,
        model.fc2_w_delta,
        model.fc2_b_delta,
        model.fc3_w_delta,
        model.fc3_b_delta,
    ]

    def fact_params():
        params = [model.ft_base.weight, model.ft_krel.weight, model.ft_king.weight]
        if model.ft_kzone is not None:
            params.append(model.ft_kzone.weight)
        return params

    def build_stage1_opt():
        opt = torch.optim.AdamW(
            [
                {"params": fact_params() + [model.ft_bias], "lr": args.base_lr, "weight_decay": 0.0},
                {"params": shared_mlp, "lr": args.base_lr * 0.6, "weight_decay": 1e-5},
                {"params": delta_mlp, "lr": args.base_lr * 0.4, "weight_decay": 1e-4},
            ],
            betas=(0.9, 0.999),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, steps_per_epoch * warmup_epochs), eta_min=args.lr * 0.5
        )
        return opt, sched, None, None

    def build_stage2_opt():
        joint_from_scratch = (warmup_epochs == 0) and (not args.resume)
        bias_lr = args.lr if joint_from_scratch else args.lr * 0.35
        shared_lr = args.lr * 0.6 if joint_from_scratch else args.lr * 0.35
        delta_lr = args.lr * 0.4 if joint_from_scratch else args.lr * 0.5
        fact_lr = args.lr if joint_from_scratch else args.lr * 0.20
        groups = [
            {"params": [model.ft_bias], "lr": bias_lr, "weight_decay": 0.0},
            {"params": shared_mlp, "lr": shared_lr, "weight_decay": 1e-5},
            {"params": delta_mlp, "lr": delta_lr, "weight_decay": 1e-4},
        ]
        if model.ft_base is not None:
            groups.append({"params": fact_params(), "lr": fact_lr, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
        spec_opt = torch.optim.AdamW(
            [{"params": [model.ft_spec.weight], "lr": args.spec_lr, "weight_decay": 0.0}],
            betas=(0.9, 0.999),
            eps=args.spec_eps,
        )
        stage2_epochs = max(1, args.epochs - warmup_epochs)
        total_steps = max(1, steps_per_epoch * stage2_epochs)
        warmup_steps = int(steps_per_epoch * max(0.0, args.stage2_warmup_frac)) if (warmup_epochs > 0 or joint_from_scratch) else 0
        min_ratio = args.min_lr / max(1e-12, args.lr)

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return max(0.05, float(step + 1) / float(warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        spec_sched = torch.optim.lr_scheduler.LambdaLR(spec_opt, lr_lambda)
        return opt, sched, spec_opt, spec_sched

    optimizer, scheduler, spec_opt, spec_sched = (
        build_stage1_opt() if warmup_epochs > 0 else build_stage2_opt()
    )

    best_val_loss = float("inf")
    best_stage1_state = None
    swa_pool: list[tuple[float, dict]] = []  # (val_loss, cpu_state_dict) for Stage 2 / joint SWA
    no_improve_epochs = 0
    history = []
    export_info = {}
    t0 = time.perf_counter()

    def evaluate_val(use_spec_flag: bool) -> tuple[float, float]:
        if val_iter.count <= 0:
            return 0.0, 0.0
        val_iter.reset()
        model.eval()
        va_loss_sum = 0.0
        va_mae_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for batch in val_iter.iter_batches(prefetch=2):
                stm_i, stm_o, nstm_i, nstm_o, bkt, sc, wdl = batch
                n = len(bkt)
                pred = model(
                    torch.from_numpy(stm_i).to(device, non_blocking=True),
                    torch.from_numpy(stm_o).to(device, non_blocking=True),
                    torch.from_numpy(nstm_i).to(device, non_blocking=True),
                    torch.from_numpy(nstm_o).to(device, non_blocking=True),
                    torch.from_numpy(bkt).to(device, non_blocking=True),
                    use_spec=use_spec_flag,
                    use_bucket_deltas=True,
                )
                loss, mae = compute_loss(
                    pred,
                    torch.from_numpy(sc).to(device, non_blocking=True),
                    torch.from_numpy(wdl).to(device, non_blocking=True),
                    args.eval_weight,
                    args.cp_loss_weight,
                    args.loss_type,
                )
                va_loss_sum += float(loss.item()) * n
                va_mae_sum += float(mae.item()) * n
                va_n += n
        return va_loss_sum / max(1, va_n), va_mae_sum / max(1, va_n)

    try:
        for epoch in range(1, args.epochs + 1):
            in_warmup = epoch <= warmup_epochs
            if epoch == warmup_epochs + 1 and warmup_epochs > 0:
                if best_stage1_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_stage1_state.items()})
                    best_stage1_state = None
                    print(
                        f"[train_nnue_gpu] Stage 2: restored best Stage 1 weights (val_loss={best_val_loss:.6f}) "
                        f"and unfroze HalfKA_hm FT_spec (eps={args.spec_eps}, lr={args.spec_lr})...",
                        flush=True,
                    )
                else:
                    print(
                        f"[train_nnue_gpu] Stage 2: unfreezing HalfKA_hm king-specific FT_spec...",
                        flush=True,
                    )
                optimizer, scheduler, spec_opt, spec_sched = build_stage2_opt()
                no_improve_epochs = 0

            ep_start = time.perf_counter()
            train_iter.shuffle(args.seed + epoch * 10007)
            model.train()
            tr_loss_sum = 0.0
            tr_mae_sum = 0.0
            tr_n = 0

            step_idx = 0
            for batch in train_iter.iter_batches(prefetch=4):
                step_idx += 1
                stm_i, stm_o, nstm_i, nstm_o, bkt, sc, wdl = batch
                n = len(bkt)
                stm_i_t = torch.from_numpy(stm_i).to(device, non_blocking=True)
                stm_o_t = torch.from_numpy(stm_o).to(device, non_blocking=True)
                nstm_i_t = torch.from_numpy(nstm_i).to(device, non_blocking=True)
                nstm_o_t = torch.from_numpy(nstm_o).to(device, non_blocking=True)
                bkt_t = torch.from_numpy(bkt).to(device, non_blocking=True)
                sc_t = torch.from_numpy(sc).to(device, non_blocking=True)
                wdl_t = torch.from_numpy(wdl).to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                if spec_opt is not None:
                    spec_opt.zero_grad(set_to_none=True)
                pred = model(
                    stm_i_t, stm_o_t, nstm_i_t, nstm_o_t, bkt_t,
                    use_spec=not in_warmup,
                    use_bucket_deltas=True,
                )
                loss, mae = compute_loss(pred, sc_t, wdl_t, args.eval_weight, args.cp_loss_weight, args.loss_type)
                loss.backward()
                if (
                    spec_opt is not None
                    and (not in_warmup)
                    and args.spec_psqt_grad_scale != 1.0
                    and model.ft_spec.weight.grad is not None
                ):
                    model.ft_spec.weight.grad[:, args.l1_half :].mul_(args.spec_psqt_grad_scale)
                optimizer.step()
                if spec_opt is not None:
                    spec_opt.step()
                if use_fact and (step_idx % decay_every == 0):
                    with torch.no_grad():
                        ft_lr = optimizer.param_groups[0]["lr"] if in_warmup else optimizer.param_groups[-1]["lr"]
                        scale = float(decay_every)
                        if args.krel_wd > 0.0:
                            model.ft_krel.weight[:K_KREL_FEATURES].mul_(max(0.0, 1.0 - scale * ft_lr * args.krel_wd))
                        if model.ft_kzone is not None and args.kzone_wd > 0.0:
                            model.ft_kzone.weight[:K_KZONE_FEATURES].mul_(max(0.0, 1.0 - scale * ft_lr * args.kzone_wd))
                        if (not in_warmup) and args.spec_wd > 0.0 and spec_opt is not None:
                            cur_spec_lr = spec_opt.param_groups[0]["lr"]
                            model.ft_spec.weight.mul_(max(0.0, 1.0 - scale * cur_spec_lr * args.spec_wd))
                if step_idx % decay_every == 0:
                    model.clamp_weights_()
                scheduler.step()
                if spec_sched is not None:
                    spec_sched.step()

                tr_loss_sum += float(loss.item()) * n
                tr_mae_sum += float(mae.item()) * n
                tr_n += n

            model.clamp_weights_()

            train_loss = tr_loss_sum / max(1, tr_n)
            train_mae = tr_mae_sum / max(1, tr_n)

            val_loss, val_mae = (train_loss, train_mae) if val_iter.count <= 0 else evaluate_val(not in_warmup)

            ep_time = time.perf_counter() - ep_start
            pos_per_sec = tr_n / max(1e-6, ep_time)
            cur_lr = spec_opt.param_groups[0]["lr"] if spec_opt is not None else optimizer.param_groups[0]["lr"]
            improved = val_loss < best_val_loss
            if (not in_warmup) and args.swa_epochs >= 2:
                if len(swa_pool) < args.swa_epochs or val_loss < swa_pool[-1][0]:
                    cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    swa_pool.append((val_loss, cpu_sd))
                    swa_pool.sort(key=lambda item: item[0])
                    if len(swa_pool) > args.swa_epochs:
                        swa_pool.pop()
            if improved:
                best_val_loss = val_loss
                no_improve_epochs = 0
                if in_warmup:
                    best_stage1_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                export_info = export_shidnn01_v3(
                    model, args.output, use_spec=not in_warmup, use_bucket_deltas=True
                )
                if args.checkpoint:
                    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "l1_half": args.l1_half,
                            "use_factorizer": use_fact,
                            "use_kzone": use_kzone,
                            "epoch": epoch,
                            "val_loss": val_loss,
                            "use_spec": not in_warmup,
                            "use_bucket_deltas": True,
                        },
                        args.checkpoint,
                    )
            elif not in_warmup:
                no_improve_epochs += 1

            stage_tag = "S1" if in_warmup else "S2"
            history.append(
                {
                    "epoch": epoch,
                    "stage": stage_tag,
                    "train_loss": train_loss,
                    "train_mae": train_mae,
                    "val_loss": val_loss,
                    "val_mae": val_mae,
                    "lr": cur_lr,
                    "pos_per_sec": pos_per_sec,
                    "best": improved,
                }
            )
            spec_ft_rms = float(model.ft_spec.weight[:, : args.l1_half].detach().pow(2).mean().sqrt().item())
            spec_psqt_rms = float(model.ft_spec.weight[:, args.l1_half :].detach().pow(2).mean().sqrt().item())
            print(
                f"[{stage_tag}] epoch {epoch:3d}/{args.epochs} "
                f"train_loss={train_loss:.6f} (mae={train_mae:.1f}cp) "
                f"val_loss={val_loss:.6f} (mae={val_mae:.1f}cp) "
                f"spec_rms={spec_ft_rms:.4f}/{spec_psqt_rms:.4f} "
                f"lr={cur_lr:.2e} {pos_per_sec:,.0f} pos/s ({ep_time:.1f}s)"
                + (" *BEST*" if improved else ""),
                flush=True,
            )
            if (not in_warmup) and args.patience > 0 and no_improve_epochs >= args.patience:
                print(
                    f"[train_nnue_gpu] early stopping after {no_improve_epochs} Stage 2 epochs without val improvement",
                    flush=True,
                )
                break

        swa_used = False
        if len(swa_pool) >= 2:
            avg_sd = {}
            k_swa = len(swa_pool)
            for key in swa_pool[0][1].keys():
                t0_k = swa_pool[0][1][key]
                if t0_k.is_floating_point():
                    acc = t0_k.double().clone()
                    for idx in range(1, k_swa):
                        acc.add_(swa_pool[idx][1][key].double())
                    avg_sd[key] = (acc / float(k_swa)).to(t0_k.dtype)
                else:
                    avg_sd[key] = t0_k.clone()
            model.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
            model.clamp_weights_()
            swa_val_loss, swa_val_mae = evaluate_val(True)
            print(
                f"[SWA] averaged top-{k_swa} epochs: val_loss={swa_val_loss:.6f} (mae={swa_val_mae:.1f}cp) "
                f"vs best_single={best_val_loss:.6f}",
                flush=True,
            )
            if swa_val_loss < best_val_loss:
                best_val_loss = swa_val_loss
                swa_used = True
                export_info = export_shidnn01_v3(model, args.output, use_spec=True, use_bucket_deltas=True)
                if args.checkpoint:
                    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "l1_half": args.l1_half,
                            "use_factorizer": use_fact,
                            "use_kzone": use_kzone,
                            "epoch": -k_swa,
                            "val_loss": swa_val_loss,
                            "use_spec": True,
                            "use_bucket_deltas": True,
                            "swa": True,
                        },
                        args.checkpoint,
                    )
                print(f"[SWA] *NEW BEST* exported SWA model -> {args.output}", flush=True)

        if not Path(args.output).exists():
            export_info = export_shidnn01_v3(model, args.output)
        total_time = time.perf_counter() - t0
        summary = {
            "output": args.output,
            "l1_half": args.l1_half,
            "train_positions": train_iter.count,
            "val_positions": val_iter.count,
            "epochs": args.epochs,
            "best_val_loss": best_val_loss,
            "swa_used": swa_used,
            "total_seconds": total_time,
            "export": export_info,
            "history": history,
        }
        print(
            f"[train_nnue_gpu] DONE in {total_time:.1f}s best_val_loss={best_val_loss:.6f} "
            f"bytes={export_info['bytes']:,} clipped_ft={export_info['clipped_ft']} "
            f"clipped_fc={export_info['clipped_fc']}",
            flush=True,
        )
        if args.summary_json:
            Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.summary_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        train_iter.close()
        val_iter.close()


if __name__ == "__main__":
    main()

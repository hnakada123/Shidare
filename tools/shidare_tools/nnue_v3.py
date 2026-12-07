"""SHIDNN01 v3/v4（HalfKA_hm NNUE）の量子化と読み書き。NumPy のみ、PyTorch 不要。

形式と値域は src/nnue.h・src/nnue.cpp（NnueModel::load / create_v3）に合わせる。
  ヘッダー: b'SHIDNN01' + <7I（version, FEATURES, l1_half, dims, scales, ペイロード長, CRC32）
    dims = l2 | L3 << 8 | BUCKETS << 16 | activation << 24、scales = FT_SCALE | WEIGHT_SCALE << 16
    v3 は PairwiseCReLU かつ l2 = 32、それ以外（SCReLU か l2 = 64）は v4。
  ペイロード（リトルエンディアン）:
    ft_bias i16[l1], ft_weights i16[FEATURES][l1], psqt i32[FEATURES][BUCKETS],
    バケットごとに fc1_bias i32[l2], fc1_weights i8[l2][fc1_in], fc2_bias i32[L3], fc2_weights i8[L3][l2],
    fc3_bias i32, fc3_weights i16[L3]、最後に tempo i32。fc1_in は SCReLU なら 2*l1、Pairwise なら l1。

浮動小数のモデルは評価値を EVAL_SCALE cp 単位のロジットで出力し、FT の活性は 127/FT_SCALE で飽和する。
"""
from dataclasses import dataclass
import struct
import zlib

import numpy as np

from .files import atomic_write

MAGIC = b'SHIDNN01'
HEADER = struct.Struct('<7I')
KING_BUCKETS = 46                       # 9 段 x 左右反転した 5 筋 + 玉なし
FEATURES_PER_KING = 27 * 81 + 76        # 自駒 13 + 敵駒 13 + 敵玉 1 の盤上面と持ち駒 76
FEATURES = KING_BUCKETS * FEATURES_PER_KING  # 104,098
L2_SIZES = (32, 64)
L2 = 32                                 # v3 の FC1 出力幅
L3 = 32
BUCKETS = 8
L1_MIN, L1_MAX, L1_STEP = 64, 1024, 64
ACTIVATIONS = {'pairwise': 0, 'screlu': 1}

FT_SCALE = 128
WEIGHT_SCALE = 64
PSQT_SCALE = 128
EVAL_SCALE = 600.0                      # 浮動小数モデルの出力 1.0 = 600 cp

# エンジンが受け付ける絶対値の上限（src/nnue.cpp create_v3）。
FT_BIAS_LIMIT = 2047
FT_WEIGHT_LIMIT = 767
PSQT_LIMIT = 2097152
FC_BIAS_LIMIT = 2000000
FC_WEIGHT_LIMIT = 127
FC3_BIAS_LIMIT = 100000000
FC3_WEIGHT_LIMIT = 16384
TEMPO_LIMIT = 1000


def fc1_inputs(l1, activation):
    return 2 * l1 if activation == 'screlu' else l1


def payload_size(l1, l2, activation, has_rg=False):
    per_bucket = 4 * l2 + l2 * fc1_inputs(l1, activation) + 4 * L3 + L3 * l2 + 4 + 2 * L3
    rg_bytes = BUCKETS * (4 + 2 * L3) if has_rg else 0
    return 2 * l1 + 2 * FEATURES * l1 + 4 * FEATURES * BUCKETS + BUCKETS * per_bucket + 4 + rg_bytes


@dataclass
class Network:
    """量子化済みの重み。fc* は先頭軸がバケット（BUCKETS 個）。"""
    activation: str
    ft_bias: np.ndarray      # int16 [l1]
    ft_weights: np.ndarray   # int16 [FEATURES, l1]
    psqt: np.ndarray         # int32 [FEATURES, BUCKETS]
    fc1_bias: np.ndarray     # int32 [BUCKETS, l2]
    fc1_weights: np.ndarray  # int8  [BUCKETS, l2, fc1_in]
    fc2_bias: np.ndarray     # int32 [BUCKETS, L3]
    fc2_weights: np.ndarray  # int8  [BUCKETS, L3, l2]
    fc3_bias: np.ndarray     # int32 [BUCKETS]
    fc3_weights: np.ndarray  # int16 [BUCKETS, L3]
    tempo: int = 0
    rg_bias: np.ndarray | None = None      # int32 [BUCKETS] (SHIDNN01 v5)
    rg_weights: np.ndarray | None = None   # int16 [BUCKETS, L3] (SHIDNN01 v5)
    contact_buckets: bool = False          # True -> SHIDNN01 v6 (contact order-parameter buckets)

    @property
    def has_rg(self):
        return self.rg_bias is not None and self.rg_weights is not None

    @property
    def l1(self):
        return len(self.ft_bias)

    @property
    def l2(self):
        return self.fc1_bias.shape[1]

    @property
    def version(self):
        if self.contact_buckets:
            return 6
        if self.has_rg:
            return 5
        return 4 if self.activation != 'pairwise' or self.l2 != L2 else 3

    def check(self):
        l1, l2 = self.l1, self.l2
        if (self.activation not in ACTIVATIONS or l2 not in L2_SIZES or
                not (L1_MIN <= l1 <= L1_MAX and l1 % L1_STEP == 0)):
            raise ValueError('Unsupported NNUE v3/v4 dimensions or activation')
        shapes = dict(ft_weights=(FEATURES, l1), psqt=(FEATURES, BUCKETS), fc1_bias=(BUCKETS, l2),
                      fc1_weights=(BUCKETS, l2, fc1_inputs(l1, self.activation)), fc2_bias=(BUCKETS, L3),
                      fc2_weights=(BUCKETS, L3, l2), fc3_bias=(BUCKETS,), fc3_weights=(BUCKETS, L3))
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f'NNUE {name} shape {getattr(self, name).shape} != {shape}')
        limits = dict(ft_bias=FT_BIAS_LIMIT, ft_weights=FT_WEIGHT_LIMIT, psqt=PSQT_LIMIT,
                      fc1_bias=FC_BIAS_LIMIT, fc1_weights=FC_WEIGHT_LIMIT, fc2_bias=FC_BIAS_LIMIT,
                      fc2_weights=FC_WEIGHT_LIMIT, fc3_bias=FC3_BIAS_LIMIT, fc3_weights=FC3_WEIGHT_LIMIT)
        for name, limit in limits.items():
            if np.abs(getattr(self, name).astype(np.int64)).max(initial=0) > limit:
                raise ValueError(f'NNUE {name} outside the engine range +-{limit}')
        if (self.rg_bias is None) != (self.rg_weights is None):
            raise ValueError('NNUE RG head requires both rg_bias and rg_weights')
        if self.has_rg:
            if self.rg_bias.shape != (BUCKETS,) or self.rg_weights.shape != (BUCKETS, L3):
                raise ValueError('NNUE RG head shape mismatch')
            if (np.abs(self.rg_bias.astype(np.int64)).max(initial=0) > FC3_BIAS_LIMIT or
                    np.abs(self.rg_weights.astype(np.int64)).max(initial=0) > FC3_WEIGHT_LIMIT):
                raise ValueError('NNUE RG head outside engine range')
        if abs(self.tempo) > TEMPO_LIMIT:
            raise ValueError('NNUE tempo outside the engine range')


def _quantize(values, scale, limit, dtype):
    raw = np.rint(values * scale)
    return np.clip(raw, -limit, limit).astype(dtype), int(np.sum(np.abs(raw) > limit))


def quantize(weights, activation, contact_buckets=False):
    """浮動小数の重み（float64 推奨）を量子化する。戻り値は (Network, ft 重みの飽和数, fc 重みの飽和数)。

    weights: ft_bias [l1], ft_weights [FEATURES, l1], psqt [FEATURES, BUCKETS],
    fc1_w [BUCKETS, l2, fc1_in], fc1_b, fc2_w, fc2_b, fc3_w [BUCKETS, L3], fc3_b [BUCKETS]。
    FT は FT_SCALE、PSQT はロジットを cp にして PSQT_SCALE、FC1/FC2 の重みは WEIGHT_SCALE 倍。
    """
    ft_bias, _ = _quantize(weights['ft_bias'], FT_SCALE, FT_BIAS_LIMIT, '<i2')
    ft_weights, clipped_ft = _quantize(weights['ft_weights'], FT_SCALE, FT_WEIGHT_LIMIT, '<i2')
    psqt, _ = _quantize(weights['psqt'], EVAL_SCALE * PSQT_SCALE, PSQT_LIMIT, '<i4')
    hidden_bias = FT_SCALE * WEIGHT_SCALE
    fc1_bias, _ = _quantize(weights['fc1_b'], hidden_bias, FC_BIAS_LIMIT, '<i4')
    fc1_weights, clipped1 = _quantize(weights['fc1_w'], WEIGHT_SCALE, FC_WEIGHT_LIMIT, '<i1')
    fc2_bias, _ = _quantize(weights['fc2_b'], hidden_bias, FC_BIAS_LIMIT, '<i4')
    fc2_weights, clipped2 = _quantize(weights['fc2_w'], WEIGHT_SCALE, FC_WEIGHT_LIMIT, '<i1')
    fc3_bias, _ = _quantize(weights['fc3_b'], EVAL_SCALE * FT_SCALE * WEIGHT_SCALE, FC3_BIAS_LIMIT, '<i4')
    fc3_weights, clipped3 = _quantize(weights['fc3_w'], EVAL_SCALE * WEIGHT_SCALE, FC3_WEIGHT_LIMIT, '<i2')
    rg_bias = rg_weights = None
    clipped_rg = 0
    if 'rg_b' in weights and 'rg_w' in weights and weights['rg_b'] is not None and weights['rg_w'] is not None:
        rg_bias, _ = _quantize(weights['rg_b'], EVAL_SCALE * FT_SCALE * WEIGHT_SCALE, FC3_BIAS_LIMIT, '<i4')
        rg_weights, clipped_rg = _quantize(weights['rg_w'], EVAL_SCALE * WEIGHT_SCALE, FC3_WEIGHT_LIMIT, '<i2')
    network = Network(activation, ft_bias, ft_weights, psqt, fc1_bias, fc1_weights, fc2_bias, fc2_weights,
                      fc3_bias, fc3_weights, rg_bias=rg_bias, rg_weights=rg_weights,
                      contact_buckets=contact_buckets)
    return network, clipped_ft, clipped1 + clipped2 + clipped3 + clipped_rg


def encode(network):
    network.check()
    parts = [network.ft_bias.astype('<i2').tobytes(), network.ft_weights.astype('<i2').tobytes(),
             network.psqt.astype('<i4').tobytes()]
    for b in range(BUCKETS):
        parts += [network.fc1_bias[b].astype('<i4').tobytes(), network.fc1_weights[b].astype('<i1').tobytes(),
                  network.fc2_bias[b].astype('<i4').tobytes(), network.fc2_weights[b].astype('<i1').tobytes(),
                  struct.pack('<i', int(network.fc3_bias[b])), network.fc3_weights[b].astype('<i2').tobytes()]
    parts.append(struct.pack('<i', network.tempo))
    if network.has_rg:
        for b in range(BUCKETS):
            parts += [struct.pack('<i', int(network.rg_bias[b])), network.rg_weights[b].astype('<i2').tobytes()]
    payload = b''.join(parts)
    dims = network.l2 | (L3 << 8) | (BUCKETS << 16) | (ACTIVATIONS[network.activation] << 24)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = MAGIC + HEADER.pack(network.version, FEATURES, network.l1, dims,
                                 FT_SCALE | (WEIGHT_SCALE << 16), len(payload), crc)
    return header + payload


def write(path, network):
    """書き出した .nnue の {bytes, crc32}。一時ファイル経由で置き換える。"""
    data = encode(network)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, data)
    return {'bytes': len(data), 'crc32': HEADER.unpack_from(data, len(MAGIC))[-1]}


def read(path):
    data = path.read_bytes()
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError('Not a SHIDNN01 file')
    version, features, l1, dims, scales, size, crc = HEADER.unpack_from(data, len(MAGIC))
    l2, l3, buckets, act = dims & 0xFF, (dims >> 8) & 0xFF, (dims >> 16) & 0xFF, dims >> 24
    activation = {code: name for name, code in ACTIVATIONS.items()}.get(act)
    payload = data[len(MAGIC) + HEADER.size:]
    has_rg = (version == 5)
    contact_buckets = (version == 6)
    if (version not in (3, 4, 5, 6) or features != FEATURES or (l3, buckets) != (L3, BUCKETS) or activation is None or
            scales != FT_SCALE | (WEIGHT_SCALE << 16) or l2 not in L2_SIZES or
            size != payload_size(l1, l2, activation, has_rg) or len(payload) != size):
        raise ValueError('Unsupported SHIDNN01 v3/v4/v5/v6 header')
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise ValueError('NNUE checksum mismatch')
    offset = 0

    def take(dtype, *shape):
        nonlocal offset
        array = np.frombuffer(payload, dtype, int(np.prod(shape)), offset).reshape(shape)
        offset += array.nbytes
        return array

    ft_bias, ft_weights, psqt = take('<i2', l1), take('<i2', FEATURES, l1), take('<i4', FEATURES, BUCKETS)
    fc = [(take('<i4', l2), take('<i1', l2, fc1_inputs(l1, activation)), take('<i4', L3), take('<i1', L3, l2),
           take('<i4', 1)[0], take('<i2', L3)) for _ in range(BUCKETS)]
    tempo = int(take('<i4', 1)[0])
    rg_bias = rg_weights = None
    if has_rg:
        rg = [(take('<i4', 1)[0], take('<i2', L3)) for _ in range(BUCKETS)]
        rg_bias = np.stack([col[0] for col in rg])
        rg_weights = np.stack([col[1] for col in rg])
    stacked = [np.stack(column) for column in zip(*fc)]
    network = Network(activation, ft_bias, ft_weights, psqt, stacked[0], stacked[1], stacked[2], stacked[3],
                      stacked[4], stacked[5], tempo, rg_bias=rg_bias, rg_weights=rg_weights,
                      contact_buckets=contact_buckets)
    network.check()
    return network

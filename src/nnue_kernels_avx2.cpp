// NNUE の計算カーネルのうち、AVX2・POPCNT・BMI1 を使う版。
//
// CMakeLists.txt が、SHIDARE_ARCH によらずこのファイルだけを AVX2 を有効にしてコンパイルする。呼び出す側は、
// 実行時に nnue_kernels::avx2_supported() を確かめてから使う。
//
// AVX2 のない CPU で動く実行ファイルにもリンクするので、次の 2 つを守ること。
//   - 外から呼ぶ 3 つの関数のほかは、無名名前空間に置く
//   - 標準ライブラリの inline 関数・テンプレート（std::max・std::copy_n・std::array など）を使わない
// inline 関数の実体は、使ったファイルごとに作られ、リンカーがその 1 つを選んで全体で共有する。ここで AVX2 の命令を
// 使って作られた実体が選ばれると、ほかのファイルの処理が AVX2 のない CPU で不正な命令になって落ちる。

#include "nnue_kernels.h"

#if !defined(__AVX2__)
#error "nnue_kernels_avx2.cpp must be compiled with AVX2 enabled (see CMakeLists.txt)"
#endif

#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace shogi::nnue_kernels::avx2 {
namespace {

// ---------------------------------------------------------------------------
// Feature Transformer (FT) + Direct PSQT の更新

// src に NAdd 行を足し NSub 行を引いた結果を、1 回の走査で dst に書く。
template <int NAdd, int NSub>
inline void ft_update_copy(const std::int16_t* src_ft, std::int16_t* dst_ft,
                           const std::int32_t* src_psqt, std::int32_t* dst_psqt,
                           const FeatureWeights& weights, const int* added, const int* removed) {
    const int l1 = weights.l1;
    const std::int16_t* add_ft[NAdd];
    const std::int32_t* add_ps[NAdd];
    const std::int16_t* sub_ft[NSub];
    const std::int32_t* sub_ps[NSub];
    for (int i = 0; i < NAdd; ++i) {
        add_ft[i] = weights.ft + static_cast<std::size_t>(added[i]) * l1;
        add_ps[i] = weights.psqt + static_cast<std::size_t>(added[i]) * weights.buckets;
    }
    for (int i = 0; i < NSub; ++i) {
        sub_ft[i] = weights.ft + static_cast<std::size_t>(removed[i]) * l1;
        sub_ps[i] = weights.psqt + static_cast<std::size_t>(removed[i]) * weights.buckets;
    }

    for (int j = 0; j < l1; j += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src_ft + j));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src_ft + j + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src_ft + j + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src_ft + j + 48));
        for (int i = 0; i < NAdd; ++i) {
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ft[i] + j)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ft[i] + j + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ft[i] + j + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ft[i] + j + 48)));
        }
        for (int i = 0; i < NSub; ++i) {
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ft[i] + j)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ft[i] + j + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ft[i] + j + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ft[i] + j + 48)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_ft + j), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_ft + j + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_ft + j + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_ft + j + 48), v3);
    }
    __m256i p = _mm256_load_si256(reinterpret_cast<const __m256i*>(src_psqt));
    for (int i = 0; i < NAdd; ++i) {
        p = _mm256_add_epi32(p, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ps[i])));
    }
    for (int i = 0; i < NSub; ++i) {
        p = _mm256_sub_epi32(p, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ps[i])));
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_psqt), p);
}

// ---------------------------------------------------------------------------
// 疎行列の順伝播

struct alignas(64) NnzLookupTable {
    alignas(16) std::uint16_t entries[256][8]{};
    constexpr NnzLookupTable() {
        for (int m = 0; m < 256; ++m) {
            int cnt = 0;
            for (int b = 0; b < 8; ++b) {
                if ((m >> b) & 1) entries[m][cnt++] = static_cast<std::uint16_t>(b);
            }
        }
    }
};
constexpr NnzLookupTable kNnzTable{};

inline __m256i clamp_i16_0_127(__m256i v, __m256i zero, __m256i vmax16) {
    return _mm256_min_epi16(_mm256_max_epi16(v, zero), vmax16);
}

inline void append_nnz_u32(__m256i packed, __m256i zero, int chunk_base,
                           std::uint16_t* nnz_idx, int& nnz_count) {
    const __m256i eq0 = _mm256_cmpeq_epi32(packed, zero);
    const unsigned mask = static_cast<unsigned>(~_mm256_movemask_ps(_mm256_castsi256_ps(eq0))) & 0xFFU;
    const __m128i offs = _mm_load_si128(reinterpret_cast<const __m128i*>(kNnzTable.entries[mask]));
    const __m128i base_v = _mm_set1_epi16(static_cast<std::int16_t>(chunk_base));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz_idx + nnz_count), _mm_add_epi16(base_v, offs));
    nnz_count += _mm_popcnt_u32(mask);
}

template <bool UseSCReLU>
inline int activate_and_extract_nnz(const std::int16_t* stm_ft, const std::int16_t* nstm_ft,
                                    int l1, std::uint32_t* l1_u32, std::uint16_t* nnz_idx) {
    auto* l1_out = reinterpret_cast<std::uint8_t*>(l1_u32);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vmax16 = _mm256_set1_epi16(127);
    const std::int16_t* sides[2] = {stm_ft, nstm_ft};
    const int stride = UseSCReLU ? l1 : (l1 / 2);
    int nnz_count = 0;

    for (int p = 0; p < 2; ++p) {
        const std::int16_t* acc = sides[p];
        const int base_off = p * stride;
        std::uint8_t* dst = l1_out + base_off;
        for (int i = 0; i < stride; i += 32) {
            __m256i p0, p1;
            if constexpr (UseSCReLU) {
                const __m256i v0 = clamp_i16_0_127(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i)), zero, vmax16);
                const __m256i v1 = clamp_i16_0_127(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i + 16)), zero, vmax16);
                p0 = _mm256_srli_epi16(_mm256_mullo_epi16(v0, v0), 7);
                p1 = _mm256_srli_epi16(_mm256_mullo_epi16(v1, v1), 7);
            } else {
                const __m256i a0 = clamp_i16_0_127(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i)), zero, vmax16);
                const __m256i b0 = clamp_i16_0_127(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i + stride)), zero, vmax16);
                const __m256i a1 = clamp_i16_0_127(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i + 16)), zero, vmax16);
                const __m256i b1 = clamp_i16_0_127(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i + stride + 16)), zero, vmax16);
                p0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 7);
                p1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, b1), 7);
            }
            const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);
            append_nnz_u32(packed, zero, (base_off + i) >> 2, nnz_idx, nnz_count);
        }
    }
    return nnz_count;
}

template <int OutDim>
inline void maddubs_accumulate(__m256i (&acc)[OutDim / 8], __m256i in, const std::int8_t* w, __m256i ones16) {
    constexpr int kRegs = OutDim / 8;
    for (int r = 0; r < kRegs; ++r) {
        const __m256i prod = _mm256_maddubs_epi16(
            in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + r * 32)));
        acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(prod, ones16));
    }
}

// Count 個のかたまりを 16 bit のまま足し合わせてから 32 bit へ広げる。乗算命令の数を減らせる。
// Count 個ぶんの上限が 32767 以下のときだけ使えば、1 個ずつ広げる計算と結果は完全に一致する。
template <int OutDim, int Count>
inline void maddubs_accumulate_group(__m256i (&acc)[OutDim / 8], const std::uint32_t* in_u32,
                                     const std::uint16_t* idx, const std::int8_t* packed_w,
                                     __m256i ones16) {
    constexpr int kRegs = OutDim / 8;
    constexpr std::size_t kChunkStride = static_cast<std::size_t>(OutDim) * 4;
    __m256i sum[kRegs];
    for (int g = 0; g < Count; ++g) {
        const std::size_t k = idx[g];
        const __m256i in = _mm256_set1_epi32(static_cast<int>(in_u32[k]));
        const std::int8_t* w = packed_w + k * kChunkStride;
        for (int r = 0; r < kRegs; ++r) {
            const __m256i prod =
                _mm256_maddubs_epi16(in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + r * 32)));
            sum[r] = (g == 0) ? prod : _mm256_add_epi16(sum[r], prod);
        }
    }
    for (int r = 0; r < kRegs; ++r) {
        acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(sum[r], ones16));
    }
}

// Group: 16 bit のまま足し合わせてよいかたまりの数（1 なら常に安全）。
template <int OutDim, int Group = 1>
inline unsigned sparse_affine_crelu_idx(const std::uint32_t* in_u32, const std::uint16_t* nnz_idx,
                                        int nnz_count, const std::int32_t* bias,
                                        const std::int8_t* packed_w, std::uint32_t* out_u32) {
    static_assert(OutDim == 32 || OutDim == 64);
    constexpr int kRegs = OutDim / 8;
    constexpr std::size_t kChunkStride = static_cast<std::size_t>(OutDim) * 4;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i vmax32 = _mm256_set1_epi32(127);

    __m256i acc[kRegs];
    for (int r = 0; r < kRegs; ++r) {
        acc[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + r * 8));
    }

    int i = 0;
    if constexpr (Group > 1) {
        for (; i + Group <= nnz_count; i += Group) {
            maddubs_accumulate_group<OutDim, Group>(acc, in_u32, nnz_idx + i, packed_w, ones16);
        }
    } else if constexpr (OutDim == 32) {
        for (; i + 1 < nnz_count; i += 2) {
            const int k0 = nnz_idx[i];
            const int k1 = nnz_idx[i + 1];
            const __m256i in0 = _mm256_set1_epi32(static_cast<int>(in_u32[k0]));
            const __m256i in1 = _mm256_set1_epi32(static_cast<int>(in_u32[k1]));
            maddubs_accumulate<OutDim>(acc, in0, packed_w + static_cast<std::size_t>(k0) * kChunkStride, ones16);
            maddubs_accumulate<OutDim>(acc, in1, packed_w + static_cast<std::size_t>(k1) * kChunkStride, ones16);
        }
    }
    for (; i < nnz_count; ++i) {
        const int k = nnz_idx[i];
        const __m256i in = _mm256_set1_epi32(static_cast<int>(in_u32[k]));
        maddubs_accumulate<OutDim>(acc, in, packed_w + static_cast<std::size_t>(k) * kChunkStride, ones16);
    }

    for (int r = 0; r < kRegs; ++r) {
        acc[r] = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc[r], 6), zero), vmax32);
    }

    unsigned mask = 0;
    for (int g = 0; g < OutDim / 32; ++g) {
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc[g * 4 + 0], acc[g * 4 + 1]), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc[g * 4 + 2], acc[g * 4 + 3]), 0xD8);
        const __m256i vec = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_u32 + g * 8), vec);
        const unsigned m = static_cast<unsigned>(
            ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vec, zero)))) & 0xFFU;
        mask |= (m << (g * 8));
    }
    return mask;
}

// 重みから求めた group（6・4・1）に合う計算を選ぶ。どれを選んでも結果は同じ。
template <int OutDim>
inline unsigned sparse_affine_crelu(const std::uint32_t* in_u32, const std::uint16_t* nnz_idx,
                                    int nnz_count, const std::int32_t* bias,
                                    const std::int8_t* packed_w, std::uint32_t* out_u32, int group) {
    if (group >= 6) {
        return sparse_affine_crelu_idx<OutDim, 6>(in_u32, nnz_idx, nnz_count, bias, packed_w, out_u32);
    }
    if (group >= 4) {
        return sparse_affine_crelu_idx<OutDim, 4>(in_u32, nnz_idx, nnz_count, bias, packed_w, out_u32);
    }
    return sparse_affine_crelu_idx<OutDim, 1>(in_u32, nnz_idx, nnz_count, bias, packed_w, out_u32);
}

inline std::int32_t dot_i16_32_hsum(__m256i x0, __m256i x1, const std::int16_t* weights) {
    const __m256i fw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights));
    const __m256i fw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + 16));
    const __m256i sum32 = _mm256_add_epi32(_mm256_madd_epi16(x0, fw0), _mm256_madd_epi16(x1, fw1));
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xB1));
    return _mm_cvtsi128_si32(s128);
}

inline std::int32_t sparse_fc2_and_fc3(const std::uint32_t* fc1_u32, unsigned fc1_mask,
                                       const std::int32_t* fc2_bias, const std::int8_t* fc2_packed_w,
                                       std::int32_t fc3_bias, const std::int16_t* fc3_weights) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i vmax32 = _mm256_set1_epi32(127);

    __m256i acc[4];
    for (int r = 0; r < 4; ++r) {
        acc[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fc2_bias + r * 8));
    }
    while (fc1_mask) {
        const int k = static_cast<int>(_tzcnt_u32(fc1_mask));
        fc1_mask &= fc1_mask - 1;
        const __m256i in = _mm256_set1_epi32(static_cast<int>(fc1_u32[k]));
        maddubs_accumulate<32>(acc, in, fc2_packed_w + static_cast<std::size_t>(k) * 128, ones16);
    }
    for (int r = 0; r < 4; ++r) {
        acc[r] = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc[r], 6), zero), vmax32);
    }
    const __m256i x0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc[0], acc[1]), 0xD8);
    const __m256i x1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc[2], acc[3]), 0xD8);
    return fc3_bias + dot_i16_32_hsum(x0, x1, fc3_weights);
}

template <int OutDim>
inline std::int32_t forward_layers(const LayerWeights& layers, const std::uint32_t* l1_u32,
                                   const std::uint16_t* nnz_idx, int nnz_count) {
    alignas(32) std::uint32_t fc1_u32[OutDim / 4];
    const unsigned fc1_mask = sparse_affine_crelu<OutDim>(l1_u32, nnz_idx, nnz_count, layers.fc1_bias,
                                                          layers.fc1_packed, fc1_u32, layers.fc1_group);
    return sparse_fc2_and_fc3(fc1_u32, fc1_mask, layers.fc2_bias, layers.fc2_packed,
                              layers.fc3_bias, layers.fc3_weights);
}

}  // namespace

void ft_update_inplace(std::int16_t* ft, std::int32_t* psqt, const FeatureWeights& weights,
                       const int* added, int n_add, const int* removed, int n_sub,
                       std::int16_t* ft_copy) {
    const int l1 = weights.l1;
    const int buckets = weights.buckets;
    for (int j = 0; j < l1; j += 64) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ft + j));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ft + j + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ft + j + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ft + j + 48));
        for (int i = 0; i < n_add; ++i) {
            const std::int16_t* w = weights.ft + static_cast<std::size_t>(added[i]) * l1 + j;
            r0 = _mm256_add_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
            r1 = _mm256_add_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_add_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_add_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
        }
        for (int i = 0; i < n_sub; ++i) {
            const std::int16_t* w = weights.ft + static_cast<std::size_t>(removed[i]) * l1 + j;
            r0 = _mm256_sub_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
            r1 = _mm256_sub_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_sub_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_sub_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(ft + j), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(ft + j + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(ft + j + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(ft + j + 48), r3);
        if (ft_copy != nullptr) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(ft_copy + j), r0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(ft_copy + j + 16), r1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(ft_copy + j + 32), r2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(ft_copy + j + 48), r3);
        }
    }
    __m256i p = _mm256_load_si256(reinterpret_cast<const __m256i*>(psqt));
    for (int i = 0; i < n_add; ++i) {
        const std::int32_t* pw = weights.psqt + static_cast<std::size_t>(added[i]) * buckets;
        p = _mm256_add_epi32(p, _mm256_load_si256(reinterpret_cast<const __m256i*>(pw)));
    }
    for (int i = 0; i < n_sub; ++i) {
        const std::int32_t* pw = weights.psqt + static_cast<std::size_t>(removed[i]) * buckets;
        p = _mm256_sub_epi32(p, _mm256_load_si256(reinterpret_cast<const __m256i*>(pw)));
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(psqt), p);
}

void ft_update(const std::int16_t* src_ft, std::int16_t* dst_ft,
               const std::int32_t* src_psqt, std::int32_t* dst_psqt,
               const FeatureWeights& weights,
               const int* added, int n_add, const int* removed, int n_sub) {
    if (n_add == 1 && n_sub == 1) {
        ft_update_copy<1, 1>(src_ft, dst_ft, src_psqt, dst_psqt, weights, added, removed);
        return;
    }
    if (n_add == 2 && n_sub == 2) {
        ft_update_copy<2, 2>(src_ft, dst_ft, src_psqt, dst_psqt, weights, added, removed);
        return;
    }
    if (dst_ft != src_ft) {
        for (int j = 0; j < weights.l1; j += 16) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_ft + j),
                               _mm256_load_si256(reinterpret_cast<const __m256i*>(src_ft + j)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_psqt),
                           _mm256_load_si256(reinterpret_cast<const __m256i*>(src_psqt)));
    }
    if (n_add > 0 || n_sub > 0) {
        ft_update_inplace(dst_ft, dst_psqt, weights, added, n_add, removed, n_sub, nullptr);
    }
}

std::int32_t forward(const LayerWeights& layers, const std::int16_t* stm_ft, const std::int16_t* nstm_ft) {
    alignas(32) std::uint32_t l1_u32[(kMaxL1 * 2) / 4];
    alignas(32) std::uint16_t nnz_idx[(kMaxL1 * 2) / 4 + 8];
    const int nnz_count = layers.screlu
        ? activate_and_extract_nnz<true>(stm_ft, nstm_ft, layers.l1, l1_u32, nnz_idx)
        : activate_and_extract_nnz<false>(stm_ft, nstm_ft, layers.l1, l1_u32, nnz_idx);
    return layers.l2 == 32 ? forward_layers<32>(layers, l1_u32, nnz_idx, nnz_count)
                           : forward_layers<64>(layers, l1_u32, nnz_idx, nnz_count);
}

}  // namespace shogi::nnue_kernels::avx2

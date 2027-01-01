// NNUE の計算カーネルのうち、CPU の拡張命令を使わない版と、実行時の CPU の判定。
//
// 内側のループは、コンパイラが自動でベクトル化できるように生のポインターと配列だけで書く。std::array や
// std::vector の添字は、_GLIBCXX_ASSERTIONS を付けたビルド（Arch Linux・Fedora のパッケージの既定）で
// 1 要素ごとの範囲検査が入ってベクトル化されず、探索全体が約 1/4 の速さになる。

#include "nnue_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(SHIDARE_NNUE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace shogi::nnue_kernels {

bool avx2_supported() noexcept {
#if !defined(SHIDARE_NNUE_AVX2)
    return false;
#elif defined(_MSC_VER)
    static const bool supported = [] {
        int regs[4] = {};  // EAX, EBX, ECX, EDX
        __cpuid(regs, 0);
        if (regs[0] < 7) return false;
        __cpuid(regs, 1);
        constexpr int kPopcnt = 1 << 23;
        constexpr int kOsxsave = 1 << 27;
        constexpr int kAvx = 1 << 28;
        constexpr int kLeaf1 = kPopcnt | kOsxsave | kAvx;
        if ((regs[2] & kLeaf1) != kLeaf1) return false;
        // OS が XMM と YMM のレジスターを保存・復元すること
        if ((_xgetbv(0) & 0x6) != 0x6) return false;
        __cpuidex(regs, 7, 0);
        constexpr int kBmi1 = 1 << 3;
        constexpr int kAvx2 = 1 << 5;
        constexpr int kLeaf7 = kBmi1 | kAvx2;
        return (regs[1] & kLeaf7) == kLeaf7;
    }();
    return supported;
#else
    // OS が YMM のレジスターを保存・復元するかも、この組み込み関数が確かめる。
    static const bool supported = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt") && __builtin_cpu_supports("bmi");
    }();
    return supported;
#endif
}

namespace generic {
namespace {

// src に NAdd 行を足し NSub 行を引いた結果を、1 回の走査で dst に書く。
template <int NAdd, int NSub>
void ft_update_copy(const std::int16_t* src_ft, std::int16_t* dst_ft,
                    const std::int32_t* src_psqt, std::int32_t* dst_psqt,
                    const FeatureWeights& weights, const int* added, const int* removed) {
    const int l1 = weights.l1;
    const int buckets = weights.buckets;
    const std::int16_t* add_ft[NAdd];
    const std::int32_t* add_ps[NAdd];
    const std::int16_t* sub_ft[NSub];
    const std::int32_t* sub_ps[NSub];
    for (int i = 0; i < NAdd; ++i) {
        add_ft[i] = weights.ft + static_cast<std::size_t>(added[i]) * l1;
        add_ps[i] = weights.psqt + static_cast<std::size_t>(added[i]) * buckets;
    }
    for (int i = 0; i < NSub; ++i) {
        sub_ft[i] = weights.ft + static_cast<std::size_t>(removed[i]) * l1;
        sub_ps[i] = weights.psqt + static_cast<std::size_t>(removed[i]) * buckets;
    }
    for (int j = 0; j < l1; ++j) {
        int acc = src_ft[j];
        for (int i = 0; i < NAdd; ++i) acc += add_ft[i][j];
        for (int i = 0; i < NSub; ++i) acc -= sub_ft[i][j];
        dst_ft[j] = static_cast<std::int16_t>(acc);
    }
    for (int b = 0; b < buckets; ++b) {
        std::int32_t acc = src_psqt[b];
        for (int i = 0; i < NAdd; ++i) acc += add_ps[i][b];
        for (int i = 0; i < NSub; ++i) acc -= sub_ps[i][b];
        dst_psqt[b] = acc;
    }
}

inline std::int32_t dot_u8_i8(const std::uint8_t* input, const std::int8_t* weights, int count) {
    std::int32_t sum = 0;
    for (int i = 0; i < count; ++i) {
        sum += static_cast<std::int32_t>(input[i]) * static_cast<std::int32_t>(weights[i]);
    }
    return sum;
}

// 全結合層 1 つと Clipped ReLU。重みは [出力][入力] の並び。
inline void affine_crelu(const std::uint8_t* input, int inputs, const std::int32_t* bias,
                         const std::int8_t* weights, std::uint8_t* output, int outputs) {
    for (int o = 0; o < outputs; ++o) {
        const std::int32_t sum =
            bias[o] + dot_u8_i8(input, weights + static_cast<std::size_t>(o) * inputs, inputs);
        output[o] = static_cast<std::uint8_t>(sum <= 0 ? 0 : std::min(sum >> 6, 127));
    }
}

}  // namespace

void ft_update_inplace(std::int16_t* ft, std::int32_t* psqt, const FeatureWeights& weights,
                       const int* added, int n_add, const int* removed, int n_sub,
                       std::int16_t* ft_copy) {
    const int l1 = weights.l1;
    const int buckets = weights.buckets;
    for (int i = 0; i < n_add; ++i) {
        const std::int16_t* w = weights.ft + static_cast<std::size_t>(added[i]) * l1;
        for (int j = 0; j < l1; ++j) ft[j] = static_cast<std::int16_t>(int(ft[j]) + int(w[j]));
        const std::int32_t* pw = weights.psqt + static_cast<std::size_t>(added[i]) * buckets;
        for (int b = 0; b < buckets; ++b) psqt[b] += pw[b];
    }
    for (int i = 0; i < n_sub; ++i) {
        const std::int16_t* w = weights.ft + static_cast<std::size_t>(removed[i]) * l1;
        for (int j = 0; j < l1; ++j) ft[j] = static_cast<std::int16_t>(int(ft[j]) - int(w[j]));
        const std::int32_t* pw = weights.psqt + static_cast<std::size_t>(removed[i]) * buckets;
        for (int b = 0; b < buckets; ++b) psqt[b] -= pw[b];
    }
    if (ft_copy != nullptr) std::copy_n(ft, l1, ft_copy);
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
        std::copy_n(src_ft, weights.l1, dst_ft);
        std::copy_n(src_psqt, weights.buckets, dst_psqt);
    }
    ft_update_inplace(dst_ft, dst_psqt, weights, added, n_add, removed, n_sub, nullptr);
}

std::int32_t forward(const LayerWeights& layers, const std::int16_t* stm_ft, const std::int16_t* nstm_ft) {
    const std::int16_t* sides[2] = {stm_ft, nstm_ft};
    std::uint8_t l1_out[kMaxL1 * 2];
    const int stride = layers.screlu ? layers.l1 : layers.l1 / 2;
    for (int p = 0; p < 2; ++p) {
        const std::int16_t* acc = sides[p];
        // SCReLU は同じ値の 2 乗、Pairwise CReLU は前半と後半の積。
        const std::int16_t* pair = layers.screlu ? acc : acc + stride;
        std::uint8_t* dst = l1_out + p * stride;
        for (int i = 0; i < stride; ++i) {
            const int a = std::clamp(int(acc[i]), 0, 127);
            const int b = std::clamp(int(pair[i]), 0, 127);
            dst[i] = static_cast<std::uint8_t>((a * b) >> 7);
        }
    }

    std::uint8_t fc1_out[kMaxL2];
    affine_crelu(l1_out, stride * 2, layers.fc1_bias, layers.fc1_weights, fc1_out, layers.l2);
    std::uint8_t fc2_out[kL3];
    affine_crelu(fc1_out, layers.l2, layers.fc2_bias, layers.fc2_weights, fc2_out, kL3);

    std::int32_t sum = layers.fc3_bias;
    for (int i = 0; i < kL3; ++i) {
        sum += static_cast<std::int32_t>(fc2_out[i]) * static_cast<std::int32_t>(layers.fc3_weights[i]);
    }
    return sum;
}

}  // namespace generic
}  // namespace shogi::nnue_kernels

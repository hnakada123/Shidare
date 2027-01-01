#pragma once

// NNUE v3/v4 の計算カーネル（FT + PSQT の更新と、FT の後ろの全結合層の順伝播）の窓口。
//
// 実装は 2 つあり、どちらを使っても結果はビット単位で一致する。
//   generic: CPU の拡張命令を使わない（nnue_kernels_generic.cpp）
//   avx2:    AVX2・POPCNT・BMI1 を使う（nnue_kernels_avx2.cpp。x86-64 のビルドにだけ入る）
// どちらを使うかは、SHIDARE_ARCH によらず実行時に CPU を調べて決める（avx2_supported）。
// 1 つの実行ファイルが、AVX2 のない PC でも動き、AVX2 のある PC では速く動く。
//
// このヘッダーは AVX2 を有効にしてコンパイルする nnue_kernels_avx2.cpp も include する。標準ライブラリの
// inline 関数やテンプレートを持ち込むヘッダーを、ここに足さないこと（理由は nnue_kernels_avx2.cpp の冒頭）。

#include <cstddef>
#include <cstdint>

namespace shogi::nnue_kernels {

// 固定長の作業領域の大きさ。nnue.cpp で nnue.h の定数と一致することを確かめている。
constexpr int kMaxL1 = 1024;
constexpr int kMaxL2 = 64;
constexpr int kL3 = 32;

// 特徴量ごとに並んだ FT（16 bit × l1）と PSQT（32 bit × buckets）の重み。64 バイト境界から始まる。
struct FeatureWeights {
    const std::int16_t* ft;
    const std::int32_t* psqt;
    int l1;
    int buckets;
};

// 位相バケット 1 つぶんの全結合層。packed は、入力 4 バイトのかたまりごとに全出力の重みを並べ替えたもの。
struct LayerWeights {
    int l1;
    int l2;
    bool screlu;
    const std::int32_t* fc1_bias;
    const std::int8_t* fc1_weights;
    const std::int8_t* fc1_packed;
    int fc1_group;  // fc1 の積和を 16 bit のまま足し合わせてよいかたまりの数（6・4・1）
    const std::int32_t* fc2_bias;
    const std::int8_t* fc2_weights;
    const std::int8_t* fc2_packed;
    std::int32_t fc3_bias;
    const std::int16_t* fc3_weights;
};

// この CPU と OS で avx2 のカーネルを使えるか。avx2 のカーネルが入っていないビルドでは常に false。
bool avx2_supported() noexcept;

// 2 つの実装は同じ関数の組を持つ。
//   ft_update_inplace: ft・psqt に特徴量の行を足し引きする。ft_copy が nullptr でなければ、結果の FT をそこにも書く
//   ft_update:         src に特徴量の行を足し引きした結果を dst に書く（src と dst は同じでもよい）
//   forward:           手番側・相手側の FT から fc3 の出力（量子化されたままの値）を求める
// FT と PSQT のバッファは 32 バイト境界から始まること。
#define SHIDARE_NNUE_DECLARE_KERNELS                                                                  \
    void ft_update_inplace(std::int16_t* ft, std::int32_t* psqt, const FeatureWeights& weights,       \
                           const int* added, int n_add, const int* removed, int n_sub,                \
                           std::int16_t* ft_copy);                                                    \
    void ft_update(const std::int16_t* src_ft, std::int16_t* dst_ft,                                  \
                   const std::int32_t* src_psqt, std::int32_t* dst_psqt,                              \
                   const FeatureWeights& weights,                                                     \
                   const int* added, int n_add, const int* removed, int n_sub);                       \
    std::int32_t forward(const LayerWeights& layers, const std::int16_t* stm_ft, const std::int16_t* nstm_ft);

namespace generic {
SHIDARE_NNUE_DECLARE_KERNELS
}  // namespace generic

#if defined(SHIDARE_NNUE_AVX2)
namespace avx2 {
SHIDARE_NNUE_DECLARE_KERNELS
}  // namespace avx2
#endif

#undef SHIDARE_NNUE_DECLARE_KERNELS

}  // namespace shogi::nnue_kernels

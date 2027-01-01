#pragma once

#include "nnue_features.h"
#include "nnue_kernels.h"
#include "types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace shogi {
class Position;

// NNUE v3/v4 constants: HalfKA_hm (horizontally mirrored own king + enemy king)
// -> FT(104098 -> l1_half) + Pairwise ClippedReLU / SCReLU -> FC1(fc1_in -> l2)
// -> FC2(l2 -> 32) -> FC3(32 -> 1) x 8 phase buckets + Direct PSQT(104098 -> 8).
constexpr int kNnueV3MinL1 = 64;
constexpr int kNnueV3DefaultL1 = 256;
constexpr int kNnueV3MaxL1 = 1024;
constexpr int kNnueV3L2 = 32;
constexpr int kNnueV3MaxL2 = 64;
constexpr int kNnueV3L3 = 32;
constexpr int kNnueV3FtScale = 128;
constexpr int kNnueV3WeightScale = 64;
constexpr int kNnueV3PsqtScale = 128;
constexpr int kNnueV3Fc3Divisor = kNnueV3FtScale * kNnueV3WeightScale;  // 8192

enum class NnueV3Activation : int {
    PairwiseCReLU = 0,  // SHIDNN01 v3: fc1_in = l1_half (256+256 for l1_half=512)
    SCReLU = 1,         // SHIDNN01 v4: fc1_in = 2 * l1_half (512+512 for l1_half=512)
};

namespace nnue_detail {

constexpr bool valid_v3_l1(int l1_half) noexcept {
    return l1_half >= kNnueV3MinL1 && l1_half <= kNnueV3MaxL1 && l1_half % 64 == 0;
}

constexpr bool valid_v3_l2(int l2) noexcept {
    return l2 == 32 || l2 == 64;
}

constexpr int v3_fc1_input_dim(int l1_half, NnueV3Activation activation) noexcept {
    return activation == NnueV3Activation::SCReLU ? (l1_half * 2) : l1_half;
}

}  // namespace nnue_detail

// 64-byte アライン動的バッファ（C++17 aligned new/delete、OS 非依存）。
template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void allocate(std::size_t count) {
        if (count == size_) return;
        release();
        if (count == 0) return;
        data_ = static_cast<T*>(::operator new(count * sizeof(T), std::align_val_t{64}));
        size_ = count;
    }

    void release() noexcept {
        if (data_ != nullptr) {
            ::operator delete(data_, std::align_val_t{64});
            data_ = nullptr;
            size_ = 0;
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

// 単体テストおよび単独評価用の自己完結型アキュムレータ（本番探索はコンパクトな NnueEvalState を使用）。
struct alignas(64) NnueAccumulator {
    alignas(64) std::array<std::array<std::int16_t, kNnueV3MaxL1>, 2> v3_ft{};
    alignas(32) std::array<std::array<std::int32_t, kNnueV3Buckets>, 2> v3_psqt{};
    std::array<int, 2> king_square{{-1, -1}};
    std::uint64_t position_key = 0;

    std::array<bool, 2> v3_computed{{false, false}};
    bool v3_null_move = false;
    DirtyPiece dirty{};
};

// 玉の位置ごとに直近の盤面を覚えておき、差分だけでアキュムレーターを作り直す（Finny table）。
struct NnueRefreshBoard {
    std::array<std::int8_t, kSquareCount> board{};      // 視点・左右反転で正規化した駒種
    std::array<std::int8_t, kSquareCount> raw_board{};  // 同じ局面の盤面そのまま（変化した升を探す）
    std::array<std::array<std::uint8_t, 8>, 2> hands{};
    std::int8_t raw_mirror = -1;  // raw_board を記録したときの左右反転。-1 は未記録
    bool initialized = false;
};

struct NnueFinnyEntry : NnueRefreshBoard {
    alignas(32) std::array<std::int16_t, kNnueV3MaxL1> ft{};
    alignas(32) std::array<std::int32_t, kNnueV3Buckets> psqt{};
};

struct NnueFinnyCache {
    const class NnueModel* model_ptr = nullptr;
    std::array<std::array<NnueFinnyEntry, kNnueV3KingBuckets>, 2> entries{};
    void reset(const class NnueModel* model);
};

struct NnueV3BucketParameters {
    std::vector<std::int32_t> fc1_bias = std::vector<std::int32_t>(kNnueV3L2, 0);
    std::vector<std::int8_t> fc1_weights;  // [l2 * fc1_in], clamped [-127, 127]
    std::array<std::int32_t, kNnueV3L3> fc2_bias{};
    std::vector<std::int8_t> fc2_weights = std::vector<std::int8_t>(kNnueV3L3 * kNnueV3L2, 0);
    std::int32_t fc3_bias = 0;
    std::array<std::int16_t, kNnueV3L3> fc3_weights{};
};

struct NnueV3Parameters {
    int l1_half = kNnueV3DefaultL1;
    int l2 = kNnueV3L2;
    NnueV3Activation activation = NnueV3Activation::PairwiseCReLU;
    std::vector<std::int16_t> ft_bias;       // [l1_half]
    std::vector<std::int16_t> ft_weights;    // [kNnueV3FeatureCount * l1_half]
    std::vector<std::int32_t> psqt_weights;  // [kNnueV3FeatureCount * kNnueV3Buckets]
    std::array<NnueV3BucketParameters, kNnueV3Buckets> buckets{};
    int tempo = 0;
};

class NnueEvalState;

class NnueModel {
public:
    static std::shared_ptr<const NnueModel> load(const std::filesystem::path& path, std::string& error);
    static std::shared_ptr<const NnueModel> create_v3(NnueV3Parameters parameters, std::string& error);
    bool save(const std::filesystem::path& path, std::string& error) const;

    bool is_v3() const { return true; }
    int hidden_size() const { return v3_->l1_half; }
    int l2_size() const { return v3_->l2; }
    NnueV3Activation activation() const { return v3_->activation; }
    std::uint32_t content_crc32() const { return content_crc32_; }
    std::uint64_t identity_hash() const;
    // 計算に使っているカーネルの名前（"avx2" か "generic"）。値はどちらでも同じ。
    const char* kernel_name() const noexcept { return use_avx2_ ? "avx2" : "generic"; }

    // 1 局面のみの軽量評価（Evaluator::evaluate 用、スタック上の巨大な確保を避ける）。
    int evaluate_single(const Position& position) const;

    void copy_accumulator(const NnueAccumulator& parent, NnueAccumulator& child) const;
    void refresh(const Position& position, NnueAccumulator& accumulator,
                 NnueFinnyCache* finny = nullptr) const;
    void update(const Position& after, const Move& move, int captured_piece,
                const NnueAccumulator& parent, NnueAccumulator& child,
                NnueFinnyCache* finny = nullptr) const;
    void update(const Position& before, const Move& move, const Position& after,
                const NnueAccumulator& parent, NnueAccumulator& child,
                NnueFinnyCache* finny = nullptr) const;

    int evaluate(const Position& position, const NnueAccumulator& accumulator) const;
    // Reference scalar evaluator for NNUE v3/v4 (used to assert bit-exact parity with AVX2).
    int evaluate_v3_scalar(const Position& position, const NnueAccumulator& accumulator) const;

    static std::vector<int> active_features_v3(const Position& position, Color perspective);
    static int v3_bucket(const Position& position);
    static int v3_king_bucket(int king_square, Color perspective, bool& mirror);
    static int v3_board_feature(int king_square, Color perspective, int piece, int square);
    static int v3_hand_feature(int king_square, Color perspective, Color owner, PieceType piece, int slot);
    static DirtyPiece make_dirty_piece(const Position& child, const Move& move, int captured_piece);

private:
    friend class NnueEvalState;

    explicit NnueModel(std::unique_ptr<NnueV3Parameters> v3,
                       AlignedBuffer<std::int16_t> ft_bias,
                       AlignedBuffer<std::int16_t> ft_weights,
                       AlignedBuffer<std::int32_t> psqt_weights,
                       std::uint32_t content_crc32);
    static std::shared_ptr<const NnueModel> create_v3_with_crc(NnueV3Parameters parameters,
                                                               std::uint32_t crc,
                                                               bool use_provided_crc,
                                                               std::string& error);

    void prefetch_feature(int feature) const noexcept;
    void refresh_side_raw(const Position& position, Color perspective,
                          std::int16_t* dst_ft, std::int32_t* dst_psqt) const;
    void refresh_side_finny(const Position& position, Color perspective,
                            std::int16_t* dst_ft, std::int32_t* dst_psqt,
                            std::int16_t* entry_ft, std::int32_t* entry_psqt,
                            NnueRefreshBoard& entry) const;
    void apply_delta_raw(const std::int16_t* src_ft, const std::int32_t* src_psqt,
                         std::int16_t* dst_ft, std::int32_t* dst_psqt,
                         const int* added, int n_add, const int* removed, int n_sub) const;
    static void collect_dirty_delta(const DirtyPiece& dirty, Color perspective,
                                    int* added, int& n_add, int* removed, int& n_sub);
    void ft_update_inplace(std::int16_t* ft, std::int32_t* psqt,
                           const int* added, int n_add, const int* removed, int n_sub,
                           std::int16_t* ft_copy) const;
    nnue_kernels::FeatureWeights feature_weights() const noexcept;
    nnue_kernels::LayerWeights layer_weights(int bucket) const noexcept;
    using ForwardKernel = std::int32_t (*)(const nnue_kernels::LayerWeights&, const std::int16_t*, const std::int16_t*);
    int evaluate_with(ForwardKernel forward, const Position& position,
                      const std::int16_t* black_ft, const std::int32_t* black_psqt,
                      const std::int16_t* white_ft, const std::int32_t* white_psqt) const;
    int evaluate_raw(const Position& position, const std::int16_t* black_ft, const std::int32_t* black_psqt,
                     const std::int16_t* white_ft, const std::int32_t* white_psqt) const;
    int evaluate_scalar_raw(const Position& position, const std::int16_t* black_ft, const std::int32_t* black_psqt,
                            const std::int16_t* white_ft, const std::int32_t* white_psqt) const;

    std::unique_ptr<NnueV3Parameters> v3_;
    std::uint32_t content_crc32_ = 0;
    bool use_avx2_ = nnue_kernels::avx2_supported();
    AlignedBuffer<std::int16_t> v3_ft_bias_;
    AlignedBuffer<std::int16_t> v3_ft_weights_;
    AlignedBuffer<std::int32_t> v3_psqt_weights_;
    std::array<AlignedBuffer<std::int8_t>, kNnueV3Buckets> v3_fc1_packed_;
    // fc1 の積和を 16 bit のまま何かたまりまで足しても桁あふれしないか（6・4・1、読み込み時に確かめる）。
    std::array<int, kNnueV3Buckets> v3_fc1_group_{};
    std::array<AlignedBuffer<std::int8_t>, kNnueV3Buckets> v3_fc2_packed_;
};

// 探索の手順（ply ごと）に沿って実 l1_half 幅の 64B アラインバッファと Finny キャッシュを
// 管理するコンパクトな遅延評価状態。null move はコピーせず親スロット参照（エイリアス）で処理する。
class NnueEvalState {
public:
    void reset(std::shared_ptr<const NnueModel> model);
    bool active() const { return model_ != nullptr; }
    bool is_v3() const { return model_ != nullptr; }

    void refresh(const Position& position, int ply);
    void enter_root_child(const Position& root, const Position& child, const Move& move, int captured);
    void push_move(const Position& child, const Move& move, int captured, int ply);
    void push_dirty(const DirtyPiece& dirty, int ply);
    void push_null(int ply);
    int evaluate(const Position& position, int ply);

    // テスト用: 指定 ply を解決して内部バッファへの参照でスカラー比較を可能にする。
    int evaluate_scalar(const Position& position, int ply);

private:
    struct SlotMeta {
        std::array<int, 2> king_square{{-1, -1}};
        std::array<bool, 2> computed{{false, false}};
        bool is_null = false;
        int alias_ply = -1;  // null move 時にコピーを省く参照元 ply
        std::uint64_t position_key = 0;
        DirtyPiece dirty{};
    };

    void allocate_for_l1(int l1_half);
    void invalidate_all();
    int resolve_alias_ply(int ply) const;
    void ensure_computed(const Position& position, int ply);

    std::int16_t* slot_ft(int ply, int side) noexcept {
        return stack_ft_.data() + (static_cast<std::size_t>(ply) * 2 + static_cast<std::size_t>(side)) * l1_half_;
    }
    const std::int16_t* slot_ft(int ply, int side) const noexcept {
        return stack_ft_.data() + (static_cast<std::size_t>(ply) * 2 + static_cast<std::size_t>(side)) * l1_half_;
    }
    std::int32_t* slot_psqt(int ply, int side) noexcept {
        return stack_psqt_.data() +
               (static_cast<std::size_t>(ply) * 2 + static_cast<std::size_t>(side)) * kNnueV3Buckets;
    }
    const std::int32_t* slot_psqt(int ply, int side) const noexcept {
        return stack_psqt_.data() +
               (static_cast<std::size_t>(ply) * 2 + static_cast<std::size_t>(side)) * kNnueV3Buckets;
    }
    std::int16_t* finny_ft(int side, int bucket) noexcept {
        return finny_ft_.data() +
               (static_cast<std::size_t>(side) * kNnueV3KingBuckets + static_cast<std::size_t>(bucket)) * l1_half_;
    }
    std::int32_t* finny_psqt(int side, int bucket) noexcept {
        return finny_psqt_.data() +
               (static_cast<std::size_t>(side) * kNnueV3KingBuckets + static_cast<std::size_t>(bucket)) * kNnueV3Buckets;
    }
    NnueRefreshBoard& finny_meta(int side, int bucket) noexcept {
        return finny_meta_[static_cast<std::size_t>(side) * kNnueV3KingBuckets + static_cast<std::size_t>(bucket)];
    }

    std::shared_ptr<const NnueModel> model_;
    std::uint32_t model_crc32_ = 0;
    int l1_half_ = 0;
    std::vector<SlotMeta> slots_;
    AlignedBuffer<std::int16_t> stack_ft_;
    AlignedBuffer<std::int32_t> stack_psqt_;
    std::vector<NnueRefreshBoard> finny_meta_;
    AlignedBuffer<std::int16_t> finny_ft_;
    AlignedBuffer<std::int32_t> finny_psqt_;
};

using NnueStack = NnueEvalState;

}  // namespace shogi

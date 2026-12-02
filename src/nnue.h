#pragma once

#include "types.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shogi {
class Position;

// Legacy v1/v2 constants (HalfKP-style single hidden layer, kept for 100% backward compatibility).
constexpr int kNnueHidden = 32;
constexpr int kNnueMaxHidden = 512;
constexpr int kNnueFeaturesPerKing = 26 * 81 + 76;
constexpr int kNnueFeatureCount = 82 * kNnueFeaturesPerKing;
constexpr int kNnueOutputScale = 4096;
constexpr int kNnueActivationMax = 127;

// NNUE v3 constants: HalfKA_hm (horizontally mirrored own king + enemy king)
// -> FT(104098 -> l1_half) + Pairwise ClippedReLU -> FC1(l1_half -> 32)
// -> FC2(32 -> 32) -> FC3(32 -> 1) x 8 phase buckets + Direct PSQT(104098 -> 8).
constexpr int kNnueV3KingBuckets = 46;  // 9 ranks x 5 mirrored files + 1 missing-king bucket
constexpr int kNnueV3FeaturesPerKing = 27 * 81 + 76;  // 13 own + 13 enemy + 1 enemy king + 76 hand
constexpr int kNnueV3FeatureCount = kNnueV3KingBuckets * kNnueV3FeaturesPerKing;  // 104,098
constexpr int kNnueV3MinL1 = 64;
constexpr int kNnueV3DefaultL1 = 256;
constexpr int kNnueV3MaxL1 = 1024;
constexpr int kNnueV3L2 = 32;
constexpr int kNnueV3MaxL2 = 64;
constexpr int kNnueV3L3 = 32;
constexpr int kNnueV3Buckets = 8;
constexpr int kNnueV3FtScale = 128;
constexpr int kNnueV3WeightScale = 64;
constexpr int kNnueV3PsqtScale = 128;
constexpr int kNnueV3Fc3Divisor = kNnueV3FtScale * kNnueV3WeightScale;  // 8192

enum class NnueV3Activation : int {
    PairwiseCReLU = 0,  // SHIDNN01 v3: fc1_in = l1_half (256+256 for l1_half=512)
    SCReLU = 1,         // SHIDNN01 v4: fc1_in = 2 * l1_half (512+512 for l1_half=512)
};

struct alignas(64) NnueAccumulator {
    // Legacy v1/v2 accumulator values.
    std::array<std::array<std::int32_t, kNnueMaxHidden>, 2> values{};
    // NNUE v3 feature transformer and direct PSQT accumulators.
    alignas(64) std::array<std::array<std::int16_t, kNnueV3MaxL1>, 2> v3_ft{};
    alignas(32) std::array<std::array<std::int32_t, kNnueV3Buckets>, 2> v3_psqt{};
    std::array<int, 2> king_square{{-1, -1}};
    std::uint64_t position_key = 0;

    // Lazy update state for NNUE v3.
    std::array<bool, 2> v3_computed{{false, false}};
    bool v3_null_move = false;
    Move v3_dirty_move{};
    std::int8_t v3_dirty_captured = 0;
    std::int8_t v3_dirty_landed = 0;
    std::int8_t v3_dirty_mover = 0;
    std::uint8_t v3_dirty_hand_after = 0;
};

struct NnueFinnyEntry {
    alignas(32) std::array<std::int16_t, kNnueV3MaxL1> ft{};
    alignas(32) std::array<std::int32_t, kNnueV3Buckets> psqt{};
    std::array<std::int8_t, kSquareCount> board{};
    std::array<std::array<std::uint8_t, 8>, 2> hands{};
    bool initialized = false;
};

struct NnueFinnyCache {
    const class NnueModel* model_ptr = nullptr;
    std::array<std::array<NnueFinnyEntry, kSquareCount + 1>, 2> entries{};
    void reset(const class NnueModel* model);
};

struct NnueParameters {
    int hidden = kNnueHidden;
    std::array<std::int32_t, kNnueMaxHidden> bias{};
    std::vector<std::int16_t> input_weights;
    std::array<std::int16_t, kNnueMaxHidden> output_weights{};
    int tempo = 12;
};

struct NnueV3BucketParameters {
    std::vector<std::int32_t> fc1_bias = std::vector<std::int32_t>(kNnueV3L2, 0);
    std::vector<std::int8_t> fc1_weights;  // [l2 * fc1_in], clamped [-127, 127]
    std::array<std::int32_t, kNnueV3L3> fc2_bias{};
    std::vector<std::int8_t> fc2_weights = std::vector<std::int8_t>(kNnueV3L3 * kNnueV3L2, 0);  // [32 * l2], clamped [-127, 127]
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

class NnueModel {
public:
    static std::shared_ptr<const NnueModel> load(const std::string& path, std::string& error);
    static std::shared_ptr<const NnueModel> create(NnueParameters parameters, std::string& error);
    static std::shared_ptr<const NnueModel> create_v3(NnueV3Parameters parameters, std::string& error);
    bool save(const std::string& path, std::string& error) const;

    bool is_v3() const { return v3_ != nullptr; }
    int hidden_size() const { return v3_ ? v3_->l1_half : parameters_.hidden; }

    void copy_accumulator(const NnueAccumulator& parent, NnueAccumulator& child) const;
    void refresh(const Position& position, NnueAccumulator& accumulator,
                 NnueFinnyCache* finny = nullptr) const;
    void update(const Position& after, const Move& move, int captured_piece,
                const NnueAccumulator& parent, NnueAccumulator& child,
                NnueFinnyCache* finny = nullptr) const;
    void update(const Position& before, const Move& move, const Position& after,
                const NnueAccumulator& parent, NnueAccumulator& child,
                NnueFinnyCache* finny = nullptr) const;

    // Lazy accumulator helpers for NNUE v3 search paths.
    void mark_dirty(const Position& child, const Move& move, int captured_piece,
                    NnueAccumulator& child_acc) const;
    void mark_null(const NnueAccumulator& parent_acc, NnueAccumulator& child_acc) const;
    void ensure_v3(const Position& position, NnueAccumulator* stack, int ply,
                   NnueFinnyCache* finny = nullptr) const;

    int evaluate(const Position& position, const NnueAccumulator& accumulator) const;
    // Reference scalar evaluator for NNUE v3 (used to assert bit-exact parity with AVX2).
    int evaluate_v3_scalar(const Position& position, const NnueAccumulator& accumulator) const;

    static std::vector<int> active_features(const Position& position, Color perspective);
    static std::vector<int> active_features_v3(const Position& position, Color perspective);
    static int v3_bucket(const Position& position);
    static int v3_king_bucket(int king_square, Color perspective, bool& mirror);
    static int v3_board_feature(int king_square, Color perspective, int piece, int square);
    static int v3_hand_feature(int king_square, Color perspective, Color owner, PieceType piece, int slot);

private:
    explicit NnueModel(NnueParameters parameters);
    explicit NnueModel(std::unique_ptr<NnueV3Parameters> v3);

    void refresh_side(const Position& position, Color perspective, NnueAccumulator& accumulator) const;
    void add_feature(std::array<std::int32_t, kNnueMaxHidden>& values, int feature, int sign) const;

    void refresh_side_v3(const Position& position, Color perspective,
                         NnueAccumulator& accumulator, NnueFinnyCache* finny) const;
    void apply_v3_delta_side(const NnueAccumulator& src, NnueAccumulator& dst, int side,
                             const int* added, int n_add, const int* removed, int n_sub) const;
    void collect_v3_dirty_delta(const NnueAccumulator& acc, Color perspective,
                                int* added, int& n_add, int* removed, int& n_sub) const;

    NnueParameters parameters_;
    std::unique_ptr<NnueV3Parameters> v3_;
    std::array<std::vector<std::int8_t>, kNnueV3Buckets> v3_fc1_packed_;
    std::array<std::vector<std::int8_t>, kNnueV3Buckets> v3_fc2_packed_;
    std::array<const std::int8_t*, kNnueV3Buckets> v3_fc1_ptr_{};
    std::array<const std::int8_t*, kNnueV3Buckets> v3_fc2_ptr_{};
};
}  // namespace shogi

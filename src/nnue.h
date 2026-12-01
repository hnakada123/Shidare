#pragma once

#include "types.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shogi {
class Position;

// Shared king-conditioned transform, evaluated from both players' perspectives.
// Squares and piece colors are rotated for White. Captured pieces have unary
// hand features; promoted board pieces have distinct features.
constexpr int kNnueHidden = 32;
constexpr int kNnueMaxHidden = 512;
constexpr int kNnueFeaturesPerKing = 26 * 81 + 76;
constexpr int kNnueFeatureCount = 82 * kNnueFeaturesPerKing;
constexpr int kNnueOutputScale = 4096;
constexpr int kNnueActivationMax = 127;

struct NnueAccumulator {
    std::array<std::array<std::int32_t, kNnueMaxHidden>, 2> values{};
    std::array<int, 2> king_square{{-1, -1}};
    std::uint64_t position_key = 0;
};

struct NnueParameters {
    int hidden = kNnueHidden;
    std::array<std::int32_t, kNnueMaxHidden> bias{};
    std::vector<std::int16_t> input_weights;
    std::array<std::int16_t, kNnueMaxHidden> output_weights{};
    int tempo = 12;
};

class NnueModel {
public:
    static std::shared_ptr<const NnueModel> load(const std::string& path, std::string& error);
    static std::shared_ptr<const NnueModel> create(NnueParameters parameters, std::string& error);
    bool save(const std::string& path, std::string& error) const;
    int hidden_size() const { return parameters_.hidden; }
    void copy_accumulator(const NnueAccumulator& parent, NnueAccumulator& child) const;
    void refresh(const Position& position, NnueAccumulator& accumulator) const;
    void update(const Position& after, const Move& move, int captured_piece,
                const NnueAccumulator& parent, NnueAccumulator& child) const;
    void update(const Position& before, const Move& move, const Position& after,
                const NnueAccumulator& parent, NnueAccumulator& child) const;
    int evaluate(const Position& position, const NnueAccumulator& accumulator) const;
    static std::vector<int> active_features(const Position& position, Color perspective);

private:
    explicit NnueModel(NnueParameters parameters);
    void refresh_side(const Position& position, Color perspective, NnueAccumulator& accumulator) const;
    void add_feature(std::array<std::int32_t, kNnueMaxHidden>& values, int feature, int sign) const;
    NnueParameters parameters_;
};
}  // namespace shogi

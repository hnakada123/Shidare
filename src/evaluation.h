#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <cstdint>

namespace shogi {

class Position;
class NnueModel;

inline constexpr std::size_t kEvaluationFeatureCount = 10;
inline constexpr std::array<const char*, kEvaluationFeatureCount> kEvaluationFeatureNames = {
    "material", "piece_square", "mobility", "camp", "hanging", "rook_confinement",
    "hand_bonus", "king_safety", "check", "tempo",
};
using EvaluationFeatures = std::array<int, kEvaluationFeatureCount>;
using EvaluationWeights = std::array<double, kEvaluationFeatureCount>;
inline constexpr EvaluationWeights kDefaultEvaluationWeights = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
// Components are in centipawns from Black's perspective, including signed tempo.
EvaluationFeatures extract_evaluation_features(const Position& position);
EvaluationWeights get_evaluation_weights();
bool set_evaluation_weights(const EvaluationWeights& weights, std::string* error = nullptr);
bool load_evaluation_weights(const std::string& path, std::string& error);
void reset_evaluation_weights();

// 手番側から見た静的評価。終局判定と確定スコアの値域への制限は探索側で行う。
int evaluate_position(const Position& position);
int evaluate_handcrafted_position(const Position& position);
int evaluate_handcrafted_position(const Position& position,
                                  const EvaluationWeights& weights,
                                  bool default_weights = false);
// 0: initial development, 256: close contact/endgame. Unlike material totals,
// advancement and pieces in hand change during an ordinary shogi game.
int evaluation_progress(const Position& position);
void set_nnue_model(std::shared_ptr<const NnueModel> model);
std::shared_ptr<const NnueModel> get_nnue_model();
std::uint64_t get_evaluation_generation();

}  // namespace shogi

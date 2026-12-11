#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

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
// 各成分が 0 以上 4 以下の有限値か。
bool validate_evaluation_weights(const EvaluationWeights& weights, std::string* error = nullptr);
// SHIDARE_HCE 1 形式の重みファイルを読む（値の範囲は検査しない）。
bool read_evaluation_weights(const std::filesystem::path& path, EvaluationWeights& weights, std::string& error);

// 手番側から見た手作り評価。終局判定と確定スコアの値域への制限は探索側で行う。
int evaluate_handcrafted_position(const Position& position,
                                  const EvaluationWeights& weights,
                                  bool default_weights = false);
// 既定の重みによる手作り評価。
int evaluate_handcrafted_position(const Position& position);
// 0: initial development, 256: close contact/endgame.
int evaluation_progress(const Position& position);

// 評価関数の設定: NNUE モデル（なければ手作り評価）と手作り評価の重み。
// id() は既定 HCE=0、カスタム HCE=重みの内容ハッシュ、NNUE=モデルの CRC32 由来ハッシュの決定論的識別子。
class Evaluator {
public:
    const std::shared_ptr<const NnueModel>& nnue_model() const { return nnue_model_; }
    const EvaluationWeights& weights() const { return weights_; }
    bool default_weights() const { return weights_ == kDefaultEvaluationWeights; }
    std::uint64_t id() const { return id_; }

    void set_nnue_model(std::shared_ptr<const NnueModel> model);
    // 不正な重みは拒否し、設定を変えない。
    bool set_weights(const EvaluationWeights& weights, std::string* error = nullptr);
    bool load_weights(const std::filesystem::path& path, std::string& error);
    void reset_weights();

    // 手番側から見た静的評価。NNUE があれば NNUE、なければ手作り評価。
    int evaluate(const Position& position) const;
    int evaluate_handcrafted(const Position& position) const;

private:
    void recompute_id();

    std::shared_ptr<const NnueModel> nnue_model_;
    EvaluationWeights weights_ = kDefaultEvaluationWeights;
    std::uint64_t id_ = 0;
};

}  // namespace shogi

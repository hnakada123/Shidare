#include "search_eval.h"
#include "position.h"

#include <algorithm>

namespace shogi {

namespace {

int clamp_static(int score) {
    return std::clamp(score, -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
}

}  // namespace

void SearchEvaluator::configure(const Evaluator& evaluator) {
    evaluator_ = evaluator;
    nnue_.reset(evaluator_.nnue_model());
    if (nnue_.active()) return;
    const auto id = evaluator_.id();
    if (cache_.empty()) {
        cache_.resize(kCacheSize);
        cache_evaluator_id_ = id;
        cache_generation_ = 1;
    } else if (cache_evaluator_id_ != id) {
        cache_evaluator_id_ = id;
        if (++cache_generation_ == 0) {
            for (auto& entry : cache_) entry.generation = 0;
            cache_generation_ = 1;
        }
    }
}

int SearchEvaluator::evaluate_position(const Position& position) const {
    return clamp_static(evaluator_.evaluate(position));
}

int SearchEvaluator::evaluate(const Position& position, int ply, int* out_rg_beta) {
    if (out_rg_beta) *out_rg_beta = 0;
    if (nnue_.active()) return clamp_static(nnue_.evaluate(position, ply, out_rg_beta));
    const std::uint64_t key = position.position_key();
    auto& entry = cache_[key & (kCacheSize - 1)];
    if (entry.generation == cache_generation_ && entry.key == key) return entry.score;
    const int score = clamp_static(evaluator_.evaluate_handcrafted(position));
    entry.key = key;
    entry.score = score;
    entry.generation = cache_generation_;
    return score;
}

int SearchEvaluator::evaluate_flipped(const Position& position, int ply) {
    if (nnue_.active()) return clamp_static(nnue_.evaluate_flipped(position, ply));
    return 0;
}

void SearchEvaluator::refresh(const Position& position, int ply) {
    if (nnue_.active()) nnue_.refresh(position, ply);
}

void SearchEvaluator::enter_root_child(const Position& root, const Position& child, const Move& move,
                                       int captured) {
    if (nnue_.active()) nnue_.enter_root_child(root, child, move, captured);
}

void SearchEvaluator::push_move(const Position& child, const Move& move, int captured, int ply) {
    if (nnue_.active()) nnue_.push_move(child, move, captured, ply);
}

void SearchEvaluator::push_null(int ply) {
    if (nnue_.active()) nnue_.push_null(ply);
}

}  // namespace shogi

#pragma once

// 診断用探索（静止探索末端トレース・学習用局面サンプリング）。
// Search 本体（置換表・ワーカースレッド群）から独立し、Evaluator のみを受け取る。

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "evaluation.h"
#include "position.h"
#include "search.h"

namespace shogi {

struct QsearchResult {
    int score_cp = 0;        // root side-to-move perspective
    int leaf_score_cp = 0;   // leaf side-to-move perspective
    std::vector<std::string> pv;
    std::string leaf_sfen;
    std::string reason;
    bool leaf_in_check = false;
    bool terminal = false;
    bool complete = false;
    std::uint64_t nodes = 0;
};

struct EvaluationSample {
    std::string sfen;
    int score_cp = 0;
    int ply = 0;
    std::vector<std::string> moves;  // legal path from the supplied root
};

struct EvaluationSamples {
    std::vector<EvaluationSample> positions;
    std::uint64_t nodes = 0;
    std::uint64_t eligible_positions = 0;
};

QsearchResult diagnose_qsearch_leaf(const Evaluator& evaluator,
                                    const Position& root,
                                    const SearchOptions& options,
                                    std::atomic_bool& stop,
                                    int max_qply = 12);

EvaluationSamples sample_search_positions(const Evaluator& evaluator,
                                          const Position& root,
                                          const SearchOptions& options,
                                          std::atomic_bool& stop,
                                          std::size_t limit = 64,
                                          std::uint64_t seed = 1);

}  // namespace shogi

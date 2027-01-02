#pragma once

// ルート探索協調層（反復深化・Aspiration Window・MultiPV・ルート分割並列・Lazy SMP・並列詰み確認）。
// Search（search.cpp）のライフサイクル管理からルート探索アルゴリズムを分離する。

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "evaluation.h"
#include "position.h"
#include "search.h"

namespace shogi {

class ParallelTeam;
class SearchWorker;
class TranspositionTable;
class TsumeDfpnSearch;

struct RootMove {
    CompactMove move{};
    int order_score = 0;
    int score = -kInfinity;
    ScoreBound bound = ScoreBound::Upper;
    std::string pv;
    std::size_t worker_index = 0;
    std::uint64_t nodes = 0;
};

struct AspirationWindow {
    int alpha = -kInfinity;
    int beta = kInfinity;
    int delta = 1;

    bool contains(int score) const { return score > alpha && score < beta; }
    void widen(int best_score);
};

struct RootSearchContext {
    const Evaluator& evaluator;
    TranspositionTable& tt;
    std::vector<std::unique_ptr<SearchWorker>>& workers;
    std::unique_ptr<ParallelTeam>& team;
    std::unique_ptr<TsumeDfpnSearch>& mate_dfpn;
    std::size_t& mate_dfpn_hash_mb;
};

SearchResult run_root_search(RootSearchContext& context,
                             const Position& root,
                             const SearchOptions& requested,
                             std::atomic_bool& stop,
                             const std::function<void(const SearchInfo&)>& on_info);

}  // namespace shogi

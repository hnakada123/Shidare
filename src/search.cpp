// 通常探索の入口（Search のライフサイクル・置換表・ワーカー群所有・棋力制限）。
// ルート探索アルゴリズムは search_root.cpp、ノード探索は search_worker.cpp が担う。

#include "search.h"

#include <algorithm>
#include <memory>

#include "parallel.h"
#include "search_root.h"
#include "search_worker.h"
#include "transposition.h"
#include "tsume_dfpn.h"

namespace shogi {

void SearchOptions::apply_strength_limit() {
    if (!limit_strength) return;
    strength = std::clamp(strength, kMinStrength, kMaxStrength);
    const int level = strength <= 0 ? std::min(strength, -1) - kMinStrength
                                    : strength - kMinStrength - 1;
    std::uint64_t budget = std::uint64_t{256} << (level / 2);
    if (level % 2 != 0) budget = budget * 3 / 2;
    max_depth = std::min(max_depth, 1 + level / 3);
    node_limit = node_limit == 0 ? budget : std::min(node_limit, budget);
}

Search::Search(std::size_t hash_size_mb)
    : tt_(std::make_unique<TranspositionTable>(hash_size_mb)) {
    ensure_workers(1);
}

Search::Search(Evaluator evaluator, std::size_t hash_size_mb)
    : evaluator_(std::move(evaluator)),
      tt_(std::make_unique<TranspositionTable>(hash_size_mb)) {
    ensure_workers(1);
}

Search::~Search() = default;

std::size_t Search::hash_size_mb() const {
    return tt_->size_mb();
}

bool Search::set_hash_size_mb(std::size_t hash_size_mb) {
    mate_dfpn_.reset();
    mate_dfpn_hash_mb_ = 0;
    return tt_->resize_mb(hash_size_mb);
}

bool Search::clear_hash() {
    if (mate_dfpn_) mate_dfpn_->reset_conclusions();
    return tt_->clear();
}

void Search::ensure_workers(std::size_t count) {
    while (workers_.size() < count) workers_.push_back(std::make_unique<SearchWorker>());
}

void Search::clear_learning() {
    for (auto& w : workers_) {
        if (w) w->clear_learning();
    }
}

SearchResult Search::find_best_move(const Position& root,
                                    const SearchOptions& options,
                                    std::atomic_bool& stop,
                                    const std::function<void(const SearchInfo&)>& on_info) {
    RootSearchContext context{evaluator_, *tt_, workers_, team_, mate_dfpn_, mate_dfpn_hash_mb_};
    return run_root_search(context, root, options, stop, on_info);
}

}  // namespace shogi

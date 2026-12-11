#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "evaluation.h"
#include "parallel.h"
#include "position.h"
#include "search_params.h"
#include "time_manager.h"

namespace shogi {

class TranspositionTable;
class SearchWorker;

struct SearchOptions {
    static constexpr int kMinStrength = -15;
    static constexpr int kMaxStrength = 6;
    static constexpr int kDefaultStrength = 1;

    int max_depth = kMaxDepth;
    int time_limit_ms = 0;  // soft allocation (movetime uses this as a hard limit)
    int hard_time_limit_ms = 0;
    bool adaptive_time = false;
    bool byoyomi_only = false;
    // Zero until ponderhit; monotonic-clock nanoseconds afterwards.
    std::shared_ptr<std::atomic<std::int64_t>> ponder_hit_time;
    bool infinite = false;
    bool ponder = false;
    std::uint64_t node_limit = 0;
    int multi_pv = 1;
    int threads = 1;
    int moves_to_go = 0;
    bool restrict_searchmoves = false;
    std::vector<std::string> searchmoves;
    bool show_currline = false;
    bool show_refutations = false;
    int aspiration_min_depth = 3;
    // nullopt のときは評価関数別の既定幅（HCE=30, NNUE=45）を使う。明示指定 30 を上書きしない。
    std::optional<int> aspiration_window_cp;
    bool use_state_space_time = true;
    bool use_reverse_futility = true;
    bool use_null_move = true;
    bool use_qsearch_pruning = true;
    bool limit_strength = false;
    int strength = kDefaultStrength;

    void apply_strength_limit();

    TimeBudget time_budget() const {
        return TimeBudget{time_limit_ms, hard_time_limit_ms, adaptive_time, byoyomi_only,
                          infinite, ponder, use_state_space_time, ponder_hit_time};
    }

    // TimeManager::start(options, t) との後方互換を維持しつつ循環依存を断つ暗黙変換。
    operator TimeBudget() const { return time_budget(); }
};

enum class ScoreBound { Exact, Lower, Upper };

// Completed root scouts may only bound a move from above. Such a result
// cannot replace a sibling that actually improved the shared alpha.
inline bool prefer_root_score(int score, ScoreBound bound, int best_score, ScoreBound best_bound) {
    const bool proven = bound != ScoreBound::Upper;
    const bool best_proven = best_bound != ScoreBound::Upper;
    return (proven && !best_proven) || (proven == best_proven && score > best_score);
}

struct SearchInfo {
    int depth = 0;
    int seldepth = 0;
    int score_cp = 0;
    bool has_score = true;
    ScoreBound score_bound = ScoreBound::Exact;
    std::uint64_t nodes = 0;
    int elapsed_ms = 0;
    int multipv = 1;
    bool show_multipv = false;
    int hashfull_permille = 0;
    std::string current_move;
    int current_move_number = 0;
    int cpuload_permille = -1;
    std::vector<std::string> current_lines;
    std::vector<std::string> refutations;
    std::string pv;
};

struct SearchResult {
    Move best_move;
    bool has_best_move = false;
    TerminalStatus terminal;
    int score_cp = 0;
    int completed_depth = 0;
    std::uint64_t nodes = 0;
    int elapsed_ms = 0;
    int hashfull_permille = 0;
    std::string pv;
};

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

// 通常探索の入口。評価関数・置換表・統一ワーカー群 workers_[0..N-1] を所有する。
class Search {
public:
    static constexpr std::size_t kDefaultHashMb = 16;

    explicit Search(std::size_t hash_size_mb = kDefaultHashMb);
    explicit Search(Evaluator evaluator, std::size_t hash_size_mb = kDefaultHashMb);
    ~Search();
    Search(const Search&) = delete;
    Search& operator=(const Search&) = delete;

    void set_evaluator(Evaluator evaluator) { evaluator_ = std::move(evaluator); }
    const Evaluator& evaluator() const { return evaluator_; }

    std::size_t hash_size_mb() const;
    bool set_hash_size_mb(std::size_t hash_size_mb);
    bool clear_hash();

    static std::optional<int> mate_distance(int score) { return shogi::mate_distance(score); }
    static bool is_decisive_score(int score) { return shogi::is_decisive_score(score); }

    void clear_learning();
    QsearchResult qsearch_leaf(const Position& root, const SearchOptions& options,
                              std::atomic_bool& stop, int max_qply = 12);
    EvaluationSamples sample_qsearch_positions(const Position& root, const SearchOptions& options,
                                               std::atomic_bool& stop, std::size_t limit = 64,
                                               std::uint64_t seed = 1);

    SearchResult find_best_move(const Position& root,
                                const SearchOptions& options,
                                std::atomic_bool& stop,
                                const std::function<void(const SearchInfo&)>& on_info);

private:
    class RootSearchController;

    TranspositionTable& active_tt() const;
    void ensure_workers(std::size_t count);

    Evaluator evaluator_;
    std::unique_ptr<TranspositionTable> tt_;
    // workers_[0] がメインスレッド、workers_[1..N-1] が補助ワーカー。
    std::vector<std::unique_ptr<SearchWorker>> workers_;
    std::unique_ptr<ParallelTeam> team_;
};

}  // namespace shogi

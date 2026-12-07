#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "position.h"
#include "parallel.h"
#include "evaluation.h"
#include "time_manager.h"

namespace shogi {

class SharedTranspositionTable;
class TsumeDfpnSearch;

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
    int aspiration_window_cp = 30;
    bool use_move_hints = false;
    bool use_endgame_mate_probe = false;
    bool use_precision_correction = false;
    bool use_state_space_time = true;
    bool use_replica_tempering = false;
    bool use_eligibility_history = false;
    bool use_free_energy_root = false;
    bool use_rg_pruning = false;
    bool use_percolation_pruning = false;
    bool use_tempo_pruning = false;
    bool use_phase_gain_schedule = false;
    bool use_reverse_futility = true;
    bool use_null_move = true;
    bool use_qsearch_pruning = true;
    bool limit_strength = false;
    int strength = kDefaultStrength;

    void apply_strength_limit();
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

class SearchWorker;

// 通常探索の入口。設定（評価関数・置換表）と、探索をまたいで再利用するワーカー群を持つ。
// 1 回の探索の段取りは search.cpp の Search::Run、ノード探索は search_worker.h の SearchWorker にある。
class Search {
public:
    Search();
    explicit Search(Evaluator evaluator);
    ~Search();
    Search(const Search&) = delete;
    Search& operator=(const Search&) = delete;

    // 次の探索から使う評価関数。探索中には呼ばない。
    void set_evaluator(Evaluator evaluator) { evaluator_ = std::move(evaluator); }
    const Evaluator& evaluator() const { return evaluator_; }

    static std::size_t hash_size_mb();
    static bool set_hash_size_mb(std::size_t hash_size_mb);
    // 共有置換表を容量そのままで空にする。評価関数や探索設定の変更時に使う。
    static bool clear_hash();
    // この探索器だけが使う置換表（0 なら共有の置換表に戻す）。
    bool set_private_hash_mb(std::size_t hash_size_mb);
    // 詰みの評価値なら、詰みまでの手数（負なら詰まされる）。
    static std::optional<int> mate_distance(int score);
    // 詰み・宣言勝ちなど、局面の評価ではなく勝敗が決まったことを表す評価値か。
    static bool is_decisive_score(int score);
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
    class Run;

    SharedTranspositionTable& active_tt() const;
    // ワーカーを count 個以上用意する（ワーカー 0 は主ワーカーとは別）。
    void ensure_workers(std::size_t count);

    Evaluator evaluator_;
    std::unique_ptr<SharedTranspositionTable> own_tt_;
    // 単一スレッドの探索、Lazy SMP の主スレッド、診断を担う。履歴表は探索をまたいで引き継ぐ。
    std::unique_ptr<SearchWorker> main_;
    // 複数スレッド時のワーカー。根の手の分担（MultiPV など）では 0 番から、Lazy SMP では 1 番から使う。
    std::vector<std::unique_ptr<SearchWorker>> workers_;
    std::unique_ptr<ParallelTeam> team_;
    // 終盤の短予算詰み確認で再利用する小型 df-pn 探索器（必要時のみ遅延確保）。
    std::unique_ptr<TsumeDfpnSearch> endgame_dfpn_;
};

}  // namespace shogi

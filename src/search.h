#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "position.h"
#include "parallel.h"
#include "evaluation.h"
#include "nnue.h"
#include "transposition.h"

namespace shogi {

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

class Search {
public:
    static std::size_t hash_size_mb();
    static bool set_hash_size_mb(std::size_t hash_size_mb);
    bool set_private_hash_mb(std::size_t hash_size_mb);
    static std::optional<int> mate_distance(int score);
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
    static constexpr int kHistoryFromBuckets = kSquareCount + kHandPieceKinds;

    struct Progress {
        std::atomic_int next_ms{1000};
        std::mutex mutex;
        std::function<void(const SearchInfo&)> callback;
        Position root;
        int threads = 1;
        double cpu_start = 0;
        std::vector<std::string> lines;
        std::vector<std::string> refutations;
    };

    struct RootMove {
        Move move;
        int order_score = 0;
        int score = -kInfinity;
        ScoreBound bound = ScoreBound::Upper;
        std::string pv;
        std::size_t worker_index = 0;
        std::uint64_t nodes = 0;
    };

    struct OrderedMove {
        Move move;
        int score = 0;
        int see = 0;
        int history = 0;
    };

    std::atomic_bool* stop_ = nullptr;
    const std::atomic_bool* local_stop_ = nullptr;
    std::atomic<std::uint64_t>* shared_nodes_ = nullptr;
    SearchOptions options_{};
    std::chrono::steady_clock::time_point start_time_{};
    std::uint64_t nodes_ = 0;
    std::uint8_t tt_generation_ = 0;
    std::uint64_t tt_key_salt_ = 0;
    bool aborted_ = false;
    std::uint64_t pending_nodes_ = 0;
    std::uint64_t next_time_check_ = 0;
    int seldepth_ = 0;
    int iteration_depth_ = 0;
    std::string current_move_;
    int current_move_number_ = 0;
    std::size_t worker_index_ = 0;
    int current_ply_ = 0;
    int next_line_ms_ = 0;
    std::array<Move, kMaxDepth + 1> current_path_{};
    std::array<bool, kMaxDepth + 1> current_quiet_{};
    std::array<std::uint64_t, kMaxDepth + 1> pawn_keys_{};
    std::shared_ptr<Progress> progress_;
    std::unique_ptr<ParallelTeam> team_;
    std::vector<std::unique_ptr<Search>> workers_;
    std::unique_ptr<SharedTranspositionTable> own_tt_;
    SharedTranspositionTable& active_tt() const;
    const std::atomic_size_t* mate_cutoff_ = nullptr;
    std::size_t mate_index_ = 0;
    std::uint64_t mate_probe_node_limit_ = 0;
    int mate_probe_time_limit_ms_ = 0;
    std::array<std::array<Move, 2>, kMaxDepth> killer_moves_{};
    std::array<std::array<std::array<int, kSquareCount>, kHistoryFromBuckets>, 2> history_{};
    std::array<std::array<std::array<std::int16_t, kSquareCount>, 15>, 2> piece_to_history_{};
    static constexpr std::size_t kPawnHistBuckets = 64;
    std::vector<std::int16_t> pawn_history_;

    class MovePicker;
    std::array<std::vector<Move>, kMaxDepth + 1> move_buffers_;
    std::array<std::vector<Move>, kMaxDepth + 1> check_buffers_;
    std::vector<Move> mate3_checks_;
    std::vector<Move> mate3_evasions_;
    std::vector<Move> mate3_reply_checks_;
    std::array<std::vector<OrderedMove>, kMaxDepth + 1> bad_capture_buffers_;
    std::array<std::vector<Move>, kMaxDepth + 1> tried_quiet_buffers_;
    std::array<std::vector<std::pair<Move, int>>, kMaxDepth + 1> tried_capture_buffers_;
    std::array<std::vector<OrderedMove>, kMaxDepth + 1> ordered_buffers_;
    std::array<int, kMaxDepth + 1> static_evals_{};
    static constexpr std::size_t kContBuckets = 64;
    static constexpr std::size_t kContRowStride = 15 * kSquareCount;
    std::vector<std::int16_t> continuation_;
    std::vector<std::int16_t> followup_;
    std::vector<std::int16_t> followup4_;
    std::array<std::array<std::array<std::array<std::int16_t, kSquareCount>, kHistoryFromBuckets>, 4>, 2> low_ply_history_{};
    int smp_completed_depth_ = 0;
    Move smp_best_move_{};
    int smp_best_score_ = -kInfinity;
    std::array<std::atomic_int, kMaxDepth + 1>* smp_depth_counts_ = nullptr;
    std::size_t smp_worker_count_ = 1;
    static constexpr std::size_t kCorrSize = 16384;
    static constexpr std::size_t kKingCorrSize = kSquareCount * kSquareCount;
    std::array<std::array<std::int16_t, kCorrSize>, 2> pawn_corr_{};
    std::array<std::array<std::array<std::int16_t, kCorrSize>, 2>, 2> non_pawn_corr_{};
    std::array<std::array<std::int16_t, kCorrSize>, 2> cont_corr_{};
    std::array<std::array<std::int16_t, kKingCorrSize>, 2> king_corr_{};
    std::array<std::array<std::array<Move, kSquareCount>, 15>, 2> countermoves_{};
    std::array<std::array<std::array<std::array<std::int16_t, 15>, kSquareCount>, 15>, 2> capture_history_{};
    bool repetition_hit_ = false;
    struct EvalCacheEntry {
        std::uint64_t key = 0;
        std::int32_t score = 0;
        std::uint32_t generation = 0;
    };
    static constexpr std::size_t kEvalCacheSize = 16384;
    mutable std::vector<EvalCacheEntry> eval_cache_;
    std::uint64_t eval_cache_eval_gen_ = 0;
    std::uint32_t eval_cache_gen_ = 0;
    EvaluationWeights eval_weights_{kDefaultEvaluationWeights};
    bool default_eval_weights_ = true;
    std::shared_ptr<const NnueModel> nnue_model_;
    // Allocate only for NNUE; larger models must not enlarge each HCE worker's stack.
    mutable std::vector<NnueAccumulator> accumulators_;
    mutable std::unique_ptr<NnueFinnyCache> finny_cache_;
    struct QsearchTrace {
        std::array<std::vector<Move>, kMaxDepth + 1> pv;
        bool horizon_reached = false;
        int max_qply = 12;
    };
    // Allocated only for diagnostics. Ordinary search does not build qsearch PVs.
    std::unique_ptr<QsearchTrace> qsearch_trace_;
    struct SampleState {
        Position root;
        std::mt19937_64 rng;
        std::size_t limit = 64;
        EvaluationSamples result;
    };
    std::unique_ptr<SampleState> sample_state_;
    void sample_qsearch_position(const Position& position, int score, int ply);
    int negamax(Position& position, int depth, int ply, int alpha, int beta,
                bool allow_null = true, bool cut_node = false, Move excluded_move = Move{});
    int quiescence(Position& position, int ply, int alpha, int beta, int qply = 0);
    bool mate_in_one(Position& position, Move* mating_move = nullptr,
                     std::vector<Move>* checks_buffer = nullptr);
    int mate_in_three(Position& position, int ply, Move* mating_move = nullptr);
    int evaluate(const Position& position) const;
    int evaluate_at(const Position& position, int ply) const;
    void update_accumulator(const Position& child, const Move& move, int captured, int ply);
    int hard_time_limit() const;
    int elapsed_ms() const;
    int thinking_ms() const;
    bool should_stop();
    int move_order_score(const Position& position,
                         const Move& move,
                         int ply,
                         const Move& tt_move,
                         int* see_score = nullptr) const;
    std::vector<OrderedMove> score_moves(const Position& position,
                                         const std::vector<Move>& moves,
                                         int ply,
                                         const Move& tt_move) const;
    bool is_quiet(const Position& position, const Move& move) const;
    bool can_try_null_move(const Position& position, int depth, int beta) const;
    bool has_non_pawn_material(const Position& position, Color color) const;
    bool find_forced_mate(const Position& position, int max_ply, std::vector<Move>& pv);
    bool find_forced_mate_parallel(const Position& position, int max_ply,
                                  std::vector<Move>& pv, std::size_t worker_count);
    void run_smp_helper(const Position& root, const std::vector<Move>& legal_moves,
                        Move initial_best, int max_depth);
    bool mate_search_attack(Position& position, int remaining_ply, std::vector<Move>* pv);
    bool mate_search_defense(Position& position, int remaining_ply, std::vector<Move>* pv);
    void record_killer(int ply, const Move& move);
    void record_countermove(Color color, const Move& move, int ply);
    Move countermove_for(Color color, int ply) const;
    void record_history(Color color, std::uint64_t pawn_key, const Move& move, int bonus, int ply);
    void record_capture_history(Color color, const Move& move, int captured, int bonus);
    int capture_history_score(Color color, const Move& move, int captured) const;
    int continuation_score(Color color, const Move& move, int ply) const;
    std::size_t continuation_bucket(Color color, int ply, int back) const;
    std::size_t continuation_index(Color color, const Move& move, int ply, int back) const;
    std::size_t cont_corr_index(int ply) const;
    int eval_correction(const Position& position, int ply) const;
    void update_correction(const Position& position, int ply, int depth, int diff);
    const std::vector<OrderedMove>& ordered_moves(const Position& position,
        const std::vector<Move>& moves, int ply, const Move& tt_move);
    std::vector<OrderedMove>& fill_scored_moves(const Position& position,
        const std::vector<Move>& moves, int ply, const Move& tt_move);
    std::vector<OrderedMove>& fill_quiescence_moves(const Position& position,
        const std::vector<Move>& moves, int ply, const Move& tt_move, bool in_check);
    int history_score(Color color, std::uint64_t pawn_key, const Move& move) const;
    void reset_state(const SearchOptions& options,
                     std::atomic_bool& stop,
                     std::chrono::steady_clock::time_point start_time,
                     std::atomic<std::uint64_t>* shared_nodes,
                     std::uint8_t tt_generation);
    void count_node();
    void flush_nodes();
    std::uint64_t current_nodes() const;
    int search_root_move(const Position& root, const Move& root_move, int depth, int alpha, int beta);
    void begin_root_move(const Position& root, const Move& move, std::size_t index);
    void publish_line(bool idle = false);
    void record_refutation(const Position& root, const Move& move, int depth, std::size_t index);
    void emit_info(SearchInfo info, bool details = false);
    int hashfull_permille() const;
    std::string format_pv(const Position& root, const std::vector<Move>& moves) const;
    std::string build_pv(const Position& root, const Move& root_move, int max_length) const;
    std::uint64_t search_tt_key(const Position& position, bool repeated_in_history = false) const;
    void store_tt(std::uint64_t key,
                  int depth,
                  int ply,
                  int score,
                  int alpha,
                  int beta,
                  const Move& best_move,
                  int static_eval = 32767,
                  bool tt_pv = false);
};

}  // namespace shogi

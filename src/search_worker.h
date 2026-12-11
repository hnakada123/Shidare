#pragma once

// 探索の内部実装。Search（search.h）と search_worker.cpp / search.cpp だけが使う。
//
//   SearchStack   … プライごとの探索状態（StateInfo・excluded_move・killers・static_eval・saw_repetition）
//   SearchShared  … 1 回の探索の共有状態（TimeManager・単一停止フラグ・ワーカー別ノードカウンタ・進捗通知）
//   SearchWorker  … スレッドごとの探索状態（履歴表・NNUE 評価状態・プライ別作業バッファ）とノード探索

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "mate_prober.h"
#include "move_picker.h"
#include "position.h"
#include "search.h"
#include "search_eval.h"
#include "search_histories.h"
#include "search_params.h"
#include "time_manager.h"
#include "transposition.h"

namespace shogi {

inline std::uint64_t mix_search_salt(std::uint64_t value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

const std::array<std::array<int, 256>, 64>& lmr_table();

inline int pv_length(int depth, int score) {
    return std::max(depth, std::abs(mate_distance(score).value_or(0)));
}

// 1 プライ分の探索スタック（SearchStack* ss で渡し、singular 探索や千日手フラグの破壊を構造的に防ぐ）。
struct SearchStack {
    StateInfo state{};
    CompactMove current_move{};
    CompactMove excluded_move{};
    std::array<CompactMove, 2> killers{};
    std::uint64_t pawn_key = 0;
    int static_eval = kTtNoEval;
    int ply = 0;
    bool quiet = false;
    bool in_check = false;
    bool tt_pv = false;
    bool saw_repetition = false;
};

struct alignas(64) WorkerNodeSlot {
    std::atomic<std::uint64_t> nodes{0};
};

// 探索中の読み筋と反駁手順の通知（全ワーカーで共有）。
struct SearchProgress {
    std::atomic_int next_ms{1000};
    std::mutex mutex;
    std::function<void(const SearchInfo&)> callback;
    Position root;
    int threads = 1;
    double cpu_start = 0;
    std::vector<std::string> lines;
    std::vector<std::string> refutations;
};

// 1 回の探索の間だけ存在し、全ワーカーが参照する共有状態（TimeManager は協調器のみが所有）。
struct SearchShared {
    explicit SearchShared(const std::atomic_bool& stop_request) : stop(&stop_request) {
        for (auto& count : completed_depths) count.store(0, std::memory_order_relaxed);
    }
    SearchShared(const SearchShared&) = delete;
    SearchShared& operator=(const SearchShared&) = delete;

    std::uint64_t total_nodes() const {
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i < worker_count; ++i) {
            sum += worker_nodes[i].nodes.load(std::memory_order_relaxed);
        }
        return sum;
    }

    const std::atomic_bool* stop = nullptr;
    // worker 0 や協調器が時間・ノード上限・完了時に立てる単一の停止フラグ。
    std::atomic_bool stop_search{false};
    TimeManager time;
    bool lazy_smp = false;
    bool split_mode = false;
    bool exact_node_budget = false;
    std::size_t worker_count = 1;
    std::array<WorkerNodeSlot, 128> worker_nodes{};
    std::array<std::atomic_int, kMaxDepth + 1> completed_depths;
    SearchProgress* progress = nullptr;
};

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

class SearchWorker {
public:
    static constexpr std::size_t kStackOffset = 4;  // ss - 4 への安全な参照用パディング
    static constexpr std::size_t kStackSize = kMaxDepth + kStackOffset + 8;

    struct StartParams {
        const SearchOptions* options = nullptr;
        const Evaluator* evaluator = nullptr;
        TranspositionTable* tt = nullptr;
        SearchShared* shared = nullptr;
        std::uint8_t tt_generation = 0;
        std::uint64_t tt_key_salt = 0;
        std::size_t worker_index = 0;
    };

    struct CompletedIteration {
        int depth = 0;
        CompactMove best_move{};
        int score = -kInfinity;
    };

    SearchWorker();

    void start(const StartParams& params);
    void finish();

    static std::uint64_t base_key_salt(const Evaluator& evaluator, const SearchOptions& options);

    void clear_learning() { hist_.clear(); }
    const SearchHistories& histories() const { return hist_; }
    void set_histories(const SearchHistories& histories) { hist_ = histories; }

    bool aborted() const { return aborted_; }
    void mark_aborted() { aborted_ = true; }
    void clear_aborted() { aborted_ = false; }
    int seldepth() const { return seldepth_; }
    void merge_seldepth(int depth) { seldepth_ = std::max(seldepth_, depth); }
    void set_iteration_depth(int depth) { iteration_depth_ = depth; }
    void set_root_static_eval(int eval) { root_stack()->static_eval = eval; }
    int root_static_eval() const { return root_stack()->static_eval; }
    std::uint64_t local_nodes() const { return nodes_; }
    void flush_nodes();
    std::uint64_t current_nodes() const;
    const SearchEvaluator& eval() const { return eval_; }
    const CompletedIteration& lazy_result() const { return lazy_result_; }
    void set_lazy_result(CompletedIteration result) { lazy_result_ = result; }

    void set_mate_probe_limits(std::uint64_t node_limit, int time_limit_ms);
    void clear_mate_probe();
    void set_mate_cutoff(const std::atomic_size_t* cutoff, std::size_t index);
    void restart_time_checks() { next_time_check_ = 0; }

    void count_node();
    bool should_stop();
    int hashfull_permille() const;
    void emit_info(SearchInfo info, bool details = false);
    void begin_root_move(const Position& root, CompactMove move, std::size_t index);
    void publish_line(bool idle = false);
    void record_refutation(const Position& root, CompactMove move, int depth, std::size_t index);

    // ルート探索用ユーティリティ
    void prepare_root(const Position& root);
    int evaluate_position(const Position& position) const { return eval_.evaluate_position(position); }
    int move_order_score(const Position& position, CompactMove move, CompactMove tt_move) const;
    CompactMove root_tt_move(const Position& root) const;
    AspirationWindow make_aspiration_window(int depth, int completed_depth, int previous_score,
                                            int extra_width) const;
    int search_root_move(Position& work_pos, CompactMove root_move, int depth, int alpha, int beta);
    void store_root_result(const Position& root, int depth, int score, CompactMove best_move);

    // 詰み確認（MateProber への接続）
    MateProbeHooks make_mate_hooks(bool report_root = false);
    bool mate_in_one(Position& position, CompactMove* mating_move = nullptr);
    bool find_forced_mate(const Position& position, int max_ply, std::vector<Move>& pv);
    bool mate_search_defense(Position& position, int remaining_ply, int ply, CompactMove prev_move,
                             std::vector<Move>* pv);

    // 読み筋整形
    std::string format_pv(const Position& root, const std::vector<Move>& moves) const;
    std::string build_pv(const Position& root, CompactMove root_move, int max_length) const;

private:
    struct PlyScratch {
        MovePickerScratch picker;
        MoveList tried_quiets;
        std::array<std::pair<CompactMove, int>, MoveList::kCapacity> tried_captures;
    };

    struct NodePolicy {
        bool apply_eval_correction = true;
        bool learn_eval_correction = true;
        bool probe_mate3 = true;
    };

    struct TTProbeResult {
        bool hit = false;
        bool cutoff = false;
        int cutoff_score = 0;
        int tt_score = 0;
        CompactMove tt_move{};
        CompactTTEntry entry{};
    };

    SearchStack* root_stack() { return &stack_[kStackOffset]; }
    const SearchStack* root_stack() const { return &stack_[kStackOffset]; }

    // 分解された negamax ステップ
    int negamax(Position& position, SearchStack* ss, int depth, int alpha, int beta,
                bool allow_null, bool cut_node);
    TTProbeResult probe_tt(std::uint64_t key, int depth, int ply, int alpha, int beta,
                           bool pv_node, bool has_excluded) const;
    bool try_static_pruning(Position& position, SearchStack* ss, int depth, int alpha, int beta,
                            int eval, int raw_static_eval, std::uint64_t key,
                            bool pv_node, bool improving, bool tt_pv, int& out_score);
    bool try_null_move(Position& position, SearchStack* ss, int depth, int beta, int eval,
                       bool cut_node, const TTProbeResult& tt_res,
                       bool& mate_threat, int& out_score);
    bool try_probcut(Position& position, SearchStack* ss, int depth, int beta, int corrected_eval,
                     bool cut_node, std::uint64_t key, const TTProbeResult& tt_res, int& out_score);
    int compute_extension(Position& position, SearchStack* ss, int depth, int beta,
                          CompactMove move, bool pv_node, bool cut_node, bool single_evasion,
                          const TTProbeResult& tt_res, bool& multi_cut, int& multi_cut_score);
    int compute_lmr(int depth, int new_depth, std::size_t move_index, CompactMove move,
                    int captured, int move_see, int check_see, int full_lmr_r,
                    bool in_check, bool pv_node, bool cut_node, bool tt_pv,
                    bool improving, bool quiet_candidate, bool gives_check,
                    Color mover) const;
    void update_cutoff_stats(Color mover, SearchStack* ss, int depth, CompactMove move,
                             int captured, bool quiet,
                             const MoveList& tried_quiets,
                             const std::array<std::pair<CompactMove, int>, MoveList::kCapacity>& tried_captures,
                             std::size_t tried_cap_count);

    int quiescence(Position& position, SearchStack* ss, int alpha, int beta, int qply = 0);

    void record_killer(SearchStack* ss, CompactMove move);
    std::uint64_t tt_key(const Position& position, bool repeated_in_history = false) const;
    void store_tt(std::uint64_t key, int depth, int ply, int score, int alpha, int beta,
                  CompactMove best_move, int static_eval = kTtNoEval, bool tt_pv = false);

    SearchOptions options_{};
    SearchShared* shared_ = nullptr;
    TranspositionTable* tt_ = nullptr;
    NodePolicy policy_{};
    std::uint8_t tt_generation_ = 0;
    std::uint64_t tt_key_salt_ = 0;
    std::size_t worker_index_ = 0;

    // ノード数と停止判定（ワーカー固有キャッシュラインへ出力し共有競合を排除）
    std::uint64_t nodes_ = 0;
    std::uint64_t next_node_flush_ = 0;
    std::uint64_t next_time_check_ = 0;
    bool aborted_ = false;
    std::uint64_t mate_probe_node_limit_ = 0;
    int mate_probe_time_limit_ms_ = 0;
    const std::atomic_size_t* mate_cutoff_ = nullptr;
    std::size_t mate_index_ = 0;

    // 現在の探索進捗
    int seldepth_ = 0;
    int iteration_depth_ = 0;
    int current_ply_ = 0;
    int next_line_ms_ = 0;
    std::string current_move_;
    int current_move_number_ = 0;

    // 探索スタック・履歴表・NNUE 評価・事前確保スクラッチ
    std::array<SearchStack, kStackSize> stack_{};
    SearchHistories hist_{};
    SearchEvaluator eval_{};
    std::vector<PlyScratch> ply_scratch_;
    std::vector<PlyScratch> singular_scratch_;
    CompletedIteration lazy_result_{};
};

}  // namespace shogi

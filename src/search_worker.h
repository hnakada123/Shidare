#pragma once

// 探索の内部実装。Search（search.h）だけが使う。
//
//   SearchShared  … 1 回の探索の間だけ存在し、全ワーカーが参照する共有状態
//   SearchWorker  … スレッドごとの探索状態（履歴表・評価の作業領域など）とノード探索
//
// 根での反復深化の部品（手の並べ替え・aspiration window・根の PVS）は search_root.cpp、
// スレッド構成・詰みの事前確認・Lazy SMP の投票は search.cpp の Search::Run にある。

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
#include <utility>
#include <vector>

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

// 終局（詰み以外の確定勝敗を含む）の評価値。
int terminal_score(const TerminalStatus& status, int ply);
// 深さと手順数から LMR の削減量（1024 倍）を引く表。
const std::array<std::array<int, 256>, 64>& lmr_table();
// 読み筋を表示する長さ。詰みなら詰みまでの手数を含める。
int pv_length(int depth, int score);

struct RootMove;
// 前回の反復で各手に費やしたノード数を、次の反復の並べ替えに使うため記録する。
void record_root_nodes(std::vector<std::uint64_t>& previous_nodes, const std::vector<Move>& legal_moves,
                       const std::vector<RootMove>& root_moves);

// 探索中の読み筋と反駁手順の通知。全ワーカーで共有する。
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

// 1 回の探索（find_best_move・qsearch_leaf）の間だけ存在し、全ワーカーが参照する共有状態。
struct SearchShared {
    explicit SearchShared(const std::atomic_bool& stop_request) : stop(&stop_request) {
        for (auto& count : completed_depths) count.store(0, std::memory_order_relaxed);
    }
    SearchShared(const SearchShared&) = delete;
    SearchShared& operator=(const SearchShared&) = delete;

    const std::atomic_bool* stop;
    // Lazy SMP で主ワーカーが反復を終えたら補助ワーカーを止める。
    std::atomic_bool helpers_stop{false};
    // 複数ワーカー時のノード総数（各ワーカーが一定数ずつまとめて加える）。
    std::atomic<std::uint64_t> nodes{0};
    // Lazy SMP 中か。深さごとに反復を終えたワーカー数を数え、補助ワーカーの深さ選択に使う。
    bool lazy_smp = false;
    std::array<std::atomic_int, kMaxDepth + 1> completed_depths;
    std::size_t worker_count = 1;
    // レプリカ交換法（Parallel Tempering）: 主ワーカーの最新状態と高温レプリカからの発見チャネル。
    std::atomic_int main_best_score{-kInfinity};
    std::atomic_int main_completed_depth{0};
    std::atomic<std::uint32_t> main_best_move_bits{0};
    struct ReplicaDiscovery {
        std::mutex mutex;
        std::atomic<std::uint64_t> seq{0};
        Move root_move{};
        int score = -kInfinity;
        int depth = 0;
        std::array<Move, 6> pv_moves{};
        std::array<Color, 6> pv_colors{};
        int pv_len = 0;
    } replica_discovery;
    // 診断（qsearch_leaf）では通知しないので null。
    SearchProgress* progress = nullptr;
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

// 根の手を一通り探索した結果。
struct RootPass {
    bool found = false;
    int best_score = -kInfinity;
    std::size_t best_index = 0;
    Move best_move;
};

// 前回の評価値を中心にした探索窓。外れたら外れた側へ広げる。
struct AspirationWindow {
    int alpha = -kInfinity;
    int beta = kInfinity;
    int delta = 1;

    bool contains(int score) const { return score > alpha && score < beta; }
    void widen(int best_score);
};

struct OrderedMove {
    Move move;
    int score = 0;
    int see = 0;
    int history = 0;
};

class SearchWorker {
public:
    // 探索 1 回分の設定。
    struct StartParams {
        const SearchOptions* options = nullptr;
        const Evaluator* evaluator = nullptr;
        SharedTranspositionTable* tt = nullptr;
        SearchShared* shared = nullptr;
        std::chrono::steady_clock::time_point start_time;
        std::uint8_t tt_generation = 0;
        std::uint64_t tt_key_salt = 0;
        std::size_t worker_index = 0;
        // 複数ワーカーで探索するときは共有のノード数へ数える。
        bool count_shared_nodes = false;
    };

    // 探索開始時に呼ぶ。履歴表を減衰させ、探索ごとの状態を初期化する。
    void start(const StartParams& params);
    // 探索終了時に呼ぶ。共有状態への参照を外す（共有状態は呼び出し側のスタックにある）。
    void finish();
    // 置換表のキーに混ぜる値。評価関数と枝刈り設定が違う探索の結果を混ぜない。
    static std::uint64_t base_key_salt(const Evaluator& evaluator, const SearchOptions& options);

    void clear_learning() { hist_.clear(); }
    const SearchHistories& histories() const { return hist_; }
    void set_histories(const SearchHistories& histories) { hist_ = histories; }

    // --- 状態の参照と更新（Search::Run から使う） ---
    bool aborted() const { return aborted_; }
    void mark_aborted() { aborted_ = true; }
    void clear_aborted() { aborted_ = false; }
    int seldepth() const { return seldepth_; }
    void merge_seldepth(int depth) { seldepth_ = std::max(seldepth_, depth); }
    void set_iteration_depth(int depth) { iteration_depth_ = depth; }
    void set_root_static_eval(int eval) { static_evals_[0] = eval; }
    int root_static_eval() const { return static_evals_[0]; }
    std::uint64_t local_nodes() const { return nodes_; }
    std::uint64_t take_local_nodes() { return std::exchange(nodes_, 0); }
    void add_local_nodes(std::uint64_t nodes) { nodes_ += nodes; }
    std::uint64_t pending_nodes() const { return pending_nodes_; }
    void set_count_shared_nodes(bool shared);
    void set_lazy_helper(bool helper) { lazy_helper_ = helper; }
    void configure_replica_temp(std::size_t worker_count);
    void publish_replica_discovery(const Position& root, const Move& move, int score, int depth);
    void consume_replica_discovery(const Position& root);
    TimeManager& time_mut() { return time_; }
    const TimeManager& time() const { return time_; }
    const SearchEvaluator& eval() const { return eval_; }

    // 詰みの事前確認だけに使う局所的な打ち切り。
    void set_mate_probe_limits(std::uint64_t node_limit, int time_limit_ms);
    void clear_mate_probe();
    // 並列詰み探索で、より前の手が詰みと分かったらこの手の探索を打ち切る。
    void set_mate_cutoff(const std::atomic_size_t* cutoff, std::size_t index);
    void restart_time_checks() { next_time_check_ = 0; }

    // Lazy SMP の補助ワーカーが最後に完了した反復。
    struct CompletedIteration {
        int depth = 0;
        Move best_move;
        int score = -kInfinity;
        int temp_band = 0;
    };
    const CompletedIteration& lazy_result() const { return lazy_result_; }

    // 局面サンプリング（診断）。設定中は静的評価を置換表から流用しない。
    void begin_sampling(const Position& root, std::size_t limit, std::uint64_t seed);
    EvaluationSamples end_sampling();
    // 静止探索の読み筋の記録（診断）。
    QsearchResult trace_quiescence(const Position& root, int max_qply);

    // --- ノード数・停止・通知 ---
    void count_node();
    void flush_nodes();
    std::uint64_t current_nodes() const;
    bool should_stop();
    int hashfull_permille() const;
    void emit_info(SearchInfo info, bool details = false);
    void begin_root_move(const Position& root, const Move& move, std::size_t index);
    void publish_line(bool idle = false);
    void record_refutation(const Position& root, const Move& move, int depth, std::size_t index);

    // --- 評価・手の並べ替え ---
    int evaluate_position(const Position& position) const { return eval_.evaluate_position(position); }
    int move_order_score(const Position& position, const Move& move, int ply, const Move& tt_move,
                         int* see_score = nullptr) const;

    // --- 根の探索（search_root.cpp） ---
    Move root_tt_move(const Position& root) const;
    std::vector<RootMove> order_root_moves(const Position& root, const std::vector<Move>& legal_moves,
                                           const Move& previous_best,
                                           const std::vector<std::uint64_t>& previous_nodes,
                                           bool diversify) const;
    AspirationWindow aspiration_window(int depth, int completed_depth, int previous_score,
                                       int extra_width) const;
    int search_root_move(const Position& root, const Move& root_move, int depth, int alpha, int beta);
    // 根の手のヘルムホルツ自由エネルギー（F = U - TS）のエントロピー項 TS を cp 単位で見積もる。
    int root_move_entropy_bonus(const Position& root, const Move& move);
    // 1 手目を全窓、残りを null window で探索する（初手以外は根でも LMR をかける）。
    RootPass search_root_pvs(const Position& root, std::vector<RootMove>& root_moves, int depth,
                             int alpha, int beta);
    // MultiPV 用に全手を全窓で探索する。
    RootPass search_root_multipv(const Position& root, std::vector<RootMove>& root_moves, int depth);
    void store_root_result(const Position& root, int depth, int score, const Move& best_move);
    // Lazy SMP の補助ワーカーの反復深化。深さをずらし、手順を少し揺らして主ワーカーと別の木を読む。
    void run_lazy_helper(const Position& root, const std::vector<Move>& legal_moves, Move initial_best,
                         int max_depth);

    // --- 詰み ---
    bool mate_in_one(Position& position, Move* mating_move = nullptr,
                     std::vector<Move>* checks_buffer = nullptr);
    bool find_forced_mate(const Position& position, int max_ply, std::vector<Move>& pv);
    bool mate_search_defense(Position& position, int remaining_ply, int ply, std::vector<Move>* pv);
    std::vector<OrderedMove> score_moves(const Position& position, const std::vector<Move>& moves,
                                         int ply, const Move& tt_move) const;
    void order_mate_checks(const Position& position, const std::vector<Move>& checks,
                           int ply, std::vector<OrderedMove>& out) const;
    void order_mate_evasions(const Position& position, const std::vector<Move>& evasions,
                             std::vector<OrderedMove>& out) const;

    // --- 読み筋 ---
    std::string format_pv(const Position& root, const std::vector<Move>& moves) const;
    std::string build_pv(const Position& root, const Move& root_move, int max_length) const;

private:
    class MovePicker;

    // 探索 1 回ごとに決まる、ノードでの振る舞いの切り替え。
    struct NodePolicy {
        // 静的評価を置換表から流用せず毎回計算する（局面サンプリングの再現性のため）。
        bool exact_static_eval = false;
        // 静的評価を補正表で補正する（サンプリングと棋力制限では補正しない）。
        bool apply_eval_correction = true;
        // 探索結果で補正表を更新する（上に加え、初手制限時も更新しない）。
        bool learn_eval_correction = true;
        // 深さ 1 で 3 手詰めを確かめる。
        bool probe_mate3 = true;
    };

    // ply ごとの作業領域。探索中の確保を避けるため探索をまたいで再利用する。
    struct PlyBuffers {
        std::vector<Move> moves;
        std::vector<Move> checks;
        std::vector<OrderedMove> ordered;
        std::vector<OrderedMove> bad_captures;
        std::vector<Move> tried_quiets;
        std::vector<std::pair<Move, int>> tried_captures;
    };

    struct QsearchTrace {
        std::array<std::vector<Move>, kMaxDepth + 1> pv;
        bool horizon_reached = false;
        int max_qply = kMaxQuiescencePly;
    };

    struct SampleState {
        Position root;
        std::mt19937_64 rng;
        std::size_t limit = 64;
        EvaluationSamples result;
    };

    int negamax(Position& position, int depth, int ply, int alpha, int beta,
                bool allow_null = true, bool cut_node = false, Move excluded_move = Move{});
    template <bool Trace>
    int quiescence(Position& position, int ply, int alpha, int beta, int qply = 0);
    int mate_in_three(Position& position, int ply, Move* mating_move = nullptr);
    bool mate_search_attack(Position& position, int remaining_ply, int ply, std::vector<Move>* pv);
    void sample_qsearch_position(const Position& position, int score, int ply);

    void record_killer(int ply, const Move& move);
    void record_countermove(Color color, const Move& move, int ply);
    Move countermove_for(Color color, int ply) const;
    void record_history(Color color, std::uint64_t pawn_key, const Move& move, int bonus, int ply);
    void record_capture_history(Color color, const Move& move, int captured, int bonus);
    int capture_history_score(Color color, const Move& move, int captured) const;
    int history_score(Color color, std::uint64_t pawn_key, const Move& move) const;
    int continuation_score(Color color, const Move& move, int ply) const;
    std::size_t continuation_bucket(Color color, int ply, int back) const;
    std::size_t cont_corr_index(int ply) const;
    int eval_correction(const Position& position, int ply, int* precision_rfp_scale = nullptr) const;
    void update_correction(const Position& position, int ply, int depth, int diff);
    std::vector<OrderedMove>& fill_scored_moves(const Position& position, const std::vector<Move>& moves,
                                                int ply, const Move& tt_move);
    std::vector<OrderedMove>& fill_quiescence_moves(const Position& position, const std::vector<Move>& moves,
                                                    int ply, const Move& tt_move, bool in_check);

    // 置換表のキー（探索ごとの salt を混ぜた値）。probe と store は必ずこれを使う。
    std::uint64_t tt_key(const Position& position, bool repeated_in_history = false) const;
    // 局面だけで引く「手の候補」表のキー。
    std::uint64_t hint_key(const Position& position) const { return position.position_key() ^ tt_key_salt_; }
    void store_tt(std::uint64_t key, int depth, int ply, int score, int alpha, int beta,
                  const Move& best_move, int static_eval = kTtNoEval, bool tt_pv = false);

    // 探索 1 回分の設定と共有状態
    SearchOptions options_{};
    SearchShared* shared_ = nullptr;
    SharedTranspositionTable* tt_ = nullptr;
    TimeManager time_;
    NodePolicy policy_;
    std::uint8_t tt_generation_ = 0;
    std::uint64_t tt_key_salt_ = 0;
    std::size_t worker_index_ = 0;
    bool count_shared_nodes_ = false;
    bool lazy_helper_ = false;
    struct ReplicaTemp {
        int lmr_delta = 0;
        int rfp_scale = 256;
        int lmp_scale = 256;
        int see_scale = 256;
        int null_red_adj = 0;
        int asp_extra = 0;
        int temp_band = 0;  // -1=cold+, 0=baseline, 1=warm, 2=hot
    } replica_temp_{};
    std::uint64_t seen_replica_seq_ = 0;
    Move replica_hint_move_{};

    // ノード数と停止判定
    std::uint64_t nodes_ = 0;
    std::uint64_t pending_nodes_ = 0;
    std::uint64_t next_time_check_ = 0;
    bool aborted_ = false;
    std::uint64_t mate_probe_node_limit_ = 0;
    int mate_probe_time_limit_ms_ = 0;
    const std::atomic_size_t* mate_cutoff_ = nullptr;
    std::size_t mate_index_ = 0;

    // 現在の読み筋（通知と履歴表の文脈に使う）
    int seldepth_ = 0;
    int iteration_depth_ = 0;
    int current_ply_ = 0;
    int next_line_ms_ = 0;
    std::string current_move_;
    int current_move_number_ = 0;
    std::array<Move, kMaxDepth + 1> current_path_{};
    std::array<bool, kMaxDepth + 1> current_quiet_{};
    std::array<std::uint64_t, kMaxDepth + 1> pawn_keys_{};
    std::array<int, kMaxDepth + 1> static_evals_{};
    bool repetition_hit_ = false;

    // 探索をまたいで引き継ぐ学習表と作業領域
    std::array<std::array<Move, 2>, kMaxDepth> killer_moves_{};
    SearchHistories hist_;
    SearchEvaluator eval_;
    std::array<PlyBuffers, kMaxDepth + 1> buffers_;
    std::vector<Move> mate3_checks_;
    std::vector<Move> mate3_evasions_;
    std::vector<Move> mate3_reply_checks_;
    CompletedIteration lazy_result_;

    // 診断用（通常の探索では null）
    std::unique_ptr<QsearchTrace> qsearch_trace_;
    std::unique_ptr<SampleState> sample_state_;
};

}  // namespace shogi

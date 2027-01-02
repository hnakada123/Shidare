#pragma once

// df-pn 探索のコア実行コンテキスト・フラット子ノードアリーナ・RAII フレームスタック。

#include "position.h"
#include "tsume_board_table.h"
#include "tsume_proof_shared.h"
#include "tsume_proof_store.h"
#include "tsume_proof_table.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace shogi::tsume_internal {

using Clock = std::chrono::steady_clock;

// df-pn の終了理由（壁時計推測に頼らず exhausted を正確に判定する）
enum class DfpnTermination : std::uint8_t {
    None = 0,
    Solved,
    Cancelled,
    Timeout,
    NodeLimit,
    TableOrDepthLimit,
};

// ワーカー単位で永続する探索設定（ジョブ間で変更しない）
struct DfpnConfig {
    bool keep_conclusions_across_solves = false;
    bool use_settle_prev_pn_prior = true;
    std::uint32_t unguarded_drop_penalty = 2;
    bool use_learned_order = false;
    int margin_div = 2;
    std::uint64_t tie_break_seed = 0;
    int attack_pn_variant = 0;  // 0: Standard, 1: NearKing, 2: Tactical, 3: Uniform
    int pigou_depth_limit = 64;
    std::uint32_t pigou_mult = 2;
    std::uint32_t pigou_add = 4;
};

// 1 回の solve 呼び出しに閉じた要求パラメータ
struct SolveRequest {
    int max_plies = -1;
    int time_limit_ms = 0;
    std::uint64_t node_limit = 0;
    bool want_line = false;
    bool direct_bounded = false;
    int known_no_mate_plies = 0;
    bool verify_min_length = true;
    const std::vector<Move>* excluded_root_moves = nullptr;
};

// 1 回の solve 呼び出しに閉じた観測・並列連携フック（呼び出し元スタックに置き、手動 null クリア不要）
struct SolveObserver {
    tsume_proof::StopGroup stops{};
    std::atomic<std::uint64_t>* shared_nodes = nullptr;
    std::uint64_t shared_node_limit = 0;
    std::atomic<int>* progress_depth = nullptr;
    std::atomic<int>* progress_hashfull = nullptr;
    std::atomic<int>* progress_best_plies = nullptr;
    std::atomic<int>* shared_best_plies = nullptr;
    tsume_proof::CongestionTable* congestion = nullptr;
    tsume_proof::SharedProofStore* shared_store = nullptr;
    tsume_proof::UnifiedBoardTable* board_table = nullptr;
    tsume_proof::LiveBoardTable* live_board_table = nullptr;
    int worker_index = 0;
    int worker_count = 1;
};

// 1 回の run_at() に渡すクエリ（excluded_root_moves 適用有無を型レベルで明示し内層漏洩を防止）
struct SolveQuery {
    const Position* start_pos = nullptr;
    int max_plies = tsume_proof::kUnlimited;
    Clock::time_point deadline = Clock::time_point::max();
    bool from_settle = false;
    bool apply_root_exclusions = false;
    std::uint64_t local_node_limit = 0;  // > 0 ならこの run_at のみノード上限を適用
    bool sub_search = false;             // true なら部分局面探索用の独立 run_tag を使う
};

// 1 回の run_at() の結果
struct CoreRunResult {
    enum class Status : std::uint8_t {
        NoMate,
        Mate,
        TooLong,
        Unknown,
        Cancelled,
    };

    Status status = Status::Unknown;
    int plies = 0;
    CompactMove move{};
};

// フラットアリーナ内のコンパクトな子ノード（56 バイト、CompactMove 内包、稀な Dependencies は別プール参照）
struct ChildNode {
    static constexpr std::uint32_t kNoDep = 0;
    static constexpr std::uint8_t kFlagLimited = 1U << 0;
    static constexpr std::uint8_t kFlagUnvisitedCheck = 1U << 1;
    static constexpr std::uint8_t kFlagExactEst = 1U << 2;

    std::uint64_t key = 0;
    tsume_proof::Site site{};
    tsume_proof::Numbers numbers{};
    tsume_proof::Hand conclusion_hand{};  // pn == 0 なら証明駒、dn == 0 なら反証駒
    CompactMove move{};
    std::uint32_t dep_index = kNoDep;
    std::uint16_t length = 0;
    std::int16_t check_priority = 0;
    std::uint16_t min_dist = 0xFFFF;
    std::uint8_t flags = 0;

    bool limited() const noexcept { return (flags & kFlagLimited) != 0; }
    void set_limited(bool v) noexcept {
        if (v) flags |= kFlagLimited;
        else flags &= static_cast<std::uint8_t>(~kFlagLimited);
    }
    bool unvisited_check() const noexcept { return (flags & kFlagUnvisitedCheck) != 0; }
    void set_unvisited_check(bool v) noexcept {
        if (v) flags |= kFlagUnvisitedCheck;
        else flags &= static_cast<std::uint8_t>(~kFlagUnvisitedCheck);
    }
    bool exact_est() const noexcept { return (flags & kFlagExactEst) != 0; }
    void set_exact_est(bool v) noexcept {
        if (v) flags |= kFlagExactEst;
        else flags &= static_cast<std::uint8_t>(~kFlagExactEst);
    }
};

struct VisitFrame {
    tsume_proof::Numbers limit{};
    int depth = 0;
    tsume_proof::Site site{};
    std::uint64_t key = 0;
    std::uint64_t start_nodes = 0;
    std::uint32_t children_begin = 0;
    std::uint32_t children_end = 0;
    std::uint32_t dep_pool_mark = 0;
    std::uint32_t best_offset = 0;
    bool attack = false;
    bool use_pigou = false;
    bool has_cycle = false;
    tsume_proof::Numbers entry_numbers{};
    CompactMove active_move{};
    std::uint64_t active_child_key = 0;
};

// 探索間で使い回す単一フラットアリーナ＋状態スタック（深さごとの vector 確保を全廃）
struct DfpnWorkspace {
    std::vector<ChildNode> child_arena;
    std::vector<tsume_proof::Dependencies> dep_pool;
    std::vector<VisitFrame> frames;
    std::deque<StateInfo> state_stack;
    MoveList move_scratch;

    void reset_for_run() noexcept {
        child_arena.clear();
        dep_pool.clear();
        frames.clear();
        state_stack.clear();
    }
};

struct VisitResult {
    tsume_proof::Numbers numbers{};
    int length = 0;
    tsume_proof::Hand proof_hand{};
    tsume_proof::Hand disproof_hand{};
    tsume_proof::Disproof disproof{};
};

struct Tally {
    tsume_proof::Numbers numbers{};
    std::uint32_t best = 0;
    tsume_proof::Numbers best_numbers{};
    std::uint32_t best_group_pn = 0;  // AND ノード同升合駒・DAG グループ最大 pn
    std::uint32_t best_group_dn = 0;  // OR ノード DAG グループ最大 dn
    std::uint32_t second = 0;
    int length = 0;
    std::uint32_t shortest = 0;
    std::uint32_t longest = 0;
    std::uint32_t refuter = 0;
    tsume_proof::Hand disproof_hand{};
    tsume_proof::Disproof disproof{};
};

// 1 回の探索呼び出しに閉じた df-pn 実行コンテキスト
class DfpnCore {
public:
    DfpnCore(tsume_proof::ProofTable& table, DfpnWorkspace& workspace, const DfpnConfig& config,
             const SolveRequest& request, const SolveObserver& observer, const Position& root_pos,
             Color attacker);

    CoreRunResult run_at(const SolveQuery& query);

    int proven_length(const Position& position) const;
    bool find_proof_at(const Position& position, int remaining, tsume_proof::Proof& out) const;
    void store_proof_at(const Position& position, tsume_proof::Hand proof_hand, int length,
                        std::uint64_t work);
    bool is_refuted_at(const Position& position, int remaining) const;
    void publish_best_plies(int plies) const;
    int worker_index() const noexcept { return observer_.worker_index; }
    int worker_count() const noexcept { return std::max(1, observer_.worker_count); }
    void flush_live_nodes();

    bool is_excluded_root_move(CompactMove move) const noexcept;
    bool has_root_exclusions() const noexcept { return !excluded_root_moves_.empty(); }

    Color attacker() const noexcept { return attacker_; }
    bool aborted() const noexcept { return aborted_; }
    bool root_bound_tightened() const noexcept { return root_bound_tightened_; }
    int shared_best_plies() const noexcept {
        return observer_.shared_best_plies != nullptr
                   ? observer_.shared_best_plies->load(std::memory_order_acquire)
                   : tsume_proof::kUnlimited;
    }
    DfpnTermination termination() const noexcept { return termination_; }
    std::uint64_t nodes() const noexcept { return nodes_; }
    std::uint64_t discarded_verdicts() const noexcept { return table_.discarded_verdicts(); }
    int hashfull_permille() const noexcept;

private:
    int remaining_at(int depth) const noexcept { return max_plies_ - depth; }
    // 無制限探索は 0、有界探索は終盤（残り 16 手未満）のみ厳密残り手数で区別し、
    // 深層（残り 16 手以上）を共有して超長編の EstimateTable 断片化を防ぐ。
    int estimate_depth(int depth) const noexcept {
        if (max_plies_ == tsume_proof::kUnlimited) return 0;
        const int rem = remaining_at(depth);
        return rem < 16 ? std::max(0, rem) : 16;
    }
    bool active_root_exclusions() const noexcept { return apply_root_exclusions_ && !excluded_root_moves_.empty(); }

    bool node_limit_reached() const noexcept;
    void check_limits();

    std::uint32_t attack_initial_pn(CompactMove move, int king_row, int king_col,
                                    CompactMove prev_move, bool prev_was_non_king) const noexcept;

    VisitResult visit_root(tsume_proof::Numbers root_limit, const tsume_proof::Site& root_site);
    VisitResult make_leaf_verdict(const tsume_proof::Site& site, bool attack, int remaining, int depth);
    void prepare_children(const tsume_proof::Site& site, int depth, bool attack, bool last_check,
                          CompactMove prev_move, std::uint32_t& out_begin, std::uint32_t& out_end);
    bool judge_after_last_check(ChildNode& child);
    bool concluded(std::uint64_t key, const tsume_proof::Site& site, int remaining,
                   VisitResult& result) const;
    bool look_up(ChildNode& child, bool child_attacks, int child_depth, bool& prev_est_used,
                 tsume_proof::UnifiedBoardTable::ProbeResult* dom_out = nullptr);
    Tally tally(const ChildNode* children, std::uint32_t count, bool attack, int depth,
                tsume_proof::Numbers limit) const;
    VisitResult conclude(std::uint64_t key, const tsume_proof::Site& site, int depth, bool attack,
                         std::uint32_t children_begin, std::uint32_t children_count,
                         const Tally& totals, std::uint64_t work);

    bool find_proof_copy(const tsume_proof::Site& site, int remaining, tsume_proof::Proof& out) const;
    bool find_refutation_copy(const tsume_proof::Site& site, int remaining,
                              tsume_proof::Refutation& out) const;
    void store_proof(const tsume_proof::Site& site, tsume_proof::Hand proof_hand, int length,
                     std::uint64_t work);
    void store_assumed_mate(std::uint64_t key, std::uint64_t work);
    void store_refutation(const tsume_proof::Site& site, tsume_proof::Hand disproof_hand,
                          bool limited, int remaining, std::uint64_t work);
    void store_estimate(std::uint64_t key, const tsume_proof::Site& site, int depth,
                        tsume_proof::Numbers numbers, std::uint64_t work);
    void bulk_prove_sibling_drops(const tsume_proof::Site& parent_site, int parent_depth,
                                  std::uint32_t children_begin, std::uint32_t children_end,
                                  int drop_sq);

    std::uint32_t intern_deps(const tsume_proof::Dependencies& deps);
    const tsume_proof::Dependencies& deps_of(const ChildNode& child) const noexcept;

    tsume_proof::ProofTable& table_;
    DfpnWorkspace& ws_;
    const DfpnConfig& config_;
    const SolveObserver& observer_;
    Position pos_;
    Color attacker_ = Color::Black;
    std::uint64_t node_limit_ = 0;
    std::vector<CompactMove> excluded_root_moves_;

    int max_plies_ = tsume_proof::kUnlimited;
    int prev_run_max_plies_ = -1;
    std::uint64_t local_run_node_limit_ = 0;
    std::uint32_t cur_est_gen_ = 0;
    std::uint32_t prev_est_gen_ = 0;
    std::uint32_t fallback_est_gen_ = 0;
    bool current_from_settle_ = false;
    bool use_prev_est_ = false;
    bool apply_root_exclusions_ = false;
    std::uint64_t nodes_ = 0;
    std::uint64_t reported_nodes_ = 0;
    bool aborted_ = false;
    bool cancelled_ = false;
    bool root_bound_tightened_ = false;
    DfpnTermination termination_ = DfpnTermination::None;
    CompactMove root_reply_{};
    Clock::time_point deadline_ = Clock::time_point::max();
};

}  // namespace shogi::tsume_internal

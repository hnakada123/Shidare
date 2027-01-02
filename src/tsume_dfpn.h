#pragma once

// 証明数探索（df-pn）による、王手の連続で詰むか・詰まないかの判定。

#include "position.h"
#include "tsume_board_table.h"
#include "tsume_dfpn_core.h"
#include "tsume_proof_shared.h"
#include "tsume_proof_store.h"
#include "tsume_proof_table.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace shogi {

// 王手の連続で詰むか・詰まないかを、証明数探索（df-pn）で調べる。
//
// 永続データ（tsume_proof::ProofTable と再利用スクラッチ領域）のみをインスタンスが保持し、
// 1 回の探索ごとの局面・手数上限・停止フラグ・統計は実行コンテキスト（tsume_internal::DfpnCore）へ分離する。
// seed_main_line_proofs() や最短手順復元がインスタンスの探索状態を破壊することはない。
//
// 1 つのインスタンスを同時に複数スレッドから使ってはならない。探索は 1 スレッドで行う。
class TsumeDfpnSearch {
public:
    enum class Status {
        NoMate,     // 何手かけても詰まない
        Mate,       // 詰む（Result::plies 手以内）
        TooLong,    // 指定の手数以内には詰まない（それより長い詰みがあるかは分からない）
        Unknown,    // 時間・表の大きさ・深さの上限までに分からなかった
        Cancelled,  // 止められた
    };

    using TerminationReason = tsume_internal::DfpnTermination;

    struct Result {
        Status status = Status::Unknown;
        int plies = 0;  // Mate: 証明した手順の長さ（この手数以内に詰む）
        // Mate: plies が最短の手数（攻方が最も短く詰ませ、玉方が最も長く粘ったとき）で、move がその手だと確かめた
        bool exact = false;
        // Mate: 攻方手番の局面は詰ませる手、玉方手番の局面は最長抵抗の応手。
        // NoMate・TooLong: 玉方手番の局面は詰みを防ぐ応手（攻方手番の局面は無効な手）
        Move move{};
        // solve_line() の Mate で exact のとき: 詰みまでの手順（plies 手）。たどりきれなければ空
        std::vector<Move> line;
        // 調べた局面の数（攻方の最後の王手の後で、詰んでいるかどうかだけを見た局面は数えない）
        std::uint64_t nodes = 0;
        // 結論表が一杯になって退避した結論の数（結論には影響しない）
        std::uint64_t discarded_verdicts = 0;
        // 終了理由（時間・ノード・表／深さ上限・中断の正確な区別）
        TerminationReason termination = TerminationReason::None;
    };

    // 表の大きさの上限。既定は実際の探索に使う大きさ。テストや Hash 連動で任意に調整できる
    struct TableLimits {
        // 仮定詰み表の番地上限（後方互換: max_refutation_slots == 0 のときは不詰表上限にも使う）。
        // 仮定詰み表自体は深さ 4096 超過時にのみオンデマンド確保されるため通常は 0 バイト。
        std::size_t verdict_slots = std::size_t{1} << 20;
        // 詰みの結論の盤鍵表・本体の上限
        std::size_t max_proof_slots = tsume_proof::kMaxProofSlots;
        std::size_t max_proofs = tsume_proof::kMaxProofs;
        // 不詰の結論の盤鍵表・本体の上限（0 のときは後方互換で verdict_slots を使う）
        std::size_t max_refutation_slots = 0;
        std::size_t max_refutations = 0;
        // 見積もり表のバケット上限（1 バケット = 4 件）
        std::size_t max_estimate_buckets = tsume_proof::kMaxEstimateBuckets;
        // 経路依存不詰の覚えの番地上限
        std::size_t max_path_disproof_slots = tsume_proof::kMaxPathDisproofSlots;
        std::size_t initial_slots = tsume_proof::kInitialSlots;
        std::size_t initial_estimate_buckets = tsume_proof::kInitialEstimateBuckets;
        std::size_t initial_path_disproof_slots = tsume_proof::kInitialPathDisproofSlots;
        // for_memory_mb() で指定された生の総メモリ予算（バイト）。0 のときは max_memory_bytes() を使う
        std::size_t memory_budget_bytes = 0;

        // メモリ予算（MB、1〜65536）から sizeof(...) ベースで各テーブルの上限を単調算出する
        static TableLimits for_memory_mb(std::size_t memory_mb);
        // すべての表が最大まで成長したときの理論メモリ量（バイト）
        std::size_t max_memory_bytes() const;
        // 統合共有置換表（UnifiedBoardTable）に割り当てる推奨バケット数を算出する
        std::size_t recommended_board_buckets() const;
    };

    // 公開互換の探索動作オプション（内部的には DfpnConfig / SolveRequest / SolveObserver へ分離される）
    struct SearchOptions {
        bool keep_conclusions_across_solves = false;
        bool verify_min_length = true;
        bool use_settle_prev_pn_prior = true;
        std::uint32_t unguarded_drop_penalty = 2;

        const std::vector<Move>* excluded_root_moves = nullptr;
        std::atomic<std::uint64_t>* shared_nodes = nullptr;
        std::uint64_t shared_node_limit = 0;
        std::atomic<int>* progress_depth = nullptr;
        std::atomic<int>* progress_hashfull = nullptr;
        std::atomic<int>* progress_best_plies = nullptr;

        int margin_div = 2;
        std::uint64_t tie_break_seed = 0;
        int attack_pn_variant = 0;
        std::atomic<int>* shared_best_plies = nullptr;
        tsume_proof::CongestionTable* congestion = nullptr;
        tsume_proof::SharedProofStore* shared_store = nullptr;
        tsume_proof::UnifiedBoardTable* board_table = nullptr;
        int pigou_depth_limit = 64;
        std::uint32_t pigou_mult = 2;
        std::uint32_t pigou_add = 4;
    };

    TsumeDfpnSearch() = default;
    explicit TsumeDfpnSearch(TableLimits limits, bool local_conclusions_enabled = true);
    TableLimits table_limits() const;
    void set_search_options(const SearchOptions& options) { options_ = options; }
    const SearchOptions& search_options() const { return options_; }
    // 永続結論表（Proof / Refutation）を明示的に初期化する
    void reset_conclusions();
    // 主手順 pv（完全詰み手順）上の全局面を (盤面, 現攻方持駒, 残手数) として証明表へ数学的健全に事前注入する
    int seed_main_line_proofs(const Position& start_pos, Color attacker, const std::vector<Move>& pv);
    // 王手の初期証明数と、同じ証明数の王手の順位に学習係数を使う（既定は生成順）。
    void set_use_learned_order(bool enabled) { use_learned_order_ = enabled; }
    // 1 回の探索で調べる局面数の上限（0 は無制限）。通常対局の短予算詰み確認に使う。
    void set_node_limit(std::uint64_t limit) { node_limit_ = limit; }

    static constexpr int kNoPlyLimit = -1;
    static constexpr int kMaxPlies = tsume_proof::kMaxDepth;

    Result solve(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                 const std::atomic_bool& stop, const std::atomic_bool* also_stop = nullptr);

    Result solve_line(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                      const std::atomic_bool& stop, const std::atomic_bool* also_stop = nullptr);

    Result solve_bounded_line(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                              const std::atomic_bool& stop, const std::atomic_bool* also_stop = nullptr,
                              int known_no_mate_plies = 0);

    Result solve_with_stops(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                            const tsume_proof::StopGroup& stops, bool want_line,
                            bool direct_bounded = false, int known_no_mate_plies = 0);

    // 永続 DfpnConfig と 1 回限りの SolveRequest / SolveObserver を分離した内部入口
    Result solve_request(const Position& position, Color attacker,
                         const tsume_internal::DfpnConfig& config,
                         const tsume_internal::SolveRequest& request,
                         const tsume_internal::SolveObserver& observer);

private:
    void ensure_local_board_table();

    SearchOptions options_;
    TableLimits limits_{};
    bool local_conclusions_enabled_ = true;
    tsume_proof::ProofTable table_;
    std::unique_ptr<tsume_proof::UnifiedBoardTable> board_table_;
    tsume_internal::DfpnWorkspace workspace_;
    std::uint64_t node_limit_ = 0;
    bool use_learned_order_ = false;
};

}  // namespace shogi

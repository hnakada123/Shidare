#pragma once

// 証明数探索（df-pn）による、王手の連続で詰むか・詰まないかの判定。

#include "position.h"
#include "tsume_proof_shared.h"
#include "tsume_proof_table.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace shogi {

// 王手の連続で詰むか・詰まないかを、証明数探索（df-pn）で調べる。
//
// 永続データ（tsume_proof::ProofTable と再利用スクラッチ領域）のみをインスタンスが保持し、
// 1 回の探索ごとの局面・手数上限・停止フラグ・統計は実行コンテキストへ分離する。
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
        // 局面ごとの結論の表が一杯になって捨てた結論の数（結論には影響しない。調べ直した分だけ時間がかかる）
        std::uint64_t discarded_verdicts = 0;
    };

    // 表の大きさの上限。既定は実際の探索に使う大きさ。テストや Hash 連動で任意に調整できる
    struct TableLimits {
        // 局面ごとの結論（仮定詰み）の表の番地の数（2 のべき乗に切り下げ、64 より小さければ 64。
        // 7 割まで使い、一杯になったら半分ほど捨てる）
        std::size_t verdict_slots = std::size_t{1} << 20;
        // 詰みの結論の盤鍵表・本体の上限
        std::size_t max_proof_slots = tsume_proof::kMaxProofSlots;
        std::size_t max_proofs = tsume_proof::kMaxProofs;
        // 不詰の結論の盤鍵表・本体の上限（0 のときは後方互換で verdict_slots を使う）
        std::size_t max_refutation_slots = 0;
        std::size_t max_refutations = 0;
        // 見積もり表のバケット上限（1 バケット = 4 件・80 バイト）
        std::size_t max_estimate_buckets = tsume_proof::kMaxEstimateBuckets;
        // 経路依存不詰の覚えの番地上限
        std::size_t max_path_disproof_slots = tsume_proof::kMaxPathDisproofSlots;
        std::size_t initial_slots = tsume_proof::kInitialSlots;
        std::size_t initial_estimate_buckets = tsume_proof::kInitialEstimateBuckets;
        std::size_t initial_path_disproof_slots = tsume_proof::kInitialPathDisproofSlots;

        // 1 ワーカーあたりのメモリ予算（MB、1〜65536）から各テーブルの上限を算出する
        static TableLimits for_memory_mb(std::size_t memory_mb);
        // すべての表が最大まで成長したときの理論メモリ量（バイト）
        std::size_t max_memory_bytes() const;
    };

    // 探索動作の拡張設定（既定値で単スレッド最良設定: 無防備合駒ペナルティ＋Settle 前世代単調 pn プライア）
    struct SearchOptions {
        // 複数回の solve() 間で確定済みの Proof / Refutation を保持し再利用する
        bool keep_conclusions_across_solves = false;
        // true: 詰み発見後に 2 手短い手数での不詰を確かめ最短手数・最長抵抗応手を確定する（PostSearchLevel=MinLength）
        // false: 最初に見つかった詰み手順を最短化せずそのまま返す（PostSearchLevel=None）
        bool verify_min_length = true;
        // Settle（最短確定）の有界→有界反復で前世代見積もりの半減 pn を単調下界プライアとして引き継ぐ
        bool use_settle_prev_pn_prior = true;
        // 玉方の無防備合駒（玉方利き無しの無駄合候補）の反証数初期値へ加算するペナルティ
        // （2 により「玉逃げ/紐あり歩合(1) < 移動合(2) < 紐なし歩合(3) < 香合(5)」の単調序列を保つ）
        std::uint32_t unguarded_drop_penalty = 2;

        // MultiPV 用: ルート（depth == 0）で除外する初手の一覧（nullptr で無効）
        const std::vector<Move>* excluded_root_moves = nullptr;
        // リアルタイム進捗・共有ノード上限監視用の原子変数（省略可）
        std::atomic<std::uint64_t>* shared_nodes = nullptr;
        std::uint64_t shared_node_limit = 0;
        std::atomic<int>* progress_depth = nullptr;
        std::atomic<int>* progress_hashfull = nullptr;
        std::atomic<int>* progress_best_plies = nullptr;

        // 並列 df-pn ワーカー向け（ポートフォリオ多様化・空間ピグー混雑課金・獲得免疫共有）
        int margin_div = 2;
        std::uint64_t tie_break_seed = 0;
        int attack_pn_variant = 0;  // 0: Standard, 1: NearKing, 2: Tactical, 3: Uniform
        tsume_proof::SharedLemmaHub* lemma_hub = nullptr;
        std::uint16_t worker_id = 0;
        std::uint32_t min_share_work = 16;
        std::uint64_t sync_interval_mask = 511;
        std::atomic<int>* shared_best_plies = nullptr;
        tsume_proof::CongestionTable* congestion = nullptr;
        int pigou_depth_limit = 12;
        std::uint32_t pigou_mult = 2;
        std::uint32_t pigou_add = 4;
    };

    // 探索深さごとの再利用スクラッチ領域（探索間でのメモリ確保を避ける）
    struct ChildSlot {
        std::uint64_t key = 0;
        tsume_proof::Site site;
        tsume_proof::Numbers numbers;
        int length = 0;
        std::int16_t check_priority = 0;
        bool unvisited_check = false;  // 表に値がなく、初期証明数を付ける王手
        tsume_proof::Hand proof_hand;
        tsume_proof::Hand disproof_hand;
        tsume_proof::Disproof disproof;
    };

    // 反復スタック版 visit() 用の 1 フレーム（ヒープ確保により kMaxDepth=4096 でもスタック溢れしない）
    struct VisitFrame {
        tsume_proof::Numbers limit;
        int depth = 0;
        tsume_proof::Site site;
        std::uint64_t key = 0;
        std::uint64_t start_nodes = 0;
        bool attack = false;
        bool use_pigou = false;
        std::size_t best_idx = 0;
        Move active_move{};
        MoveUndo active_undo{};
        std::uint64_t active_child_key = 0;
    };

    struct Workspace {
        std::vector<std::vector<Move>> moves;
        std::vector<std::vector<ChildSlot>> children;
        std::vector<VisitFrame> frames;
        tsume_proof::WorkerSyncState sync_state;
    };

    TsumeDfpnSearch() = default;
    explicit TsumeDfpnSearch(TableLimits limits);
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

    // 手数を限らない
    static constexpr int kNoPlyLimit = -1;
    // 確かめられる詰みの手数の上限（これより深い局面は調べない）
    static constexpr int kMaxPlies = tsume_proof::kMaxDepth;

    // position から attacker が王手を続けて、max_plies 手以内に詰ませられるかを調べる
    // （kNoPlyLimit なら手数を限らない）。position は攻方の手番か、王手のかかった玉方の手番。
    // time_limit_ms == 0 は時間無制限。stop か also_stop（省略可）が true になったら Cancelled で戻る。
    Result solve(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                 const std::atomic_bool& stop, const std::atomic_bool* also_stop = nullptr);

    // solve() と同じに調べ、最短の手数を確かめられた詰みには、詰みまでの手順 Result::line も求める
    // （攻方は最短で詰ませる手、玉方は最長抵抗の応手。time_limit_ms は solve() と合わせた全体の時間）。
    Result solve_line(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                      const std::atomic_bool& stop, const std::atomic_bool* also_stop = nullptr);

    // 手数上限 max_plies で直接探索し、最短手順を求める（通常対局の短予算終盤確認向け）。
    // known_no_mate_plies 以下に詰みが無いことが既に判明している場合、その手数以下の短縮確認を省く。
    Result solve_bounded_line(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                              const std::atomic_bool& stop, const std::atomic_bool* also_stop = nullptr,
                              int known_no_mate_plies = 0);

    // 複数中断フラグ（最大 3 本）をポーリングなしで直接監視する探索入口
    Result solve_with_stops(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                            const tsume_proof::StopGroup& stops, bool want_line,
                            bool direct_bounded = false, int known_no_mate_plies = 0);

private:
    SearchOptions options_;
    tsume_proof::ProofTable table_;
    Workspace workspace_;
    std::uint64_t node_limit_ = 0;
    bool use_learned_order_ = false;
};

}  // namespace shogi

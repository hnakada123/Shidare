#pragma once

// 証明数探索（df-pn）による、王手の連続で詰むか・詰まないかの判定。

#include "position.h"
#include "tsume_proof_shared.h"
#include "tsume_proof_table.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace shogi {

// 王手の連続で詰むか・詰まないかを、証明数探索（df-pn）で調べる。
//
// 深さを延ばしながら全部の手を調べる探索（TsumeSearch）は、長手数の局面を時間内に調べきれず、
// 「何手かけても詰まない」ことも王手が尽きる局面でしか確かめられない。
// この探索は結論に近い手から調べるので、長手数の詰み・不詰を短い時間で確かめられる
// （盤の空いた短手数の局面のように、合駒の多い局面は TsumeSearch のほうが速いことがある）。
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

    // 表の大きさの上限。既定は実際の探索に使う大きさ。テストでは小さくして、一杯になったときの動きを確かめる
    struct TableLimits {
        // 局面ごとの結論（不詰）の表の番地の数（2 のべき乗に切り下げ、64 より小さければ 64。
        // 7 割まで使い、一杯になったら半分ほど捨てる）
        std::size_t verdict_slots = std::size_t{1} << 20;
        std::size_t initial_slots = tsume_proof::kInitialSlots;
        std::size_t initial_estimate_buckets = tsume_proof::kInitialEstimateBuckets;
        std::size_t initial_path_disproof_slots = tsume_proof::kInitialPathDisproofSlots;
    };

    // 探索動作の拡張設定（既定値で単スレッド最良設定: 無防備合駒ペナルティ＋Settle 前世代単調 pn プライア）
    struct SearchOptions {
        // 複数回の solve() 間で確定済みの Proof / Refutation を保持し再利用する
        bool keep_conclusions_across_solves = false;
        // Settle（最短確定）の有界→有界反復で前世代見積もりの半減 pn を単調下界プライアとして引き継ぐ
        bool use_settle_prev_pn_prior = true;
        // 玉方の無防備合駒（玉方利き無しの無駄合候補）の反証数初期値へ加算するペナルティ
        // （2 により「玉逃げ/紐あり歩合(1) < 移動合(2) < 紐なし歩合(3) < 香合(5)」の単調序列を保つ）
        std::uint32_t unguarded_drop_penalty = 2;

        // 並列 df-pn ワーカー向け（ポートフォリオ多様化・空間ピグー混雑課金・獲得免疫共有）
        int margin_div = 2;
        std::uint64_t tie_break_seed = 0;
        int attack_pn_variant = 0;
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

    TsumeDfpnSearch() = default;
    explicit TsumeDfpnSearch(TableLimits limits);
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

private:
    using Numbers = tsume_proof::Numbers;
    using Hand = tsume_proof::Hand;
    using Site = tsume_proof::Site;
    using Proof = tsume_proof::Proof;
    using Verdict = tsume_proof::Verdict;
    using Dependencies = tsume_proof::Dependencies;
    using Disproof = tsume_proof::Disproof;
    using TimePoint = std::chrono::steady_clock::time_point;

    // 玉方の合駒の、見積もり（反証数）の初期値の重み。攻方に渡して困らない安い駒（歩）から調べる
    static constexpr std::uint32_t kDropWeight = 4;
    // 攻方の最後の王手がこの数以上ある局面は、余裕（反証数のしきい値）が無くても、その場で全部の王手を確かめる
    static constexpr std::size_t kEagerLastChecks = 8;
    // 手数を限らない探索に使う時間（全体をこの数で割った長さ。ただし kUnlimitedMinMs 以上かつ全体の半分以下）
    static constexpr int kUnlimitedShare = 4;
    static constexpr int kUnlimitedMinMs = 100;

    struct Visit {
        Numbers numbers;
        int length = 0;     // 詰み（pn == 0）: 証明した手順の長さ
        Hand proof_hand;    // 詰み（pn == 0）: その証明に要る攻方の持駒
        Hand disproof_hand; // 不詰（dn == 0）: 不詰が保たれる攻方の持駒上限（反証駒）
        Disproof disproof;  // 不詰（dn == 0）が頼っているもの
    };

    struct Child {
        std::uint64_t key = 0;
        Site site;
        Numbers numbers;
        int length = 0;
        std::int16_t check_priority = 0;
        bool unvisited_check = false;  // 表に値がなく、初期証明数を付ける王手
        Hand proof_hand;
        Hand disproof_hand;
        Disproof disproof;
    };

    // 子の局面の見積もりをまとめたもの
    struct Tally {
        Numbers numbers;
        std::size_t best = 0;  // 次に調べる子
        Numbers best_numbers;
        std::uint32_t second = 0;  // 2 番目に小さい見積もり
        int length = 0;
        std::size_t shortest = 0;  // 詰みの子のうち、手数のいちばん短いもの
        std::size_t longest = 0;   // 詰みの子のうち、手数のいちばん長いもの
        std::size_t refuter = 0;   // 玉方手番: 詰みを防ぐ応手
        Hand disproof_hand;
        Disproof disproof;
    };

    enum class Settled {
        Exact,       // 最短の手数と最初の手を確かめた
        Unverified,  // 時間などの上限で確かめられなかった
        Cancelled,
    };

    Result search(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                  const std::atomic_bool& stop, const std::atomic_bool* also_stop, bool want_line,
                  bool direct_bounded = false, int known_no_mate_plies = 0);
    Result run(int max_plies, TimePoint deadline, bool from_settle);
    Settled settle(int& plies, Move& move, TimePoint deadline, int known_no_mate_plies);
    Settled settle_attack(int& plies, Move& move, TimePoint deadline, int known_no_mate_plies);
    Settled settle_defense(int& plies, Move& move, TimePoint deadline);
    bool find_mating_move(int plies, Move& move);
    void follow_line(Result& result, TimePoint deadline);

    Visit visit(Numbers limit, int depth, const Site& site, Move prev_move);
    void prepare_children(const Site& site, int depth, bool attack, bool last_check, Move prev_move,
                          const std::vector<Move>& moves, std::vector<Child>& children);
    Tally search_children(std::uint64_t key, int depth, bool attack, Numbers limit,
                          const std::vector<Move>& moves, std::vector<Child>& children);
    bool judge_after_last_check(Child& child);
    Tally tally(const std::vector<Child>& children, bool attack, int depth, Numbers limit) const;
    void select_pigou_best_child(const std::vector<Child>& children, bool attack, Numbers limit,
                                 Tally& result) const;
    bool look_up(Child& child, bool child_attacks, int child_depth, bool& prev_est_used) const;
    bool concluded(std::uint64_t key, const Site& site, int remaining, Visit& result) const;
    Visit conclude(std::uint64_t key, const Site& site, int depth, bool attack, const Tally& totals,
                   std::uint64_t work);
    Hand compute_attack_leaf_disproof_hand(const Site& site) const;
    Hand compute_attack_node_disproof_hand(const Site& site, int depth) const;
    Hand compute_defense_disproof_hand(const Site& site, int depth, const Tally& totals) const;
    std::uint32_t attack_initial_pn(const Move& move, int king_row, int king_col,
                                    const Move& prev_move, bool prev_was_non_king) const;
    int total_hand_count(int kind) const;

    Site site_of(const Position& position) const;
    Site site_after(const Site& site, const Move& move, int captured, bool attack) const;
    int proven_length(const Position& position) const;
    Hand with_defender_limits(Hand proof_hand, Hand attacker_hand) const;
    void store_proof(const Site& site, Hand proof_hand, int length, std::uint64_t work);
    void store_assumed_mate(std::uint64_t key, std::uint64_t work);
    void store_refutation(const Site& site, Hand disproof_hand, bool limited, int remaining,
                          std::uint64_t work);
    void publish_best_plies(int plies);
    void check_limits();
    int remaining_at(int depth) const { return max_plies_ - depth; }
    int estimate_depth(int depth) const { return max_plies_ == tsume_proof::kUnlimited ? 0 : depth; }

    SearchOptions options_;
    Position position_;
    Color attacker_ = Color::Black;
    int max_plies_ = tsume_proof::kUnlimited;
    int prev_run_max_plies_ = -1;
    bool use_prev_est_ = false;
    tsume_proof::ProofTable table_;
    std::vector<std::vector<Move>> moves_;      // 深さごとの手
    std::vector<std::vector<Child>> children_;  // 深さごとの子の局面
    std::uint64_t nodes_ = 0;
    std::uint64_t node_limit_ = 0;
    bool use_learned_order_ = false;
    bool aborted_ = false;              // 時間・表の上限・停止で打ち切った
    bool cancelled_ = false;            // 停止で打ち切った
    bool root_bound_tightened_ = false; // 並列ワーカーによる暫定最短手数共有で Phase-1 を切り上げた
    Move root_reply_{};
    TimePoint deadline_;
    const std::atomic_bool* stop_ = nullptr;
    const std::atomic_bool* also_stop_ = nullptr;
    tsume_proof::WorkerSyncState sync_state_;
};

}  // namespace shogi

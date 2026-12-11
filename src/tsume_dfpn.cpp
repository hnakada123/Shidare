// 証明数探索（df-pn）コア・最短手順確定リゾルバの実装。
//
// 結論の根拠:
// - 詰みは、玉方の全部の応手に攻方の詰む手があること。証明した手順の長さを一緒に覚え、
//   残りの手数がそれ以上の局面でだけ使う。盤（と手番）の鍵と「その証明に要る攻方の持駒（証明駒）」で覚え、
//   盤が同じで攻方の持駒がそれ以上ある局面にも使う（取った合駒を使わない証明は、ほかの種類の合駒にも使える）。
// - 不詰は「攻方に王手が無い」「手数の上限に達した」「手順の途中の局面に戻る」だけから組み立てる。
//   局面に戻ることに頼った不詰は頼った局面が今の手順にある間だけ、手数の上限に頼った不詰は
//   残りの手数がそのとき以下の間だけ使う。
// - 見積もり（証明数・反証数）は深さごとに覚える（手順が輪になる局面で、数字だけが増えて進まなくなるのを防ぐ）。

#include "tsume_dfpn.h"
#include "tsume_ordering.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <utility>

namespace shogi {

namespace {

using Clock = std::chrono::steady_clock;
using Child = TsumeDfpnSearch::ChildSlot;
using Result = TsumeDfpnSearch::Result;
using SearchOptions = TsumeDfpnSearch::SearchOptions;
using Status = TsumeDfpnSearch::Status;
using VisitFrame = TsumeDfpnSearch::VisitFrame;
using Workspace = TsumeDfpnSearch::Workspace;

using tsume_proof::Dependencies;
using tsume_proof::Disproof;
using tsume_proof::Hand;
using tsume_proof::kAssumedLength;
using tsume_proof::kInfinite;
using tsume_proof::kMaxDepth;
using tsume_proof::kNoLength;
using tsume_proof::kRefutedAlways;
using tsume_proof::kUnlimited;
using tsume_proof::Numbers;
using tsume_proof::Proof;
using tsume_proof::ProofTable;
using tsume_proof::Refutation;
using tsume_proof::saturated;
using tsume_proof::Site;
using tsume_proof::StopGroup;
using tsume_proof::Verdict;

// 玉方の合駒の、見積もり（反証数）の初期値の重み。攻方に渡して困らない安い駒（歩）から調べる
constexpr std::uint32_t kDropWeight = 4;
// 攻方の最後の王手がこの数以上ある局面は、余裕（反証数のしきい値）が無くても、その場で全部の王手を確かめる
constexpr std::size_t kEagerLastChecks = 8;
// 手数を限らない探索に使う時間（全体をこの数で割った長さ。ただし kUnlimitedMinMs 以上かつ全体の半分以下）
constexpr int kUnlimitedShare = 4;
constexpr int kUnlimitedMinMs = 100;

std::uint64_t tie_hash(std::uint64_t key, std::uint64_t seed) noexcept {
    std::uint64_t x = key ^ seed;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

// 証明駒・反証駒・Site 計算を局面への読み取り専用参照だけで行う純粋ヘルパ群
namespace dom {

inline std::uint64_t key_of(const Position& pos) noexcept {
    const std::uint64_t k = pos.position_key();
    return k == 0 ? 1 : k;
}

inline int hand_kind(PieceType type) noexcept {
    return static_cast<int>(unpromote(type)) - 1;
}

inline PieceType hand_piece(int kind) noexcept {
    return static_cast<PieceType>(kind + 1);
}

inline int total_hand_count(const Position& pos, Color attacker, int kind) noexcept {
    const PieceType pt = hand_piece(kind);
    return pos.hand_count(attacker, pt) + pos.hand_count(opposite(attacker), pt);
}

inline Site site_of(const Position& pos, Color attacker) noexcept {
    Site site;
    const std::uint64_t board = pos.board_key();
    site.board = board == 0 ? 1 : board;
    for (int kind = 0; kind < Hand::kKinds; ++kind) {
        site.hand.set(kind, pos.hand_count(attacker, hand_piece(kind)));
    }
    return site;
}

inline Site site_after(const Position& child_pos, const Site& parent_site,
                       const Move& move, int captured, bool attack) noexcept {
    Site next = parent_site;
    const std::uint64_t board = child_pos.board_key();
    next.board = board == 0 ? 1 : board;
    if (attack) {
        if (move.drop) next.hand.remove(hand_kind(move.piece));
        else if (captured != 0) next.hand.add(hand_kind(piece_type(captured)));
    }
    return next;
}

// 玉方が 1 枚も持っていない種類の駒は、攻方が今の枚数を持ち続けることを証明駒に入れる
// （盤が同じなら、攻方の持駒が減った分は玉方が持っていて、合駒に使える）
inline Hand with_defender_limits(const Position& pos, Color attacker,
                                 Hand proof_hand, Hand attacker_hand) noexcept {
    const Color defender = opposite(attacker);
    for (int kind = 0; kind < Hand::kKinds; ++kind) {
        if (pos.hand_count(defender, hand_piece(kind)) == 0 &&
            attacker_hand.count(kind) > proof_hand.count(kind)) {
            proof_hand.set(kind, attacker_hand.count(kind));
        }
    }
    return proof_hand;
}

inline Hand compute_attack_leaf_disproof_hand(const Position& pos, Color attacker,
                                              const Site& site) noexcept {
    Hand dh = site.hand;
    const int def_king_sq = pos.find_king(opposite(attacker));
    if (def_king_sq < 0) return dh;
    const Bitboard empty = ~pos.occupied();
    for (int k = 0; k < Hand::kKinds; ++k) {
        if (site.hand.count(k) != 0) continue;
        const int tot = total_hand_count(pos, attacker, k);
        if (tot == 0) continue;
        const PieceType pt = hand_piece(k);
        if ((pos.check_targets(pt, attacker, def_king_sq, pos.occupied()) & empty).none()) {
            dh.set(k, tot);
        }
    }
    return dh;
}

inline Hand compute_attack_node_disproof_hand(const Position& pos, Color attacker,
                                              const Site& site,
                                              const std::vector<Move>& moves,
                                              const std::vector<Child>& children) noexcept {
    const int def_king_sq = pos.find_king(opposite(attacker));
    const Bitboard empty = ~pos.occupied();

    Hand dh;
    for (int k = 0; k < Hand::kKinds; ++k) {
        const int cur = site.hand.count(k);
        const int max_total = total_hand_count(pos, attacker, k);
        int limit_k = max_total;
        if (limit_k > cur) {
            for (std::size_t j = 0; j < children.size(); ++j) {
                int child_allowed = children[j].disproof_hand.count(k);
                const Move& mv = moves[j];
                if (mv.drop) {
                    if (hand_kind(mv.piece) == k) child_allowed = std::min(max_total, child_allowed + 1);
                } else {
                    const int cap = pos.piece_at(mv.to);
                    if (cap != 0 && hand_kind(piece_type(cap)) == k) {
                        child_allowed = std::max(0, child_allowed - 1);
                    }
                }
                if (child_allowed < limit_k) limit_k = child_allowed;
                if (limit_k <= cur) {
                    limit_k = cur;
                    break;
                }
            }
        }
        if (cur == 0 && limit_k > 0 && def_king_sq >= 0) {
            const PieceType pt = hand_piece(k);
            if ((pos.check_targets(pt, attacker, def_king_sq, pos.occupied()) & empty).any()) {
                limit_k = 0;
            }
        }
        dh.set(k, std::clamp(limit_k, cur, max_total));
    }
    return dh;
}

inline Hand compute_defense_disproof_hand(const Position& pos, Color attacker,
                                          const Site& site, const Move& refuter_move,
                                          Hand refuter_disproof_hand) noexcept {
    Hand dh = refuter_disproof_hand;
    if (refuter_move.drop) {
        const int dk = hand_kind(refuter_move.piece);
        const int cap = std::max(0, total_hand_count(pos, attacker, dk) - 1);
        if (dh.count(dk) > cap) dh.set(dk, cap);
    }
    for (int k = 0; k < Hand::kKinds; ++k) {
        const int max_t = total_hand_count(pos, attacker, k);
        const int cur = site.hand.count(k);
        dh.set(k, std::clamp(dh.count(k), cur, max_t));
    }
    return dh;
}

}  // namespace dom

// 子ノード選択の有効コスト評価戦略（通常 df-pn と空間ピグー混雑課金を単一関数に統一）
std::uint64_t child_selection_cost(const Child& child, bool attack, Numbers limit,
                                   const SearchOptions& options, bool use_pigou) {
    const std::uint32_t value = attack ? child.numbers.pn : child.numbers.dn;
    if (!use_pigou) return value;
    const std::uint32_t limit_val = attack ? limit.pn : limit.dn;
    if (value >= limit_val) {
        // 閾値到達済みの子は選ばない（停止性保証）
        return std::uint64_t{kInfinite} * 8ULL + value;
    }
    if (value > 0 && value < kInfinite) {
        if (const std::uint32_t active = options.congestion->load(child.key); active > 0) {
            return std::uint64_t{value} * (1ULL + std::uint64_t{active} * options.pigou_mult) +
                   std::uint64_t{active} * options.pigou_add;
        }
    }
    return value;
}

struct Visit {
    Numbers numbers;
    int length = 0;     // 詰み（pn == 0）: 証明した手順の長さ
    Hand proof_hand;    // 詰み（pn == 0）: その証明に要る攻方の持駒
    Hand disproof_hand; // 不詰（dn == 0）: 不詰が保たれる攻方の持駒上限（反証駒）
    Disproof disproof;  // 不詰（dn == 0）が頼っているもの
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

// 1 回の探索呼び出しに閉じた df-pn 実行コンテキスト（永続 ProofTable とスクラッチを借用）
class DfpnCore {
public:
    DfpnCore(ProofTable& table, Workspace& workspace, const SearchOptions& options,
             const Position& root_pos, Color attacker, const StopGroup& stops,
             std::uint64_t node_limit, bool use_learned_order)
        : table_(table),
          ws_(workspace),
          options_(options),
          pos_(root_pos),
          attacker_(attacker),
          stops_(stops),
          node_limit_(node_limit),
          use_learned_order_(use_learned_order) {
        table_.begin_search(options_.keep_conclusions_across_solves);
        // moves / children は必要になった深さまで遅延拡張し、短手数問題での無駄な確保を抑える
        if (ws_.moves.size() < 64) ws_.moves.resize(64);
        if (ws_.children.size() < 64) ws_.children.resize(64);
        ws_.frames.clear();
        ws_.sync_state.reset();
    }

    Result run_at(const Position& start_pos, int max_plies, Clock::time_point deadline, bool from_settle) {
        const bool prev_bounded = prev_run_max_plies_ >= 0 && prev_run_max_plies_ < kUnlimited;
        const bool now_bounded = max_plies >= 0 && max_plies < kUnlimited;
        const bool keep_prev = options_.use_settle_prev_pn_prior && from_settle && prev_bounded && now_bounded;

        pos_ = start_pos;
        max_plies_ = max_plies;
        deadline_ = deadline;
        use_prev_est_ = keep_prev;
        table_.begin_run(keep_prev);
        aborted_ = false;
        cancelled_ = false;
        root_bound_tightened_ = false;
        root_reply_ = Move{};
        if (options_.lemma_hub) {
            ws_.sync_state.sync_into(*options_.lemma_hub, options_.worker_id, table_);
        }

        Result result;
        check_limits();
        const Visit root = aborted_ ? Visit{} : visit_root({kInfinite, kInfinite}, dom::site_of(pos_, attacker_));
        prev_run_max_plies_ = max_plies;
        if (cancelled_) {
            result.status = Status::Cancelled;
        } else if (aborted_) {
            result.status = Status::Unknown;
        } else if (root.numbers.dn == 0 && root.disproof.dependencies.none()) {
            result.status = root.disproof.limited ? Status::TooLong : Status::NoMate;
            result.move = root_reply_;
            if (!result.move.is_valid() && pos_.side_to_move() != attacker_) {
                std::vector<Move> replies;
                pos_.generate_legal_moves(replies);
                if (!replies.empty()) result.move = replies.front();
            }
        } else if (root.numbers.pn == 0 && root.length < kAssumedLength) {
            result.status = Status::Mate;
            result.plies = root.length;
            result.move = root_reply_;
        }
        return result;
    }

    int proven_length(const Position& position) const {
        const Proof* proof = table_.find_proof(dom::site_of(position, attacker_), kUnlimited);
        return proof ? proof->length : kNoLength;
    }

    void publish_best_plies(int plies) {
        if (options_.shared_best_plies) {
            int prev = options_.shared_best_plies->load(std::memory_order_relaxed);
            while (plies < prev &&
                   !options_.shared_best_plies->compare_exchange_weak(prev, plies, std::memory_order_release)) {
            }
        }
        if (options_.progress_best_plies) {
            int prev = options_.progress_best_plies->load(std::memory_order_relaxed);
            while ((prev <= 0 || plies < prev) &&
                   !options_.progress_best_plies->compare_exchange_weak(prev, plies, std::memory_order_relaxed)) {
            }
        }
    }

    void flush_live_nodes() {
        if (!options_.shared_nodes) return;
        if (nodes_ > reported_nodes_) {
            options_.shared_nodes->fetch_add(nodes_ - reported_nodes_, std::memory_order_relaxed);
            reported_nodes_ = nodes_;
        }
    }

    bool has_root_exclusions() const {
        return options_.excluded_root_moves != nullptr && !options_.excluded_root_moves->empty();
    }

    bool is_excluded_root_move(const Move& move) const {
        if (!has_root_exclusions()) return false;
        for (const Move& ex : *options_.excluded_root_moves) {
            if (ex.drop == move.drop && ex.from == move.from && ex.to == move.to &&
                ex.piece == move.piece && ex.promote == move.promote) {
                return true;
            }
        }
        return false;
    }

    const SearchOptions& options() const { return options_; }
    Color attacker() const { return attacker_; }
    bool aborted() const { return aborted_; }
    bool root_bound_tightened() const { return root_bound_tightened_; }
    std::uint64_t nodes() const { return nodes_; }
    std::uint64_t discarded_verdicts() const { return table_.discarded_verdicts(); }
    int hashfull_permille() const { return table_.hashfull_permille(); }

private:
    int remaining_at(int depth) const { return max_plies_ - depth; }
    int estimate_depth(int depth) const { return max_plies_ == kUnlimited ? 0 : depth; }

    bool node_limit_reached() const {
        if (node_limit_ > 0 && nodes_ >= node_limit_) return true;
        if (options_.shared_nodes != nullptr && options_.shared_node_limit > 0 &&
            options_.shared_nodes->load(std::memory_order_relaxed) >= options_.shared_node_limit) {
            return true;
        }
        return false;
    }

    void check_limits() {
        flush_live_nodes();
        if (options_.progress_hashfull) {
            const int hf = table_.hashfull_permille();
            int prev = options_.progress_hashfull->load(std::memory_order_relaxed);
            while (hf > prev &&
                   !options_.progress_hashfull->compare_exchange_weak(prev, hf, std::memory_order_relaxed)) {
            }
        }
        if (stops_.is_stopped()) {
            aborted_ = true;
            cancelled_ = true;
        } else if (node_limit_reached() || Clock::now() >= deadline_) {
            aborted_ = true;
        } else if (options_.shared_best_plies && max_plies_ == kUnlimited) {
            const int best = options_.shared_best_plies->load(std::memory_order_relaxed);
            if (best > 0 && best < kUnlimited) {
                aborted_ = true;
                root_bound_tightened_ = true;
            }
        }
    }

    std::uint32_t attack_initial_pn(const Move& move, int king_row, int king_col,
                                    const Move& prev_move, bool prev_was_non_king) const {
        if (options_.attack_pn_variant == 3) return 1;
        const int cheb = std::max(std::abs(square_row(move.to) - king_row),
                                  std::abs(square_col(move.to) - king_col));
        int score = 0;
        if (cheb <= 1) score -= (options_.attack_pn_variant == 1 ? 6 : 4);
        else if (move.drop && cheb >= 2) score += 4 + (cheb - 2);
        else score += cheb;

        // 非玉因果鎖: 直前の玉方手（玉移動以外）が関与したマスを消費する王手を最優先
        if (prev_was_non_king) {
            if (move.to == prev_move.to) score -= 4;
            else if (!prev_move.drop &&
                     (move.to == prev_move.from || (!move.drop && move.from == prev_move.from))) {
                score -= 2;
            }
        }
        // 成り王手・捕獲王手を優先
        if (!move.drop) {
            const int tactical_bonus = (options_.attack_pn_variant == 2 ? 3 : 2);
            if (move.promote) score -= tactical_bonus;
            if (pos_.piece_at(move.to) != 0) score -= tactical_bonus;
        }
        if (score >= 5) return 3;
        if (score >= 1) return 2;
        return 1;
    }

    // ヒープ上の明示フレームスタックによる反復型 df-pn 探索（kMaxDepth=4096 でも C++ コールスタックを消費しない）
    Visit visit_root(Numbers root_limit, const Site& root_site) {
        ws_.frames.clear();
        Numbers cur_limit = root_limit;
        int cur_depth = 0;
        Site cur_site = root_site;
        Move cur_prev_move{};

        auto unwind_all = [this]() {
            while (!ws_.frames.empty()) {
                const VisitFrame& f = ws_.frames.back();
                if (f.active_move.is_valid()) {
                    pos_.unmake_move(f.active_move, f.active_undo);
                    if (f.use_pigou) options_.congestion->leave(f.active_child_key);
                }
                table_.on_path().pop(f.key);
                ws_.frames.pop_back();
            }
        };

        while (true) {
            // フェーズ A: 新規ノード (cur_limit, cur_depth, cur_site, cur_prev_move) に入る
            Visit result;
            bool has_result = false;
            const std::uint64_t start_nodes = nodes_;
            ++nodes_;
            if (options_.progress_depth &&
                cur_depth > options_.progress_depth->load(std::memory_order_relaxed)) {
                int prev = options_.progress_depth->load(std::memory_order_relaxed);
                while (cur_depth > prev &&
                       !options_.progress_depth->compare_exchange_weak(
                           prev, cur_depth, std::memory_order_relaxed)) {
                }
            }
            if (node_limit_ > 0 && nodes_ >= node_limit_) {
                flush_live_nodes();
                aborted_ = true;
            }
            if (!aborted_ && (nodes_ & 1023) == 0) check_limits();
            if (!aborted_ && options_.lemma_hub && (nodes_ & options_.sync_interval_mask) == 0) {
                ws_.sync_state.sync_into(*options_.lemma_hub, options_.worker_id, table_);
            }
            if (aborted_) {
                unwind_all();
                return {};
            }

            const bool attack = pos_.side_to_move() == attacker_;
            const int remaining = remaining_at(cur_depth);
            if (attack && remaining <= 0) {
                result.numbers = {kInfinite, 0};
                result.disproof.limited = true;
                result.disproof_hand = cur_site.hand;
                has_result = true;
            }

            const std::uint64_t key = dom::key_of(pos_);
            if (!has_result && cur_depth > 0 && concluded(key, cur_site, remaining, result)) {
                has_result = true;
            }

            // 玉方手番で残り手数 <= 1: 合法手が 1 つでもあれば次手残り 0 で即不詰、無ければ 0 手詰み
            if (!has_result && !attack && cur_depth > 0 && remaining <= 1) {
                if (!pos_.has_legal_move()) {
                    result = make_leaf_verdict(cur_site, false, remaining, cur_depth);
                } else {
                    store_refutation(cur_site, cur_site.hand, true, remaining, 1);
                    result.numbers = {kInfinite, 0};
                    result.disproof.limited = true;
                    result.disproof_hand = cur_site.hand;
                }
                has_result = true;
            }

            if (!has_result) {
                const std::size_t d = static_cast<std::size_t>(cur_depth);
                if (ws_.moves.size() <= d) ws_.moves.resize(d + 1);
                if (ws_.children.size() <= d) ws_.children.resize(d + 1);
                std::vector<Move>& moves = ws_.moves[d];
                if (attack) pos_.generate_checking_moves(moves);
                else pos_.generate_legal_moves(moves);
                if (cur_depth == 0 && has_root_exclusions()) {
                    moves.erase(std::remove_if(moves.begin(), moves.end(),
                                               [this](const Move& move) { return is_excluded_root_move(move); }),
                                moves.end());
                }

                if (moves.empty()) {
                    result = make_leaf_verdict(cur_site, attack, remaining, cur_depth);
                    has_result = true;
                } else if (remaining <= 0) {
                    if (!(cur_depth == 0 && has_root_exclusions())) {
                        store_refutation(cur_site, cur_site.hand, true, 0, 1);
                    }
                    result.numbers = {kInfinite, 0};
                    result.disproof.limited = true;
                    result.disproof_hand = cur_site.hand;
                    has_result = true;
                } else if (cur_depth >= kMaxDepth) {
                    // 深さの上限: 詰みと仮定する（手数は分からない。手数を限らない探索の間だけ使う）
                    table_.store_estimate(key, estimate_depth(cur_depth), {0, kInfinite});
                    result.numbers = {0, kInfinite};
                    result.length = kAssumedLength;
                    has_result = true;
                } else {
                    // 攻方の最後の王手（玉方が応じた後は指せない）の後の局面は、訪ねずに、ここで詰みかどうかだけを確かめる
                    const bool last_check = attack && remaining <= 2;
                    if (last_check && moves.size() < kEagerLastChecks && moves.size() >= cur_limit.dn) {
                        const Numbers estimate{1, static_cast<std::uint32_t>(moves.size())};
                        table_.store_estimate(key, estimate_depth(cur_depth), estimate);
                        result.numbers = estimate;
                        has_result = true;
                    } else {
                        std::vector<Child>& children = ws_.children[d];
                        prepare_children(cur_site, cur_depth, attack, last_check, cur_prev_move, moves, children);
                        VisitFrame frame;
                        frame.limit = cur_limit;
                        frame.depth = cur_depth;
                        frame.site = cur_site;
                        frame.key = key;
                        frame.start_nodes = start_nodes;
                        frame.attack = attack;
                        frame.use_pigou = (options_.congestion != nullptr && cur_depth <= options_.pigou_depth_limit);
                        ws_.frames.push_back(frame);
                        table_.on_path().push(key, cur_depth);
                    }
                }
            }

            if (aborted_) {
                unwind_all();
                return {};
            }

            // フェーズ B: 子の結果を親へ反映し、確定したフレームを畳みながら次に展開する子を選ぶ
            while (true) {
                if (has_result) {
                    if (ws_.frames.empty()) return result;
                    VisitFrame& parent = ws_.frames.back();
                    pos_.unmake_move(parent.active_move, parent.active_undo);
                    if (parent.use_pigou) options_.congestion->leave(parent.active_child_key);
                    parent.active_move = Move{};
                    Child& visited = ws_.children[static_cast<std::size_t>(parent.depth)][parent.best_idx];
                    visited.numbers = result.numbers;
                    visited.length = result.length;
                    visited.proof_hand = result.proof_hand;
                    visited.disproof_hand = result.disproof_hand;
                    visited.disproof = result.disproof;
                    has_result = false;
                }

                VisitFrame& frame = ws_.frames.back();
                const std::size_t d = static_cast<std::size_t>(frame.depth);
                const std::vector<Move>& moves = ws_.moves[d];
                std::vector<Child>& children = ws_.children[d];
                const Tally current = tally(children, frame.attack, frame.depth, frame.limit);
                const Numbers numbers = current.numbers;
                if (numbers.pn == 0 || numbers.dn == 0 ||
                    numbers.pn >= frame.limit.pn || numbers.dn >= frame.limit.dn) {
                    table_.on_path().pop(frame.key);
                    result = conclude(frame.key, frame.site, frame.depth, frame.attack, current,
                                      nodes_ - frame.start_nodes);
                    ws_.frames.pop_back();
                    if (aborted_) {
                        unwind_all();
                        return {};
                    }
                    has_result = true;
                    continue;
                }

                // 次に調べる子には、2 番目の子の見積もりを少し超えるまでの余裕を渡す
                std::uint32_t until_second = kInfinite;
                if (current.second < kInfinite) {
                    const std::uint64_t bonus =
                        options_.margin_div > 0
                            ? static_cast<std::uint64_t>(current.second) /
                                  static_cast<std::uint64_t>(options_.margin_div)
                            : 0;
                    until_second = saturated(std::uint64_t{current.second} + 1 + bonus, kInfinite);
                }
                Numbers child_limit;
                if (frame.attack) {
                    const std::uint32_t min_prog = saturated(
                        std::uint64_t{current.best_numbers.pn} + 1 + current.best_numbers.pn / 2, kInfinite);
                    child_limit.pn = std::min(frame.limit.pn,
                                              frame.use_pigou ? std::max(until_second, min_prog) : until_second);
                    child_limit.dn =
                        saturated(std::uint64_t{frame.limit.dn} - numbers.dn + current.best_numbers.dn, kInfinite);
                } else {
                    const std::uint32_t min_prog = saturated(
                        std::uint64_t{current.best_numbers.dn} + 1 + current.best_numbers.dn / 2, kInfinite);
                    child_limit.pn =
                        saturated(std::uint64_t{frame.limit.pn} - numbers.pn + current.best_numbers.pn, kInfinite);
                    child_limit.dn = std::min(frame.limit.dn,
                                              frame.use_pigou ? std::max(until_second, min_prog) : until_second);
                }
                const Move move = moves[current.best];
                const std::uint64_t child_key = children[current.best].key;
                const Site child_site = children[current.best].site;
                frame.best_idx = current.best;
                frame.active_move = move;
                frame.active_child_key = child_key;
                if (frame.use_pigou) options_.congestion->enter(child_key);
                pos_.make_move(move, frame.active_undo);

                cur_limit = child_limit;
                cur_depth = frame.depth + 1;
                cur_site = child_site;
                cur_prev_move = move;
                break;
            }
        }
    }

    Visit make_leaf_verdict(const Site& site, bool attack, int remaining, int depth) {
        const bool skip_store = (depth == 0 && has_root_exclusions());
        Visit leaf;
        if (!attack && pos_.is_in_check(pos_.side_to_move())) {
            leaf.numbers = {0, kInfinite};
            leaf.proof_hand = dom::with_defender_limits(pos_, attacker_, Hand{}, site.hand);
            if (!skip_store) store_proof(site, leaf.proof_hand, 0, 1);
        } else {
            leaf.disproof_hand =
                attack ? dom::compute_attack_leaf_disproof_hand(pos_, attacker_, site) : site.hand;
            if (!skip_store) store_refutation(site, leaf.disproof_hand, false, remaining, 1);
            leaf.numbers = {kInfinite, 0};
        }
        return leaf;
    }

    void prepare_children(const Site& site, int depth, bool attack, bool last_check, Move prev_move,
                          const std::vector<Move>& moves, std::vector<Child>& children) {
        children.assign(moves.size(), Child{});
        const Color defender = opposite(attacker_);
        const int def_king_sq = pos_.find_king(defender);
        const int king_row = def_king_sq >= 0 ? square_row(def_king_sq) : 0;
        const int king_col = def_king_sq >= 0 ? square_col(def_king_sq) : 0;
        const bool prev_was_non_king =
            prev_move.is_valid() && (prev_move.drop || prev_move.to != def_king_sq);
        const bool rank_checks = use_learned_order_ && options_.attack_pn_variant == 0 &&
                                 attack && !last_check && moves.size() > 1 && def_king_sq >= 0;
        int highest_priority = std::numeric_limits<int>::min();

        for (std::size_t i = 0; i < moves.size(); ++i) {
            const Move& move = moves[i];
            const int captured = pos_.piece_at(move.to);
            MoveUndo undo;
            pos_.make_move(move, undo);
            children[i].key = dom::key_of(pos_);
            children[i].site = dom::site_after(pos_, site, move, captured, attack);
            if (last_check) {
                const bool mated = judge_after_last_check(children[i]);
                pos_.unmake_move(move, undo);
                if (mated) {
                    children.resize(i + 1);
                    break;
                }
                continue;
            }
            if (rank_checks) {
                const int priority = tsume_ordering::score(move, captured, def_king_sq, attacker_);
                children[i].check_priority =
                    static_cast<std::int16_t>(std::clamp(priority, -32767, 32767));
            }
            bool prev_est_used = false;
            if (look_up(children[i], !attack, depth + 1, prev_est_used)) {
                pos_.unmake_move(move, undo);
                // 攻方は即詰み（length == 0）のみ即打ち切り（より短い既知証明の見逃しや仮定詰み短絡を防ぐ）。
                // 玉方は無条件・手数無制限の不詰が見つかれば残りの応手展開を省ける。
                if ((attack && children[i].numbers.pn == 0 && children[i].length == 0) ||
                    (!attack && children[i].numbers.dn == 0 &&
                     children[i].disproof.dependencies.none() && !children[i].disproof.limited)) {
                    children.resize(i + 1);
                    break;
                }
                continue;
            }
            pos_.unmake_move(move, undo);

            if (!prev_est_used) {
                if (!attack) {
                    if (move.drop) {
                        std::uint32_t dn =
                            1 + kDropWeight * static_cast<std::uint32_t>(dom::hand_kind(move.piece));
                        if (options_.unguarded_drop_penalty > 0 &&
                            !pos_.is_square_attacked(move.to, defender)) {
                            dn += options_.unguarded_drop_penalty;
                        }
                        children[i].numbers.dn = dn;
                    } else if (captured == 0 && def_king_sq >= 0 && move.from != def_king_sq) {
                        children[i].numbers.dn = 2;
                    }
                } else if (rank_checks) {
                    children[i].unvisited_check = true;
                    highest_priority = std::max<int>(highest_priority, children[i].check_priority);
                } else if (def_king_sq >= 0) {
                    children[i].numbers.pn =
                        attack_initial_pn(move, king_row, king_col, prev_move, prev_was_non_king);
                }
            }
        }
        // 新規の王手で最も有望なものの証明数を 1 とする。学習スコアは対数尤度を
        // 64 倍した整数で、1 単位離れるごとに証明数を足す（最大 4）。表から得た値は優先する。
        if (rank_checks) {
            for (Child& child : children) {
                if (child.unvisited_check) {
                    const int gap = (highest_priority - child.check_priority) / 64;
                    child.numbers.pn = static_cast<std::uint32_t>(1 + std::min(3, gap));
                }
            }
        }
    }

    // 攻方の最後の王手の後の局面（pos_ はその局面）。詰んでいれば true
    bool judge_after_last_check(Child& child) {
        const bool no_legal = !pos_.has_legal_move();
        if (no_legal && pos_.is_in_check(pos_.side_to_move())) {
            child.numbers = {0, kInfinite};
            child.length = 0;
            child.proof_hand = dom::with_defender_limits(pos_, attacker_, Hand{}, child.site.hand);
            store_proof(child.site, child.proof_hand, 0, 1);
            return true;
        }
        child.numbers = {kInfinite, 0};
        child.disproof.limited = !no_legal;
        child.disproof_hand = child.site.hand;
        return false;
    }

    // 局面の結論（詰み・不詰）がもう分かっていれば true
    bool concluded(std::uint64_t key, const Site& site, int remaining, Visit& result) const {
        if (const Proof* proof = table_.find_proof(site, remaining)) {
            result.numbers = {0, kInfinite};
            result.length = proof->length;
            result.proof_hand = proof->hand;
            return true;
        }
        if (const Refutation* ref = table_.find_refutation(site, remaining)) {
            result.numbers = {kInfinite, 0};
            result.disproof.limited = (ref->valid_up_to != kRefutedAlways);
            result.disproof_hand = ref->hand;
            return true;
        }
        if (max_plies_ == kUnlimited) {
            if (const Verdict* verdict = table_.find_verdict(key); verdict && verdict->assumed_mate) {
                result.numbers = {0, kInfinite};
                result.length = kAssumedLength;
                result.proof_hand = site.hand;
                return true;
            }
        }
        return false;
    }

    // 子の局面の結論か見積もりを表から引く。どちらも無ければ false（見積もりは初期値のまま）
    bool look_up(Child& child, bool child_attacks, int child_depth, bool& prev_est_used) const {
        prev_est_used = false;
        const int remaining = remaining_at(child_depth);
        Visit known;
        if (concluded(child.key, child.site, remaining, known)) {
            child.numbers = known.numbers;
            child.length = known.length;
            child.proof_hand = known.proof_hand;
            child.disproof_hand = known.disproof_hand;
            child.disproof = known.disproof;
            return true;
        }
        child.numbers = {kInfinite, 0};
        child.disproof_hand = child.site.hand;
        if (child_attacks && remaining <= 0) {
            child.disproof.limited = true;
            return true;
        }
        if (const int* on_path = table_.on_path().find(child.key)) {
            // 手順の途中の局面に戻る: 局面の繰り返しとして不詰に数える
            child.disproof.dependencies.add(child.key, *on_path);
            return true;
        }
        if (table_.recall_path_disproof(child.key, remaining, child.disproof)) return true;
        child.numbers = {};
        const int ed = estimate_depth(child_depth);
        if (use_prev_est_) {
            bool is_prev = false;
            if (const Numbers* est = table_.find_estimate_or_prev(child.key, ed, is_prev)) {
                if (!is_prev) {
                    child.numbers = *est;
                    if (est->pn == 0) child.length = kAssumedLength;
                    return true;
                }
                if (est->pn > 0 && est->pn < kInfinite) {
                    child.numbers = Numbers{std::max<std::uint32_t>(1, (est->pn + 1) / 2), 1};
                    prev_est_used = true;
                    return false;
                }
            }
            return false;
        }
        if (const Numbers* estimate = table_.find_estimate(child.key, ed)) {
            child.numbers = *estimate;
            if (estimate->pn == 0) child.length = kAssumedLength;
            return true;
        }
        return false;
    }

    Tally tally(const std::vector<Child>& children, bool attack, int depth, Numbers limit) const {
        Tally result;
        std::uint64_t sum_pn = 0;
        std::uint64_t sum_dn = 0;
        std::uint32_t min_pn = kInfinite;
        std::uint32_t min_dn = kInfinite;
        std::uint64_t best_cost = std::uint64_t{kInfinite} * 16ULL + 1;
        std::uint64_t second_cost = best_cost;
        std::uint64_t best_tie = 0;
        bool any_proven = false;
        bool any_disproven = false;
        int shortest = 0;
        int longest = 0;
        const bool use_tie = (options_.tie_break_seed != 0);
        const bool rank_checks = use_learned_order_ && options_.attack_pn_variant == 0 && attack;
        const bool use_pigou = (options_.congestion != nullptr && depth <= options_.pigou_depth_limit);

        for (std::size_t i = 0; i < children.size(); ++i) {
            const Numbers numbers = children[i].numbers;
            const int length = children[i].length;
            const Disproof& disproof = children[i].disproof;
            sum_pn += numbers.pn;
            sum_dn += numbers.dn;
            min_pn = std::min(min_pn, numbers.pn);
            min_dn = std::min(min_dn, numbers.dn);
            if (numbers.pn == 0) {
                if (!any_proven || length < shortest) {
                    shortest = length;
                    result.shortest = i;
                }
                if (!any_proven || length > longest) {
                    longest = length;
                    result.longest = i;
                }
                any_proven = true;
            }
            if (numbers.dn == 0) {
                if (attack) {
                    // 攻方手番の不詰は、全部の王手の不詰に頼る
                    result.disproof.dependencies.merge(disproof.dependencies);
                    result.disproof.limited |= disproof.limited;
                } else {
                    // 玉方手番の不詰は、1 つの応手に頼る。頼るものの少ない応手を選ぶ
                    const Disproof& chosen = result.disproof;
                    const bool independent = disproof.dependencies.none();
                    const bool chosen_independent = chosen.dependencies.none();
                    bool better = !any_disproven;
                    if (!better && independent != chosen_independent) better = independent;
                    else if (!better && disproof.limited != chosen.limited) better = !disproof.limited;
                    else if (!better && !independent) {
                        better = disproof.dependencies.shallowest > chosen.dependencies.shallowest;
                    }
                    if (better) {
                        result.disproof = disproof;
                        result.refuter = i;
                        result.disproof_hand = children[i].disproof_hand;
                    }
                }
                any_disproven = true;
            }

            const std::uint64_t cost = child_selection_cost(children[i], attack, limit, options_, use_pigou);
            if (cost < best_cost) {
                second_cost = best_cost;
                best_cost = cost;
                result.best = i;
                result.best_numbers = numbers;
                if (use_tie) best_tie = tie_hash(children[i].key, options_.tie_break_seed);
            } else if (cost == best_cost && use_tie) {
                second_cost = best_cost;
                if (const std::uint64_t h = tie_hash(children[i].key, options_.tie_break_seed); h < best_tie) {
                    best_tie = h;
                    result.best = i;
                    result.best_numbers = numbers;
                }
            } else if (cost == best_cost && rank_checks) {
                second_cost = best_cost;
                if (children[i].check_priority > children[result.best].check_priority) {
                    result.best = i;
                    result.best_numbers = numbers;
                }
            } else if (cost < second_cost) {
                second_cost = cost;
            }
        }
        result.second = static_cast<std::uint32_t>(std::min<std::uint64_t>(second_cost, kInfinite + 1));
        result.numbers = attack ? Numbers{min_pn, saturated(sum_dn, kInfinite)}
                                : Numbers{saturated(sum_pn, kInfinite), min_dn};
        result.length = std::min<int>(kAssumedLength, 1 + (attack ? shortest : longest));
        return result;
    }

    // 子の局面を調べ終えた局面の結論を表に覚え、親に返す値を作る
    Visit conclude(std::uint64_t key, const Site& site, int depth, bool attack,
                   const Tally& totals, std::uint64_t work) {
        const bool skip_root_store = (depth == 0 && has_root_exclusions());
        Visit result;
        result.numbers = totals.numbers;
        if (totals.numbers.pn == 0) {
            if (depth == 0) root_reply_ = ws_.moves[0][attack ? totals.shortest : totals.longest];
            result.length = totals.length;
            if (totals.length >= kAssumedLength) {
                result.proof_hand = site.hand;
                if (!skip_root_store) store_assumed_mate(key, work);
                return result;
            }
            const std::vector<Child>& children = ws_.children[static_cast<std::size_t>(depth)];
            if (attack) {
                // 詰ませる手の後の証明駒に、打った駒を足し、取った駒を引く
                const Move& move = ws_.moves[static_cast<std::size_t>(depth)][totals.shortest];
                result.proof_hand = children[totals.shortest].proof_hand;
                if (move.drop) {
                    result.proof_hand.add(dom::hand_kind(move.piece));
                } else if (const int captured = pos_.piece_at(move.to); captured != 0) {
                    result.proof_hand.remove(dom::hand_kind(piece_type(captured)));
                }
            } else {
                // 全部の応手の証明駒を満たす持駒
                for (const Child& child : children) result.proof_hand.raise(child.proof_hand);
                result.proof_hand = dom::with_defender_limits(pos_, attacker_, result.proof_hand, site.hand);
            }
            if (!skip_root_store) store_proof(site, result.proof_hand, totals.length, work);
            return result;
        }
        if (totals.numbers.dn != 0) {
            if (!skip_root_store) table_.store_estimate(key, estimate_depth(depth), totals.numbers);
            return result;
        }
        if (depth == 0 && !attack) root_reply_ = ws_.moves[0][totals.refuter];

        // 不詰: 頼っている局面のうち、この局面より上（今の手順の上）にあるものを親に伝える
        const Dependencies& all = totals.disproof.dependencies;
        Dependencies above;
        bool lost = false;
        for (int i = 0; i < all.count; ++i) {
            const std::uint64_t dependency = all.keys[static_cast<std::size_t>(i)];
            if (dependency == key) continue;
            const int* on_path = table_.on_path().find(dependency);
            if (!on_path) lost = true;
            else above.add(dependency, *on_path);
        }
        if (lost) {
            above.incomplete = true;
            above.shallowest = 0;
        } else if (all.incomplete && all.shallowest < depth) {
            above.incomplete = true;
            above.shallowest = std::min(above.shallowest, all.shallowest);
        }
        const bool limited = totals.disproof.limited;
        const int remaining = remaining_at(depth);
        result.disproof.limited = limited;
        result.disproof_hand = site.hand;
        if (above.none()) {
            const auto d = static_cast<std::size_t>(depth);
            result.disproof_hand =
                attack ? dom::compute_attack_node_disproof_hand(pos_, attacker_, site, ws_.moves[d], ws_.children[d])
                       : dom::compute_defense_disproof_hand(pos_, attacker_, site,
                                                            ws_.moves[d][totals.refuter], totals.disproof_hand);
            if (!skip_root_store) store_refutation(site, result.disproof_hand, limited, remaining, work);
            return result;
        }
        if (!above.incomplete && !skip_root_store) {
            table_.remember_path_disproof(key, above, limited ? remaining : kUnlimited);
        }
        result.disproof.dependencies = above;
        return result;
    }

    void store_proof(const Site& site, Hand proof_hand, int length, std::uint64_t work) {
        bool stored_new = false;
        if (!table_.store_proof(site, proof_hand, length, &stored_new)) {
            aborted_ = true;
            return;
        }
        if (options_.lemma_hub && stored_new && work >= options_.min_share_work && length < kAssumedLength) {
            ws_.sync_state.out_proofs.push_back(tsume_proof::SharedLemmaHub::SharedProof{
                site.board, proof_hand, static_cast<std::uint16_t>(length), options_.worker_id});
        }
    }

    void store_assumed_mate(std::uint64_t key, std::uint64_t work) {
        if (!table_.store_assumed_mate(key, work)) aborted_ = true;
    }

    void store_refutation(const Site& site, Hand disproof_hand, bool limited,
                          int remaining, std::uint64_t work) {
        bool stored_new = false;
        if (!table_.store_refutation(site, disproof_hand, limited, remaining, work, &stored_new)) {
            aborted_ = true;
            return;
        }
        if (options_.lemma_hub && stored_new && work >= options_.min_share_work) {
            const std::uint16_t valid =
                limited ? static_cast<std::uint16_t>(
                              std::clamp(remaining, 0, static_cast<int>(kRefutedAlways) - 1))
                        : kRefutedAlways;
            ws_.sync_state.out_refs.push_back(tsume_proof::SharedLemmaHub::SharedRefutation{
                site.board, disproof_hand, valid, options_.worker_id, saturated(work, kInfinite)});
        }
    }

    ProofTable& table_;
    Workspace& ws_;
    const SearchOptions& options_;
    Position pos_;
    Color attacker_ = Color::Black;
    StopGroup stops_;
    std::uint64_t node_limit_ = 0;
    bool use_learned_order_ = false;
    int max_plies_ = kUnlimited;
    int prev_run_max_plies_ = -1;
    bool use_prev_est_ = false;
    std::uint64_t nodes_ = 0;
    std::uint64_t reported_nodes_ = 0;
    bool aborted_ = false;
    bool cancelled_ = false;
    bool root_bound_tightened_ = false;
    Move root_reply_{};
    Clock::time_point deadline_;
};

// 証明された詰みから最短手数（攻方最短・玉方最長）と手順を非破壊に復元するリゾルバ
class ShortestLineResolver {
public:
    explicit ShortestLineResolver(DfpnCore& core) : core_(core) {}

    Settled settle(const Position& root_pos, int& plies, Move& move,
                   Clock::time_point deadline, int known_no_mate_plies) {
        return root_pos.side_to_move() == core_.attacker()
                   ? settle_attack(root_pos, plies, move, deadline, known_no_mate_plies)
                   : settle_defense(root_pos, plies, move, deadline);
    }

    void follow_line(const Position& root_pos, Result& result, Clock::time_point deadline) {
        Position cur = root_pos;
        std::vector<Move> line;
        int plies = result.plies;
        Move move = result.move;
        while (plies > 0) {
            if (!move.is_valid()) return;
            line.push_back(move);
            MoveUndo step_undo;
            cur.make_move(move, step_undo);
            if (--plies <= 0) break;
            if (cur.side_to_move() == core_.attacker()) {
                const Settled found = ensure_mating_move(cur, plies, move, deadline, false);
                if (found == Settled::Cancelled) result.status = Status::Cancelled;
                if (found != Settled::Exact) return;
                continue;
            }
            int length = plies;
            const Settled settled = settle_defense(cur, length, move, deadline);
            if (settled == Settled::Cancelled) result.status = Status::Cancelled;
            if (settled != Settled::Exact || length != plies) return;
        }
        result.line = std::move(line);
    }

    // PostSearchLevel::None 用: 最短確認（settle）を行わず、証明済みの合法詰み手順を復元する
    void follow_unsettled_line(const Position& root_pos, Result& result, Clock::time_point deadline) {
        Position cur = root_pos;
        std::vector<Move> line;
        int budget = std::max(0, result.plies);
        bool at_root = true;
        while (true) {
            const bool attack = cur.side_to_move() == core_.attacker();
            if (!attack) {
                std::vector<Move> replies;
                cur.generate_legal_moves(replies);
                if (replies.empty()) {
                    if (cur.is_in_check(cur.side_to_move())) {
                        result.line = std::move(line);
                        result.plies = static_cast<int>(result.line.size());
                        if (!result.line.empty()) result.move = result.line.front();
                    }
                    return;
                }
                if (budget <= 0) return;
                int best_len = -1;
                Move best_reply{};
                for (const Move& reply : replies) {
                    MoveUndo undo;
                    cur.make_move(reply, undo);
                    int len = core_.proven_length(cur);
                    bool cancelled = false;
                    if (len == kNoLength || len >= budget) {
                        const Result proved = core_.run_at(cur, budget - 1, deadline, false);
                        cancelled = (proved.status == Status::Cancelled);
                        if (proved.status == Status::Mate) len = proved.plies;
                        else len = kNoLength;
                    }
                    cur.unmake_move(reply, undo);
                    if (cancelled) {
                        result.status = Status::Cancelled;
                        return;
                    }
                    if (len == kNoLength) return;
                    if (len > best_len) {
                        best_len = len;
                        best_reply = reply;
                    }
                }
                if (!best_reply.is_valid()) return;
                line.push_back(best_reply);
                MoveUndo step_undo;
                cur.make_move(best_reply, step_undo);
                budget = best_len;
                at_root = false;
                continue;
            }
            if (budget <= 0) return;
            Move move{};
            if (at_root && result.move.is_valid() && !core_.is_excluded_root_move(result.move)) {
                MoveUndo undo;
                cur.make_move(result.move, undo);
                const int child_len = core_.proven_length(cur);
                cur.unmake_move(result.move, undo);
                if (child_len < budget) {
                    move = result.move;
                    budget = child_len;
                }
            }
            if (!move.is_valid()) {
                int next_budget = budget;
                const Settled found = ensure_mating_move(cur, next_budget, move, deadline, at_root);
                if (found == Settled::Cancelled) {
                    result.status = Status::Cancelled;
                    return;
                }
                if (found != Settled::Exact || !move.is_valid()) return;
                MoveUndo undo;
                cur.make_move(move, undo);
                const int child_len = core_.proven_length(cur);
                cur.unmake_move(move, undo);
                budget = (child_len != kNoLength) ? child_len : std::max(0, next_budget - 1);
            }
            line.push_back(move);
            MoveUndo step_undo;
            cur.make_move(move, step_undo);
            at_root = false;
        }
    }

private:
    // 攻方手番の局面: 証明した手数より 2 手短い手数では詰まないことを確かめ、詰んだらその手数からやり直す
    Settled settle_attack(const Position& pos, int& plies, Move& move,
                          Clock::time_point deadline, int known_no_mate_plies) {
        Settled settled = Settled::Exact;
        while (plies > 1 && plies - 2 > known_no_mate_plies) {
            const Result shorter = core_.run_at(pos, plies - 2, deadline, true);
            if (shorter.status == Status::TooLong || shorter.status == Status::NoMate) break;
            if (shorter.status != Status::Mate) {
                settled = shorter.status == Status::Cancelled ? Settled::Cancelled : Settled::Unverified;
                break;
            }
            plies = shorter.plies;
            core_.publish_best_plies(plies);
        }
        if (settled == Settled::Exact) settled = ensure_mating_move(pos, plies, move, deadline, true);
        return settled;
    }

    // 玉方手番の局面: 証明した手順がいちばん長い応手を選び、その後の局面がそれより 2 手短くは詰まないことを確かめる。
    // 短く詰んだら、その応手の長さを直して選び直す
    Settled settle_defense(const Position& pos, int& plies, Move& move, Clock::time_point deadline) {
        Position cur = pos;
        std::vector<Move> replies;
        cur.generate_legal_moves(replies);
        if (replies.empty()) {
            plies = 0;
            return Settled::Exact;
        }
        std::vector<int> lengths;
        lengths.reserve(replies.size());
        for (const Move& reply : replies) {
            MoveUndo undo;
            cur.make_move(reply, undo);
            int length = core_.proven_length(cur);
            bool cancelled = false;
            if (length == kNoLength && plies > 0) {
                // 並列共有証明で子展開を省いた局面は、残手数上限 plies - 1 で子の証明を補完する
                const Result proved = core_.run_at(cur, plies - 1, deadline, false);
                cancelled = (proved.status == Status::Cancelled);
                if (proved.status == Status::Mate) length = proved.plies;
            }
            cur.unmake_move(reply, undo);
            if (cancelled) return Settled::Cancelled;
            if (length == kNoLength) return Settled::Unverified;
            lengths.push_back(length);
        }
        while (true) {
            const std::size_t longest = static_cast<std::size_t>(
                std::max_element(lengths.begin(), lengths.end()) - lengths.begin());
            move = replies[longest];
            plies = 1 + lengths[longest];
            if (lengths[longest] <= 1) return Settled::Exact;
            MoveUndo undo;
            cur.make_move(replies[longest], undo);
            const Result shorter = core_.run_at(cur, lengths[longest] - 2, deadline, false);
            cur.unmake_move(replies[longest], undo);
            if (shorter.status == Status::TooLong || shorter.status == Status::NoMate) return Settled::Exact;
            if (shorter.status == Status::Cancelled) return Settled::Cancelled;
            if (shorter.status != Status::Mate) return Settled::Unverified;
            lengths[longest] = shorter.plies;
        }
    }

    // 攻方手番の局面で、plies 手より短く詰む王手のうち、後の局面の詰みがいちばん短いもの
    bool find_mating_move(const Position& pos, int plies, Move& move, bool is_root) const {
        Position cur = pos;
        std::vector<Move> checks;
        cur.generate_checking_moves(checks);
        int shortest = plies;
        bool found = false;
        for (const Move& check : checks) {
            if (is_root && core_.is_excluded_root_move(check)) continue;
            MoveUndo undo;
            cur.make_move(check, undo);
            const int length = core_.proven_length(cur);
            cur.unmake_move(check, undo);
            if (length >= shortest) continue;
            shortest = length;
            move = check;
            found = true;
        }
        return found;
    }

    Settled ensure_mating_move(const Position& pos, int plies, Move& move,
                               Clock::time_point deadline, bool is_root) {
        if (find_mating_move(pos, plies, move, is_root)) return Settled::Exact;
        // 並列共有証明で子展開を省いた攻方局面は、残手数上限 plies で詰み手を補完する
        const Result proved = core_.run_at(pos, plies, deadline, false);
        if (proved.status == Status::Cancelled) return Settled::Cancelled;
        return (proved.status == Status::Mate && find_mating_move(pos, plies, move, is_root))
                   ? Settled::Exact
                   : Settled::Unverified;
    }

    DfpnCore& core_;
};

}  // namespace

namespace {

std::size_t floor_pow2_slots(std::size_t value, std::size_t min_slots) {
    std::size_t slots = min_slots;
    while (slots <= std::numeric_limits<std::size_t>::max() / 2 && slots * 2 <= value) {
        slots *= 2;
    }
    return slots;
}

constexpr std::size_t kVerdictSlotBytes = 17;
constexpr std::size_t kProofHeadSlotBytes = 17;
constexpr std::size_t kProofEntryBytes = 24;
constexpr std::size_t kRefutationHeadSlotBytes = 17;
constexpr std::size_t kRefutationEntryBytes = 32;
constexpr std::size_t kEstimateBucketBytes = 80;
constexpr std::size_t kPathDisproofSlotBytes = 72;

}  // namespace

TsumeDfpnSearch::TableLimits TsumeDfpnSearch::TableLimits::for_memory_mb(std::size_t memory_mb) {
    const std::size_t clamped_mb = std::clamp<std::size_t>(memory_mb, 1, 65536);
    const std::size_t budget = clamped_mb * 1024ULL * 1024ULL;

    TableLimits limits;
    // 配分: 見積もり 35%、不詰結論 30%、詰み結論 23%、経路依存不詰 10%、仮定詰み 2%
    // （2 のべき乗切り下げにより実最大使用量は予算の約 78% となり、倍増・退避時のピークも予算内に収まる）
    limits.max_estimate_buckets =
        floor_pow2_slots((budget * 35 / 100) / kEstimateBucketBytes, tsume_proof::kMinSlots);
    limits.max_refutation_slots = floor_pow2_slots(
        (budget * 30 / 100) / (kRefutationHeadSlotBytes + kRefutationEntryBytes), tsume_proof::kMinSlots);
    limits.max_refutations = limits.max_refutation_slots;
    limits.max_proof_slots = floor_pow2_slots(
        (budget * 23 / 100) / (kProofHeadSlotBytes + kProofEntryBytes), tsume_proof::kMinSlots);
    limits.max_proofs = limits.max_proof_slots;
    limits.max_path_disproof_slots =
        floor_pow2_slots((budget * 10 / 100) / kPathDisproofSlotBytes, tsume_proof::kMinSlots);
    limits.verdict_slots = std::min(
        tsume_proof::kMaxVerdictSlotsCap,
        floor_pow2_slots((budget * 2 / 100) / kVerdictSlotBytes, tsume_proof::kMinSlots));

    limits.initial_slots = std::min({tsume_proof::kInitialSlots, limits.max_proof_slots,
                                     limits.max_refutation_slots, limits.verdict_slots});
    limits.initial_estimate_buckets =
        std::min(tsume_proof::kInitialEstimateBuckets, limits.max_estimate_buckets);
    limits.initial_path_disproof_slots =
        std::min(tsume_proof::kInitialPathDisproofSlots, limits.max_path_disproof_slots);
    return limits;
}

std::size_t TsumeDfpnSearch::TableLimits::max_memory_bytes() const {
    const std::size_t ref_slots = max_refutation_slots > 0 ? max_refutation_slots : verdict_slots;
    const std::size_t ref_entries = max_refutations > 0 ? max_refutations : ref_slots;
    return verdict_slots * kVerdictSlotBytes + max_proof_slots * kProofHeadSlotBytes +
           max_proofs * kProofEntryBytes + ref_slots * kRefutationHeadSlotBytes +
           ref_entries * kRefutationEntryBytes + max_estimate_buckets * kEstimateBucketBytes +
           max_path_disproof_slots * kPathDisproofSlotBytes;
}

TsumeDfpnSearch::TsumeDfpnSearch(TableLimits limits)
    : table_(limits.verdict_slots, limits.initial_slots, limits.initial_estimate_buckets,
             limits.initial_path_disproof_slots) {
    table_.set_proof_limits(limits.max_proof_slots, limits.max_proofs);
    if (limits.max_refutation_slots > 0 || limits.max_refutations > 0) {
        const std::size_t ref_slots =
            limits.max_refutation_slots > 0 ? limits.max_refutation_slots : limits.verdict_slots;
        const std::size_t ref_entries = limits.max_refutations > 0 ? limits.max_refutations : ref_slots;
        table_.set_refutation_limits(ref_slots, ref_entries);
    }
    table_.set_estimate_max_buckets(limits.max_estimate_buckets);
    table_.set_path_disproof_max_slots(limits.max_path_disproof_slots);
}

TsumeDfpnSearch::TableLimits TsumeDfpnSearch::table_limits() const {
    TableLimits limits;
    limits.verdict_slots = table_.verdict_slots();
    limits.max_proof_slots = table_.max_proof_slots();
    limits.max_proofs = table_.max_proofs();
    limits.max_refutation_slots = table_.max_refutation_slots();
    limits.max_refutations = table_.max_refutations();
    limits.max_estimate_buckets = table_.max_estimate_buckets();
    limits.max_path_disproof_slots = table_.max_path_disproof_slots();
    return limits;
}

void TsumeDfpnSearch::reset_conclusions() {
    table_.begin_search(false);
}

int TsumeDfpnSearch::seed_main_line_proofs(const Position& start_pos, Color attacker,
                                           const std::vector<Move>& pv) {
    if (!table_.is_initialized()) table_.begin_search(false);
    Position cur = start_pos;
    const int total_plies = static_cast<int>(pv.size());
    int seeded = 0;
    for (int t = 0; t <= total_plies; ++t) {
        const Site site = dom::site_of(cur, attacker);
        const int rem = total_plies - t;
        Hand proof_hand = site.hand;
        if (t == total_plies && !cur.has_legal_move() && cur.is_in_check(cur.side_to_move())) {
            proof_hand = dom::with_defender_limits(cur, attacker, Hand{}, site.hand);
        }
        bool stored_new = false;
        if (table_.store_proof(site, proof_hand, rem, &stored_new) && stored_new) ++seeded;
        if (t < total_plies) {
            const Move& step = pv[static_cast<std::size_t>(t)];
            if (!step.is_valid()) break;
            MoveUndo step_undo;
            cur.make_move(step, step_undo);
        }
    }
    return seeded;
}

Result TsumeDfpnSearch::solve(const Position& position, Color attacker, int max_plies,
                              int time_limit_ms, const std::atomic_bool& stop,
                              const std::atomic_bool* also_stop) {
    return solve_with_stops(position, attacker, max_plies, time_limit_ms,
                            StopGroup{{{&stop, also_stop, nullptr}}}, false);
}

Result TsumeDfpnSearch::solve_line(const Position& position, Color attacker, int max_plies,
                                   int time_limit_ms, const std::atomic_bool& stop,
                                   const std::atomic_bool* also_stop) {
    return solve_with_stops(position, attacker, max_plies, time_limit_ms,
                            StopGroup{{{&stop, also_stop, nullptr}}}, true);
}

Result TsumeDfpnSearch::solve_bounded_line(const Position& position, Color attacker, int max_plies,
                                           int time_limit_ms, const std::atomic_bool& stop,
                                           const std::atomic_bool* also_stop,
                                           int known_no_mate_plies) {
    return solve_with_stops(position, attacker, max_plies, time_limit_ms,
                            StopGroup{{{&stop, also_stop, nullptr}}}, true, true, known_no_mate_plies);
}

Result TsumeDfpnSearch::solve_with_stops(const Position& position, Color attacker, int max_plies,
                                         int time_limit_ms, const StopGroup& stops, bool want_line,
                                         bool direct_bounded, int known_no_mate_plies) {
    if (stops.is_stopped()) {
        Result cancelled;
        cancelled.status = Status::Cancelled;
        return cancelled;
    }
    DfpnCore core(table_, workspace_, options_, position, attacker, stops, node_limit_, use_learned_order_);

    const Clock::time_point start = Clock::now();
    const Clock::time_point deadline =
        time_limit_ms > 0 ? start + std::chrono::milliseconds(time_limit_ms) : Clock::time_point::max();
    const bool bounded = max_plies >= 0 && max_plies <= tsume_proof::kMaxDepth;

    Result result;
    if (bounded && max_plies == 0) {
        result = core.run_at(position, 0, deadline, false);
    } else if (bounded && direct_bounded) {
        // 短予算・手数制限付き探索: 既知不詰手数 + 2 から 2 手刻みで段階的に上限を引き上げ、
        // 同一 ProofTable の証明駒・反証駒優越表を引き継ぎながら最短詰みを直接確定する。
        const bool attack_root = position.side_to_move() == attacker;
        int start_plies = known_no_mate_plies > 0 ? known_no_mate_plies + 2 : (attack_root ? 1 : 0);
        if ((start_plies % 2) != (attack_root ? 1 : 0)) ++start_plies;
        int proven_no_mate = known_no_mate_plies;
        for (int bound = start_plies; bound <= max_plies; bound += 2) {
            result = core.run_at(position, bound, deadline, false);
            if (result.status != Status::TooLong) break;
            proven_no_mate = bound;
        }
        known_no_mate_plies = proven_no_mate;
    } else {
        // 1) 手数を限らずに調べる（何手かけても詰まないことは、こちらが早く分かる）。
        //    手数を限るときは、短い時間（100ms 以下）でも 2) に時間を残すため、全体の半分までに抑える。
        Clock::time_point first_deadline = deadline;
        if (bounded && time_limit_ms > 0) {
            const int half_budget = std::max(1, time_limit_ms / 2);
            const int share =
                std::min(half_budget, std::max(time_limit_ms / kUnlimitedShare, kUnlimitedMinMs));
            first_deadline = std::min(deadline, start + std::chrono::milliseconds(share));
        }
        result = core.run_at(position, kUnlimited, first_deadline, false);
        if (core.root_bound_tightened() && options_.shared_best_plies) {
            const int best = options_.shared_best_plies->load(std::memory_order_acquire);
            if (best > 0 && best < kUnlimited) {
                const int target = bounded ? std::min(max_plies, best) : best;
                result = core.run_at(position, target, deadline, false);
            }
        }
        const bool too_long_proof =
            result.status == Status::Mate && max_plies >= 0 && result.plies > max_plies;
        if (bounded && (too_long_proof || result.status == Status::Unknown)) {
            // 2) 手数の上限までに詰むかを調べる。1) の詰み・不詰の結論は引き継ぐ。
            result = core.run_at(position, max_plies, deadline, false);
        } else if (too_long_proof) {
            result = Result{};
        } else if (result.status == Status::Unknown && !core.aborted()) {
            // 時間は残っているのに結論が出なかった（深さの上限で詰みと仮定した局面に頼った）:
            // 深さの上限までの手数で調べ直す。
            result = core.run_at(position, tsume_proof::kMaxDepth, deadline, false);
            if (result.status == Status::TooLong) result = Result{};
        }
    }

    if (result.status == Status::Mate) {
        core.publish_best_plies(result.plies);
        ShortestLineResolver resolver(core);
        if (options_.verify_min_length) {
            // 3) 最短の手数と、最初の手を確かめる。
            const Settled settled =
                resolver.settle(position, result.plies, result.move, deadline, known_no_mate_plies);
            if (settled == Settled::Cancelled) result.status = Status::Cancelled;
            result.exact = (settled == Settled::Exact);
            if (want_line && result.exact) resolver.follow_line(position, result, deadline);
        } else {
            // PostSearchLevel=None: 最短化（settle）を省き、証明表から合法な詰み手順を即座に復元する。
            result.exact = false;
            if (want_line) {
                resolver.follow_unsettled_line(position, result, deadline);
            } else if (!result.move.is_valid() && position.side_to_move() == attacker && result.plies > 0) {
                // 手順復元不要でも初手だけ補完する
                Result probe = result;
                resolver.follow_unsettled_line(position, probe, deadline);
                if (!probe.line.empty()) result.move = probe.line.front();
            }
        }
    }
    core.flush_live_nodes();
    if (options_.progress_hashfull) {
        const int hf = core.hashfull_permille();
        int prev = options_.progress_hashfull->load(std::memory_order_relaxed);
        while (hf > prev &&
               !options_.progress_hashfull->compare_exchange_weak(prev, hf, std::memory_order_relaxed)) {
        }
    }
    result.nodes = core.nodes();
    result.discarded_verdicts = core.discarded_verdicts();
    return result;
}

}  // namespace shogi

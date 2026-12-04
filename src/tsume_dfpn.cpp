// 証明数探索（df-pn）による、王手の連続で詰むか・詰まないかの判定。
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
#include <cstddef>
#include <limits>

namespace shogi {

namespace {

using tsume_proof::kAssumedLength;
using tsume_proof::kInfinite;
using tsume_proof::kNoLength;
using tsume_proof::kRefutedAlways;
using tsume_proof::kUnlimited;

// 表は鍵 0 を空きに使うので、0 は 1 に読み替える
std::uint64_t key_of(const Position& position) {
    const std::uint64_t key = position.position_key();
    return key == 0 ? 1 : key;
}

std::uint32_t saturated(std::uint64_t value, std::uint32_t infinite) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(value, infinite));
}

// 持駒の種類の番号（歩 0 … 飛 6）。成駒は元の駒に戻して数える
int hand_kind(PieceType type) {
    return static_cast<int>(unpromote(type)) - 1;
}

PieceType hand_piece(int kind) {
    return static_cast<PieceType>(kind + 1);
}

}  // namespace

TsumeDfpnSearch::TsumeDfpnSearch(TableLimits limits) : table_(limits.verdict_slots) {}

TsumeDfpnSearch::Result TsumeDfpnSearch::solve(const Position& position, Color attacker, int max_plies,
                                               int time_limit_ms, const std::atomic_bool& stop,
                                               const std::atomic_bool* also_stop) {
    return search(position, attacker, max_plies, time_limit_ms, stop, also_stop, false);
}

TsumeDfpnSearch::Result TsumeDfpnSearch::solve_line(const Position& position, Color attacker,
                                                    int max_plies, int time_limit_ms,
                                                    const std::atomic_bool& stop,
                                                    const std::atomic_bool* also_stop) {
    return search(position, attacker, max_plies, time_limit_ms, stop, also_stop, true);
}

TsumeDfpnSearch::Result TsumeDfpnSearch::search(const Position& position, Color attacker, int max_plies,
                                                int time_limit_ms, const std::atomic_bool& stop,
                                                const std::atomic_bool* also_stop, bool want_line) {
    using Clock = std::chrono::steady_clock;
    position_ = position;
    attacker_ = attacker;
    stop_ = &stop;
    also_stop_ = also_stop;
    table_.begin_search();
    moves_.resize(static_cast<std::size_t>(kMaxPlies) + 1);
    children_.resize(static_cast<std::size_t>(kMaxPlies) + 1);
    nodes_ = 0;

    const TimePoint start = Clock::now();
    const TimePoint deadline = time_limit_ms > 0 ? start + std::chrono::milliseconds(time_limit_ms)
                                                 : TimePoint::max();
    const bool bounded = max_plies >= 0 && max_plies <= kMaxPlies;

    Result result;
    if (bounded && max_plies == 0) {
        result = run(0, deadline);
    } else {
        // 1) 手数を限らずに調べる（何手かけても詰まないことは、こちらが早く分かる）。
        //    手数を限るときは、短い時間（100ms 以下）でも 2) に時間を残すため、全体の半分までに抑える。
        TimePoint first_deadline = deadline;
        if (bounded && time_limit_ms > 0) {
            const int half_budget = std::max(1, time_limit_ms / 2);
            const int share =
                std::min(half_budget, std::max(time_limit_ms / kUnlimitedShare, kUnlimitedMinMs));
            first_deadline = std::min(deadline, start + std::chrono::milliseconds(share));
        }
        result = run(kUnlimited, first_deadline);
        const bool too_long_proof =
            result.status == Status::Mate && max_plies >= 0 && result.plies > max_plies;
        if (bounded && (too_long_proof || result.status == Status::Unknown)) {
            // 2) 手数の上限までに詰むかを調べる。1) の詰み・不詰の結論は引き継ぐ。
            result = run(max_plies, deadline);
        } else if (too_long_proof) {
            result = Result{};
        } else if (result.status == Status::Unknown && !aborted_) {
            // 時間は残っているのに結論が出なかった（深さの上限で詰みと仮定した局面に頼った）:
            // 深さの上限までの手数で調べ直す。
            result = run(kMaxPlies, deadline);
            if (result.status == Status::TooLong) result = Result{};
        }
    }
    if (result.status == Status::Mate) {
        // 3) 最短の手数と、最初の手を確かめる。
        const Settled settled = settle(result.plies, result.move, deadline);
        if (settled == Settled::Cancelled) result.status = Status::Cancelled;
        result.exact = settled == Settled::Exact;
        if (want_line && result.exact) follow_line(result, deadline);
    }
    result.nodes = nodes_;
    result.discarded_verdicts = table_.discarded_verdicts();
    return result;
}

TsumeDfpnSearch::Result TsumeDfpnSearch::run(int max_plies, TimePoint deadline) {
    max_plies_ = max_plies;
    deadline_ = deadline;
    table_.begin_run();
    aborted_ = false;
    cancelled_ = false;
    root_reply_ = Move{};

    Result result;
    check_limits();
    const Visit root = aborted_ ? Visit{} : visit({kInfinite, kInfinite}, 0, site_of(position_));
    if (cancelled_) {
        result.status = Status::Cancelled;
    } else if (aborted_) {
        result.status = Status::Unknown;
    } else if (root.numbers.dn == 0 && root.disproof.dependencies.none()) {
        result.status = root.disproof.limited ? Status::TooLong : Status::NoMate;
        result.move = root_reply_;
        if (!result.move.is_valid() && position_.side_to_move() != attacker_) {
            std::vector<Move> replies;
            position_.generate_legal_moves(replies);
            if (!replies.empty()) result.move = replies.front();
        }
    } else if (root.numbers.pn == 0 && root.length < kAssumedLength) {
        result.status = Status::Mate;
        result.plies = root.length;
        result.move = root_reply_;
    }
    return result;
}

TsumeDfpnSearch::Settled TsumeDfpnSearch::settle(int& plies, Move& move, TimePoint deadline) {
    return position_.side_to_move() == attacker_ ? settle_attack(plies, move, deadline)
                                                 : settle_defense(plies, move, deadline);
}

// 攻方手番の局面: 証明した手数より 2 手短い手数では詰まないことを確かめ、詰んだらその手数からやり直す
TsumeDfpnSearch::Settled TsumeDfpnSearch::settle_attack(int& plies, Move& move, TimePoint deadline) {
    Settled settled = Settled::Exact;
    while (plies > 1) {
        const Result shorter = run(plies - 2, deadline);
        if (shorter.status == Status::TooLong || shorter.status == Status::NoMate) break;
        if (shorter.status != Status::Mate) {
            settled = shorter.status == Status::Cancelled ? Settled::Cancelled : Settled::Unverified;
            break;
        }
        plies = shorter.plies;
    }
    if (!find_mating_move(plies, move) && settled == Settled::Exact) settled = Settled::Unverified;
    return settled;
}

// 玉方手番の局面: 証明した手順がいちばん長い応手を選び、その後の局面がそれより 2 手短くは詰まないことを確かめる。
// 短く詰んだら、その応手の長さを直して選び直す
TsumeDfpnSearch::Settled TsumeDfpnSearch::settle_defense(int& plies, Move& move, TimePoint deadline) {
    std::vector<Move> replies;
    position_.generate_legal_moves(replies);
    if (replies.empty()) {
        plies = 0;
        return Settled::Exact;
    }
    std::vector<int> lengths;
    lengths.reserve(replies.size());
    for (const Move& reply : replies) {
        MoveUndo undo;
        position_.make_move(reply, undo);
        const int length = proven_length(position_);
        position_.unmake_move(reply, undo);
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
        position_.make_move(replies[longest], undo);
        const Result shorter = run(lengths[longest] - 2, deadline);
        position_.unmake_move(replies[longest], undo);
        if (shorter.status == Status::TooLong || shorter.status == Status::NoMate) return Settled::Exact;
        if (shorter.status == Status::Cancelled) return Settled::Cancelled;
        if (shorter.status != Status::Mate) return Settled::Unverified;
        lengths[longest] = shorter.plies;
    }
}

// 攻方手番の局面で、plies 手より短く詰む王手のうち、後の局面の詰みがいちばん短いもの
bool TsumeDfpnSearch::find_mating_move(int plies, Move& move) {
    std::vector<Move> checks;
    position_.generate_checking_moves(checks);
    int shortest = plies;
    bool found = false;
    for (const Move& check : checks) {
        MoveUndo undo;
        position_.make_move(check, undo);
        const int length = proven_length(position_);
        position_.unmake_move(check, undo);
        if (length >= shortest) continue;
        shortest = length;
        move = check;
        found = true;
    }
    return found;
}

// 最短の手数を確かめた詰みの、詰みまでの手順をたどる。position_ は手順の先へ進めたままにする
void TsumeDfpnSearch::follow_line(Result& result, TimePoint deadline) {
    std::vector<Move> line;
    int plies = result.plies;
    Move move = result.move;
    while (true) {
        if (!move.is_valid()) return;
        line.push_back(move);
        position_.do_move(move);
        if (--plies <= 0) break;
        if (position_.side_to_move() == attacker_) {
            if (!find_mating_move(plies, move)) return;
            continue;
        }
        int length = plies;
        const Settled settled = settle_defense(length, move, deadline);
        if (settled == Settled::Cancelled) result.status = Status::Cancelled;
        if (settled != Settled::Exact || length != plies) return;
    }
    result.line = std::move(line);
}

void TsumeDfpnSearch::check_limits() {
    if (stop_->load(std::memory_order_relaxed) ||
        (also_stop_ != nullptr && also_stop_->load(std::memory_order_relaxed))) {
        aborted_ = true;
        cancelled_ = true;
    } else if (std::chrono::steady_clock::now() >= deadline_) {
        aborted_ = true;
    }
}

TsumeDfpnSearch::Visit TsumeDfpnSearch::visit(Numbers limit, int depth, const Site& site) {
    const std::uint64_t start_nodes = nodes_;
    ++nodes_;
    if ((nodes_ & 1023) == 0) check_limits();
    if (aborted_) return {};

    const bool attack = position_.side_to_move() == attacker_;
    const int remaining = remaining_at(depth);
    Visit out_of_plies;
    out_of_plies.numbers = {kInfinite, 0};
    out_of_plies.disproof.limited = true;
    if (attack && remaining <= 0) return out_of_plies;

    const std::uint64_t key = key_of(position_);
    Visit known;
    if (depth > 0 && concluded(key, site, remaining, known)) return known;

    std::vector<Move>& moves = moves_[static_cast<std::size_t>(depth)];
    if (attack) {
        position_.generate_checking_moves(moves);
    } else {
        position_.generate_legal_moves(moves);
    }

    if (moves.empty()) {
        Visit leaf;
        if (!attack && position_.is_in_check(position_.side_to_move())) {
            leaf.numbers = {0, kInfinite};
            leaf.proof_hand = with_defender_limits(Hand{}, site.hand);
            store_proof(site, leaf.proof_hand, 0);
        } else {
            store_refutation(key, false, remaining, 1);
            leaf.numbers = {kInfinite, 0};
        }
        return leaf;
    }
    if (remaining <= 0) {
        store_refutation(key, true, 0, 1);
        return out_of_plies;
    }
    if (depth >= kMaxPlies) {
        // 深さの上限: 詰みと仮定する（手数は分からない。手数を限らない探索の間だけ使う）
        table_.store_estimate(key, depth, {0, kInfinite});
        Visit assumed;
        assumed.numbers = {0, kInfinite};
        assumed.length = kAssumedLength;
        return assumed;
    }

    // 攻方の最後の王手（玉方が応じた後は指せない）の後の局面は、訪ねずに、ここで詰みかどうかだけを確かめる
    const bool last_check = attack && remaining <= 2;
    if (last_check && moves.size() < kEagerLastChecks && moves.size() >= limit.dn) {
        const Numbers estimate{1, static_cast<std::uint32_t>(moves.size())};
        table_.store_estimate(key, depth, estimate);
        Visit unresolved;
        unresolved.numbers = estimate;
        return unresolved;
    }

    std::vector<Child>& children = children_[static_cast<std::size_t>(depth)];
    prepare_children(site, depth, attack, last_check, moves, children);
    const Tally current = search_children(key, depth, attack, limit, moves, children);
    if (aborted_) return {};
    return conclude(key, site, depth, attack, current, nodes_ - start_nodes);
}

void TsumeDfpnSearch::prepare_children(const Site& site, int depth, bool attack, bool last_check,
                                       const std::vector<Move>& moves, std::vector<Child>& children) {
    children.assign(moves.size(), Child{});
    const bool rank_checks = use_learned_order_ && attack && !last_check && moves.size() > 1;
    const int king = rank_checks ? position_.find_king(opposite(attacker_)) : -1;
    int highest_priority = std::numeric_limits<int>::min();
    for (std::size_t i = 0; i < moves.size(); ++i) {
        const Move& move = moves[i];
        const int captured = position_.piece_at(move.to);
        MoveUndo undo;
        position_.make_move(move, undo);
        children[i].key = key_of(position_);
        children[i].site = site_after(site, move, captured, attack);
        const bool mated = last_check && judge_after_last_check(children[i]);
        position_.unmake_move(move, undo);
        if (mated) break;
        if (last_check) continue;
        if (king >= 0) {
            const int priority = tsume_ordering::score(move, captured, king, attacker_);
            children[i].check_priority = static_cast<std::int16_t>(std::clamp(priority, -32767, 32767));
        }
        if (look_up(children[i], !attack, depth + 1)) continue;
        if (king >= 0) {
            children[i].unvisited_check = true;
            highest_priority = std::max<int>(highest_priority, children[i].check_priority);
        } else if (!attack && move.drop) {
            children[i].numbers.dn = 1 + kDropWeight * static_cast<std::uint32_t>(hand_kind(move.piece));
        }
    }
    // 新規の王手で最も有望なものの証明数を 1 とする。学習スコアは対数尤度を
    // 64 倍した整数で、1 単位離れるごとに証明数を足す（最大 4）。表から得た値は優先する。
    if (king >= 0) {
        for (Child& child : children) {
            if (child.unvisited_check) {
                const int gap = (highest_priority - child.check_priority) / 64;
                child.numbers.pn = static_cast<std::uint32_t>(1 + std::min(3, gap));
            }
        }
    }
}

TsumeDfpnSearch::Tally TsumeDfpnSearch::search_children(std::uint64_t key, int depth, bool attack,
                                                        Numbers limit, const std::vector<Move>& moves,
                                                        std::vector<Child>& children) {
    table_.on_path().push(key, depth);
    Tally current;
    while (true) {
        current = tally(children, attack);
        const Numbers numbers = current.numbers;
        if (numbers.pn == 0 || numbers.dn == 0 || numbers.pn >= limit.pn || numbers.dn >= limit.dn) break;

        // 次に調べる子には、2 番目の子の見積もりを少し超えるまでの余裕を渡す
        const std::uint32_t until_second =
            current.second >= kInfinite
                ? kInfinite
                : saturated(std::uint64_t{current.second} + 1 + current.second / 4, kInfinite);
        Numbers child_limit;
        if (attack) {
            child_limit.pn = std::min(limit.pn, until_second);
            child_limit.dn =
                saturated(std::uint64_t{limit.dn} - numbers.dn + current.best_numbers.dn, kInfinite);
        } else {
            child_limit.pn =
                saturated(std::uint64_t{limit.pn} - numbers.pn + current.best_numbers.pn, kInfinite);
            child_limit.dn = std::min(limit.dn, until_second);
        }
        const Move move = moves[current.best];
        MoveUndo undo;
        position_.make_move(move, undo);
        const Visit child = visit(child_limit, depth + 1, children[current.best].site);
        position_.unmake_move(move, undo);
        if (aborted_) break;
        Child& visited = children[current.best];
        visited.numbers = child.numbers;
        visited.length = child.length;
        visited.proof_hand = child.proof_hand;
        visited.disproof = child.disproof;
    }
    table_.on_path().pop(key);
    return current;
}

// 攻方の最後の王手の後の局面（position_ はその局面）。詰んでいれば true
bool TsumeDfpnSearch::judge_after_last_check(Child& child) {
    const bool has_reply = position_.has_legal_move();
    if (!has_reply && position_.is_in_check(position_.side_to_move())) {
        child.numbers = {0, kInfinite};
        child.length = 0;
        child.proof_hand = with_defender_limits(Hand{}, child.site.hand);
        store_proof(child.site, child.proof_hand, 0);
        return true;
    }
    child.numbers = {kInfinite, 0};
    child.disproof.limited = has_reply;
    return false;
}

// 局面の結論（詰み・不詰）がもう分かっていれば true
bool TsumeDfpnSearch::concluded(std::uint64_t key, const Site& site, int remaining, Visit& result) const {
    if (const Proof* proof = table_.find_proof(site, remaining)) {
        result.numbers = {0, kInfinite};
        result.length = proof->length;
        result.proof_hand = proof->hand;
        return true;
    }
    const Verdict* verdict = table_.find_verdict(key);
    if (!verdict) return false;
    if (verdict->assumed_mate && max_plies_ == kUnlimited) {
        result.numbers = {0, kInfinite};
        result.length = kAssumedLength;
        result.proof_hand = site.hand;
        return true;
    }
    const bool always = verdict->refuted == kRefutedAlways;
    if (always || (verdict->refuted != 0 && static_cast<int>(verdict->refuted) > remaining)) {
        result.numbers = {kInfinite, 0};
        result.disproof.limited = !always;
        return true;
    }
    return false;
}

// 子の局面の結論か見積もりを表から引く。どちらも無ければ false（見積もりは初期値のまま）
bool TsumeDfpnSearch::look_up(Child& child, bool child_attacks, int child_depth) const {
    const int remaining = remaining_at(child_depth);
    Visit known;
    if (concluded(child.key, child.site, remaining, known)) {
        child.numbers = known.numbers;
        child.length = known.length;
        child.proof_hand = known.proof_hand;
        child.disproof = known.disproof;
        return true;
    }
    child.numbers = {kInfinite, 0};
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
    if (const Numbers* estimate = table_.find_estimate(child.key, child_depth)) {
        child.numbers = *estimate;
        if (estimate->pn == 0) child.length = kAssumedLength;
        return true;
    }
    return false;
}

TsumeDfpnSearch::Tally TsumeDfpnSearch::tally(const std::vector<Child>& children, bool attack) const {
    Tally result;
    result.second = kInfinite + 1;
    std::uint64_t sum_pn = 0;
    std::uint64_t sum_dn = 0;
    std::uint32_t min_pn = kInfinite;
    std::uint32_t min_dn = kInfinite;
    std::uint32_t best = kInfinite + 1;
    const bool rank_checks = use_learned_order_ && attack;
    bool any_proven = false;
    bool any_disproven = false;
    int shortest = 0;
    int longest = 0;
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
                if (!better && independent != chosen_independent) {
                    better = independent;
                } else if (!better && disproof.limited != chosen.limited) {
                    better = !disproof.limited;
                } else if (!better && !independent) {
                    better = disproof.dependencies.shallowest > chosen.dependencies.shallowest;
                }
                if (better) {
                    result.disproof = disproof;
                    result.refuter = i;
                }
            }
            any_disproven = true;
        }
        const std::uint32_t value = attack ? numbers.pn : numbers.dn;
        if (value < best || (rank_checks && value == best &&
                             children[i].check_priority > children[result.best].check_priority)) {
            result.second = best;
            best = value;
            result.best = i;
            result.best_numbers = numbers;
        } else if (value < result.second) {
            result.second = value;
        }
    }
    result.numbers = attack ? Numbers{min_pn, saturated(sum_dn, kInfinite)}
                            : Numbers{saturated(sum_pn, kInfinite), min_dn};
    result.length = std::min<int>(kAssumedLength, 1 + (attack ? shortest : longest));
    return result;
}

// 子の局面を調べ終えた局面の結論を表に覚え、親に返す値を作る
TsumeDfpnSearch::Visit TsumeDfpnSearch::conclude(std::uint64_t key, const Site& site, int depth,
                                                 bool attack, const Tally& totals, std::uint64_t work) {
    Visit result;
    result.numbers = totals.numbers;
    if (totals.numbers.pn == 0) {
        if (depth == 0 && !attack) root_reply_ = moves_[0][totals.longest];
        result.length = totals.length;
        if (totals.length >= kAssumedLength) {
            result.proof_hand = site.hand;
            store_assumed_mate(key, work);
            return result;
        }
        const std::vector<Child>& children = children_[static_cast<std::size_t>(depth)];
        if (attack) {
            // 詰ませる手の後の証明駒に、打った駒を足し、取った駒を引く
            const Move& move = moves_[static_cast<std::size_t>(depth)][totals.shortest];
            result.proof_hand = children[totals.shortest].proof_hand;
            if (move.drop) {
                result.proof_hand.add(hand_kind(move.piece));
            } else if (const int captured = position_.piece_at(move.to); captured != 0) {
                result.proof_hand.remove(hand_kind(piece_type(captured)));
            }
        } else {
            // 全部の応手の証明駒を満たす持駒
            for (const Child& child : children) result.proof_hand.raise(child.proof_hand);
            result.proof_hand = with_defender_limits(result.proof_hand, site.hand);
        }
        store_proof(site, result.proof_hand, totals.length);
        return result;
    }
    if (totals.numbers.dn != 0) {
        table_.store_estimate(key, depth, totals.numbers);
        return result;
    }
    if (depth == 0 && !attack) root_reply_ = moves_[0][totals.refuter];

    // 不詰: 頼っている局面のうち、この局面より上（今の手順の上）にあるものを親に伝える
    const Dependencies& all = totals.disproof.dependencies;
    Dependencies above;
    bool lost = false;
    for (int i = 0; i < all.count; ++i) {
        const std::uint64_t dependency = all.keys[static_cast<std::size_t>(i)];
        if (dependency == key) continue;
        const int* on_path = table_.on_path().find(dependency);
        if (!on_path) {
            lost = true;
        } else {
            above.add(dependency, *on_path);
        }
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
    if (above.none()) {
        store_refutation(key, limited, remaining, work);
        return result;
    }
    if (!above.incomplete) {
        table_.remember_path_disproof(key, above, limited ? remaining : kUnlimited);
    }
    result.disproof.dependencies = above;
    return result;
}

TsumeDfpnSearch::Site TsumeDfpnSearch::site_of(const Position& position) const {
    Site site;
    const std::uint64_t board = position.board_key();
    site.board = board == 0 ? 1 : board;
    for (int kind = 0; kind < Hand::kKinds; ++kind) {
        site.hand.set(kind, position.hand_count(attacker_, hand_piece(kind)));
    }
    return site;
}

// site の局面で move を指した後の局面（position_ はその局面）の見方。captured は取った駒（無ければ 0）
TsumeDfpnSearch::Site TsumeDfpnSearch::site_after(const Site& site, const Move& move, int captured,
                                                  bool attack) const {
    Site next = site;
    const std::uint64_t board = position_.board_key();
    next.board = board == 0 ? 1 : board;
    if (attack) {
        if (move.drop) {
            next.hand.remove(hand_kind(move.piece));
        } else if (captured != 0) {
            next.hand.add(hand_kind(piece_type(captured)));
        }
    }
    return next;
}

int TsumeDfpnSearch::proven_length(const Position& position) const {
    const Proof* proof = table_.find_proof(site_of(position), kUnlimited);
    return proof ? proof->length : kNoLength;
}

// 玉方が 1 枚も持っていない種類の駒は、攻方が今の枚数を持ち続けることを証明駒に入れる
// （盤が同じなら、攻方の持駒が減った分は玉方が持っていて、合駒に使える）
TsumeDfpnSearch::Hand TsumeDfpnSearch::with_defender_limits(Hand proof_hand, Hand attacker_hand) const {
    const Color defender = opposite(attacker_);
    for (int kind = 0; kind < Hand::kKinds; ++kind) {
        if (position_.hand_count(defender, hand_piece(kind)) == 0 &&
            attacker_hand.count(kind) > proof_hand.count(kind)) {
            proof_hand.set(kind, attacker_hand.count(kind));
        }
    }
    return proof_hand;
}

// 詰みの結論は手順をたどるのに要るので、表に入らなければ打ち切る
void TsumeDfpnSearch::store_proof(const Site& site, Hand proof_hand, int length) {
    if (!table_.store_proof(site, proof_hand, length)) aborted_ = true;
}

void TsumeDfpnSearch::store_assumed_mate(std::uint64_t key, std::uint64_t work) {
    if (!table_.store_assumed_mate(key, work)) aborted_ = true;
}

void TsumeDfpnSearch::store_refutation(std::uint64_t key, bool limited, int remaining, std::uint64_t work) {
    if (!table_.store_refutation(key, limited, remaining, work)) aborted_ = true;
}

}  // namespace shogi

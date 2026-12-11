// df-pn 証明済み詰みの最短確定（settle）および手順復元リゾルバの実装。

#include "tsume_line_resolver.h"

#include "movegen.h"

#include <algorithm>
#include <deque>
#include <vector>

namespace shogi::tsume_internal {

namespace {

using tsume_proof::kNoLength;

bool has_mate_in_one(Position& cur) {
    MoveList checks;
    movegen::generate_moves<GenType::Checks>(cur, checks);
    for (const CompactMove check : checks) {
        StateInfo st;
        cur.do_move(check, st);
        const bool mated = !cur.has_legal_move();
        cur.undo_move(check);
        if (mated) return true;
    }
    return false;
}

}  // namespace

Settled ShortestLineResolver::settle(const Position& root_pos, int& plies, CompactMove& move,
                                     Clock::time_point deadline, int known_no_mate_plies) {
    return root_pos.side_to_move() == core_.attacker()
               ? settle_attack(root_pos, plies, move, deadline, known_no_mate_plies)
               : settle_defense(root_pos, plies, move, deadline);
}

void ShortestLineResolver::follow_line(const Position& root_pos, ResolvedMate& out,
                                       Clock::time_point deadline) {
    Position cur = root_pos;
    std::deque<StateInfo> states;
    std::vector<Move> line;
    int plies = out.plies;
    CompactMove move = out.move;
    while (plies > 0) {
        if (move.is_none()) return;
        line.push_back(move.to_move());
        cur.do_move(move, states.emplace_back());
        if (--plies <= 0) break;
        if (cur.side_to_move() == core_.attacker()) {
            const Settled found = ensure_mating_move(cur, plies, move, deadline, false);
            if (found == Settled::Cancelled) out.cancelled = true;
            if (found != Settled::Exact) return;
            continue;
        }
        int length = plies;
        const Settled settled = settle_defense(cur, length, move, deadline);
        if (settled == Settled::Cancelled) out.cancelled = true;
        if (settled != Settled::Exact || length != plies) return;
    }
    out.line = std::move(line);
}

void ShortestLineResolver::follow_unsettled_line(const Position& root_pos, ResolvedMate& out,
                                                 Clock::time_point deadline) {
    Position cur = root_pos;
    std::deque<StateInfo> states;
    std::vector<Move> line;
    int budget = std::max(0, out.plies);
    bool at_root = true;
    while (true) {
        const bool attack = cur.side_to_move() == core_.attacker();
        if (!attack) {
            MoveList replies;
            movegen::generate_moves<GenType::All>(cur, replies);
            if (replies.empty()) {
                if (cur.is_in_check(cur.side_to_move())) {
                    out.line = std::move(line);
                    out.plies = static_cast<int>(out.line.size());
                    if (!out.line.empty()) out.move = CompactMove::from_move(out.line.front());
                }
                return;
            }
            if (budget <= 0) return;
            int best_len = -1;
            CompactMove best_reply{};
            for (const CompactMove reply : replies) {
                StateInfo st;
                cur.do_move(reply, st);
                int len = core_.proven_length(cur);
                bool cancelled = false;
                if (len == kNoLength || len >= budget) {
                    const CoreRunResult proved = core_.run_at(
                        SolveQuery{&cur, budget - 1, deadline, false, false});
                    cancelled = (proved.status == CoreRunResult::Status::Cancelled);
                    len = (proved.status == CoreRunResult::Status::Mate) ? proved.plies : kNoLength;
                }
                if (!cancelled && len != kNoLength && len > 1 && has_mate_in_one(cur)) {
                    // 未最短証明で 1 手詰みを見落とした応手を最長抵抗と誤認しないように補正する
                    len = 1;
                }
                cur.undo_move(reply);
                if (cancelled) {
                    out.cancelled = true;
                    return;
                }
                if (len == kNoLength) return;
                if (len > best_len) {
                    best_len = len;
                    best_reply = reply;
                }
            }
            if (best_reply.is_none()) return;
            line.push_back(best_reply.to_move());
            cur.do_move(best_reply, states.emplace_back());
            budget = best_len;
            at_root = false;
            continue;
        }
        if (budget <= 0) return;
        CompactMove move{};
        if (at_root && !out.move.is_none() && !core_.is_excluded_root_move(out.move)) {
            StateInfo st;
            cur.do_move(out.move, st);
            const int child_len = core_.proven_length(cur);
            cur.undo_move(out.move);
            if (child_len < budget) {
                move = out.move;
                budget = child_len;
            }
        }
        if (move.is_none()) {
            int next_budget = budget;
            const Settled found = ensure_mating_move(cur, next_budget, move, deadline, at_root);
            if (found == Settled::Cancelled) {
                out.cancelled = true;
                return;
            }
            if (found != Settled::Exact || move.is_none()) return;
            StateInfo st;
            cur.do_move(move, st);
            const int child_len = core_.proven_length(cur);
            cur.undo_move(move);
            budget = (child_len != kNoLength) ? child_len : std::max(0, next_budget - 1);
        }
        line.push_back(move.to_move());
        cur.do_move(move, states.emplace_back());
        at_root = false;
    }
}

Settled ShortestLineResolver::settle_attack(const Position& pos, int& plies, CompactMove& move,
                                            Clock::time_point deadline, int known_no_mate_plies) {
    Settled settled = Settled::Exact;
    while (plies > 1 && plies - 2 > known_no_mate_plies) {
        const CoreRunResult shorter =
            core_.run_at(SolveQuery{&pos, plies - 2, deadline, true, true});
        if (shorter.status == CoreRunResult::Status::TooLong ||
            shorter.status == CoreRunResult::Status::NoMate) {
            break;
        }
        if (shorter.status != CoreRunResult::Status::Mate) {
            settled = shorter.status == CoreRunResult::Status::Cancelled ? Settled::Cancelled
                                                                         : Settled::Unverified;
            break;
        }
        plies = shorter.plies;
        core_.publish_best_plies(plies);
    }
    if (settled == Settled::Exact) settled = ensure_mating_move(pos, plies, move, deadline, true);
    return settled;
}

Settled ShortestLineResolver::settle_defense(const Position& pos, int& plies, CompactMove& move,
                                             Clock::time_point deadline) {
    Position cur = pos;
    MoveList replies;
    movegen::generate_moves<GenType::All>(cur, replies);
    if (replies.empty()) {
        plies = 0;
        return Settled::Exact;
    }
    std::vector<int> lengths;
    lengths.reserve(replies.size());
    for (const CompactMove reply : replies) {
        StateInfo st;
        cur.do_move(reply, st);
        int length = core_.proven_length(cur);
        bool cancelled = false;
        if (length == kNoLength && plies > 0) {
            const CoreRunResult proved =
                core_.run_at(SolveQuery{&cur, plies - 1, deadline, false, false});
            cancelled = (proved.status == CoreRunResult::Status::Cancelled);
            if (proved.status == CoreRunResult::Status::Mate) length = proved.plies;
        }
        cur.undo_move(reply);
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
        StateInfo st;
        cur.do_move(replies[longest], st);
        const CoreRunResult shorter =
            core_.run_at(SolveQuery{&cur, lengths[longest] - 2, deadline, false, false});
        cur.undo_move(replies[longest]);
        if (shorter.status == CoreRunResult::Status::TooLong ||
            shorter.status == CoreRunResult::Status::NoMate) {
            return Settled::Exact;
        }
        if (shorter.status == CoreRunResult::Status::Cancelled) return Settled::Cancelled;
        if (shorter.status != CoreRunResult::Status::Mate) return Settled::Unverified;
        lengths[longest] = shorter.plies;
    }
}

bool ShortestLineResolver::find_mating_move(const Position& pos, int plies, CompactMove& move,
                                            bool apply_root_exclusions) const {
    Position cur = pos;
    MoveList checks;
    movegen::generate_moves<GenType::Checks>(cur, checks);
    int shortest = plies;
    bool found = false;
    for (const CompactMove check : checks) {
        if (apply_root_exclusions && core_.is_excluded_root_move(check)) continue;
        StateInfo st;
        cur.do_move(check, st);
        const int length = core_.proven_length(cur);
        cur.undo_move(check);
        if (length >= shortest) continue;
        shortest = length;
        move = check;
        found = true;
    }
    return found;
}

Settled ShortestLineResolver::ensure_mating_move(const Position& pos, int plies, CompactMove& move,
                                                 Clock::time_point deadline,
                                                 bool apply_root_exclusions) {
    if (find_mating_move(pos, plies, move, apply_root_exclusions)) return Settled::Exact;
    const CoreRunResult proved =
        core_.run_at(SolveQuery{&pos, plies, deadline, false, apply_root_exclusions});
    if (proved.status == CoreRunResult::Status::Cancelled) return Settled::Cancelled;
    return (proved.status == CoreRunResult::Status::Mate &&
            find_mating_move(pos, plies, move, apply_root_exclusions))
               ? Settled::Exact
               : Settled::Unverified;
}

}  // namespace shogi::tsume_internal

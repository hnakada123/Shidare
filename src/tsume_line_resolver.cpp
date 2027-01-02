// df-pn 証明済み詰みの最短確定（settle）および手順復元リゾルバの実装。

#include "tsume_line_resolver.h"

#include "movegen.h"

#include <algorithm>
#include <deque>
#include <unordered_map>
#include <utility>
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
        const bool was_attack = (cur.side_to_move() == core_.attacker());
        cur.do_tsume_move(move, states.emplace_back(), was_attack);
        if (--plies <= 0) break;
        if (cur.side_to_move() == core_.attacker()) {
            const Settled found = ensure_mating_move(cur, plies, move, deadline, false);
            if (found == Settled::Cancelled) out.cancelled = true;
            if (found != Settled::Exact) return;
            continue;
        }
        // cur は厳密最短手数 == plies（偶数 >= 2）の玉方ノード。
        // 1) 応手が 1 手または残り 2 手なら即決定。
        // 2) 既に (plies - 3) 手不詰が証明済みの応手があれば O(1) で最適応手確定。
        // 3) 証明上界が (plies - 3) を超え得る候補が 1 つだけなら数学的帰納法によりそれが唯一最適。
        // 4) 複数候補が残る場合のみ run_at(plies - 3) で判定する。
        MoveList replies;
        movegen::generate_moves<GenType::All>(cur, replies);
        if (replies.empty()) return;
        if (replies.size() == 1 || plies <= 2) {
            move = replies[0];
            continue;
        }
        CompactMove chosen{};
        std::vector<CompactMove> candidates;
        candidates.reserve(replies.size());
        const int ref_bound = plies - 3;
        for (const CompactMove reply : replies) {
            StateInfo st;
            cur.do_tsume_move(reply, st, false);
            if (core_.is_refuted_at(cur, ref_bound)) {
                cur.undo_move(reply);
                chosen = reply;
                break;
            }
            const int len = core_.proven_length(cur);
            cur.undo_move(reply);
            if (len == kNoLength || len > ref_bound) {
                candidates.push_back(reply);
            }
        }
        if (!chosen.is_none()) {
            move = chosen;
            continue;
        }
        if (candidates.size() == 1) {
            move = candidates[0];
            continue;
        }
        for (std::size_t idx = 0; idx < candidates.size(); ++idx) {
            if (idx + 1 == candidates.size()) {
                chosen = candidates[idx];
                break;
            }
            const CompactMove reply = candidates[idx];
            StateInfo st;
            cur.do_tsume_move(reply, st, false);
            const CoreRunResult shorter =
                core_.run_at(SolveQuery{&cur, ref_bound, deadline, false, false});
            cur.undo_move(reply);
            if (shorter.status == CoreRunResult::Status::Cancelled) {
                out.cancelled = true;
                return;
            }
            if (shorter.status == CoreRunResult::Status::TooLong ||
                shorter.status == CoreRunResult::Status::NoMate) {
                chosen = reply;
                break;
            }
            if (shorter.status != CoreRunResult::Status::Mate) {
                return;
            }
        }
        if (chosen.is_none()) return;
        move = chosen;
    }
    out.line = std::move(line);
}

void ShortestLineResolver::follow_unsettled_line(const Position& root_pos, ResolvedMate& out,
                                                 Clock::time_point deadline) {
    // PostSearchLevel::None 用の手順抽出:
    // df-pn が未最短で証明した玉方応手の上界手数は真の詰み手数より膨らんでいる場合がある。
    // 単純に証明上界最大の応手を 1 本だけ辿ると、実は短く詰む悪手応手へ踏み込み真の最短手数より
    // 短い手順（例: 31 手詰で 29 手）を返すことがある。
    // そこで、各玉方ノードでは証明上界の降順に実手順を展開し「現在の最長実手数 >= 残り応手の証明上界」
    // でアルファベータ枝刈りすることで、通常ケースは 1 応手のみ展開しつつ、
    // 帰納的に「抽出手数 >= 真の最短詰み手数」を数学的に保証する（反復スタックで深さ 4096 安全）。
    struct LineNode {
        CompactMove move{};
        int next = -1;
    };
    struct MemoEntry {
        int plies = -1;
        int head = -1;
    };
    struct Frame {
        bool attack = false;
        bool at_root = false;
        bool expanded = false;
        std::uint64_t key = 0;
        int budget = 0;
        CompactMove incoming_move{};
        CompactMove chosen_move{};
        std::vector<std::pair<CompactMove, int>> replies;
        std::size_t reply_idx = 0;
        int best_len = -1;
        int best_head = -1;
        CompactMove best_reply{};
    };

    Position cur = root_pos;
    std::deque<StateInfo> states;
    std::vector<LineNode> arena;
    std::unordered_map<std::uint64_t, MemoEntry> memo;
    std::vector<Frame> stack;

    Frame root_frame;
    root_frame.attack = (cur.side_to_move() == core_.attacker());
    root_frame.at_root = true;
    root_frame.key = cur.position_key();
    root_frame.budget = std::max(0, out.plies);
    stack.push_back(std::move(root_frame));

    bool has_return = false;
    int ret_len = -1;
    int ret_head = -1;

    while (!stack.empty()) {
        Frame& frame = stack.back();

        if (frame.attack) {
            if (!frame.expanded) {
                if (!frame.at_root) {
                    const auto it = memo.find(frame.key);
                    if (it != memo.end() && it->second.plies <= frame.budget) {
                        ret_len = it->second.plies;
                        ret_head = it->second.head;
                        has_return = true;
                        cur.undo_move(frame.incoming_move);
                        states.pop_back();
                        stack.pop_back();
                        continue;
                    }
                }
                if (frame.budget <= 0) return;

                CompactMove move{};
                int child_budget = 0;
                if (frame.at_root && !out.move.is_none() && !core_.is_excluded_root_move(out.move)) {
                    StateInfo st;
                    cur.do_move(out.move, st);
                    const int child_len = core_.proven_length(cur);
                    cur.undo_move(out.move);
                    if (child_len != kNoLength && child_len < frame.budget) {
                        move = out.move;
                        child_budget = child_len;
                    }
                }
                if (move.is_none()) {
                    int next_budget = frame.budget;
                    const Settled found =
                        ensure_mating_move(cur, next_budget, move, deadline, frame.at_root);
                    if (found == Settled::Cancelled) {
                        out.cancelled = true;
                        return;
                    }
                    if (found != Settled::Exact || move.is_none()) return;
                    StateInfo st;
                    cur.do_move(move, st);
                    const int child_len = core_.proven_length(cur);
                    cur.undo_move(move);
                    child_budget = (child_len != kNoLength && child_len < next_budget)
                                       ? child_len
                                       : std::max(0, next_budget - 1);
                }

                frame.expanded = true;
                frame.chosen_move = move;
                cur.do_move(move, states.emplace_back());
                Frame child;
                child.attack = false;
                child.at_root = false;
                child.key = cur.position_key();
                child.budget = child_budget;
                child.incoming_move = move;
                stack.push_back(std::move(child));
                continue;
            }

            // 子（玉方ノード）からの復帰
            const int my_len = 1 + ret_len;
            const int my_head = static_cast<int>(arena.size());
            arena.push_back(LineNode{frame.chosen_move, ret_head});
            if (!frame.at_root) {
                memo[frame.key] = MemoEntry{my_len, my_head};
                cur.undo_move(frame.incoming_move);
                states.pop_back();
            }
            ret_len = my_len;
            ret_head = my_head;
            has_return = true;
            stack.pop_back();
            continue;
        }

        // 玉方ノード（AND ノード）
        if (!frame.expanded) {
            if (!frame.at_root) {
                const auto it = memo.find(frame.key);
                if (it != memo.end() && it->second.plies <= frame.budget) {
                    ret_len = it->second.plies;
                    ret_head = it->second.head;
                    has_return = true;
                    cur.undo_move(frame.incoming_move);
                    states.pop_back();
                    stack.pop_back();
                    continue;
                }
            }
            MoveList replies;
            movegen::generate_moves<GenType::All>(cur, replies);
            if (replies.empty()) {
                if (!cur.is_in_check(cur.side_to_move())) return;
                if (!frame.at_root) {
                    memo[frame.key] = MemoEntry{0, -1};
                    cur.undo_move(frame.incoming_move);
                    states.pop_back();
                }
                ret_len = 0;
                ret_head = -1;
                has_return = true;
                stack.pop_back();
                continue;
            }
            if (frame.budget <= 0) return;

            frame.replies.reserve(replies.size());
            for (const CompactMove reply : replies) {
                StateInfo st;
                cur.do_move(reply, st);
                int len = core_.proven_length(cur);
                bool cancelled = false;
                if (len == kNoLength || len >= frame.budget) {
                    const CoreRunResult proved = core_.run_at(
                        SolveQuery{&cur, frame.budget - 1, deadline, false, false});
                    cancelled = (proved.status == CoreRunResult::Status::Cancelled);
                    len = (proved.status == CoreRunResult::Status::Mate) ? proved.plies : kNoLength;
                }
                if (!cancelled && len != kNoLength && len > 1 && has_mate_in_one(cur)) {
                    len = 1;
                }
                cur.undo_move(reply);
                if (cancelled) {
                    out.cancelled = true;
                    return;
                }
                if (len == kNoLength) return;
                frame.replies.emplace_back(reply, len);
            }
            std::stable_sort(frame.replies.begin(), frame.replies.end(),
                             [](const auto& a, const auto& b) { return a.second > b.second; });
            frame.expanded = true;
            has_return = false;
        } else if (has_return) {
            const CompactMove tried_reply = frame.replies[frame.reply_idx - 1].first;
            if (ret_len > frame.best_len) {
                frame.best_len = ret_len;
                frame.best_head = ret_head;
                frame.best_reply = tried_reply;
            }
            has_return = false;
        }

        // 証明上界が現在の最長実手数以下なら、残りの応手はこれ以上長く粘れないため枝刈りできる。
        if (frame.reply_idx >= frame.replies.size() ||
            frame.replies[frame.reply_idx].second <= frame.best_len) {
            if (frame.best_reply.is_none()) return;
            const int my_len = 1 + frame.best_len;
            const int my_head = static_cast<int>(arena.size());
            arena.push_back(LineNode{frame.best_reply, frame.best_head});
            if (!frame.at_root) {
                memo[frame.key] = MemoEntry{my_len, my_head};
                cur.undo_move(frame.incoming_move);
                states.pop_back();
            }
            ret_len = my_len;
            ret_head = my_head;
            has_return = true;
            stack.pop_back();
            continue;
        }

        const auto [reply, child_budget] = frame.replies[frame.reply_idx++];
        cur.do_move(reply, states.emplace_back());
        Frame child;
        child.attack = true;
        child.at_root = false;
        child.key = cur.position_key();
        child.budget = child_budget;
        child.incoming_move = reply;
        stack.push_back(std::move(child));
    }

    if (!has_return || ret_len < 0) return;
    std::vector<Move> line;
    line.reserve(static_cast<std::size_t>(ret_len));
    for (int idx = ret_head; idx >= 0; idx = arena[static_cast<std::size_t>(idx)].next) {
        line.push_back(arena[static_cast<std::size_t>(idx)].move.to_move());
    }
    if (static_cast<int>(line.size()) != ret_len) return;
    out.line = std::move(line);
    out.plies = ret_len;
    if (!out.line.empty()) out.move = CompactMove::from_move(out.line.front());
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
        cur.do_tsume_move(replies[longest], st, false);
        if (core_.is_refuted_at(cur, lengths[longest] - 2)) {
            cur.undo_move(replies[longest]);
            return Settled::Exact;
        }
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

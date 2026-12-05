// 根での反復深化の部品。主ワーカー（Search::Run）と Lazy SMP の補助ワーカーが同じ部品を使う。

#include "search_worker.h"

#include <algorithm>
#include <cmath>

namespace shogi {

namespace {

constexpr int kPreviousBestBonus = 2000000;
constexpr std::uint64_t kMaxRootNodeBonus = 1000000;
// 補助ワーカーが飛ばす深さの周期（Stockfish の Lazy SMP と同じ考え方）。
constexpr std::array<int, 20> kHelperSkipSize = {
    1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
constexpr std::array<int, 20> kHelperSkipPhase = {
    0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

}  // namespace

// 前回の反復で各手に費やしたノード数を、次の反復の並べ替えに使うため記録する。
void record_root_nodes(std::vector<std::uint64_t>& previous_nodes, const std::vector<Move>& legal_moves,
                       const std::vector<RootMove>& root_moves) {
    for (const auto& root_move : root_moves) {
        for (std::size_t i = 0; i < legal_moves.size(); ++i) {
            if (legal_moves[i] == root_move.move) {
                previous_nodes[i] = root_move.nodes;
                break;
            }
        }
    }
}

void AspirationWindow::widen(int best_score) {
    if (best_score <= alpha) {
        if (beta - alpha >= 20) beta = (alpha + beta) / 2;
        alpha = (delta >= 900 || best_score <= -kDecisiveThreshold)
            ? -kInfinity
            : std::max(-kInfinity, best_score - delta);
    } else {
        beta = (delta >= 900 || best_score >= kDecisiveThreshold)
            ? kInfinity
            : std::min(kInfinity, best_score + delta);
    }
    delta = std::min(kInfinity, delta * 2 + (std::abs(best_score) >= 1000 ? 120 : 0));
}

Move SearchWorker::root_tt_move(const Position& root) const {
    Move tt_move;
    TTEntry entry;
    if (tt_->probe(tt_key(root), entry)) tt_move = entry.best_move;
    if (!tt_move.is_valid() && options_.use_move_hints) tt_move = tt_->probe_move(hint_key(root));
    return tt_move;
}

std::vector<RootMove> SearchWorker::order_root_moves(const Position& root, const std::vector<Move>& legal_moves,
                                                     const Move& previous_best,
                                                     const std::vector<std::uint64_t>& previous_nodes,
                                                     bool diversify) const {
    const Move tt_move = root_tt_move(root);
    std::vector<RootMove> root_moves;
    root_moves.reserve(legal_moves.size());
    for (std::size_t i = 0; i < legal_moves.size(); ++i) {
        const Move& move = legal_moves[i];
        int score = move_order_score(root, move, 0, tt_move);
        if (move == previous_best) {
            score += kPreviousBestBonus;
        } else if (options_.use_replica_tempering && replica_hint_move_.is_valid() && move == replica_hint_move_) {
            // 同等深さで高温レプリカが発見した有望手を2番手クラスで優先検証する。
            score += 400000;
        } else if (previous_nodes[i] > 0) {
            score += static_cast<int>(std::min(previous_nodes[i], kMaxRootNodeBonus));
        }
        if (diversify && move != previous_best && move != tt_move) {
            // 補助ワーカーごとに後続の手の順序を少し揺らし、主ワーカーと別の木を読ませる。
            const unsigned h = static_cast<unsigned>(
                (move.from * 131 + move.to * 17 + static_cast<int>(move.piece) * 7) ^
                static_cast<int>(worker_index_ * 0x9e3779b9U));
            score += static_cast<int>(h & 1023U) - 512;
        }
        RootMove root_move;
        root_move.move = move;
        root_move.order_score = score;
        root_moves.push_back(root_move);
    }
    std::sort(root_moves.begin(), root_moves.end(), [](const RootMove& lhs, const RootMove& rhs) {
        return lhs.order_score > rhs.order_score;
    });
    return root_moves;
}

AspirationWindow SearchWorker::aspiration_window(int depth, int completed_depth, int previous_score,
                                                 int extra_width) const {
    AspirationWindow window;
    window.delta = std::max(options_.aspiration_window_cp, 1);
    if (completed_depth > 0 && depth >= options_.aspiration_min_depth && options_.aspiration_window_cp > 0 &&
        std::abs(previous_score) < kDecisiveThreshold) {
        const int base_width = options_.aspiration_window_cp == kDefaultAspirationWindowCp
            ? eval_.params().default_aspiration_width
            : options_.aspiration_window_cp;
        const int width = std::min(base_width + extra_width, kInfinity);
        window.alpha = std::max(-kInfinity, previous_score - width);
        window.beta = std::min(kInfinity, previous_score + width);
        window.delta = std::max(width * 2, 45);
    }
    return window;
}

int SearchWorker::root_move_entropy_bonus(const Position& root, const Move& move) {
    // 統計力学のヘルムホルツ自由エネルギー F = U + T * ln(sum exp((u_i - u_max)/T)):
    // 候補手 move の後、相手の最善応手（TT または 1 手先最善）を経たこちらの手番局面における
    // 選択肢の厚み（エントロピー項 TS）を cp 単位で算出する。
    Position after_own = root;
    if (!after_own.do_move(move) || after_own.terminal_status().is_terminal()) return 0;

    // 相手の最善応手を選ぶ（TT ヒット優先、無ければ静的評価最小＝相手最善の 1 手）。
    Move opp_best;
    TTEntry entry;
    if (tt_->probe(tt_key(after_own), entry) && entry.best_move.is_valid() && after_own.is_legal_move(entry.best_move)) {
        opp_best = entry.best_move;
    } else {
        const auto opp_moves = after_own.generate_search_legal_moves();
        if (opp_moves.empty()) return 0;
        int best_opp_score = -kInfinity;
        for (const Move& om : opp_moves) {
            Position tmp = after_own;
            MoveUndo u;
            tmp.make_move(om, u);
            const int sc = -evaluate_position(tmp);
            tmp.unmake_move(om, u);
            if (sc > best_opp_score) {
                best_opp_score = sc;
                opp_best = om;
            }
        }
    }
    if (!opp_best.is_valid()) return 0;

    Position after_opp = after_own;
    if (!after_opp.do_move(opp_best) || after_opp.terminal_status().is_terminal()) return 0;
    const auto replies = after_opp.generate_search_legal_moves();
    if (replies.size() <= 1) return 0;

    // 自分の応手群の 1-ply 評価分布から、温度 T = 60 cp のエントロピー項 T * ln(sum exp((u - u_max)/T)) を計算。
    constexpr double kTemp = 60.0;
    std::vector<int> scores;
    scores.reserve(replies.size());
    int u_max = -kInfinity;
    for (const Move& rm : replies) {
        Position tmp = after_opp;
        MoveUndo u;
        tmp.make_move(rm, u);
        const int sc = -evaluate_position(tmp);
        tmp.unmake_move(rm, u);
        scores.push_back(sc);
        if (sc > u_max) u_max = sc;
    }
    double z = 0.0;
    for (const int sc : scores) {
        const double diff = static_cast<double>(sc - u_max) / kTemp;
        if (diff > -12.0) z += std::exp(diff);
    }
    if (z <= 1.0) return 0;
    const double ts = kTemp * std::log(z);
    // 穏やかな重み λ = 0.25、上限 +45 cp で接戦時のタイブレークに使う。
    return std::clamp(static_cast<int>(std::lround(ts * 0.25)), 0, 45);
}

int SearchWorker::search_root_move(const Position& root, const Move& root_move, int depth, int alpha, int beta) {
    if (should_stop()) {
        aborted_ = true;
        return 0;
    }
    Position child = root;
    MoveUndo undo;
    child.make_search_move(root_move, undo);
    eval_.enter_root_child(root, child, root_move, undo.captured);
    const int score = -negamax(child, depth - 1, 1, -beta, -alpha, true, beta - alpha == 1);
    child.unmake_search_move(root_move, undo);
    return score;
}

RootPass SearchWorker::search_root_pvs(const Position& root, std::vector<RootMove>& root_moves, int depth,
                                       int alpha, int beta) {
    RootPass pass;
    for (std::size_t index = 0; index < root_moves.size(); ++index) {
        if (should_stop()) {
            aborted_ = true;
            break;
        }
        RootMove& root_move = root_moves[index];
        const Move& move = root_move.move;
        begin_root_move(root, move, index);
        const std::uint64_t nodes_before = nodes_;
        int score = 0;
        if (index == 0) {
            score = search_root_move(root, move, depth, alpha, beta);
        } else {
            int reduction = 0;
            if (depth >= 5 && index >= 2 && !options_.limit_strength && !options_.show_refutations &&
                !root.side_to_move_in_check() && root.piece_at(move.to) == 0 && !move.promote &&
                !root.gives_check(move)) {
                const int r = lmr_table()[std::min(depth, 63)][std::min<std::size_t>(index, 255)] - 1024;
                reduction = std::clamp(r / 1024, 0, std::max(0, depth - 2));
            }
            score = search_root_move(root, move, depth - reduction, alpha, alpha + 1);
            if (!aborted_ && reduction > 0 && score > alpha) {
                score = search_root_move(root, move, depth, alpha, alpha + 1);
            }
            if (!aborted_ && score > alpha && score < beta) {
                score = search_root_move(root, move, depth, alpha, beta);
            }
        }
        root_move.nodes += nodes_ - nodes_before;
        if (aborted_) break;
        record_refutation(root, move, depth, index);
        publish_line(true);
        if (!pass.found || score > pass.best_score) {
            pass.found = true;
            pass.best_score = score;
            pass.best_move = move;
            pass.best_index = index;
        }
        alpha = std::max(alpha, pass.best_score);
        if (alpha >= beta) break;
    }
    return pass;
}

RootPass SearchWorker::search_root_multipv(const Position& root, std::vector<RootMove>& root_moves, int depth) {
    RootPass pass;
    for (std::size_t index = 0; index < root_moves.size(); ++index) {
        RootMove& root_move = root_moves[index];
        if (should_stop()) {
            aborted_ = true;
            break;
        }
        begin_root_move(root, root_move.move, index);
        root_move.score = search_root_move(root, root_move.move, depth, -kInfinity, kInfinity);
        if (aborted_) break;
        root_move.pv = build_pv(root, root_move.move, pv_length(depth, root_move.score));
        record_refutation(root, root_move.move, depth, index);
        publish_line(true);
        if (!pass.found || root_move.score > pass.best_score) {
            pass.found = true;
            pass.best_score = root_move.score;
            pass.best_move = root_move.move;
            pass.best_index = index;
        }
    }
    return pass;
}

void SearchWorker::store_root_result(const Position& root, int depth, int score, const Move& best_move) {
    // 初手を制限した値は、全合法手を探索した局面の確定値として保存しない。
    if (options_.restrict_searchmoves) return;
    store_tt(tt_key(root), depth, 0, score, -kInfinity, kInfinity, best_move, static_evals_[0], true);
    if (options_.use_move_hints) tt_->store_move(hint_key(root), best_move, depth, tt_generation_);
}

void SearchWorker::run_lazy_helper(const Position& root, const std::vector<Move>& legal_moves,
                                   Move initial_best, int max_depth) {
    const std::size_t skip_index = (worker_index_ > 0 ? worker_index_ - 1 : 0) % kHelperSkipSize.size();
    const int skip_size = kHelperSkipSize[skip_index];
    const int skip_phase = kHelperSkipPhase[skip_index];
    // 半数以上のワーカーが終えた深さは読まない。
    const int skip_quorum = std::max(1, static_cast<int>((shared_->worker_count + 1) / 2));

    Move previous_best = initial_best;
    int last_score = 0;
    int completed = 0;
    lazy_result_ = {};
    std::vector<std::uint64_t> previous_nodes(legal_moves.size(), 0);

    for (int depth = 1; depth <= max_depth; ++depth) {
        if (should_stop()) break;
        if (depth > 1 && depth < max_depth) {
            const int completed_here = depth <= kMaxDepth
                ? shared_->completed_depths[static_cast<std::size_t>(depth)].load(std::memory_order_relaxed)
                : 0;
            if (completed_here >= skip_quorum || (depth > 2 && ((depth + skip_phase) / skip_size) % 2 != 0)) {
                continue;
            }
        }
        iteration_depth_ = depth;
        if (options_.use_replica_tempering) consume_replica_discovery(root);

        auto root_moves = order_root_moves(root, legal_moves, previous_best, previous_nodes, true);
        AspirationWindow window = aspiration_window(
            depth, completed, last_score,
            static_cast<int>((worker_index_ % 3) * 15) + replica_temp_.asp_extra);
        RootPass pass;
        for (;;) {
            pass = search_root_pvs(root, root_moves, depth, window.alpha, window.beta);
            if (aborted_ || !pass.found || window.contains(pass.best_score)) break;
            window.widen(pass.best_score);
        }
        if (aborted_ || !pass.found) break;

        previous_best = pass.best_move;
        last_score = pass.best_score;
        completed = depth;
        lazy_result_ = {depth, pass.best_move, pass.best_score, replica_temp_.temp_band};
        if (options_.use_replica_tempering) {
            publish_replica_discovery(root, pass.best_move, pass.best_score, depth);
        }
        if (depth <= kMaxDepth) {
            shared_->completed_depths[static_cast<std::size_t>(depth)].fetch_add(1, std::memory_order_relaxed);
        }
        record_root_nodes(previous_nodes, legal_moves, root_moves);
        store_root_result(root, depth, pass.best_score, pass.best_move);
    }
    publish_line(true);
}

}  // namespace shogi

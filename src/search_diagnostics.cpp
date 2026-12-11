// 診断用探索（qsearch_leaf / sample_qsearch_positions）。
// 本番探索のホットパス（SearchWorker）からトレース・サンプリング分岐を完全に隔離する。

#include "search.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <random>
#include <string>
#include <vector>

#include "mate_prober.h"
#include "movegen.h"
#include "search_eval.h"
#include "search_params.h"
#include "search_see.h"
#include "time_manager.h"
#include "transposition.h"

namespace shogi {

namespace {

bool invalid_search_root(const Position& root) {
    return root.find_king(Color::Black) < 0 || root.find_king(Color::White) < 0 ||
           root.is_in_check(opposite(root.side_to_move()));
}

class DiagnosticRunner {
public:
    DiagnosticRunner(const Evaluator& evaluator, const SearchOptions& options,
                     std::atomic_bool& stop)
        : options_(options), stop_(stop) {
        eval_.configure(evaluator);
        time_.start(options_.time_budget(), std::chrono::steady_clock::now());
        node_limit_ = options_.node_limit > 0 ? options_.node_limit : 100000ULL;
    }

    QsearchResult run_qsearch_leaf(const Position& root, int max_qply) {
        max_qply_ = std::clamp(max_qply, 0, kMaxQuiescencePly);
        Position work = root;
        eval_.refresh(work, 0);

        QsearchResult result;
        result.score_cp = trace_qsearch(work, 0, -kInfinity, kInfinity, 0);
        result.nodes = nodes_;

        Position leaf = root;
        bool legal = true;
        for (const CompactMove move : pv_[0]) {
            const std::string usi = leaf.move_to_usi(move);
            if (!leaf.apply_usi_move(usi)) {
                legal = false;
                break;
            }
            result.pv.push_back(usi);
        }
        result.leaf_sfen = leaf.to_sfen();
        result.leaf_score_cp = eval_.evaluate_position(leaf);
        result.leaf_in_check = leaf.is_in_check(leaf.side_to_move());
        result.terminal = leaf.terminal_status().is_terminal() || !leaf.has_legal_move();
        const int backed_up = (result.pv.size() % 2 ? -1 : 1) * result.leaf_score_cp;

        if (aborted_) result.reason = "resource_limit";
        else if (!legal) result.reason = "invalid_pv";
        else if (result.terminal || is_decisive_score(result.score_cp)) result.reason = "terminal";
        else if (horizon_reached_) result.reason = "horizon_limit";
        else if (result.leaf_in_check) result.reason = "leaf_in_check";
        else if (backed_up != result.score_cp) result.reason = "unresolved_bound";
        else {
            result.complete = true;
            result.reason = "settled";
        }
        return result;
    }

    EvaluationSamples run_sampling(const Position& root, std::size_t limit, std::uint64_t seed) {
        sample_root_ = root;
        sample_limit_ = std::clamp<std::size_t>(limit, 1, 1024);
        rng_.seed(seed);
        sampling_ = true;

        Position work = root;
        eval_.refresh(work, 0);

        const int max_depth = std::clamp(options_.max_depth, 1, kMaxDepth);
        for (int depth = 1; depth <= max_depth; ++depth) {
            if (should_stop()) break;
            sample_negamax(work, depth, 0, -kInfinity, kInfinity);
            if (aborted_) break;
        }
        samples_.nodes = nodes_;
        return std::move(samples_);
    }

private:
    bool should_stop() {
        if (stop_.load(std::memory_order_relaxed)) {
            aborted_ = true;
            return true;
        }
        if (nodes_ >= node_limit_) {
            aborted_ = true;
            return true;
        }
        if ((nodes_ & 255ULL) == 0 && time_.hard_limit_reached()) {
            aborted_ = true;
            return true;
        }
        return false;
    }

    MateProbeHooks make_mate_hooks() {
        MateProbeHooks hooks;
        hooks.should_stop = [this]() { return should_stop(); };
        hooks.count_node = [this]() { ++nodes_; };
        hooks.aborted = &aborted_;
        return hooks;
    }

    void record_sample(const Position& position, int score, int ply) {
        for (int i = 0; i < ply; ++i) {
            if (!path_[static_cast<std::size_t>(i)].is_valid()) return;
        }
        const std::uint64_t seen = ++samples_.eligible_positions;
        std::size_t slot = samples_.positions.size();
        if (slot >= sample_limit_) {
            const std::uint64_t selected =
                std::uniform_int_distribution<std::uint64_t>(0, seen - 1)(rng_);
            if (selected >= sample_limit_) return;
            slot = static_cast<std::size_t>(selected);
        }
        EvaluationSample sample;
        sample.sfen = position.to_sfen();
        sample.score_cp = score;
        sample.ply = ply;
        Position replay = sample_root_;
        for (int i = 0; i < ply; ++i) {
            const std::string usi = replay.move_to_usi(path_[static_cast<std::size_t>(i)]);
            if (!replay.apply_usi_move(usi)) return;
            sample.moves.push_back(usi);
        }
        if (replay.to_sfen() != sample.sfen) return;
        if (slot == samples_.positions.size()) samples_.positions.push_back(std::move(sample));
        else samples_.positions[slot] = std::move(sample);
    }

    struct DiagMove {
        CompactMove move{};
        int score = 0;
    };

    void order_qmoves(const Position& position, const MoveList& list,
                      std::vector<DiagMove>& out) const {
        out.clear();
        out.reserve(list.size());
        for (const CompactMove m : list) {
            const int cap = position.piece_at(m.to());
            int sc = 0;
            if (cap != 0 || m.is_promote()) {
                sc = 120000 + 16 * capture_promo_gain(cap, m.piece(), m.is_promote()) -
                     piece_value(m.piece());
            } else {
                sc = 50000;
            }
            out.push_back({m, sc});
        }
        std::stable_sort(out.begin(), out.end(),
                         [](const DiagMove& a, const DiagMove& b) { return a.score > b.score; });
    }

    int trace_qsearch(Position& position, int ply, int alpha, int beta, int qply) {
        pv_[static_cast<std::size_t>(ply)].clear();
        if (should_stop()) return 0;
        ++nodes_;

        const TerminalStatus terminal = position.terminal_status();
        if (terminal.is_terminal()) return terminal_score(terminal, ply);
        if (ply >= kMaxDepth) {
            horizon_reached_ = true;
            return eval_.evaluate(position, ply);
        }

        const bool in_check = position.side_to_move_in_check();
        const int static_eval = in_check ? kTtNoEval : eval_.evaluate(position, ply);

        MoveList checks;
        bool checks_generated = false;
        if (qply == 0) {
            checks_generated = true;
            CompactMove mate{};
            if (mate_prober::mate_in_one(position, make_mate_hooks(), &mate, &checks)) {
                pv_[static_cast<std::size_t>(ply)] = {mate};
                return kMateScore - ply - 1;
            }
            if (aborted_) return 0;
        }

        if (qply >= max_qply_) {
            horizon_reached_ = true;
            if (!in_check) return static_eval;
            MoveList evasions;
            movegen::generate_moves<GenType::Evasions>(position, evasions);
            if (evasions.empty()) return -kMateScore + ply;
            int best = -kInfinity;
            for (const CompactMove m : evasions) {
                if (should_stop()) return 0;
                ++nodes_;
                StateInfo st;
                DirtyPiece dirty;
                position.do_move(m, st, &dirty);
                eval_.push_dirty(dirty, ply);
                const TerminalStatus term = position.terminal_status();
                best = std::max(best, term.is_terminal() ? -terminal_score(term, ply + 1)
                                                         : -eval_.evaluate(position, ply + 1));
                position.undo_move(m);
            }
            return best;
        }

        if (!in_check) {
            if (static_eval >= beta) return static_eval;
            alpha = std::max(alpha, static_eval);
        }

        MoveList moves;
        movegen::generate_moves<GenType::Tactical>(position, moves);
        if (!in_check && qply == 0) {
            if (!checks_generated) movegen::generate_moves<GenType::Checks>(position, checks);
            for (const CompactMove chk : checks) {
                if (position.piece_at(chk.to()) == 0 && !chk.is_promote() &&
                    (!options_.use_qsearch_pruning || see_ge(position, chk, 0))) {
                    moves.push_back(chk);
                }
            }
        }
        if (moves.empty()) return in_check ? -kMateScore + ply : alpha;

        std::vector<DiagMove> ordered;
        order_qmoves(position, moves, ordered);
        Position::CheckInfo cinfo;
        position.prepare_check_info(cinfo);

        for (const auto& item : ordered) {
            const CompactMove move = item.move;
            const int captured = position.piece_at(move.to());
            const bool check = position.gives_check(move, cinfo);
            if (options_.use_qsearch_pruning && !in_check && (captured != 0 || move.is_promote()) &&
                !check) {
                const int gain = capture_promo_gain(captured, move.piece(), move.is_promote());
                if (static_eval + gain + eval_.params().qsearch_futility_margin < alpha &&
                    !is_decisive_score(alpha)) {
                    continue;
                }
                if (!see_ge(position, move, 0)) continue;
            }
            StateInfo st;
            DirtyPiece dirty;
            position.do_move(move, st, &dirty);
            eval_.push_dirty(dirty, ply);
            const int score = -trace_qsearch(position, ply + 1, -beta, -alpha, qply + 1);
            position.undo_move(move);
            if (aborted_) return 0;
            if (score > alpha) {
                alpha = score;
                auto& dst = pv_[static_cast<std::size_t>(ply)];
                const auto& child = pv_[static_cast<std::size_t>(ply + 1)];
                dst.clear();
                dst.push_back(move);
                dst.insert(dst.end(), child.begin(), child.end());
            }
            if (alpha >= beta) break;
        }
        return alpha;
    }

    int sample_qsearch(Position& position, int ply, int alpha, int beta, int qply) {
        if (should_stop()) return 0;
        ++nodes_;

        bool rep = false;
        const TerminalStatus terminal = position.search_terminal_status(ply, rep);
        if (terminal.is_terminal()) return terminal_score(terminal, ply);
        if (ply >= kMaxDepth) return eval_.evaluate(position, ply);

        const bool in_check = position.side_to_move_in_check();
        const int static_eval = in_check ? kTtNoEval : eval_.evaluate(position, ply);

        if (qply == 0 && (in_check || static_eval < beta || beta >= kDecisiveThreshold)) {
            CompactMove mate{};
            if (mate_prober::mate_in_one(position, make_mate_hooks(), &mate)) {
                return kMateScore - ply - 1;
            }
            if (aborted_) return 0;
        }
        if (qply >= kMaxQuiescencePly) {
            return in_check ? (-kMateScore + ply) : static_eval;
        }
        if (sampling_ && !in_check) record_sample(position, static_eval, ply);
        if (!in_check) {
            if (static_eval >= beta) return static_eval;
            alpha = std::max(alpha, static_eval);
        }

        MoveList moves;
        movegen::generate_moves<GenType::Tactical>(position, moves);
        if (moves.empty()) return in_check ? -kMateScore + ply : alpha;

        std::vector<DiagMove> ordered;
        order_qmoves(position, moves, ordered);
        Position::CheckInfo cinfo;
        position.prepare_check_info(cinfo);

        for (const auto& item : ordered) {
            const CompactMove move = item.move;
            const int captured = position.piece_at(move.to());
            const bool check = position.gives_check(move, cinfo);
            if (options_.use_qsearch_pruning && !in_check && (captured != 0 || move.is_promote()) &&
                !check) {
                const int gain = capture_promo_gain(captured, move.piece(), move.is_promote());
                if (static_eval + gain + eval_.params().qsearch_futility_margin < alpha &&
                    !is_decisive_score(alpha)) {
                    continue;
                }
                if (!see_ge(position, move, 0)) continue;
            }
            path_[static_cast<std::size_t>(ply)] = move;
            StateInfo st;
            DirtyPiece dirty;
            position.do_move(move, st, &dirty);
            eval_.push_dirty(dirty, ply);
            const int score = -sample_qsearch(position, ply + 1, -beta, -alpha, qply + 1);
            position.undo_move(move);
            if (aborted_) return 0;
            if (score > alpha) alpha = score;
            if (alpha >= beta) break;
        }
        return alpha;
    }

    int sample_negamax(Position& position, int depth, int ply, int alpha, int beta) {
        if (should_stop()) return 0;
        bool rep = false;
        const TerminalStatus terminal = position.search_terminal_status(ply, rep);
        if (terminal.is_terminal()) return terminal_score(terminal, ply);
        if (ply >= kMaxDepth) return eval_.evaluate(position, ply);
        if (depth <= 0) return sample_qsearch(position, ply, alpha, beta, 0);

        ++nodes_;
        MoveList moves;
        movegen::generate_moves<GenType::All>(position, moves);
        if (moves.empty()) return position.side_to_move_in_check() ? (-kMateScore + ply) : 0;

        std::vector<DiagMove> ordered;
        order_qmoves(position, moves, ordered);
        int best = -kInfinity;
        for (std::size_t i = 0; i < ordered.size(); ++i) {
            const CompactMove move = ordered[i].move;
            path_[static_cast<std::size_t>(ply)] = move;
            StateInfo st;
            DirtyPiece dirty;
            position.do_move(move, st, &dirty);
            eval_.push_dirty(dirty, ply);
            int score = 0;
            if (i == 0) {
                score = -sample_negamax(position, depth - 1, ply + 1, -beta, -alpha);
            } else {
                score = -sample_negamax(position, depth - 1, ply + 1, -alpha - 1, -alpha);
                if (!aborted_ && score > alpha && score < beta) {
                    score = -sample_negamax(position, depth - 1, ply + 1, -beta, -alpha);
                }
            }
            position.undo_move(move);
            if (aborted_) return 0;
            if (score > best) best = score;
            alpha = std::max(alpha, score);
            if (alpha >= beta) break;
        }
        return best;
    }

    SearchOptions options_;
    std::atomic_bool& stop_;
    SearchEvaluator eval_;
    TimeManager time_;
    std::uint64_t node_limit_ = 100000ULL;
    std::uint64_t nodes_ = 0;
    bool aborted_ = false;
    bool horizon_reached_ = false;
    int max_qply_ = kMaxQuiescencePly;
    std::array<std::vector<CompactMove>, kMaxDepth + 1> pv_{};

    bool sampling_ = false;
    Position sample_root_;
    std::size_t sample_limit_ = 64;
    std::mt19937_64 rng_{1};
    std::array<CompactMove, kMaxDepth + 1> path_{};
    EvaluationSamples samples_{};
};

}  // namespace

QsearchResult Search::qsearch_leaf(const Position& root, const SearchOptions& requested,
                                   std::atomic_bool& stop, int max_qply) {
    if (invalid_search_root(root)) {
        QsearchResult invalid;
        invalid.leaf_sfen = root.to_sfen();
        invalid.reason = "invalid_position";
        return invalid;
    }
    SearchOptions options = requested;
    options.threads = 1;
    options.limit_strength = false;
    options.show_currline = false;
    options.show_refutations = false;
    DiagnosticRunner runner(evaluator_, options, stop);
    return runner.run_qsearch_leaf(root, max_qply);
}

EvaluationSamples Search::sample_qsearch_positions(const Position& root,
                                                   const SearchOptions& requested,
                                                   std::atomic_bool& stop,
                                                   std::size_t limit,
                                                   std::uint64_t seed) {
    if (invalid_search_root(root)) return {};
    SearchOptions options = requested;
    options.threads = 1;
    options.limit_strength = false;
    options.multi_pv = 1;
    options.show_currline = false;
    options.show_refutations = false;
    DiagnosticRunner runner(evaluator_, options, stop);
    return runner.run_sampling(root, limit, seed);
}

}  // namespace shogi

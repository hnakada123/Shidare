#include "search.h"
#include "evaluation.h"
#include "cpu_time.h"
#include "transposition.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <thread>
#include <unordered_set>

namespace shogi {

namespace {

constexpr int kMateThreshold = kMateScore - 256;
// 入玉・連続王手の千日手などは詰みではないため、別の値域で扱う。
constexpr int kTerminalWinScore = kMateScore - 1000;
constexpr int kDecisiveThreshold = kTerminalWinScore - 256;
constexpr int kNullMoveBaseReduction = 2;
constexpr int kMateSearchMaxPly = 5;
constexpr int kMaxQuiescencePly = 12;

std::uint64_t mix_search_salt(std::uint64_t value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

int terminal_score(const TerminalStatus& status, int ply) {
    switch (status.outcome) {
        case TerminalOutcome::Win:
            return kTerminalWinScore - ply;
        case TerminalOutcome::Loss:
            return -kTerminalWinScore + ply;
        case TerminalOutcome::Draw:
            return 0;
        case TerminalOutcome::None:
        default:
            return 0;
    }
}

bool same_move(const Move& lhs, const Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to && lhs.piece == rhs.piece &&
           lhs.promote == rhs.promote && lhs.drop == rhs.drop;
}

int from_bucket(const Move& move) {
    return move.drop ? kSquareCount + hand_index(move.piece) : move.from;
}

int score_to_tt(int score, int ply) {
    if (score >= kDecisiveThreshold) {
        return score + ply;
    }
    if (score <= -kDecisiveThreshold) {
        return score - ply;
    }
    return score;
}

int score_from_tt(int score, int ply) {
    if (score >= kDecisiveThreshold) {
        return score - ply;
    }
    if (score <= -kDecisiveThreshold) {
        return score + ply;
    }
    return score;
}

SharedTranspositionTable& shared_tt() {
    static SharedTranspositionTable table;
    return table;
}

}  // namespace

void SearchOptions::apply_strength_limit() {
    if (!limit_strength) return;
    strength = std::clamp(strength, kMinStrength, kMaxStrength);
    // 0 は1級として扱う。段級位は未校正の目安で、探索量だけを段階的に制限する。
    const int level = strength <= 0 ? std::min(strength, -1) - kMinStrength
                                   : strength - kMinStrength - 1;
    std::uint64_t budget = std::uint64_t{256} << (level / 2);
    if (level % 2 != 0) budget = budget * 3 / 2;
    max_depth = std::min(max_depth, 1 + level / 3);
    node_limit = node_limit == 0 ? budget : std::min(node_limit, budget);
}

std::size_t Search::hash_size_mb() {
    return shared_tt().size_mb();
}

bool Search::set_hash_size_mb(std::size_t hash_size_mb) {
    return shared_tt().resize_mb(hash_size_mb);
}

std::optional<int> Search::mate_distance(int score) {
    if (score >= kMateThreshold && score <= kMateScore) return kMateScore - score;
    if (score <= -kMateThreshold && score >= -kMateScore) return -kMateScore - score;
    return std::nullopt;
}

void Search::reset_state(const SearchOptions& options,
                         std::atomic_bool& stop,
                         std::chrono::steady_clock::time_point start_time,
                         std::atomic<std::uint64_t>* shared_nodes,
                         std::uint8_t tt_generation) {
    stop_ = &stop;
    shared_nodes_ = shared_nodes;
    options_ = options;
    start_time_ = start_time;
    nodes_ = 0;
    pending_nodes_ = 0;
    next_time_check_ = 0;
    seldepth_ = 0;
    iteration_depth_ = 0;
    current_move_.clear();
    current_move_number_ = 0;
    worker_index_ = 0;
    current_ply_ = 0;
    next_line_ms_ = 0;
    current_path_.fill(Move{});
    progress_.reset();
    qsearch_trace_.reset();
    mate_cutoff_ = nullptr;
    mate_probe_node_limit_ = 0;
    mate_probe_time_limit_ms_ = 0;
    tt_generation_ = tt_generation;
    tt_key_salt_ = mix_search_salt(get_evaluation_generation() + 0x94d049bb133111ebULL);
    const unsigned pruning_variant = (!options.use_reverse_futility) |
        ((!options.use_null_move) << 1) | ((!options.use_qsearch_pruning) << 2);
    if (pruning_variant) tt_key_salt_ ^= mix_search_salt(0x184ecab739ULL + pruning_variant);
    nnue_model_ = get_nnue_model();
    if (nnue_model_ && accumulators_.empty()) accumulators_.resize(kMaxDepth + 1);
    aborted_ = false;
    for (auto& ply_killers : killer_moves_) {
        ply_killers = {Move{}, Move{}};
    }
    for (auto& color_history : history_) {
        for (auto& from_history : color_history) {
            for (int& value : from_history) value = options.limit_strength ? 0 : value / 2;
        }
    }
    for (auto& value : continuation_) value = static_cast<std::int16_t>(options.limit_strength ? 0 : value / 2);
}

void Search::clear_learning() {
    for (auto& color : history_) for (auto& from : color) from.fill(0);
    continuation_.fill(0);
}

QsearchResult Search::qsearch_leaf(const Position& root, const SearchOptions& requested,
                                 std::atomic_bool& stop, int max_qply) {
    if (root.find_king(Color::Black) < 0 || root.find_king(Color::White) < 0 ||
        root.is_in_check(opposite(root.side_to_move()))) {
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
    if (!options.node_limit) options.node_limit = 100000;
    reset_state(options, stop, std::chrono::steady_clock::now(), nullptr, shared_tt().next_generation());
    qsearch_trace_ = std::make_unique<QsearchTrace>();
    qsearch_trace_->max_qply = std::clamp(max_qply, 0, kMaxQuiescencePly);
    struct Cleanup {
        Search& search;
        ~Cleanup() { search.qsearch_trace_.reset(); search.stop_ = nullptr; }
    } cleanup{*this};
    Position work = root;
    if (nnue_model_) nnue_model_->refresh(work, accumulators_[0]);
    QsearchResult result;
    result.score_cp = quiescence(work, 0, -kInfinity, kInfinity);
    result.nodes = current_nodes();
    Position leaf = root;
    bool legal = true;
    for (const Move& move : qsearch_trace_->pv[0]) {
        const auto usi = leaf.move_to_usi(move);
        if (!leaf.apply_usi_move(usi)) { legal = false; break; }
        result.pv.push_back(usi);
    }
    result.leaf_sfen = leaf.to_sfen();
    result.leaf_score_cp = evaluate(leaf);
    result.leaf_in_check = leaf.is_in_check(leaf.side_to_move());
    result.terminal = leaf.terminal_status().is_terminal() || !leaf.has_legal_move();
    const int backed_up = (result.pv.size() % 2 ? -1 : 1) * result.leaf_score_cp;
    if (aborted_) result.reason = "resource_limit";
    else if (!legal) result.reason = "invalid_pv";
    else if (result.terminal || std::abs(result.score_cp) >= kDecisiveThreshold) result.reason = "terminal";
    else if (qsearch_trace_->horizon_reached) result.reason = "horizon_limit";
    else if (result.leaf_in_check) result.reason = "leaf_in_check";
    else if (backed_up != result.score_cp) result.reason = "unresolved_bound";
    else { result.complete = true; result.reason = "settled"; }
    return result;
}

EvaluationSamples Search::sample_qsearch_positions(const Position& root, const SearchOptions& requested,
                                                   std::atomic_bool& stop, std::size_t limit,
                                                   std::uint64_t seed) {
    if (root.find_king(Color::Black) < 0 || root.find_king(Color::White) < 0 ||
        root.is_in_check(opposite(root.side_to_move()))) return {};
    // Reproducible reservoir membership requires the same cold search, not a
    // shortened search satisfied by a previous diagnostic's cached scores.
    if (!set_hash_size_mb(hash_size_mb())) return {};
    clear_learning();
    SearchOptions options = requested;
    options.threads = 1;
    options.limit_strength = false;
    options.show_currline = false;
    options.show_refutations = false;
    if (!options.node_limit) options.node_limit = 3000;
    sample_state_ = std::make_unique<SampleState>();
    sample_state_->root = root;
    sample_state_->limit = std::clamp<std::size_t>(limit, 1, 1024);
    sample_state_->rng.seed(seed);
    struct Cleanup {
        Search& search;
        ~Cleanup() { search.sample_state_.reset(); search.stop_ = nullptr; }
    } cleanup{*this};
    const auto search_result = find_best_move(root, options, stop, [](const SearchInfo&) {});
    sample_state_->result.nodes = search_result.nodes;
    return std::move(sample_state_->result);
}

void Search::sample_qsearch_position(const Position& position, int score, int ply) {
    // Null-move descendants are synthetic histories and must not become data.
    for (int i = 0; i < ply; ++i) if (!current_path_[i].is_valid()) return;
    auto& state = *sample_state_;
    const auto seen = ++state.result.eligible_positions;
    std::size_t slot = state.result.positions.size();
    if (slot >= state.limit) {
        const auto selected = std::uniform_int_distribution<std::uint64_t>(0, seen - 1)(state.rng);
        if (selected >= state.limit) return;
        slot = static_cast<std::size_t>(selected);
    }
    EvaluationSample sample;
    sample.sfen = position.to_sfen();
    sample.score_cp = score;
    sample.ply = ply;
    Position replay = state.root;
    for (int i = 0; i < ply; ++i) {
        const auto usi = replay.move_to_usi(current_path_[i]);
        if (!replay.apply_usi_move(usi)) return;
        sample.moves.push_back(usi);
    }
    if (replay.to_sfen() != sample.sfen) return;
    if (slot == state.result.positions.size()) state.result.positions.push_back(std::move(sample));
    else state.result.positions[slot] = std::move(sample);
}

void Search::count_node() {
    ++nodes_;
    if (shared_nodes_ != nullptr) {
        ++pending_nodes_;
        // ノード制限がある場合は従来通り即時反映。それ以外はまとめて集計する。
        if (options_.node_limit > 0 || pending_nodes_ >= 128) flush_nodes();
    }
}

void Search::flush_nodes() {
    if (shared_nodes_ != nullptr && pending_nodes_ != 0) {
        shared_nodes_->fetch_add(pending_nodes_, std::memory_order_relaxed);
        pending_nodes_ = 0;
    }
}

std::uint64_t Search::current_nodes() const {
    if (shared_nodes_ != nullptr) {
        return shared_nodes_->load(std::memory_order_relaxed) + pending_nodes_;
    }
    return nodes_;
}

void Search::begin_root_move(const Position& root, const Move& move, std::size_t index) {
    current_move_ = root.move_to_usi(move);
    current_move_number_ = static_cast<int>(index) + 1;
    current_path_[0] = move;
    current_ply_ = 1;
    publish_line();
}

void Search::publish_line(bool idle) {
    if (idle) {
        current_ply_ = 0;
        current_move_.clear();
        current_move_number_ = 0;
    }
    if (!options_.show_currline || !progress_) return;
    std::string line;
    if (!idle) {
        std::vector<Move> moves;
        for (int ply = 0; ply < current_ply_ && ply < kMaxDepth; ++ply) {
            // null move より先は実局面の合法手順ではないので通知しない。
            if (!current_path_[ply].is_valid()) break;
            moves.push_back(current_path_[ply]);
        }
        line = format_pv(progress_->root, moves);
    }
    std::lock_guard<std::mutex> lock(progress_->mutex);
    progress_->lines[worker_index_] = std::move(line);
}

void Search::record_refutation(const Position& root, const Move& move, int depth, std::size_t index) {
    if (!options_.show_refutations || aborted_) return;
    const std::string line = build_pv(root, move, depth);
    std::lock_guard<std::mutex> lock(progress_->mutex);
    progress_->refutations[index] = line;
}

void Search::emit_info(SearchInfo info, bool details) {
    const double cpu_now = process_cpu_seconds();
    if (cpu_now >= 0 && progress_->cpu_start >= 0) {
        const double capacity = static_cast<double>(info.elapsed_ms) * progress_->threads;
        info.cpuload_permille = capacity <= 0 ? 0 : static_cast<int>(std::clamp(
            (cpu_now - progress_->cpu_start) * 1000000.0 / capacity, 0.0, 1000.0));
    }
    std::lock_guard<std::mutex> lock(progress_->mutex);
    if (details) {
        if (options_.show_currline) info.current_lines = progress_->lines;
        if (options_.show_refutations) info.refutations = progress_->refutations;
    }
    progress_->callback(info);
}

int Search::search_root_move(const Position& root, const Move& root_move, int depth, int alpha, int beta) {
    if (should_stop()) {
        aborted_ = true;
        return 0;
    }

    Position child = root;
    SearchUndo undo;
    child.make_search_move(root_move, undo);
    if (nnue_model_) nnue_model_->refresh(child, accumulators_[1]);
    const int score = -negamax(child, depth - 1, 1, -beta, -alpha);
    child.unmake_search_move(root_move, undo);
    return score;
}

SearchResult Search::find_best_move(const Position& root,
                                    const SearchOptions& requested_options,
                                    std::atomic_bool& stop,
                                    const std::function<void(const SearchInfo&)>& on_info) {
    SearchOptions options = requested_options;
    options.apply_strength_limit();
    const std::uint8_t tt_generation = shared_tt().next_generation();
    reset_state(options, stop, std::chrono::steady_clock::now(), nullptr, tt_generation);
    if (options.limit_strength) {
        // 過去の深い探索や弱い探索の反復によって棋力制限を迂回しない。
        // 今回のワーカー間だけで同じキーを使い、通常探索のキャッシュも区別する。
        static std::atomic<std::uint64_t> salt_counter{0};
        constexpr std::uint64_t increment = 0x9e3779b97f4a7c15ULL;
        tt_key_salt_ ^= mix_search_salt(salt_counter.fetch_add(increment, std::memory_order_relaxed) +
                                       0xd1b54a32d192ed03ULL);
    }
    progress_ = std::make_shared<Progress>();
    // 通知先や局面履歴を呼び出し後まで保持しない。早期 return と例外でも解放し、
    // 通知先が Search を所有している場合の循環参照を防ぐ。
    struct ProgressReset {
        std::shared_ptr<Progress>& progress;
        ~ProgressReset() { progress.reset(); }
    } progress_reset{progress_};
    progress_->callback = on_info;
    progress_->root = root;
    progress_->cpu_start = process_cpu_seconds();

    SearchResult result;
    result.terminal = root.terminal_status();
    if (result.terminal.is_terminal()) {
        result.score_cp = terminal_score(result.terminal, 0);
        result.elapsed_ms = elapsed_ms();
        result.hashfull_permille = hashfull_permille();
        return result;
    }

    auto legal_moves = options.restrict_searchmoves ? root.generate_legal_moves()
                                                  : root.generate_search_legal_moves();
    if (options.restrict_searchmoves) {
        legal_moves.erase(std::remove_if(legal_moves.begin(), legal_moves.end(), [&](const Move& move) {
            return std::find(options.searchmoves.begin(), options.searchmoves.end(), root.move_to_usi(move)) ==
                   options.searchmoves.end();
        }), legal_moves.end());
    }
    if (legal_moves.empty()) {
        result.elapsed_ms = elapsed_ms();
        if (root.is_in_check(root.side_to_move()) && !root.has_legal_move()) {
            result.score_cp = -kMateScore;
            SearchInfo info;
            info.score_cp = result.score_cp;
            info.elapsed_ms = result.elapsed_ms;
            emit_info(info);
        }
        return result;
    }
    static_evals_[0] = evaluate(root);
    const int multi_pv = std::max(1, std::min(options.multi_pv, static_cast<int>(legal_moves.size())));

    const int thread_count = std::max(1, std::min({options.threads, 128, static_cast<int>(legal_moves.size())}));
    progress_->threads = thread_count;
    progress_->lines.resize(static_cast<std::size_t>(thread_count));
    progress_->refutations.resize(legal_moves.size());
    std::atomic<std::uint64_t> shared_nodes{0};
    std::vector<Search> workers;
    if (thread_count > 1) {
        if (!team_ || team_->size() != static_cast<std::size_t>(thread_count)) {
            team_ = std::make_unique<ParallelTeam>(thread_count);
        }
        workers.resize(static_cast<std::size_t>(thread_count));
        for (std::size_t i = 0; i < workers.size(); ++i) {
            Search& worker = workers[i];
            worker.reset_state(options, stop, start_time_, &shared_nodes, tt_generation);
            worker.tt_key_salt_ = tt_key_salt_;
            worker.history_ = history_;
            worker.continuation_ = continuation_;
            worker.static_evals_[0] = static_evals_[0];
            worker.progress_ = progress_;
            worker.worker_index_ = i;
        }
    }

    // Even if no full iteration fits, retain an evaluated legal move rather
    // than the first move in board-generation order. Respect the same budget.
    Move fallback = legal_moves.front();
    int fallback_score = -kInfinity;
    for (const Move& move : legal_moves) {
        if (should_stop()) break;
        count_node();
        Position child = root;
        child.do_move(move);
        const auto terminal = child.terminal_status();
        int score = terminal.is_terminal() ? -terminal_score(terminal, 1) : -evaluate(child);
        if (!terminal.is_terminal() && !options.limit_strength) {
            if (child.is_in_check(child.side_to_move()) && !child.has_legal_move()) {
                score = kMateScore - 1;
            } else if (mate_in_one(child)) {
                score = -kMateScore + 2;
            }
            if (aborted_) break;
        }
        if (score > fallback_score) {
            fallback_score = score;
            fallback = move;
        }
    }
    shared_nodes.store(nodes_, std::memory_order_relaxed);

    // A failed preliminary mate probe must leave resources for ordinary search.
    // Limits are absolute and shared by the parallel probing workers.
    const std::uint64_t probe_nodes = options.node_limit > 0
        ? std::max<std::uint64_t>(1, options.node_limit / 8) : 8192;
    mate_probe_node_limit_ = current_nodes() + std::min<std::uint64_t>(8192, probe_nodes);
    mate_probe_time_limit_ms_ = (!options.infinite && options.time_limit_ms > 0)
        ? elapsed_ms() + std::max(1, options.time_limit_ms / 8) : 0;
    for (Search& worker : workers) {
        worker.mate_probe_node_limit_ = mate_probe_node_limit_;
        worker.mate_probe_time_limit_ms_ = mate_probe_time_limit_ms_;
    }
    std::vector<Move> mating_line;
    iteration_depth_ = kMateSearchMaxPly;
    for (Search& worker : workers) worker.iteration_depth_ = kMateSearchMaxPly;
    if (!options.limit_strength && !options.restrict_searchmoves &&
        (options.infinite || options.max_depth >= 3 || options.time_limit_ms >= 200) &&
        (thread_count > 1 ? find_forced_mate_parallel(root, kMateSearchMaxPly, mating_line, workers)
                          : find_forced_mate(root, kMateSearchMaxPly, mating_line)) &&
        !mating_line.empty()) {
        result.best_move = mating_line.front();
        result.has_best_move = true;
        result.score_cp = kMateScore - static_cast<int>(mating_line.size());
        result.completed_depth = kMateSearchMaxPly;
        result.nodes = current_nodes();
        result.elapsed_ms = elapsed_ms();
        result.hashfull_permille = hashfull_permille();
        SearchInfo info;
        info.depth = kMateSearchMaxPly;
        info.seldepth = kMateSearchMaxPly;
        info.hashfull_permille = result.hashfull_permille;
        info.score_cp = result.score_cp;
        info.nodes = result.nodes;
        info.elapsed_ms = result.elapsed_ms;
        info.multipv = 1;
        info.show_multipv = multi_pv > 1;
        info.pv = format_pv(root, mating_line);
        result.pv = info.pv;
        if (options.show_refutations) info.refutations.push_back(info.pv);
        emit_info(info);
        return result;
    }

    // Hitting the probe's local limit is not a stop request for the full search.
    mate_probe_node_limit_ = 0;
    mate_probe_time_limit_ms_ = 0;
    aborted_ = false;
    for (Search& worker : workers) {
        worker.mate_probe_node_limit_ = 0;
        worker.mate_probe_time_limit_ms_ = 0;
        worker.aborted_ = false;
    }
    shared_nodes.store(nodes_, std::memory_order_relaxed);

    const auto reported_nodes = [&]() {
        if (thread_count > 1) {
            return shared_nodes.load(std::memory_order_relaxed);
        }
        return current_nodes();
    };

    const auto coordinator_should_stop = [&]() {
        if (thread_count == 1) {
            return should_stop();
        }
        if (stop.load()) {
            return true;
        }
        if (options.node_limit > 0 && reported_nodes() >= options.node_limit) {
            return true;
        }
        if (!options.infinite && hard_time_limit() > 0 && thinking_ms() >= hard_time_limit()) {
            return true;
        }
        return false;
    };

    Move previous_best = fallback;
    int last_hashfull = hashfull_permille();
    int stable_iterations = 0;
    int previous_score = 0;
    int previous_iteration_ms = 0;

    for (int depth = 1; depth <= options.max_depth; ++depth) {
        if (coordinator_should_stop()) {
            break;
        }
        iteration_depth_ = depth;
        for (Search& worker : workers) worker.iteration_depth_ = depth;

        Move tt_move;
        TTEntry tt_entry;
        if (shared_tt().probe(root.transposition_key() ^ tt_key_salt_, tt_entry)) {
            tt_move = tt_entry.best_move;
        }
        if (!tt_move.is_valid() && options_.use_move_hints)
            tt_move = shared_tt().probe_move(root.position_key() ^ tt_key_salt_);

        std::vector<RootMove> root_moves;
        root_moves.reserve(legal_moves.size());
        for (const Move& move : legal_moves) {
            int score = move_order_score(root, move, 0, tt_move);
            if (same_move(move, previous_best)) {
                score += 2000000;
            }
            RootMove root_move;
            root_move.move = move;
            root_move.order_score = score;
            root_moves.push_back(root_move);
        }
        std::sort(root_moves.begin(), root_moves.end(), [](const RootMove& lhs, const RootMove& rhs) {
            return lhs.order_score > rhs.order_score;
        });

        Move best_move = previous_best;
        std::size_t best_index = 0;
        bool found_move = false;
        int best_score = -kInfinity;
        int window_alpha = -kInfinity;
        int window_beta = kInfinity;
        if (multi_pv == 1 && result.completed_depth > 0 &&
            depth >= options.aspiration_min_depth && options.aspiration_window_cp > 0 &&
            std::abs(result.score_cp) < kDecisiveThreshold) {
            const int width = std::min(options.aspiration_window_cp, kInfinity);
            window_alpha = std::max(-kInfinity, result.score_cp - width);
            window_beta = std::min(kInfinity, result.score_cp + width);
        }
        if (options.show_refutations) {
            std::lock_guard<std::mutex> lock(progress_->mutex);
            for (std::size_t i = 0; i < root_moves.size(); ++i) {
                progress_->refutations[i] = root.move_to_usi(root_moves[i].move);
            }
        }
        for (;;) {
            found_move = false;
            best_score = -kInfinity;
            int alpha = window_alpha;
            const int beta = window_beta;
            for (auto& move : root_moves) { move.score = -kInfinity; move.bound = ScoreBound::Upper; }
            if (thread_count == 1) {
                if (multi_pv == 1) {
                    for (std::size_t move_index = 0; move_index < root_moves.size(); ++move_index) {
                        if (should_stop()) {
                            aborted_ = true;
                            break;
                        }

                        begin_root_move(root, root_moves[move_index].move, move_index);

                        int score = 0;
                        if (move_index == 0) {
                            score = search_root_move(root, root_moves[move_index].move, depth, alpha, beta);
                        } else {
                            score = search_root_move(root, root_moves[move_index].move, depth, alpha, alpha + 1);
                            if (!aborted_ && score > alpha && score < beta) {
                                score = search_root_move(root, root_moves[move_index].move, depth, alpha, beta);
                            }
                        }

                        if (aborted_) {
                            break;
                        }
                        record_refutation(root, root_moves[move_index].move, depth, move_index);
                        publish_line(true);
                        if (!found_move || score > best_score) {
                            found_move = true;
                            best_score = score;
                            best_move = root_moves[move_index].move;
                            best_index = move_index;
                        }
                        alpha = std::max(alpha, best_score);
                        if (alpha >= beta) break;
                    }
                } else {
                    for (std::size_t move_index = 0; move_index < root_moves.size(); ++move_index) {
                        RootMove& root_move = root_moves[move_index];
                        if (should_stop()) {
                            aborted_ = true;
                            break;
                        }

                        begin_root_move(root, root_move.move, move_index);
                        root_move.score = search_root_move(root, root_move.move, depth, -kInfinity, kInfinity);
                        if (aborted_) {
                            break;
                        }

                        root_move.pv = build_pv(root, root_move.move, std::max(depth, std::abs(mate_distance(root_move.score).value_or(0))));
                        record_refutation(root, root_move.move, depth, move_index);
                        publish_line(true);
                        if (!found_move || root_move.score > best_score) {
                            found_move = true;
                            best_score = root_move.score;
                            best_move = root_move.move;
                            best_index = move_index;
                        }
                    }
                }
                last_hashfull = hashfull_permille();
            } else {
                // Young brothers wait: establish a useful alpha before distributing
                // siblings. Remaining moves first use a shared-alpha scout window.
                std::atomic_int shared_alpha{alpha};
                std::size_t first_parallel = 0;
                if (multi_pv == 1) {
                    Search& first = workers.front();
                    first.begin_root_move(root, root_moves.front().move, 0);
                    root_moves.front().score = first.search_root_move(
                        root, root_moves.front().move, depth, alpha, beta);
                    root_moves.front().bound = root_moves.front().score <= alpha ? ScoreBound::Upper :
                        (root_moves.front().score >= beta ? ScoreBound::Lower : ScoreBound::Exact);
                    root_moves.front().worker_index = 0;
                    first.record_refutation(root, root_moves.front().move, depth, 0);
                    first.publish_line(true);
                    first.flush_nodes();
                    shared_alpha.store(std::max(alpha, root_moves.front().score));
                    first_parallel = 1;
                }
                team_->run(root_moves.size() - first_parallel,
                    [&](std::size_t task, std::size_t worker_index) {
                    const std::size_t move_index = task + first_parallel;
                    Search& worker = workers[worker_index];
                    if (worker.aborted_) return;
                    int local_alpha = multi_pv == 1 ? shared_alpha.load(std::memory_order_relaxed) : -kInfinity;
                    if (multi_pv == 1 && local_alpha >= beta) return;
                    worker.begin_root_move(root, root_moves[move_index].move, move_index);
                    int score = worker.search_root_move(root, root_moves[move_index].move, depth,
                        local_alpha, multi_pv == 1 ? local_alpha + 1 : kInfinity);
                    if (multi_pv == 1 && !worker.aborted_ && score > local_alpha && score < beta) {
                        score = worker.search_root_move(root, root_moves[move_index].move, depth,
                                                        local_alpha, beta);
                    }
                    root_moves[move_index].score = score;
                    root_moves[move_index].bound = multi_pv > 1 ? ScoreBound::Exact :
                        (score <= local_alpha ? ScoreBound::Upper :
                         (score >= beta ? ScoreBound::Lower : ScoreBound::Exact));
                    if (!worker.aborted_ && multi_pv == 1) {
                        int old = shared_alpha.load(std::memory_order_relaxed);
                        while (score > old && !shared_alpha.compare_exchange_weak(old, score,
                                                         std::memory_order_relaxed)) {}
                    }
                    worker.record_refutation(root, root_moves[move_index].move, depth, move_index);
                    worker.publish_line(true);
                    root_moves[move_index].worker_index = worker_index;
                });
                for (Search& worker : workers) worker.flush_nodes();
                for (const Search& worker : workers) seldepth_ = std::max(seldepth_, worker.seldepth_);

                last_hashfull = hashfull_permille();
                for (const Search& worker : workers) {
                    if (worker.aborted_) {
                        aborted_ = true;
                        break;
                    }
                }
                if (!aborted_) {
                    for (std::size_t move_index = 0; move_index < root_moves.size(); ++move_index) {
                        const RootMove& root_move = root_moves[move_index];
                        // A scout fail-low is only an upper bound. Equal upper
                        // bounds must not displace a proven best sibling that
                        // happened to finish earlier on another worker.
                        if (!found_move || prefer_root_score(root_move.score, root_move.bound,
                                                             best_score, root_moves[best_index].bound)) {
                            found_move = true;
                            best_score = root_move.score;
                            best_move = root_move.move;
                            best_index = move_index;
                        }
                    }
                }
            }

            if (aborted_ || !found_move) break;
            if (best_score <= window_alpha || best_score >= window_beta) {
                // 狭い窓を外れた値は、局面全体の上限・下限として通知する。
                // 完了深さと bestmove は全窓での再探索が完了するまで更新しない。
                SearchInfo info;
                info.depth = depth;
                info.seldepth = seldepth_;
                info.score_cp = best_score;
                info.score_bound = best_score <= window_alpha ? ScoreBound::Upper : ScoreBound::Lower;
                info.elapsed_ms = elapsed_ms();
                info.nodes = reported_nodes();
                info.hashfull_permille = last_hashfull;
                info.pv = build_pv(root, best_move, std::max(depth, std::abs(mate_distance(best_score).value_or(0))));
                emit_info(info);
                window_alpha = -kInfinity;
                window_beta = kInfinity;
                continue;
            }
            break;
        }

        if (aborted_ || !found_move) {
            break;
        }

        stable_iterations = same_move(previous_best, best_move) ? stable_iterations + 1 : 0;
        const int score_drop = result.completed_depth > 0 ? previous_score - best_score : 0;
        previous_score = best_score;
        previous_best = best_move;
        if (thread_count > 1 && !options.limit_strength) {
            history_ = workers[root_moves[best_index].worker_index].history_;
            continuation_ = workers[root_moves[best_index].worker_index].continuation_;
        }
        // 初手を制限した値は、全合法手を探索した局面の確定値として保存しない。
        if (!options.restrict_searchmoves) {
            store_tt(root.transposition_key(), depth, 0, best_score, -kInfinity, kInfinity, best_move);
            if (options_.use_move_hints)
                shared_tt().store_move(root.position_key() ^ tt_key_salt_, best_move, depth, tt_generation_);
        }
        std::string pv;
        if (thread_count == 1) {
            pv = build_pv(root, best_move, std::max(depth, std::abs(mate_distance(best_score).value_or(0))));
        } else {
            pv = workers[root_moves[best_index].worker_index].build_pv(root, best_move, std::max(depth, std::abs(mate_distance(best_score).value_or(0))));
        }
        result.best_move = best_move;
        result.has_best_move = true;
        result.score_cp = best_score;
        result.completed_depth = depth;
        result.nodes = reported_nodes();
        result.elapsed_ms = elapsed_ms();
        result.hashfull_permille = last_hashfull;

        if (multi_pv == 1) {
            result.pv = pv;
            SearchInfo info;
            info.depth = depth;
            info.seldepth = seldepth_;
            info.hashfull_permille = last_hashfull;
            info.score_cp = best_score;
            info.nodes = result.nodes;
            info.elapsed_ms = result.elapsed_ms;
            info.pv = pv;
            emit_info(info);
        } else {
            std::sort(root_moves.begin(), root_moves.end(), [](const RootMove& lhs, const RootMove& rhs) {
                if (lhs.score != rhs.score) {
                    return lhs.score > rhs.score;
                }
                return lhs.order_score > rhs.order_score;
            });

            result.best_move = root_moves.front().move;
            result.score_cp = root_moves.front().score;

            for (int pv_index = 0; pv_index < multi_pv; ++pv_index) {
                if (thread_count > 1) {
                    root_moves[pv_index].pv = workers[root_moves[pv_index].worker_index].build_pv(
                        root, root_moves[pv_index].move, std::max(depth, std::abs(mate_distance(root_moves[pv_index].score).value_or(0))));
                }
                SearchInfo info;
                info.depth = depth;
                info.seldepth = seldepth_;
                info.hashfull_permille = last_hashfull;
                info.score_cp = root_moves[pv_index].score;
                info.nodes = result.nodes;
                info.elapsed_ms = result.elapsed_ms;
                info.multipv = pv_index + 1;
                info.show_multipv = true;
                info.pv = root_moves[pv_index].pv;
                emit_info(info);
            }
            result.pv = root_moves.front().pv;
        }
        if (options.adaptive_time && !options.infinite && options.time_limit_ms > 0 && depth >= 2) {
            double factor = stable_iterations >= 3 ? 0.65 : (stable_iterations == 0 ? 1.5 : 1.0);
            if (score_drop > 80) factor = std::min(2.5, factor + static_cast<double>(score_drop) / 200.0);
            const int target = static_cast<int>(std::min<double>(hard_time_limit(), options.time_limit_ms * factor));
            const int iteration_ms = result.elapsed_ms - previous_iteration_ms;
            const int thinking = thinking_ms();
            if (thinking > 0 && (thinking >= target || (stable_iterations >= 2 &&
                thinking + iteration_ms * 2 >= target))) break;
        }
        previous_iteration_ms = result.elapsed_ms;

    }

    if (!result.has_best_move) {
        result.best_move = fallback;
        result.has_best_move = true;
        result.elapsed_ms = elapsed_ms();
        result.nodes = reported_nodes();
    }
    result.hashfull_permille = last_hashfull;
    if (options.show_refutations) {
        SearchInfo info;
        info.has_score = false;
        info.depth = result.completed_depth;
        info.seldepth = seldepth_;
        info.elapsed_ms = elapsed_ms();
        info.nodes = reported_nodes();
        info.hashfull_permille = last_hashfull;
        {
            std::lock_guard<std::mutex> lock(progress_->mutex);
            info.refutations = progress_->refutations;
        }
        emit_info(info);
    }
    return result;
}

// Stages are generated only when the preceding stage did not cut off:
// validated TT move, winning/equal captures and promotions, quiets, losing captures.
class Search::MovePicker {
public:
    MovePicker(Search& search, const Position& position, int ply, const Move& tt, bool in_check)
        : search_(search), position_(position), ply_(ply), tt_(tt), in_check_(in_check) {
        search_.bad_capture_buffers_[ply_].clear();
    }
    std::optional<Move> next() {
        if (stage_ == 0) {
            stage_ = 1;
            if (tt_.is_valid() && position_.is_legal_move(tt_)) return tt_;
        }
        for (;;) {
            if (buffer_ && index_ < buffer_->size()) return (*buffer_)[index_++].move;
            index_ = 0;
            auto& moves = search_.move_buffers_[ply_];
            auto& bad = search_.bad_capture_buffers_[ply_];
            switch (stage_++) {
                case 1: {
                    position_.generate_quiescence_moves(moves);
                    search_.ordered_moves(position_, moves, ply_, tt_);
                    auto& ordered = search_.ordered_buffers_[ply_];
                    ordered.erase(std::remove_if(ordered.begin(), ordered.end(), [&](const OrderedMove& item) {
                        if (same_move(item.move, tt_)) return true;
                        if (!in_check_ && position_.piece_at(item.move.to) != 0 && item.see < 0) {
                            bad.push_back(item);
                            return true;
                        }
                        return false;
                    }), ordered.end());
                    buffer_ = &ordered;
                    // Tactical generation supplies every legal evasion in check.
                    if (in_check_) stage_ = 4;
                    break;
                }
                case 2:
                    position_.generate_search_legal_moves(moves);
                    moves.erase(std::remove_if(moves.begin(), moves.end(), [&](const Move& move) {
                        return position_.piece_at(move.to) != 0 || move.promote || same_move(move, tt_);
                    }), moves.end());
                    buffer_ = &search_.ordered_moves(position_, moves, ply_, tt_);
                    break;
                case 3:
                    buffer_ = &bad;
                    break;
                default:
                    return std::nullopt;
            }
        }
    }
private:
    Search& search_;
    const Position& position_;
    int ply_;
    Move tt_;
    bool in_check_;
    int stage_ = 0;
    std::size_t index_ = 0;
    const std::vector<OrderedMove>* buffer_ = nullptr;
};

int Search::negamax(Position& position, int depth, int ply, int alpha, int beta, bool allow_null) {
    current_ply_ = ply;
    seldepth_ = std::max(seldepth_, ply);
    if (should_stop()) { aborted_ = true; return evaluate_at(position, ply); }
    const auto terminal = position.terminal_status();
    if (terminal.is_terminal()) return terminal_score(terminal, ply);
    if (ply >= kMaxDepth) return evaluate_at(position, ply);
    if (depth <= 0) return quiescence(position, ply, alpha, beta);

    count_node();
    const bool in_check = position.is_in_check(position.side_to_move());
    const bool pv_node = beta - alpha > 1;
    // No continuation can win sooner than the next ply, or lose before this one.
    alpha = std::max(alpha, -kMateScore + ply);
    beta = std::min(beta, kMateScore - ply - 1);
    if (alpha >= beta) return alpha;
    const int original_alpha = alpha;
    const std::uint64_t key = position.transposition_key();
    Move tt_move;
    TTEntry tt;
    if (shared_tt().probe(key ^ tt_key_salt_, tt)) {
        tt_move = tt.best_move;
        const int score = score_from_tt(tt.score, ply);
        if (tt.depth >= depth && (tt.bound == BoundType::Exact ||
            (tt.bound == BoundType::Lower && score >= beta) ||
            (tt.bound == BoundType::Upper && score <= alpha))) return score;
    }
    const int static_eval = evaluate_at(position, ply);
    static_evals_[ply] = static_eval;
    // Reverse futility: a conservative static margin gives a heuristic fail-high
    // at shallow non-PV nodes. Preserve check evasions and decisive-score searches.
    if (options_.use_reverse_futility && !pv_node && !in_check && depth <= 3 && std::abs(beta) < kDecisiveThreshold &&
        std::abs(static_eval) < kDecisiveThreshold && static_eval - (120 + 180 * depth) >= beta)
        return (static_eval + beta) / 2;
    // A different history may suggest an ordering move, never a score/bound.
    // MovePicker checks legality before using it. Evaluation/strength namespaces
    // are shared with the score TT so neither can leak across those boundaries.
    if (!tt_move.is_valid() && options_.use_move_hints)
        tt_move = shared_tt().probe_move(position.position_key() ^ tt_key_salt_);
    const bool improving = ply >= 2 && static_eval > static_evals_[ply - 2];
    if (options_.use_null_move && allow_null && !pv_node && !in_check && depth >= 3 &&
        std::abs(beta) < kDecisiveThreshold && static_eval >= beta &&
        has_non_pawn_material(position, position.side_to_move())) {
        current_path_[ply] = Move{};
        SearchUndo undo;
        position.make_search_null_move(undo);
        if (nnue_model_) nnue_model_->copy_accumulator(accumulators_[ply], accumulators_[ply + 1]);
        const int reduction = kNullMoveBaseReduction + depth / 4;
        int score = -negamax(position, depth - 1 - reduction, ply + 1, -beta, -beta + 1, false);
        position.unmake_search_null_move(undo);
        if (aborted_) return 0;
        if (score >= beta) {
            // Verify deep null cutoffs using a real move before trusting them.
            if (depth >= 7) score = negamax(position, depth - reduction, ply, beta - 1, beta, false);
            if (aborted_) return 0;
            if (score >= beta) return std::min(score, kDecisiveThreshold - 1);
        }
    }

    MovePicker picker(*this, position, ply, tt_move, in_check);
    auto& tried_quiets = tried_quiet_buffers_[ply];
    tried_quiets.clear();
    int best_score = -kInfinity;
    Move best_move;
    const Color mover = position.side_to_move();
    std::size_t index = 0;
    while (const auto selected = picker.next()) {
        const Move move = *selected;
        const bool quiet_candidate = is_quiet(position, move);
        const int history = history_score(mover, move) + continuation_score(move, ply);
        current_path_[ply] = move;
        SearchUndo undo;
        position.make_search_move(move, undo);
        update_accumulator(position, move, undo.move.captured, ply);
        const bool gives_check = position.is_in_check(position.side_to_move());
        const bool quiet = quiet_candidate && !gives_check;
        int reduction = 0;
        if (quiet && !in_check && depth >= 3 && index >= 3 && !same_move(move, tt_move)) {
            reduction = 1 + (depth >= 6 && index >= 8 ? 1 : 0);
            if (pv_node || improving || history > 1500) --reduction;
            if (history < -1500 && index >= 8) ++reduction;
            reduction = std::clamp(reduction, 0, depth - 2);
        }
        int score;
        if (index == 0) score = -negamax(position, depth - 1, ply + 1, -beta, -alpha);
        else {
            score = -negamax(position, depth - 1 - reduction, ply + 1, -alpha - 1, -alpha);
            if (!aborted_ && reduction > 0 && score > alpha)
                score = -negamax(position, depth - 1, ply + 1, -alpha - 1, -alpha);
            if (!aborted_ && score > alpha && score < beta)
                score = -negamax(position, depth - 1, ply + 1, -beta, -alpha);
        }
        position.unmake_search_move(move, undo);
        if (aborted_) return 0;
        if (score > best_score) { best_score = score; best_move = move; }
        alpha = std::max(alpha, score);
        if (alpha >= beta) {
            if (quiet) {
                record_killer(ply, move);
                const int bonus = std::min(2000, depth * depth * 24);
                record_history(mover, move, bonus, ply);
                for (const Move& failed : tried_quiets)
                    record_history(mover, failed, -bonus / 2, ply);
            }
            break;
        }
        if (quiet) tried_quiets.push_back(move);
        ++index;
    }
    if (!best_move.is_valid()) return in_check ? -kMateScore + ply : 0;
    store_tt(key, depth, ply, best_score, original_alpha, beta, best_move);
    if (options_.use_move_hints)
        shared_tt().store_move(position.position_key() ^ tt_key_salt_, best_move, depth, tt_generation_);
    return best_score;
}

bool Search::mate_in_one(Position& position, Move* mating_move) {
    for (const Move& move : position.generate_checking_moves()) {
        if (should_stop()) {
            aborted_ = true;
            return false;
        }
        count_node();
        SearchUndo undo;
        position.make_search_move(move, undo);
        // A rules win/draw/loss is not a checkmate, even with no evasions.
        const bool mate = !position.terminal_status().is_terminal() && !position.has_legal_move();
        position.unmake_search_move(move, undo);
        if (mate) {
            if (mating_move) *mating_move = move;
            return true;
        }
    }
    return false;
}

int Search::quiescence(Position& position, int ply, int alpha, int beta, int qply) {
    if (qsearch_trace_) qsearch_trace_->pv[ply].clear();
    current_ply_ = ply;
    seldepth_ = std::max(seldepth_, ply);
    if (should_stop()) { aborted_ = true; return evaluate_at(position, ply); }
    count_node();
    const auto terminal = position.terminal_status();
    if (terminal.is_terminal()) return terminal_score(terminal, ply);
    if (ply >= kMaxDepth) {
        if (qsearch_trace_) qsearch_trace_->horizon_reached = true;
        return evaluate_at(position, ply);
    }
    const bool in_check = position.is_in_check(position.side_to_move());
    // Include remaining tactical horizon in the key; bounded qsearch values
    // at different qply cannot safely replace one another.
    const auto key = position.transposition_key() ^ (0x517cc1b727220a95ULL * static_cast<unsigned>(qply + 1));
    const int original_alpha = alpha;
    TTEntry tt;
    Move tt_move;
    if (!qsearch_trace_ && shared_tt().probe(key ^ tt_key_salt_, tt)) {
        tt_move = tt.best_move;
        const int score = score_from_tt(tt.score, ply);
        if (tt.bound == BoundType::Exact || (tt.bound == BoundType::Lower && score >= beta) ||
            (tt.bound == BoundType::Upper && score <= alpha)) return score;
    }
    if (qply == 0) {
        Move mate;
        if (mate_in_one(position, &mate)) {
            const int score = kMateScore - ply - 1;
            if (qsearch_trace_) qsearch_trace_->pv[ply] = {mate};
            else store_tt(position.transposition_key(), 0, ply, score, -kInfinity, kInfinity, mate);
            return score;
        }
        if (aborted_) return 0;
    }
    const int static_eval = evaluate_at(position, ply);
    if (qply >= (qsearch_trace_ ? qsearch_trace_->max_qply : kMaxQuiescencePly)) {
        if (qsearch_trace_) qsearch_trace_->horizon_reached = true;
        if (!in_check) return static_eval;
        auto& evasions = move_buffers_[ply];
        position.generate_search_legal_moves(evasions);
        if (evasions.empty()) return -kMateScore + ply;
        int best = -kInfinity;
        for (const Move move : evasions) {
            if (should_stop()) { aborted_ = true; return 0; }
            count_node();
            SearchUndo undo;
            position.make_search_move(move, undo);
            update_accumulator(position, move, undo.move.captured, ply);
            const auto status = position.terminal_status();
            best = std::max(best, status.is_terminal() ? -terminal_score(status, ply + 1)
                                                     : -evaluate_at(position, ply + 1));
            position.unmake_search_move(move, undo);
        }
        return best;
    }
    if (sample_state_ && !in_check) sample_qsearch_position(position, static_eval, ply);
    if (!in_check) {
        if (static_eval >= beta) return static_eval;
        alpha = std::max(alpha, static_eval);
    }
    auto& moves = move_buffers_[ply];
    position.generate_quiescence_moves(moves);
    if (!in_check && qply == 0) {
        // Quiet checks are limited to the first tactical ply. Evasions remain
        // unrestricted, including checking replies and drops.
        for (const Move& check : position.generate_checking_moves()) {
            if (position.piece_at(check.to) == 0 && !check.promote &&
                (!options_.use_qsearch_pruning || position.static_exchange_eval(check) >= 0)) moves.push_back(check);
        }
    }
    if (moves.empty()) return in_check ? -kMateScore + ply : alpha;
    const auto& ordered = ordered_moves(position, moves, ply, tt_move);
    Move best_move;
    for (const auto& candidate : ordered) {
        const Move move = candidate.move;
        const int captured = position.piece_at(move.to);
        const bool check = position.gives_check(move);
        if (options_.use_qsearch_pruning && !in_check && captured != 0 && !check) {
            const int gain = piece_value(piece_type(captured)) + piece_value(unpromote(piece_type(captured))) +
                (move.promote ? piece_value(promote(move.piece)) - piece_value(move.piece) : 0);
            if (static_eval + gain + 200 < alpha && std::abs(alpha) < kDecisiveThreshold) continue;
            const int see = same_move(move, tt_move) ? position.static_exchange_eval(move) : candidate.see;
            if (see < 0) continue;
        }
        current_path_[ply] = move;
        SearchUndo undo;
        position.make_search_move(move, undo);
        update_accumulator(position, move, undo.move.captured, ply);
        const int score = -quiescence(position, ply + 1, -beta, -alpha, qply + 1);
        position.unmake_search_move(move, undo);
        if (aborted_) return 0;
        if (score > alpha) {
            alpha = score;
            best_move = move;
            if (qsearch_trace_) {
                qsearch_trace_->pv[ply] = {move};
                const auto& child_pv = qsearch_trace_->pv[ply + 1];
                qsearch_trace_->pv[ply].insert(qsearch_trace_->pv[ply].end(), child_pv.begin(), child_pv.end());
            }
        }
        if (alpha >= beta) break;
    }
    if (!qsearch_trace_) store_tt(key, 0, ply, alpha, original_alpha, beta, best_move);
    return alpha;
}

int Search::evaluate(const Position& position) const {
    // 静的評価が詰み・入玉などの確定スコアの値域に入らないようにする。
    return std::clamp(evaluate_position(position), -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
}

int Search::evaluate_at(const Position& position, int ply) const {
    if (nnue_model_) return std::clamp(nnue_model_->evaluate(position, accumulators_[ply]),
                                     -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
    return evaluate(position);
}

void Search::update_accumulator(const Position& child, const Move& move, int captured, int ply) {
    if (nnue_model_) nnue_model_->update(child, move, captured, accumulators_[ply], accumulators_[ply + 1]);
}

int Search::hard_time_limit() const {
    return options_.adaptive_time && options_.hard_time_limit_ms > 0
        ? options_.hard_time_limit_ms : options_.time_limit_ms;
}

int Search::elapsed_ms() const {
    const auto now = std::chrono::steady_clock::now();
    return static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count());
}

int Search::thinking_ms() const {
    if (!options_.ponder || !options_.ponder_hit_time) return elapsed_ms();
    const auto start = options_.ponder_hit_time->load(std::memory_order_acquire);
    if (start == 0) return 0;
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return static_cast<int>(std::min<std::int64_t>((now - start) / 1000000, 2147483647));
}

bool Search::should_stop() {
    if (stop_ != nullptr && stop_->load(std::memory_order_relaxed)) {
        return true;
    }
    if (mate_cutoff_ != nullptr && mate_index_ > mate_cutoff_->load(std::memory_order_relaxed)) {
        return true;
    }
    if (options_.node_limit > 0 && current_nodes() >= options_.node_limit) {
        return true;
    }
    if (mate_probe_node_limit_ > 0 && current_nodes() >= mate_probe_node_limit_) return true;
    if (nodes_ >= next_time_check_) {
        const int millis = elapsed_ms();
        if (mate_probe_time_limit_ms_ > 0 && millis >= mate_probe_time_limit_ms_) return true;
        if (!options_.infinite && hard_time_limit() > 0 && thinking_ms() >= hard_time_limit()) {
            return true;
        }
        next_time_check_ = nodes_ + 128;
        if (options_.show_currline && millis >= next_line_ms_) {
            next_line_ms_ = millis + 100;
            publish_line();
        }
        int next_ms = progress_ ? progress_->next_ms.load(std::memory_order_relaxed) : 0;
        // 担当ワーカーが先に終了しても通知が続くよう、全ワーカーで送信時刻を共有する。
        if (progress_ && millis >= next_ms && progress_->next_ms.compare_exchange_strong(
                next_ms, millis + 1000, std::memory_order_relaxed)) {
            SearchInfo info;
            info.depth = iteration_depth_;
            info.seldepth = seldepth_;
            info.has_score = false;
            info.nodes = current_nodes();
            info.elapsed_ms = millis;
            info.hashfull_permille = hashfull_permille();
            info.current_move = current_move_;
            info.current_move_number = current_move_number_;
            emit_info(info, true);
        }
    }
    return false;
}

int Search::move_order_score(const Position& position,
                             const Move& move,
                             int ply,
                             const Move& tt_move,
                             int* see_score) const {
    int score = 0;
    if (same_move(move, tt_move)) {
        score += 4000000;
    }

    const int captured = position.piece_at(move.to);
    if (captured != 0) {
        const int see = position.static_exchange_eval(move);
        if (see_score != nullptr) *see_score = see;
        score += 120000 + piece_value(piece_type(captured)) * 12 + see * 24;
        if (see < 0) {
            score += see * 48;
        }
    }
    if (move.promote) {
        score += 1200;
    }
    if (move.drop) {
        score += 200 + piece_value(move.piece) / 8;
    }

    if (ply < kMaxDepth) {
        if (same_move(move, killer_moves_[ply][0])) {
            score += 90000;
        } else if (same_move(move, killer_moves_[ply][1])) {
            score += 80000;
        }
    }

    if (captured == 0 && !move.promote) {
        score += history_score(position.side_to_move(), move) + continuation_score(move, ply);
    }

    return score;
}

std::vector<Search::OrderedMove> Search::score_moves(const Position& position,
                                                     const std::vector<Move>& moves,
                                                     int ply,
                                                     const Move& tt_move) const {
    std::vector<OrderedMove> ordered_moves;
    ordered_moves.reserve(moves.size());

    for (const Move& move : moves) {
        OrderedMove ordered{move, 0, 0};
        ordered.score = move_order_score(position, move, ply, tt_move, &ordered.see);
        ordered_moves.push_back(ordered);
    }

    std::sort(ordered_moves.begin(),
              ordered_moves.end(),
              [](const OrderedMove& lhs, const OrderedMove& rhs) {
                  return lhs.score > rhs.score;
              });
    return ordered_moves;
}

bool Search::is_quiet(const Position& position, const Move& move) const {
    return !move.promote && position.piece_at(move.to) == 0;
}

bool Search::can_try_null_move(const Position& position,
                               int depth,
                               int beta) const {
    if (depth < 3) {
        return false;
    }
    if (beta >= kDecisiveThreshold || beta <= -kDecisiveThreshold) {
        return false;
    }
    if (position.is_in_check(position.side_to_move())) {
        return false;
    }
    if (!has_non_pawn_material(position, position.side_to_move())) {
        return false;
    }
    return evaluate(position) >= beta - 96 - depth * 16;
}

bool Search::has_non_pawn_material(const Position& position, Color color) const {
    for (int square = 0; square < kSquareCount; ++square) {
        const int piece = position.piece_at(square);
        if (piece == 0 || piece_color(piece) != color) {
            continue;
        }
        const PieceType type = unpromote(piece_type(piece));
        if (type != PieceType::King && type != PieceType::Pawn) {
            return true;
        }
    }
    for (int index = static_cast<int>(PieceType::Lance);
         index <= static_cast<int>(PieceType::Rook);
         ++index) {
        if (position.hand_count(color, static_cast<PieceType>(index)) > 0) {
            return true;
        }
    }
    return false;
}

bool Search::find_forced_mate(const Position& position, int max_ply, std::vector<Move>& pv) {
    pv.clear();
    const int normalized_ply = std::max(1, max_ply | 1);
    Position work = position;
    return mate_search_attack(work, normalized_ply, &pv);
}

bool Search::find_forced_mate_parallel(const Position& position, int max_ply,
                                       std::vector<Move>& pv, std::vector<Search>& workers) {
    pv.clear();
    if (should_stop()) return false;
    const auto moves = score_moves(position, position.generate_checking_moves(), 0, Move{});
    if (moves.size() < 2) return find_forced_mate(position, max_ply, pv);
    count_node();
    std::vector<std::vector<Move>> lines(moves.size());
    std::atomic_size_t cutoff{moves.size()};
    team_->run(moves.size(), [&](std::size_t index, std::size_t worker_index) {
        if (index > cutoff.load(std::memory_order_relaxed)) return;
        Search& worker = workers[worker_index];
        worker.begin_root_move(position, moves[index].move, index);
        worker.mate_cutoff_ = &cutoff;
        worker.mate_index_ = index;
        worker.aborted_ = false;
        Position child = position;
        child.do_move(moves[index].move);
        if (worker.mate_search_defense(child, std::max(1, max_ply | 1) - 1, &lines[index]) &&
            !worker.aborted_) {
            lines[index].insert(lines[index].begin(), moves[index].move);
            std::size_t previous = cutoff.load(std::memory_order_relaxed);
            while (index < previous && !cutoff.compare_exchange_weak(
                       previous, index, std::memory_order_relaxed)) {}
        } else {
            lines[index].clear();
        }
        worker.publish_line(true);
    });
    for (Search& worker : workers) {
        worker.flush_nodes();
        worker.mate_cutoff_ = nullptr;
        worker.aborted_ = false;
        nodes_ += worker.nodes_;
    }
    const std::size_t selected = cutoff.load(std::memory_order_relaxed);
    if (selected == moves.size() || should_stop()) return false;
    pv = std::move(lines[selected]);
    return true;
}

bool Search::mate_search_attack(Position& position,
                                int remaining_ply,
                                std::vector<Move>* pv) {
    seldepth_ = std::max(seldepth_, kMateSearchMaxPly - remaining_ply);
    current_ply_ = kMateSearchMaxPly - remaining_ply;
    if (should_stop()) {
        aborted_ = true;
        return false;
    }
    count_node();

    // These routines prove checkmate only. Repetition, perpetual check,
    // declaration, impasse and move-limit outcomes end the line instead.
    if (position.terminal_status().is_terminal()) return false;

    if (remaining_ply <= 0) {
        return false;
    }

    auto checking_moves = position.generate_checking_moves();
    if (checking_moves.empty()) {
        return false;
    }

    const Move no_tt_move;
    const auto ordered_moves = score_moves(position, checking_moves, 0, no_tt_move);
    for (std::size_t index = 0; index < ordered_moves.size(); ++index) {
        const Move& move = ordered_moves[index].move;
        current_path_[kMateSearchMaxPly - remaining_ply] = move;
        if (remaining_ply == kMateSearchMaxPly) begin_root_move(position, move, index);
        SearchUndo undo;
        position.make_search_move(move, undo);
        std::vector<Move> defense_line;
        std::vector<Move>* next_pv = pv != nullptr ? &defense_line : nullptr;
        const bool mate = mate_search_defense(position, remaining_ply - 1, next_pv);
        position.unmake_search_move(move, undo);
        if (mate) {
            if (pv != nullptr) {
                pv->clear();
                pv->push_back(move);
                pv->insert(pv->end(), defense_line.begin(), defense_line.end());
            }
            return true;
        }
        if (aborted_) {
            return false;
        }
    }

    return false;
}

bool Search::mate_search_defense(Position& position,
                                 int remaining_ply,
                                 std::vector<Move>* pv) {
    seldepth_ = std::max(seldepth_, kMateSearchMaxPly - remaining_ply);
    current_ply_ = kMateSearchMaxPly - remaining_ply;
    if (should_stop()) {
        aborted_ = true;
        return false;
    }
    count_node();

    if (position.terminal_status().is_terminal()) return false;

    auto legal_moves = position.generate_search_legal_moves();
    if (legal_moves.empty()) {
        return position.is_in_check(position.side_to_move());
    }
    if (remaining_ply <= 0) {
        return false;
    }

    const Move no_tt_move;
    const auto ordered_moves = score_moves(position, legal_moves, 0, no_tt_move);

    Move selected_move;
    std::vector<Move> selected_line;
    std::size_t selected_length = 0;
    bool has_selected = false;

    for (const OrderedMove& ordered_move : ordered_moves) {
        const Move& move = ordered_move.move;
        current_path_[kMateSearchMaxPly - remaining_ply] = move;
        SearchUndo undo;
        position.make_search_move(move, undo);
        std::vector<Move> attack_line;
        std::vector<Move>* next_pv = pv != nullptr ? &attack_line : nullptr;
        const bool mate = mate_search_attack(position, remaining_ply - 1, next_pv);
        position.unmake_search_move(move, undo);
        if (!mate) {
            return false;
        }
        if (pv != nullptr) {
            const std::size_t candidate_length = 1 + attack_line.size();
            if (!has_selected || candidate_length > selected_length) {
                has_selected = true;
                selected_move = move;
                selected_length = candidate_length;
                selected_line = std::move(attack_line);
            }
        }
        if (aborted_) {
            return false;
        }
    }

    if (pv != nullptr) {
        pv->clear();
        if (has_selected) {
            pv->push_back(selected_move);
            pv->insert(pv->end(), selected_line.begin(), selected_line.end());
        }
    }

    return true;
}

void Search::record_killer(int ply, const Move& move) {
    if (ply >= kMaxDepth || same_move(move, killer_moves_[ply][0])) {
        return;
    }
    killer_moves_[ply][1] = killer_moves_[ply][0];
    killer_moves_[ply][0] = move;
}

std::size_t Search::continuation_index(const Move& move, int ply) const {
    const auto& previous = current_path_[ply - 1];
    const auto a = static_cast<unsigned>(previous.to * 32 + static_cast<int>(previous.piece) * 2 + previous.drop);
    const auto b = static_cast<unsigned>(move.to * 32 + static_cast<int>(move.piece) * 2 + move.drop);
    return ((a * 0x9e3779b9U) ^ (b * 0x85ebca6bU)) & (continuation_.size() - 1);
}

int Search::continuation_score(const Move& move, int ply) const {
    return ply > 0 && current_path_[ply - 1].is_valid() ? continuation_[continuation_index(move, ply)] : 0;
}

void Search::record_history(Color color, const Move& move, int bonus, int ply) {
    const auto update = [bonus](int value) { return value + bonus - value * std::abs(bonus) / 16384; };
    int& value = history_[static_cast<int>(color)][from_bucket(move)][move.to];
    value = update(value);
    if (ply > 0 && current_path_[ply - 1].is_valid()) {
        auto& continuation = continuation_[continuation_index(move, ply)];
        continuation = static_cast<std::int16_t>(update(continuation));
    }
}

int Search::history_score(Color color, const Move& move) const {
    return history_[static_cast<int>(color)][from_bucket(move)][move.to];
}

const std::vector<Search::OrderedMove>& Search::ordered_moves(const Position& position,
        const std::vector<Move>& moves, int ply, const Move& tt_move) {
    auto& buffer = ordered_buffers_[ply];
    buffer.clear();
    for (const Move& move : moves) {
        const int captured = position.piece_at(move.to);
        int score = 0;
        int see = 0;
        if (same_move(move, tt_move)) score = 4000000;
        else if (captured != 0) {
            see = position.static_exchange_eval(move);
            score = (see >= 0 ? 120000 : -100000) + 16 *
                (piece_value(piece_type(captured)) + piece_value(unpromote(piece_type(captured)))) + see;
        } else {
            score = history_score(position.side_to_move(), move) + continuation_score(move, ply);
            if (ply < kMaxDepth && same_move(move, killer_moves_[ply][0])) score += 90000;
            else if (ply < kMaxDepth && same_move(move, killer_moves_[ply][1])) score += 80000;
        }
        if (move.promote) score += 1200;
        buffer.push_back({move, score, see});
    }
    std::stable_sort(buffer.begin(), buffer.end(), [](const OrderedMove& a, const OrderedMove& b) {
        return a.score > b.score;
    });
    return buffer;
}

int Search::hashfull_permille() const {
    return shared_tt().hashfull_permille(tt_generation_);
}

std::string Search::format_pv(const Position& root, const std::vector<Move>& moves) const {
    Position position = root;
    std::string pv;

    for (const Move& move : moves) {
        if (position.terminal_status().is_terminal() || !move.is_valid()) {
            break;
        }

        const auto legal_moves = position.generate_legal_moves();
        const auto move_it =
            std::find_if(legal_moves.begin(), legal_moves.end(), [&](const Move& candidate) {
                return same_move(candidate, move);
            });
        if (move_it == legal_moves.end()) {
            break;
        }

        if (!pv.empty()) {
            pv += ' ';
        }
        pv += position.move_to_usi(*move_it);
        position.do_move(*move_it);
    }

    return pv;
}

std::string Search::build_pv(const Position& root, const Move& root_move, int max_length) const {
    if (!root_move.is_valid() || max_length <= 0) {
        return "";
    }

    Position position = root;
    Move move = root_move;
    std::string pv;
    std::unordered_set<std::uint64_t> seen_keys;
    seen_keys.insert(position.transposition_key());

    for (int ply = 0; ply < max_length; ++ply) {
        if (position.terminal_status().is_terminal() || !move.is_valid()) {
            break;
        }

        const auto legal_moves = position.generate_legal_moves();
        const auto move_it =
            std::find_if(legal_moves.begin(), legal_moves.end(), [&](const Move& candidate) {
                return same_move(candidate, move);
            });
        if (move_it == legal_moves.end()) {
            break;
        }

        if (!pv.empty()) {
            pv += ' ';
        }
        pv += position.move_to_usi(*move_it);

        position.do_move(*move_it);
        if (!seen_keys.insert(position.transposition_key()).second) {
            break;
        }

        TTEntry tt_entry;
        bool found = shared_tt().probe(position.transposition_key() ^ tt_key_salt_, tt_entry);
        if ((!found || !tt_entry.best_move.is_valid()) && ply + 1 >= iteration_depth_) {
            const int qply = ply + 1 - iteration_depth_;
            const auto qkey = position.transposition_key() ^
                (0x517cc1b727220a95ULL * static_cast<unsigned>(qply + 1));
            found = shared_tt().probe(qkey ^ tt_key_salt_, tt_entry);
        }
        // Generation is replacement age, not validity: the context key already
        // isolates rules, history and evaluation, including previous searches.
        if (!found) break;
        move = tt_entry.best_move;
    }

    return pv;
}

void Search::store_tt(std::uint64_t key,
                      int depth,
                      int ply,
                      int score,
                      int alpha,
                      int beta,
                      const Move& best_move) {
    TTEntry entry;
    entry.key = key ^ tt_key_salt_;
    entry.depth = depth;
    entry.score = score_to_tt(score, ply);
    entry.best_move = best_move;
    entry.generation = tt_generation_;
    if (score <= alpha) {
        entry.bound = BoundType::Upper;
    } else if (score >= beta) {
        entry.bound = BoundType::Lower;
    } else {
        entry.bound = BoundType::Exact;
    }
    shared_tt().store(entry);
}

}  // namespace shogi

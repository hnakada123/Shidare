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
constexpr int kNullMoveBaseReduction = 4;
constexpr int kMateSearchMaxPly = 5;
constexpr int kMaxQuiescencePly = 12;

const std::array<std::array<int, 256>, 64>& lmr_table() {
    static const auto table = [] {
        std::array<std::array<int, 256>, 64> t{};
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 256; ++m) {
                t[d][m] = static_cast<int>(
                    1024.0 * (1.20 + std::log(static_cast<double>(d)) *
                                     std::log(static_cast<double>(m)) / 1.65));
            }
        }
        return t;
    }();
    return table;
}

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

bool Search::set_private_hash_mb(std::size_t hash_size_mb) {
    if (hash_size_mb == 0) {
        own_tt_.reset();
        return true;
    }
    if (!own_tt_) own_tt_ = std::make_unique<SharedTranspositionTable>();
    return own_tt_->resize_mb(hash_size_mb);
}

SharedTranspositionTable& Search::active_tt() const {
    return own_tt_ ? *own_tt_ : shared_tt();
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
    local_stop_ = nullptr;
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
    current_quiet_.fill(false);
    pawn_keys_.fill(0);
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
    eval_weights_ = get_evaluation_weights();
    default_eval_weights_ = (eval_weights_ == kDefaultEvaluationWeights);
    if (!nnue_model_) {
        const auto gen = get_evaluation_generation();
        if (eval_cache_.empty()) {
            eval_cache_.resize(kEvalCacheSize);
            eval_cache_eval_gen_ = gen;
            eval_cache_gen_ = 1;
        } else if (eval_cache_eval_gen_ != gen) {
            eval_cache_eval_gen_ = gen;
            if (++eval_cache_gen_ == 0) {
                for (auto& e : eval_cache_) e.generation = 0;
                eval_cache_gen_ = 1;
            }
        }
    }
    if (nnue_model_ && accumulators_.empty()) accumulators_.resize(kMaxDepth + 1);
    if (nnue_model_ && nnue_model_->is_v3() && !finny_cache_) finny_cache_ = std::make_unique<NnueFinnyCache>();
    aborted_ = false;
    for (auto& ply_killers : killer_moves_) {
        ply_killers = {Move{}, Move{}};
    }
    for (auto& color_history : history_) {
        for (auto& from_history : color_history) {
            for (int& value : from_history) value = options.limit_strength ? 0 : value / 2;
        }
    }
    for (auto& side : piece_to_history_) {
        for (auto& pt : side) {
            for (auto& value : pt) value = static_cast<std::int16_t>(options.limit_strength ? 0 : value / 2);
        }
    }
    constexpr std::size_t kPawnHistTotal = kPawnHistBuckets * 2 * 15 * kSquareCount;
    if (pawn_history_.size() != kPawnHistTotal) {
        pawn_history_.assign(kPawnHistTotal, 0);
    } else {
        for (auto& value : pawn_history_) value = static_cast<std::int16_t>(options.limit_strength ? 0 : value / 2);
    }
    constexpr std::size_t kContTotal = kContBuckets * kContRowStride;
    auto reset_cont = [&](std::vector<std::int16_t>& tbl) {
        if (tbl.size() != kContTotal) {
            tbl.assign(kContTotal, 0);
        } else {
            for (auto& value : tbl) value = static_cast<std::int16_t>(options.limit_strength ? 0 : value / 2);
        }
    };
    reset_cont(continuation_);
    reset_cont(followup_);
    reset_cont(followup4_);
    for (auto& side : low_ply_history_) {
        for (auto& p : side) {
            for (auto& f : p) {
                for (auto& value : f) value = static_cast<std::int16_t>(options.limit_strength ? 0 : value / 2);
            }
        }
    }
    for (auto& side : pawn_corr_) {
        for (auto& value : side) value = static_cast<std::int16_t>(options.limit_strength ? 0 : (value * 3) / 4);
    }
    for (auto& side : non_pawn_corr_) {
        for (auto& pc : side) {
            for (auto& value : pc) value = static_cast<std::int16_t>(options.limit_strength ? 0 : (value * 3) / 4);
        }
    }
    for (auto& side : cont_corr_) {
        for (auto& value : side) value = static_cast<std::int16_t>(options.limit_strength ? 0 : (value * 3) / 4);
    }
    for (auto& side : king_corr_) {
        for (auto& value : side) value = static_cast<std::int16_t>(options.limit_strength ? 0 : (value * 3) / 4);
    }
    for (auto& side : capture_history_) {
        for (auto& c : side) {
            for (auto& s : c) {
                for (auto& value : s) value = static_cast<std::int16_t>(options.limit_strength ? 0 : value / 2);
            }
        }
    }
    if (options.limit_strength) {
        for (auto& c : countermoves_) for (auto& p : c) p.fill(Move{});
    }
    repetition_hit_ = false;
}

void Search::clear_learning() {
    for (auto& color : history_) for (auto& from : color) from.fill(0);
    for (auto& side : piece_to_history_) for (auto& pt : side) pt.fill(0);
    std::fill(pawn_history_.begin(), pawn_history_.end(), 0);
    std::fill(continuation_.begin(), continuation_.end(), 0);
    std::fill(followup_.begin(), followup_.end(), 0);
    std::fill(followup4_.begin(), followup4_.end(), 0);
    for (auto& side : low_ply_history_) for (auto& p : side) for (auto& f : p) f.fill(0);
    for (auto& side : pawn_corr_) side.fill(0);
    for (auto& side : non_pawn_corr_) for (auto& pc : side) pc.fill(0);
    for (auto& side : cont_corr_) side.fill(0);
    for (auto& side : king_corr_) side.fill(0);
    for (auto& c : countermoves_) for (auto& p : c) p.fill(Move{});
    for (auto& side : capture_history_) for (auto& c : side) for (auto& s : c) s.fill(0);
    for (auto& w : workers_) {
        if (w) w->clear_learning();
    }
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
    reset_state(options, stop, std::chrono::steady_clock::now(), nullptr, active_tt().next_generation());
    qsearch_trace_ = std::make_unique<QsearchTrace>();
    qsearch_trace_->max_qply = std::clamp(max_qply, 0, kMaxQuiescencePly);
    struct Cleanup {
        Search& search;
        ~Cleanup() { search.qsearch_trace_.reset(); search.stop_ = nullptr; }
    } cleanup{*this};
    Position work = root;
    if (nnue_model_) nnue_model_->refresh(work, accumulators_[0], finny_cache_.get());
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
        // Flush every node only under strict low-budget / strength-limit constraints;
        // otherwise batch 64 nodes to eliminate atomic cache-line contention across threads.
        const bool exact_nodes = options_.limit_strength ||
                                 (options_.node_limit > 0 && options_.node_limit <= 4096);
        if (exact_nodes || pending_nodes_ >= 64) flush_nodes();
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
    current_quiet_[0] = (root.piece_at(move.to) == 0 && !move.promote);
    pawn_keys_[0] = root.pawn_key();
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
    if (nnue_model_) {
        if (nnue_model_->is_v3()) {
            if (!accumulators_[0].v3_computed[0] || !accumulators_[0].v3_computed[1] ||
                accumulators_[0].position_key != root.position_key()) {
                nnue_model_->refresh(root, accumulators_[0], finny_cache_.get());
            }
            nnue_model_->mark_dirty(child, root_move, undo.move.captured, accumulators_[1]);
        } else {
            nnue_model_->refresh(child, accumulators_[1]);
        }
    }
    const int score = -negamax(child, depth - 1, 1, -beta, -alpha, true, beta - alpha == 1);
    child.unmake_search_move(root_move, undo);
    return score;
}

SearchResult Search::find_best_move(const Position& root,
                                    const SearchOptions& requested_options,
                                    std::atomic_bool& stop,
                                    const std::function<void(const SearchInfo&)>& on_info) {
    SearchOptions options = requested_options;
    options.apply_strength_limit();
    const std::uint8_t tt_generation = active_tt().next_generation();
    reset_state(options, stop, std::chrono::steady_clock::now(), nullptr, tt_generation);
    {
        const auto& rules = root.rules();
        const std::uint64_t rules_bits =
            (static_cast<std::uint64_t>(rules.max_moves_to_draw) << 8) ^
            (static_cast<std::uint64_t>(rules.entering_king_rule) << 1) ^
            static_cast<std::uint64_t>(rules.generate_all_legal_moves);
        tt_key_salt_ ^= mix_search_salt(rules_bits + 0x517cc1b727220a95ULL);
    }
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
    static_evals_[0] = root.side_to_move_in_check() ? kTtNoEval : evaluate(root);
    const int multi_pv = std::max(1, std::min(options.multi_pv, static_cast<int>(legal_moves.size())));

    const int thread_count = std::max(1, std::min({options.threads, 128, static_cast<int>(legal_moves.size())}));
    const std::size_t worker_count = static_cast<std::size_t>(thread_count);
    const bool use_lazy_smp = thread_count > 1 && multi_pv == 1 && !options.show_refutations &&
                              !options.limit_strength && options.aspiration_window_cp >= 10 &&
                              options.max_depth >= 2 &&
                              (options.node_limit == 0 || options.node_limit > 1024);
    progress_->threads = thread_count;
    progress_->lines.resize(worker_count);
    progress_->refutations.resize(legal_moves.size());
    std::atomic<std::uint64_t> shared_nodes{0};
    struct WorkerGuard {
        std::vector<std::unique_ptr<Search>>& workers;
        ~WorkerGuard() {
            for (auto& w : workers) {
                if (!w) continue;
                w->progress_.reset();
                w->local_stop_ = nullptr;
                w->stop_ = nullptr;
                w->shared_nodes_ = nullptr;
                w->smp_depth_counts_ = nullptr;
                w->smp_worker_count_ = 1;
            }
        }
    } worker_guard{workers_};
    if (thread_count > 1) {
        if (!team_ || team_->size() != worker_count) {
            team_ = std::make_unique<ParallelTeam>(thread_count);
        }
        if (workers_.size() < worker_count) {
            const std::size_t prev = workers_.size();
            workers_.resize(worker_count);
            for (std::size_t i = prev; i < worker_count; ++i) {
                workers_[i] = std::make_unique<Search>();
            }
        }
        for (std::size_t i = 0; i < worker_count; ++i) {
            Search& worker = *workers_[i];
            worker.reset_state(options, stop, start_time_, &shared_nodes, tt_generation);
            worker.tt_key_salt_ = tt_key_salt_;
            if (!use_lazy_smp) {
                worker.history_ = history_;
                worker.piece_to_history_ = piece_to_history_;
                worker.pawn_history_ = pawn_history_;
                worker.continuation_ = continuation_;
                worker.followup_ = followup_;
                worker.followup4_ = followup4_;
                worker.low_ply_history_ = low_ply_history_;
                worker.pawn_corr_ = pawn_corr_;
                worker.non_pawn_corr_ = non_pawn_corr_;
                worker.cont_corr_ = cont_corr_;
                worker.king_corr_ = king_corr_;
                worker.countermoves_ = countermoves_;
                worker.capture_history_ = capture_history_;
            }
            worker.static_evals_[0] = static_evals_[0];
            worker.progress_ = progress_;
            worker.worker_index_ = i;
        }
    }

    // Even if no full iteration fits (tiny node/time budget or strength-limited),
    // retain an evaluated legal move rather than generation order.
    Move fallback = legal_moves.front();
    const bool need_full_fallback = options.limit_strength ||
        (options.node_limit > 0 && options.node_limit < 512) ||
        (!options.infinite && options.time_limit_ms > 0 && options.time_limit_ms < 5);
    if (need_full_fallback) {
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
    } else {
        Move root_tt_move;
        TTEntry root_tt;
        if (active_tt().probe(search_tt_key(root) ^ tt_key_salt_, root_tt)) {
            root_tt_move = root_tt.best_move;
        }
        int fallback_score = -kInfinity;
        for (const Move& move : legal_moves) {
            const int score = move_order_score(root, move, 0, root_tt_move);
            if (score > fallback_score) {
                fallback_score = score;
                fallback = move;
            }
        }
    }
    shared_nodes.store(nodes_, std::memory_order_relaxed);

    // Fast 1-ply mate check + bounded preliminary 5-ply mate probe.
    // On normal full-depth searches, keep the preliminary probe tight so midgame positions
    // with checking drops do not burn 10-15% of the clock before iterative deepening starts.
    const bool deep_search = options.max_depth > kMateSearchMaxPly;
    const std::uint64_t max_probe_nodes = deep_search ? 1024ULL : 8192ULL;
    const std::uint64_t probe_nodes = options.node_limit > 0
        ? std::max<std::uint64_t>(1, options.node_limit / (deep_search ? 16 : 8)) : max_probe_nodes;
    mate_probe_node_limit_ = current_nodes() + std::min<std::uint64_t>(max_probe_nodes, probe_nodes);
    mate_probe_time_limit_ms_ = (!options.infinite && options.time_limit_ms > 0)
        ? elapsed_ms() + std::max(1, options.time_limit_ms / (deep_search ? 32 : 8)) : 0;
    if (thread_count > 1) {
        for (std::size_t i = 0; i < worker_count; ++i) {
            workers_[i]->mate_probe_node_limit_ = mate_probe_node_limit_;
            workers_[i]->mate_probe_time_limit_ms_ = mate_probe_time_limit_ms_;
        }
    }
    std::vector<Move> mating_line;
    iteration_depth_ = kMateSearchMaxPly;
    if (thread_count > 1) {
        for (std::size_t i = 0; i < worker_count; ++i) workers_[i]->iteration_depth_ = kMateSearchMaxPly;
    }
    const bool run_mate_probe = !options.limit_strength && !options.restrict_searchmoves &&
        (options.infinite || options.max_depth >= 3 || options.time_limit_ms >= 200) &&
        (!deep_search || static_evals_[0] == kTtNoEval || static_evals_[0] >= -200);
    if (!options.limit_strength && !options.restrict_searchmoves && !run_mate_probe) {
        Position work = root;
        Move m1;
        if (mate_in_one(work, &m1)) {
            mating_line.push_back(m1);
        }
    }
    if ((run_mate_probe &&
        (thread_count > 1 ? find_forced_mate_parallel(root, kMateSearchMaxPly, mating_line, worker_count)
                          : find_forced_mate(root, kMateSearchMaxPly, mating_line)) &&
        !mating_line.empty()) ||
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
    if (thread_count > 1) {
        for (std::size_t i = 0; i < worker_count; ++i) {
            workers_[i]->mate_probe_node_limit_ = 0;
            workers_[i]->mate_probe_time_limit_ms_ = 0;
            workers_[i]->aborted_ = false;
        }
    }
    shared_nodes.store(nodes_, std::memory_order_relaxed);

    const auto reported_nodes = [&]() {
        if (thread_count > 1) {
            return shared_nodes.load(std::memory_order_relaxed) + pending_nodes_;
        }
        return current_nodes();
    };

    const auto coordinator_should_stop = [&](bool ybwc) {
        if (!ybwc) {
            return should_stop();
        }
        if (stop.load(std::memory_order_relaxed)) {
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
    std::vector<std::uint64_t> prev_root_nodes(legal_moves.size(), 0);

    const auto run_iterative_deepening = [&](bool ybwc) {
        for (int depth = 1; depth <= options.max_depth; ++depth) {
            if (coordinator_should_stop(ybwc)) {
                break;
            }
            iteration_depth_ = depth;
            if (ybwc) {
                for (std::size_t i = 0; i < worker_count; ++i) workers_[i]->iteration_depth_ = depth;
            }

            Move tt_move;
            TTEntry tt_entry;
            if (active_tt().probe(search_tt_key(root) ^ tt_key_salt_, tt_entry)) {
                tt_move = tt_entry.best_move;
            }
            if (!tt_move.is_valid() && options_.use_move_hints)
                tt_move = active_tt().probe_move(root.position_key() ^ tt_key_salt_);

            std::vector<RootMove> root_moves;
            root_moves.reserve(legal_moves.size());
            for (std::size_t i = 0; i < legal_moves.size(); ++i) {
                const Move& move = legal_moves[i];
                int score = move_order_score(root, move, 0, tt_move);
                if (same_move(move, previous_best)) {
                    score += 2000000;
                } else if (prev_root_nodes[i] > 0) {
                    score += static_cast<int>(std::min<std::uint64_t>(prev_root_nodes[i], 1000000ULL));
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
            int aspiration_delta = std::max(options.aspiration_window_cp, 1);
            if (multi_pv == 1 && result.completed_depth > 0 &&
                depth >= options.aspiration_min_depth && options.aspiration_window_cp > 0 &&
                std::abs(result.score_cp) < kDecisiveThreshold) {
                const int raw_width = (nnue_model_ && options.aspiration_window_cp == 30)
                    ? 45 : options.aspiration_window_cp;
                const int width = std::min(raw_width, kInfinity);
                window_alpha = std::max(-kInfinity, result.score_cp - width);
                window_beta = std::min(kInfinity, result.score_cp + width);
                aspiration_delta = std::max(width * 2, 45);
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
                if (!ybwc) {
                    if (multi_pv == 1) {
                        for (std::size_t move_index = 0; move_index < root_moves.size(); ++move_index) {
                            if (should_stop()) {
                                aborted_ = true;
                                break;
                            }

                            begin_root_move(root, root_moves[move_index].move, move_index);

                            const std::uint64_t nodes_before = nodes_;
                            const Move& rm = root_moves[move_index].move;
                            int score = 0;
                            if (move_index == 0) {
                                score = search_root_move(root, rm, depth, alpha, beta);
                            } else {
                                int root_r = 0;
                                if (depth >= 5 && move_index >= 2 && !options.limit_strength &&
                                    !options.show_refutations && !root.side_to_move_in_check() &&
                                    root.piece_at(rm.to) == 0 && !rm.promote && !root.gives_check(rm)) {
                                    const int r = lmr_table()[std::min(depth, 63)]
                                                             [std::min<std::size_t>(move_index, 255)] - 1024;
                                    root_r = std::clamp(r / 1024, 0, std::max(0, depth - 2));
                                }
                                score = search_root_move(root, rm, depth - root_r, alpha, alpha + 1);
                                if (!aborted_ && root_r > 0 && score > alpha) {
                                    score = search_root_move(root, rm, depth, alpha, alpha + 1);
                                }
                                if (!aborted_ && score > alpha && score < beta) {
                                    score = search_root_move(root, rm, depth, alpha, beta);
                                }
                            }
                            root_moves[move_index].nodes += nodes_ - nodes_before;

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
                        Search& first = *workers_[0];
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
                        Search& worker = *workers_[worker_index];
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
                    for (std::size_t i = 0; i < worker_count; ++i) workers_[i]->flush_nodes();
                    for (std::size_t i = 0; i < worker_count; ++i) {
                        seldepth_ = std::max(seldepth_, workers_[i]->seldepth_);
                    }

                    last_hashfull = hashfull_permille();
                    for (std::size_t i = 0; i < worker_count; ++i) {
                        if (workers_[i]->aborted_) {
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
                    if (best_score <= window_alpha) {
                        if (window_beta - window_alpha >= 20) {
                            window_beta = (window_alpha + window_beta) / 2;
                        }
                        window_alpha = (aspiration_delta >= 900 || best_score <= -kDecisiveThreshold)
                            ? -kInfinity
                            : std::max(-kInfinity, best_score - aspiration_delta);
                    } else {
                        window_beta = (aspiration_delta >= 900 || best_score >= kDecisiveThreshold)
                            ? kInfinity
                            : std::min(kInfinity, best_score + aspiration_delta);
                    }
                    aspiration_delta = std::min(
                        kInfinity, aspiration_delta * 2 + (std::abs(best_score) >= 1000 ? 120 : 0));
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
            for (const auto& rm : root_moves) {
                for (std::size_t i = 0; i < legal_moves.size(); ++i) {
                    if (same_move(legal_moves[i], rm.move)) {
                        prev_root_nodes[i] = rm.nodes;
                        break;
                    }
                }
            }
            if (ybwc && !options.limit_strength) {
                const auto& winner = *workers_[root_moves[best_index].worker_index];
                history_ = winner.history_;
                piece_to_history_ = winner.piece_to_history_;
                pawn_history_ = winner.pawn_history_;
                continuation_ = winner.continuation_;
                followup_ = winner.followup_;
                followup4_ = winner.followup4_;
                low_ply_history_ = winner.low_ply_history_;
                pawn_corr_ = winner.pawn_corr_;
                non_pawn_corr_ = winner.non_pawn_corr_;
                cont_corr_ = winner.cont_corr_;
                king_corr_ = winner.king_corr_;
                countermoves_ = winner.countermoves_;
                capture_history_ = winner.capture_history_;
            }
            // 初手を制限した値は、全合法手を探索した局面の確定値として保存しない。
            if (!options.restrict_searchmoves) {
                store_tt(search_tt_key(root), depth, 0, best_score, -kInfinity, kInfinity, best_move,
                         static_evals_[0], true);
                if (options_.use_move_hints)
                    active_tt().store_move(root.position_key() ^ tt_key_salt_, best_move, depth, tt_generation_);
            }
            std::string pv;
            if (!ybwc) {
                pv = build_pv(root, best_move, std::max(depth, std::abs(mate_distance(best_score).value_or(0))));
            } else {
                pv = workers_[root_moves[best_index].worker_index]->build_pv(
                    root, best_move, std::max(depth, std::abs(mate_distance(best_score).value_or(0))));
            }
            result.best_move = best_move;
            result.has_best_move = true;
            result.score_cp = best_score;
            result.completed_depth = depth;
            if (smp_depth_counts_ && depth >= 0 && depth <= kMaxDepth) {
                (*smp_depth_counts_)[static_cast<std::size_t>(depth)].fetch_add(1, std::memory_order_relaxed);
            }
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
                    if (ybwc) {
                        root_moves[pv_index].pv = workers_[root_moves[pv_index].worker_index]->build_pv(
                            root, root_moves[pv_index].move,
                            std::max(depth, std::abs(mate_distance(root_moves[pv_index].score).value_or(0))));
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
            if (options.byoyomi_only && !options.infinite && options.time_limit_ms > 0) {
                const int thinking = thinking_ms();
                if (legal_moves.size() == 1 && (!options.ponder || thinking > 0) &&
                    multi_pv == 1 && depth >= 6) {
                    break;
                }
                if ((!options.ponder || thinking > 0) && multi_pv == 1 &&
                    std::abs(best_score) >= kMateThreshold && stable_iterations >= 2 && depth >= 6) {
                    break;
                }
            } else if (options.adaptive_time && !options.infinite && options.time_limit_ms > 0) {
                const int thinking = thinking_ms();
                if (legal_moves.size() == 1 && (!options.ponder || thinking > 0) &&
                    multi_pv == 1 && depth >= 4) {
                    break;
                }
                if ((!options.ponder || thinking > 0) && multi_pv == 1 &&
                    std::abs(best_score) >= kMateThreshold && stable_iterations >= 2 && depth >= 6) {
                    break;
                }
                if (depth >= 2 && thinking > 0) {
                    double factor = 1.0;
                    if (stable_iterations == 0) factor = 1.45;
                    else if (stable_iterations == 1) factor = 1.10;
                    else if (stable_iterations == 2) factor = 0.90;
                    else if (stable_iterations == 3) factor = 0.75;
                    else factor = 0.62;

                    if (score_drop > 50) {
                        factor = std::min(2.6, factor + static_cast<double>(score_drop) / 180.0);
                    }
                    if (depth >= 5 && !ybwc && multi_pv == 1) {
                        std::uint64_t total_rm_nodes = 0;
                        for (const auto& rm : root_moves) total_rm_nodes += rm.nodes;
                        if (total_rm_nodes > 0) {
                            const double best_frac =
                                static_cast<double>(root_moves[best_index].nodes) /
                                static_cast<double>(total_rm_nodes);
                            const double node_scale = std::clamp(1.45 - 0.85 * best_frac, 0.60, 1.35);
                            factor = std::clamp(factor * node_scale, 0.45, 2.6);
                        }
                    }
                    const int target = static_cast<int>(
                        std::min<double>(hard_time_limit(), options.time_limit_ms * factor));
                    const int iteration_ms = result.elapsed_ms - previous_iteration_ms;
                    if (thinking >= target ||
                        (stable_iterations >= 1 && thinking + iteration_ms * 1.35 >= target)) {
                        break;
                    }
                }
            }
            previous_iteration_ms = result.elapsed_ms;
        }
    };

    if (use_lazy_smp) {
        std::atomic_bool smp_stop{false};
        std::array<std::atomic_int, kMaxDepth + 1> smp_depth_counts{};
        for (auto& c : smp_depth_counts) c.store(0, std::memory_order_relaxed);
        smp_depth_counts_ = &smp_depth_counts;
        smp_worker_count_ = worker_count;
        for (std::size_t i = 1; i < worker_count; ++i) {
            workers_[i]->local_stop_ = &smp_stop;
            workers_[i]->smp_depth_counts_ = &smp_depth_counts;
            workers_[i]->smp_worker_count_ = worker_count;
        }
        shared_nodes_ = &shared_nodes;
        pending_nodes_ = 0;
        struct SmpCleanup {
            Search& self;
            std::atomic_bool& smp_stop;
            ~SmpCleanup() {
                smp_stop.store(true, std::memory_order_release);
                self.flush_nodes();
                self.shared_nodes_ = nullptr;
                self.smp_depth_counts_ = nullptr;
                self.smp_worker_count_ = 1;
            }
        } smp_cleanup{*this, smp_stop};

        team_->run_all([&](std::size_t worker_index) {
            if (worker_index == 0) {
                struct SignalStop {
                    std::atomic_bool& flag;
                    ~SignalStop() { flag.store(true, std::memory_order_release); }
                } signal_stop{smp_stop};
                run_iterative_deepening(false);
                flush_nodes();
            } else {
                workers_[worker_index]->run_smp_helper(root, legal_moves, fallback, options.max_depth);
                workers_[worker_index]->flush_nodes();
            }
        });
        for (std::size_t i = 1; i < worker_count; ++i) {
            workers_[i]->flush_nodes();
            seldepth_ = std::max(seldepth_, workers_[i]->seldepth_);
        }
        // Lazy SMP thread voting: combine Worker 0 and helper workers by depth-weighted score.
        struct SmpVote {
            Move move;
            int score;
            int depth;
        };
        std::vector<SmpVote> completed_votes;
        completed_votes.reserve(worker_count);
        if (result.has_best_move && result.completed_depth > 0) {
            completed_votes.push_back({result.best_move, result.score_cp, result.completed_depth});
        }
        for (std::size_t i = 1; i < worker_count; ++i) {
            const Search& w = *workers_[i];
            if (w.smp_completed_depth_ > 0 && w.smp_best_move_.is_valid()) {
                completed_votes.push_back({w.smp_best_move_, w.smp_best_score_, w.smp_completed_depth_});
            }
        }
        if (completed_votes.size() >= 2) {
            std::size_t best_vote_idx = 0;
            bool mate_found = false;
            for (std::size_t i = 0; i < completed_votes.size(); ++i) {
                if (completed_votes[i].score >= kMateThreshold) {
                    if (!mate_found || completed_votes[i].score > completed_votes[best_vote_idx].score) {
                        mate_found = true;
                        best_vote_idx = i;
                    }
                }
            }
            if (!mate_found) {
                auto clamped_vote_score = [](int s) {
                    return std::clamp(s, -kDecisiveThreshold, kDecisiveThreshold);
                };
                int min_score = clamped_vote_score(completed_votes.front().score);
                for (const auto& v : completed_votes) {
                    min_score = std::min(min_score, clamped_vote_score(v.score));
                }
                const int vote_offset = nnue_model_ ? 40 : 14;
                std::vector<std::int64_t> move_weights(completed_votes.size(), 0);
                for (std::size_t i = 0; i < completed_votes.size(); ++i) {
                    const std::int64_t w = static_cast<std::int64_t>(
                                               clamped_vote_score(completed_votes[i].score) - min_score + vote_offset) *
                                           static_cast<std::int64_t>(completed_votes[i].depth);
                    for (std::size_t j = 0; j < completed_votes.size(); ++j) {
                        if (same_move(completed_votes[j].move, completed_votes[i].move)) {
                            move_weights[j] += w;
                            break;
                        }
                    }
                }
                std::size_t best_group = 0;
                for (std::size_t i = 1; i < completed_votes.size(); ++i) {
                    if (move_weights[i] > move_weights[best_group]) best_group = i;
                }
                best_vote_idx = best_group;
                for (std::size_t i = 0; i < completed_votes.size(); ++i) {
                    if (same_move(completed_votes[i].move, completed_votes[best_group].move) &&
                        (completed_votes[i].depth > completed_votes[best_vote_idx].depth ||
                         (completed_votes[i].depth == completed_votes[best_vote_idx].depth &&
                          completed_votes[i].score > completed_votes[best_vote_idx].score))) {
                        best_vote_idx = i;
                    }
                }
            }
            const auto& chosen = completed_votes[best_vote_idx];
            if (!result.has_best_move || !same_move(chosen.move, result.best_move) ||
                chosen.depth > result.completed_depth) {
                result.best_move = chosen.move;
                result.has_best_move = true;
                result.score_cp = chosen.score;
                result.completed_depth = std::max(result.completed_depth, chosen.depth);
                result.nodes = shared_nodes.load(std::memory_order_relaxed);
                result.elapsed_ms = elapsed_ms();
                result.pv = build_pv(
                    root, chosen.move,
                    std::max(result.completed_depth, std::abs(mate_distance(chosen.score).value_or(0))));
                SearchInfo info;
                info.depth = result.completed_depth;
                info.seldepth = seldepth_;
                info.hashfull_permille = last_hashfull;
                info.score_cp = result.score_cp;
                info.nodes = result.nodes;
                info.elapsed_ms = result.elapsed_ms;
                info.pv = result.pv;
                emit_info(info);
            }
        }
        if (result.has_best_move) {
            result.nodes = shared_nodes.load(std::memory_order_relaxed);
        }
    } else {
        run_iterative_deepening(thread_count > 1);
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
    MovePicker(Search& search, const Position& position, int ply, const Move& tt, bool in_check,
               Position::FastCheckInfo* check_info = nullptr, bool* check_info_ready = nullptr)
        : search_(search), position_(position), ply_(ply), tt_(tt), in_check_(in_check),
          check_info_(check_info), check_info_ready_(check_info_ready) {
        search_.bad_capture_buffers_[ply_].clear();
        if (in_check_) {
            auto& moves = search_.move_buffers_[ply_];
            position_.generate_quiescence_moves(moves);
            evasions_ready_ = true;
            if (moves.size() == 1) {
                single_evasion_ = true;
                single_move_ = moves[0];
                stage_ = 4;
            } else if (moves.empty()) {
                stage_ = 4;
            }
        }
    }
    void skip_quiets() { skip_quiets_ = true; }
    bool is_single_evasion() const { return single_evasion_; }
    void invalidate_evasions() { evasions_ready_ = false; }
    std::optional<OrderedMove> next() {
        if (single_evasion_) {
            if (single_emitted_) return std::nullopt;
            single_emitted_ = true;
            return OrderedMove{single_move_, 4000000, 0, 0};
        }
        if (stage_ == 0) {
            stage_ = 1;
            if (tt_.is_valid()) {
                bool tt_legal = false;
                if (in_check_ && evasions_ready_) {
                    const auto& moves = search_.move_buffers_[ply_];
                    for (const Move& m : moves) {
                        if (same_move(m, tt_)) { tt_legal = true; break; }
                    }
                } else {
                    tt_legal = position_.is_legal_move(tt_);
                }
                if (tt_legal) {
                    const int see = (position_.piece_at(tt_.to) != 0 || tt_.promote)
                        ? position_.static_exchange_eval(tt_) : 0;
                    return OrderedMove{tt_, 4000000, see, 0};
                }
            }
        }
        for (;;) {
            if (buffer_ && index_ < buffer_->size()) {
                if (skip_quiets_ && stage_ == 3) {
                    if (check_info_ && check_info_ready_ && !(*check_info_ready_)) {
                        position_.prepare_fast_check_info(*check_info_);
                        *check_info_ready_ = true;
                    }
                    while (index_ < buffer_->size()) {
                        const auto item = (*buffer_)[index_++];
                        const bool is_chk = check_info_
                            ? position_.gives_check_fast(item.move, *check_info_)
                            : position_.gives_check(item.move);
                        if (is_chk) return item;
                    }
                    continue;
                }
                // Incremental partial selection: avoids full O(N log N) sort and heap allocs on cut nodes.
                std::size_t best = index_;
                int best_score = (*buffer_)[best].score;
                for (std::size_t i = index_ + 1; i < buffer_->size(); ++i) {
                    if ((*buffer_)[i].score > best_score) {
                        best_score = (*buffer_)[i].score;
                        best = i;
                    }
                }
                if (best != index_) std::swap((*buffer_)[index_], (*buffer_)[best]);
                return (*buffer_)[index_++];
            }
            index_ = 0;
            auto& moves = search_.move_buffers_[ply_];
            auto& bad = search_.bad_capture_buffers_[ply_];
            switch (stage_++) {
                case 1: {
                    if (!(in_check_ && evasions_ready_)) {
                        position_.generate_quiescence_moves(moves);
                    }
                    auto& ordered = search_.fill_scored_moves(position_, moves, ply_, tt_);
                    std::size_t write = 0;
                    for (std::size_t i = 0; i < ordered.size(); ++i) {
                        const auto& item = ordered[i];
                        if (same_move(item.move, tt_)) continue;
                        if (!in_check_ && item.see < 0 &&
                            (position_.piece_at(item.move.to) != 0 || item.move.promote)) {
                            bad.push_back(item);
                            continue;
                        }
                        if (write != i) ordered[write] = item;
                        ++write;
                    }
                    ordered.resize(write);
                    buffer_ = &ordered;
                    // Tactical generation supplies every legal evasion in check.
                    if (in_check_) stage_ = 4;
                    break;
                }
                case 2: {
                    if (skip_quiets_) {
                        position_.generate_checking_moves(moves);
                        auto& ordered = search_.fill_scored_moves(position_, moves, ply_, tt_);
                        std::size_t write = 0;
                        for (std::size_t i = 0; i < ordered.size(); ++i) {
                            const auto& m = ordered[i].move;
                            if (same_move(m, tt_) || position_.piece_at(m.to) != 0 || m.promote) continue;
                            if (write != i) ordered[write] = ordered[i];
                            ++write;
                        }
                        ordered.resize(write);
                        buffer_ = &ordered;
                        break;
                    }
                    position_.generate_quiet_moves(moves);
                    auto& ordered = search_.fill_scored_moves(position_, moves, ply_, tt_);
                    if (tt_.is_valid()) {
                        std::size_t write = 0;
                        for (std::size_t i = 0; i < ordered.size(); ++i) {
                            if (same_move(ordered[i].move, tt_)) continue;
                            if (write != i) ordered[write] = ordered[i];
                            ++write;
                        }
                        ordered.resize(write);
                    }
                    buffer_ = &ordered;
                    break;
                }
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
    Position::FastCheckInfo* check_info_ = nullptr;
    bool* check_info_ready_ = nullptr;
    bool skip_quiets_ = false;
    bool evasions_ready_ = false;
    bool single_evasion_ = false;
    bool single_emitted_ = false;
    Move single_move_{};
    int stage_ = 0;
    std::size_t index_ = 0;
    std::vector<OrderedMove>* buffer_ = nullptr;
};

int Search::negamax(Position& position, int depth, int ply, int alpha, int beta,
                    bool allow_null, bool cut_node, Move excluded_move) {
    current_ply_ = ply;
    seldepth_ = std::max(seldepth_, ply);
    if (should_stop()) { aborted_ = true; return 0; }
    bool repeated_in_history = false;
    const auto terminal = position.search_terminal_status(ply, repeated_in_history);
    if (terminal.is_terminal()) {
        if (terminal.reason == TerminalReason::Repetition ||
            terminal.reason == TerminalReason::PerpetualCheck) {
            repetition_hit_ = true;
        }
        return terminal_score(terminal, ply);
    }
    if (ply >= kMaxDepth) return evaluate_at(position, ply);
    if (depth <= 0) return quiescence(position, ply, alpha, beta);

    count_node();
    const bool in_check = position.side_to_move_in_check();
    const bool pv_node = beta - alpha > 1;
    const bool has_excluded = excluded_move.is_valid();
    // No continuation can win sooner than the next ply, or lose before this one.
    alpha = std::max(alpha, -kMateScore + ply);
    beta = std::min(beta, kMateScore - ply - 1);
    if (alpha >= beta) return alpha;
    const int original_alpha = alpha;
    const std::uint64_t key = search_tt_key(position, repeated_in_history);
    Move tt_move;
    TTEntry tt;
    bool tt_hit = false;
    int tt_score = 0;
    if (!has_excluded && active_tt().probe(key ^ tt_key_salt_, tt)) {
        tt_hit = true;
        tt_move = tt.best_move;
        tt_score = score_from_tt(tt.score, ply);
        if (!pv_node && tt.depth >= depth && (tt.bound == BoundType::Exact ||
            (tt.bound == BoundType::Lower && tt_score >= beta) ||
            (tt.bound == BoundType::Upper && tt_score <= alpha))) return tt_score;
    }
    // A different history may suggest an ordering move, never a score/bound.
    if (!has_excluded && !tt_move.is_valid() && options_.use_move_hints)
        tt_move = active_tt().probe_move(position.position_key() ^ tt_key_salt_);

    const bool tt_pv = pv_node || (tt_hit && tt.tt_pv);

    // Internal iterative reduction: reduce nodes without a strong TT move to build ordering faster.
    if (!has_excluded && !in_check && iteration_depth_ >= 5 &&
        ((!tt_move.is_valid() && depth >= (pv_node || cut_node ? 3 : 4)) ||
         (cut_node && depth >= 7 && tt_hit && tt.depth + 4 <= depth))) {
        --depth;
    } else if (!has_excluded && !tt_move.is_valid() && !in_check && depth >= 4) {
        --depth;
    }

    const int raw_static_eval = in_check
        ? kTtNoEval
        : ((tt_hit && tt.static_eval != kTtNoEval && !sample_state_ && ply > 0)
               ? tt.static_eval
               : evaluate_at(position, ply));
    const int corrected_eval = (in_check || sample_state_ || options_.limit_strength)
        ? raw_static_eval
        : std::clamp(raw_static_eval + eval_correction(position, ply),
                     -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
    static_evals_[ply] = corrected_eval;
    int eval = corrected_eval;
    if (!in_check && tt_hit && std::abs(tt_score) < kDecisiveThreshold &&
        (tt.bound == BoundType::Exact ||
         (tt.bound == BoundType::Lower && tt_score > eval) ||
         (tt.bound == BoundType::Upper && tt_score < eval))) {
        eval = tt_score;
    }
    int prev_eval = kTtNoEval;
    if (!in_check) {
        if (ply >= 2 && static_evals_[ply - 2] != kTtNoEval) prev_eval = static_evals_[ply - 2];
        else if (ply >= 4 && static_evals_[ply - 4] != kTtNoEval) prev_eval = static_evals_[ply - 4];
    }
    const bool improving = !in_check && prev_eval != kTtNoEval && corrected_eval > prev_eval;
    const bool worsening = !in_check && prev_eval != kTtNoEval && corrected_eval < prev_eval;

    // Reverse futility pruning at shallow/medium non-PV nodes (calibrated to Shogi's 600-cp scale).
    if (!has_excluded && options_.use_reverse_futility && !pv_node && !in_check && depth <= 8 &&
        std::abs(beta) < kDecisiveThreshold && std::abs(eval) < kDecisiveThreshold) {
        const int rfp_margin = nnue_model_
            ? (175 * depth - (improving ? 85 : 0) + (tt_pv ? 55 : 0))
            : (95 * depth + 60 - (improving ? 55 : 0));
        if (eval - rfp_margin >= beta) {
            return (eval + beta) / 2;
        }
    }

    // Fast bounded in-search 1/3-ply mate check at depth 1 when enemy king zone is under attack.
    if (!has_excluded && !in_check && ply > 0 && depth == 1 &&
        !options_.limit_strength && !sample_state_ &&
        (options_.node_limit == 0 || options_.node_limit > 512)) {
        Move m3_move;
        const int mply = mate_in_three(position, ply, &m3_move);
        if (aborted_) return 0;
        if (mply > 0) {
            seldepth_ = std::max(seldepth_, ply + mply);
            const int score = kMateScore - ply - mply;
            store_tt(key, depth, ply, score, -kInfinity, kInfinity, m3_move, raw_static_eval,
                     tt_pv && !options_.restrict_searchmoves);
            return score;
        }
    }

    // Razoring: when static eval is far below alpha at low depth, verify with qsearch.
    if (!has_excluded && options_.use_reverse_futility && !pv_node && !in_check && depth <= 3 &&
        std::abs(alpha) < kDecisiveThreshold && std::abs(eval) < kDecisiveThreshold &&
        eval + (nnue_model_ ? (360 + 280 * depth) : (200 + 160 * depth)) <= alpha) {
        const int qscore = quiescence(position, ply, alpha, alpha + 1);
        if (aborted_) return 0;
        if (qscore <= alpha) return qscore;
    }

    // Null move pruning with adaptive reduction and deep verification.
    bool mate_threat = false;
    if (!has_excluded && options_.use_null_move && allow_null && !pv_node && !in_check && depth >= 3 &&
        std::abs(beta) < kDecisiveThreshold && eval >= beta &&
        !(tt_hit && tt.depth >= std::max(1, depth - 4) && tt.bound == BoundType::Upper && tt_score < beta) &&
        has_non_pawn_material(position, position.side_to_move())) {
        current_path_[ply] = Move{};
        current_quiet_[ply] = false;
        SearchUndo undo;
        position.make_search_null_move(undo);
        if (nnue_model_) {
            if (nnue_model_->is_v3()) nnue_model_->mark_null(accumulators_[ply], accumulators_[ply + 1]);
            else nnue_model_->copy_accumulator(accumulators_[ply], accumulators_[ply + 1]);
        }
        const int reduction = kNullMoveBaseReduction + depth / 3 +
                              std::min(3, (eval - beta) / (nnue_model_ ? 360 : 180));
        int score = -negamax(position, depth - 1 - reduction, ply + 1, -beta, -beta + 1, false, !cut_node);
        position.unmake_search_null_move(undo);
        if (aborted_) return 0;
        if (score >= beta) {
            if (depth >= 14) score = negamax(position, depth - reduction, ply, beta - 1, beta, false, false);
            if (aborted_) return 0;
            if (score >= beta) return std::min(score, kDecisiveThreshold - 1);
        } else if (score <= -kDecisiveThreshold) {
            mate_threat = true;
        }
    }

    // ProbCut: if a winning tactical move already beats beta + margin at reduced depth, prune.
    if (!has_excluded && options_.use_reverse_futility && !pv_node && !in_check && depth >= 5 &&
        std::abs(beta) < kDecisiveThreshold) {
        const int probcut_beta = std::min(beta + (nnue_model_ ? 420 : 220), kDecisiveThreshold - 1);
        if (!(tt_hit && tt.depth >= depth - 3 && tt.bound != BoundType::Lower && tt_score < probcut_beta)) {
            const int see_threshold = std::max(0, probcut_beta - corrected_eval);
            auto& pc_moves = move_buffers_[ply];
            position.generate_quiescence_moves(pc_moves);
            auto& pc_scored = ordered_buffers_[ply];
            pc_scored.clear();
            const Color pc_mover = position.side_to_move();
            for (const Move& m : pc_moves) {
                const int cap = position.piece_at(m.to);
                const int max_gain = (cap != 0 ? (piece_value(piece_type(cap)) + piece_value(unpromote(piece_type(cap)))) : 0) +
                                     (m.promote ? (piece_value(promote(m.piece)) - piece_value(m.piece)) : 0);
                if (max_gain < see_threshold) continue;
                const int see = position.static_exchange_eval(m);
                if (see < see_threshold) continue;
                const int sc = (same_move(m, tt_move) ? 4000000 : 0) + 16 * max_gain + see +
                               capture_history_score(pc_mover, m, cap);
                pc_scored.push_back({m, sc, see, 0});
            }
            if (pc_scored.size() > 1) {
                std::sort(pc_scored.begin(), pc_scored.end(), [](const OrderedMove& a, const OrderedMove& b) {
                    return a.score > b.score;
                });
            }
            for (const auto& cand : pc_scored) {
                current_path_[ply] = cand.move;
                current_quiet_[ply] = false;
                SearchUndo undo;
                position.make_search_move(cand.move, undo);
                update_accumulator(position, cand.move, undo.move.captured, ply);
                int score = -quiescence(position, ply + 1, -probcut_beta, -probcut_beta + 1);
                if (!aborted_ && score >= probcut_beta) {
                    score = -negamax(position, depth - 4, ply + 1, -probcut_beta, -probcut_beta + 1, true, !cut_node);
                }
                position.unmake_search_move(cand.move, undo);
                if (aborted_) return 0;
                if (score >= probcut_beta) {
                    store_tt(key, depth - 3, ply, score, probcut_beta - 1, probcut_beta, cand.move);
                    return score;
                }
            }
        }
    }

    const Color mover = position.side_to_move();
    const std::uint64_t pkey = position.pawn_key();
    pawn_keys_[ply] = pkey;
    const Move countermove = countermove_for(mover, ply);
    const bool tt_capture = tt_move.is_valid() && (position.piece_at(tt_move.to) != 0 || tt_move.promote);
    Position::FastCheckInfo check_info;
    bool check_info_ready = false;
    MovePicker picker(*this, position, ply, tt_move, in_check, &check_info, &check_info_ready);
    auto& tried_quiets = tried_quiet_buffers_[ply];
    auto& tried_captures = tried_capture_buffers_[ply];
    tried_quiets.clear();
    tried_captures.clear();
    int best_score = -kInfinity;
    Move best_move;
    std::size_t index = 0;
    int quiet_count = 0;
    bool child_saw_repetition = false;
    const auto& lmr = lmr_table();

    while (const auto selected = picker.next()) {
        const Move move = selected->move;
        if (has_excluded && same_move(move, excluded_move)) continue;
        const int move_see = selected->see;
        const int captured = position.piece_at(move.to);
        const bool quiet_candidate = captured == 0 && !move.promote;
        const int history = selected->history;

        // Forward pruning of unpromising moves at non-PV nodes (true LMR-depth calibrated for Shogi).
        const bool is_special_quiet = quiet_candidate && ply < kMaxDepth &&
            (same_move(move, killer_moves_[ply][0]) ||
             same_move(move, killer_moves_[ply][1]) ||
             same_move(move, countermove));
        const int raw_lmr = (iteration_depth_ >= 5)
            ? lmr[std::min(depth, 63)][std::min<std::size_t>(index, 255)]
            : 0;
        int node_lmr_r = raw_lmr;
        int full_lmr_r = raw_lmr;
        if (iteration_depth_ >= 5 && quiet_candidate && !in_check) {
            if (tt_pv) node_lmr_r -= 1024;
            if (!improving) node_lmr_r += 768;
            if (worsening) node_lmr_r += 384;
            if (cut_node) node_lmr_r += (tt_pv ? 1024 : 1792) + (!tt_move.is_valid() ? 512 : 0);
            if (mate_threat) node_lmr_r -= 1024;
            if (tt_capture) node_lmr_r += 768;
            full_lmr_r = node_lmr_r;
            if (is_special_quiet) full_lmr_r -= 1024;
            if (move.drop && (move.piece == PieceType::Bishop || move.piece == PieceType::Rook)) full_lmr_r -= 512;
            full_lmr_r -= std::clamp(history >= 0 ? (history / 8) : (history / 4), -2560, 2560);
        }
        const int est_r = std::clamp(full_lmr_r / 1024, 0, std::max(0, depth - 2));
        const int lmr_depth = std::max(0, depth - 1 - est_r);
        const int mono_est_r = std::clamp(
            (node_lmr_r - 512 - (history > 0 ? 2560 : 0)) / 1024, 0, std::max(0, depth - 2));
        const int mono_lmr_depth = std::max(0, depth - 1 - mono_est_r);
        int cached_gives_check = -1;
        auto check_gives_check = [&]() -> bool {
            if (cached_gives_check < 0) {
                if (!check_info_ready) {
                    position.prepare_fast_check_info(check_info);
                    check_info_ready = true;
                }
                cached_gives_check = position.gives_check_fast(move, check_info) ? 1 : 0;
            }
            return cached_gives_check != 0;
        };

        if (!pv_node && !in_check && best_score > -kDecisiveThreshold && index > 0 && !same_move(move, tt_move)) {
            if (quiet_candidate) {
                const int lmp_limit = (iteration_depth_ < 5)
                    ? ((worsening ? 5 : 8) + depth * depth * (worsening ? 2 : 3))
                    : ((3 + depth * depth) / ((improving || mate_threat) ? 1 : 2));
                const bool lmp_prune = quiet_count >= lmp_limit;
                const bool futility_prune = !mate_threat && options_.use_reverse_futility &&
                    std::abs(alpha) < kDecisiveThreshold &&
                    ((iteration_depth_ < 5)
                         ? (depth <= 4 && eval + 140 + 130 * depth <= alpha)
                         : (lmr_depth <= 7 &&
                            eval + (nnue_model_ ? (220 + 180 * lmr_depth) : (150 + 125 * lmr_depth)) <= alpha));
                const bool mono_futility = iteration_depth_ >= 5 && !mate_threat &&
                    options_.use_reverse_futility && mono_lmr_depth <= 7 &&
                    std::abs(alpha) < kDecisiveThreshold && !is_special_quiet &&
                    eval + (nnue_model_ ? (220 + 180 * mono_lmr_depth) : (150 + 125 * mono_lmr_depth)) <= alpha;
                const bool history_prune = iteration_depth_ >= 5 && lmr_depth <= 5 && quiet_count >= 3 && history < -2000 * lmr_depth;
                if (lmp_prune || mono_futility) {
                    picker.skip_quiets();
                }
                if ((lmp_prune || futility_prune || history_prune) && !check_gives_check()) {
                    ++quiet_count;
                    continue;
                }
                if (lmr_depth <= 7 && !check_gives_check() &&
                    position.static_exchange_eval(move) <
                        (nnue_model_ ? (-55 * lmr_depth * lmr_depth - 60) : (-25 * lmr_depth * lmr_depth - 20))) {
                    ++quiet_count;
                    continue;
                }
            } else {
                if (!mate_threat && options_.use_reverse_futility && depth <= 5 && std::abs(alpha) < kDecisiveThreshold) {
                    const int cap_gain =
                        (captured != 0
                             ? (piece_value(piece_type(captured)) + piece_value(unpromote(piece_type(captured))))
                             : 0) +
                        (move.promote ? (piece_value(promote(move.piece)) - piece_value(move.piece)) : 0);
                    if (eval + cap_gain + (nnue_model_ ? (350 + 220 * depth) : (200 + 140 * depth)) <= alpha &&
                        !check_gives_check()) {
                        continue;
                    }
                }
                if (depth <= 7 && move_see < -(nnue_model_ ? 180 : 80) * depth && !check_gives_check()) {
                    continue;
                }
            }
        } else if (!pv_node && in_check && !mate_threat && best_score > -kDecisiveThreshold && index > 0 &&
                   !same_move(move, tt_move) && move.piece != PieceType::King && depth <= 5 &&
                   move_see < -(nnue_model_ ? 180 : 80) * depth && !check_gives_check()) {
            continue;
        }

        // Single-evasion and singular extensions.
        int extension = 0;
        if (picker.is_single_evasion() && !has_excluded && ply > 0 &&
            ply < 2 * iteration_depth_ && ply < kMaxDepth - 4) {
            extension = 1;
        } else if (!has_excluded && ply > 0 && depth >= (iteration_depth_ >= 6 ? 6 : 7) &&
            tt_hit && same_move(move, tt_move) &&
            tt.depth >= depth - 3 && tt.bound != BoundType::Upper &&
            std::abs(tt_score) < kDecisiveThreshold && ply < 2 * iteration_depth_ && ply < kMaxDepth - 4) {
            const int singular_beta = std::max(tt_score - (nnue_model_ ? 6 : 4) * depth, -kDecisiveThreshold + 1);
            const int singular_depth = (depth - 1) / 2;
            const int saved_static = static_evals_[ply];
            const int se_score = negamax(position, singular_depth, ply, singular_beta - 1, singular_beta,
                                         false, cut_node, tt_move);
            static_evals_[ply] = saved_static;
            picker.invalidate_evasions();
            bad_capture_buffers_[ply].clear();
            tried_quiets.clear();
            tried_captures.clear();
            if (aborted_) return 0;
            if (se_score < singular_beta) {
                extension = 1;
                if (!pv_node && depth >= 8 && se_score < singular_beta - (nnue_model_ ? 180 : 120) && ply < iteration_depth_) {
                    extension = 2;
                }
            } else if (singular_beta >= beta) {
                // Multi-cut: even without the TT move, a sibling beats beta.
                return singular_beta;
            } else if (tt_score >= beta) {
                // Negative extension: siblings already approach beta without the TT move.
                extension = -1;
            }
        }

        // Check SEE only for reducing losing checks; Stockfish/YaneuraOu rely on singular extensions
        // and LMR exemption rather than extending every check (which explodes Shogi checking trees).
        int check_see = move_see;
        const bool pre_gives_check = check_gives_check();
        if (depth >= 3 && pre_gives_check && quiet_candidate && !in_check && !pv_node && index >= 2) {
            check_see = position.static_exchange_eval(move);
        }

        current_path_[ply] = move;
        current_quiet_[ply] = quiet_candidate && !pre_gives_check;
        SearchUndo undo;
        position.make_search_move(move, undo);
        active_tt().prefetch(search_tt_key(position) ^ tt_key_salt_);
        update_accumulator(position, move, undo.move.captured, ply);
        const bool gives_check = pre_gives_check;
        const bool quiet = quiet_candidate && !gives_check;

        const int new_depth = depth - 1 + extension;
        int reduction = 0;
        if (iteration_depth_ >= 5 && depth >= 2 && index >= (pv_node ? 2U : 1U) && !same_move(move, tt_move)) {
            if (quiet && !in_check) {
                if (depth >= 3 || (iteration_depth_ >= 5 && !pv_node && index >= 2)) {
                    reduction = std::clamp(full_lmr_r / 1024, 0, std::max(0, new_depth - 1));
                }
            } else if (in_check && depth >= 3 && move.piece != PieceType::King && !gives_check) {
                if (move_see < 0) {
                    reduction = std::clamp(1 + depth / 3 + (index >= 4 ? 1 : 0), 1, std::max(1, new_depth - 1));
                } else if (!pv_node && quiet && index >= 3) {
                    const int r = lmr[std::min(depth, 63)][std::min<std::size_t>(index, 255)];
                    reduction = std::clamp(r / 1536, 0, std::max(0, new_depth - 1));
                }
            } else if (depth >= 3 && gives_check && !in_check && !pv_node && index >= 2 && check_see < 0) {
                reduction = std::clamp(1 + depth / 4, 0, std::max(0, new_depth - 1));
            } else if (depth >= 3 && !quiet_candidate && !gives_check && !in_check && !pv_node && index >= 2) {
                const int cap_h = capture_history_score(mover, move, captured);
                if (move_see < 0) {
                    int r = lmr[std::min(depth, 63)][std::min<std::size_t>(index, 255)] + 1024;
                    if (!improving) r += 512;
                    if (cut_node) r += 1024;
                    r -= std::clamp(cap_h / 8, -1024, 1024);
                    reduction = std::clamp(r / 1024, 1, std::max(1, new_depth - 1));
                } else if (index >= 3) {
                    int r = (lmr[std::min(depth, 63)][std::min<std::size_t>(index, 255)] - 512) / 2;
                    if (!improving) r += 512;
                    if (cut_node) r += 768;
                    if (tt_pv) r -= 512;
                    r -= std::clamp(cap_h / 6, -1024, 1024);
                    reduction = std::clamp(r / 1024, 0, std::max(0, new_depth - 1));
                }
            }
        }

        const bool prev_rep = repetition_hit_;
        repetition_hit_ = false;
        int score;
        if (index == 0) {
            score = -negamax(position, new_depth, ply + 1, -beta, -alpha, true, !pv_node && !cut_node);
        } else {
            score = -negamax(position, new_depth - reduction, ply + 1, -alpha - 1, -alpha, true, true);
            if (!aborted_ && reduction > 0 && score > alpha) {
                const bool do_deeper = iteration_depth_ >= 5 &&
                    score > best_score + (nnue_model_ ? 120 : 60) + 12 * new_depth;
                const bool do_shallower = iteration_depth_ >= 5 && score < best_score + new_depth;
                const int research_depth = std::max(
                    1, new_depth + (do_deeper ? 1 : 0) - (do_shallower ? 1 : 0));
                if (research_depth > new_depth - reduction) {
                    score = -negamax(position, research_depth, ply + 1, -alpha - 1, -alpha, true, !cut_node);
                }
            }
            if (!aborted_ && score > alpha && score < beta)
                score = -negamax(position, new_depth, ply + 1, -beta, -alpha, true, false);
        }
        if (repetition_hit_) child_saw_repetition = true;
        repetition_hit_ = prev_rep || child_saw_repetition;

        position.unmake_search_move(move, undo);
        if (aborted_) return 0;
        if (score > best_score) { best_score = score; best_move = move; }
        alpha = std::max(alpha, score);
        if (alpha >= beta) {
            const int bonus = std::min(2000, depth * depth * 24 + depth * 32);
            if (quiet) {
                record_killer(ply, move);
                record_countermove(mover, move, ply);
                record_history(mover, pkey, move, bonus, ply);
                for (const Move& failed : tried_quiets)
                    record_history(mover, pkey, failed, -bonus, ply);
                for (const auto& failed : tried_captures)
                    record_capture_history(mover, failed.first, failed.second, -bonus / 2);
            } else if (captured != 0) {
                record_capture_history(mover, move, captured, bonus);
                for (const auto& failed : tried_captures)
                    record_capture_history(mover, failed.first, failed.second, -bonus / 2);
            }
            break;
        }
        if (quiet) {
            tried_quiets.push_back(move);
            ++quiet_count;
        } else if (captured != 0) {
            tried_captures.emplace_back(move, captured);
        }
        ++index;
    }
    if (!best_move.is_valid()) return has_excluded ? alpha : (in_check ? -kMateScore + ply : 0);
    if (!has_excluded && best_score <= original_alpha && depth >= 3 && ply >= 1 &&
        current_path_[ply - 1].is_valid() && current_quiet_[ply - 1]) {
        const int fail_low_bonus = std::min(1000, depth * depth * 12 + depth * 16);
        record_history(opposite(mover), pawn_keys_[ply - 1], current_path_[ply - 1], fail_low_bonus, ply - 1);
    }
    const bool history_dependent_score = child_saw_repetition &&
        (best_score == 0 || (std::abs(best_score) >= kDecisiveThreshold && std::abs(best_score) < kMateThreshold));
    if (!has_excluded && !in_check && depth >= 1 && iteration_depth_ >= 5 && !options_.limit_strength &&
        !options_.restrict_searchmoves && !sample_state_ &&
        !history_dependent_score &&
        std::abs(best_score) < kDecisiveThreshold && std::abs(raw_static_eval) < kDecisiveThreshold) {
        const bool best_is_quiet = position.piece_at(best_move.to) == 0 && !best_move.promote;
        const bool update_ok =
            (best_score > original_alpha && best_score < beta) ||
            (best_score >= beta && best_score > corrected_eval && best_is_quiet) ||
            (best_score <= original_alpha && best_score < corrected_eval);
        if (update_ok) {
            update_correction(position, ply, depth, best_score - raw_static_eval);
        }
    }
    const Move tt_store_move = (best_score > original_alpha) ? best_move : Move{};
    if (!has_excluded && !history_dependent_score) {
        store_tt(key, depth, ply, best_score, original_alpha, beta, tt_store_move, raw_static_eval,
                 tt_pv && !options_.restrict_searchmoves);
    }
    if (!has_excluded && options_.use_move_hints && tt_store_move.is_valid())
        active_tt().store_move(position.position_key() ^ tt_key_salt_, tt_store_move, depth, tt_generation_);
    return best_score;
}

bool Search::mate_in_one(Position& position, Move* mating_move, std::vector<Move>* checks_buffer) {
    std::vector<Move> local_checks;
    auto& checks = checks_buffer ? *checks_buffer : local_checks;
    position.generate_checking_moves(checks);
    if (checks.empty()) return false;

    const Color attacker = position.side_to_move();
    const Color defender = opposite(attacker);
    const int ek = position.find_king(defender);
    Bitboard ek_adj;
    Bitboard ek_ring;
    Bitboard unattacked_escapes;
    Bitboard occ_without_ek = position.occupied();
    bool have_escape_filter = false;
    if (ek >= 0) {
        occ_without_ek.reset(ek);
        ek_adj = position.step_attacks_from(ek, PieceType::King, defender);
        ek_ring = ek_adj & ~position.color_bb(defender);
        Bitboard rem = ek_ring;
        while (rem.any()) {
            const int sq = rem.pop_lsb();
            if (position.attackers_to(sq, attacker, occ_without_ek).none()) {
                unattacked_escapes.set(sq);
            }
        }
        have_escape_filter = true;
    }

    for (const Move& move : checks) {
        if (should_stop()) {
            aborted_ = true;
            return false;
        }
        // Sound O(1) bitboard prefilter: if enemy king has a guaranteed safe escape square
        // or can capture an undefended adjacent checking piece, this move cannot be mate-in-1.
        if (have_escape_filter) {
            if (move.drop) {
                if (ek_ring.test(move.to) &&
                    position.attackers_to(move.to, attacker, occ_without_ek).none()) {
                    continue;  // Enemy king can immediately capture the undefended dropped piece.
                }
                if (unattacked_escapes.any()) {
                    Bitboard occ_after = occ_without_ek;
                    occ_after.set(move.to);
                    Bitboard remaining_escapes = unattacked_escapes;
                    remaining_escapes.reset(move.to);
                    const Bitboard drop_att = position.attacks_from(move.to, move.piece, attacker, occ_after);
                    if ((remaining_escapes & ~drop_att).any()) {
                        continue;  // Enemy king still has a guaranteed safe escape square.
                    }
                }
            } else {
                Bitboard occ_after = occ_without_ek;
                occ_after.reset(move.from);
                occ_after.set(move.to);
                const PieceType landed = move.promote ? promote(move.piece) : move.piece;
                if (ek_adj.test(move.to)) {
                    Bitboard defenders = position.attackers_to(move.to, attacker, occ_after);
                    defenders.reset(move.from);
                    if (defenders.none()) {
                        continue;  // Enemy king can immediately capture the undefended adjacent checker.
                    }
                }
                Bitboard rem = unattacked_escapes;
                rem.reset(move.to);
                if (rem.any()) {
                    const Bitboard move_att = position.attacks_from(move.to, landed, attacker, occ_after);
                    rem &= ~move_att;
                    bool has_safe_escape = false;
                    while (rem.any()) {
                        const int sq = rem.pop_lsb();
                        Bitboard att = position.attackers_to(sq, attacker, occ_after);
                        att.reset(move.from);
                        if (att.none()) {
                            has_safe_escape = true;
                            break;
                        }
                    }
                    if (has_safe_escape) continue;
                }
            }
        }
        count_node();
        MoveUndo fast_undo;
        position.make_move(move, fast_undo);
        const bool no_reply = !position.has_legal_move();
        position.unmake_move(move, fast_undo);
        if (!no_reply) continue;
        // A rules win/draw/loss (e.g. perpetual check) is not a checkmate, even with no evasions.
        SearchUndo undo;
        position.make_search_move(move, undo);
        const bool terminal = position.terminal_status().is_terminal();
        position.unmake_search_move(move, undo);
        if (!terminal) {
            if (mating_move) *mating_move = move;
            return true;
        }
    }
    return false;
}

int Search::mate_in_three(Position& position, int ply, Move* mating_move) {
    const int move_limit = position.rules().max_moves_to_draw;
    if (move_limit > 0 && position.ply_count() + 3 >= move_limit) return 0;
    const Color attacker = position.side_to_move();
    const Color defender = opposite(attacker);
    const int ek = position.find_king(defender);
    if (ek < 0) return 0;

    Bitboard occ_without_ek = position.occupied();
    occ_without_ek.reset(ek);
    const Bitboard ek_adj = position.step_attacks_from(ek, PieceType::King, defender);
    const Bitboard ek_ring = ek_adj & ~position.color_bb(defender);
    int safe_escapes = 0;
    int attacked_ring = 0;
    Bitboard rem = ek_adj;
    while (rem.any()) {
        const int sq = rem.pop_lsb();
        if (position.attackers_to(sq, attacker, occ_without_ek).any()) {
            ++attacked_ring;
        } else if (ek_ring.test(sq)) {
            if (++safe_escapes > 2) return 0;
        }
    }
    if (attacked_ring == 0) return 0;

    position.generate_checking_moves(mate3_checks_);
    if (mate3_checks_.empty() || mate3_checks_.size() > 10) return 0;

    for (const Move& move : mate3_checks_) {
        if (should_stop()) {
            aborted_ = true;
            return 0;
        }
        count_node();
        MoveUndo undo;
        position.make_move(move, undo);
        position.generate_quiescence_moves(mate3_evasions_);
        if (mate3_evasions_.empty()) {
            position.unmake_move(move, undo);
            SearchUndo su;
            position.make_search_move(move, su);
            bool dummy = false;
            const bool term = position.search_terminal_status(ply + 1, dummy).is_terminal();
            position.unmake_search_move(move, su);
            if (!term) {
                if (mating_move) *mating_move = move;
                return 1;
            }
            continue;
        }
        if (mate3_evasions_.size() <= 3) {
            bool all_mated = true;
            for (const Move& ev : mate3_evasions_) {
                if (should_stop()) {
                    aborted_ = true;
                    all_mated = false;
                    break;
                }
                MoveUndo eu;
                position.make_move(ev, eu);
                const bool m1 = mate_in_one(position, nullptr, &mate3_reply_checks_);
                position.unmake_move(ev, eu);
                if (!m1 || aborted_) {
                    all_mated = false;
                    break;
                }
            }
            position.unmake_move(move, undo);
            if (aborted_) return 0;
            if (all_mated) {
                SearchUndo su;
                position.make_search_move(move, su);
                bool dummy = false;
                bool sound = !position.search_terminal_status(ply + 1, dummy).is_terminal();
                if (sound) {
                    for (const Move& ev : mate3_evasions_) {
                        SearchUndo esu;
                        position.make_search_move(ev, esu);
                        if (position.search_terminal_status(ply + 2, dummy).is_terminal()) {
                            sound = false;
                        }
                        position.unmake_search_move(ev, esu);
                        if (!sound) break;
                    }
                }
                position.unmake_search_move(move, su);
                if (sound) {
                    if (mating_move) *mating_move = move;
                    return 3;
                }
            }
            continue;
        }
        position.unmake_move(move, undo);
    }
    return 0;
}

int Search::quiescence(Position& position, int ply, int alpha, int beta, int qply) {
    if (qsearch_trace_) qsearch_trace_->pv[ply].clear();
    current_ply_ = ply;
    seldepth_ = std::max(seldepth_, ply);
    if (should_stop()) { aborted_ = true; return 0; }
    count_node();
    bool repeated_in_history = false;
    const auto terminal = qsearch_trace_ ? position.terminal_status()
                                         : position.search_terminal_status(ply, repeated_in_history);
    if (terminal.is_terminal()) return terminal_score(terminal, ply);
    if (ply >= kMaxDepth) {
        if (qsearch_trace_) qsearch_trace_->horizon_reached = true;
        return evaluate_at(position, ply);
    }
    const bool in_check = position.side_to_move_in_check();
    const bool pv_node = beta - alpha > 1;
    const int tt_depth = (in_check || qply == 0) ? 0 : -1;
    const auto key = search_tt_key(position, repeated_in_history);
    const int original_alpha = alpha;
    TTEntry tt;
    Move tt_move;
    bool tt_hit = false;
    int tt_score = 0;
    if (!qsearch_trace_ && active_tt().probe(key ^ tt_key_salt_, tt)) {
        tt_hit = true;
        tt_move = tt.best_move;
        tt_score = score_from_tt(tt.score, ply);
        if (!pv_node && tt.depth >= tt_depth &&
            (tt.bound == BoundType::Exact || (tt.bound == BoundType::Lower && tt_score >= beta) ||
             (tt.bound == BoundType::Upper && tt_score <= alpha))) return tt_score;
    }
    const int raw_qeval = in_check
        ? kTtNoEval
        : ((tt_hit && tt.static_eval != kTtNoEval && !qsearch_trace_ && !sample_state_ && ply > 0)
               ? tt.static_eval
               : evaluate_at(position, ply));
    const int static_eval = (in_check || qsearch_trace_ || sample_state_ || options_.limit_strength)
        ? raw_qeval
        : std::clamp(raw_qeval + eval_correction(position, ply),
                     -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
    int stand_pat = static_eval;
    if (!in_check && !qsearch_trace_ && !sample_state_ && tt_hit && std::abs(tt_score) < kDecisiveThreshold) {
        if ((tt.bound == BoundType::Exact && tt.depth >= tt_depth) ||
            (tt.bound == BoundType::Lower && tt_score > stand_pat) ||
            (tt.bound == BoundType::Upper && tt.depth >= tt_depth && tt_score < stand_pat)) {
            stand_pat = tt_score;
        }
    }
    bool checks_generated = false;
    auto& checks = check_buffers_[ply];
    if (qply == 0 && (qsearch_trace_ || in_check || stand_pat < beta || beta >= kDecisiveThreshold)) {
        checks_generated = true;
        Move mate;
        if (mate_in_one(position, &mate, &checks)) {
            const int score = kMateScore - ply - 1;
            if (qsearch_trace_) qsearch_trace_->pv[ply] = {mate};
            else store_tt(key, 0, ply, score, -kInfinity, kInfinity, mate);
            return score;
        }
        if (aborted_) return 0;
    }
    if (qply >= (qsearch_trace_ ? qsearch_trace_->max_qply : kMaxQuiescencePly)) {
        if (qsearch_trace_) qsearch_trace_->horizon_reached = true;
        if (!in_check) return stand_pat;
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
        if (stand_pat >= beta) return stand_pat;
        alpha = std::max(alpha, stand_pat);
    }
    auto& moves = move_buffers_[ply];
    position.generate_quiescence_moves(moves);
    if (!in_check && qply == 0 && (qsearch_trace_ || !options_.use_qsearch_pruning)) {
        // Quiet checks are kept for diagnostic traces and unpruned qsearch; normal search relies on
        // mate_in_one() at qply == 0 and captures/promotions to avoid Shogi drop-check qsearch blowup.
        if (!checks_generated) position.generate_checking_moves(checks);
        for (const Move& check : checks) {
            if (position.piece_at(check.to) == 0 && !check.promote &&
                (!options_.use_qsearch_pruning || position.static_exchange_eval(check) >= 0)) moves.push_back(check);
        }
    }
    if (moves.empty()) return in_check ? -kMateScore + ply : alpha;
    auto& qmoves = fill_quiescence_moves(position, moves, ply, tt_move, in_check);
    Position::FastCheckInfo qcheck_info;
    bool qcheck_info_ready = false;
    Move best_move;
    int tried_evasions = 0;
    for (std::size_t qi = 0; qi < qmoves.size(); ++qi) {
        std::size_t best_qi = qi;
        int best_qscore = qmoves[qi].score;
        for (std::size_t j = qi + 1; j < qmoves.size(); ++j) {
            if (qmoves[j].score > best_qscore) {
                best_qscore = qmoves[j].score;
                best_qi = j;
            }
        }
        if (best_qi != qi) std::swap(qmoves[qi], qmoves[best_qi]);
        const auto candidate = qmoves[qi];
        const Move move = candidate.move;
        const int captured = position.piece_at(move.to);
        if (!qcheck_info_ready) {
            position.prepare_fast_check_info(qcheck_info);
            qcheck_info_ready = true;
        }
        const bool check = position.gives_check_fast(move, qcheck_info);
        if (options_.use_qsearch_pruning && !in_check && (captured != 0 || move.promote)) {
            if (!check) {
                const int gain = (captured != 0
                                      ? piece_value(piece_type(captured)) + piece_value(unpromote(piece_type(captured)))
                                      : 0) +
                                 (move.promote ? piece_value(promote(move.piece)) - piece_value(move.piece) : 0);
                if (static_eval + gain + (nnue_model_ ? 350 : 200) < alpha &&
                    std::abs(alpha) < kDecisiveThreshold) continue;
                if (position.static_exchange_eval(move) < 0) continue;
            } else if (!qsearch_trace_ && qply >= 2 && position.static_exchange_eval(move) < 0) {
                continue;
            }
        }
        if (options_.use_qsearch_pruning && !qsearch_trace_ && in_check && qply >= 1 &&
            tried_evasions > 0 && alpha > -kDecisiveThreshold && move.piece != PieceType::King && !check) {
            if (candidate.see < -100) continue;
        }
        ++tried_evasions;
        current_path_[ply] = move;
        current_quiet_[ply] = false;
        SearchUndo undo;
        position.make_search_move(move, undo);
        active_tt().prefetch(search_tt_key(position) ^ tt_key_salt_);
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
    if (!qsearch_trace_) store_tt(key, tt_depth, ply, alpha, original_alpha, beta, best_move, raw_qeval,
                                  pv_node && !options_.restrict_searchmoves);
    return alpha;
}

int Search::evaluate(const Position& position) const {
    // 静的評価が詰み・入玉などの確定スコアの値域に入らないようにする。
    return std::clamp(evaluate_position(position), -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
}

int Search::evaluate_at(const Position& position, int ply) const {
    if (nnue_model_) {
        if (nnue_model_->is_v3()) {
            nnue_model_->ensure_v3(position, accumulators_.data(), ply, finny_cache_.get());
        }
        return std::clamp(nnue_model_->evaluate(position, accumulators_[ply]),
                          -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
    }
    if (!eval_cache_.empty()) {
        const std::uint64_t key = position.position_key();
        auto& entry = eval_cache_[key & (kEvalCacheSize - 1)];
        if (entry.generation == eval_cache_gen_ && entry.key == key) {
            return entry.score;
        }
        const int score = std::clamp(
            evaluate_handcrafted_position(position, eval_weights_, default_eval_weights_),
            -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
        entry.key = key;
        entry.score = score;
        entry.generation = eval_cache_gen_;
        return score;
    }
    return std::clamp(evaluate_handcrafted_position(position, eval_weights_, default_eval_weights_),
                      -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
}

void Search::update_accumulator(const Position& child, const Move& move, int captured, int ply) {
    if (nnue_model_) {
        if (nnue_model_->is_v3()) nnue_model_->mark_dirty(child, move, captured, accumulators_[ply + 1]);
        else nnue_model_->update(child, move, captured, accumulators_[ply], accumulators_[ply + 1]);
    }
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
    if ((stop_ != nullptr && stop_->load(std::memory_order_relaxed)) ||
        (local_stop_ != nullptr && local_stop_->load(std::memory_order_relaxed))) {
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
        const Color mover = position.side_to_move();
        score += history_score(mover, position.pawn_key(), move) + continuation_score(mover, move, ply);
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
        OrderedMove ordered{move, 0, 0, 0};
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
    return position.has_non_pawn_material(color);
}

bool Search::find_forced_mate(const Position& position, int max_ply, std::vector<Move>& pv) {
    pv.clear();
    const int normalized_ply = std::max(1, max_ply | 1);
    Position work = position;
    return mate_search_attack(work, normalized_ply, &pv);
}

bool Search::find_forced_mate_parallel(const Position& position, int max_ply,
                                       std::vector<Move>& pv, std::size_t worker_count) {
    pv.clear();
    if (should_stop()) return false;
    const auto moves = score_moves(position, position.generate_checking_moves(), 0, Move{});
    if (moves.size() < 2) return find_forced_mate(position, max_ply, pv);
    count_node();
    std::vector<std::vector<Move>> lines(moves.size());
    std::atomic_size_t cutoff{moves.size()};
    team_->run(moves.size(), [&](std::size_t index, std::size_t worker_index) {
        if (index > cutoff.load(std::memory_order_relaxed)) return;
        Search& worker = *workers_[worker_index];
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
    for (std::size_t i = 0; i < worker_count; ++i) {
        Search& worker = *workers_[i];
        worker.flush_nodes();
        worker.mate_cutoff_ = nullptr;
        worker.aborted_ = false;
        nodes_ += worker.nodes_;
        worker.nodes_ = 0;
        worker.next_time_check_ = 0;
    }
    const std::size_t selected = cutoff.load(std::memory_order_relaxed);
    if (selected == moves.size() || should_stop()) return false;
    pv = std::move(lines[selected]);
    return true;
}

void Search::run_smp_helper(const Position& root,
                            const std::vector<Move>& legal_moves,
                            Move initial_best,
                            int max_depth) {
    static constexpr std::array<int, 20> kSkipSize = {
        1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
    static constexpr std::array<int, 20> kSkipPhase = {
        0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};
    const std::size_t skip_idx = (worker_index_ > 0 ? worker_index_ - 1 : 0) % kSkipSize.size();
    const int skip_size = kSkipSize[skip_idx];
    const int skip_phase = kSkipPhase[skip_idx];

    Move previous_best = initial_best;
    int last_score = 0;
    int completed = 0;
    smp_completed_depth_ = 0;
    smp_best_move_ = Move{};
    smp_best_score_ = -kInfinity;
    std::vector<std::uint64_t> prev_root_nodes(legal_moves.size(), 0);

    for (int depth = 1; depth <= max_depth; ++depth) {
        if (should_stop()) break;
        if (depth > 1 && depth < max_depth) {
            const int completed_here = (smp_depth_counts_ && depth <= kMaxDepth)
                ? (*smp_depth_counts_)[static_cast<std::size_t>(depth)].load(std::memory_order_relaxed)
                : 0;
            const int skip_quorum = std::max(1, static_cast<int>((smp_worker_count_ + 1) / 2));
            if (completed_here >= skip_quorum ||
                (depth > 2 && ((depth + skip_phase) / skip_size) % 2 != 0)) {
                continue;
            }
        }
        iteration_depth_ = depth;

        Move tt_move;
        TTEntry tt_entry;
        if (active_tt().probe(search_tt_key(root) ^ tt_key_salt_, tt_entry)) {
            tt_move = tt_entry.best_move;
        }

        std::vector<RootMove> root_moves;
        root_moves.reserve(legal_moves.size());
        for (std::size_t i = 0; i < legal_moves.size(); ++i) {
            const Move& move = legal_moves[i];
            int score = move_order_score(root, move, 0, tt_move);
            if (same_move(move, previous_best)) {
                score += 2000000;
            } else if (prev_root_nodes[i] > 0) {
                score += static_cast<int>(std::min<std::uint64_t>(prev_root_nodes[i], 1000000ULL));
            }
            if (!same_move(move, previous_best) && !same_move(move, tt_move)) {
                const unsigned h = static_cast<unsigned>(
                    (move.from * 131 + move.to * 17 + static_cast<int>(move.piece) * 7) ^
                    static_cast<int>(worker_index_ * 0x9e3779b9U));
                score += static_cast<int>(h & 1023U) - 512;
            }
            RootMove rm;
            rm.move = move;
            rm.order_score = score;
            root_moves.push_back(rm);
        }
        std::sort(root_moves.begin(), root_moves.end(), [](const RootMove& a, const RootMove& b) {
            return a.order_score > b.order_score;
        });

        int window_alpha = -kInfinity;
        int window_beta = kInfinity;
        int aspiration_delta = std::max(options_.aspiration_window_cp, 1);
        if (completed > 0 && depth >= options_.aspiration_min_depth &&
            options_.aspiration_window_cp > 0 && std::abs(last_score) < kDecisiveThreshold) {
            const int base_width = (nnue_model_ && options_.aspiration_window_cp == 30)
                ? 45 : options_.aspiration_window_cp;
            const int width = std::min(
                base_width + static_cast<int>((worker_index_ % 3) * 15), kInfinity);
            window_alpha = std::max(-kInfinity, last_score - width);
            window_beta = std::min(kInfinity, last_score + width);
            aspiration_delta = std::max(width * 2, 45);
        }

        Move best_move = previous_best;
        int best_score = -kInfinity;
        bool found_move = false;
        for (;;) {
            found_move = false;
            best_score = -kInfinity;
            int alpha = window_alpha;
            const int beta = window_beta;
            for (std::size_t move_index = 0; move_index < root_moves.size(); ++move_index) {
                if (should_stop()) {
                    aborted_ = true;
                    break;
                }
                begin_root_move(root, root_moves[move_index].move, move_index);
                const std::uint64_t before = nodes_;
                const Move& rm = root_moves[move_index].move;
                int score = 0;
                if (move_index == 0) {
                    score = search_root_move(root, rm, depth, alpha, beta);
                } else {
                    int root_r = 0;
                    if (depth >= 5 && move_index >= 2 && !options_.limit_strength &&
                        !root.side_to_move_in_check() &&
                        root.piece_at(rm.to) == 0 && !rm.promote && !root.gives_check(rm)) {
                        const int r = lmr_table()[std::min(depth, 63)]
                                                 [std::min<std::size_t>(move_index, 255)] - 1024;
                        root_r = std::clamp(r / 1024, 0, std::max(0, depth - 2));
                    }
                    score = search_root_move(root, rm, depth - root_r, alpha, alpha + 1);
                    if (!aborted_ && root_r > 0 && score > alpha) {
                        score = search_root_move(root, rm, depth, alpha, alpha + 1);
                    }
                    if (!aborted_ && score > alpha && score < beta) {
                        score = search_root_move(root, rm, depth, alpha, beta);
                    }
                }
                root_moves[move_index].nodes += nodes_ - before;
                if (aborted_) break;
                publish_line(true);
                if (!found_move || score > best_score) {
                    found_move = true;
                    best_score = score;
                    best_move = root_moves[move_index].move;
                }
                alpha = std::max(alpha, best_score);
                if (alpha >= beta) break;
            }
            if (aborted_ || !found_move) break;
            if (best_score <= window_alpha) {
                if (window_beta - window_alpha >= 20) {
                    window_beta = (window_alpha + window_beta) / 2;
                }
                window_alpha = (aspiration_delta >= 900 || best_score <= -kDecisiveThreshold)
                    ? -kInfinity : std::max(-kInfinity, best_score - aspiration_delta);
                aspiration_delta = std::min(
                    kInfinity, aspiration_delta * 2 + (std::abs(best_score) >= 1000 ? 120 : 0));
                continue;
            }
            if (best_score >= window_beta) {
                window_beta = (aspiration_delta >= 900 || best_score >= kDecisiveThreshold)
                    ? kInfinity : std::min(kInfinity, best_score + aspiration_delta);
                aspiration_delta = std::min(
                    kInfinity, aspiration_delta * 2 + (std::abs(best_score) >= 1000 ? 120 : 0));
                continue;
            }
            break;
        }
        if (aborted_ || !found_move) break;
        previous_best = best_move;
        last_score = best_score;
        completed = depth;
        smp_completed_depth_ = depth;
        smp_best_move_ = best_move;
        smp_best_score_ = best_score;
        if (smp_depth_counts_ && depth >= 0 && depth <= kMaxDepth) {
            (*smp_depth_counts_)[static_cast<std::size_t>(depth)].fetch_add(1, std::memory_order_relaxed);
        }
        for (const auto& rm : root_moves) {
            for (std::size_t i = 0; i < legal_moves.size(); ++i) {
                if (same_move(legal_moves[i], rm.move)) {
                    prev_root_nodes[i] = rm.nodes;
                    break;
                }
            }
        }
        if (!options_.restrict_searchmoves) {
            store_tt(search_tt_key(root), depth, 0, best_score, -kInfinity, kInfinity, best_move,
                     static_evals_[0], true);
            if (options_.use_move_hints) {
                active_tt().store_move(root.position_key() ^ tt_key_salt_, best_move, depth, tt_generation_);
            }
        }
    }
    publish_line(true);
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

void Search::record_countermove(Color color, const Move& move, int ply) {
    if (ply <= 0 || !current_path_[ply - 1].is_valid()) return;
    const auto& prev = current_path_[ply - 1];
    countermoves_[static_cast<int>(color)][static_cast<int>(prev.piece)][prev.to] = move;
}

Move Search::countermove_for(Color color, int ply) const {
    if (ply <= 0 || !current_path_[ply - 1].is_valid()) return Move{};
    const auto& prev = current_path_[ply - 1];
    return countermoves_[static_cast<int>(color)][static_cast<int>(prev.piece)][prev.to];
}

std::size_t Search::continuation_bucket(Color color, int ply, int back) const {
    const auto& previous = current_path_[ply - back];
    const auto a = static_cast<unsigned>(previous.to * 64 + static_cast<int>(previous.piece) * 4 +
                                         (previous.drop ? 2 : 0) + static_cast<int>(color));
    return static_cast<std::size_t>((a * 0x9e3779b9U) >> 26) & (kContBuckets - 1);
}

std::size_t Search::continuation_index(Color color, const Move& move, int ply, int back) const {
    return continuation_bucket(color, ply, back) * kContRowStride +
           static_cast<std::size_t>(move.piece) * kSquareCount +
           static_cast<std::size_t>(move.to);
}

int Search::continuation_score(Color color, const Move& move, int ply) const {
    int total = 0;
    const std::size_t col = static_cast<std::size_t>(move.piece) * kSquareCount +
                            static_cast<std::size_t>(move.to);
    if (!continuation_.empty()) {
        if (ply >= 1 && current_path_[ply - 1].is_valid()) {
            total += continuation_[continuation_bucket(color, ply, 1) * kContRowStride + col];
        }
        if (ply >= 2 && current_path_[ply - 2].is_valid()) {
            total += followup_[continuation_bucket(color, ply, 2) * kContRowStride + col];
        }
        if (ply >= 4 && current_path_[ply - 4].is_valid()) {
            total += followup4_[continuation_bucket(color, ply, 4) * kContRowStride + col] / 2;
        }
    }
    if (ply < 4) {
        total += low_ply_history_[static_cast<int>(color)][ply][from_bucket(move)][move.to] * 2;
    }
    return total;
}

std::size_t Search::cont_corr_index(int ply) const {
    const auto& p1 = current_path_[ply - 1];
    const auto& p2 = current_path_[ply - 2];
    const auto a = static_cast<unsigned>(p1.to * 32 + static_cast<int>(p1.piece) * 2 + p1.drop);
    const auto b = static_cast<unsigned>(p2.to * 32 + static_cast<int>(p2.piece) * 2 + p2.drop);
    return ((a * 0x9e3779b9U) ^ (b * 0x85ebca6bU)) & (kCorrSize - 1);
}

int Search::eval_correction(const Position& position, int ply) const {
    const int stm = static_cast<int>(position.side_to_move());
    int corr = pawn_corr_[stm][position.pawn_key() & (kCorrSize - 1)] * 6 +
               non_pawn_corr_[stm][0][position.non_pawn_key(Color::Black) & (kCorrSize - 1)] * 5 +
               non_pawn_corr_[stm][1][position.non_pawn_key(Color::White) & (kCorrSize - 1)] * 5;
    const int bk = position.find_king(Color::Black);
    const int wk = position.find_king(Color::White);
    if (bk >= 0 && wk >= 0) {
        corr += king_corr_[stm][static_cast<std::size_t>(bk * kSquareCount + wk)] * 6;
    }
    if (ply >= 2 && current_path_[ply - 1].is_valid() && current_path_[ply - 2].is_valid()) {
        corr += cont_corr_[stm][cont_corr_index(ply)] * 4;
    }
    const int max_corr = nnue_model_ ? 512 : 384;
    return std::clamp(corr / 256, -max_corr, max_corr);
}

void Search::update_correction(const Position& position, int ply, int depth, int diff) {
    const int stm = static_cast<int>(position.side_to_move());
    const int max_diff = nnue_model_ ? 512 : 384;
    const int clamped_diff = std::clamp(diff, -max_diff, max_diff);
    const int target = clamped_diff * 16;
    const int max_entry = max_diff * 16;
    const int weight = std::min(depth + 1, 16);
    auto update_entry = [&](std::int16_t& entry) {
        const int next = (entry * (256 - weight) + target * weight) / 256;
        entry = static_cast<std::int16_t>(std::clamp(next, -max_entry, max_entry));
    };
    update_entry(pawn_corr_[stm][position.pawn_key() & (kCorrSize - 1)]);
    update_entry(non_pawn_corr_[stm][0][position.non_pawn_key(Color::Black) & (kCorrSize - 1)]);
    update_entry(non_pawn_corr_[stm][1][position.non_pawn_key(Color::White) & (kCorrSize - 1)]);
    const int bk = position.find_king(Color::Black);
    const int wk = position.find_king(Color::White);
    if (bk >= 0 && wk >= 0) {
        update_entry(king_corr_[stm][static_cast<std::size_t>(bk * kSquareCount + wk)]);
    }
    if (ply >= 2 && current_path_[ply - 1].is_valid() && current_path_[ply - 2].is_valid()) {
        update_entry(cont_corr_[stm][cont_corr_index(ply)]);
    }
}

void Search::record_history(Color color, std::uint64_t pawn_key, const Move& move, int bonus, int ply) {
    const auto update = [bonus](int value) { return value + bonus - value * std::abs(bonus) / 16384; };
    const int fb = from_bucket(move);
    const int c = static_cast<int>(color);
    const int pt = static_cast<int>(move.piece);
    int& value = history_[c][fb][move.to];
    value = update(value);
    auto& p2 = piece_to_history_[c][pt][move.to];
    p2 = static_cast<std::int16_t>(update(p2));
    if (!pawn_history_.empty()) {
        const std::size_t pb = static_cast<std::size_t>(pawn_key & (kPawnHistBuckets - 1));
        auto& ph = pawn_history_[((pb * 2 + static_cast<std::size_t>(c)) * 15 +
                                  static_cast<std::size_t>(pt)) * kSquareCount +
                                 static_cast<std::size_t>(move.to)];
        ph = static_cast<std::int16_t>(update(ph));
    }
    if (ply < 4) {
        auto& lp = low_ply_history_[c][ply][fb][move.to];
        lp = static_cast<std::int16_t>(update(lp));
    }
    if (!continuation_.empty()) {
        const std::size_t col = static_cast<std::size_t>(pt) * kSquareCount +
                                static_cast<std::size_t>(move.to);
        if (ply >= 1 && current_path_[ply - 1].is_valid()) {
            auto& continuation = continuation_[continuation_bucket(color, ply, 1) * kContRowStride + col];
            continuation = static_cast<std::int16_t>(update(continuation));
        }
        if (ply >= 2 && current_path_[ply - 2].is_valid()) {
            auto& followup = followup_[continuation_bucket(color, ply, 2) * kContRowStride + col];
            followup = static_cast<std::int16_t>(update(followup));
        }
        if (ply >= 4 && current_path_[ply - 4].is_valid()) {
            auto& followup4 = followup4_[continuation_bucket(color, ply, 4) * kContRowStride + col];
            followup4 = static_cast<std::int16_t>(update(followup4));
        }
    }
}

void Search::record_capture_history(Color color, const Move& move, int captured, int bonus) {
    if (captured == 0) return;
    const auto update = [bonus](int value) { return value + bonus - value * std::abs(bonus) / 16384; };
    auto& entry = capture_history_[static_cast<int>(color)][static_cast<int>(move.piece)][move.to][static_cast<int>(piece_type(captured))];
    entry = static_cast<std::int16_t>(update(entry));
}

int Search::capture_history_score(Color color, const Move& move, int captured) const {
    if (captured == 0) return 0;
    return capture_history_[static_cast<int>(color)][static_cast<int>(move.piece)][move.to][static_cast<int>(piece_type(captured))];
}

int Search::history_score(Color color, std::uint64_t pawn_key, const Move& move) const {
    const int c = static_cast<int>(color);
    const int pt = static_cast<int>(move.piece);
    int total = history_[c][from_bucket(move)][move.to] +
                piece_to_history_[c][pt][move.to] / 2;
    if (!pawn_history_.empty()) {
        const std::size_t pb = static_cast<std::size_t>(pawn_key & (kPawnHistBuckets - 1));
        total += pawn_history_[((pb * 2 + static_cast<std::size_t>(c)) * 15 +
                                static_cast<std::size_t>(pt)) * kSquareCount +
                               static_cast<std::size_t>(move.to)] / 2;
    }
    return total;
}

std::vector<Search::OrderedMove>& Search::fill_scored_moves(const Position& position,
        const std::vector<Move>& moves, int ply, const Move& tt_move) {
    auto& buffer = ordered_buffers_[ply];
    buffer.clear();
    const Color mover = position.side_to_move();
    const int c = static_cast<int>(mover);
    const std::uint64_t pkey = position.pawn_key();
    const Move countermove = countermove_for(mover, ply);
    const bool in_check = position.side_to_move_in_check();
    const auto& hist_c = history_[c];
    const auto& p2_c = piece_to_history_[c];
    const std::int16_t* ph_row = !pawn_history_.empty()
        ? (pawn_history_.data() + ((static_cast<std::size_t>(pkey & (kPawnHistBuckets - 1)) * 2 +
                                    static_cast<std::size_t>(c)) * 15 * kSquareCount))
        : nullptr;
    const std::int16_t* c1_row = (!continuation_.empty() && ply >= 1 && current_path_[ply - 1].is_valid())
        ? (continuation_.data() + continuation_bucket(mover, ply, 1) * kContRowStride) : nullptr;
    const std::int16_t* c2_row = (!followup_.empty() && ply >= 2 && current_path_[ply - 2].is_valid())
        ? (followup_.data() + continuation_bucket(mover, ply, 2) * kContRowStride) : nullptr;
    const std::int16_t* c4_row = (!followup4_.empty() && ply >= 4 && current_path_[ply - 4].is_valid())
        ? (followup4_.data() + continuation_bucket(mover, ply, 4) * kContRowStride) : nullptr;
    const auto* lp_ply = (ply < 4) ? &low_ply_history_[c][ply] : nullptr;
    const Move k0 = ply < kMaxDepth ? killer_moves_[ply][0] : Move{};
    const Move k1 = ply < kMaxDepth ? killer_moves_[ply][1] : Move{};

    auto fast_quiet_hist = [&](const Move& move) -> int {
        const int fb = from_bucket(move);
        const int pt = static_cast<int>(move.piece);
        const std::size_t col = static_cast<std::size_t>(pt) * kSquareCount +
                                static_cast<std::size_t>(move.to);
        int h = hist_c[fb][move.to] + p2_c[pt][move.to] / 2;
        if (ph_row) h += ph_row[col] / 2;
        if (c1_row) h += c1_row[col];
        if (c2_row) h += c2_row[col];
        if (c4_row) h += c4_row[col] / 2;
        if (lp_ply) h += (*lp_ply)[fb][move.to] * 2;
        return h;
    };

    for (const Move& move : moves) {
        const int captured = position.piece_at(move.to);
        int score = 0;
        int see = 0;
        int hist = 0;
        if (same_move(move, tt_move)) {
            score = 4000000;
            if (captured != 0 || move.promote || (in_check && move.piece != PieceType::King)) {
                see = position.static_exchange_eval(move);
            }
        } else if (captured != 0 || move.promote) {
            see = position.static_exchange_eval(move);
            const int cap_gain = captured != 0
                ? (piece_value(piece_type(captured)) + piece_value(unpromote(piece_type(captured))))
                : 0;
            const int promo_gain = move.promote
                ? (piece_value(promote(move.piece)) - piece_value(move.piece))
                : 0;
            score = (see >= 0 ? 120000 : -100000) + 16 * (cap_gain + promo_gain) + see +
                    capture_history_score(mover, move, captured);
        } else if (in_check) {
            hist = fast_quiet_hist(move);
            if (move.piece == PieceType::King) {
                score = 30000 + hist;
            } else {
                see = position.static_exchange_eval(move);
                score = (see >= 0 ? 20000 : -150000) + see + hist;
            }
            if (same_move(move, k0)) score += 90000;
            else if (same_move(move, k1)) score += 80000;
            else if (same_move(move, countermove)) score += 75000;
        } else {
            hist = fast_quiet_hist(move);
            score = hist;
            if (same_move(move, k0)) score += 90000;
            else if (same_move(move, k1)) score += 80000;
            else if (same_move(move, countermove)) score += 75000;
        }
        buffer.push_back({move, score, see, hist});
    }
    return buffer;
}

std::vector<Search::OrderedMove>& Search::fill_quiescence_moves(const Position& position,
        const std::vector<Move>& moves, int ply, const Move& tt_move, bool in_check) {
    if (in_check) {
        return fill_scored_moves(position, moves, ply, tt_move);
    }
    auto& buffer = ordered_buffers_[ply];
    buffer.clear();
    const Color mover = position.side_to_move();
    const std::uint64_t pkey = position.pawn_key();
    for (const Move& move : moves) {
        const int captured = position.piece_at(move.to);
        int score = 0;
        if (same_move(move, tt_move)) {
            score = 4000000;
        } else if (captured != 0 || move.promote) {
            const int cap_gain = captured != 0
                ? (piece_value(piece_type(captured)) + piece_value(unpromote(piece_type(captured))))
                : 0;
            const int promo_gain = move.promote
                ? (piece_value(promote(move.piece)) - piece_value(move.piece))
                : 0;
            score = 120000 + 16 * (cap_gain + promo_gain) - piece_value(move.piece) +
                    capture_history_score(mover, move, captured);
        } else {
            score = 50000 + history_score(mover, pkey, move) + continuation_score(mover, move, ply);
        }
        buffer.push_back({move, score, 0, 0});
    }
    return buffer;
}

const std::vector<Search::OrderedMove>& Search::ordered_moves(const Position& position,
        const std::vector<Move>& moves, int ply, const Move& tt_move) {
    auto& buffer = fill_scored_moves(position, moves, ply, tt_move);
    std::sort(buffer.begin(), buffer.end(), [](const OrderedMove& a, const OrderedMove& b) {
        return a.score > b.score;
    });
    return buffer;
}

int Search::hashfull_permille() const {
    return active_tt().hashfull_permille(tt_generation_);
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
    seen_keys.insert(position.position_key());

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
        if (!seen_keys.insert(position.position_key()).second) {
            break;
        }

        TTEntry tt_entry;
        const bool found = active_tt().probe(search_tt_key(position) ^ tt_key_salt_, tt_entry);
        // Generation is replacement age, not validity: the key already isolates
        // rules, move-limit horizon, and evaluation, including previous searches.
        if (!found) break;
        move = tt_entry.best_move;
    }

    return pv;
}

std::uint64_t Search::search_tt_key(const Position& position, bool repeated_in_history) const {
    if (repeated_in_history) {
        return position.transposition_key();
    }
    std::uint64_t key = position.position_key();
    const int limit = position.rules().max_moves_to_draw;
    if (limit > 0 && position.ply_count() + kMaxDepth >= limit) {
        key ^= mix_search_salt(static_cast<std::uint64_t>(position.ply_count()) + 0x9e3779b97f4a7c15ULL);
    }
    return key;
}

void Search::store_tt(std::uint64_t key,
                      int depth,
                      int ply,
                      int score,
                      int alpha,
                      int beta,
                      const Move& best_move,
                      int static_eval,
                      bool tt_pv) {
    TTEntry entry;
    entry.key = key ^ tt_key_salt_;
    entry.depth = depth;
    entry.score = score_to_tt(score, ply);
    entry.static_eval = static_eval;
    entry.best_move = best_move;
    entry.generation = tt_generation_;
    entry.tt_pv = tt_pv;
    if (score <= alpha) {
        entry.bound = BoundType::Upper;
    } else if (score >= beta) {
        entry.bound = BoundType::Lower;
    } else {
        entry.bound = BoundType::Exact;
    }
    active_tt().store(entry);
}

}  // namespace shogi

// 探索ワーカーのノード探索（分解された negamax・静止探索・停止管理・読み筋生成）。

#include "search_worker.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "cpu_time.h"
#include "movegen.h"
#include "search_see.h"

namespace shogi {

const std::array<std::array<int, 256>, 64>& lmr_table() {
    static const auto table = [] {
        std::array<std::array<int, 256>, 64> t{};
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 256; ++m) {
                t[static_cast<std::size_t>(d)][static_cast<std::size_t>(m)] = static_cast<int>(
                    1024.0 * (1.20 + std::log(static_cast<double>(d)) *
                                         std::log(static_cast<double>(m)) / 1.65));
            }
        }
        return t;
    }();
    return table;
}

namespace {

inline int score_to_tt(int score, int ply) {
    if (score >= kDecisiveThreshold) return score + ply;
    if (score <= -kDecisiveThreshold) return score - ply;
    return score;
}

inline int score_from_tt(int score, int ply) {
    if (score >= kDecisiveThreshold) return score - ply;
    if (score <= -kDecisiveThreshold) return score + ply;
    return score;
}

}  // namespace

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

SearchWorker::SearchWorker()
    : ply_scratch_(static_cast<std::size_t>(kMaxDepth) + 2),
      singular_scratch_(static_cast<std::size_t>(kMaxDepth) + 2) {}

void SearchWorker::start(const StartParams& params) {
    options_ = *params.options;
    shared_ = params.shared;
    tt_ = params.tt;
    tt_generation_ = params.tt_generation;
    tt_key_salt_ = params.tt_key_salt;
    worker_index_ = params.worker_index;

    nodes_ = 0;
    next_node_flush_ = 0;
    next_time_check_ = 0;
    aborted_ = false;
    mate_probe_node_limit_ = 0;
    mate_probe_time_limit_ms_ = 0;
    mate_cutoff_ = nullptr;

    seldepth_ = 0;
    iteration_depth_ = 0;
    current_ply_ = 0;
    next_line_ms_ = 0;
    current_move_.clear();
    current_move_number_ = 0;
    lazy_result_ = {};

    for (std::size_t i = 0; i < kStackSize; ++i) {
        stack_[i] = SearchStack{};
        stack_[i].ply = static_cast<int>(i) - static_cast<int>(kStackOffset);
    }

    if (shared_ != nullptr && worker_index_ < shared_->worker_nodes.size()) {
        shared_->worker_nodes[worker_index_].nodes.store(0, std::memory_order_relaxed);
    }

    eval_.configure(*params.evaluator);
    hist_.begin_search(options_.limit_strength);

    policy_.apply_eval_correction = !options_.limit_strength;
    policy_.learn_eval_correction = policy_.apply_eval_correction && !options_.restrict_searchmoves;
    policy_.probe_mate3 = !options_.limit_strength &&
                          (options_.node_limit == 0 || options_.node_limit > 512);
}

void SearchWorker::finish() {
    flush_nodes();
    shared_ = nullptr;
    mate_cutoff_ = nullptr;
}

std::uint64_t SearchWorker::base_key_salt(const Evaluator& evaluator, const SearchOptions& options) {
    std::uint64_t salt = mix_search_salt(evaluator.id() + 0x94d049bb133111ebULL);
    const unsigned pruning_variant = static_cast<unsigned>(!options.use_reverse_futility) |
                                     (static_cast<unsigned>(!options.use_null_move) << 1) |
                                     (static_cast<unsigned>(!options.use_qsearch_pruning) << 2);
    if (pruning_variant != 0) salt ^= mix_search_salt(0x184ecab739ULL + pruning_variant);
    return salt;
}

void SearchWorker::set_mate_probe_limits(std::uint64_t node_limit, int time_limit_ms) {
    mate_probe_node_limit_ = node_limit;
    mate_probe_time_limit_ms_ = time_limit_ms;
}

void SearchWorker::clear_mate_probe() {
    mate_probe_node_limit_ = 0;
    mate_probe_time_limit_ms_ = 0;
    aborted_ = false;
}

void SearchWorker::set_mate_cutoff(const std::atomic_size_t* cutoff, std::size_t index) {
    mate_cutoff_ = cutoff;
    mate_index_ = index;
}

void SearchWorker::count_node() {
    ++nodes_;
    if (shared_ != nullptr && (shared_->exact_node_budget || nodes_ >= next_node_flush_)) {
        shared_->worker_nodes[worker_index_].nodes.store(nodes_, std::memory_order_relaxed);
        next_node_flush_ = nodes_ + 64;
    }
}

void SearchWorker::flush_nodes() {
    if (shared_ != nullptr && worker_index_ < shared_->worker_nodes.size()) {
        shared_->worker_nodes[worker_index_].nodes.store(nodes_, std::memory_order_relaxed);
    }
}

std::uint64_t SearchWorker::current_nodes() const {
    if (shared_ == nullptr) return nodes_;
    if (shared_->worker_count <= 1) return nodes_;
    // 自身の未フラッシュ分も含めて合計する。
    std::uint64_t sum = nodes_;
    for (std::size_t i = 0; i < shared_->worker_count; ++i) {
        if (i == worker_index_) continue;
        sum += shared_->worker_nodes[i].nodes.load(std::memory_order_relaxed);
    }
    return sum;
}

bool SearchWorker::should_stop() {
    if (shared_->stop->load(std::memory_order_relaxed) ||
        shared_->stop_search.load(std::memory_order_relaxed)) {
        return true;
    }
    if (mate_cutoff_ != nullptr && mate_index_ > mate_cutoff_->load(std::memory_order_relaxed)) {
        return true;
    }
    if (shared_->exact_node_budget) {
        if (options_.node_limit > 0 && current_nodes() >= options_.node_limit) {
            shared_->stop_search.store(true, std::memory_order_relaxed);
            return true;
        }
    }
    if (mate_probe_node_limit_ > 0 && current_nodes() >= mate_probe_node_limit_) {
        return true;
    }
    if (nodes_ < next_time_check_) return false;

    if (options_.node_limit > 0 && current_nodes() >= options_.node_limit) {
        shared_->stop_search.store(true, std::memory_order_relaxed);
        return true;
    }

    const bool is_main = (worker_index_ == 0);
    // Lazy SMP の補助ワーカーは時刻取得・USI info 通知を一切行わない（worker 0 専任）。
    if (!is_main && !shared_->split_mode && mate_probe_time_limit_ms_ == 0) {
        next_time_check_ = nodes_ + (options_.node_limit > 0 ? 128ULL : 2048ULL);
        return false;
    }

    const int millis = shared_->time.elapsed_ms();
    if (mate_probe_time_limit_ms_ > 0 && millis >= mate_probe_time_limit_ms_) {
        return true;
    }
    if (shared_->time.hard_limit_reached()) {
        shared_->stop_search.store(true, std::memory_order_relaxed);
        return true;
    }

    const int hard_ms = shared_->time.hard_limit_ms();
    const std::uint64_t check_interval =
        (options_.node_limit > 0)
            ? 128ULL
            : ((mate_probe_time_limit_ms_ > 0 || (hard_ms > 0 && hard_ms <= 50)) ? 256ULL : 2048ULL);
    next_time_check_ = nodes_ + check_interval;

    if (options_.show_currline && millis >= next_line_ms_) {
        next_line_ms_ = millis + 100;
        publish_line();
    }

    // 定期 USI 進捗通知は worker 0 のみに限定する（補助ワーカーからの誤出力を根絶）。
    SearchProgress* progress = shared_->progress;
    if (is_main && progress != nullptr) {
        int next_ms = progress->next_ms.load(std::memory_order_relaxed);
        if (millis >= next_ms && progress->next_ms.compare_exchange_strong(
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

void SearchWorker::begin_root_move(const Position& root, CompactMove move, std::size_t index) {
    current_move_ = root.move_to_usi(move);
    current_move_number_ = static_cast<int>(index) + 1;
    SearchStack* ss = root_stack();
    ss->current_move = move;
    ss->quiet = (root.piece_at(move.to()) == 0 && !move.is_promote());
    ss->pawn_key = root.pawn_key();
    current_ply_ = 1;
    publish_line();
}

void SearchWorker::publish_line(bool idle) {
    if (idle) {
        current_ply_ = 0;
        current_move_.clear();
        current_move_number_ = 0;
    }
    SearchProgress* progress = shared_ ? shared_->progress : nullptr;
    if (!options_.show_currline || !progress) return;
    std::string line;
    if (!idle) {
        std::vector<Move> moves;
        const SearchStack* base = root_stack();
        for (int ply = 0; ply < current_ply_ && ply < kMaxDepth; ++ply) {
            if (!base[ply].current_move.is_valid()) break;
            moves.push_back(base[ply].current_move.to_move());
        }
        line = format_pv(progress->root, moves);
    }
    std::lock_guard<std::mutex> lock(progress->mutex);
    progress->lines[worker_index_] = std::move(line);
}

void SearchWorker::record_refutation(const Position& root, CompactMove move, int depth, std::size_t index) {
    if (!options_.show_refutations || aborted_) return;
    const std::string line = build_pv(root, move, depth);
    SearchProgress& progress = *shared_->progress;
    std::lock_guard<std::mutex> lock(progress.mutex);
    progress.refutations[index] = line;
}

void SearchWorker::emit_info(SearchInfo info, bool details) {
    SearchProgress& progress = *shared_->progress;
    const double cpu_now = process_cpu_seconds();
    if (cpu_now >= 0 && progress.cpu_start >= 0) {
        const double capacity = static_cast<double>(info.elapsed_ms) * progress.threads;
        info.cpuload_permille =
            capacity <= 0 ? 0
                          : static_cast<int>(std::clamp(
                                (cpu_now - progress.cpu_start) * 1000000.0 / capacity, 0.0, 1000.0));
    }
    std::lock_guard<std::mutex> lock(progress.mutex);
    if (details) {
        if (options_.show_currline) info.current_lines = progress.lines;
        if (options_.show_refutations) info.refutations = progress.refutations;
    }
    progress.callback(info);
}

void SearchWorker::prepare_root(const Position& root) {
    eval_.refresh(root, 0);
    root_stack()->static_eval =
        root.side_to_move_in_check() ? kTtNoEval : eval_.evaluate_position(root);
    root_stack()->pawn_key = root.pawn_key();
}

CompactMove SearchWorker::root_tt_move(const Position& root) const {
    CompactTTEntry entry;
    if (tt_->probe(tt_key(root), entry)) return entry.best_move;
    return CompactMove::none();
}

int SearchWorker::move_order_score(const Position& position, CompactMove move, CompactMove tt_move) const {
    int score = 0;
    if (move == tt_move) score += 4000000;
    const int captured = position.piece_at(move.to());
    if (captured != 0) {
        const int see = static_exchange_eval(position, move);
        score += 120000 + piece_value(piece_type(captured)) * 12 + see * 24;
        if (see < 0) score += see * 48;
    }
    if (move.is_promote()) score += 1200;
    if (move.is_drop()) score += 200 + piece_value(move.piece()) / 8;

    const SearchStack* ss = root_stack();
    if (move == ss->killers[0]) score += 90000;
    else if (move == ss->killers[1]) score += 80000;

    if (captured == 0 && !move.is_promote()) {
        score += hist_.quiet_score(position.side_to_move(), position.pawn_key(), move, 0,
                                   CompactMove::none(), CompactMove::none(), CompactMove::none());
    }
    return score;
}

AspirationWindow SearchWorker::make_aspiration_window(int depth, int completed_depth,
                                                      int previous_score, int extra_width) const {
    AspirationWindow window;
    const int base_width =
        options_.aspiration_window_cp.value_or(eval_.params().default_aspiration_width);
    window.delta = std::max(base_width, 1);
    if (completed_depth > 0 && depth >= options_.aspiration_min_depth && base_width > 0 &&
        !is_decisive_score(previous_score)) {
        const int width = std::min(base_width + extra_width, kInfinity);
        window.alpha = std::max(-kInfinity, previous_score - width);
        window.beta = std::min(kInfinity, previous_score + width);
        window.delta = std::max(width * 2, 45);
    }
    return window;
}

int SearchWorker::search_root_move(Position& work_pos, CompactMove root_move,
                                   int depth, int alpha, int beta) {
    if (should_stop()) {
        aborted_ = true;
        return 0;
    }
    SearchStack* ss = root_stack();
    ss->current_move = root_move;
    ss->quiet = (work_pos.piece_at(root_move.to()) == 0 && !root_move.is_promote());
    ss->pawn_key = work_pos.pawn_key();

    DirtyPiece dirty;
    work_pos.do_move(root_move, (ss + 1)->state, &dirty);
    tt_->prefetch(tt_key(work_pos));
    eval_.push_dirty(dirty, 0);
    const int score =
        -negamax(work_pos, ss + 1, depth - 1, -beta, -alpha, true, beta - alpha == 1);
    work_pos.undo_move(root_move);
    return score;
}

void SearchWorker::store_root_result(const Position& root, int depth, int score, CompactMove best_move) {
    if (options_.restrict_searchmoves) return;
    store_tt(tt_key(root), depth, 0, score, -kInfinity, kInfinity, best_move,
             root_stack()->static_eval, true);
}

// ---------------------------------------------------------------------------
// 分解された negamax ステップ

SearchWorker::TTProbeResult SearchWorker::probe_tt(std::uint64_t key, int depth, int ply,
                                                   int alpha, int beta,
                                                   bool pv_node, bool has_excluded) const {
    TTProbeResult res;
    if (has_excluded) return res;
    if (!tt_->probe(key, res.entry)) return res;
    res.hit = true;
    res.tt_move = res.entry.best_move;
    res.tt_score = score_from_tt(res.entry.score, ply);
    if (!pv_node && res.entry.depth >= depth &&
        (res.entry.bound == BoundType::Exact ||
         (res.entry.bound == BoundType::Lower && res.tt_score >= beta) ||
         (res.entry.bound == BoundType::Upper && res.tt_score <= alpha))) {
        res.cutoff = true;
        res.cutoff_score = res.tt_score;
    }
    return res;
}

bool SearchWorker::try_static_pruning(Position& position, SearchStack* ss, int depth,
                                      int alpha, int beta, int eval, int raw_static_eval,
                                      std::uint64_t key, bool pv_node, bool improving,
                                      bool tt_pv, int& out_score) {
    const SearchParams& params = eval_.params();
    const int ply = ss->ply;

    // 1. Reverse Futility Pruning
    if (options_.use_reverse_futility && !pv_node && depth <= 8 &&
        !is_decisive_score(beta) && !is_decisive_score(eval)) {
        const int rfp_margin = params.rfp_per_depth * depth + params.rfp_base -
                               (improving ? params.rfp_improving : 0) +
                               (tt_pv ? params.rfp_tt_pv : 0);
        if (eval - rfp_margin >= beta) {
            out_score = (eval + beta) / 2;
            return true;
        }
    }

    // 2. 深さ 1 での高速 1/3 手詰確認
    if (ply > 0 && depth == 1 && policy_.probe_mate3) {
        CompactMove m3_move{};
        const int mply = mate_prober::mate_in_three(position, ply, make_mate_hooks(), &m3_move);
        if (aborted_) {
            out_score = 0;
            return true;
        }
        if (mply > 0) {
            seldepth_ = std::max(seldepth_, ply + mply);
            const int score = kMateScore - ply - mply;
            store_tt(key, depth, ply, score, -kInfinity, kInfinity, m3_move, raw_static_eval,
                     tt_pv && !options_.restrict_searchmoves);
            out_score = score;
            return true;
        }
    }

    // 3. Razoring
    if (options_.use_reverse_futility && !pv_node && depth <= 3 &&
        !is_decisive_score(alpha) && !is_decisive_score(eval) &&
        eval + params.razor_base + params.razor_per_depth * depth <= alpha) {
        const int qscore = quiescence(position, ss, alpha, alpha + 1);
        if (aborted_) {
            out_score = 0;
            return true;
        }
        if (qscore <= alpha) {
            out_score = qscore;
            return true;
        }
    }
    return false;
}

bool SearchWorker::try_null_move(Position& position, SearchStack* ss, int depth,
                                 int beta, int eval, bool cut_node,
                                 const TTProbeResult& tt_res,
                                 bool& mate_threat, int& out_score) {
    if (!options_.use_null_move || depth < 3 || is_decisive_score(beta) || eval < beta) {
        return false;
    }
    if (tt_res.hit && tt_res.entry.depth >= std::max(1, depth - 4) &&
        tt_res.entry.bound == BoundType::Upper && tt_res.tt_score < beta) {
        return false;
    }
    if (!position.has_non_pawn_material(position.side_to_move())) return false;

    const SearchParams& params = eval_.params();
    ss->current_move = CompactMove::none();
    ss->quiet = false;
    position.do_null_move((ss + 1)->state);
    eval_.push_null(ss->ply);
    const int reduction =
        std::max(1, kNullMoveBaseReduction + depth / 3 +
                        std::min(3, (eval - beta) / params.null_reduction_divisor));
    int score = -negamax(position, ss + 1, depth - 1 - reduction, -beta, -beta + 1, false, !cut_node);
    position.undo_null_move();
    if (aborted_) {
        out_score = 0;
        return true;
    }
    if (score >= beta) {
        if (depth >= 14) {
            score = negamax(position, ss, depth - reduction, beta - 1, beta, false, false);
        }
        if (aborted_) {
            out_score = 0;
            return true;
        }
        if (score >= beta) {
            out_score = std::min(score, kDecisiveThreshold - 1);
            return true;
        }
    } else if (score <= -kDecisiveThreshold) {
        mate_threat = true;
    }
    return false;
}

bool SearchWorker::try_probcut(Position& position, SearchStack* ss, int depth, int beta,
                               int corrected_eval, bool cut_node, std::uint64_t key,
                               const TTProbeResult& tt_res, int& out_score) {
    if (!options_.use_reverse_futility || depth < 5 || is_decisive_score(beta)) return false;

    const int probcut_beta = std::min(beta + eval_.params().probcut_margin, kDecisiveThreshold - 1);
    if (tt_res.hit && tt_res.entry.depth >= depth - 3 &&
        tt_res.entry.bound != BoundType::Lower && tt_res.tt_score < probcut_beta) {
        return false;
    }

    const int see_threshold = std::max(0, probcut_beta - corrected_eval);
    const int ply = ss->ply;
    MovePicker pc_picker(position, hist_, ply_scratch_[static_cast<std::size_t>(ply)].picker,
                         tt_res.tt_move, see_threshold);
    while (const auto cand = pc_picker.next()) {
        ss->current_move = cand->move;
        ss->quiet = false;
        DirtyPiece dirty;
        position.do_move(cand->move, (ss + 1)->state, &dirty);
        eval_.push_dirty(dirty, ply);
        int score = -quiescence(position, ss + 1, -probcut_beta, -probcut_beta + 1);
        if (!aborted_ && score >= probcut_beta) {
            score = -negamax(position, ss + 1, depth - 4, -probcut_beta, -probcut_beta + 1,
                             true, !cut_node);
        }
        position.undo_move(cand->move);
        if (aborted_) {
            out_score = 0;
            return true;
        }
        if (score >= probcut_beta) {
            store_tt(key, depth - 3, ply, score, probcut_beta - 1, probcut_beta, cand->move);
            out_score = score;
            return true;
        }
    }
    return false;
}

int SearchWorker::compute_extension(Position& position, SearchStack* ss, int depth, int beta,
                                    CompactMove move, bool pv_node, bool cut_node,
                                    bool single_evasion, const TTProbeResult& tt_res,
                                    bool& multi_cut, int& multi_cut_score) {
    multi_cut = false;
    const int ply = ss->ply;
    if (ss->excluded_move.is_valid() || ply <= 0 || ply >= 2 * iteration_depth_ ||
        ply >= kMaxDepth - 4) {
        return 0;
    }
    if (single_evasion) return 1;

    if (depth >= (iteration_depth_ >= 6 ? 6 : 7) && tt_res.hit && move == tt_res.tt_move &&
        tt_res.entry.depth >= depth - 3 && tt_res.entry.bound != BoundType::Upper &&
        !is_decisive_score(tt_res.tt_score)) {
        const SearchParams& params = eval_.params();
        const int singular_beta =
            std::max(tt_res.tt_score - params.singular_margin_per_depth * depth,
                     -kDecisiveThreshold + 1);
        const int singular_depth = (depth - 1) / 2;

        // SearchStack の専用フィールド + singular_scratch_ により外側の状態を一切破壊しない。
        const bool saved_rep = ss->saw_repetition;
        ss->excluded_move = move;
        const int se_score =
            negamax(position, ss, singular_depth, singular_beta - 1, singular_beta, false, cut_node);
        ss->excluded_move = CompactMove::none();
        ss->saw_repetition = saved_rep;
        if (aborted_) return 0;

        if (se_score < singular_beta) {
            if (!pv_node && depth >= 8 && se_score < singular_beta - params.double_extension_margin &&
                ply < iteration_depth_) {
                return 2;
            }
            return 1;
        }
        if (singular_beta >= beta) {
            multi_cut = true;
            multi_cut_score = singular_beta;
            return 0;
        }
        if (tt_res.tt_score >= beta) {
            return -1;
        }
    }
    return 0;
}

int SearchWorker::compute_lmr(int depth, int new_depth, std::size_t move_index, CompactMove move,
                              int captured, int move_see, int check_see, int full_lmr_r,
                              bool in_check, bool pv_node, bool cut_node, bool tt_pv,
                              bool improving, bool quiet_candidate, bool gives_check,
                              Color mover) const {
    const auto& lmr = lmr_table();
    const bool quiet = quiet_candidate && !gives_check;
    if (quiet && !in_check) {
        if (depth >= 3 || (!pv_node && move_index >= 2)) {
            return std::clamp(full_lmr_r / 1024, 0, std::max(0, new_depth - 1));
        }
        return 0;
    }
    if (in_check && depth >= 3 && move.piece() != PieceType::King && !gives_check) {
        if (move_see < 0) {
            return std::clamp(1 + depth / 3 + (move_index >= 4 ? 1 : 0), 1,
                              std::max(1, new_depth - 1));
        }
        if (!pv_node && quiet && move_index >= 3) {
            const int r = lmr[static_cast<std::size_t>(std::min(depth, 63))]
                             [std::min<std::size_t>(move_index, 255)];
            return std::clamp(r / 1536, 0, std::max(0, new_depth - 1));
        }
        return 0;
    }
    if (depth >= 3 && gives_check && !in_check && !pv_node && move_index >= 2 && check_see < 0) {
        return std::clamp(1 + depth / 4, 0, std::max(0, new_depth - 1));
    }
    if (depth >= 3 && !quiet_candidate && !gives_check && !in_check && !pv_node && move_index >= 2) {
        const int cap_h = hist_.capture_score(mover, move, captured);
        const int base_lmr = lmr[static_cast<std::size_t>(std::min(depth, 63))]
                                [std::min<std::size_t>(move_index, 255)];
        if (move_see < 0) {
            int r = base_lmr + 1024;
            if (!improving) r += 512;
            if (cut_node) r += 1024;
            r -= std::clamp(cap_h / 8, -1024, 1024);
            return std::clamp(r / 1024, 1, std::max(1, new_depth - 1));
        }
        if (move_index >= 3) {
            int r = (base_lmr - 512) / 2;
            if (!improving) r += 512;
            if (cut_node) r += 768;
            if (tt_pv) r -= 512;
            r -= std::clamp(cap_h / 6, -1024, 1024);
            return std::clamp(r / 1024, 0, std::max(0, new_depth - 1));
        }
    }
    return 0;
}

void SearchWorker::update_cutoff_stats(
    Color mover, SearchStack* ss, int depth, CompactMove move, int captured, bool quiet,
    const MoveList& tried_quiets,
    const std::array<std::pair<CompactMove, int>, MoveList::kCapacity>& tried_captures,
    std::size_t tried_cap_count) {
    const int bonus = std::min(2000, depth * depth * 24 + depth * 32);
    const int ply = ss->ply;
    const CompactMove p1 = (ss - 1)->current_move;
    const CompactMove p2 = (ss - 2)->current_move;
    const CompactMove p4 = (ss - 4)->current_move;

    if (quiet) {
        record_killer(ss, move);
        hist_.record_countermove(mover, p1, move);
        hist_.record_quiet(mover, ss->pawn_key, move, bonus, ply, p1, p2, p4);
        for (const CompactMove failed : tried_quiets) {
            hist_.record_quiet(mover, ss->pawn_key, failed, -bonus, ply, p1, p2, p4);
        }
        for (std::size_t i = 0; i < tried_cap_count; ++i) {
            hist_.record_capture(mover, tried_captures[i].first, tried_captures[i].second, -bonus / 2);
        }
    } else if (captured != 0) {
        hist_.record_capture(mover, move, captured, bonus);
        for (std::size_t i = 0; i < tried_cap_count; ++i) {
            hist_.record_capture(mover, tried_captures[i].first, tried_captures[i].second, -bonus / 2);
        }
    }
}

int SearchWorker::negamax(Position& position, SearchStack* ss, int depth, int alpha, int beta,
                          bool allow_null, bool cut_node) {
    const int ply = ss->ply;
    current_ply_ = ply;
    seldepth_ = std::max(seldepth_, ply);
    if (should_stop()) {
        aborted_ = true;
        return 0;
    }

    const bool has_excluded = ss->excluded_move.is_valid();
    if (!has_excluded) ss->saw_repetition = false;

    bool repeated_in_history = false;
    const TerminalStatus terminal = position.search_terminal_status(ply, repeated_in_history);
    if (terminal.is_terminal()) {
        if (terminal.reason == TerminalReason::Repetition ||
            terminal.reason == TerminalReason::PerpetualCheck) {
            ss->saw_repetition = true;
        }
        return terminal_score(terminal, ply);
    }
    if (ply >= kMaxDepth) return eval_.evaluate(position, ply);
    if (depth <= 0) return quiescence(position, ss, alpha, beta);

    count_node();
    const bool in_check = position.side_to_move_in_check();
    const bool pv_node = beta - alpha > 1;
    ss->in_check = in_check;

    // 詰み距離による探索窓の締め付け
    alpha = std::max(alpha, -kMateScore + ply);
    beta = std::min(beta, kMateScore - ply - 1);
    if (alpha >= beta) return alpha;

    const int original_alpha = alpha;
    const std::uint64_t key = tt_key(position, repeated_in_history);
    const TTProbeResult tt_res = probe_tt(key, depth, ply, alpha, beta, pv_node, has_excluded);
    if (tt_res.cutoff) return tt_res.cutoff_score;

    const CompactMove tt_move = tt_res.tt_move;
    const bool tt_pv = pv_node || (tt_res.hit && tt_res.entry.tt_pv);
    ss->tt_pv = tt_pv;

    // Internal Iterative Reduction
    if (!has_excluded && !in_check && iteration_depth_ >= kFullPruningIteration &&
        ((!tt_move.is_valid() && depth >= (pv_node || cut_node ? 3 : 4)) ||
         (cut_node && depth >= 7 && tt_res.hit && tt_res.entry.depth + 4 <= depth))) {
        --depth;
    } else if (!has_excluded && !tt_move.is_valid() && !in_check && depth >= 4) {
        --depth;
    }

    const int raw_static_eval =
        in_check ? kTtNoEval
                 : ((tt_res.hit && tt_res.entry.static_eval != kTtNoEval && ply > 0)
                        ? tt_res.entry.static_eval
                        : eval_.evaluate(position, ply));
    const int corrected_eval =
        (in_check || !policy_.apply_eval_correction)
            ? raw_static_eval
            : std::clamp(
                  raw_static_eval + hist_.eval_correction(position, (ss - 1)->current_move,
                                                          (ss - 2)->current_move,
                                                          eval_.params().max_eval_correction),
                  -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
    if (!has_excluded) ss->static_eval = corrected_eval;

    int eval = corrected_eval;
    if (!in_check && tt_res.hit && !is_decisive_score(tt_res.tt_score) &&
        (tt_res.entry.bound == BoundType::Exact ||
         (tt_res.entry.bound == BoundType::Lower && tt_res.tt_score > eval) ||
         (tt_res.entry.bound == BoundType::Upper && tt_res.tt_score < eval))) {
        eval = tt_res.tt_score;
    }

    int prev_eval = kTtNoEval;
    if (!in_check) {
        if ((ss - 2)->static_eval != kTtNoEval) prev_eval = (ss - 2)->static_eval;
        else if ((ss - 4)->static_eval != kTtNoEval) prev_eval = (ss - 4)->static_eval;
    }
    const bool improving = !in_check && prev_eval != kTtNoEval && corrected_eval > prev_eval;
    const bool worsening = !in_check && prev_eval != kTtNoEval && corrected_eval < prev_eval;

    // 事前枝刈り（RFP / 3 手詰 / Razoring / Null Move / ProbCut）
    bool mate_threat = false;
    if (!has_excluded && !in_check) {
        int prune_score = 0;
        if (try_static_pruning(position, ss, depth, alpha, beta, eval, raw_static_eval, key,
                               pv_node, improving, tt_pv, prune_score)) {
            return prune_score;
        }
        if (allow_null && !pv_node &&
            try_null_move(position, ss, depth, beta, eval, cut_node, tt_res, mate_threat, prune_score)) {
            return prune_score;
        }
        if (!pv_node &&
            try_probcut(position, ss, depth, beta, corrected_eval, cut_node, key, tt_res, prune_score)) {
            return prune_score;
        }
    }

    const Color mover = position.side_to_move();
    const std::uint64_t pkey = position.pawn_key();
    ss->pawn_key = pkey;
    const CompactMove prev1 = (ss - 1)->current_move;
    const CompactMove prev2 = (ss - 2)->current_move;
    const CompactMove prev4 = (ss - 4)->current_move;
    const CompactMove countermove = hist_.countermove(mover, prev1);
    const bool tt_capture =
        tt_move.is_valid() && (position.piece_at(tt_move.to()) != 0 || tt_move.is_promote());

    PlyScratch& scratch = has_excluded
                              ? singular_scratch_[static_cast<std::size_t>(ply)]
                              : ply_scratch_[static_cast<std::size_t>(ply)];
    Position::CheckInfo check_info;
    bool check_info_ready = false;
    MovePicker picker(position, hist_, scratch.picker, tt_move, ss->killers, countermove, ply,
                      prev1, prev2, prev4, in_check, &check_info, &check_info_ready);

    scratch.tried_quiets.clear();
    std::size_t tried_cap_count = 0;
    int best_score = -kInfinity;
    CompactMove best_move{};
    std::size_t move_index = 0;
    int quiet_count = 0;
    bool child_saw_repetition = false;
    const auto& lmr = lmr_table();
    const SearchParams& params = eval_.params();

    while (const auto selected = picker.next()) {
        const CompactMove move = selected->move;
        if (has_excluded && move == ss->excluded_move) continue;

        const int move_see = selected->see;
        const int captured = position.piece_at(move.to());
        const bool quiet_candidate = (captured == 0 && !move.is_promote());
        const int history = selected->history;
        const bool is_special_quiet =
            quiet_candidate &&
            (move == ss->killers[0] || move == ss->killers[1] || move == countermove);

        const int raw_lmr =
            (iteration_depth_ >= kFullPruningIteration)
                ? lmr[static_cast<std::size_t>(std::min(depth, 63))]
                     [std::min<std::size_t>(move_index, 255)]
                : 0;
        int node_lmr_r = raw_lmr;
        int full_lmr_r = raw_lmr;
        if (iteration_depth_ >= kFullPruningIteration && quiet_candidate && !in_check) {
            if (tt_pv) node_lmr_r -= 1024;
            if (!improving) node_lmr_r += 768;
            if (worsening) node_lmr_r += 384;
            if (cut_node) node_lmr_r += (tt_pv ? 1024 : 1792) + (!tt_move.is_valid() ? 512 : 0);
            if (mate_threat) node_lmr_r -= 1024;
            if (tt_capture) node_lmr_r += 768;
            full_lmr_r = node_lmr_r;
            if (is_special_quiet) full_lmr_r -= 1024;
            if (move.is_drop() &&
                (move.piece() == PieceType::Bishop || move.piece() == PieceType::Rook)) {
                full_lmr_r -= 512;
            }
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
                    position.prepare_check_info(check_info);
                    check_info_ready = true;
                }
                cached_gives_check = position.gives_check(move, check_info) ? 1 : 0;
            }
            return cached_gives_check != 0;
        };

        // Move-loop 前方枝刈り（LMP / Futility / History / SEE）
        if (!pv_node && !in_check && best_score > -kDecisiveThreshold && move_index > 0 &&
            move != tt_move) {
            if (quiet_candidate) {
                const int lmp_limit =
                    (iteration_depth_ < kFullPruningIteration)
                        ? ((worsening ? 5 : 8) + depth * depth * (worsening ? 2 : 3))
                        : ((3 + depth * depth) / ((improving || mate_threat) ? 1 : 2));
                const bool lmp_prune = quiet_count >= lmp_limit;
                const bool futility_prune =
                    !mate_threat && options_.use_reverse_futility && !is_decisive_score(alpha) &&
                    ((iteration_depth_ < kFullPruningIteration)
                         ? (depth <= 4 &&
                            eval + params.early_futility_base +
                                    params.early_futility_per_depth * depth <= alpha)
                         : (lmr_depth <= 7 &&
                            eval + params.futility_base + params.futility_per_depth * lmr_depth <=
                                alpha));
                const bool mono_futility =
                    iteration_depth_ >= kFullPruningIteration && !mate_threat &&
                    options_.use_reverse_futility && mono_lmr_depth <= 7 &&
                    !is_decisive_score(alpha) && !is_special_quiet &&
                    eval + params.futility_base + params.futility_per_depth * mono_lmr_depth <=
                        alpha;
                const bool history_prune = iteration_depth_ >= kFullPruningIteration &&
                                           lmr_depth <= 5 && quiet_count >= 3 &&
                                           history < -2000 * lmr_depth;
                if (lmp_prune || mono_futility) picker.skip_quiets();
                if ((lmp_prune || futility_prune || history_prune) && !check_gives_check()) {
                    ++quiet_count;
                    continue;
                }
                const int quiet_see_margin =
                    params.quiet_see_base + params.quiet_see_per_depth2 * lmr_depth * lmr_depth;
                if (lmr_depth <= 7 && !check_gives_check() &&
                    !see_ge(position, move, -quiet_see_margin)) {
                    ++quiet_count;
                    continue;
                }
            } else {
                if (!mate_threat && options_.use_reverse_futility && depth <= 5 &&
                    !is_decisive_score(alpha)) {
                    const int cap_gain = capture_promo_gain(captured, move.piece(), move.is_promote());
                    if (eval + cap_gain + params.capture_futility_base +
                                params.capture_futility_per_depth * depth <= alpha &&
                        !check_gives_check()) {
                        continue;
                    }
                }
                if (depth <= 7 && move_see < -params.capture_see_per_depth * depth &&
                    !check_gives_check()) {
                    continue;
                }
            }
        } else if (!pv_node && in_check && !mate_threat && best_score > -kDecisiveThreshold &&
                   move_index > 0 && move != tt_move && move.piece() != PieceType::King &&
                   depth <= 5 && move_see < -params.capture_see_per_depth * depth &&
                   !check_gives_check()) {
            continue;
        }

        // 延長（単一王手回避・Singular Extension）
        bool multi_cut = false;
        int multi_cut_score = 0;
        const int extension = compute_extension(position, ss, depth, beta, move, pv_node, cut_node,
                                                picker.is_single_evasion(), tt_res,
                                                multi_cut, multi_cut_score);
        if (aborted_) return 0;
        if (multi_cut) return multi_cut_score;

        const bool gives_check = check_gives_check();
        int check_see = move_see;
        if (depth >= 3 && gives_check && quiet_candidate && !in_check && !pv_node &&
            move_index >= 2) {
            check_see = static_exchange_eval(position, move);
        }

        const bool quiet = quiet_candidate && !gives_check;
        ss->current_move = move;
        ss->quiet = quiet;

        DirtyPiece dirty;
        position.do_move(move, (ss + 1)->state, &dirty);
        tt_->prefetch(tt_key(position));
        eval_.push_dirty(dirty, ply);

        const int new_depth = depth - 1 + extension;
        const int reduction =
            (iteration_depth_ >= kFullPruningIteration && depth >= 2 &&
             move_index >= (pv_node ? 2U : 1U) && move != tt_move)
                ? compute_lmr(depth, new_depth, move_index, move, captured, move_see, check_see,
                              full_lmr_r, in_check, pv_node, cut_node, tt_pv, improving,
                              quiet_candidate, gives_check, mover)
                : 0;

        (ss + 1)->saw_repetition = false;
        int score = 0;
        if (move_index == 0) {
            score = -negamax(position, ss + 1, new_depth, -beta, -alpha, true, !pv_node && !cut_node);
        } else {
            score = -negamax(position, ss + 1, new_depth - reduction, -alpha - 1, -alpha, true, true);
            if (!aborted_ && reduction > 0 && score > alpha) {
                const bool do_deeper = iteration_depth_ >= kFullPruningIteration &&
                                       score > best_score + params.deeper_research_margin + 12 * new_depth;
                const bool do_shallower =
                    iteration_depth_ >= kFullPruningIteration && score < best_score + new_depth;
                const int research_depth =
                    std::max(1, new_depth + (do_deeper ? 1 : 0) - (do_shallower ? 1 : 0));
                if (research_depth > new_depth - reduction) {
                    score = -negamax(position, ss + 1, research_depth, -alpha - 1, -alpha, true,
                                     !cut_node);
                }
            }
            if (!aborted_ && score > alpha && score < beta) {
                score = -negamax(position, ss + 1, new_depth, -beta, -alpha, true, false);
            }
        }
        if ((ss + 1)->saw_repetition) child_saw_repetition = true;

        position.undo_move(move);
        if (aborted_) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = move;
        }
        alpha = std::max(alpha, score);
        if (alpha >= beta) {
            update_cutoff_stats(mover, ss, depth, move, captured, quiet,
                                scratch.tried_quiets, scratch.tried_captures, tried_cap_count);
            break;
        }
        if (quiet) {
            scratch.tried_quiets.push_back(move);
            ++quiet_count;
        } else if (captured != 0 && tried_cap_count < MoveList::kCapacity) {
            scratch.tried_captures[tried_cap_count++] = {move, captured};
        }
        ++move_index;
    }

    if (!has_excluded) ss->saw_repetition = child_saw_repetition;

    if (!best_move.is_valid()) {
        return has_excluded ? alpha : (in_check ? -kMateScore + ply : 0);
    }

    // 親の静かな手が fail-low させたら親に小さな履歴ボーナスを与える。
    if (!has_excluded && best_score <= original_alpha && depth >= 3 && ply >= 1 &&
        (ss - 1)->current_move.is_valid() && (ss - 1)->quiet) {
        const int fail_low_bonus = std::min(1000, depth * depth * 12 + depth * 16);
        hist_.record_quiet(opposite(mover), (ss - 1)->pawn_key, (ss - 1)->current_move,
                           fail_low_bonus, ply - 1, (ss - 2)->current_move, (ss - 3)->current_move,
                           (ss - 5)->current_move);
    }

    const bool history_dependent_score =
        child_saw_repetition &&
        (best_score == 0 ||
         (std::abs(best_score) >= kDecisiveThreshold && std::abs(best_score) < kMateThreshold));
    if (!has_excluded && !in_check && depth >= 1 && iteration_depth_ >= kFullPruningIteration &&
        policy_.learn_eval_correction && !history_dependent_score &&
        !is_decisive_score(best_score) && !is_decisive_score(raw_static_eval)) {
        const bool best_is_quiet =
            position.piece_at(best_move.to()) == 0 && !best_move.is_promote();
        const bool update_ok =
            (best_score > original_alpha && best_score < beta) ||
            (best_score >= beta && best_score > corrected_eval && best_is_quiet) ||
            (best_score <= original_alpha && best_score < corrected_eval);
        if (update_ok) {
            hist_.update_correction(position, prev1, prev2, depth, best_score - raw_static_eval,
                                    params.max_eval_correction);
        }
    }

    const CompactMove tt_store_move = (best_score > original_alpha) ? best_move : CompactMove::none();
    if (!has_excluded && !history_dependent_score) {
        store_tt(key, depth, ply, best_score, original_alpha, beta, tt_store_move, raw_static_eval,
                 tt_pv && !options_.restrict_searchmoves);
    }
    return best_score;
}

int SearchWorker::quiescence(Position& position, SearchStack* ss, int alpha, int beta, int qply) {
    const int ply = ss->ply;
    current_ply_ = ply;
    seldepth_ = std::max(seldepth_, ply);
    if (should_stop()) {
        aborted_ = true;
        return 0;
    }
    count_node();

    bool repeated_in_history = false;
    const TerminalStatus terminal = position.search_terminal_status(ply, repeated_in_history);
    if (terminal.is_terminal()) {
        if (terminal.reason == TerminalReason::Repetition ||
            terminal.reason == TerminalReason::PerpetualCheck) {
            ss->saw_repetition = true;
        }
        return terminal_score(terminal, ply);
    }
    if (ply >= kMaxDepth) return eval_.evaluate(position, ply);

    const bool in_check = position.side_to_move_in_check();
    const bool pv_node = beta - alpha > 1;
    const int tt_depth = (in_check || qply == 0) ? 0 : -1;
    const std::uint64_t key = tt_key(position, repeated_in_history);
    const int original_alpha = alpha;

    CompactTTEntry tt_entry;
    CompactMove tt_move{};
    bool tt_hit = false;
    int tt_score = 0;
    if (tt_->probe(key, tt_entry)) {
        tt_hit = true;
        tt_move = tt_entry.best_move;
        tt_score = score_from_tt(tt_entry.score, ply);
        if (!pv_node && tt_entry.depth >= tt_depth &&
            (tt_entry.bound == BoundType::Exact ||
             (tt_entry.bound == BoundType::Lower && tt_score >= beta) ||
             (tt_entry.bound == BoundType::Upper && tt_score <= alpha))) {
            return tt_score;
        }
    }

    const int raw_qeval =
        in_check ? kTtNoEval
                 : ((tt_hit && tt_entry.static_eval != kTtNoEval && ply > 0)
                        ? tt_entry.static_eval
                        : eval_.evaluate(position, ply));
    const int static_eval =
        (in_check || !policy_.apply_eval_correction)
            ? raw_qeval
            : std::clamp(
                  raw_qeval + hist_.eval_correction(position, (ss - 1)->current_move,
                                                    (ss - 2)->current_move,
                                                    eval_.params().max_eval_correction),
                  -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
    int stand_pat = static_eval;
    if (!in_check && tt_hit && !is_decisive_score(tt_score)) {
        if ((tt_entry.bound == BoundType::Exact && tt_entry.depth >= tt_depth) ||
            (tt_entry.bound == BoundType::Lower && tt_score > stand_pat) ||
            (tt_entry.bound == BoundType::Upper && tt_entry.depth >= tt_depth &&
             tt_score < stand_pat)) {
            stand_pat = tt_score;
        }
    }

    if (qply == 0 && (in_check || stand_pat < beta || beta >= kDecisiveThreshold)) {
        CompactMove mate{};
        if (mate_prober::mate_in_one(position, make_mate_hooks(), &mate)) {
            const int score = kMateScore - ply - 1;
            store_tt(key, 0, ply, score, -kInfinity, kInfinity, mate);
            return score;
        }
        if (aborted_) return 0;
    }

    if (qply >= kMaxQuiescencePly) {
        if (!in_check) return stand_pat;
        MoveList evasions;
        movegen::generate_moves<GenType::Evasions>(position, evasions);
        if (evasions.empty()) return -kMateScore + ply;
        int best = -kInfinity;
        for (const CompactMove move : evasions) {
            if (should_stop()) {
                aborted_ = true;
                return 0;
            }
            count_node();
            DirtyPiece dirty;
            position.do_move(move, (ss + 1)->state, &dirty);
            eval_.push_dirty(dirty, ply);
            const TerminalStatus st = position.terminal_status();
            best = std::max(best, st.is_terminal() ? -terminal_score(st, ply + 1)
                                                   : -eval_.evaluate(position, ply + 1));
            position.undo_move(move);
        }
        return best;
    }

    if (!in_check) {
        if (stand_pat >= beta) return stand_pat;
        alpha = std::max(alpha, stand_pat);
    }

    const bool include_quiet_checks = (!in_check && qply == 0 && !options_.use_qsearch_pruning);
    MovePicker qpicker(position, hist_, ply_scratch_[static_cast<std::size_t>(ply)].picker,
                       tt_move, ply, (ss - 1)->current_move, (ss - 2)->current_move,
                       (ss - 4)->current_move, in_check, include_quiet_checks, false);

    Position::CheckInfo qcheck_info;
    bool qcheck_info_ready = false;
    CompactMove best_move{};
    int tried_evasions = 0;
    bool any_move = false;

    while (const auto cand = qpicker.next()) {
        any_move = true;
        const CompactMove move = cand->move;
        const int captured = position.piece_at(move.to());
        if (!qcheck_info_ready) {
            position.prepare_check_info(qcheck_info);
            qcheck_info_ready = true;
        }
        const bool check = position.gives_check(move, qcheck_info);
        if (options_.use_qsearch_pruning && !in_check && (captured != 0 || move.is_promote())) {
            if (!check) {
                const int gain = capture_promo_gain(captured, move.piece(), move.is_promote());
                if (static_eval + gain + eval_.params().qsearch_futility_margin < alpha &&
                    !is_decisive_score(alpha)) {
                    continue;
                }
                if (!see_ge(position, move, 0)) continue;
            } else if (qply >= 2 && !see_ge(position, move, 0)) {
                continue;
            }
        }
        if (options_.use_qsearch_pruning && in_check && qply >= 1 && tried_evasions > 0 &&
            alpha > -kDecisiveThreshold && move.piece() != PieceType::King && !check &&
            cand->see < -100) {
            continue;
        }
        ++tried_evasions;

        ss->current_move = move;
        ss->quiet = false;
        DirtyPiece dirty;
        position.do_move(move, (ss + 1)->state, &dirty);
        tt_->prefetch(tt_key(position));
        eval_.push_dirty(dirty, ply);
        const int score = -quiescence(position, ss + 1, -beta, -alpha, qply + 1);
        position.undo_move(move);
        if (aborted_) return 0;

        if (score > alpha) {
            alpha = score;
            best_move = move;
        }
        if (alpha >= beta) break;
    }

    if (!any_move) return in_check ? -kMateScore + ply : alpha;
    store_tt(key, tt_depth, ply, alpha, original_alpha, beta, best_move, raw_qeval,
             pv_node && !options_.restrict_searchmoves);
    return alpha;
}

MateProbeHooks SearchWorker::make_mate_hooks(bool report_root) {
    MateProbeHooks hooks;
    hooks.should_stop = [this]() { return should_stop(); };
    hooks.count_node = [this]() { count_node(); };
    hooks.update_seldepth = [this](int ply) { seldepth_ = std::max(seldepth_, ply); };
    if (report_root) {
        hooks.on_root_move = [this](const Position& pos, CompactMove move, std::size_t idx) {
            begin_root_move(pos, move, idx);
        };
    }
    hooks.aborted = &aborted_;
    return hooks;
}

bool SearchWorker::mate_in_one(Position& position, CompactMove* mating_move) {
    return mate_prober::mate_in_one(position, make_mate_hooks(), mating_move);
}

bool SearchWorker::find_forced_mate(const Position& position, int max_ply, std::vector<Move>& pv) {
    return mate_prober::find_forced_mate(position, max_ply, make_mate_hooks(true), pv);
}

bool SearchWorker::mate_search_defense(Position& position, int remaining_ply, int ply,
                                       CompactMove prev_move, std::vector<Move>* pv) {
    return mate_prober::mate_search_defense(position, remaining_ply, ply, prev_move,
                                            make_mate_hooks(), pv);
}

void SearchWorker::record_killer(SearchStack* ss, CompactMove move) {
    if (ss->ply < 0 || ss->ply >= kMaxDepth || move == ss->killers[0]) return;
    ss->killers[1] = ss->killers[0];
    ss->killers[0] = move;
}

int SearchWorker::hashfull_permille() const {
    return tt_->hashfull_permille(tt_generation_);
}

std::string SearchWorker::format_pv(const Position& root, const std::vector<Move>& moves) const {
    Position position = root;
    std::string pv;
    for (const Move& move : moves) {
        if (position.terminal_status().is_terminal() || !move.is_valid()) break;
        if (!position.is_legal_move(move)) break;
        if (!pv.empty()) pv += ' ';
        pv += position.move_to_usi(move);
        position.do_move(move);
    }
    return pv;
}

std::string SearchWorker::build_pv(const Position& root, CompactMove root_move, int max_length) const {
    if (!root_move.is_valid() || max_length <= 0) return "";

    Position position = root;
    CompactMove move = root_move;
    std::string pv;
    std::unordered_set<std::uint64_t> seen_keys;
    seen_keys.insert(position.position_key());

    for (int ply = 0; ply < max_length; ++ply) {
        if (position.terminal_status().is_terminal() || !move.is_valid()) break;
        if (!position.is_legal_move(move)) break;

        if (!pv.empty()) pv += ' ';
        pv += position.move_to_usi(move);
        position.do_move(move.to_move());
        if (!seen_keys.insert(position.position_key()).second) break;

        CompactTTEntry tt_entry;
        if (!tt_->probe(tt_key(position), tt_entry)) break;
        move = tt_entry.best_move;
    }
    return pv;
}

std::uint64_t SearchWorker::tt_key(const Position& position, bool repeated_in_history) const {
    if (repeated_in_history) {
        return position.transposition_key() ^ tt_key_salt_;
    }
    std::uint64_t key = position.position_key();
    const int limit = position.rules().max_moves_to_draw;
    if (limit > 0 && position.ply_count() + kMaxDepth >= limit) {
        key ^= mix_search_salt(static_cast<std::uint64_t>(position.ply_count()) +
                               0x9e3779b97f4a7c15ULL);
    }
    return key ^ tt_key_salt_;
}

void SearchWorker::store_tt(std::uint64_t key, int depth, int ply, int score,
                            int alpha, int beta, CompactMove best_move,
                            int static_eval, bool tt_pv) {
    CompactTTEntry entry;
    entry.key = key;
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
    tt_->store(entry);
}

}  // namespace shogi

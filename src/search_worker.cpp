// 探索ワーカーのノード探索（negamax・静止探索・詰みの確認）と、手の並べ替えに使う履歴表。

#include "search_worker.h"
#include "cpu_time.h"
#include "percolation.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace shogi {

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

int pv_length(int depth, int score) {
    return std::max(depth, std::abs(Search::mate_distance(score).value_or(0)));
}

namespace {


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

}  // namespace

void SearchWorker::start(const StartParams& params) {
    options_ = *params.options;
    shared_ = params.shared;
    tt_ = params.tt;
    time_.start(options_, params.start_time);
    tt_generation_ = params.tt_generation;
    tt_key_salt_ = params.tt_key_salt;
    worker_index_ = params.worker_index;
    count_shared_nodes_ = params.count_shared_nodes;
    lazy_helper_ = false;
    replica_temp_ = {};
    seen_replica_seq_ = 0;
    replica_hint_move_ = Move{};

    nodes_ = 0;
    pending_nodes_ = 0;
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
    current_path_.fill(Move{});
    current_quiet_.fill(false);
    pawn_keys_.fill(0);
    repetition_hit_ = false;
    lazy_result_ = {};
    qsearch_trace_.reset();
    for (auto& ply_killers : killer_moves_) ply_killers = {Move{}, Move{}};

    eval_.configure(*params.evaluator);
    hist_.begin_search(options_.limit_strength);

    const bool sampling = sample_state_ != nullptr;
    policy_.exact_static_eval = sampling;
    policy_.apply_eval_correction = !sampling && !options_.limit_strength;
    policy_.learn_eval_correction = policy_.apply_eval_correction && !options_.restrict_searchmoves;
    policy_.probe_mate3 = !sampling && !options_.limit_strength &&
                          (options_.node_limit == 0 || options_.node_limit > 512);
}

void SearchWorker::finish() {
    shared_ = nullptr;
    count_shared_nodes_ = false;
    lazy_helper_ = false;
    mate_cutoff_ = nullptr;
}

std::uint64_t SearchWorker::base_key_salt(const Evaluator& evaluator, const SearchOptions& options) {
    std::uint64_t salt = mix_search_salt(evaluator.id() + 0x94d049bb133111ebULL);
    const unsigned pruning_variant = (!options.use_reverse_futility) |
        ((!options.use_null_move) << 1) | ((!options.use_qsearch_pruning) << 2) |
        (options.use_precision_correction << 3) | (options.use_eligibility_history << 4) |
        (options.use_rg_pruning << 5) | (options.use_percolation_pruning << 6) |
        (options.use_tempo_pruning << 7) | (options.use_phase_gain_schedule << 8);
    if (pruning_variant) salt ^= mix_search_salt(0x184ecab739ULL + pruning_variant);
    return salt;
}

void SearchWorker::set_count_shared_nodes(bool shared) {
    if (!shared) flush_nodes();
    count_shared_nodes_ = shared;
    pending_nodes_ = 0;
}

void SearchWorker::configure_replica_temp(std::size_t worker_count) {
    replica_temp_ = {};
    if (!options_.use_replica_tempering || worker_count < 2 || worker_index_ == 0) return;
    if (worker_count == 2) {
        // 2T: 主ワーカー(Baseline) + 補助ワーカー(穏やかな Warm 障壁緩和)
        replica_temp_ = {/*lmr_delta=*/-160, /*rfp_scale=*/270, /*lmp_scale=*/288,
                         /*see_scale=*/288, /*null_red_adj=*/0, /*asp_extra=*/15, /*temp_band=*/1};
        return;
    }
    const std::size_t slot = worker_index_ % 4;
    if (slot == 1) {
        // Cold+: わずかにシャープな深掘り担当（TT の深い境界強化）
        replica_temp_ = {/*lmr_delta=*/96, /*rfp_scale=*/244, /*lmp_scale=*/240,
                         /*see_scale=*/256, /*null_red_adj=*/0, /*asp_extra=*/0, /*temp_band=*/-1};
    } else if (slot == 2) {
        // Baseline 補助: 標準温度で探索速度・深さスケーリングを維持
        replica_temp_ = {/*lmr_delta=*/0, /*rfp_scale=*/256, /*lmp_scale=*/256,
                         /*see_scale=*/256, /*null_red_adj=*/0, /*asp_extra=*/10, /*temp_band=*/0};
    } else {
        // Warm/Hot (4本中1本だけ): 探索深さを壊さない穏やかな障壁緩和で別谷を探索
        replica_temp_ = {/*lmr_delta=*/-192, /*rfp_scale=*/274, /*lmp_scale=*/296,
                         /*see_scale=*/296, /*null_red_adj=*/0, /*asp_extra=*/25, /*temp_band=*/1};
    }
}

void SearchWorker::publish_replica_discovery(const Position& root, const Move& move, int score, int depth) {
    if (!options_.use_replica_tempering || !shared_ || replica_temp_.temp_band <= 0 || !move.is_valid()) return;
    const int main_score = shared_->main_best_score.load(std::memory_order_relaxed);
    const int main_depth = shared_->main_completed_depth.load(std::memory_order_relaxed);
    const std::uint32_t main_bits = shared_->main_best_move_bits.load(std::memory_order_relaxed);
    const std::uint32_t my_bits = encode_move(move);
    // 浅い深さの水平線ノイズで主ワーカーを汚染しないよう、主ワーカーと同等以上の深さ（main_depth - 1 以上）を要求する。
    const bool depth_ok = (depth >= 6 && depth >= main_depth - 1);
    const bool better_valley = (score >= kMateThreshold) ||
                               (depth_ok && main_score > -kInfinity && my_bits != main_bits &&
                                score >= main_score + 25);
    if (!better_valley) return;

    // 発見した谷の PV 鎖（最大 6 手）を抽出して共有チャネルへ公開する。
    std::array<Move, 6> pv_moves{};
    std::array<Color, 6> pv_colors{};
    int pv_len = 0;
    Position pos = root;
    Move cur = move;
    for (int i = 0; i < 6; ++i) {
        if (!cur.is_valid() || !pos.is_legal_move(cur)) break;
        pv_moves[i] = cur;
        pv_colors[i] = pos.side_to_move();
        ++pv_len;
        pos.do_move(cur);
        TTEntry entry;
        if (!tt_->probe(tt_key(pos), entry)) break;
        cur = entry.best_move;
    }

    auto& disc = shared_->replica_discovery;
    std::lock_guard<std::mutex> lock(disc.mutex);
    if (score > disc.score || (score == disc.score && depth > disc.depth)) {
        disc.root_move = move;
        disc.score = score;
        disc.depth = depth;
        disc.pv_moves = pv_moves;
        disc.pv_colors = pv_colors;
        disc.pv_len = pv_len;
        disc.seq.fetch_add(1, std::memory_order_release);
    }
}

void SearchWorker::consume_replica_discovery(const Position& root) {
    if (!options_.use_replica_tempering || !shared_ || replica_temp_.temp_band > 0) return;
    auto& disc = shared_->replica_discovery;
    const std::uint64_t seq = disc.seq.load(std::memory_order_acquire);
    if (seq == seen_replica_seq_) return;

    Move hint;
    std::array<Move, 6> pv_moves{};
    std::array<Color, 6> pv_colors{};
    int pv_len = 0;
    {
        std::lock_guard<std::mutex> lock(disc.mutex);
        seen_replica_seq_ = disc.seq.load(std::memory_order_relaxed);
        hint = disc.root_move;
        pv_moves = disc.pv_moves;
        pv_colors = disc.pv_colors;
        pv_len = disc.pv_len;
    }
    if (!hint.is_valid()) return;
    replica_hint_move_ = hint;
    // レプリカ交換: 同等深さで優位と確認された谷の PV 鎖を低温側の履歴へ穏やかに注入する。
    const std::uint64_t pkey = root.pawn_key();
    for (int i = 0; i < pv_len; ++i) {
        const Move& m = pv_moves[i];
        if (!m.is_valid()) break;
        const int bonus = std::max(200, 700 - i * 100);
        record_history(pv_colors[i], pkey, m, bonus, std::min(i, 3));
    }
}

void SearchWorker::set_mate_probe_limits(std::uint64_t node_limit, int time_limit_ms) {
    mate_probe_node_limit_ = node_limit;
    mate_probe_time_limit_ms_ = time_limit_ms;
}

void SearchWorker::clear_mate_probe() {
    // 事前確認の局所的な打ち切りは、本探索への停止要求ではない。
    mate_probe_node_limit_ = 0;
    mate_probe_time_limit_ms_ = 0;
    aborted_ = false;
}

void SearchWorker::set_mate_cutoff(const std::atomic_size_t* cutoff, std::size_t index) {
    mate_cutoff_ = cutoff;
    mate_index_ = index;
}

void SearchWorker::begin_sampling(const Position& root, std::size_t limit, std::uint64_t seed) {
    sample_state_ = std::make_unique<SampleState>();
    sample_state_->root = root;
    sample_state_->limit = std::clamp<std::size_t>(limit, 1, 1024);
    sample_state_->rng.seed(seed);
}

EvaluationSamples SearchWorker::end_sampling() {
    if (!sample_state_) return {};
    EvaluationSamples result = std::move(sample_state_->result);
    sample_state_.reset();
    return result;
}

QsearchResult SearchWorker::trace_quiescence(const Position& root, int max_qply) {
    qsearch_trace_ = std::make_unique<QsearchTrace>();
    qsearch_trace_->max_qply = std::clamp(max_qply, 0, kMaxQuiescencePly);
    struct Cleanup {
        SearchWorker& worker;
        ~Cleanup() { worker.qsearch_trace_.reset(); }
    } cleanup{*this};
    Position work = root;
    eval_.refresh(work, 0);
    QsearchResult result;
    result.score_cp = quiescence<true>(work, 0, -kInfinity, kInfinity);
    result.nodes = current_nodes();
    Position leaf = root;
    bool legal = true;
    for (const Move& move : qsearch_trace_->pv[0]) {
        const auto usi = leaf.move_to_usi(move);
        if (!leaf.apply_usi_move(usi)) { legal = false; break; }
        result.pv.push_back(usi);
    }
    result.leaf_sfen = leaf.to_sfen();
    result.leaf_score_cp = evaluate_position(leaf);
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



void SearchWorker::sample_qsearch_position(const Position& position, int score, int ply) {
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

void SearchWorker::count_node() {
    ++nodes_;
    if (count_shared_nodes_) {
        ++pending_nodes_;
        // Flush every node only under strict low-budget / strength-limit constraints;
        // otherwise batch 64 nodes to eliminate atomic cache-line contention across threads.
        const bool exact_nodes = options_.limit_strength ||
                                 (options_.node_limit > 0 && options_.node_limit <= 4096);
        if (exact_nodes || pending_nodes_ >= 64) flush_nodes();
    }
}

void SearchWorker::flush_nodes() {
    if (count_shared_nodes_ && pending_nodes_ != 0) {
        shared_->nodes.fetch_add(pending_nodes_, std::memory_order_relaxed);
        pending_nodes_ = 0;
    }
}

std::uint64_t SearchWorker::current_nodes() const {
    if (count_shared_nodes_) {
        return shared_->nodes.load(std::memory_order_relaxed) + pending_nodes_;
    }
    return nodes_;
}

void SearchWorker::begin_root_move(const Position& root, const Move& move, std::size_t index) {
    current_move_ = root.move_to_usi(move);
    current_move_number_ = static_cast<int>(index) + 1;
    current_path_[0] = move;
    current_quiet_[0] = (root.piece_at(move.to) == 0 && !move.promote);
    pawn_keys_[0] = root.pawn_key();
    current_ply_ = 1;
    publish_line();
}

void SearchWorker::publish_line(bool idle) {
    if (idle) {
        current_ply_ = 0;
        current_move_.clear();
        current_move_number_ = 0;
    }
    SearchProgress* progress = shared_->progress;
    if (!options_.show_currline || !progress) return;
    std::string line;
    if (!idle) {
        std::vector<Move> moves;
        for (int ply = 0; ply < current_ply_ && ply < kMaxDepth; ++ply) {
            // null move より先は実局面の合法手順ではないので通知しない。
            if (!current_path_[ply].is_valid()) break;
            moves.push_back(current_path_[ply]);
        }
        line = format_pv(progress->root, moves);
    }
    std::lock_guard<std::mutex> lock(progress->mutex);
    progress->lines[worker_index_] = std::move(line);
}

void SearchWorker::record_refutation(const Position& root, const Move& move, int depth, std::size_t index) {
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
        info.cpuload_permille = capacity <= 0 ? 0 : static_cast<int>(std::clamp(
            (cpu_now - progress.cpu_start) * 1000000.0 / capacity, 0.0, 1000.0));
    }
    std::lock_guard<std::mutex> lock(progress.mutex);
    if (details) {
        if (options_.show_currline) info.current_lines = progress.lines;
        if (options_.show_refutations) info.refutations = progress.refutations;
    }
    progress.callback(info);
}

// Stages are generated only when the preceding stage did not cut off:
// validated TT move, winning/equal captures and promotions, quiets, losing captures.
class SearchWorker::MovePicker {
public:
    MovePicker(SearchWorker& search, const Position& position, int ply, const Move& tt, bool in_check,
               Position::CheckInfo* check_info = nullptr, bool* check_info_ready = nullptr)
        : search_(search), position_(position), ply_(ply), tt_(tt), in_check_(in_check),
          check_info_(check_info), check_info_ready_(check_info_ready) {
        search_.buffers_[ply_].bad_captures.clear();
        if (in_check_) {
            auto& moves = search_.buffers_[ply_].moves;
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
                    const auto& moves = search_.buffers_[ply_].moves;
                    for (const Move& m : moves) {
                        if (m == tt_) { tt_legal = true; break; }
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
                        position_.prepare_check_info(*check_info_);
                        *check_info_ready_ = true;
                    }
                    while (index_ < buffer_->size()) {
                        const auto item = (*buffer_)[index_++];
                        const bool is_chk = check_info_
                            ? position_.gives_check(item.move, *check_info_)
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
            auto& moves = search_.buffers_[ply_].moves;
            auto& bad = search_.buffers_[ply_].bad_captures;
            switch (stage_++) {
                case 1: {
                    if (!(in_check_ && evasions_ready_)) {
                        position_.generate_quiescence_moves(moves);
                    }
                    auto& ordered = search_.fill_scored_moves(position_, moves, ply_, tt_);
                    std::size_t write = 0;
                    for (std::size_t i = 0; i < ordered.size(); ++i) {
                        const auto& item = ordered[i];
                        if (item.move == tt_) continue;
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
                            if ((m == tt_) || position_.piece_at(m.to) != 0 || m.promote) continue;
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
                            if (ordered[i].move == tt_) continue;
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
    SearchWorker& search_;
    const Position& position_;
    int ply_;
    Move tt_;
    bool in_check_;
    Position::CheckInfo* check_info_ = nullptr;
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

int SearchWorker::negamax(Position& position, int depth, int ply, int alpha, int beta,
                    bool allow_null, bool cut_node, Move excluded_move) {
    current_ply_ = ply;
    seldepth_ = std::max(seldepth_, ply);
    if (should_stop()) { aborted_ = true; return 0; }
    const SearchParams& params = eval_.params();
    bool repeated_in_history = false;
    const auto terminal = position.search_terminal_status(ply, repeated_in_history);
    if (terminal.is_terminal()) {
        if (terminal.reason == TerminalReason::Repetition ||
            terminal.reason == TerminalReason::PerpetualCheck) {
            repetition_hit_ = true;
        }
        return terminal_score(terminal, ply);
    }
    if (ply >= kMaxDepth) return eval_.evaluate(position, ply);
    if (depth <= 0) return quiescence<false>(position, ply, alpha, beta);

    count_node();
    const bool in_check = position.side_to_move_in_check();
    const bool pv_node = beta - alpha > 1;
    const bool has_excluded = excluded_move.is_valid();
    // No continuation can win sooner than the next ply, or lose before this one.
    alpha = std::max(alpha, -kMateScore + ply);
    beta = std::min(beta, kMateScore - ply - 1);
    if (alpha >= beta) return alpha;
    const int original_alpha = alpha;
    const std::uint64_t key = tt_key(position, repeated_in_history);
    Move tt_move;
    TTEntry tt;
    bool tt_hit = false;
    int tt_score = 0;
    if (!has_excluded && tt_->probe(key, tt)) {
        tt_hit = true;
        tt_move = tt.best_move;
        tt_score = score_from_tt(tt.score, ply);
        if (!pv_node && tt.depth >= depth && (tt.bound == BoundType::Exact ||
            (tt.bound == BoundType::Lower && tt_score >= beta) ||
            (tt.bound == BoundType::Upper && tt_score <= alpha))) return tt_score;
    }
    // A different history may suggest an ordering move, never a score/bound.
    if (!has_excluded && !tt_move.is_valid() && options_.use_move_hints)
        tt_move = tt_->probe_move(hint_key(position));

    const bool tt_pv = pv_node || (tt_hit && tt.tt_pv);

    // Internal iterative reduction: reduce nodes without a strong TT move to build ordering faster.
    if (!has_excluded && !in_check && iteration_depth_ >= kFullPruningIteration &&
        ((!tt_move.is_valid() && depth >= (pv_node || cut_node ? 3 : 4)) ||
         (cut_node && depth >= 7 && tt_hit && tt.depth + 4 <= depth))) {
        --depth;
    } else if (!has_excluded && !tt_move.is_valid() && !in_check && depth >= 4) {
        --depth;
    }

    int rg_beta = 0;
    const bool use_rg_node = options_.use_rg_pruning && eval_.has_rg_head() && !in_check;
    const int raw_static_eval = in_check
        ? kTtNoEval
        : ((!use_rg_node && tt_hit && tt.static_eval != kTtNoEval && !policy_.exact_static_eval && ply > 0)
               ? tt.static_eval
               : eval_.evaluate(position, ply, use_rg_node ? &rg_beta : nullptr));
    const int abs_rg_beta = std::abs(rg_beta);
    const bool rg_fixed_point = use_rg_node && abs_rg_beta <= 35;
    const bool rg_strong_flow = use_rg_node && abs_rg_beta >= 110;
    int max_percolation = -1;
    if (options_.use_percolation_pruning && !pv_node && !in_check && depth >= 2 && depth <= 8) {
        const int p_stm = percolation::king_percolation_pressure(position, position.side_to_move());
        const int p_opp = percolation::king_percolation_pressure(position, opposite(position.side_to_move()));
        max_percolation = std::max(p_stm, p_opp);
    }
    const bool perc_critical = max_percolation >= 8;
    const bool perc_insulated = (max_percolation >= 0 && max_percolation <= 1);
    const bool phase_gain_active = options_.use_phase_gain_schedule && iteration_depth_ >= 11;
    const int phase_bkt = phase_gain_active ? nnue_features::v3_bucket_of(position) : 3;
    const bool phase_mid_quiet = phase_gain_active && (phase_bkt <= 2);
    const bool phase_endgame_sharp = phase_gain_active && (phase_bkt >= 5);
    int tempo_shadow_cp = 0;
    bool has_tempo_shadow = false;
    int precision_rfp_scale = 256;
    const int corrected_eval = (in_check || !policy_.apply_eval_correction)
        ? raw_static_eval
        : std::clamp(raw_static_eval + eval_correction(position, ply, &precision_rfp_scale),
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
    if (options_.use_tempo_pruning && eval_.is_nnue_v3() && !pv_node && !in_check && depth >= 2 && depth <= 8 &&
        std::abs(beta) < kDecisiveThreshold && std::abs(eval) < kDecisiveThreshold &&
        eval >= beta - 1400) {
        const int opp_eval = eval_.evaluate_flipped(position, ply);
        tempo_shadow_cp = (raw_static_eval + opp_eval) / 2;
        has_tempo_shadow = true;
    }
    const bool tempo_high = has_tempo_shadow && tempo_shadow_cp >= 180;
    const bool tempo_low = has_tempo_shadow && tempo_shadow_cp <= 45;
    if (!has_excluded && options_.use_reverse_futility && !pv_node && !in_check && depth <= 8 &&
        std::abs(beta) < kDecisiveThreshold && std::abs(eval) < kDecisiveThreshold) {
        int rfp_margin = params.rfp_per_depth * depth + params.rfp_base -
                         (improving ? params.rfp_improving : 0) + (tt_pv ? params.rfp_tt_pv : 0);
        if (options_.use_precision_correction && precision_rfp_scale != 256) {
            rfp_margin = (rfp_margin * precision_rfp_scale) / 256;
        }
        if (replica_temp_.rfp_scale != 256) {
            rfp_margin = (rfp_margin * replica_temp_.rfp_scale) / 256;
        }
        if (rg_fixed_point) {
            rfp_margin = (rfp_margin * 224) / 256;  // RG固定点: スケール不変なので -12.5% 締めて深く潜る
        } else if (rg_strong_flow) {
            rfp_margin = (rfp_margin * 300) / 256;  // 強RGフロー: 浅深乖離が大きいので +17% 保護
        }
        if (perc_critical) {
            rfp_margin = (rfp_margin * 296) / 256;  // 浸透臨界（囲い決壊接近）: +15.6% 保護
        } else if (perc_insulated) {
            rfp_margin = (rfp_margin * 232) / 256;  // 完全断熱相（安全駒組み）: -9.4% 締めて深く潜る
        }
        if (tempo_high) {
            rfp_margin = (rfp_margin * 294) / 256;  // 高テンポ価格（中盤の仕掛け急所）: +14.8% 保護
        } else if (tempo_low) {
            rfp_margin = (rfp_margin * 226) / 256;  // 低テンポ価格（膠着・待機局面）: -11.7% 締める
        }
        if (phase_mid_quiet) {
            rfp_margin = (rfp_margin * 232) / 256;  // 序中盤ゲインスケジュール: -9.4% 締めて深さを稼ぐ
        } else if (phase_endgame_sharp) {
            rfp_margin = (rfp_margin * 276) / 256;  // 終盤寄せ合い保護: +7.8%
        }
        if (eval - rfp_margin >= beta) {
            return (eval + beta) / 2;
        }
    }

    // Fast bounded in-search 1/3-ply mate check at depth 1 when enemy king zone is under attack.
    if (!has_excluded && !in_check && ply > 0 && depth == 1 && policy_.probe_mate3) {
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
        eval + params.razor_base + params.razor_per_depth * depth <= alpha) {
        const int qscore = quiescence<false>(position, ply, alpha, alpha + 1);
        if (aborted_) return 0;
        if (qscore <= alpha) return qscore;
    }

    // Null move pruning with adaptive reduction and deep verification.
    bool mate_threat = false;
    if (!has_excluded && options_.use_null_move && allow_null && !pv_node && !in_check && depth >= 3 &&
        std::abs(beta) < kDecisiveThreshold && eval >= beta &&
        !(tt_hit && tt.depth >= std::max(1, depth - 4) && tt.bound == BoundType::Upper && tt_score < beta) &&
        position.has_non_pawn_material(position.side_to_move())) {
        current_path_[ply] = Move{};
        current_quiet_[ply] = false;
        position.make_search_null_move();
        eval_.push_null(ply);
        const int tempo_nmp_adj = tempo_high ? -1 : ((tempo_low && eval - beta >= 250) ? 1 : 0);
        const int reduction = std::max(1, kNullMoveBaseReduction + depth / 3 +
                                          std::min(3, (eval - beta) / params.null_reduction_divisor) +
                                          replica_temp_.null_red_adj - (perc_critical ? 1 : 0) + tempo_nmp_adj);
        int score = -negamax(position, depth - 1 - reduction, ply + 1, -beta, -beta + 1, false, !cut_node);
        position.unmake_search_null_move();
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
        const int probcut_beta = std::min(beta + params.probcut_margin, kDecisiveThreshold - 1);
        if (!(tt_hit && tt.depth >= depth - 3 && tt.bound != BoundType::Lower && tt_score < probcut_beta)) {
            const int see_threshold = std::max(0, probcut_beta - corrected_eval);
            auto& pc_moves = buffers_[ply].moves;
            position.generate_quiescence_moves(pc_moves);
            auto& pc_scored = buffers_[ply].ordered;
            pc_scored.clear();
            const Color pc_mover = position.side_to_move();
            for (const Move& m : pc_moves) {
                const int cap = position.piece_at(m.to);
                const int max_gain = (cap != 0 ? (piece_value(piece_type(cap)) + piece_value(unpromote(piece_type(cap)))) : 0) +
                                     (m.promote ? (piece_value(promote(m.piece)) - piece_value(m.piece)) : 0);
                if (max_gain < see_threshold) continue;
                const int see = position.static_exchange_eval(m);
                if (see < see_threshold) continue;
                const int sc = ((m == tt_move) ? 4000000 : 0) + 16 * max_gain + see +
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
                MoveUndo undo;
                position.make_search_move(cand.move, undo);
                eval_.push_move(position, cand.move, undo.captured, ply);
                int score = -quiescence<false>(position, ply + 1, -probcut_beta, -probcut_beta + 1);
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
    Position::CheckInfo check_info;
    bool check_info_ready = false;
    MovePicker picker(*this, position, ply, tt_move, in_check, &check_info, &check_info_ready);
    auto& tried_quiets = buffers_[ply].tried_quiets;
    auto& tried_captures = buffers_[ply].tried_captures;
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
        if (has_excluded && (move == excluded_move)) continue;
        const int move_see = selected->see;
        const int captured = position.piece_at(move.to);
        const bool quiet_candidate = captured == 0 && !move.promote;
        const int history = selected->history;

        // Forward pruning of unpromising moves at non-PV nodes (true LMR-depth calibrated for Shogi).
        const bool is_special_quiet = quiet_candidate && ply < kMaxDepth &&
            ((move == killer_moves_[ply][0]) ||
             (move == killer_moves_[ply][1]) ||
             (move == countermove));
        const int raw_lmr = (iteration_depth_ >= kFullPruningIteration)
            ? lmr[std::min(depth, 63)][std::min<std::size_t>(index, 255)]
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
            if (move.drop && (move.piece == PieceType::Bishop || move.piece == PieceType::Rook)) full_lmr_r -= 512;
            full_lmr_r -= std::clamp(history >= 0 ? (history / 8) : (history / 4), -2560, 2560);
            if (replica_temp_.lmr_delta != 0) full_lmr_r += replica_temp_.lmr_delta;
            if (rg_fixed_point) full_lmr_r += 256;
            else if (rg_strong_flow) full_lmr_r -= 256;
            if (phase_mid_quiet && !pv_node) full_lmr_r += 256;
            else if (phase_endgame_sharp) full_lmr_r -= 256;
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

        if (!pv_node && !in_check && best_score > -kDecisiveThreshold && index > 0 && move != tt_move) {
            if (quiet_candidate) {
                int lmp_limit = (iteration_depth_ < kFullPruningIteration)
                    ? ((worsening ? 5 : 8) + depth * depth * (worsening ? 2 : 3))
                    : ((3 + depth * depth) / ((improving || mate_threat) ? 1 : 2));
                if (replica_temp_.lmp_scale != 256) {
                    lmp_limit = std::max(2, (lmp_limit * replica_temp_.lmp_scale) / 256);
                }
                const bool lmp_prune = quiet_count >= lmp_limit;
                const bool futility_prune = !mate_threat && options_.use_reverse_futility &&
                    std::abs(alpha) < kDecisiveThreshold &&
                    ((iteration_depth_ < kFullPruningIteration)
                         ? (depth <= 4 && eval + 140 + 130 * depth <= alpha)
                         : (lmr_depth <= 7 &&
                            eval + params.futility_base + params.futility_per_depth * lmr_depth <= alpha));
                const bool mono_futility = iteration_depth_ >= kFullPruningIteration && !mate_threat &&
                    options_.use_reverse_futility && mono_lmr_depth <= 7 &&
                    std::abs(alpha) < kDecisiveThreshold && !is_special_quiet &&
                    eval + params.futility_base + params.futility_per_depth * mono_lmr_depth <= alpha;
                const bool history_prune = iteration_depth_ >= kFullPruningIteration && lmr_depth <= 5 && quiet_count >= 3 && history < -2000 * lmr_depth;
                if (lmp_prune || mono_futility) {
                    picker.skip_quiets();
                }
                if ((lmp_prune || futility_prune || history_prune) && !check_gives_check()) {
                    ++quiet_count;
                    continue;
                }
                const int quiet_see_margin =
                    ((params.quiet_see_base + params.quiet_see_per_depth2 * lmr_depth * lmr_depth) *
                     replica_temp_.see_scale) / 256;
                if (lmr_depth <= 7 && !check_gives_check() &&
                    position.static_exchange_eval(move) < -quiet_see_margin) {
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
                    if (eval + cap_gain + params.capture_futility_base + params.capture_futility_per_depth * depth <= alpha &&
                        !check_gives_check()) {
                        continue;
                    }
                }
                const int cap_see_margin = (params.capture_see_per_depth * depth * replica_temp_.see_scale) / 256;
                if (depth <= 7 && move_see < -cap_see_margin && !check_gives_check()) {
                    continue;
                }
            }
        } else if (!pv_node && in_check && !mate_threat && best_score > -kDecisiveThreshold && index > 0 &&
                   move != tt_move && move.piece != PieceType::King && depth <= 5 &&
                   move_see < -params.capture_see_per_depth * depth && !check_gives_check()) {
            continue;
        }

        // Single-evasion and singular extensions.
        int extension = 0;
        if (picker.is_single_evasion() && !has_excluded && ply > 0 &&
            ply < 2 * iteration_depth_ && ply < kMaxDepth - 4) {
            extension = 1;
        } else if (!has_excluded && ply > 0 && depth >= (iteration_depth_ >= 6 ? 6 : 7) &&
            tt_hit && (move == tt_move) &&
            tt.depth >= depth - 3 && tt.bound != BoundType::Upper &&
            std::abs(tt_score) < kDecisiveThreshold && ply < 2 * iteration_depth_ && ply < kMaxDepth - 4) {
            const int singular_beta = std::max(tt_score - params.singular_margin_per_depth * depth, -kDecisiveThreshold + 1);
            const int singular_depth = (depth - 1) / 2;
            const int saved_static = static_evals_[ply];
            const int se_score = negamax(position, singular_depth, ply, singular_beta - 1, singular_beta,
                                         false, cut_node, tt_move);
            static_evals_[ply] = saved_static;
            picker.invalidate_evasions();
            buffers_[ply].bad_captures.clear();
            tried_quiets.clear();
            tried_captures.clear();
            if (aborted_) return 0;
            if (se_score < singular_beta) {
                extension = 1;
                if (!pv_node && depth >= 8 && se_score < singular_beta - params.double_extension_margin && ply < iteration_depth_) {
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
        MoveUndo undo;
        position.make_search_move(move, undo);
        tt_->prefetch(tt_key(position));
        eval_.push_move(position, move, undo.captured, ply);
        const bool gives_check = pre_gives_check;
        const bool quiet = quiet_candidate && !gives_check;

        const int new_depth = depth - 1 + extension;
        int reduction = 0;
        if (iteration_depth_ >= kFullPruningIteration && depth >= 2 && index >= (pv_node ? 2U : 1U) && move != tt_move) {
            if (quiet && !in_check) {
                if (depth >= 3 || (iteration_depth_ >= kFullPruningIteration && !pv_node && index >= 2)) {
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
                const bool do_deeper = iteration_depth_ >= kFullPruningIteration &&
                    score > best_score + params.deeper_research_margin + 12 * new_depth;
                const bool do_shallower = iteration_depth_ >= kFullPruningIteration && score < best_score + new_depth;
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
            if (options_.use_eligibility_history) {
                // 三因子シナプス可塑性（適格度トレース）: 予想外の優位獲得・詰みを導いた 2/4 手前の自分の静かな布石手を遡及強化。
                const int td_err = (in_check || corrected_eval == kTtNoEval) ? 160 : (best_score - corrected_eval);
                if (td_err >= 80 || best_score >= kDecisiveThreshold) {
                    if (ply >= 2 && current_path_[ply - 2].is_valid() && current_quiet_[ply - 2]) {
                        record_history(mover, pawn_keys_[ply - 2], current_path_[ply - 2], bonus / 3, ply - 2);
                    }
                    if (ply >= 4 && td_err >= 160 && current_path_[ply - 4].is_valid() && current_quiet_[ply - 4]) {
                        record_history(mover, pawn_keys_[ply - 4], current_path_[ply - 4], bonus / 6, ply - 4);
                    }
                }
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
    if (!has_excluded && options_.use_eligibility_history && best_score <= original_alpha && depth >= 3 &&
        ply >= 2 && !in_check && corrected_eval != kTtNoEval && corrected_eval - best_score >= 160 &&
        current_path_[ply - 2].is_valid() && current_quiet_[ply - 2]) {
        const int fail_low_pen = std::min(600, depth * depth * 8 + depth * 12);
        record_history(mover, pawn_keys_[ply - 2], current_path_[ply - 2], -fail_low_pen, ply - 2);
    }
    const bool history_dependent_score = child_saw_repetition &&
        (best_score == 0 || (std::abs(best_score) >= kDecisiveThreshold && std::abs(best_score) < kMateThreshold));
    if (!has_excluded && !in_check && depth >= 1 && iteration_depth_ >= kFullPruningIteration &&
        policy_.learn_eval_correction &&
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
        tt_->store_move(hint_key(position), tt_store_move, depth, tt_generation_);
    return best_score;
}

bool SearchWorker::mate_in_one(Position& position, Move* mating_move, std::vector<Move>* checks_buffer) {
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
        MoveUndo undo;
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

int SearchWorker::mate_in_three(Position& position, int ply, Move* mating_move) {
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
            MoveUndo su;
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
                MoveUndo su;
                position.make_search_move(move, su);
                bool dummy = false;
                bool sound = !position.search_terminal_status(ply + 1, dummy).is_terminal();
                if (sound) {
                    for (const Move& ev : mate3_evasions_) {
                        MoveUndo esu;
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

template <bool Trace>
int SearchWorker::quiescence(Position& position, int ply, int alpha, int beta, int qply) {
    if constexpr (Trace) qsearch_trace_->pv[ply].clear();
    current_ply_ = ply;
    seldepth_ = std::max(seldepth_, ply);
    if (should_stop()) { aborted_ = true; return 0; }
    count_node();
    bool repeated_in_history = false;
    const auto terminal = Trace ? position.terminal_status()
                                : position.search_terminal_status(ply, repeated_in_history);
    if (terminal.is_terminal()) return terminal_score(terminal, ply);
    if (ply >= kMaxDepth) {
        if constexpr (Trace) qsearch_trace_->horizon_reached = true;
        return eval_.evaluate(position, ply);
    }
    const bool in_check = position.side_to_move_in_check();
    const bool pv_node = beta - alpha > 1;
    const int tt_depth = (in_check || qply == 0) ? 0 : -1;
    const auto key = tt_key(position, repeated_in_history);
    const int original_alpha = alpha;
    TTEntry tt;
    Move tt_move;
    bool tt_hit = false;
    int tt_score = 0;
    if (!Trace && tt_->probe(key, tt)) {
        tt_hit = true;
        tt_move = tt.best_move;
        tt_score = score_from_tt(tt.score, ply);
        if (!pv_node && tt.depth >= tt_depth &&
            (tt.bound == BoundType::Exact || (tt.bound == BoundType::Lower && tt_score >= beta) ||
             (tt.bound == BoundType::Upper && tt_score <= alpha))) return tt_score;
    }
    const int raw_qeval = in_check
        ? kTtNoEval
        : ((tt_hit && tt.static_eval != kTtNoEval && !Trace && !policy_.exact_static_eval && ply > 0)
               ? tt.static_eval
               : eval_.evaluate(position, ply));
    const int static_eval = (in_check || Trace || !policy_.apply_eval_correction)
        ? raw_qeval
        : std::clamp(raw_qeval + eval_correction(position, ply),
                     -kDecisiveThreshold + 1, kDecisiveThreshold - 1);
    int stand_pat = static_eval;
    if (!in_check && !Trace && !policy_.exact_static_eval && tt_hit && std::abs(tt_score) < kDecisiveThreshold) {
        if ((tt.bound == BoundType::Exact && tt.depth >= tt_depth) ||
            (tt.bound == BoundType::Lower && tt_score > stand_pat) ||
            (tt.bound == BoundType::Upper && tt.depth >= tt_depth && tt_score < stand_pat)) {
            stand_pat = tt_score;
        }
    }
    bool checks_generated = false;
    auto& checks = buffers_[ply].checks;
    if (qply == 0 && (Trace || in_check || stand_pat < beta || beta >= kDecisiveThreshold)) {
        checks_generated = true;
        Move mate;
        if (mate_in_one(position, &mate, &checks)) {
            const int score = kMateScore - ply - 1;
            if constexpr (Trace) qsearch_trace_->pv[ply] = {mate};
            else store_tt(key, 0, ply, score, -kInfinity, kInfinity, mate);
            return score;
        }
        if (aborted_) return 0;
    }
    if (qply >= (Trace ? qsearch_trace_->max_qply : kMaxQuiescencePly)) {
        if constexpr (Trace) qsearch_trace_->horizon_reached = true;
        if (!in_check) return stand_pat;
        auto& evasions = buffers_[ply].moves;
        position.generate_search_legal_moves(evasions);
        if (evasions.empty()) return -kMateScore + ply;
        int best = -kInfinity;
        for (const Move move : evasions) {
            if (should_stop()) { aborted_ = true; return 0; }
            count_node();
            MoveUndo undo;
            position.make_search_move(move, undo);
            eval_.push_move(position, move, undo.captured, ply);
            const auto status = position.terminal_status();
            best = std::max(best, status.is_terminal() ? -terminal_score(status, ply + 1)
                                                     : -eval_.evaluate(position, ply + 1));
            position.unmake_search_move(move, undo);
        }
        return best;
    }
    if (!Trace && sample_state_ && !in_check) sample_qsearch_position(position, static_eval, ply);
    if (!in_check) {
        if (stand_pat >= beta) return stand_pat;
        alpha = std::max(alpha, stand_pat);
    }
    auto& moves = buffers_[ply].moves;
    position.generate_quiescence_moves(moves);
    if (!in_check && qply == 0 && (Trace || !options_.use_qsearch_pruning)) {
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
    Position::CheckInfo qcheck_info;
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
            position.prepare_check_info(qcheck_info);
            qcheck_info_ready = true;
        }
        const bool check = position.gives_check(move, qcheck_info);
        if (options_.use_qsearch_pruning && !in_check && (captured != 0 || move.promote)) {
            if (!check) {
                const int gain = (captured != 0
                                      ? piece_value(piece_type(captured)) + piece_value(unpromote(piece_type(captured)))
                                      : 0) +
                                 (move.promote ? piece_value(promote(move.piece)) - piece_value(move.piece) : 0);
                if (static_eval + gain + eval_.params().qsearch_futility_margin < alpha &&
                    std::abs(alpha) < kDecisiveThreshold) continue;
                if (position.static_exchange_eval(move) < 0) continue;
            } else if (!Trace && qply >= 2 && position.static_exchange_eval(move) < 0) {
                continue;
            }
        }
        if (options_.use_qsearch_pruning && !Trace && in_check && qply >= 1 &&
            tried_evasions > 0 && alpha > -kDecisiveThreshold && move.piece != PieceType::King && !check) {
            if (candidate.see < -100) continue;
        }
        ++tried_evasions;
        current_path_[ply] = move;
        current_quiet_[ply] = false;
        MoveUndo undo;
        position.make_search_move(move, undo);
        tt_->prefetch(tt_key(position));
        eval_.push_move(position, move, undo.captured, ply);
        const int score = -quiescence<Trace>(position, ply + 1, -beta, -alpha, qply + 1);
        position.unmake_search_move(move, undo);
        if (aborted_) return 0;
        if (score > alpha) {
            alpha = score;
            best_move = move;
            if constexpr (Trace) {
                qsearch_trace_->pv[ply] = {move};
                const auto& child_pv = qsearch_trace_->pv[ply + 1];
                qsearch_trace_->pv[ply].insert(qsearch_trace_->pv[ply].end(), child_pv.begin(), child_pv.end());
            }
        }
        if (alpha >= beta) break;
    }
    if constexpr (!Trace) {
        store_tt(key, tt_depth, ply, alpha, original_alpha, beta, best_move, raw_qeval,
                 pv_node && !options_.restrict_searchmoves);
    }
    return alpha;
}

bool SearchWorker::should_stop() {
    if (shared_->stop->load(std::memory_order_relaxed) ||
        (lazy_helper_ && shared_->helpers_stop.load(std::memory_order_relaxed))) {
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
        const int millis = time_.elapsed_ms();
        if (mate_probe_time_limit_ms_ > 0 && millis >= mate_probe_time_limit_ms_) return true;
        if (time_.hard_limit_reached()) return true;
        next_time_check_ = nodes_ + 128;
        if (options_.show_currline && millis >= next_line_ms_) {
            next_line_ms_ = millis + 100;
            publish_line();
        }
        SearchProgress* progress = shared_->progress;
        int next_ms = progress ? progress->next_ms.load(std::memory_order_relaxed) : 0;
        // 担当ワーカーが先に終了しても通知が続くよう、全ワーカーで送信時刻を共有する。
        if (progress && millis >= next_ms && progress->next_ms.compare_exchange_strong(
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

int SearchWorker::move_order_score(const Position& position,
                             const Move& move,
                             int ply,
                             const Move& tt_move,
                             int* see_score) const {
    int score = 0;
    if (move == tt_move) {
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
        if (move == killer_moves_[ply][0]) {
            score += 90000;
        } else if (move == killer_moves_[ply][1]) {
            score += 80000;
        }
    }

    if (captured == 0 && !move.promote) {
        const Color mover = position.side_to_move();
        score += history_score(mover, position.pawn_key(), move) + continuation_score(mover, move, ply);
    }

    return score;
}

std::vector<OrderedMove> SearchWorker::score_moves(const Position& position,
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

void SearchWorker::order_mate_checks(const Position& position, const std::vector<Move>& checks,
                                     int ply, std::vector<OrderedMove>& out) const {
    out.clear();
    out.reserve(checks.size());
    const Color attacker = position.side_to_move();
    const int def_king_sq = position.find_king(opposite(attacker));
    const int king_row = def_king_sq >= 0 ? square_row(def_king_sq) : 0;
    const int king_col = def_king_sq >= 0 ? square_col(def_king_sq) : 0;
    const Move prev_move = (ply > 0 && ply <= kMaxDepth) ? current_path_[ply - 1] : Move{};
    const bool prev_was_non_king =
        prev_move.is_valid() && (prev_move.drop || prev_move.to != def_king_sq);

    for (const Move& move : checks) {
        int score = 0;
        if (def_king_sq >= 0) {
            const int cheb = std::max(std::abs(square_row(move.to) - king_row),
                                      std::abs(square_col(move.to) - king_col));
            if (cheb <= 1) score += 40;
            else if (move.drop && cheb >= 2) score -= 40 + 10 * (cheb - 2);
            else score -= 10 * cheb;
        }
        // 非玉因果鎖: 直前の玉方手（玉移動以外）が関与したマスを消費する王手を優先
        if (prev_was_non_king) {
            if (move.to == prev_move.to) score += 40;
            else if (!prev_move.drop &&
                     (move.to == prev_move.from || (!move.drop && move.from == prev_move.from))) {
                score += 20;
            }
        }
        if (!move.drop) {
            if (move.promote) score += 20;
            if (position.piece_at(move.to) != 0) score += 20;
        }
        out.push_back({move, score, 0, 0});
    }
    if (out.size() > 1) {
        std::sort(out.begin(), out.end(),
                  [](const OrderedMove& lhs, const OrderedMove& rhs) { return lhs.score > rhs.score; });
    }
}

void SearchWorker::order_mate_evasions(const Position& position, const std::vector<Move>& evasions,
                                       std::vector<OrderedMove>& out) const {
    out.clear();
    out.reserve(evasions.size());
    const int def_king_sq = position.find_king(position.side_to_move());
    for (const Move& move : evasions) {
        int score = 0;
        if (move.drop) {
            // 玉方の合駒: 攻方に渡して困らない安い駒（歩→香→…）から試し、早期カットオフを狙う
            const int kind = static_cast<int>(unpromote(move.piece)) - 1;
            score = 100 - kind * 12;
        } else {
            const bool is_capture = position.piece_at(move.to) != 0;
            const bool is_king = (def_king_sq >= 0 && move.from == def_king_sq);
            if (is_king) {
                score = is_capture ? 400 : 300;
            } else if (is_capture) {
                score = 350;
            } else {
                // 非捕獲移動合: 玉移動・捕獲より後、高価な合駒打ちより前
                score = 80;
            }
        }
        out.push_back({move, score, 0, 0});
    }
    if (out.size() > 1) {
        std::sort(out.begin(), out.end(),
                  [](const OrderedMove& lhs, const OrderedMove& rhs) { return lhs.score > rhs.score; });
    }
}

bool SearchWorker::find_forced_mate(const Position& position, int max_ply, std::vector<Move>& pv) {
    pv.clear();
    const int normalized_ply = std::max(1, max_ply | 1);
    Position work = position;
    return mate_search_attack(work, normalized_ply, 0, &pv);
}

bool SearchWorker::mate_search_attack(Position& position,
                                int remaining_ply, int ply,
                                std::vector<Move>* pv) {
    seldepth_ = std::max(seldepth_, ply);
    current_ply_ = ply;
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

    // 残り 1 手の末端は、すべての深さで退路フィルタ + !has_legal_move() の 1 手詰判定を使う。
    if (remaining_ply == 1) {
        Move mate;
        if (!mate_in_one(position, &mate, &buffers_[ply].checks)) return false;
        if (pv) *pv = {mate};
        return true;
    }

    auto& checking_moves = buffers_[ply].checks;
    position.generate_checking_moves(checking_moves);
    if (checking_moves.empty()) {
        return false;
    }

    auto& ordered_moves = buffers_[ply].ordered;
    order_mate_checks(position, checking_moves, ply, ordered_moves);
    for (std::size_t index = 0; index < ordered_moves.size(); ++index) {
        const Move& move = ordered_moves[index].move;
        current_path_[ply] = move;
        if (ply == 0) begin_root_move(position, move, index);
        MoveUndo undo;
        position.make_search_move(move, undo);
        std::vector<Move> defense_line;
        std::vector<Move>* next_pv = pv != nullptr ? &defense_line : nullptr;
        const bool mate = mate_search_defense(position, remaining_ply - 1, ply + 1, next_pv);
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

bool SearchWorker::mate_search_defense(Position& position,
                                 int remaining_ply, int ply,
                                 std::vector<Move>* pv) {
    seldepth_ = std::max(seldepth_, ply);
    current_ply_ = ply;
    if (should_stop()) {
        aborted_ = true;
        return false;
    }
    count_node();

    if (position.terminal_status().is_terminal()) return false;

    if (remaining_ply <= 0) {
        return !position.has_legal_move() && position.is_in_check(position.side_to_move());
    }

    auto& legal_moves = buffers_[ply].moves;
    position.generate_search_legal_moves(legal_moves);
    if (legal_moves.empty()) {
        return position.is_in_check(position.side_to_move());
    }

    auto& ordered_moves = buffers_[ply].ordered;
    order_mate_evasions(position, legal_moves, ordered_moves);

    Move selected_move;
    std::vector<Move> selected_line;
    std::size_t selected_length = 0;
    bool has_selected = false;

    for (const OrderedMove& ordered_move : ordered_moves) {
        const Move& move = ordered_move.move;
        current_path_[ply] = move;
        MoveUndo undo;
        position.make_search_move(move, undo);
        std::vector<Move> attack_line;
        std::vector<Move>* next_pv = pv != nullptr ? &attack_line : nullptr;
        const bool mate = mate_search_attack(position, remaining_ply - 1, ply + 1, next_pv);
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

void SearchWorker::record_killer(int ply, const Move& move) {
    if (ply >= kMaxDepth || (move == killer_moves_[ply][0])) {
        return;
    }
    killer_moves_[ply][1] = killer_moves_[ply][0];
    killer_moves_[ply][0] = move;
}

void SearchWorker::record_countermove(Color color, const Move& move, int ply) {
    if (ply <= 0 || !current_path_[ply - 1].is_valid()) return;
    const auto& prev = current_path_[ply - 1];
    hist_.countermoves[static_cast<int>(color)][static_cast<int>(prev.piece)][prev.to] = move;
}

Move SearchWorker::countermove_for(Color color, int ply) const {
    if (ply <= 0 || !current_path_[ply - 1].is_valid()) return Move{};
    const auto& prev = current_path_[ply - 1];
    return hist_.countermoves[static_cast<int>(color)][static_cast<int>(prev.piece)][prev.to];
}

std::size_t SearchWorker::continuation_bucket(Color color, int ply, int back) const {
    const auto& previous = current_path_[ply - back];
    const auto a = static_cast<unsigned>(previous.to * 64 + static_cast<int>(previous.piece) * 4 +
                                         (previous.drop ? 2 : 0) + static_cast<int>(color));
    return static_cast<std::size_t>((a * 0x9e3779b9U) >> 26) & (SearchHistories::kContBuckets - 1);
}

int SearchWorker::continuation_score(Color color, const Move& move, int ply) const {
    int total = 0;
    const std::size_t col = static_cast<std::size_t>(move.piece) * kSquareCount +
                            static_cast<std::size_t>(move.to);
    if (!hist_.continuation.empty()) {
        if (ply >= 1 && current_path_[ply - 1].is_valid()) {
            total += hist_.continuation[continuation_bucket(color, ply, 1) * SearchHistories::kContRowStride + col];
        }
        if (ply >= 2 && current_path_[ply - 2].is_valid()) {
            total += hist_.followup[continuation_bucket(color, ply, 2) * SearchHistories::kContRowStride + col];
        }
        if (ply >= 4 && current_path_[ply - 4].is_valid()) {
            total += hist_.followup4[continuation_bucket(color, ply, 4) * SearchHistories::kContRowStride + col] / 2;
        }
    }
    if (ply < 4) {
        total += hist_.low_ply_history[static_cast<int>(color)][ply][from_bucket(move)][move.to] * 2;
    }
    return total;
}

std::size_t SearchWorker::cont_corr_index(int ply) const {
    const auto& p1 = current_path_[ply - 1];
    const auto& p2 = current_path_[ply - 2];
    const auto a = static_cast<unsigned>(p1.to * 32 + static_cast<int>(p1.piece) * 2 + p1.drop);
    const auto b = static_cast<unsigned>(p2.to * 32 + static_cast<int>(p2.piece) * 2 + p2.drop);
    return ((a * 0x9e3779b9U) ^ (b * 0x85ebca6bU)) & (SearchHistories::kCorrSize - 1);
}

int SearchWorker::eval_correction(const Position& position, int ply, int* precision_rfp_scale) const {
    const int stm = static_cast<int>(position.side_to_move());
    const std::size_t p_idx = position.pawn_key() & (SearchHistories::kCorrSize - 1);
    const std::size_t nb_idx = position.non_pawn_key(Color::Black) & (SearchHistories::kCorrSize - 1);
    const std::size_t nw_idx = position.non_pawn_key(Color::White) & (SearchHistories::kCorrSize - 1);
    const int bk = position.find_king(Color::Black);
    const int wk = position.find_king(Color::White);
    const bool has_kings = bk >= 0 && wk >= 0;
    const std::size_t k_idx = has_kings ? static_cast<std::size_t>(bk * kSquareCount + wk) : 0;
    const bool has_cont = ply >= 2 && current_path_[ply - 1].is_valid() && current_path_[ply - 2].is_valid();
    const std::size_t c_idx = has_cont ? cont_corr_index(ply) : 0;
    const int max_corr = eval_.params().max_eval_correction;

    if (!options_.use_precision_correction) {
        int corr = hist_.pawn_corr[stm][p_idx] * 6 +
                   hist_.non_pawn_corr[stm][0][nb_idx] * 5 +
                   hist_.non_pawn_corr[stm][1][nw_idx] * 5;
        if (has_kings) corr += hist_.king_corr[stm][k_idx] * 6;
        if (has_cont) corr += hist_.cont_corr[stm][c_idx] * 4;
        return std::clamp(corr / 256, -max_corr, max_corr);
    }

    // 予測符号化（独立 SNR 信頼度ゲーティング）:
    // 各補正表が独立して「系統バイアス |μ| が残差ノイズ MAD を上回っているか（SNR）」に応じて
    // ゲインを [0.55, 1.25] の範囲で連続変調する（テーブル間の勝者総取りによる逆選択を防ぐ）。
    std::int64_t corr_scaled = 0;
    std::int64_t mad_sum = 0;
    int count = 0;
    auto add_gated = [&](std::int16_t mean16, std::uint16_t mad16, int struct_weight) {
        const std::int64_t abs_mean = std::abs(static_cast<std::int64_t>(mean16));
        const std::int64_t mad = std::max<std::int64_t>(64 * 16, static_cast<std::int64_t>(mad16));
        // snr_256 = 256 * |mean| / (|mean| + mad): ノイズ優勢なら ~0、系統バイアス明確なら ~200。
        const std::int64_t snr_256 = (abs_mean * 256) / (abs_mean + mad);
        // 未観測・中庸(snr≈64)でほぼ1.0(256)、高ノイズ低SNRで0.60(154)、高SNR系統バイアスで1.25(320)。
        const std::int64_t gain_256 = std::clamp<std::int64_t>(160 + (snr_256 * 3) / 2, 154, 320);
        corr_scaled += (static_cast<std::int64_t>(mean16) * struct_weight * gain_256) / 256;
        mad_sum += mad;
        ++count;
    };
    add_gated(hist_.pawn_corr[stm][p_idx], hist_.pawn_corr_mad[stm][p_idx], 6);
    add_gated(hist_.non_pawn_corr[stm][0][nb_idx], hist_.non_pawn_corr_mad[stm][0][nb_idx], 5);
    add_gated(hist_.non_pawn_corr[stm][1][nw_idx], hist_.non_pawn_corr_mad[stm][1][nw_idx], 5);
    if (has_kings) add_gated(hist_.king_corr[stm][k_idx], hist_.king_corr_mad[stm][k_idx], 6);
    if (has_cont) add_gated(hist_.cont_corr[stm][c_idx], hist_.cont_corr_mad[stm][c_idx], 4);

    if (precision_rfp_scale != nullptr && count > 0) {
        // 平均残差 MAD が基準(220*16)より低ければわずかに締め、高ければわずかに緩める（中立中心、穏やかな幅）。
        const std::int64_t avg_mad = mad_sum / count;
        constexpr std::int64_t kRefMad = SearchHistories::kInitCorrMad;
        const int adj = static_cast<int>(((avg_mad - kRefMad) * 24) / kRefMad);
        *precision_rfp_scale = std::clamp(256 + adj, 240, 276);
    }
    return std::clamp(static_cast<int>(corr_scaled / 256), -max_corr, max_corr);
}

void SearchWorker::update_correction(const Position& position, int ply, int depth, int diff) {
    const int stm = static_cast<int>(position.side_to_move());
    const int max_diff = eval_.params().max_eval_correction;
    const int clamped_diff = std::clamp(diff, -max_diff, max_diff);
    const int target = clamped_diff * 16;
    const int max_entry = max_diff * 16;
    const int weight = std::min(depth + 1, 16);
    const bool use_precision = options_.use_precision_correction;
    const int mad_weight = std::min(depth + 2, 20);
    auto update_entry = [&](std::int16_t& entry, std::uint16_t& mad) {
        if (use_precision) {
            const int surprise = std::min(std::abs(target - static_cast<int>(entry)), 600 * 16);
            const int next_mad = (static_cast<int>(mad) * (256 - mad_weight) + surprise * mad_weight) / 256;
            mad = static_cast<std::uint16_t>(std::clamp(next_mad, 48 * 16, 600 * 16));
        }
        const int next = (entry * (256 - weight) + target * weight) / 256;
        entry = static_cast<std::int16_t>(std::clamp(next, -max_entry, max_entry));
    };
    const std::size_t p_idx = position.pawn_key() & (SearchHistories::kCorrSize - 1);
    const std::size_t nb_idx = position.non_pawn_key(Color::Black) & (SearchHistories::kCorrSize - 1);
    const std::size_t nw_idx = position.non_pawn_key(Color::White) & (SearchHistories::kCorrSize - 1);
    update_entry(hist_.pawn_corr[stm][p_idx], hist_.pawn_corr_mad[stm][p_idx]);
    update_entry(hist_.non_pawn_corr[stm][0][nb_idx], hist_.non_pawn_corr_mad[stm][0][nb_idx]);
    update_entry(hist_.non_pawn_corr[stm][1][nw_idx], hist_.non_pawn_corr_mad[stm][1][nw_idx]);
    const int bk = position.find_king(Color::Black);
    const int wk = position.find_king(Color::White);
    if (bk >= 0 && wk >= 0) {
        const std::size_t k_idx = static_cast<std::size_t>(bk * kSquareCount + wk);
        update_entry(hist_.king_corr[stm][k_idx], hist_.king_corr_mad[stm][k_idx]);
    }
    if (ply >= 2 && current_path_[ply - 1].is_valid() && current_path_[ply - 2].is_valid()) {
        const std::size_t c_idx = cont_corr_index(ply);
        update_entry(hist_.cont_corr[stm][c_idx], hist_.cont_corr_mad[stm][c_idx]);
    }
}

void SearchWorker::record_history(Color color, std::uint64_t pawn_key, const Move& move, int bonus, int ply) {
    const auto update = [bonus](int value) { return value + bonus - value * std::abs(bonus) / 16384; };
    const int fb = from_bucket(move);
    const int c = static_cast<int>(color);
    const int pt = static_cast<int>(move.piece);
    int& value = hist_.history[c][fb][move.to];
    value = update(value);
    auto& p2 = hist_.piece_to_history[c][pt][move.to];
    p2 = static_cast<std::int16_t>(update(p2));
    if (!hist_.pawn_history.empty()) {
        const std::size_t pb = static_cast<std::size_t>(pawn_key & (SearchHistories::kPawnHistBuckets - 1));
        auto& ph = hist_.pawn_history[((pb * 2 + static_cast<std::size_t>(c)) * 15 +
                                  static_cast<std::size_t>(pt)) * kSquareCount +
                                 static_cast<std::size_t>(move.to)];
        ph = static_cast<std::int16_t>(update(ph));
    }
    if (ply < 4) {
        auto& lp = hist_.low_ply_history[c][ply][fb][move.to];
        lp = static_cast<std::int16_t>(update(lp));
    }
    if (!hist_.continuation.empty()) {
        const std::size_t col = static_cast<std::size_t>(pt) * kSquareCount +
                                static_cast<std::size_t>(move.to);
        if (ply >= 1 && current_path_[ply - 1].is_valid()) {
            auto& continuation = hist_.continuation[continuation_bucket(color, ply, 1) * SearchHistories::kContRowStride + col];
            continuation = static_cast<std::int16_t>(update(continuation));
        }
        if (ply >= 2 && current_path_[ply - 2].is_valid()) {
            auto& followup = hist_.followup[continuation_bucket(color, ply, 2) * SearchHistories::kContRowStride + col];
            followup = static_cast<std::int16_t>(update(followup));
        }
        if (ply >= 4 && current_path_[ply - 4].is_valid()) {
            auto& followup4 = hist_.followup4[continuation_bucket(color, ply, 4) * SearchHistories::kContRowStride + col];
            followup4 = static_cast<std::int16_t>(update(followup4));
        }
    }
}

void SearchWorker::record_capture_history(Color color, const Move& move, int captured, int bonus) {
    if (captured == 0) return;
    const auto update = [bonus](int value) { return value + bonus - value * std::abs(bonus) / 16384; };
    auto& entry = hist_.capture_history[static_cast<int>(color)][static_cast<int>(move.piece)][move.to][static_cast<int>(piece_type(captured))];
    entry = static_cast<std::int16_t>(update(entry));
}

int SearchWorker::capture_history_score(Color color, const Move& move, int captured) const {
    if (captured == 0) return 0;
    return hist_.capture_history[static_cast<int>(color)][static_cast<int>(move.piece)][move.to][static_cast<int>(piece_type(captured))];
}

int SearchWorker::history_score(Color color, std::uint64_t pawn_key, const Move& move) const {
    const int c = static_cast<int>(color);
    const int pt = static_cast<int>(move.piece);
    int total = hist_.history[c][from_bucket(move)][move.to] +
                hist_.piece_to_history[c][pt][move.to] / 2;
    if (options_.use_eligibility_history) {
        total += hist_.long_term_history[c][pt][move.to] / 2;
    }
    if (!hist_.pawn_history.empty()) {
        const std::size_t pb = static_cast<std::size_t>(pawn_key & (SearchHistories::kPawnHistBuckets - 1));
        total += hist_.pawn_history[((pb * 2 + static_cast<std::size_t>(c)) * 15 +
                                static_cast<std::size_t>(pt)) * kSquareCount +
                               static_cast<std::size_t>(move.to)] / 2;
    }
    return total;
}

std::vector<OrderedMove>& SearchWorker::fill_scored_moves(const Position& position,
        const std::vector<Move>& moves, int ply, const Move& tt_move) {
    auto& buffer = buffers_[ply].ordered;
    buffer.clear();
    const Color mover = position.side_to_move();
    const int c = static_cast<int>(mover);
    const std::uint64_t pkey = position.pawn_key();
    const Move countermove = countermove_for(mover, ply);
    const bool in_check = position.side_to_move_in_check();
    const auto& hist_c = hist_.history[c];
    const auto& p2_c = hist_.piece_to_history[c];
    const auto* lt_c = options_.use_eligibility_history ? &hist_.long_term_history[c] : nullptr;
    const std::int16_t* ph_row = !hist_.pawn_history.empty()
        ? (hist_.pawn_history.data() + ((static_cast<std::size_t>(pkey & (SearchHistories::kPawnHistBuckets - 1)) * 2 +
                                    static_cast<std::size_t>(c)) * 15 * kSquareCount))
        : nullptr;
    const std::int16_t* c1_row = (!hist_.continuation.empty() && ply >= 1 && current_path_[ply - 1].is_valid())
        ? (hist_.continuation.data() + continuation_bucket(mover, ply, 1) * SearchHistories::kContRowStride) : nullptr;
    const std::int16_t* c2_row = (!hist_.followup.empty() && ply >= 2 && current_path_[ply - 2].is_valid())
        ? (hist_.followup.data() + continuation_bucket(mover, ply, 2) * SearchHistories::kContRowStride) : nullptr;
    const std::int16_t* c4_row = (!hist_.followup4.empty() && ply >= 4 && current_path_[ply - 4].is_valid())
        ? (hist_.followup4.data() + continuation_bucket(mover, ply, 4) * SearchHistories::kContRowStride) : nullptr;
    const auto* lp_ply = (ply < 4) ? &hist_.low_ply_history[c][ply] : nullptr;
    const Move k0 = ply < kMaxDepth ? killer_moves_[ply][0] : Move{};
    const Move k1 = ply < kMaxDepth ? killer_moves_[ply][1] : Move{};

    auto fast_quiet_hist = [&](const Move& move) -> int {
        const int fb = from_bucket(move);
        const int pt = static_cast<int>(move.piece);
        const std::size_t col = static_cast<std::size_t>(pt) * kSquareCount +
                                static_cast<std::size_t>(move.to);
        int h = hist_c[fb][move.to] + p2_c[pt][move.to] / 2;
        if (lt_c) h += (*lt_c)[pt][move.to] / 2;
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
        if (move == tt_move) {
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
            if (move == k0) score += 90000;
            else if (move == k1) score += 80000;
            else if (move == countermove) score += 75000;
        } else {
            hist = fast_quiet_hist(move);
            score = hist;
            if (move == k0) score += 90000;
            else if (move == k1) score += 80000;
            else if (move == countermove) score += 75000;
        }
        buffer.push_back({move, score, see, hist});
    }
    return buffer;
}

std::vector<OrderedMove>& SearchWorker::fill_quiescence_moves(const Position& position,
        const std::vector<Move>& moves, int ply, const Move& tt_move, bool in_check) {
    if (in_check) {
        return fill_scored_moves(position, moves, ply, tt_move);
    }
    auto& buffer = buffers_[ply].ordered;
    buffer.clear();
    const Color mover = position.side_to_move();
    const std::uint64_t pkey = position.pawn_key();
    for (const Move& move : moves) {
        const int captured = position.piece_at(move.to);
        int score = 0;
        if (move == tt_move) {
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

int SearchWorker::hashfull_permille() const {
    return tt_->hashfull_permille(tt_generation_);
}

std::string SearchWorker::format_pv(const Position& root, const std::vector<Move>& moves) const {
    Position position = root;
    std::string pv;

    for (const Move& move : moves) {
        if (position.terminal_status().is_terminal() || !move.is_valid()) {
            break;
        }

        const auto legal_moves = position.generate_legal_moves();
        const auto move_it =
            std::find_if(legal_moves.begin(), legal_moves.end(), [&](const Move& candidate) {
                return candidate == move;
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

std::string SearchWorker::build_pv(const Position& root, const Move& root_move, int max_length) const {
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
                return candidate == move;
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
        const bool found = tt_->probe(tt_key(position), tt_entry);
        // Generation is replacement age, not validity: the key already isolates
        // rules, move-limit horizon, and evaluation, including previous searches.
        if (!found) break;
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
        key ^= mix_search_salt(static_cast<std::uint64_t>(position.ply_count()) + 0x9e3779b97f4a7c15ULL);
    }
    return key ^ tt_key_salt_;
}

void SearchWorker::store_tt(std::uint64_t key,
                      int depth,
                      int ply,
                      int score,
                      int alpha,
                      int beta,
                      const Move& best_move,
                      int static_eval,
                      bool tt_pv) {
    TTEntry entry;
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

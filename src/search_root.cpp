// ルート探索コントローラ（反復深化・Aspiration・MultiPV・ルート分割並列・Lazy SMP・並列詰み確認）。

#include "search_root.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <exception>
#include <memory>
#include <utility>

#include "mate_prober.h"
#include "movegen.h"
#include "parallel.h"
#include "search_reporter.h"
#include "search_worker.h"
#include "transposition.h"
#include "tsume_dfpn.h"

namespace shogi {

namespace {

constexpr int kPreviousBestBonus = 2000000;
constexpr std::uint64_t kMaxRootNodeBonus = 1000000;
// 通常探索の score mate 表示範囲（kMateScore - kMateThreshold = 256）内に収まる最大 df-pn 探索手数
constexpr int kRealGameDfpnMaxPlies = 199;
constexpr std::array<int, 20> kHelperSkipSize = {
    1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
constexpr std::array<int, 20> kHelperSkipPhase = {
    0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

std::uint64_t rules_salt(const PositionRules& rules) {
    const std::uint64_t rules_bits =
        (static_cast<std::uint64_t>(rules.max_moves_to_draw) << 8) ^
        (static_cast<std::uint64_t>(!rules.impasse_ends_game) << 7) ^
        (static_cast<std::uint64_t>(rules.entering_king_rule) << 1) ^
        static_cast<std::uint64_t>(rules.generate_all_legal_moves);
    return mix_search_salt(rules_bits + 0x517cc1b727220a95ULL);
}

std::uint64_t strength_limit_salt() {
    static std::atomic<std::uint64_t> counter{0};
    constexpr std::uint64_t kIncrement = 0x9e3779b97f4a7c15ULL;
    return mix_search_salt(counter.fetch_add(kIncrement, std::memory_order_relaxed) +
                           0xd1b54a32d192ed03ULL);
}

// 棋力制限や並列モードに関わるルート方針を 1 箇所に集約する。
struct RootSearchPolicy {
    bool exact_node_budget = false;
    bool allow_lazy_smp = false;
    bool allow_root_lmr = false;
    bool allow_mate_probe = false;
    bool allow_fallback_mate_check = false;
    bool copy_winner_histories = false;
    bool full_fallback_eval = false;
    bool salt_for_strength = false;

    static RootSearchPolicy derive(const SearchOptions& options, int multi_pv, int asp_width) {
        RootSearchPolicy p;
        p.exact_node_budget =
            options.limit_strength || (options.node_limit > 0 && options.node_limit <= 4096);
        p.allow_lazy_smp = !options.limit_strength && multi_pv == 1 && !options.show_refutations &&
                           asp_width >= 10 && options.max_depth >= 2 &&
                           (options.node_limit == 0 || options.node_limit > 1024);
        p.allow_root_lmr = !options.limit_strength && !options.show_refutations;
        p.allow_mate_probe = !options.limit_strength && !options.restrict_searchmoves;
        p.allow_fallback_mate_check = !options.limit_strength;
        p.copy_winner_histories = !options.limit_strength;
        p.full_fallback_eval =
            options.limit_strength ||
            (options.node_limit > 0 && options.node_limit < 512) ||
            (!options.infinite && options.time_limit_ms > 0 && options.time_limit_ms < 5);
        p.salt_for_strength = options.limit_strength;
        return p;
    }
};

AspirationWindow make_aspiration_window(const SearchOptions& options,
                                        int default_width,
                                        int depth,
                                        int completed_depth,
                                        int previous_score,
                                        int extra_width) {
    AspirationWindow window;
    const int base_width = options.aspiration_window_cp.value_or(default_width);
    window.delta = std::max(base_width, 1);
    if (completed_depth > 0 && depth >= options.aspiration_min_depth && base_width > 0 &&
        !is_decisive_score(previous_score)) {
        const int width = std::min(base_width + extra_width, kInfinity);
        window.alpha = std::max(-kInfinity, previous_score - width);
        window.beta = std::min(kInfinity, previous_score + width);
        window.delta = std::max(width * 2, 45);
    }
    return window;
}

void record_root_nodes(std::vector<std::uint64_t>& previous_nodes,
                       const std::vector<CompactMove>& legal_moves,
                       const std::vector<RootMove>& root_moves) {
    for (const auto& rm : root_moves) {
        for (std::size_t i = 0; i < legal_moves.size(); ++i) {
            if (legal_moves[i] == rm.move) {
                previous_nodes[i] = rm.nodes;
                break;
            }
        }
    }
}

struct RootPass {
    bool found = false;
    bool partial = false;  // 反復の途中で中断したが、証明済みの最善手が得られている
    ScoreBound bound = ScoreBound::Exact;  // best_score が下限しか示していなければ Lower
    int best_score = -kInfinity;
    std::size_t best_index = 0;
    CompactMove best_move{};
};

struct LazyVote {
    CompactMove move{};
    int score = 0;
    int depth = 0;
};

// Lazy SMP の各スレッド完了結果から Stockfish 式の重み付き投票で最善候補を選ぶ。
std::size_t select_lazy_vote(const std::vector<LazyVote>& votes, int vote_offset) {
    std::size_t chosen_index = 0;
    bool mate_found = false;
    for (std::size_t i = 0; i < votes.size(); ++i) {
        if (votes[i].score >= kMateThreshold &&
            (!mate_found || votes[i].score > votes[chosen_index].score)) {
            mate_found = true;
            chosen_index = i;
        }
    }
    if (mate_found) return chosen_index;

    const auto clamped = [](int s) { return std::clamp(s, -kDecisiveThreshold, kDecisiveThreshold); };
    int min_score = clamped(votes.front().score);
    for (const auto& v : votes) min_score = std::min(min_score, clamped(v.score));

    std::vector<std::int64_t> move_weights(votes.size(), 0);
    for (std::size_t i = 0; i < votes.size(); ++i) {
        const std::int64_t weight =
            static_cast<std::int64_t>(clamped(votes[i].score) - min_score + vote_offset) *
            static_cast<std::int64_t>(votes[i].depth);
        for (std::size_t j = 0; j < votes.size(); ++j) {
            if (votes[j].move == votes[i].move) {
                move_weights[j] += weight;
                break;
            }
        }
    }
    std::size_t best_group = 0;
    for (std::size_t i = 1; i < votes.size(); ++i) {
        if (move_weights[i] > move_weights[best_group]) best_group = i;
    }
    chosen_index = best_group;
    for (std::size_t i = 0; i < votes.size(); ++i) {
        if (votes[i].move == votes[best_group].move &&
            (votes[i].depth > votes[chosen_index].depth ||
             (votes[i].depth == votes[chosen_index].depth &&
              votes[i].score > votes[chosen_index].score))) {
            chosen_index = i;
        }
    }
    return chosen_index;
}

// ---------------------------------------------------------------------------
// RootSearchController: 単一スレッド / MultiPV / ルート分割 / Lazy SMP を統合

class RootSearchController {
public:
    RootSearchController(RootSearchContext& context,
                         const Position& root,
                         const SearchOptions& requested,
                         std::atomic_bool& stop,
                         const std::function<void(const SearchInfo&)>& on_info);
    ~RootSearchController();
    RootSearchController(const RootSearchController&) = delete;
    RootSearchController& operator=(const RootSearchController&) = delete;

    SearchResult execute();

private:
    SearchWorker& worker(std::size_t index) { return *context_.workers[index]; }
    SearchWorker& main_worker() { return worker(0); }
    void ensure_workers(std::size_t count);

    void prepare_workers();
    void choose_fallback();
    bool probe_mate();
    bool find_mate_parallel(std::vector<Move>& pv);
    bool find_mate_parallel_within(const std::vector<MateOrderedMove>& moves, int max_ply,
                                   std::vector<Move>& pv);
    TsumeDfpnSearch* ensure_mate_dfpn();
    int compute_dfpn_max_plies() const;
    bool can_use_dfpn_mate() const;
    bool should_run_concurrent_dfpn() const;
    void run_dfpn_helper(std::vector<Move>& out_line, std::uint64_t& out_nodes);
    void publish_dfpn_mate(const std::vector<Move>& mating_line, std::uint64_t dfpn_nodes);
    void adopt_dfpn_mate_if_better(const std::vector<Move>& mating_line, std::uint64_t dfpn_nodes);

    std::vector<RootMove> order_root_moves(const SearchWorker& w,
                                           CompactMove previous_best,
                                           const std::vector<std::uint64_t>& previous_nodes,
                                           std::size_t worker_index,
                                           bool diversify) const;
    RootPass search_root_pvs(SearchWorker& w,
                             Position& work_pos,
                             std::vector<RootMove>& root_moves,
                             std::size_t start_index,
                             int depth,
                             int alpha,
                             int beta,
                             bool track_refutations);
    RootPass search_root_split(std::vector<RootMove>& root_moves, int depth, int alpha, int beta);

    RootPass run_multipv_depth1(SearchWorker& main_w,
                                Position& work_pos,
                                std::vector<RootMove>& root_moves,
                                std::vector<int>& prev_multipv_scores);
    RootPass run_multipv_iteration(SearchWorker& main_w,
                                   Position& work_pos,
                                   std::vector<RootMove>& root_moves,
                                   int depth,
                                   std::vector<int>& prev_multipv_scores);
    RootPass run_aspiration_iteration(SearchWorker& main_w,
                                      Position& work_pos,
                                      std::vector<RootMove>& root_moves,
                                      int depth,
                                      bool split);
    void publish_iteration(SearchWorker& main_w,
                           std::vector<RootMove>& root_moves,
                           const RootPass& pass,
                           int depth,
                           bool split);
    void adopt_partial_iteration(SearchWorker& main_w, const RootPass& pass, int depth);
    bool observe_iteration_time(int depth,
                                int best_score,
                                int stable_iterations,
                                int score_drop,
                                int previous_iteration_ms,
                                bool split,
                                const std::vector<RootMove>& root_moves,
                                const RootPass& pass);

    void run_main_iterative(bool split);
    void run_lazy_helper(std::size_t worker_index);
    void run_lazy_smp();
    void vote_lazy_results();

    bool coordinator_should_stop() const;
    std::uint64_t reported_nodes() const;

    RootSearchContext& context_;
    const Position& root_;
    SearchOptions options_;
    RootSearchPolicy policy_{};
    std::function<void(const SearchInfo&)> on_info_;
    SearchReporter reporter_;
    SearchShared shared_;
    std::uint8_t tt_generation_ = 0;
    std::uint64_t tt_key_salt_ = 0;
    std::vector<CompactMove> legal_;
    int multi_pv_ = 1;
    std::size_t worker_count_ = 1;
    bool lazy_smp_ = false;
    CompactMove fallback_{};
    int partial_depth_ = 0;  // 中断した反復の結果を採用したときの、その反復の深さ
    int last_hashfull_ = 0;
    bool has_root_check_ = false;
    bool root_dfpn_proved_nomate_ = false;
    SearchResult result_;
};

RootSearchController::RootSearchController(RootSearchContext& context,
                                           const Position& root,
                                           const SearchOptions& requested,
                                           std::atomic_bool& stop,
                                           const std::function<void(const SearchInfo&)>& on_info)
    : context_(context), root_(root), options_(requested), on_info_(on_info), shared_(stop) {
    options_.max_depth = std::clamp(options_.max_depth, 1, kMaxDepth);
    options_.apply_strength_limit();
    shared_.time.start(options_.time_budget(), std::chrono::steady_clock::now());

    tt_generation_ = context_.tt.next_generation();
    tt_key_salt_ = SearchWorker::base_key_salt(context_.evaluator, options_) ^ rules_salt(root.rules());
    if (options_.limit_strength) tt_key_salt_ ^= strength_limit_salt();

    reporter_.configure(root, options_, 1, 0, on_info_);
    shared_.reporter = &reporter_;

    ensure_workers(1);
    SearchWorker::StartParams params;
    params.options = &options_;
    params.evaluator = &context_.evaluator;
    params.tt = &context_.tt;
    params.shared = &shared_;
    params.tt_generation = tt_generation_;
    params.tt_key_salt = tt_key_salt_;
    params.worker_index = 0;
    main_worker().start(params);
}

RootSearchController::~RootSearchController() {
    shared_.stop_search.store(true, std::memory_order_release);
    for (auto& w : context_.workers) {
        if (w) w->finish();
    }
}

void RootSearchController::ensure_workers(std::size_t count) {
    while (context_.workers.size() < count) {
        context_.workers.push_back(std::make_unique<SearchWorker>());
    }
}

std::uint64_t RootSearchController::reported_nodes() const {
    return shared_.total_nodes();
}

bool RootSearchController::coordinator_should_stop() const {
    if (shared_.stop->load(std::memory_order_relaxed) ||
        shared_.stop_search.load(std::memory_order_relaxed)) {
        return true;
    }
    if (options_.node_limit > 0 && reported_nodes() >= options_.node_limit) return true;
    return shared_.time.hard_limit_reached();
}

SearchResult RootSearchController::execute() {
    result_.terminal = root_.terminal_status();
    if (result_.terminal.is_terminal()) {
        result_.score_cp = terminal_score(result_.terminal, 0);
        result_.elapsed_ms = shared_.time.elapsed_ms();
        result_.hashfull_permille = main_worker().hashfull_permille();
        return result_;
    }

    MoveList raw_legal;
    movegen::generate_moves<GenType::All>(root_, raw_legal);
    legal_.reserve(raw_legal.size());
    if (options_.restrict_searchmoves) {
        for (const CompactMove m : raw_legal) {
            const std::string usi = root_.move_to_usi(m);
            if (std::find(options_.searchmoves.begin(), options_.searchmoves.end(), usi) !=
                options_.searchmoves.end()) {
                legal_.push_back(m);
            }
        }
    } else {
        for (const CompactMove m : raw_legal) legal_.push_back(m);
    }

    if (legal_.empty()) {
        result_.elapsed_ms = shared_.time.elapsed_ms();
        if (root_.is_in_check(root_.side_to_move()) && !root_.has_legal_move()) {
            result_.score_cp = -kMateScore;
            SearchInfo info;
            info.score_cp = result_.score_cp;
            info.elapsed_ms = result_.elapsed_ms;
            reporter_.emit(std::move(info));
        }
        return result_;
    }

    main_worker().prepare_root(root_);
    multi_pv_ = std::max(1, std::min(options_.multi_pv, static_cast<int>(legal_.size())));
    const int requested_threads = std::clamp(options_.threads, 1, 128);
    const int asp_width = options_.aspiration_window_cp.value_or(
        main_worker().eval().params().default_aspiration_width);
    policy_ = RootSearchPolicy::derive(options_, multi_pv_, asp_width);
    shared_.exact_node_budget = policy_.exact_node_budget;
    lazy_smp_ = (requested_threads > 1) && policy_.allow_lazy_smp;

    // Lazy SMP では合法手数でワーカー数を絞らない（深い探索木を全スレッドで共有する）。
    const int active_threads =
        lazy_smp_ ? requested_threads : std::min(requested_threads, static_cast<int>(legal_.size()));
    worker_count_ = static_cast<std::size_t>(std::max(1, active_threads));
    shared_.worker_count = worker_count_;
    shared_.lazy_smp = lazy_smp_;
    shared_.split_mode = (worker_count_ > 1 && !lazy_smp_);

    reporter_.configure(root_, options_, worker_count_, legal_.size(), on_info_);

    if (worker_count_ > 1) prepare_workers();

    choose_fallback();
    if (probe_mate()) return result_;

    last_hashfull_ = main_worker().hashfull_permille();
    if (lazy_smp_) {
        run_lazy_smp();
    } else {
        run_main_iterative(worker_count_ > 1);
    }

    main_worker().flush_nodes();
    if (!result_.has_best_move) {
        result_.best_move = fallback_.to_move();
        result_.has_best_move = true;
        result_.elapsed_ms = shared_.time.elapsed_ms();
        result_.nodes = reported_nodes();
    }
    result_.hashfull_permille = last_hashfull_;
    if (options_.show_refutations) {
        SearchInfo info;
        info.has_score = false;
        info.depth = result_.completed_depth;
        info.seldepth = main_worker().seldepth();
        info.elapsed_ms = shared_.time.elapsed_ms();
        info.nodes = reported_nodes();
        info.hashfull_permille = last_hashfull_;
        info.refutations = reporter_.snapshot_refutations();
        reporter_.emit(std::move(info));
    }
    return result_;
}

void RootSearchController::prepare_workers() {
    // 必要な最大スレッド数まで一度だけ拡張し、合法手が少ない局面でもチームを破棄しない。
    try {
        if (!context_.team || context_.team->size() < worker_count_) {
            context_.team = std::make_unique<ParallelTeam>(static_cast<int>(worker_count_));
        }
        ensure_workers(worker_count_);
    } catch (const std::exception&) {
        worker_count_ = 1;
        lazy_smp_ = false;
        shared_.worker_count = 1;
        shared_.lazy_smp = false;
        shared_.split_mode = false;
        reporter_.configure(root_, options_, worker_count_, legal_.size(), on_info_);
        return;
    }

    SearchWorker::StartParams params;
    params.options = &options_;
    params.evaluator = &context_.evaluator;
    params.tt = &context_.tt;
    params.shared = &shared_;
    params.tt_generation = tt_generation_;
    params.tt_key_salt = tt_key_salt_;
    for (std::size_t i = 1; i < worker_count_; ++i) {
        params.worker_index = i;
        worker(i).start(params);
        if (!lazy_smp_) worker(i).set_histories(main_worker().histories());
        worker(i).prepare_root(root_);
    }
}

void RootSearchController::choose_fallback() {
    fallback_ = legal_.front();
    int fallback_score = -kInfinity;
    SearchWorker& w = main_worker();
    if (!policy_.full_fallback_eval) {
        const CompactMove tt_move = w.root_tt_move(root_);
        for (const CompactMove move : legal_) {
            const int score = w.move_order_score(root_, move, tt_move);
            if (score > fallback_score) {
                fallback_score = score;
                fallback_ = move;
            }
        }
        return;
    }

    Position work = root_;
    for (const CompactMove move : legal_) {
        if (w.should_stop()) break;
        w.count_node();
        StateInfo next_st;
        work.do_move(move, next_st);
        const TerminalStatus terminal = work.terminal_status();
        int score = terminal.is_terminal() ? -terminal_score(terminal, 1) : -w.evaluate_position(work);
        if (!terminal.is_terminal() && policy_.allow_fallback_mate_check) {
            if (work.side_to_move_in_check() && !work.has_legal_move()) {
                score = kMateScore - 1;
            } else if (w.mate_in_one(work)) {
                score = -kMateScore + 2;
            }
            if (w.aborted()) {
                work.undo_move(move);
                break;
            }
        }
        work.undo_move(move);
        if (score > fallback_score) {
            fallback_score = score;
            fallback_ = move;
        }
    }
    w.flush_nodes();
}

bool verify_real_game_mate_line(const Position& root, const std::vector<Move>& line) {
    if (line.empty() || (line.size() % 2) == 0) return false;
    const Color attacker = root.side_to_move();
    Position cur = root;
    std::deque<StateInfo> states;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const Move& mv = line[i];
        if (!mv.is_valid()) return false;
        const CompactMove cm = CompactMove::from_move(mv);
        if (!cur.is_legal_move(cm)) return false;
        cur.do_move(cm, states.emplace_back());
        const bool attacker_moved = ((i % 2) == 0);
        if (attacker_moved && !cur.is_in_check(cur.side_to_move())) return false;
        const TerminalStatus st = cur.terminal_status();
        if (st.is_terminal()) return false;
        if (i + 1 == line.size()) {
            if (cur.side_to_move() == attacker) return false;
            if (!cur.is_in_check(cur.side_to_move()) || cur.has_legal_move()) return false;
        }
    }
    return true;
}

TsumeDfpnSearch* RootSearchController::ensure_mate_dfpn() {
    const std::size_t desired_mb = std::clamp<std::size_t>(context_.tt.size_mb() / 4, 4, 32);
    if (!context_.mate_dfpn || context_.mate_dfpn_hash_mb != desired_mb) {
        context_.mate_dfpn.reset();
        context_.mate_dfpn_hash_mb = 0;
        try {
            const auto limits = TsumeDfpnSearch::TableLimits::for_memory_mb(desired_mb);
            context_.mate_dfpn = std::make_unique<TsumeDfpnSearch>(limits, true);
            context_.mate_dfpn_hash_mb = desired_mb;
        } catch (const std::exception&) {
            context_.mate_dfpn.reset();
            context_.mate_dfpn_hash_mb = 0;
            return nullptr;
        }
    }
    return context_.mate_dfpn.get();
}

int RootSearchController::compute_dfpn_max_plies() const {
    int limit = kRealGameDfpnMaxPlies;
    const int draw_ply = root_.rules().max_moves_to_draw;
    if (draw_ply > 0) {
        const int left = draw_ply - root_.ply_count();
        if (left < 1) return 0;
        limit = std::min(limit, left);
    }
    if ((limit % 2) == 0) --limit;
    return std::max(0, limit);
}

bool RootSearchController::can_use_dfpn_mate() const {
    if (!options_.use_dfpn_mate) return false;
    if (!policy_.allow_mate_probe || policy_.exact_node_budget) return false;
    if (multi_pv_ != 1 || options_.ponder) return false;
    if (!has_root_check_) return false;
    if (root_.find_king(opposite(root_.side_to_move())) < 0) return false;
    if (root_.rules().entering_king_rule == EnteringKingRule::TryRule) return false;
    if (root_.rules().impasse_ends_game) return false;
    if (root_.has_threefold_in_history()) return false;
    return compute_dfpn_max_plies() >= 7;
}

bool RootSearchController::should_run_concurrent_dfpn() const {
    if (!can_use_dfpn_mate() || root_dfpn_proved_nomate_) return false;
    if (worker_count_ < 2) return false;
    if (options_.node_limit > 0) return false;
    return options_.infinite || options_.time_limit_ms >= 250;
}

void RootSearchController::publish_dfpn_mate(const std::vector<Move>& mating_line,
                                             std::uint64_t dfpn_nodes) {
    const int plies = static_cast<int>(mating_line.size());
    result_.best_move = mating_line.front();
    result_.has_best_move = true;
    result_.score_cp = kMateScore - plies;
    result_.completed_depth = std::max(result_.completed_depth, plies);
    result_.nodes = reported_nodes() + dfpn_nodes;
    result_.elapsed_ms = shared_.time.elapsed_ms();
    result_.hashfull_permille = main_worker().hashfull_permille();
    result_.pv = format_pv_moves(root_, mating_line);

    SearchInfo info;
    info.depth = result_.completed_depth;
    info.seldepth = std::max({result_.completed_depth, plies, main_worker().seldepth()});
    info.hashfull_permille = result_.hashfull_permille;
    info.score_cp = result_.score_cp;
    info.nodes = result_.nodes;
    info.elapsed_ms = result_.elapsed_ms;
    info.multipv = 1;
    info.show_multipv = multi_pv_ > 1;
    info.pv = result_.pv;
    if (options_.show_refutations) info.refutations.push_back(info.pv);
    reporter_.emit(std::move(info));
}

void RootSearchController::adopt_dfpn_mate_if_better(const std::vector<Move>& mating_line,
                                                     std::uint64_t dfpn_nodes) {
    if (mating_line.empty()) return;
    const int dfpn_score = kMateScore - static_cast<int>(mating_line.size());
    if (result_.has_best_move && result_.score_cp >= kMateThreshold &&
        result_.score_cp >= dfpn_score) {
        return;
    }
    publish_dfpn_mate(mating_line, dfpn_nodes);
}

void RootSearchController::run_dfpn_helper(std::vector<Move>& out_line, std::uint64_t& out_nodes) {
    TsumeDfpnSearch* dfpn = ensure_mate_dfpn();
    if (!dfpn) return;
    const int max_plies = compute_dfpn_max_plies();
    if (max_plies < 7) return;

    const int ref_ms = options_.hard_time_limit_ms > 0 ? options_.hard_time_limit_ms
                                                       : options_.time_limit_ms;
    const int time_budget_ms = options_.infinite ? 0 : std::max(100, ref_ms * 3 / 4);
    const std::uint64_t node_budget =
        options_.infinite
            ? std::uint64_t{0}
            : std::clamp<std::uint64_t>(static_cast<std::uint64_t>(ref_ms) * 600ULL,
                                        100000ULL, 4000000ULL);

    TsumeDfpnSearch::SearchOptions sopts;
    sopts.keep_conclusions_across_solves = true;
    sopts.verify_min_length = false;
    dfpn->set_search_options(sopts);
    dfpn->set_node_limit(node_budget);

    const TsumeDfpnSearch::Result res = dfpn->solve_line(
        root_, root_.side_to_move(), max_plies, time_budget_ms, *shared_.stop,
        &shared_.stop_search);
    out_nodes = res.nodes;
    if (res.status == TsumeDfpnSearch::Status::Mate &&
        static_cast<int>(res.line.size()) <= max_plies &&
        verify_real_game_mate_line(root_, res.line)) {
        out_line = res.line;
        shared_.stop_search.store(true, std::memory_order_release);
    }
}

bool RootSearchController::probe_mate() {
    MoveList root_checks;
    movegen::generate_moves<GenType::Checks>(root_, root_checks);
    has_root_check_ = !root_checks.empty();
    if (!has_root_check_) return false;

    const bool deep_search = options_.max_depth > kMateSearchMaxPly;
    const std::uint64_t max_probe_nodes = deep_search ? 1024ULL : 8192ULL;
    const std::uint64_t probe_nodes =
        options_.node_limit > 0
            ? std::max<std::uint64_t>(1, options_.node_limit / (deep_search ? 16 : 8))
            : max_probe_nodes;
    const std::uint64_t start_nodes = reported_nodes();
    const std::uint64_t node_limit = start_nodes + std::min<std::uint64_t>(max_probe_nodes, probe_nodes);
    const int time_limit_ms =
        (!options_.infinite && options_.time_limit_ms > 0)
            ? shared_.time.elapsed_ms() + std::max(1, options_.time_limit_ms / (deep_search ? 32 : 8))
            : 0;

    for (std::size_t i = 0; i < worker_count_; ++i) {
        worker(i).set_mate_probe_limits(node_limit, time_limit_ms);
        worker(i).set_iteration_depth(kMateSearchMaxPly);
    }

    std::vector<Move> mating_line;
    const bool allowed = policy_.allow_mate_probe;
    const bool run_probe =
        allowed &&
        (options_.infinite || options_.max_depth >= 3 || options_.time_limit_ms >= 200) &&
        (!deep_search || main_worker().root_static_eval() == kTtNoEval ||
         main_worker().root_static_eval() >= -200);
    constexpr int kProbeDepth = kMateSearchMaxPly;

    if (run_probe) {
        if (worker_count_ > 1) {
            find_mate_parallel(mating_line);
        } else {
            main_worker().find_forced_mate(root_, kMateSearchMaxPly, mating_line);
        }
    } else if (allowed) {
        Position work = root_;
        CompactMove mate{};
        if (main_worker().mate_in_one(work, &mate)) mating_line.push_back(mate.to_move());
    }

    for (std::size_t i = 0; i < worker_count_; ++i) worker(i).flush_nodes();

    if (!mating_line.empty()) {
        result_.best_move = mating_line.front();
        result_.has_best_move = true;
        result_.score_cp = kMateScore - static_cast<int>(mating_line.size());
        result_.completed_depth = kProbeDepth;
        result_.nodes = reported_nodes();
        result_.elapsed_ms = shared_.time.elapsed_ms();
        result_.hashfull_permille = main_worker().hashfull_permille();
        SearchInfo info;
        info.depth = kProbeDepth;
        info.seldepth = std::max(kProbeDepth, main_worker().seldepth());
        info.hashfull_permille = result_.hashfull_permille;
        info.score_cp = result_.score_cp;
        info.nodes = result_.nodes;
        info.elapsed_ms = result_.elapsed_ms;
        info.multipv = 1;
        info.show_multipv = multi_pv_ > 1;
        info.pv = format_pv_moves(root_, mating_line);
        result_.pv = info.pv;
        if (options_.show_refutations) info.refutations.push_back(info.pv);
        reporter_.emit(std::move(info));
        return true;
    }

    for (std::size_t i = 0; i < worker_count_; ++i) worker(i).clear_mate_probe();

    // Tier 1: 王手がある局面で短予算の df-pn を同期実行し、7〜31 手級の実戦詰みを即座に検出する。
    // 不詰が証明できた場合は Tier 2（並列 df-pn ヘルパー）も省略して全コアを通常探索へ回す。
    const bool allow_tier1_dfpn =
        can_use_dfpn_mate() &&
        (options_.infinite || options_.max_depth >= 6 || options_.time_limit_ms >= 100 ||
         options_.node_limit >= 10000);
    if (allow_tier1_dfpn && !coordinator_should_stop()) {
        if (TsumeDfpnSearch* dfpn = ensure_mate_dfpn()) {
            const int max_plies = compute_dfpn_max_plies();
            std::uint64_t node_budget = 12000ULL;
            int time_budget_ms = 20;
            if (options_.node_limit > 0) {
                node_budget = std::clamp<std::uint64_t>(options_.node_limit / 6, 2000ULL, 16000ULL);
                time_budget_ms = 25;
            } else if (options_.infinite) {
                node_budget = (worker_count_ == 1) ? 40000ULL : 16000ULL;
                time_budget_ms = (worker_count_ == 1) ? 50 : 20;
            } else if (options_.time_limit_ms > 0) {
                if (worker_count_ == 1) {
                    time_budget_ms = std::clamp(options_.time_limit_ms / 15, 5, 60);
                    node_budget = std::clamp<std::uint64_t>(
                        static_cast<std::uint64_t>(options_.time_limit_ms) * 32ULL,
                        4000ULL, 50000ULL);
                } else {
                    time_budget_ms = std::clamp(options_.time_limit_ms / 25, 4, 20);
                    node_budget = std::clamp<std::uint64_t>(
                        static_cast<std::uint64_t>(options_.time_limit_ms) * 16ULL,
                        3000ULL, 16000ULL);
                }
            } else {
                node_budget = 12000ULL;
                time_budget_ms = 25;
            }

            TsumeDfpnSearch::SearchOptions sopts;
            sopts.keep_conclusions_across_solves = false;
            sopts.verify_min_length = false;
            dfpn->set_search_options(sopts);
            dfpn->set_node_limit(node_budget);

            const TsumeDfpnSearch::Result res = dfpn->solve_line(
                root_, root_.side_to_move(), max_plies, time_budget_ms, *shared_.stop,
                &shared_.stop_search);
            if (res.status == TsumeDfpnSearch::Status::NoMate) {
                root_dfpn_proved_nomate_ = true;
            } else if (res.status == TsumeDfpnSearch::Status::Mate &&
                       static_cast<int>(res.line.size()) <= max_plies &&
                       verify_real_game_mate_line(root_, res.line)) {
                publish_dfpn_mate(res.line, res.nodes);
                return true;
            }
        }
    }
    return false;
}

bool RootSearchController::find_mate_parallel(std::vector<Move>& pv) {
    pv.clear();
    if (main_worker().should_stop()) return false;
    MoveList checks;
    movegen::generate_moves<GenType::Checks>(root_, checks);
    std::vector<MateOrderedMove> moves;
    mate_prober::order_mate_checks(root_, checks, CompactMove::none(), moves);
    if (moves.size() < 2) {
        return main_worker().find_forced_mate(root_, kMateSearchMaxPly, pv);
    }

    // 1 スレッドのとき（find_forced_mate）と同じく、短い手数から順に確かめて最短の詰みを選ぶ。
    Position work = root_;
    CompactMove mate{};
    if (main_worker().mate_in_one(work, &mate)) {
        pv.push_back(mate.to_move());
        return true;
    }
    for (int limit = 3; limit <= kMateSearchMaxPly; limit += 2) {
        if (main_worker().should_stop()) return false;
        if (find_mate_parallel_within(moves, limit, pv)) return true;
    }
    return false;
}

bool RootSearchController::find_mate_parallel_within(const std::vector<MateOrderedMove>& moves,
                                                     int max_ply, std::vector<Move>& pv) {
    main_worker().count_node();
    std::vector<std::vector<Move>> lines(moves.size());
    std::atomic_size_t cutoff{moves.size()};
    context_.team->run(moves.size(), worker_count_, [&](std::size_t index, std::size_t worker_index) {
        if (index > cutoff.load(std::memory_order_relaxed)) return;
        SearchWorker& w = worker(worker_index);
        w.begin_root_move(root_, moves[index].move, index);
        w.set_mate_cutoff(&cutoff, index);
        w.clear_aborted();
        Position child = root_;
        StateInfo next_st;
        child.do_move(moves[index].move, next_st);
        if (w.mate_search_defense(child, max_ply - 1, 1, moves[index].move, &lines[index]) &&
            !w.aborted()) {
            lines[index].insert(lines[index].begin(), moves[index].move.to_move());
            std::size_t previous = cutoff.load(std::memory_order_relaxed);
            while (index < previous &&
                   !cutoff.compare_exchange_weak(previous, index, std::memory_order_relaxed)) {}
        } else {
            lines[index].clear();
        }
        w.publish_line(true);
    });

    for (std::size_t i = 0; i < worker_count_; ++i) {
        SearchWorker& w = worker(i);
        w.flush_nodes();
        w.set_mate_cutoff(nullptr, 0);
        w.clear_aborted();
        w.restart_time_checks();
        main_worker().merge_seldepth(w.seldepth());
    }
    const std::size_t selected = cutoff.load(std::memory_order_relaxed);
    if (selected == moves.size() || main_worker().should_stop()) return false;
    pv = std::move(lines[selected]);
    return true;
}

std::vector<RootMove> RootSearchController::order_root_moves(
    const SearchWorker& w,
    CompactMove previous_best,
    const std::vector<std::uint64_t>& previous_nodes,
    std::size_t worker_index,
    bool diversify) const {
    const CompactMove tt_move = w.root_tt_move(root_);
    std::vector<RootMove> root_moves;
    root_moves.reserve(legal_.size());
    for (std::size_t i = 0; i < legal_.size(); ++i) {
        const CompactMove move = legal_[i];
        int score = w.move_order_score(root_, move, tt_move);
        if (move == previous_best) {
            score += kPreviousBestBonus;
        } else if (previous_nodes[i] > 0) {
            score += static_cast<int>(std::min(previous_nodes[i], kMaxRootNodeBonus));
        }
        if (diversify && move != previous_best && move != tt_move) {
            const unsigned h = static_cast<unsigned>(
                (move.from() * 131 + move.to() * 17 + static_cast<int>(move.piece()) * 7) ^
                static_cast<int>(worker_index * 0x9e3779b9U));
            score += static_cast<int>(h & 1023U) - 512;
        }
        RootMove rm;
        rm.move = move;
        rm.order_score = score;
        root_moves.push_back(rm);
    }
    std::sort(root_moves.begin(), root_moves.end(),
              [](const RootMove& a, const RootMove& b) { return a.order_score > b.order_score; });
    return root_moves;
}

RootPass RootSearchController::search_root_pvs(SearchWorker& w,
                                               Position& work_pos,
                                               std::vector<RootMove>& root_moves,
                                               std::size_t start_index,
                                               int depth,
                                               int alpha,
                                               int beta,
                                               bool track_refutations) {
    RootPass pass;
    const auto& lmr = lmr_table();
    const bool root_in_check = work_pos.side_to_move_in_check();

    for (std::size_t index = start_index; index < root_moves.size(); ++index) {
        if (w.should_stop()) {
            w.mark_aborted();
            break;
        }
        RootMove& rm = root_moves[index];
        const CompactMove move = rm.move;
        w.begin_root_move(work_pos, move, index);
        const std::uint64_t nodes_before = w.local_nodes();
        int score = 0;
        int scout_score = -kInfinity;  // 最後まで終えた null window 探索が示した下限
        if (index == start_index) {
            score = w.search_root_move(work_pos, move, depth, alpha, beta);
        } else {
            int reduction = 0;
            const std::size_t rel = index - start_index;
            if (depth >= 5 && rel >= 2 && policy_.allow_root_lmr && !root_in_check &&
                work_pos.piece_at(move.to()) == 0 && !move.is_promote() &&
                !work_pos.gives_check(move)) {
                const int r = lmr[static_cast<std::size_t>(std::min(depth, 63))]
                                 [std::min<std::size_t>(rel, 255)] -
                              1700;
                reduction = std::clamp(r / 1024, 0, std::max(0, depth - 2));
            }
            score = w.search_root_move(work_pos, move, depth - reduction, alpha, alpha + 1);
            if (!w.aborted() && reduction > 0 && score > alpha) {
                score = w.search_root_move(work_pos, move, depth, alpha, alpha + 1);
            }
            if (!w.aborted() && score > alpha) scout_score = score;
            if (!w.aborted() && score > alpha && score < beta) {
                score = w.search_root_move(work_pos, move, depth, alpha, beta);
            }
        }
        rm.nodes += w.local_nodes() - nodes_before;
        if (w.aborted()) {
            // 正確な値を求め直す途中で止まっても、これまでの最善手を上回ることは確かめてある。
            if (scout_score > alpha) {
                pass.found = true;
                pass.bound = ScoreBound::Lower;
                pass.best_score = scout_score;
                pass.best_move = move;
                pass.best_index = index;
            }
            break;
        }
        rm.score = score;
        rm.bound = score <= alpha ? ScoreBound::Upper
                                  : (score >= beta ? ScoreBound::Lower : ScoreBound::Exact);
        if (track_refutations) w.record_refutation(root_, move, depth, index);
        w.publish_line(true);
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

RootPass RootSearchController::search_root_split(std::vector<RootMove>& root_moves,
                                                 int depth,
                                                 int alpha,
                                                 int beta) {
    std::atomic_int shared_alpha{alpha};
    std::size_t first_parallel = 0;
    std::vector<Position> worker_positions(worker_count_, root_);

    if (multi_pv_ == 1) {
        SearchWorker& first = worker(0);
        RootMove& front = root_moves.front();
        first.begin_root_move(worker_positions[0], front.move, 0);
        front.score = first.search_root_move(worker_positions[0], front.move, depth, alpha, beta);
        front.bound = front.score <= alpha
                          ? ScoreBound::Upper
                          : (front.score >= beta ? ScoreBound::Lower : ScoreBound::Exact);
        front.worker_index = 0;
        first.record_refutation(root_, front.move, depth, 0);
        first.publish_line(true);
        first.flush_nodes();
        shared_alpha.store(std::max(alpha, front.score), std::memory_order_relaxed);
        first_parallel = 1;
    }

    context_.team->run(
        root_moves.size() - first_parallel, worker_count_,
        [&](std::size_t task, std::size_t worker_index) {
            const std::size_t index = task + first_parallel;
            RootMove& rm = root_moves[index];
            SearchWorker& w = worker(worker_index);
            if (w.aborted()) return;
            const int local_alpha =
                multi_pv_ == 1 ? shared_alpha.load(std::memory_order_relaxed) : -kInfinity;
            if (multi_pv_ == 1 && local_alpha >= beta) return;

            Position& work_pos = worker_positions[worker_index];
            w.begin_root_move(work_pos, rm.move, index);
            int score = w.search_root_move(work_pos, rm.move, depth, local_alpha,
                                           multi_pv_ == 1 ? local_alpha + 1 : kInfinity);
            if (multi_pv_ == 1 && !w.aborted() && score > local_alpha && score < beta) {
                score = w.search_root_move(work_pos, rm.move, depth, local_alpha, beta);
            }
            rm.score = score;
            rm.bound = multi_pv_ > 1
                           ? ScoreBound::Exact
                           : (score <= local_alpha
                                  ? ScoreBound::Upper
                                  : (score >= beta ? ScoreBound::Lower : ScoreBound::Exact));
            if (!w.aborted() && multi_pv_ == 1) {
                int old = shared_alpha.load(std::memory_order_relaxed);
                while (score > old &&
                       !shared_alpha.compare_exchange_weak(old, score, std::memory_order_relaxed)) {}
            }
            w.record_refutation(root_, rm.move, depth, index);
            w.publish_line(true);
            rm.worker_index = worker_index;
        });

    for (std::size_t i = 0; i < worker_count_; ++i) {
        worker(i).flush_nodes();
        main_worker().merge_seldepth(worker(i).seldepth());
        if (worker(i).aborted()) main_worker().mark_aborted();
    }
    last_hashfull_ = main_worker().hashfull_permille();

    RootPass pass;
    if (main_worker().aborted()) return pass;
    for (std::size_t i = 0; i < root_moves.size(); ++i) {
        const RootMove& rm = root_moves[i];
        if (!pass.found ||
            prefer_root_score(rm.score, rm.bound, pass.best_score,
                              root_moves[pass.best_index].bound)) {
            pass.found = true;
            pass.best_score = rm.score;
            pass.best_move = rm.move;
            pass.best_index = i;
        }
    }
    return pass;
}

RootPass RootSearchController::run_multipv_depth1(SearchWorker& main_w,
                                                  Position& work_pos,
                                                  std::vector<RootMove>& root_moves,
                                                  std::vector<int>& prev_multipv_scores) {
    RootPass pass;
    // 深さ 1 の MultiPV は全候補を 1 回ずつ全窓で評価する方が重複探索がなく高速。
    for (std::size_t i = 0; i < root_moves.size(); ++i) {
        if (main_w.should_stop()) {
            main_w.mark_aborted();
            break;
        }
        RootMove& rm = root_moves[i];
        main_w.begin_root_move(work_pos, rm.move, i);
        rm.score = main_w.search_root_move(work_pos, rm.move, 1, -kInfinity, kInfinity);
        if (main_w.aborted()) break;
        rm.bound = ScoreBound::Exact;
        rm.pv = main_w.build_pv(root_, rm.move, pv_length(1, rm.score));
        if (options_.show_refutations) main_w.record_refutation(root_, rm.move, 1, i);
        main_w.publish_line(true);
    }
    main_w.flush_nodes();
    last_hashfull_ = main_w.hashfull_permille();
    if (main_w.aborted()) return pass;

    std::stable_sort(root_moves.begin(), root_moves.end(),
                     [](const RootMove& a, const RootMove& b) {
                         if (a.score != b.score) return a.score > b.score;
                         return a.order_score > b.order_score;
                     });
    for (int pv_i = 0; pv_i < multi_pv_; ++pv_i) {
        prev_multipv_scores[static_cast<std::size_t>(pv_i)] =
            root_moves[static_cast<std::size_t>(pv_i)].score;
    }
    pass.found = true;
    pass.best_index = 0;
    pass.best_move = root_moves[0].move;
    pass.best_score = root_moves[0].score;
    return pass;
}

RootPass RootSearchController::run_multipv_iteration(SearchWorker& main_w,
                                                     Position& work_pos,
                                                     std::vector<RootMove>& root_moves,
                                                     int depth,
                                                     std::vector<int>& prev_multipv_scores) {
    RootPass pass;
    const int default_asp = main_w.eval().params().default_aspiration_width;
    // Stockfish 式除外手 MultiPV ループ: 各 PV スロットで PVS + aspiration を活用する。
    bool aborted = false;
    for (int pv_idx = 0; pv_idx < multi_pv_; ++pv_idx) {
        const std::size_t start_i = static_cast<std::size_t>(pv_idx);
        AspirationWindow window = make_aspiration_window(
            options_, default_asp, depth, result_.completed_depth > 0 ? result_.completed_depth : 0,
            prev_multipv_scores[start_i], 0);
        RootPass pv_pass;
        for (;;) {
            pv_pass = search_root_pvs(main_w, work_pos, root_moves, start_i, depth,
                                      window.alpha, window.beta, options_.show_refutations);
            if (main_w.aborted() || !pv_pass.found || window.contains(pv_pass.best_score)) {
                break;
            }
            window.widen(pv_pass.best_score);
        }
        if (main_w.aborted() || !pv_pass.found) {
            aborted = true;
            break;
        }
        if (pv_pass.best_index != start_i) {
            std::swap(root_moves[start_i], root_moves[pv_pass.best_index]);
        }
        root_moves[start_i].score = pv_pass.best_score;
        root_moves[start_i].bound = ScoreBound::Exact;
        root_moves[start_i].pv =
            main_w.build_pv(root_, root_moves[start_i].move, pv_length(depth, pv_pass.best_score));
        prev_multipv_scores[start_i] = pv_pass.best_score;
    }
    main_w.flush_nodes();
    last_hashfull_ = main_w.hashfull_permille();
    if (aborted) return pass;

    std::stable_sort(root_moves.begin(),
                     root_moves.begin() + static_cast<std::ptrdiff_t>(multi_pv_),
                     [](const RootMove& a, const RootMove& b) {
                         if (a.score != b.score) return a.score > b.score;
                         return a.order_score > b.order_score;
                     });
    pass.found = true;
    pass.best_index = 0;
    pass.best_move = root_moves[0].move;
    pass.best_score = root_moves[0].score;
    return pass;
}

RootPass RootSearchController::run_aspiration_iteration(SearchWorker& main_w,
                                                        Position& work_pos,
                                                        std::vector<RootMove>& root_moves,
                                                        int depth,
                                                        bool split) {
    RootPass pass;
    const int default_asp = main_w.eval().params().default_aspiration_width;
    AspirationWindow window = make_aspiration_window(
        options_, default_asp, depth, multi_pv_ == 1 ? result_.completed_depth : 0,
        result_.score_cp, 0);
    RootPass proven;  // この反復で alpha を超えた最新の結果（中断時に採用する）
    int fail_highs = 0;
    for (;;) {
        for (auto& rm : root_moves) {
            rm.score = -kInfinity;
            rm.bound = ScoreBound::Upper;
        }
        if (split) {
            pass = search_root_split(root_moves, depth, window.alpha, window.beta);
        } else {
            // 窓の上端を超え続ける間は少し浅く読み、広げた窓で値を確かめるのを急ぐ。
            const int search_depth = std::max(1, depth - std::min(fail_highs, 4));
            pass = search_root_pvs(main_w, work_pos, root_moves, 0, search_depth, window.alpha,
                                   window.beta, options_.show_refutations);
            main_w.flush_nodes();
            last_hashfull_ = main_w.hashfull_permille();
        }
        if (pass.found && pass.best_score > window.alpha) {
            proven = pass;
            if (pass.best_score >= window.beta) proven.bound = ScoreBound::Lower;
        }
        if (main_w.aborted() || !pass.found || window.contains(pass.best_score)) break;

        SearchInfo info;
        info.depth = depth;
        info.seldepth = main_w.seldepth();
        info.score_cp = pass.best_score;
        info.score_bound =
            pass.best_score <= window.alpha ? ScoreBound::Upper : ScoreBound::Lower;
        info.elapsed_ms = shared_.time.elapsed_ms();
        info.nodes = reported_nodes();
        info.hashfull_permille = last_hashfull_;
        info.pv = main_w.build_pv(root_, pass.best_move, pv_length(depth, pass.best_score));
        reporter_.emit(std::move(info));
        // fail-high した手を先頭へ移し、広げた窓で最初に読み直す。
        if (!split && pass.best_score >= window.beta && pass.best_index > 0) {
            std::rotate(root_moves.begin(),
                        root_moves.begin() + static_cast<std::ptrdiff_t>(pass.best_index),
                        root_moves.begin() + static_cast<std::ptrdiff_t>(pass.best_index) + 1);
            proven.best_index = 0;
        }
        fail_highs = pass.best_score >= window.beta ? fail_highs + 1 : 0;
        window.widen(pass.best_score);
    }
    if (main_w.aborted()) {
        pass = proven;
        pass.partial = true;
    }
    return pass;
}

void RootSearchController::publish_iteration(SearchWorker& main_w,
                                             std::vector<RootMove>& root_moves,
                                             const RootPass& pass,
                                             int depth,
                                             bool split) {
    const CompactMove best_move = pass.best_move;
    const int best_score = pass.best_score;

    SearchWorker& winner = split ? worker(root_moves[pass.best_index].worker_index) : main_w;
    if (split && policy_.copy_winner_histories) main_w.set_histories(winner.histories());
    main_w.store_root_result(root_, depth, best_score, best_move);
    const std::string pv =
        (!split && multi_pv_ > 1)
            ? root_moves[0].pv
            : winner.build_pv(root_, best_move, pv_length(depth, best_score));

    result_.best_move = best_move.to_move();
    result_.has_best_move = true;
    result_.score_cp = best_score;
    result_.completed_depth = depth;
    if (shared_.lazy_smp && depth <= kMaxDepth) {
        shared_.completed_depths[static_cast<std::size_t>(depth)].fetch_add(
            1, std::memory_order_relaxed);
    }
    result_.nodes = reported_nodes();
    result_.elapsed_ms = shared_.time.elapsed_ms();
    result_.hashfull_permille = last_hashfull_;

    SearchInfo info;
    info.depth = depth;
    info.seldepth = main_w.seldepth();
    info.hashfull_permille = last_hashfull_;
    info.nodes = result_.nodes;
    info.elapsed_ms = result_.elapsed_ms;
    if (multi_pv_ == 1) {
        result_.pv = pv;
        info.score_cp = best_score;
        info.pv = pv;
        reporter_.emit(std::move(info));
        return;
    }

    if (split) {
        std::sort(root_moves.begin(), root_moves.end(),
                  [](const RootMove& a, const RootMove& b) {
                      if (a.score != b.score) return a.score > b.score;
                      return a.order_score > b.order_score;
                  });
    }
    result_.best_move = root_moves.front().move.to_move();
    result_.score_cp = root_moves.front().score;
    for (int pv_i = 0; pv_i < multi_pv_; ++pv_i) {
        RootMove& rm = root_moves[static_cast<std::size_t>(pv_i)];
        if (split) {
            rm.pv = worker(rm.worker_index).build_pv(root_, rm.move, pv_length(depth, rm.score));
        }
        info.score_cp = rm.score;
        info.multipv = pv_i + 1;
        info.show_multipv = true;
        info.pv = rm.pv;
        reporter_.emit(info);
    }
    result_.pv = root_moves.front().pv;
}

// 中断した反復でも、窓の下限を超えると確かめた手があれば最善手として採用する。
void RootSearchController::adopt_partial_iteration(SearchWorker& main_w, const RootPass& pass,
                                                   int depth) {
    if (!result_.has_best_move || result_.completed_depth <= 0) return;
    partial_depth_ = depth;
    result_.nodes = reported_nodes();
    result_.elapsed_ms = shared_.time.elapsed_ms();
    result_.best_move = pass.best_move.to_move();
    result_.score_cp = pass.best_score;
    result_.pv = main_w.build_pv(root_, pass.best_move, pv_length(depth, pass.best_score));
    SearchInfo info;
    info.depth = depth;
    info.seldepth = main_w.seldepth();
    info.hashfull_permille = last_hashfull_;
    info.score_cp = pass.best_score;
    info.score_bound = pass.bound;
    info.nodes = result_.nodes;
    info.elapsed_ms = result_.elapsed_ms;
    info.pv = result_.pv;
    reporter_.emit(std::move(info));
}

bool RootSearchController::observe_iteration_time(int depth,
                                                  int best_score,
                                                  int stable_iterations,
                                                  int score_drop,
                                                  int previous_iteration_ms,
                                                  bool split,
                                                  const std::vector<RootMove>& root_moves,
                                                  const RootPass& pass) {
    IterationSummary summary;
    summary.depth = depth;
    summary.stable_iterations = stable_iterations;
    summary.score_drop = score_drop;
    summary.score_cp = best_score;
    summary.iteration_ms = result_.elapsed_ms - previous_iteration_ms;
    summary.mate_found = std::abs(best_score) >= kMateThreshold;
    summary.single_legal_move = (legal_.size() == 1);
    summary.multi_pv = (multi_pv_ != 1);
    if (depth >= 5 && !split && multi_pv_ == 1) {
        std::uint64_t total_iter_nodes = 0;
        for (const auto& rm : root_moves) total_iter_nodes += rm.nodes;
        if (total_iter_nodes > 0) {
            summary.best_move_node_fraction =
                static_cast<double>(root_moves[pass.best_index].nodes) /
                static_cast<double>(total_iter_nodes);
        }
    }
    shared_.time.observe_iteration(summary);
    return shared_.time.should_stop_after_iteration(summary);
}

void RootSearchController::run_main_iterative(bool split) {
    SearchWorker& main_w = main_worker();
    Position work_pos = root_;
    CompactMove previous_best = fallback_;
    int stable_iterations = 0;
    int previous_score = 0;
    int previous_iteration_ms = 0;
    std::vector<std::uint64_t> previous_nodes(legal_.size(), 0);
    std::vector<int> prev_multipv_scores(static_cast<std::size_t>(multi_pv_), 0);

    for (int depth = 1; depth <= options_.max_depth; ++depth) {
        if (coordinator_should_stop()) break;
        for (std::size_t i = 0; i < (split ? worker_count_ : 1U); ++i) {
            worker(i).set_iteration_depth(depth);
        }

        auto root_moves = order_root_moves(main_w, previous_best, previous_nodes, 0, false);
        if (options_.show_refutations) {
            std::vector<CompactMove> ordered_moves;
            ordered_moves.reserve(root_moves.size());
            for (const auto& rm : root_moves) ordered_moves.push_back(rm.move);
            reporter_.reset_refutations(ordered_moves);
        }

        RootPass pass;
        if (!split && multi_pv_ > 1 && depth == 1) {
            pass = run_multipv_depth1(main_w, work_pos, root_moves, prev_multipv_scores);
        } else if (!split && multi_pv_ > 1) {
            pass = run_multipv_iteration(main_w, work_pos, root_moves, depth, prev_multipv_scores);
        } else {
            pass = run_aspiration_iteration(main_w, work_pos, root_moves, depth, split);
        }
        if (!pass.found) break;
        if (pass.partial) {
            adopt_partial_iteration(main_w, pass, depth);
            break;
        }

        stable_iterations = (previous_best == pass.best_move) ? (stable_iterations + 1) : 0;
        const int score_drop = result_.completed_depth > 0 ? (previous_score - pass.best_score) : 0;
        previous_score = pass.best_score;
        previous_best = pass.best_move;
        record_root_nodes(previous_nodes, legal_, root_moves);

        publish_iteration(main_w, root_moves, pass, depth, split);

        if (observe_iteration_time(depth, pass.best_score, stable_iterations, score_drop,
                                   previous_iteration_ms, split, root_moves, pass)) {
            break;
        }
        previous_iteration_ms = result_.elapsed_ms;
    }
}

void RootSearchController::run_lazy_helper(std::size_t worker_index) {
    SearchWorker& helper = worker(worker_index);
    Position work_pos = root_;
    const std::size_t skip_index =
        (worker_index > 0 ? worker_index - 1 : 0) % kHelperSkipSize.size();
    const int skip_size = kHelperSkipSize[skip_index];
    const int skip_phase = kHelperSkipPhase[skip_index];
    const int skip_quorum = std::max(1, static_cast<int>((worker_count_ + 1) / 2));
    const int default_asp = helper.eval().params().default_aspiration_width;

    CompactMove previous_best = fallback_;
    int last_score = 0;
    int completed = 0;
    helper.set_lazy_result({});
    std::vector<std::uint64_t> previous_nodes(legal_.size(), 0);

    for (int depth = 1; depth <= options_.max_depth; ++depth) {
        if (helper.should_stop()) break;
        if (depth > 1 && depth < options_.max_depth) {
            const int completed_here =
                depth <= kMaxDepth
                    ? shared_.completed_depths[static_cast<std::size_t>(depth)].load(
                          std::memory_order_relaxed)
                    : 0;
            if (completed_here >= skip_quorum ||
                (depth > 2 && ((depth + skip_phase) / skip_size) % 2 != 0)) {
                continue;
            }
        }
        helper.set_iteration_depth(depth);

        auto root_moves = order_root_moves(helper, previous_best, previous_nodes, worker_index, true);
        AspirationWindow window = make_aspiration_window(
            options_, default_asp, depth, completed, last_score,
            static_cast<int>((worker_index % 3) * 15));
        RootPass pass;
        RootPass proven;  // この反復で alpha を超えた最新の結果（中断時に投票へ使う）
        for (;;) {
            pass = search_root_pvs(helper, work_pos, root_moves, 0, depth, window.alpha, window.beta,
                                   false);
            if (pass.found && pass.best_score > window.alpha) proven = pass;
            if (helper.aborted() || !pass.found || window.contains(pass.best_score)) break;
            window.widen(pass.best_score);
        }
        if (helper.aborted() && proven.found) {
            helper.set_lazy_result({depth, proven.best_move, proven.best_score});
        }
        if (helper.aborted() || !pass.found) break;

        previous_best = pass.best_move;
        last_score = pass.best_score;
        completed = depth;
        helper.set_lazy_result({depth, pass.best_move, pass.best_score});
        if (depth <= kMaxDepth) {
            shared_.completed_depths[static_cast<std::size_t>(depth)].fetch_add(
                1, std::memory_order_relaxed);
        }
        record_root_nodes(previous_nodes, legal_, root_moves);
        helper.store_root_result(root_, depth, pass.best_score, pass.best_move);
    }
    helper.publish_line(true);
    helper.flush_nodes();
}

void RootSearchController::run_lazy_smp() {
    const bool use_dfpn_helper = should_run_concurrent_dfpn();
    const std::size_t dfpn_worker_slot = use_dfpn_helper ? (worker_count_ - 1) : worker_count_;
    std::vector<Move> dfpn_line;
    std::uint64_t dfpn_nodes = 0;

    context_.team->run_all(worker_count_, [&](std::size_t worker_index) {
        if (worker_index == 0) {
            struct SignalStop {
                std::atomic_bool& flag;
                ~SignalStop() { flag.store(true, std::memory_order_release); }
            } signal_stop{shared_.stop_search};
            run_main_iterative(false);
            main_worker().flush_nodes();
        } else if (use_dfpn_helper && worker_index == dfpn_worker_slot) {
            run_dfpn_helper(dfpn_line, dfpn_nodes);
            if (dfpn_line.empty() && !shared_.stop_search.load(std::memory_order_relaxed)) {
                run_lazy_helper(worker_index);
            }
        } else {
            run_lazy_helper(worker_index);
        }
    });
    for (std::size_t i = 1; i < worker_count_; ++i) {
        worker(i).flush_nodes();
        main_worker().merge_seldepth(worker(i).seldepth());
    }
    vote_lazy_results();
    if (!dfpn_line.empty()) {
        adopt_dfpn_mate_if_better(dfpn_line, dfpn_nodes);
    } else if (result_.has_best_move) {
        result_.nodes = reported_nodes();
    }
}

void RootSearchController::vote_lazy_results() {
    const int main_depth = std::max(result_.completed_depth, partial_depth_);
    std::vector<LazyVote> votes;
    votes.reserve(worker_count_);
    if (result_.has_best_move && result_.completed_depth > 0) {
        votes.push_back({CompactMove::from_move(result_.best_move), result_.score_cp,
                         main_depth});
    }
    for (std::size_t i = 1; i < worker_count_; ++i) {
        const auto& c = worker(i).lazy_result();
        if (c.depth > 0 && c.best_move.is_valid()) {
            votes.push_back({c.best_move, c.score, c.depth});
        }
    }
    if (votes.size() < 2) return;

    const std::size_t chosen_index =
        select_lazy_vote(votes, main_worker().eval().params().smp_vote_offset);
    const LazyVote& chosen = votes[chosen_index];
    if (result_.has_best_move && chosen.move == CompactMove::from_move(result_.best_move) &&
        chosen.depth <= main_depth) {
        return;
    }
    result_.best_move = chosen.move.to_move();
    result_.has_best_move = true;
    result_.score_cp = chosen.score;
    result_.completed_depth = std::max(result_.completed_depth, chosen.depth);
    result_.nodes = reported_nodes();
    result_.elapsed_ms = shared_.time.elapsed_ms();
    result_.pv = main_worker().build_pv(root_, chosen.move, pv_length(result_.completed_depth, chosen.score));

    SearchInfo info;
    info.depth = result_.completed_depth;
    info.seldepth = main_worker().seldepth();
    info.hashfull_permille = last_hashfull_;
    info.score_cp = result_.score_cp;
    info.nodes = result_.nodes;
    info.elapsed_ms = result_.elapsed_ms;
    info.pv = result_.pv;
    reporter_.emit(std::move(info));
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

SearchResult run_root_search(RootSearchContext& context,
                             const Position& root,
                             const SearchOptions& requested,
                             std::atomic_bool& stop,
                             const std::function<void(const SearchInfo&)>& on_info) {
    RootSearchController controller(context, root, requested, stop, on_info);
    return controller.execute();
}

}  // namespace shogi

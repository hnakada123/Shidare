// 空間ピグー混雑課金＋シャード分割共有証明ストア＋ポートフォリオによる常駐並列 df-pn 探索の実装。

#include "tsume_parallel_dfpn.h"

#include <algorithm>
#include <array>
#include <utility>

namespace shogi {

namespace {

constexpr std::size_t kMaxFallbackCache = 2;

std::size_t ceil_pow2(std::size_t v) noexcept {
    std::size_t p = 1;
    while (p < v) p *= 2;
    return p;
}

bool is_decisive(const TsumeDfpnSearch::Result& res, bool want_line, bool require_exact) {
    using Status = TsumeDfpnSearch::Status;
    if (res.status == Status::NoMate || res.status == Status::TooLong) return true;
    if (res.status == Status::Mate) {
        if (require_exact && !res.exact) return false;
        return !want_line || static_cast<int>(res.line.size()) == res.plies;
    }
    return false;
}

}  // namespace

int TsumeParallelDfpnSearch::default_thread_count() {
    const unsigned int hw = std::thread::hardware_concurrency();
    const int ideal = hw > 0 ? static_cast<int>(hw) : 4;
    return std::clamp(ideal / 2, 1, 4);
}

TsumeParallelDfpnSearch::TsumeParallelDfpnSearch(int threads)
    : TsumeParallelDfpnSearch(threads, ParallelOptions{}, TsumeDfpnSearch::TableLimits{}) {}

TsumeParallelDfpnSearch::TsumeParallelDfpnSearch(int threads, ParallelOptions options,
                                                 TsumeDfpnSearch::TableLimits table_limits)
    : thread_count_(std::clamp(threads, 1, kMaxThreads)),
      options_(options),
      table_limits_(table_limits) {
    // thread_count == 1 では run_pooled_single を直接使うため solvers_[0] を無駄確保しない
    if (thread_count_ <= 1) return;

    if (options_.enable_lemma_sharing) {
        shared_board_table_.configure_buckets(table_limits_.recommended_board_buckets());
    }

    // 並列時のワーカー固有表（PathDisproof）はワーカー数で分割し総予算内に収める。
    // 見積もり・結論は共有 UnifiedBoardTable を使うためワーカー固有の EstimateTable は極小とする。
    const std::size_t split_div = ceil_pow2(static_cast<std::size_t>(thread_count_));
    TsumeDfpnSearch::TableLimits worker_limits = table_limits_;
    if (options_.enable_lemma_sharing) {
        worker_limits.max_estimate_buckets = tsume_proof::kMinSlots;
        worker_limits.initial_estimate_buckets = tsume_proof::kMinSlots;
    } else {
        worker_limits.max_estimate_buckets =
            std::max(tsume_proof::kMinSlots, table_limits_.max_estimate_buckets / split_div);
        worker_limits.initial_estimate_buckets =
            std::min(worker_limits.initial_estimate_buckets, worker_limits.max_estimate_buckets);
    }
    worker_limits.max_path_disproof_slots =
        std::max(tsume_proof::kMinSlots, table_limits_.max_path_disproof_slots / split_div);
    worker_limits.initial_path_disproof_slots =
        std::min(worker_limits.initial_path_disproof_slots, worker_limits.max_path_disproof_slots);

    const bool use_local_conclusions = !options_.enable_lemma_sharing;
    results_.resize(static_cast<std::size_t>(thread_count_));
    worker_configs_.resize(static_cast<std::size_t>(thread_count_));
    solvers_.reserve(static_cast<std::size_t>(thread_count_));
    for (int t = 0; t < thread_count_; ++t) {
        solvers_.emplace_back(worker_limits, use_local_conclusions);
    }

    configure_workers();
    threads_.reserve(static_cast<std::size_t>(thread_count_));
    try {
        for (int t = 0; t < thread_count_; ++t) {
            threads_.emplace_back(&TsumeParallelDfpnSearch::worker_loop, this, t);
        }
    } catch (...) {
        shutdown();
        throw;
    }
}

TsumeParallelDfpnSearch::~TsumeParallelDfpnSearch() {
    shutdown();
}

void TsumeParallelDfpnSearch::shutdown() {
    if (threads_.empty()) return;
    local_stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(sync_mutex_);
        shutdown_ = true;
        ++epoch_;
    }
    cv_start_.notify_all();
    for (std::thread& th : threads_) {
        if (th.joinable()) th.join();
    }
    threads_.clear();
}

void TsumeParallelDfpnSearch::request_abort() {
    aborted_permanently_.store(true, std::memory_order_release);
    local_stop_.store(true, std::memory_order_release);
}

void TsumeParallelDfpnSearch::configure_workers() {
    static constexpr std::array<std::uint64_t, 8> kSeeds = {
        0ULL,
        0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL,
        0xD6E8FEB86659FD93ULL, 0xA5A3564E27F8862DULL, 0x3C6EF372FE94F82AULL, 0x510E527FADE682D1ULL,
    };
    static constexpr std::array<int, 8> kMargins = {2, 3, 4, 1, 2, 5, 3, 4};
    static constexpr std::array<int, 8> kAtkVariants = {0, 0, 1, 2, 1, 0, 2, 3};
    static constexpr std::array<bool, 8> kSettlePriors = {true, true, false, true, true, false, true, false};
    static constexpr std::array<std::uint32_t, 8> kUnguarded = {2, 3, 2, 3, 0, 2, 3, 4};

    for (int t = 0; t < thread_count_; ++t) {
        const std::size_t idx = static_cast<std::size_t>(t);
        const std::size_t slot = idx & 7U;
        tsume_internal::DfpnConfig cfg;
        cfg.pigou_depth_limit = options_.pigou_depth_limit;
        cfg.pigou_mult = options_.pigou_mult;
        cfg.pigou_add = options_.pigou_add;
        if (options_.enable_portfolio) {
            cfg.margin_div = kMargins[slot];
            cfg.attack_pn_variant = kAtkVariants[slot];
            cfg.use_settle_prev_pn_prior = kSettlePriors[slot];
            cfg.unguarded_drop_penalty = kUnguarded[slot];
            cfg.tie_break_seed =
                (idx == 0) ? 0ULL : (kSeeds[slot] ^ (idx * 0x9E3779B97F4A7C15ULL));
        }
        worker_configs_[idx] = cfg;
    }
}

TsumeParallelDfpnSearch::Result TsumeParallelDfpnSearch::solve(
    const Position& position, Color attacker, int max_plies, int time_limit_ms,
    const std::atomic_bool& stop, const std::atomic_bool* also_stop, bool use_learned_order) {
    RunOptions opts;
    opts.use_learned_order = use_learned_order;
    return run_search(position, attacker, max_plies, time_limit_ms, stop, also_stop, false, opts);
}

TsumeParallelDfpnSearch::Result TsumeParallelDfpnSearch::solve_line(
    const Position& position, Color attacker, int max_plies, int time_limit_ms,
    const std::atomic_bool& stop, const std::atomic_bool* also_stop, bool use_learned_order) {
    RunOptions opts;
    opts.use_learned_order = use_learned_order;
    return run_search(position, attacker, max_plies, time_limit_ms, stop, also_stop, true, opts);
}

TsumeParallelDfpnSearch::Result TsumeParallelDfpnSearch::solve_ex(
    const Position& position, Color attacker, int max_plies, int time_limit_ms,
    const std::atomic_bool& stop, const std::atomic_bool* also_stop, bool want_line,
    const RunOptions& run_options) {
    return run_search(position, attacker, max_plies, time_limit_ms, stop, also_stop, want_line,
                      run_options);
}

TsumeParallelDfpnSearch::Result TsumeParallelDfpnSearch::run_pooled_single(
    const Position& position, Color attacker, int max_plies, int time_limit_ms,
    const std::atomic_bool& stop, const std::atomic_bool* also_stop, bool want_line,
    const RunOptions& run_options) {
    std::unique_ptr<TsumeDfpnSearch> solver;
    {
        std::lock_guard<std::mutex> lock(fallback_mutex_);
        if (!fallback_idle_.empty()) {
            solver = std::move(fallback_idle_.back());
            fallback_idle_.pop_back();
        }
    }
    if (!solver) solver = std::make_unique<TsumeDfpnSearch>(table_limits_, true);

    tsume_internal::DfpnConfig cfg;
    cfg.use_learned_order = run_options.use_learned_order;

    tsume_internal::SolveRequest req;
    req.max_plies = max_plies;
    req.time_limit_ms = time_limit_ms;
    req.node_limit = run_options.node_limit;
    req.want_line = want_line;
    req.verify_min_length = run_options.verify_min_length;
    req.excluded_root_moves = run_options.excluded_root_moves;

    tsume_internal::SolveObserver obs;
    obs.stops = tsume_proof::StopGroup{{{&aborted_permanently_, &stop, also_stop}}};
    obs.shared_nodes = run_options.shared_nodes;
    obs.shared_node_limit = run_options.shared_nodes != nullptr ? run_options.node_limit : 0;
    obs.progress_depth = run_options.progress_depth;
    obs.progress_hashfull = run_options.progress_hashfull;
    obs.progress_best_plies = run_options.progress_best_plies;
    obs.live_board_table = run_options.live_board_table;

    const Result result = solver->solve_request(position, attacker, cfg, req, obs);

    {
        std::lock_guard<std::mutex> lock(fallback_mutex_);
        if (fallback_idle_.size() < kMaxFallbackCache) {
            fallback_idle_.push_back(std::move(solver));
        }
    }
    return result;
}

TsumeParallelDfpnSearch::Result TsumeParallelDfpnSearch::run_search(
    const Position& position, Color attacker, int max_plies, int time_limit_ms,
    const std::atomic_bool& stop, const std::atomic_bool* also_stop, bool want_line,
    const RunOptions& run_options) {
    if (thread_count_ <= 1) {
        return run_pooled_single(position, attacker, max_plies, time_limit_ms, stop, also_stop,
                                 want_line, run_options);
    }
    std::unique_lock<std::mutex> busy_lock(busy_mutex_, std::try_to_lock);
    if (!busy_lock.owns_lock()) {
        return run_pooled_single(position, attacker, max_plies, time_limit_ms, stop, also_stop,
                                 want_line, run_options);
    }
    if (aborted_permanently_.load(std::memory_order_acquire) ||
        stop.load(std::memory_order_relaxed) ||
        (also_stop != nullptr && also_stop->load(std::memory_order_relaxed))) {
        Result cancelled;
        cancelled.status = Status::Cancelled;
        cancelled.termination = TsumeDfpnSearch::TerminationReason::Cancelled;
        return cancelled;
    }

    if (options_.enable_lemma_sharing) shared_board_table_.begin_search(false);
    congestion_.clear();
    shared_best_plies_.store(tsume_proof::kUnlimited, std::memory_order_relaxed);
    internal_shared_nodes_.store(0, std::memory_order_relaxed);
    local_stop_.store(false, std::memory_order_release);
    if (aborted_permanently_.load(std::memory_order_acquire)) {
        local_stop_.store(true, std::memory_order_release);
        Result cancelled;
        cancelled.status = Status::Cancelled;
        cancelled.termination = TsumeDfpnSearch::TerminationReason::Cancelled;
        return cancelled;
    }
    winner_.store(-1, std::memory_order_relaxed);
    job_pos_ = position;
    job_attacker_ = attacker;
    job_max_plies_ = max_plies;
    job_time_limit_ms_ = time_limit_ms;
    job_want_line_ = want_line;
    job_run_options_ = run_options;
    if (job_run_options_.shared_nodes == nullptr && job_run_options_.node_limit > 0) {
        job_run_options_.shared_nodes = &internal_shared_nodes_;
    }
    job_stop_ = &stop;
    job_also_stop_ = also_stop;

    {
        std::lock_guard<std::mutex> lock(sync_mutex_);
        active_workers_ = thread_count_;
        ++epoch_;
    }
    cv_start_.notify_all();

    {
        std::unique_lock<std::mutex> lock(sync_mutex_);
        cv_done_.wait(lock, [this]() { return active_workers_ == 0; });
    }

    const bool externally_stopped =
        aborted_permanently_.load(std::memory_order_acquire) ||
        stop.load(std::memory_order_relaxed) ||
        (also_stop != nullptr && also_stop->load(std::memory_order_relaxed));
    return collect_result(want_line, job_run_options_.verify_min_length, externally_stopped);
}

TsumeParallelDfpnSearch::Result TsumeParallelDfpnSearch::collect_result(
    bool want_line, bool require_exact, bool externally_stopped) const {
    using Term = TsumeDfpnSearch::TerminationReason;
    int chosen = winner_.load(std::memory_order_acquire);
    if (chosen < 0) {
        chosen = 0;
        for (int t = 0; t < thread_count_; ++t) {
            const Result& r = results_[static_cast<std::size_t>(t)];
            if (is_decisive(r, want_line, require_exact)) {
                chosen = t;
                break;
            }
            if (r.status == Status::Mate &&
                (results_[static_cast<std::size_t>(chosen)].status != Status::Mate ||
                 r.plies < results_[static_cast<std::size_t>(chosen)].plies)) {
                chosen = t;
            }
        }
    }
    Result out = results_[static_cast<std::size_t>(chosen)];
    if (externally_stopped && !is_decisive(out, want_line, require_exact)) {
        out.status = Status::Cancelled;
        out.termination = Term::Cancelled;
    } else if (!is_decisive(out, want_line, require_exact)) {
        // 全ワーカーが TableOrDepthLimit で終了した場合のみ exhausted 扱いとする
        bool all_table_or_depth = true;
        for (const Result& r : results_) {
            if (r.termination == Term::Timeout) {
                out.termination = Term::Timeout;
                all_table_or_depth = false;
                break;
            }
            if (r.termination == Term::NodeLimit) {
                out.termination = Term::NodeLimit;
                all_table_or_depth = false;
                break;
            }
            if (r.termination != Term::TableOrDepthLimit) {
                all_table_or_depth = false;
            }
        }
        if (all_table_or_depth) out.termination = Term::TableOrDepthLimit;
    }

    std::uint64_t total_nodes = 0;
    std::uint64_t total_discarded =
        options_.enable_lemma_sharing ? shared_board_table_.discarded_count() : 0;
    for (const Result& r : results_) {
        total_nodes += r.nodes;
        total_discarded += r.discarded_verdicts;
    }
    out.nodes = total_nodes;
    out.discarded_verdicts = total_discarded;
    return out;
}

void TsumeParallelDfpnSearch::worker_loop(int worker_index) {
    const std::size_t idx = static_cast<std::size_t>(worker_index);
    std::uint64_t seen_epoch = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(sync_mutex_);
            cv_start_.wait(lock, [this, seen_epoch]() { return epoch_ != seen_epoch; });
            seen_epoch = epoch_;
            if (shutdown_) return;
        }
        Result res;
        try {
            tsume_internal::DfpnConfig cfg = worker_configs_[idx];
            cfg.use_learned_order = job_run_options_.use_learned_order;

            tsume_internal::SolveRequest req;
            req.max_plies = job_max_plies_;
            req.time_limit_ms = job_time_limit_ms_;
            req.node_limit = job_run_options_.node_limit;
            req.want_line = job_want_line_;
            req.verify_min_length = job_run_options_.verify_min_length;
            req.excluded_root_moves = job_run_options_.excluded_root_moves;

            tsume_internal::SolveObserver obs;
            obs.stops = tsume_proof::StopGroup{{{&local_stop_, job_stop_, job_also_stop_}}};
            obs.shared_nodes = job_run_options_.shared_nodes;
            obs.shared_node_limit =
                job_run_options_.shared_nodes != nullptr ? job_run_options_.node_limit : 0;
            obs.progress_depth = job_run_options_.progress_depth;
            obs.progress_hashfull = job_run_options_.progress_hashfull;
            obs.progress_best_plies = job_run_options_.progress_best_plies;
            obs.live_board_table = job_run_options_.live_board_table;
            if (options_.enable_shared_best_plies) obs.shared_best_plies = &shared_best_plies_;
            obs.worker_index = worker_index;
            obs.worker_count = thread_count_;
            if (options_.enable_pigou) obs.congestion = &congestion_;
            if (options_.enable_lemma_sharing) obs.board_table = &shared_board_table_;

            res = solvers_[idx].solve_request(job_pos_, job_attacker_, cfg, req, obs);
        } catch (...) {
            res = Result{};
        }
        results_[idx] = std::move(res);
        if (is_decisive(results_[idx], job_want_line_, job_run_options_.verify_min_length)) {
            int expected = -1;
            if (winner_.compare_exchange_strong(expected, worker_index, std::memory_order_acq_rel)) {
                local_stop_.store(true, std::memory_order_release);
            }
        }
        {
            std::lock_guard<std::mutex> lock(sync_mutex_);
            if (--active_workers_ == 0) cv_done_.notify_one();
        }
    }
}

}  // namespace shogi

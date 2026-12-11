// 空間ピグー混雑課金＋獲得免疫結論共有＋ポートフォリオによる常駐並列 df-pn 探索の実装。

#include "tsume_parallel_dfpn.h"

#include <algorithm>
#include <array>
#include <utility>

namespace shogi {

namespace {

constexpr std::size_t kMaxFallbackCache = 2;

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
      table_limits_(table_limits),
      results_(static_cast<std::size_t>(thread_count_)) {
    // 共有レマハブの上限も表規模に応じてスケールする（131K〜2M 件）
    const std::size_t ref_cap = table_limits_.max_refutations > 0
                                    ? table_limits_.max_refutations
                                    : table_limits_.verdict_slots;
    hub_.set_limits(
        std::clamp<std::size_t>(table_limits_.max_proofs / 4, tsume_proof::SharedLemmaHub::kMaxSharedProofs,
                                std::size_t{1} << 21),
        std::clamp<std::size_t>(ref_cap / 4, tsume_proof::SharedLemmaHub::kMaxSharedRefs,
                                std::size_t{1} << 21));
    solvers_.reserve(static_cast<std::size_t>(thread_count_));
    for (int t = 0; t < thread_count_; ++t) {
        solvers_.emplace_back(table_limits_);
    }
    if (thread_count_ <= 1) return;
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
    static constexpr std::array<int, 8> kMargins = {2, 3, 4, 1, 2, 0, 3, 4};
    static constexpr std::array<int, 8> kAtkVariants = {0, 0, 1, 2, 1, 0, 2, 3};
    static constexpr std::array<bool, 8> kSettlePriors = {true, true, false, true, true, false, true, false};
    static constexpr std::array<std::uint32_t, 8> kUnguarded = {2, 3, 2, 3, 0, 2, 3, 4};

    for (int t = 0; t < thread_count_; ++t) {
        const std::size_t idx = static_cast<std::size_t>(t);
        TsumeDfpnSearch::SearchOptions opts;
        opts.worker_id = static_cast<std::uint16_t>(t);
        if (options_.enable_lemma_sharing) {
            opts.lemma_hub = &hub_;
            opts.min_share_work = options_.min_share_work;
            opts.sync_interval_mask = options_.sync_interval_mask;
        }
        if (options_.enable_shared_best_plies) {
            opts.shared_best_plies = &shared_best_plies_;
        }
        if (options_.enable_pigou) {
            opts.congestion = &congestion_;
            opts.pigou_depth_limit = options_.pigou_depth_limit;
            opts.pigou_mult = options_.pigou_mult;
            opts.pigou_add = options_.pigou_add;
        }
        if (options_.enable_portfolio) {
            opts.margin_div = kMargins[idx];
            opts.attack_pn_variant = kAtkVariants[idx];
            opts.use_settle_prev_pn_prior = kSettlePriors[idx];
            opts.unguarded_drop_penalty = kUnguarded[idx];
            opts.tie_break_seed = kSeeds[idx];
        }
        solvers_[idx].set_search_options(opts);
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
    if (!solver) solver = std::make_unique<TsumeDfpnSearch>(table_limits_);
    solver->set_use_learned_order(run_options.use_learned_order);
    solver->set_node_limit(run_options.node_limit);
    TsumeDfpnSearch::SearchOptions opts;
    opts.verify_min_length = run_options.verify_min_length;
    opts.excluded_root_moves = run_options.excluded_root_moves;
    opts.shared_nodes = run_options.shared_nodes;
    opts.shared_node_limit = run_options.shared_nodes != nullptr ? run_options.node_limit : 0;
    opts.progress_depth = run_options.progress_depth;
    opts.progress_hashfull = run_options.progress_hashfull;
    opts.progress_best_plies = run_options.progress_best_plies;
    solver->set_search_options(opts);

    const tsume_proof::StopGroup stops{{{&aborted_permanently_, &stop, also_stop}}};
    const Result result =
        solver->solve_with_stops(position, attacker, max_plies, time_limit_ms, stops, want_line);

    // 再利用時のポインタ残留を防ぐ
    solver->set_node_limit(0);
    solver->set_search_options(TsumeDfpnSearch::SearchOptions{});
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
        // 別の重い探索が常駐並列プールを使用中なら、再利用単一ソルバスロットで即座に処理する
        return run_pooled_single(position, attacker, max_plies, time_limit_ms, stop, also_stop,
                                 want_line, run_options);
    }
    if (aborted_permanently_.load(std::memory_order_acquire) ||
        stop.load(std::memory_order_relaxed) ||
        (also_stop != nullptr && also_stop->load(std::memory_order_relaxed))) {
        Result cancelled;
        cancelled.status = Status::Cancelled;
        return cancelled;
    }

    hub_.clear();
    congestion_.clear();
    shared_best_plies_.store(tsume_proof::kUnlimited, std::memory_order_relaxed);
    internal_shared_nodes_.store(0, std::memory_order_relaxed);
    local_stop_.store(false, std::memory_order_release);
    if (aborted_permanently_.load(std::memory_order_acquire)) {
        local_stop_.store(true, std::memory_order_release);
        Result cancelled;
        cancelled.status = Status::Cancelled;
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
    }
    std::uint64_t total_nodes = 0;
    std::uint64_t total_discarded = 0;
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
            TsumeDfpnSearch::SearchOptions opts = solvers_[idx].search_options();
            opts.verify_min_length = job_run_options_.verify_min_length;
            opts.excluded_root_moves = job_run_options_.excluded_root_moves;
            opts.shared_nodes = job_run_options_.shared_nodes;
            opts.shared_node_limit =
                job_run_options_.shared_nodes != nullptr ? job_run_options_.node_limit : 0;
            opts.progress_depth = job_run_options_.progress_depth;
            opts.progress_hashfull = job_run_options_.progress_hashfull;
            opts.progress_best_plies = job_run_options_.progress_best_plies;
            solvers_[idx].set_search_options(opts);
            solvers_[idx].set_use_learned_order(job_run_options_.use_learned_order);
            solvers_[idx].set_node_limit(job_run_options_.node_limit);
            const tsume_proof::StopGroup stops{{{&local_stop_, job_stop_, job_also_stop_}}};
            res = solvers_[idx].solve_with_stops(job_pos_, job_attacker_, job_max_plies_,
                                                 job_time_limit_ms_, stops, job_want_line_);
        } catch (...) {
            res = Result{};
        }
        {
            TsumeDfpnSearch::SearchOptions clean = solvers_[idx].search_options();
            clean.verify_min_length = true;
            clean.excluded_root_moves = nullptr;
            clean.shared_nodes = nullptr;
            clean.shared_node_limit = 0;
            clean.progress_depth = nullptr;
            clean.progress_hashfull = nullptr;
            clean.progress_best_plies = nullptr;
            solvers_[idx].set_search_options(clean);
            solvers_[idx].set_node_limit(0);
        }
        results_[idx] = res;
        if (is_decisive(res, job_want_line_, job_run_options_.verify_min_length)) {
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

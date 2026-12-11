// 詰将棋解答・玉方応手判定の公開ファサード。
// すべての探索制御は TsumeSession へ委譲し、プロセス共有プールとスレッド予算のみを管理する。

#include "tsume_solver.h"

#include "tsume_parallel_dfpn.h"
#include "tsume_session.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <utility>

namespace shogi {

namespace {

std::atomic<int> g_extra_threads{0};
std::mutex g_shared_pool_mutex;
std::shared_ptr<TsumeParallelDfpnSearch> g_shared_pool;

}  // namespace

void TsumeThreadBudget::Grant::release() noexcept {
    if (extra_ > 0) {
        g_extra_threads.fetch_sub(extra_, std::memory_order_release);
        extra_ = 0;
    }
}

int TsumeThreadBudget::max_extra_threads() noexcept {
    const unsigned int hw = std::thread::hardware_concurrency();
    const int ideal = hw > 0 ? static_cast<int>(hw) : 4;
    return std::clamp(ideal / 2, 1, 4) - 1;
}

TsumeThreadBudget::Grant TsumeThreadBudget::acquire(int maximum) noexcept {
    const int limit = max_extra_threads();
    const int want_extra = std::max(0, maximum - 1);
    int used = g_extra_threads.load(std::memory_order_acquire);
    int granted = 0;
    do {
        granted = std::clamp(limit - used, 0, want_extra);
    } while (granted > 0 &&
             !g_extra_threads.compare_exchange_weak(used, used + granted, std::memory_order_acq_rel,
                                                    std::memory_order_acquire));
    return Grant(granted);
}

static_assert(kTsumeDfpnMaxPlies == TsumeDfpnSearch::kMaxPlies,
              "kTsumeDfpnMaxPlies must match TsumeDfpnSearch::kMaxPlies");

void TsumeDfpnPoolDeleter::operator()(TsumeParallelDfpnSearch* pool) const noexcept {
    delete pool;
}

TsumeDfpnPoolPtr create_tsume_dfpn_pool(int threads, std::size_t memory_mb) {
    const TsumeDfpnSearch::TableLimits limits =
        TsumeDfpnSearch::TableLimits::for_memory_mb(memory_mb);
    return TsumeDfpnPoolPtr(
        new TsumeParallelDfpnSearch(threads, TsumeParallelDfpnSearch::ParallelOptions{}, limits));
}

int tsume_dfpn_pool_threads(const TsumeParallelDfpnSearch& pool) noexcept {
    return pool.thread_count();
}

int tsume_dfpn_thread_count(int threads) {
    return std::clamp(threads, 1, TsumeParallelDfpnSearch::kMaxThreads);
}

std::shared_ptr<TsumeParallelDfpnSearch> shared_tsume_dfpn_pool() {
    std::lock_guard<std::mutex> lock(g_shared_pool_mutex);
    if (!g_shared_pool) {
        g_shared_pool = std::make_shared<TsumeParallelDfpnSearch>();
    }
    return g_shared_pool;
}

void abort_shared_tsume_dfpn_pool() {
    std::shared_ptr<TsumeParallelDfpnSearch> old;
    {
        std::lock_guard<std::mutex> lock(g_shared_pool_mutex);
        old = std::move(g_shared_pool);
    }
    if (old) old->request_abort();
}

TsumeSolution solve_tsume(const Position& position, int time_limit_ms, const std::atomic_bool& stop,
                          int threads, int grace_ms, bool use_learned_order,
                          TsumeParallelDfpnSearch* dfpn_pool, TsumeDetailLevel detail_level) {
    TsumeSolveOptions opts;
    opts.post_search_level = TsumePostSearchLevel::MinLength;
    opts.root_is_and_if_checked = false;
    opts.node_limit = 0;
    opts.multi_pv = 1;
    opts.grace_ms = grace_ms;
    opts.use_learned_order = use_learned_order;
    opts.detail_level = detail_level;
    return solve_tsume_ex(position, time_limit_ms, stop, threads, opts, dfpn_pool);
}

TsumeSolution solve_tsume_ex(const Position& position, int time_limit_ms, const std::atomic_bool& stop,
                             int threads, const TsumeSolveOptions& options,
                             TsumeParallelDfpnSearch* dfpn_pool) {
    TsumeSession session;
    return session.solve_attack(position, time_limit_ms, stop, threads, options, dfpn_pool);
}

TsumeResult solve_tsume_defense(const Position& position, Color attacker, int remaining_plies,
                                int time_limit_ms, const std::atomic_bool& stop, int threads,
                                int grace_ms, bool use_learned_order,
                                TsumeParallelDfpnSearch* dfpn_pool) {
    TsumeSession session;
    return session.solve_defense(position, attacker, remaining_plies, time_limit_ms, stop, threads,
                                 grace_ms, use_learned_order, dfpn_pool);
}

}  // namespace shogi

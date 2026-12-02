#include "time_manager.h"

#include "search.h"

#include <algorithm>
#include <limits>

namespace shogi {

TimeAllocation allocate_time(const ClockInput& clock, const TimeSettings& settings) {
    // 残り時間 0 は無制限ではない。加算・秒読みを含む計算は 64 ビットで行う。
    const std::int64_t remaining = std::max(0, clock.remaining_ms);
    const std::int64_t increment = std::max(0, clock.increment_ms);
    const std::int64_t byoyomi = std::max(0, clock.byoyomi_ms);
    const int min_horizon = (increment > 0 || byoyomi > 0) ? 20 : 24;
    const int default_horizon = std::clamp(30 - std::max(0, clock.ply - 16) / 6, min_horizon, 30);
    const auto slice = remaining > 0 ? std::max<std::int64_t>(
        remaining / (clock.moves_to_go > 0 ? clock.moves_to_go : default_horizon), 50) : 0;
    const auto soft_target = std::max<std::int64_t>(
        0, slice * settings.slow_mover / 100 + increment + byoyomi - settings.network_delay_ms);
    const auto hard_cap = std::max<std::int64_t>(0, remaining + byoyomi - settings.network_delay2_ms);
    const auto minimum_time = std::max<std::int64_t>(
        0, settings.minimum_thinking_time_ms - settings.network_delay_ms - settings.network_delay2_ms);

    TimeAllocation allocation;
    allocation.byoyomi_only = (remaining == 0 && byoyomi > 0);
    allocation.adaptive = !allocation.byoyomi_only;
    allocation.soft_ms = static_cast<int>(std::clamp<std::int64_t>(
        std::min(std::max(soft_target, minimum_time), hard_cap), 1, std::numeric_limits<int>::max()));
    // A hard deadline remains independent of the adaptive soft allocation.
    // Keep a clock safety margin even when the GUI specifies no delay.
    const auto reserve = allocation.byoyomi_only ? std::min<std::int64_t>(40, hard_cap / 20)
                                                 : std::min<std::int64_t>(20, hard_cap / 20);
    allocation.hard_ms = static_cast<int>(std::clamp<std::int64_t>(
        std::min(std::max<std::int64_t>(allocation.soft_ms * 3LL, allocation.soft_ms + 50LL), hard_cap - reserve),
        1, std::numeric_limits<int>::max()));
    if (allocation.byoyomi_only) {
        allocation.soft_ms = allocation.hard_ms;
    }
    return allocation;
}

void TimeManager::start(const SearchOptions& options, std::chrono::steady_clock::time_point start_time) {
    start_time_ = start_time;
    soft_ms_ = options.time_limit_ms;
    hard_ms_ = options.hard_time_limit_ms;
    adaptive_ = options.adaptive_time;
    byoyomi_only_ = options.byoyomi_only;
    infinite_ = options.infinite;
    ponder_ = options.ponder;
    ponder_hit_time_ = options.ponder_hit_time;
}

int TimeManager::elapsed_ms() const {
    const auto now = std::chrono::steady_clock::now();
    return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count());
}

int TimeManager::thinking_ms() const {
    if (!ponder_ || !ponder_hit_time_) return elapsed_ms();
    const auto start = ponder_hit_time_->load(std::memory_order_acquire);
    if (start == 0) return 0;
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return static_cast<int>(std::min<std::int64_t>((now - start) / 1000000, 2147483647));
}

int TimeManager::hard_limit_ms() const {
    return adaptive_ && hard_ms_ > 0 ? hard_ms_ : soft_ms_;
}

bool TimeManager::hard_limit_reached() const {
    return !infinite_ && hard_limit_ms() > 0 && thinking_ms() >= hard_limit_ms();
}

bool TimeManager::should_stop_after_iteration(const IterationSummary& it) const {
    if (infinite_ || soft_ms_ <= 0 || (!byoyomi_only_ && !adaptive_)) return false;
    const int thinking = thinking_ms();
    // 先読み中（ponderhit 前）は手番の時間を使っていないので早く打ち切らない。
    const bool own_time = !ponder_ || thinking > 0;
    const bool mate_settled = own_time && !it.multi_pv && it.mate_found && it.stable_iterations >= 2 &&
                              it.depth >= 6;
    if (byoyomi_only_) {
        return (it.single_legal_move && own_time && !it.multi_pv && it.depth >= 6) || mate_settled;
    }
    if (it.single_legal_move && own_time && !it.multi_pv && it.depth >= 4) return true;
    if (mate_settled) return true;
    if (it.depth < 2 || thinking <= 0) return false;

    // 最善手が安定していれば目標時間を縮め、変わり続けるか評価値が落ちたら伸ばす。
    double factor = 1.0;
    if (it.stable_iterations == 0) factor = 1.45;
    else if (it.stable_iterations == 1) factor = 1.10;
    else if (it.stable_iterations == 2) factor = 0.90;
    else if (it.stable_iterations == 3) factor = 0.75;
    else factor = 0.62;
    if (it.score_drop > 50) {
        factor = std::min(2.6, factor + static_cast<double>(it.score_drop) / 180.0);
    }
    // 最善手にノードが集中していれば（他の手が早く否定されていれば）さらに縮める。
    if (it.best_move_node_fraction >= 0) {
        const double node_scale = std::clamp(1.45 - 0.85 * it.best_move_node_fraction, 0.60, 1.35);
        factor = std::clamp(factor * node_scale, 0.45, 2.6);
    }
    const int target = static_cast<int>(std::min<double>(hard_limit_ms(), soft_ms_ * factor));
    return thinking >= target || (it.stable_iterations >= 1 && thinking + it.iteration_ms * 1.35 >= target);
}

}  // namespace shogi

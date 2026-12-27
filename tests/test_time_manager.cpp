#include "search.h"
#include "test_support.h"
#include "time_manager.h"

#include <chrono>

using namespace shogi;

namespace {

TimeManager started(const SearchOptions& options, int elapsed_ms) {
    TimeManager manager;
    manager.start(options, std::chrono::steady_clock::now() - std::chrono::milliseconds(elapsed_ms));
    return manager;
}

SearchOptions with_allocation(const TimeAllocation& allocation) {
    SearchOptions options;
    options.time_limit_ms = allocation.soft_ms;
    options.hard_time_limit_ms = allocation.hard_ms;
    options.adaptive_time = allocation.adaptive;
    options.byoyomi_only = allocation.byoyomi_only;
    return options;
}

}  // namespace

TEST_CASE(time_manager_allocation) {
    // 持ち時間 + 加算: 残り 60 秒を 40 手で割り、加算 1 秒を足す。上限は目標の 3 倍。
    {
        ClockInput clock;
        clock.remaining_ms = 60000;
        clock.increment_ms = 1000;
        const auto allocation = allocate_time(clock, TimeSettings{});
        CHECK_EQ(allocation.soft_ms, 2500);
        CHECK_EQ(allocation.hard_ms, 7500);
        CHECK(allocation.adaptive);
        CHECK(!allocation.byoyomi_only);
    }
    // 持ち時間 + 秒読み: 残り 60 秒を 40 手で割り、秒読み 10 秒を足して通信の余裕を引く。
    {
        ClockInput clock;
        clock.remaining_ms = 60000;
        clock.byoyomi_ms = 10000;
        TimeSettings settings;
        settings.network_delay_ms = 100;
        const auto allocation = allocate_time(clock, settings);
        CHECK_EQ(allocation.soft_ms, 11400);
        CHECK_EQ(allocation.hard_ms, 34200);
        CHECK(allocation.adaptive);
    }
    // 秒読みだけ: 通信の余裕 40ms を引いた値を目標と上限の両方に使う。
    {
        ClockInput clock;
        clock.byoyomi_ms = 3000;
        clock.ply = 1;
        const auto allocation = allocate_time(clock, TimeSettings{});
        CHECK(allocation.byoyomi_only);
        CHECK(!allocation.adaptive);
        CHECK_EQ(allocation.soft_ms, 2960);
        CHECK_EQ(allocation.hard_ms, 2960);
    }
    // movestogo、SlowMover、NetworkDelay を反映する。
    {
        ClockInput clock;
        clock.remaining_ms = 300000;
        clock.moves_to_go = 20;
        TimeSettings settings;
        settings.slow_mover = 150;
        settings.network_delay_ms = 100;
        const auto allocation = allocate_time(clock, settings);
        CHECK_EQ(allocation.soft_ms, 22400);
        CHECK_EQ(allocation.hard_ms, 67200);
    }
    // 残り時間 0・秒読みなしでも 1ms は探索し、上限は残り時間を超えない。
    {
        const auto allocation = allocate_time(ClockInput{}, TimeSettings{});
        CHECK_EQ(allocation.soft_ms, 1);
        CHECK_EQ(allocation.hard_ms, 1);
    }
    // 最低思考時間は目標を押し上げるが、上限（残り時間）は超えない。
    {
        ClockInput clock;
        clock.remaining_ms = 1000;
        TimeSettings settings;
        settings.minimum_thinking_time_ms = 5000;
        const auto allocation = allocate_time(clock, settings);
        CHECK_EQ(allocation.soft_ms, 1000);
        CHECK(allocation.hard_ms <= 1000);
    }

    // 上限時間: adaptive なら hard、そうでなければ soft（movetime）を使う。
    {
        SearchOptions movetime;
        movetime.time_limit_ms = 300;
        CHECK_EQ(started(movetime, 0).hard_limit_ms(), 300);
        CHECK(!started(movetime, 0).hard_limit_reached());
        CHECK(started(movetime, 400).hard_limit_reached());
        movetime.infinite = true;
        CHECK(!started(movetime, 400).hard_limit_reached());
    }

    // 反復の打ち切り
    {
        TimeAllocation allocation;
        allocation.soft_ms = 1000;
        allocation.hard_ms = 3000;
        allocation.adaptive = true;
        const SearchOptions options = with_allocation(allocation);
        IterationSummary iteration;
        iteration.depth = 8;
        iteration.stable_iterations = 4;
        // 目標の 1000 x 0.62 を過ぎていれば止める。
        CHECK(started(options, 700).should_stop_after_iteration(iteration));
        // 始まったばかりなら続ける。
        CHECK(!started(options, 0).should_stop_after_iteration(iteration));
        // 最善手が変わり続けると目標を 1.45 倍に伸ばす。
        iteration.stable_iterations = 0;
        CHECK(!started(options, 1200).should_stop_after_iteration(iteration));
        // 合法手が 1 つなら深さ 4 で止める。
        IterationSummary single;
        single.depth = 4;
        single.single_legal_move = true;
        CHECK(started(options, 0).should_stop_after_iteration(single));
        // 時間制限のない探索では止めない。
        SearchOptions depth_only;
        CHECK(!started(depth_only, 100000).should_stop_after_iteration(iteration));
    }
    // 先読み中（ponderhit 前）は手番の時間を使っていないので打ち切らない。
    {
        TimeAllocation allocation;
        allocation.soft_ms = 100;
        allocation.hard_ms = 300;
        allocation.adaptive = true;
        SearchOptions options = with_allocation(allocation);
        options.ponder = true;
        options.ponder_hit_time = std::make_shared<std::atomic<std::int64_t>>(0);
        IterationSummary iteration;
        iteration.depth = 8;
        iteration.single_legal_move = true;
        const TimeManager manager = started(options, 1000);
        CHECK_EQ(manager.thinking_ms(), 0);
        CHECK(!manager.should_stop_after_iteration(iteration));
        CHECK(!manager.hard_limit_reached());
    }
    // 状態空間フィルタ: 偶奇振動には過剰反応せず、連続した負のドリフトで延長する。
    {
        TimeAllocation allocation;
        allocation.soft_ms = 1000;
        allocation.hard_ms = 3000;
        allocation.adaptive = true;
        SearchOptions options = with_allocation(allocation);
        options.use_state_space_time = true;

        // 偶奇振動 (+100, +30, +100, +30, +100, +30): 安定とみなして延長しすぎない。
        TimeManager osc = started(options, 850);
        const int osc_scores[] = {100, 30, 100, 30, 100, 30};
        IterationSummary it;
        it.stable_iterations = 4;
        for (int d = 1; d <= 6; ++d) {
            it.depth = d;
            it.score_cp = osc_scores[d - 1];
            it.score_drop = d > 1 ? osc_scores[d - 2] - osc_scores[d - 1] : 0;
            osc.observe_iteration(it);
        }
        CHECK(osc.should_stop_after_iteration(it));

        // 連続した負のドリフト (+100 -> +65 -> +30 -> -5 -> -40 -> -75): 1回のdropは35だが延長する。
        TimeManager drift = started(options, 850);
        const int drift_scores[] = {100, 65, 30, -5, -40, -75};
        for (int d = 1; d <= 6; ++d) {
            it.depth = d;
            it.score_cp = drift_scores[d - 1];
            it.score_drop = d > 1 ? drift_scores[d - 2] - drift_scores[d - 1] : 0;
            drift.observe_iteration(it);
        }
        CHECK(!drift.should_stop_after_iteration(it));
    }
}

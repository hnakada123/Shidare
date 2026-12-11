#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>

namespace shogi {

// go コマンドで渡された持ち時間（手番側の値）と局面の手数。
struct ClockInput {
    int remaining_ms = 0;
    int increment_ms = 0;
    int byoyomi_ms = 0;
    int moves_to_go = 0;  // 0 なら残り手数を局面の手数から見積もる
    int ply = 0;
};

// USI オプションで調整する時間配分の設定。
struct TimeSettings {
    int slow_mover = 100;                // 1 手あたりの配分の倍率（%）
    int network_delay_ms = 0;            // 目標時間から差し引く通信遅延
    int network_delay2_ms = 0;           // 上限時間から差し引く通信遅延
    int minimum_thinking_time_ms = 0;
};

// 1 手に使う時間の配分結果。
struct TimeAllocation {
    int soft_ms = 0;            // 目標時間。反復深化はこれを基準に打ち切る
    int hard_ms = 0;            // 上限時間。探索中でも必ず止める
    bool adaptive = false;      // 最善手の安定度などで目標時間を伸縮するか
    bool byoyomi_only = false;  // 持ち時間を使い切り秒読みだけが残っているか
};

// TimeManager へ渡す探索予算（search.h への循環依存を断つための独立構造体）。
struct TimeBudget {
    int soft_ms = 0;
    int hard_ms = 0;
    bool adaptive = false;
    bool byoyomi_only = false;
    bool infinite = false;
    bool ponder = false;
    bool use_state_space_time = true;
    std::shared_ptr<std::atomic<std::int64_t>> ponder_hit_time;
};

// 持ち時間から目標時間と上限時間を求める。USI 層から呼ぶ純粋関数。
TimeAllocation allocate_time(const ClockInput& clock, const TimeSettings& settings);

// 反復深化の 1 反復が終わった時点の状況。次の反復に進むかの判断に使う。
struct IterationSummary {
    int depth = 0;
    int stable_iterations = 0;              // 最善手が連続して変わらなかった反復数
    int score_drop = 0;                     // 前の反復からの評価値の下落（正なら悪化）
    int score_cp = 0;                       // この反復の評価値（状態空間フィルタ用）
    int iteration_ms = 0;                   // この反復にかかった時間
    bool mate_found = false;                // 詰みの評価値が出ているか
    bool single_legal_move = false;
    bool multi_pv = false;
    double best_move_node_fraction = -1.0;  // 最善手に使ったノードの割合（不明なら負）
};

// 1 回の探索の時間管理（協調器のみが所有する）。
class TimeManager {
public:
    void start(const TimeBudget& budget, std::chrono::steady_clock::time_point start_time);

    std::chrono::steady_clock::time_point start_time() const { return start_time_; }
    // 探索開始からの経過時間。
    int elapsed_ms() const;
    // 自分の手番として考えた時間。先読み（ponder）中は ponderhit までを 0 とする。
    int thinking_ms() const;
    // 探索中でも止める上限時間（0 なら制限なし）。
    int hard_limit_ms() const;
    bool hard_limit_reached() const;
    // 反復の評価値を状態空間フィルタ（真値・ドリフト速度・偶奇振動）へ取り込む。
    void observe_iteration(const IterationSummary& iteration);
    // 反復を終えた時点で、次の反復に進まず探索を終えるべきか。
    bool should_stop_after_iteration(const IterationSummary& iteration) const;

private:
    std::chrono::steady_clock::time_point start_time_{};
    int soft_ms_ = 0;
    int hard_ms_ = 0;
    bool adaptive_ = false;
    bool byoyomi_only_ = false;
    bool infinite_ = false;
    bool ponder_ = false;
    bool use_state_space_ = false;
    // 状態空間カルマンフィルタ（レベル・深さ方向ドリフト速度・偶奇振動・イノベーション分散）。
    bool kf_initialized_ = false;
    double kf_level_ = 0.0;
    double kf_velocity_ = 0.0;
    double kf_odd_even_ = 0.0;
    double kf_innovation_var_ = 900.0;
    // 0 は ponderhit 前。以降は steady_clock の ns。
    std::shared_ptr<std::atomic<std::int64_t>> ponder_hit_time_;
};

}  // namespace shogi

#pragma once

// 反復深化探索（TsumeSearch）と証明数探索（df-pn）の共通デュアル競走セッション。
// 攻撃（solve_tsume / solve_tsume_ex）・防御（solve_tsume_defense）の競走制御、
// MultiPV 間のソルバ／プール再利用、RAII 進捗通知、O(1) 手順検証を一本化する。

#include "tsume_dfpn.h"
#include "tsume_parallel_dfpn.h"
#include "tsume_solver.h"

#include <atomic>
#include <memory>
#include <vector>

namespace shogi {

class TsumeSession {
public:
    TsumeSession() = default;

    TsumeSolution solve_attack(const Position& position, int time_limit_ms,
                               const std::atomic_bool& stop, int threads,
                               const TsumeSolveOptions& options,
                               TsumeParallelDfpnSearch* external_pool);

    TsumeResult solve_defense(const Position& position, Color attacker, int remaining_plies,
                              int time_limit_ms, const std::atomic_bool& stop, int threads,
                              int grace_ms, bool use_learned_order,
                              TsumeParallelDfpnSearch* external_pool);

    // 公開ユーティリティ: position から attacker の連続王手で合法に詰みへ至る手順かを O(1)/手で検証する
    static bool verify_mating_line(const Position& position, Color attacker,
                                   const std::vector<Move>& line);

private:
    TsumeDfpnSearch::Result run_dfpn(const Position& position, Color attacker, int max_plies,
                                     int time_limit_ms, const std::atomic_bool& stop,
                                     const std::atomic_bool& also_stop, int requested_threads,
                                     bool auto_budget, bool want_line,
                                     const TsumeParallelDfpnSearch::RunOptions& run_options,
                                     TsumeParallelDfpnSearch* external_pool, std::size_t hash_mb);

    TsumeSearch iterative_solver_;
    std::unique_ptr<TsumeParallelDfpnSearch> session_dfpn_pool_;
    std::unique_ptr<TsumeDfpnSearch> session_dfpn_single_;
    int session_dfpn_threads_ = 0;
    std::size_t session_dfpn_hash_mb_ = 0;
};

}  // namespace shogi

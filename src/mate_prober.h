#pragma once

// 通常探索用の短手数詰み確認モジュール（1 手詰・3 手詰・有界 N 手詰）。
// スタック MoveList + StateInfo のみで動作し、ノードごとのヒープ確保を行わない。

#include <cstddef>
#include <functional>
#include <vector>

#include "position.h"
#include "types.h"

namespace shogi {

struct MateProbeHooks {
    std::function<bool()> should_stop;
    std::function<void()> count_node;
    std::function<void(int)> update_seldepth;
    std::function<void(const Position&, CompactMove, std::size_t)> on_root_move;
    bool* aborted = nullptr;
};

struct MateOrderedMove {
    CompactMove move{};
    int score = 0;
};

namespace mate_prober {

void order_mate_checks(const Position& position,
                       const MoveList& checks,
                       CompactMove prev_move,
                       std::vector<MateOrderedMove>& out);

void order_mate_evasions(const Position& position,
                         const MoveList& evasions,
                         std::vector<MateOrderedMove>& out);

// O(1) ビットボード退路フィルタ付き 1 手詰判定（checks_out 非 null なら生成した王手を再利用可能）。
bool mate_in_one(Position& position,
                 const MateProbeHooks& hooks,
                 CompactMove* mating_move = nullptr,
                 MoveList* checks_out = nullptr);

// 探索木内の深さ 1 向け高速有界 1/3 手詰判定。詰みありなら 1 または 3、なければ 0。
int mate_in_three(Position& position,
                  int ply,
                  const MateProbeHooks& hooks,
                  CompactMove* mating_move = nullptr);

// 有界 max_ply 手以内の強制詰み探索（攻方手番）。
bool find_forced_mate(const Position& position,
                      int max_ply,
                      const MateProbeHooks& hooks,
                      std::vector<Move>& pv);

// 玉方手番からの有界防御確認（並列詰み確認のワーカーから直接呼び出し可能）。
bool mate_search_defense(Position& position,
                         int remaining_ply,
                         int ply,
                         CompactMove prev_move,
                         const MateProbeHooks& hooks,
                         std::vector<Move>* pv);

}  // namespace mate_prober

}  // namespace shogi

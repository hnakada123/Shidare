#pragma once

// 探索内部で共有するスコアの値域と、評価関数の種類ごとに異なる枝刈り・延長の係数。

#include "types.h"

namespace shogi {

// 詰みは kMateScore - 手数。入玉・連続王手の千日手などの確定勝敗は詰みではないため、
// kTerminalWinScore 付近の別の値域で扱う。評価値はこの値域へ入らないように制限する。
inline constexpr int kMateThreshold = kMateScore - 256;
inline constexpr int kTerminalWinScore = kMateScore - 1000;
inline constexpr int kDecisiveThreshold = kTerminalWinScore - 256;

inline constexpr int kNullMoveBaseReduction = 4;
inline constexpr int kMateSearchMaxPly = 5;
inline constexpr int kEndgameMatePly = 7;
inline constexpr int kMaxQuiescencePly = 12;
// この反復深さから LMR・LMP などの本格的な枝刈りに切り替える（浅い反復では順序情報が乏しい）。
inline constexpr int kFullPruningIteration = 5;
// SearchOptions::aspiration_window_cp の既定値。既定のままなら評価関数ごとの幅を使う。
inline constexpr int kDefaultAspirationWindowCp = 30;

// NNUE と手作り評価（HCE）では評価値の振れ幅が違うため、マージン類を別々に持つ。
struct SearchParams {
    // Reverse futility: margin = per_depth * depth + base - (improving ? improving : 0) + (tt_pv ? tt_pv : 0)
    int rfp_base;
    int rfp_per_depth;
    int rfp_improving;
    int rfp_tt_pv;
    // Razoring: eval + base + per_depth * depth <= alpha なら静止探索で確かめる。
    int razor_base;
    int razor_per_depth;
    // Null move の追加削減量を決める (eval - beta) の割り算の分母。
    int null_reduction_divisor;
    int probcut_margin;
    // 静かな手の futility: eval + base + per_depth * lmr_depth <= alpha。
    int futility_base;
    int futility_per_depth;
    // 静かな手の SEE 枝刈り: see < -(base + per_depth2 * d * d)。
    int quiet_see_base;
    int quiet_see_per_depth2;
    // 駒取り・成りの futility: eval + gain + base + per_depth * depth <= alpha。
    int capture_futility_base;
    int capture_futility_per_depth;
    // 駒取り・王手回避の SEE 枝刈り: see < -per_depth * depth。
    int capture_see_per_depth;
    int singular_margin_per_depth;
    int double_extension_margin;
    int deeper_research_margin;
    int qsearch_futility_margin;
    // 静的評価の補正量と補正表に入れる差の上限。
    int max_eval_correction;
    // aspiration_window_cp が既定値のときに使う幅。
    int default_aspiration_width;
    // Lazy SMP の投票で、最低点の手にも与える下駄。
    int smp_vote_offset;
};

inline constexpr SearchParams kHceSearchParams{
    /*rfp_base=*/60, /*rfp_per_depth=*/95, /*rfp_improving=*/55, /*rfp_tt_pv=*/0,
    /*razor_base=*/200, /*razor_per_depth=*/160,
    /*null_reduction_divisor=*/180,
    /*probcut_margin=*/220,
    /*futility_base=*/150, /*futility_per_depth=*/125,
    /*quiet_see_base=*/20, /*quiet_see_per_depth2=*/25,
    /*capture_futility_base=*/200, /*capture_futility_per_depth=*/140,
    /*capture_see_per_depth=*/80,
    /*singular_margin_per_depth=*/4,
    /*double_extension_margin=*/120,
    /*deeper_research_margin=*/60,
    /*qsearch_futility_margin=*/200,
    /*max_eval_correction=*/384,
    /*default_aspiration_width=*/kDefaultAspirationWindowCp,
    /*smp_vote_offset=*/14,
};

inline constexpr SearchParams kNnueSearchParams{
    /*rfp_base=*/0, /*rfp_per_depth=*/175, /*rfp_improving=*/85, /*rfp_tt_pv=*/55,
    /*razor_base=*/360, /*razor_per_depth=*/280,
    /*null_reduction_divisor=*/360,
    /*probcut_margin=*/420,
    /*futility_base=*/220, /*futility_per_depth=*/180,
    /*quiet_see_base=*/60, /*quiet_see_per_depth2=*/55,
    /*capture_futility_base=*/350, /*capture_futility_per_depth=*/220,
    /*capture_see_per_depth=*/180,
    /*singular_margin_per_depth=*/6,
    /*double_extension_margin=*/180,
    /*deeper_research_margin=*/120,
    /*qsearch_futility_margin=*/350,
    /*max_eval_correction=*/512,
    /*default_aspiration_width=*/45,
    /*smp_vote_offset=*/40,
};

}  // namespace shogi

#pragma once

// 探索内部で共有するスコア値域・詰み距離判定・駒得計算・評価関数別の探索係数。

#include <cstdlib>
#include <optional>

#include "types.h"

namespace shogi {

// 詰みは kMateScore - 手数。入玉・連続王手の千日手などの確定勝敗は詰みではないため、
// kTerminalWinScore 付近の別の値域で扱う。評価値はこの値域へ入らないように制限する。
inline constexpr int kMateThreshold = kMateScore - 256;
inline constexpr int kTerminalWinScore = kMateScore - 1000;
inline constexpr int kDecisiveThreshold = kTerminalWinScore - 256;

inline constexpr int kNullMoveBaseReduction = 4;
inline constexpr int kMateSearchMaxPly = 5;
inline constexpr int kMaxQuiescencePly = 12;
// 静止探索の 1 局面で読む、王手でも取り返しでもない駒取り・成りの数の上限。
inline constexpr int kMaxQuiescenceMoves = 1;
inline constexpr int kTtNoEval = 32767;
// この反復深さから LMR・LMP などの本格的な枝刈りに切り替える（浅い反復では順序情報が乏しい）。
inline constexpr int kFullPruningIteration = 5;
// SearchOptions::aspiration_window_cp の HCE 既定幅。
inline constexpr int kDefaultAspirationWindowCp = 30;

// 詰みの評価値なら、詰みまでの手数（負なら詰まされる）。
constexpr std::optional<int> mate_distance(int score) {
    if (score >= kMateThreshold && score <= kMateScore) return kMateScore - score;
    if (score <= -kMateThreshold && score >= -kMateScore) return -kMateScore - score;
    return std::nullopt;
}

// 詰み・宣言勝ちなど、局面の評価ではなく勝敗が決まったことを表す評価値か。
constexpr bool is_decisive_score(int score) {
    return score >= kDecisiveThreshold || score <= -kDecisiveThreshold;
}

// 終局（詰み以外の確定勝敗を含む）の評価値。
constexpr int terminal_score(const TerminalStatus& status, int ply) {
    switch (status.outcome) {
        case TerminalOutcome::Win: return kTerminalWinScore - ply;
        case TerminalOutcome::Loss: return -kTerminalWinScore + ply;
        case TerminalOutcome::Draw:
        case TerminalOutcome::None:
        default: return 0;
    }
}

// 捕獲駒（盤上 + 持ち駒価値）と成りによる即座の駒得（単一ソース）。
constexpr int capture_promo_gain(int captured, PieceType moving_piece, bool promote_flag) {
    int gain = 0;
    if (captured != 0) {
        const PieceType ct = piece_type(captured);
        gain += piece_value(ct) + piece_value(unpromote(ct));
    }
    if (promote_flag) {
        gain += piece_value(promote(moving_piece)) - piece_value(moving_piece);
    }
    return gain;
}

// NNUE と手作り評価（HCE）では評価値の振れ幅が違うため、マージン類を別々に持つ。
struct SearchParams {
    // Reverse futility: margin = per_depth * depth + base - (improving ? improving : 0) + (tt_pv ? tt_pv : 0)
    int rfp_base;
    int rfp_per_depth;
    int rfp_improving;
    int rfp_tt_pv;
    // 静的評価が beta をこれだけ超えていれば「形勢がよくなっている」とみなす。
    int improving_beta_margin;
    // Razoring: eval + base + per_depth * depth <= alpha なら静止探索で確かめる。
    int razor_base;
    int razor_per_depth;
    // Null move の追加削減量を決める (eval - beta) の割り算の分母。
    int null_reduction_divisor;
    int probcut_margin;
    // 浅い反復（iteration < kFullPruningIteration）での静かな手の futility。
    int early_futility_base;
    int early_futility_per_depth;
    // 本格枝刈りでの静かな手の futility: eval + base + per_depth * lmr_depth <= alpha。
    int futility_base;
    int futility_per_depth;
    // 静かな手の SEE 枝刈り: see < -(base + per_depth2 * d * d)。
    int quiet_see_base;
    int quiet_see_per_depth2;
    // 駒を取らない王手の SEE 枝刈り: see < -per_depth * depth。
    int check_see_per_depth;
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
    // aspiration_window_cp 未指定時に使う幅。
    int default_aspiration_width;
    // Lazy SMP の投票で、最低点の手にも与える下駄。
    int smp_vote_offset;
};

inline constexpr SearchParams kHceSearchParams{
    /*rfp_base=*/60, /*rfp_per_depth=*/95, /*rfp_improving=*/55, /*rfp_tt_pv=*/0,
    /*improving_beta_margin=*/60,
    /*razor_base=*/200, /*razor_per_depth=*/160,
    /*null_reduction_divisor=*/180,
    /*probcut_margin=*/220,
    /*early_futility_base=*/140, /*early_futility_per_depth=*/130,
    /*futility_base=*/150, /*futility_per_depth=*/125,
    /*quiet_see_base=*/20, /*quiet_see_per_depth2=*/25,
    /*check_see_per_depth=*/150,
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
    /*rfp_base=*/0, /*rfp_per_depth=*/193, /*rfp_improving=*/94, /*rfp_tt_pv=*/61,
    /*improving_beta_margin=*/110,
    /*razor_base=*/508, /*razor_per_depth=*/397,
    /*null_reduction_divisor=*/397,
    /*probcut_margin=*/463,
    /*early_futility_base=*/154, /*early_futility_per_depth=*/143,
    /*futility_base=*/243, /*futility_per_depth=*/199,
    /*quiet_see_base=*/60, /*quiet_see_per_depth2=*/55,
    /*check_see_per_depth=*/150,
    /*capture_futility_base=*/276, /*capture_futility_per_depth=*/182,
    /*capture_see_per_depth=*/180,
    /*singular_margin_per_depth=*/7,
    /*double_extension_margin=*/66,
    /*deeper_research_margin=*/132,
    /*qsearch_futility_margin=*/386,
    /*max_eval_correction=*/565,
    /*default_aspiration_width=*/50,
    /*smp_vote_offset=*/44,
};

}  // namespace shogi

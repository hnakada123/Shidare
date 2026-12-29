#pragma once

// 将棋の対局規則（入玉宣言・持将棋・トライ・手数制限・駒落ち入玉ボーナス）を集約する。

#include "types.h"

namespace shogi {

class Position;

enum class EnteringKingRule : int {
    NoEnteringKing = 0,
    CSARule24,
    CSARule24H,
    CSARule27,
    CSARule27H,
    TryRule,
};

// SFEN の手数（第 4 欄）の上限。以後の着手や探索で手数を足しても int があふれない値にしておく。
inline constexpr int kMaxSfenMoveNumber = 1000000;

struct PositionRules {
    int max_moves_to_draw = 500;
    EnteringKingRule entering_king_rule = EnteringKingRule::CSARule24;
    bool generate_all_legal_moves = true;
    // 両玉が入玉した局面を、点数で終局とみなすか。対局ツールの審判は true、詰みか入玉宣言まで
    // 対局を続ける GUI を相手にする USI エンジンは false（usi_controller.h）。
    bool impasse_ends_game = true;
};

namespace rules {

bool is_try_rule_win(const Position& position, Color color);
bool is_impasse_position(const Position& position);
int handicap_entering_king_bonus(const Position& position, Color color);
int declaration_threshold(const PositionRules& rules, Color color);
int impasse_threshold(const PositionRules& rules, Color color);
int impasse_points(const Position& position, Color color);
int declaration_points(const Position& position, Color color);
int pieces_in_opponent_camp(const Position& position, Color color);
bool opponent_has_mate_in_one(const Position& position, Color defender);
bool can_declare_win(const Position& position);
TerminalStatus rule_terminal_status(const Position& position, bool cached_check);

}  // namespace rules

}  // namespace shogi

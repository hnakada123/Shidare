#pragma once

// テンプレート特殊化によるスタック合法手生成・打ち歩詰め判定・応手有無判定・単手合法性検証。

#include "bitboard.h"
#include "types.h"

namespace shogi {

class Position;

enum class GenType : int {
    All = 0,
    Evasions,
    Tactical,
    Quiets,
    Checks,
};

namespace movegen {

template <GenType Type>
void generate_moves(const Position& position,
                    MoveList& moves,
                    bool include_drops = true,
                    bool enforce_pawn_drop_mate = true);

// 歩打ちの打ち歩詰め判定（Position をコピーせず純ビットボードで O(1) 判定する）。
bool is_pawn_drop_mate(const Position& position, int drop_sq);

// 王手を受けている手番側に合法な応手があるか（指し手を列挙せずに判定）。
bool has_evasion(const Position& position, int king_square, bool allow_drops);

// 玉移動以外の合法な王手回避手（王手駒取り・移動合い・打ち合い）があるかを既知 checkers から判定。
bool has_non_king_evasion(const Position& position, int king_square, const Bitboard& checkers,
                          bool allow_drops);

// 手番側に 1 手でも合法手があるか。
bool has_legal_move(const Position& position);

// 盤面を変更せず純ビットボードで 1 手詰みの駒打ち（打ち歩詰め除外）を O(1) 判定する。
bool find_drop_mate_in_one(const Position& position, CompactMove& out_move);

// 単一の候補手が現局面で合法か（全手生成なしで検証）。
bool is_legal_move(const Position& position, const Move& move, bool enforce_pawn_drop_mate = true);
bool is_legal_move(const Position& position, CompactMove move, bool enforce_pawn_drop_mate = true);

extern template void generate_moves<GenType::All>(const Position&, MoveList&, bool, bool);
extern template void generate_moves<GenType::Evasions>(const Position&, MoveList&, bool, bool);
extern template void generate_moves<GenType::Tactical>(const Position&, MoveList&, bool, bool);
extern template void generate_moves<GenType::Quiets>(const Position&, MoveList&, bool, bool);
extern template void generate_moves<GenType::Checks>(const Position&, MoveList&, bool, bool);

}  // namespace movegen

}  // namespace shogi

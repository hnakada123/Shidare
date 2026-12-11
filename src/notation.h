#pragma once

// SFEN および USI 指し手表記のパース・シリアライズ（O(1) 直接 USI パース・原子的 SFEN ロード）。

#include <optional>
#include <string>
#include <string_view>

#include "types.h"

namespace shogi {

class Position;

namespace notation {

std::string move_to_usi(CompactMove move);
std::string move_to_usi(const Move& move);
std::string to_sfen_without_ply(const Position& position);
std::string to_sfen(const Position& position);
std::optional<Move> parse_usi_move(const Position& position, std::string_view move_text);
bool parse_sfen(std::string_view sfen, Position& out, bool tsume = false);

}  // namespace notation

}  // namespace shogi

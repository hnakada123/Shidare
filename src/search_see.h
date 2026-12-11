#pragma once

// 静的交換評価（SEE）および早期打ち切り付き閾値判定（see_ge）。

#include "types.h"

namespace shogi {

class Position;

int static_exchange_eval(const Position& position, CompactMove move);
int static_exchange_eval(const Position& position, const Move& move);
bool see_ge(const Position& position, CompactMove move, int threshold);
bool see_ge(const Position& position, const Move& move, int threshold);

}  // namespace shogi

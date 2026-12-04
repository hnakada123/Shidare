#pragma once

#include "types.h"

#include <algorithm>
#include <array>

namespace shogi::tsume_ordering {

// Four categorical features of a checking move, from the attacker's perspective.
// tools/native/tsume_corpus.cpp uses this same encoder to extract training examples.
inline constexpr int kFeatureCount = 45 + 15 + 35 + 8;

inline std::array<int, 4> features(const Move& move, int captured, int king, Color attacker) {
    const int file = std::abs(square_col(move.to) - square_col(king));
    const int rank = (square_row(move.to) - square_row(king)) * (attacker == Color::Black ? 1 : -1);
    const int distance = std::max(file, std::abs(rank));
    int approach = 7;
    if (!move.drop) {
        const int before = std::max(std::abs(square_col(move.from) - square_col(king)),
                                    std::abs(square_row(move.from) - square_row(king)));
        approach = 3 + std::clamp(before - distance, -3, 3);
    }
    const int action = move.drop ? 2 : static_cast<int>(move.promote);
    return {3 * static_cast<int>(move.piece) + action,
            45 + static_cast<int>(piece_type(captured)),
            60 + 7 * std::min(file, 4) + 3 + std::clamp(rank, -3, 3),
            95 + approach};
}

inline int score(const Move& move, int captured, int king, Color attacker) {
    static constexpr std::array<int, kFeatureCount> weights = {
#include "tsume_ordering_weights.inc"
    };
    const auto index = features(move, captured, king, attacker);
    return weights[index[0]] + weights[index[1]] + weights[index[2]] + weights[index[3]];
}

}  // namespace shogi::tsume_ordering

#pragma once

#include "types.h"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace shogi::tsume_ordering {

// Four categorical features of a checking move, from the attacker's perspective.
// tools/native/tsume_corpus.cpp uses this same encoder to extract training examples.
inline constexpr int kFeatureCount = 45 + 15 + 35 + 8;

inline std::array<int, 4> features_raw(int from, int to, PieceType piece, bool promote, bool drop,
                                       int captured, int king, Color attacker) noexcept {
    const int file = std::abs(square_col(to) - square_col(king));
    const int rank = (square_row(to) - square_row(king)) * (attacker == Color::Black ? 1 : -1);
    const int distance = std::max(file, std::abs(rank));
    int approach = 7;
    if (!drop) {
        const int before = std::max(std::abs(square_col(from) - square_col(king)),
                                    std::abs(square_row(from) - square_row(king)));
        approach = 3 + std::clamp(before - distance, -3, 3);
    }
    const int action = drop ? 2 : static_cast<int>(promote);
    return {3 * static_cast<int>(piece) + action,
            45 + static_cast<int>(piece_type(captured)),
            60 + 7 * std::min(file, 4) + 3 + std::clamp(rank, -3, 3),
            95 + approach};
}

inline std::array<int, 4> features(const Move& move, int captured, int king, Color attacker) noexcept {
    return features_raw(move.from, move.to, move.piece, move.promote, move.drop, captured, king, attacker);
}

inline std::array<int, 4> features(CompactMove move, int captured, int king, Color attacker) noexcept {
    return features_raw(move.from(), move.to(), move.piece(), move.is_promote(), move.is_drop(),
                        captured, king, attacker);
}

inline int score_features(const std::array<int, 4>& index) noexcept {
    static constexpr std::array<int, kFeatureCount> weights = {
#include "tsume_ordering_weights.inc"
    };
    return weights[static_cast<std::size_t>(index[0])] +
           weights[static_cast<std::size_t>(index[1])] +
           weights[static_cast<std::size_t>(index[2])] +
           weights[static_cast<std::size_t>(index[3])];
}

inline int score(const Move& move, int captured, int king, Color attacker) noexcept {
    return score_features(features(move, captured, king, attacker));
}

inline int score(CompactMove move, int captured, int king, Color attacker) noexcept {
    return score_features(features(move, captured, king, attacker));
}

}  // namespace shogi::tsume_ordering

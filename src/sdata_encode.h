#pragma once

// 局面から SdataRecord を作る（tools/native/datagen.cpp とテスト用）。
// Position を使うため shidare_tsume のリンクが必要。共有ローダーは sdata.h だけを使う。

#include "position.h"
#include "sdata.h"

#include <algorithm>
#include <cstdint>

namespace shogi {

// NnueModel::v3_bucket と同じ定義（nnue_features::v3_bucket_from_material）で位相バケットを求める。
inline int sdata_bucket_of(const Position& position) {
    int hand_total = 0;
    int promoted = 0;
    for (int c = 0; c < 2; ++c) {
        const Color color = static_cast<Color>(c);
        for (int t = 1; t <= 7; ++t) hand_total += position.hand_count(color, static_cast<PieceType>(t));
        for (int t = static_cast<int>(PieceType::ProPawn); t <= static_cast<int>(PieceType::Dragon); ++t) {
            promoted += position.piece_bb(color, static_cast<PieceType>(t)).count();
        }
    }
    return nnue_features::v3_bucket_from_material(hand_total, promoted);
}

inline bool encode_sdata(const Position& position,
                         int score_cp,
                         std::uint8_t wdl,
                         std::uint16_t ply,
                         std::uint64_t game_id,
                         SdataRecord& out) {
    out = SdataRecord{};
    int count = 0;
    auto occ = position.occupied();
    while (occ.any()) {
        if (count >= 40) return false;
        const int sq = occ.pop_lsb();
        const int piece = position.piece_at(sq);
        const int code = piece > 0 ? piece : (14 - piece);
        out.pieces[count++] = static_cast<std::uint16_t>((sq << 5) | (code & 31));
    }
    out.piece_count = static_cast<std::uint8_t>(count);
    for (int c = 0; c < 2; ++c) {
        const Color color = static_cast<Color>(c);
        out.king_sq[c] = static_cast<std::int8_t>(position.find_king(color));
        for (int t = 1; t <= 7; ++t) {
            out.hands[c][t - 1] =
                static_cast<std::uint8_t>(std::min(position.hand_count(color, static_cast<PieceType>(t)), 255));
        }
    }
    out.stm = static_cast<std::uint8_t>(position.side_to_move());
    out.wdl = wdl;
    out.bucket = static_cast<std::uint8_t>(sdata_bucket_of(position));
    out.score_cp = static_cast<std::int16_t>(std::clamp(score_cp, -32000, 32000));
    out.ply = ply;
    out.game_id = game_id;
    return true;
}

}  // namespace shogi

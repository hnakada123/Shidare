#pragma once

// 局面と SdataRecord の相互変換（tools/native/datagen.cpp, sdata_tool.cpp, テスト用）。
// Position を使うため shidare_tsume のリンクが必要。共有ローダーは sdata.h だけを使う。

#include "position.h"
#include "sdata.h"

#include <algorithm>
#include <cstdint>

namespace shogi {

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
    out.bucket = static_cast<std::uint8_t>(nnue_features::v3_bucket_of(position));
    out.score_cp = static_cast<std::int16_t>(std::clamp(score_cp, -32000, 32000));
    out.ply = ply;
    out.game_id = game_id;
    return true;
}

// SdataRecord から SFEN 文字列を経由せず直接 Position を構築する。
inline bool sdata_to_position(const SdataRecord& rec, Position& out) {
    if (!sdata_record_valid(rec)) return false;
    Position built;
    built.clear_board();
    for (int i = 0; i < rec.piece_count; ++i) {
        const int sq = static_cast<int>(rec.pieces[i] >> 5);
        const int code = static_cast<int>(rec.pieces[i] & 31);
        const Color color = code <= 14 ? Color::Black : Color::White;
        const auto pt = static_cast<PieceType>(code <= 14 ? code : (code - 14));
        built.set_piece(sq, color, pt);
    }
    for (int c = 0; c < 2; ++c) {
        const Color color = static_cast<Color>(c);
        for (int t = 0; t < 7; ++t) {
            if (rec.hands[c][t] > 0 &&
                !built.set_hand_count(color, static_cast<PieceType>(t + 1), rec.hands[c][t])) {
                return false;
            }
        }
    }
    built.set_side_to_move(rec.stm == 0 ? Color::Black : Color::White);
    out = std::move(built);
    return true;
}

}  // namespace shogi

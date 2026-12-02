#pragma once

#include "nnue.h"
#include "position.h"
#include "types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace shogi {

// Compact fixed-size binary training record (112 bytes, zero padding).
// Both score_cp and wdl are from the side-to-move (stm) perspective:
//   wdl: 0 = stm loss, 1 = draw, 2 = stm win.
struct SdataRecord {
    std::uint16_t pieces[40]{};      // (sq << 5) | code (1..14=Black, 15..28=White)
    std::uint8_t hands[2][7]{};      // [color][0..6] = Pawn..Rook
    std::int8_t king_sq[2]{-1, -1};  // [0]=Black king, [1]=White king (-1 if absent)
    std::uint8_t piece_count = 0;    // number of board pieces (<= 40)
    std::uint8_t stm = 0;            // 0=Black, 1=White
    std::uint8_t wdl = 1;            // 0=loss, 1=draw, 2=win (STM perspective)
    std::uint8_t bucket = 0;         // NnueModel::v3_bucket(pos) in 0..7
    std::int16_t score_cp = 0;       // Search evaluation (STM perspective)
    std::uint16_t ply = 0;           // Game ply
    std::uint64_t game_id = 0;       // Unique game ID for leakage-free train/val split
};

static_assert(sizeof(SdataRecord) == 112, "SdataRecord must be exactly 112 bytes");

inline int sdata_mirror_sq(int sq) {
    if (sq < 0 || sq >= kSquareCount) return sq;
    const int r = sq / kBoardSize;
    const int c = sq % kBoardSize;
    return r * kBoardSize + (kBoardSize - 1 - c);
}

// Header-only replica of NnueModel::v3_* feature indices (verified by unit test)
// so standalone shared loaders (libshidare_sdata.so) do not need to link shidare_search.
inline int sdata_v3_king_bucket(int king_square, Color perspective, bool& mirror) {
    if (king_square < 0 || king_square >= kSquareCount) {
        mirror = false;
        return 45;
    }
    const int o_sq = (perspective == Color::Black) ? king_square : (80 - king_square);
    const int row = o_sq / kBoardSize;
    const int col = o_sq % kBoardSize;
    mirror = (col < 4);
    const int m_col = mirror ? (8 - col) : col;
    return row * 5 + (m_col - 4);
}

inline int sdata_v3_board_feature(int king_square, Color perspective, int piece, int square) {
    const int type = static_cast<int>(piece_type(piece));
    if (type == 0) return -1;
    const bool own = (piece_color(piece) == perspective);
    int plane = 0;
    if (type == static_cast<int>(PieceType::King)) {
        if (own) return -1;
        plane = 26;
    } else {
        const int kind = type <= 7 ? type - 1 : type - 2;
        plane = (own ? 0 : 13) + kind;
    }
    bool mirror = false;
    const int bucket = sdata_v3_king_bucket(king_square, perspective, mirror);
    int p_sq = (perspective == Color::Black) ? square : (80 - square);
    if (mirror) p_sq = sdata_mirror_sq(p_sq);
    return bucket * kNnueV3FeaturesPerKing + plane * kSquareCount + p_sq;
}

inline int sdata_v3_hand_feature(int king_square, Color perspective, Color owner, PieceType piece, int slot) {
    static constexpr int kOffsets[] = {0, 0, 18, 22, 26, 30, 34, 36};
    static constexpr int kLimits[] = {0, 18, 4, 4, 4, 4, 2, 2};
    const int type = static_cast<int>(unpromote(piece));
    if (type < 1 || type > 7 || slot < 0 || slot >= kLimits[type]) return -1;
    bool mirror = false;
    const int bucket = sdata_v3_king_bucket(king_square, perspective, mirror);
    return bucket * kNnueV3FeaturesPerKing + 27 * kSquareCount +
           (owner == perspective ? 0 : 38) + kOffsets[type] + slot;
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
    out.bucket = static_cast<std::uint8_t>(NnueModel::v3_bucket(position));
    out.score_cp = static_cast<std::int16_t>(std::clamp(score_cp, -32000, 32000));
    out.ply = ply;
    out.game_id = game_id;
    return true;
}

inline int sdata_v3_bucket(const SdataRecord& rec) {
    int hand_total = 0;
    for (int c = 0; c < 2; ++c) {
        for (int t = 0; t < 7; ++t) hand_total += rec.hands[c][t];
    }
    int promoted = 0;
    const int n_pieces = std::min<int>(rec.piece_count, 40);
    for (int i = 0; i < n_pieces; ++i) {
        const int code = static_cast<int>(rec.pieces[i] & 31);
        const int pt = code <= 14 ? code : (code - 14);
        if (pt >= 9 && pt <= 14) ++promoted;
    }
    const int score = hand_total + promoted * 2;
    if (score <= 0) return 0;
    if (score <= 2) return 1;
    if (score <= 4) return 2;
    if (score <= 6) return 3;
    if (score <= 8) return 4;
    if (score <= 11) return 5;
    if (score <= 14) return 6;
    return 7;
}

inline void decode_sdata_perspective(const SdataRecord& rec,
                                     Color perspective,
                                     bool mirror_board,
                                     bool include_factorizer,
                                     std::int32_t* out,
                                     int& count) {
    static constexpr int kLimits[7] = {18, 4, 4, 4, 4, 2, 2};
    count = 0;
    int king = rec.king_sq[static_cast<int>(perspective)];
    if (mirror_board && king >= 0) king = sdata_mirror_sq(king);

    const int n_pieces = std::min<int>(rec.piece_count, 40);
    for (int i = 0; i < n_pieces; ++i) {
        const std::uint16_t entry = rec.pieces[i];
        int sq = static_cast<int>(entry >> 5);
        const int code = static_cast<int>(entry & 31);
        if (code < 1 || code > 28 || sq < 0 || sq >= kSquareCount) continue;
        if (mirror_board) sq = sdata_mirror_sq(sq);
        const int piece = code <= 14 ? code : -(code - 14);
        const int f = sdata_v3_board_feature(king, perspective, piece, sq);
        if (f >= 0) {
            out[count++] = f;
            if (include_factorizer) {
                out[count++] = kNnueV3FeatureCount + (f % kNnueV3FeaturesPerKing);
            }
        }
    }
    for (int c = 0; c < 2; ++c) {
        const Color owner = static_cast<Color>(c);
        for (int t = 0; t < 7; ++t) {
            const int cnt = std::min<int>(rec.hands[c][t], kLimits[t]);
            const auto pt = static_cast<PieceType>(t + 1);
            for (int slot = 0; slot < cnt; ++slot) {
                const int f = sdata_v3_hand_feature(king, perspective, owner, pt, slot);
                if (f >= 0) {
                    out[count++] = f;
                    if (include_factorizer) {
                        out[count++] = kNnueV3FeatureCount + (f % kNnueV3FeaturesPerKing);
                    }
                }
            }
        }
    }
}

}  // namespace shogi

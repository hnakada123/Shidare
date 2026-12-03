#pragma once

// NNUE 学習データ（.sdata）の固定長レコードと、そこから v3 特徴量を復元する処理。
// libshidare_sdata.so（tools/native/sdata_loader.cpp）がエンジン本体をリンクせずに使えるよう、
// types.h と nnue_features.h だけに依存する。局面からレコードを作る処理は sdata_encode.h にある。

#include "nnue_features.h"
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
    std::uint8_t bucket = 0;         // nnue_features::v3_bucket_of in 0..7
    std::int16_t score_cp = 0;       // Search evaluation (STM perspective)
    std::uint16_t ply = 0;           // Game ply
    std::uint64_t game_id = 0;       // Unique game ID for leakage-free train/val split
};

static_assert(sizeof(SdataRecord) == 112, "SdataRecord must be exactly 112 bytes");

// ファイルにはヘッダーがない（--append や連結で記録を足せるようにするため）。
// 代わりに読み込み側で各記録の欄が値域内かを確かめ、別形式や壊れたファイルを弾く。
// 盤上の駒・持ち駒も検査し、細工した記録で 1 局面の特徴量を学習側の上限（局面あたり 64 個）より
// 増やせないようにする（上限を超えた局面は特徴量なしで学習に混ざってしまう）。
inline bool sdata_record_valid(const SdataRecord& rec) {
    if (rec.piece_count > 40 || rec.stm > 1 || rec.wdl > 2 || rec.bucket > 7) return false;
    for (const int king : rec.king_sq) {
        if (king < -1 || king >= kSquareCount) return false;
    }
    for (int i = 0; i < rec.piece_count; ++i) {
        const int square = static_cast<int>(rec.pieces[i] >> 5);
        const int code = static_cast<int>(rec.pieces[i] & 31);
        if (code < 1 || code > 28 || square >= kSquareCount) return false;
    }
    // 将棋の駒は全部で 40 枚。盤上（玉を含む）と持ち駒の合計がそれを超える記録は作れない。
    int total = rec.piece_count;
    for (int c = 0; c < 2; ++c) {
        for (int t = 0; t < 7; ++t) {
            if (rec.hands[c][t] > nnue_features::kHandLimits[static_cast<std::size_t>(t + 1)]) return false;
            total += rec.hands[c][t];
        }
    }
    return total <= 40;
}

// 記録した駒から位相バケットを数え直す（v3_bucket_of と同じ定義。bucket 欄のない古い記録にも使える）。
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
    return nnue_features::v3_bucket_from_material(hand_total, promoted);
}

// perspective から見た v3 特徴量の番号を out に書き、個数を count に返す（最大 38 + 40 個）。
inline void decode_sdata_perspective(const SdataRecord& rec,
                                     Color perspective,
                                     bool mirror_board,
                                     std::int32_t* out,
                                     int& count) {
    count = 0;
    int king = rec.king_sq[static_cast<int>(perspective)];
    if (mirror_board && king >= 0) king = nnue_features::mirror_square(king);

    const int n_pieces = std::min<int>(rec.piece_count, 40);
    for (int i = 0; i < n_pieces; ++i) {
        const std::uint16_t entry = rec.pieces[i];
        int sq = static_cast<int>(entry >> 5);
        const int code = static_cast<int>(entry & 31);
        if (code < 1 || code > 28 || sq < 0 || sq >= kSquareCount) continue;
        if (mirror_board) sq = nnue_features::mirror_square(sq);
        const int piece = code <= 14 ? code : -(code - 14);
        const int f = nnue_features::v3_board_feature(king, perspective, piece, sq);
        if (f >= 0) out[count++] = f;
    }
    for (int c = 0; c < 2; ++c) {
        const Color owner = static_cast<Color>(c);
        for (int t = 0; t < 7; ++t) {
            const int cnt = std::min<int>(rec.hands[c][t], nnue_features::kHandLimits[static_cast<std::size_t>(t + 1)]);
            const auto pt = static_cast<PieceType>(t + 1);
            for (int slot = 0; slot < cnt; ++slot) {
                const int f = nnue_features::v3_hand_feature(king, perspective, owner, pt, slot);
                if (f >= 0) out[count++] = f;
            }
        }
    }
}

}  // namespace shogi

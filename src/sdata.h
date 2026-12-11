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
inline bool sdata_record_valid(const SdataRecord& rec) noexcept {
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
inline int sdata_v3_bucket(const SdataRecord& rec) noexcept {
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

// perspective から見た v3 特徴量の番号を out[0..max_out-1] に書き、個数を count に返す。
// v3_king_bucket をループ外へ括り出し、1 局面あたりの特徴量展開コストを大幅に削減する。
inline void decode_sdata_perspective(const SdataRecord& rec,
                                     Color perspective,
                                     bool mirror_board,
                                     std::int32_t* out,
                                     int max_out,
                                     int& count) noexcept {
    count = 0;
    if (!out || max_out <= 0) return;

    int king = rec.king_sq[static_cast<int>(perspective)];
    if (mirror_board && king >= 0) king = nnue_features::mirror_square(king);

    bool king_mirror = false;
    const int king_bucket = nnue_features::v3_king_bucket(king, perspective, king_mirror);
    const int bucket_base = king_bucket * kNnueV3FeaturesPerKing;
    const bool flip_persp = (perspective == Color::White);
    const int persp_idx = static_cast<int>(perspective);

    const int n_pieces = std::min<int>(rec.piece_count, 40);
    for (int i = 0; i < n_pieces && count < max_out; ++i) {
        const std::uint16_t entry = rec.pieces[i];
        int sq = static_cast<int>(entry >> 5);
        const int code = static_cast<int>(entry & 31);
        if (code < 1 || code > 28 || sq < 0 || sq >= kSquareCount) continue;
        const bool is_black = (code <= 14);
        const int type = is_black ? code : (code - 14);
        const bool own = (is_black == !flip_persp);
        int plane = 0;
        if (type == static_cast<int>(PieceType::King)) {
            if (own) continue;
            plane = 26;
        } else {
            const int kind = type <= 7 ? type - 1 : type - 2;
            plane = (own ? 0 : 13) + kind;
        }
        if (mirror_board) sq = nnue_features::kMirrorSquare[static_cast<std::size_t>(sq)];
        int p_sq = flip_persp ? (80 - sq) : sq;
        if (king_mirror) p_sq = nnue_features::kMirrorSquare[static_cast<std::size_t>(p_sq)];
        out[count++] = bucket_base + plane * kSquareCount + p_sq;
    }

    const int hand_base = bucket_base + 27 * kSquareCount;
    for (int c = 0; c < 2 && count < max_out; ++c) {
        const int owner_off = hand_base + (c == persp_idx ? 0 : 38);
        for (int t = 0; t < 7 && count < max_out; ++t) {
            const int cnt = std::min<int>(rec.hands[c][t],
                                          nnue_features::kHandLimits[static_cast<std::size_t>(t + 1)]);
            const int type_base = owner_off + nnue_features::kHandOffsets[static_cast<std::size_t>(t + 1)];
            for (int slot = 0; slot < cnt && count < max_out; ++slot) {
                out[count++] = type_base + slot;
            }
        }
    }
}

// 既存呼び出し元互換オーバーロード（十分なサイズを持つバッファ向け）
inline void decode_sdata_perspective(const SdataRecord& rec,
                                     Color perspective,
                                     bool mirror_board,
                                     std::int32_t* out,
                                     int& count) noexcept {
    decode_sdata_perspective(rec, perspective, mirror_board, out, 256, count);
}

}  // namespace shogi

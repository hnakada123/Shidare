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

// MultiPV 兄弟対照学習および補助 Policy 学習用の固定長グループ記録（584 バイト、ゼロパディング）。
// root は探索起点の静かな非王手局面 x_0、leaves[0..num_children-1] は上位 MultiPV 候補手から
// 静止探索で到達した互いに異なる静かな末端局面 z_k を格納する。
struct SdataMpvGroup {
    SdataRecord root{};                  // 112B: parent position x_0 (score_cp = s_0, wdl = root STM outcome)
    SdataRecord leaves[4]{};             // 448B: up to 4 distinct qsearch-settled quiet leaf positions z_0..z_3
    std::int16_t child_scores_cp[4]{};   //   8B: root-STM-perspective MultiPV search scores s_0 >= s_1 >= ...
    std::int16_t root_static_cp = 0;     //   2B: static evaluation of x_0 before search (root STM perspective)
    std::int16_t root_qsearch_cp = 0;    //   2B: qsearch evaluation of x_0 before deep search (root STM perspective)
    std::uint8_t num_children = 0;       //   1B: valid children count K in 2..4
    std::int8_t signs[4]{};              //   4B: +1 if leaves[k].stm == root.stm else -1 (0 for k >= K)
    std::uint8_t best_to_sq = 0;         //   1B: root-STM-oriented destination square (0..80) of best move
    std::uint8_t best_from_or_drop = 0;  //   1B: root-STM-oriented from_sq (0..80) or 81 + (drop_pt - 1) (81..87)
    std::uint8_t best_piece_action = 0;  //   1B: 0..13=move(pt-1), 14..20=promote(pt-1), 21..27=drop(pt-1)
    std::uint8_t child_to_sq[4]{};       //   4B: root-STM-oriented destination square (0..80) of moves 0..K-1
};

static_assert(sizeof(SdataMpvGroup) == 584, "SdataMpvGroup must be exactly 584 bytes");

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

inline bool sdata_mpv_group_valid(const SdataMpvGroup& grp) noexcept {
    if (!sdata_record_valid(grp.root)) return false;
    if (grp.num_children < 2 || grp.num_children > 4) return false;
    if (grp.best_to_sq >= kSquareCount || grp.best_from_or_drop >= (kSquareCount + 7) ||
        grp.best_piece_action >= 28) {
        return false;
    }
    for (int k = 0; k < 4; ++k) {
        if (k < grp.num_children) {
            if (!sdata_record_valid(grp.leaves[k])) return false;
            const std::int8_t expected_sign = (grp.leaves[k].stm == grp.root.stm) ? 1 : -1;
            if (grp.signs[k] != expected_sign) return false;
            if (grp.child_to_sq[k] >= kSquareCount) return false;
        } else {
            if (grp.signs[k] != 0) return false;
        }
    }
    return true;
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

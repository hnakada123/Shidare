#pragma once

// NNUE の入力特徴量の定義（インデックス計算と位相バケット）。
// types.h だけに依存するヘッダーのみの実装で、エンジン本体（nnue.cpp）と
// 学習データの共有ローダー（tools/native/sdata.h, libshidare_sdata.so）が同じ定義を使う。
// 学習側の定数（tools/shidare_tools/nnue/format.py、tools/shidare_tools/nnue/model.py）もこの定義に合わせること。

#include <array>
#include <cstddef>

#include "types.h"

namespace shogi {

// v3/v4: HalfKA_hm（自玉を左右反転して 5 筋に畳む）+ 相手玉。
constexpr int kNnueV3KingBuckets = 46;  // 9 ranks x 5 mirrored files + 1 missing-king bucket
constexpr int kNnueV3FeaturesPerKing = 27 * 81 + 76;  // 13 own + 13 enemy + 1 enemy king + 76 hand
constexpr int kNnueV3FeatureCount = kNnueV3KingBuckets * kNnueV3FeaturesPerKing;  // 104,098
constexpr int kNnueV3Buckets = 8;

namespace nnue_features {

// 持ち駒の特徴量: 駒種（PieceType の値 1..7）ごとの先頭位置と枚数上限。
inline constexpr std::array<int, 8> kHandOffsets = {0, 0, 18, 22, 26, 30, 34, 36};
inline constexpr std::array<int, 8> kHandLimits = {0, 18, 4, 4, 4, 4, 2, 2};

inline constexpr std::array<int, kSquareCount> kMirrorSquare = [] {
    std::array<int, kSquareCount> table{};
    for (int r = 0; r < kBoardSize; ++r) {
        for (int c = 0; c < kBoardSize; ++c) {
            table[static_cast<std::size_t>(r * kBoardSize + c)] = r * kBoardSize + (kBoardSize - 1 - c);
        }
    }
    return table;
}();

// 盤の左右反転。範囲外の値はそのまま返す。
inline int mirror_square(int square) {
    return square < 0 || square >= kSquareCount ? square : kMirrorSquare[static_cast<std::size_t>(square)];
}

// ---- v3/v4 ----

// 自玉の升から玉バケット（0..44、玉なしは 45）を求め、左右反転するかを mirror に返す。
inline int v3_king_bucket(int king_square, Color perspective, bool& mirror) {
    if (king_square < 0 || king_square >= kSquareCount) {
        mirror = false;
        return kNnueV3KingBuckets - 1;
    }
    const int o_sq = (perspective == Color::Black) ? king_square : (80 - king_square);
    const int row = o_sq / kBoardSize;
    const int col = o_sq % kBoardSize;
    mirror = (col < 4);
    const int m_col = mirror ? (8 - col) : col;  // in 4..8
    return row * 5 + (m_col - 4);
}

inline int v3_board_feature(int king_square, Color perspective, int piece, int square) {
    const int type = static_cast<int>(piece_type(piece));
    if (type == 0) return -1;
    const bool own = (piece_color(piece) == perspective);
    int plane = 0;
    if (type == static_cast<int>(PieceType::King)) {
        if (own) return -1;
        plane = 26;  // Enemy king plane
    } else {
        const int kind = type <= 7 ? type - 1 : type - 2;
        plane = (own ? 0 : 13) + kind;
    }
    bool mirror = false;
    const int bucket = v3_king_bucket(king_square, perspective, mirror);
    int p_sq = (perspective == Color::Black) ? square : (80 - square);
    if (mirror) p_sq = kMirrorSquare[static_cast<std::size_t>(p_sq)];
    return bucket * kNnueV3FeaturesPerKing + plane * kSquareCount + p_sq;
}

inline int v3_hand_feature(int king_square, Color perspective, Color owner, PieceType piece, int slot) {
    const int type = static_cast<int>(unpromote(piece));
    if (type < 1 || type > 7 || slot < 0 || slot >= kHandLimits[static_cast<std::size_t>(type)]) return -1;
    bool mirror = false;
    const int bucket = v3_king_bucket(king_square, perspective, mirror);
    return bucket * kNnueV3FeaturesPerKing + 27 * kSquareCount + (owner == perspective ? 0 : 38) +
           kHandOffsets[static_cast<std::size_t>(type)] + slot;
}

// 位相バケット（0..7）: 持ち駒の総数と成駒の枚数から終盤度を測る。
inline int v3_bucket_from_material(int hand_total, int promoted_pieces) {
    const int score = hand_total + promoted_pieces * 2;
    if (score <= 0) return 0;
    if (score <= 2) return 1;
    if (score <= 4) return 2;
    if (score <= 6) return 3;
    if (score <= 8) return 4;
    if (score <= 11) return 5;
    if (score <= 14) return 6;
    return 7;
}

// 局面の位相バケット。Position（hand_count と piece_bb を持つ型）から数える。
// このヘッダーを Position に依存させないためテンプレートにしている。
template <typename PositionT>
int v3_bucket_of(const PositionT& position) {
    int hand_total = 0;
    int promoted = 0;
    for (const Color color : {Color::Black, Color::White}) {
        for (int t = 1; t <= 7; ++t) hand_total += position.hand_count(color, static_cast<PieceType>(t));
        for (int t = static_cast<int>(PieceType::ProPawn); t <= static_cast<int>(PieceType::Dragon); ++t) {
            promoted += position.piece_bb(color, static_cast<PieceType>(t)).count();
        }
    }
    return v3_bucket_from_material(hand_total, promoted);
}

}  // namespace nnue_features
}  // namespace shogi

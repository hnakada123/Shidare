#pragma once

// NNUE の入力特徴量の定義（インデックス計算と位相バケット）。
// types.h だけに依存するヘッダーのみの実装で、エンジン本体（nnue.cpp）と
// 学習データの共有ローダー（sdata.h, libshidare_sdata.so）が同じ定義を使う。
// 学習側の定数（tools/shidare_tools/nnue_v3.py、tools/nnue_v3_model.py、tools/nnue_data.py）もこの定義に合わせること。

#include <array>
#include <cstddef>
#include <type_traits>

#include "types.h"

namespace shogi {

// 旧形式 v1/v2: 玉位置（82 = 81 升 + 玉なし）ごとの HalfKP 風特徴量。
constexpr int kNnueFeaturesPerKing = 26 * 81 + 76;
constexpr int kNnueFeatureCount = 82 * kNnueFeaturesPerKing;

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

// ---- 旧形式 v1/v2 ----

inline int legacy_oriented_square(int square, Color perspective) {
    return square < 0 ? 81 : (perspective == Color::Black ? square : 80 - square);
}

inline int legacy_feature_base(int king, Color perspective) {
    return legacy_oriented_square(king, perspective) * kNnueFeaturesPerKing;
}

inline int legacy_board_feature(int king, Color perspective, int piece, int square) {
    const int type = static_cast<int>(piece_type(piece));
    if (type == 0 || type == static_cast<int>(PieceType::King)) return -1;
    const int kind = type <= 7 ? type - 1 : type - 2;
    const int side = piece_color(piece) == perspective ? 0 : 1;
    return legacy_feature_base(king, perspective) + (side * 13 + kind) * 81 +
           legacy_oriented_square(square, perspective);
}

inline int legacy_hand_feature(int king, Color perspective, Color owner, PieceType piece, int slot) {
    const int type = static_cast<int>(unpromote(piece));
    if (type < 1 || type > 7 || slot < 0 || slot >= kHandLimits[static_cast<std::size_t>(type)]) return -1;
    return legacy_feature_base(king, perspective) + 26 * 81 + (owner == perspective ? 0 : 38) +
           kHandOffsets[static_cast<std::size_t>(type)] + slot;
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

// 統計物理学・相転移論の「接触秩序変数」に基づく位相バケット（SHIDNN01 v6）。
// 持ち駒が少ない序中盤（mat<=3）を「静かな駒組み（0）」「前線接近（1）」「駒交換前の激突中盤（2）」へ分離する。
inline int v3_contact_bucket_from_stats(int hand_total, int promoted_pieces, int mid_pieces, int adv_pieces) {
    const int mat = hand_total + promoted_pieces * 2;
    if (mat <= 3) {
        const int contact = mid_pieces + adv_pieces * 2;
        if (contact <= 8) return 0;
        if (contact <= 14) return 1;
        return 2;
    }
    if (mat <= 6) return 3;
    if (mat <= 9) return 4;
    if (mat <= 12) return 5;
    if (mat <= 16) return 6;
    return 7;
}

template <typename PositionT>
int v3_contact_bucket_of(const PositionT& position) {
    using Bb = std::decay_t<decltype(position.occupied())>;
    int hand_total = 0;
    int promoted = 0;
    for (const Color color : {Color::Black, Color::White}) {
        for (int t = 1; t <= 7; ++t) hand_total += position.hand_count(color, static_cast<PieceType>(t));
        for (int t = static_cast<int>(PieceType::ProPawn); t <= static_cast<int>(PieceType::Dragon); ++t) {
            promoted += position.piece_bb(color, static_cast<PieceType>(t)).count();
        }
    }
    // 中段 4-6 段目（rows 3..5, bits 27..53）、先手進出（rows 0..4, bits 0..44）、後手進出（rows 4..8, bits 36..80）。
    constexpr std::uint64_t kMidLo = ((1ULL << 27) - 1ULL) << 27;
    constexpr std::uint64_t kBlackAdvLo = (1ULL << 45) - 1ULL;
    constexpr std::uint64_t kWhiteAdvLo = ~((1ULL << 36) - 1ULL);
    const Bb mid_mask(kMidLo, 0ULL);
    const Bb b_adv_mask(kBlackAdvLo, 0ULL);
    const Bb w_adv_mask(kWhiteAdvLo, Bb::kHiMask);
    const int mid_pieces = (position.occupied() & mid_mask).count();
    const int adv_pieces = (position.color_bb(Color::Black) & b_adv_mask).count() +
                           (position.color_bb(Color::White) & w_adv_mask).count();
    return v3_contact_bucket_from_stats(hand_total, promoted, mid_pieces, adv_pieces);
}

}  // namespace nnue_features
}  // namespace shogi

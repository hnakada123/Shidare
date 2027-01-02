#pragma once

// 起動時 1 回初期化のコンパクト静的攻撃テーブル（63+18 筋優先ビットボード対応）。
// Meyer's singleton ガードを避け、インライン自由関数で O(1) の飛び利き・近接利き・直線・間升を提供する。

#include <array>
#include <cstddef>
#include <cstdint>

#include "bitboard.h"
#include "types.h"

namespace shogi::attacks {

struct DiagMagic {
    std::uint64_t mask_lo = 0;
    std::uint32_t offset = 0;
    std::uint8_t shift_lo = 0;
    std::uint8_t hi_shift = 0;
    std::uint8_t hi_bit = 0;
    std::uint8_t hi_mask = 0;
};

// 全 17 本の対角線に対する可変長圧縮テーブル総エントリ数:
// 2*(1*1 + 2*1 + 3*2 + 4*4 + 5*8 + 6*16 + 7*32 + 8*64) + 9*128 = 2,946
inline constexpr std::size_t kDiagTableEntries = 2946;

struct AttackTables {
    std::array<Bitboard, kBoardSize> file_bb{};
    std::array<Bitboard, kBoardSize> rank_bb{};
    std::array<Bitboard, 2> promo_zone{};
    std::array<std::array<Bitboard, kHandPieceKinds>, 2> drop_masks{};

    // 近接利き（駒種 0..14 直接添字、from -> targets および target <- attackers）
    std::array<std::array<std::array<Bitboard, kSquareCount>, 15>, 2> step_from{};
    std::array<std::array<std::array<Bitboard, kSquareCount>, 15>, 2> step_to{};

    // 飛び利きの全線（遮蔽なし、ピン・開き王手候補の高速フィルタ用）
    std::array<Bitboard, kSquareCount> rook_lines{};
    std::array<Bitboard, kSquareCount> bishop_lines{};
    std::array<std::array<Bitboard, kSquareCount>, 2> lance_lines{};

    // 2 升の間の升（端点含まず）および 2 升を通る盤端までの直線（端点含む）
    std::array<std::array<Bitboard, kSquareCount>, kSquareCount> between{};
    std::array<std::array<Bitboard, kSquareCount>, kSquareCount> line{};

    // 筋・香の 9-bit 圧縮攻撃表（合計 6.9 KB、L1 キャッシュ常駐）
    std::array<std::array<std::uint16_t, 128>, kBoardSize> file_bits{};
    std::array<std::array<std::array<std::uint16_t, 128>, kBoardSize>, 2> lance_bits{};

    // 段 0 基準の横利き表（18 KB、任意の段 row は << row だけで O(1) 生成）
    std::array<std::array<Bitboard, 128>, kBoardSize> rank0_attacks{};

    // 対角線可変長圧縮表（各 47 KB × 2 = 94 KB）
    std::array<DiagMagic, kSquareCount> diag1_magic{};
    std::array<DiagMagic, kSquareCount> diag2_magic{};
    std::array<Bitboard, kDiagTableEntries> diag1_attacks{};
    std::array<Bitboard, kDiagTableEntries> diag2_attacks{};
};

extern const AttackTables g_tables;

// 遮蔽のない盤で、1 手で直接王手をかけられる移動元の上界。開き王手は別に扱う。
using CheckOrigins = std::array<std::array<std::array<Bitboard, 15>, kSquareCount>, 2>;
extern const CheckOrigins g_check_origins;

inline const Bitboard& check_origins(int king, PieceType type, Color color) {
    return g_check_origins[static_cast<std::size_t>(color)][static_cast<std::size_t>(king)]
                          [static_cast<std::size_t>(type)];
}

inline constexpr std::uint64_t kRank6Mask =
    (1ULL << 9) | (1ULL << 18) | (1ULL << 27) | (1ULL << 36) | (1ULL << 45) | (1ULL << 54);
inline constexpr std::uint64_t kRank6Magic =
    (1ULL << 48) | (1ULL << 40) | (1ULL << 32) | (1ULL << 24) | (1ULL << 16) | (1ULL << 8);
inline constexpr std::uint64_t kDiag1Magic =
    (1ULL << 57) | (1ULL << 48) | (1ULL << 39) | (1ULL << 30) | (1ULL << 21) | (1ULL << 12);
inline constexpr std::uint64_t kDiag2Magic =
    (1ULL << 57) | (1ULL << 50) | (1ULL << 43) | (1ULL << 36) | (1ULL << 29) | (1ULL << 22);

inline const Bitboard& file_bb(int col) { return g_tables.file_bb[static_cast<std::size_t>(col)]; }
inline const Bitboard& rank_bb(int row) { return g_tables.rank_bb[static_cast<std::size_t>(row)]; }
inline const Bitboard& promo_zone(Color color) { return g_tables.promo_zone[static_cast<std::size_t>(color)]; }
inline const Bitboard& drop_mask(Color color, PieceType type) {
    return g_tables.drop_masks[static_cast<std::size_t>(color)][static_cast<std::size_t>(type)];
}
inline const Bitboard& step_attacks(int from, PieceType type, Color color) {
    return g_tables.step_from[static_cast<std::size_t>(color)][static_cast<std::size_t>(type)][static_cast<std::size_t>(from)];
}
inline const Bitboard& step_attackers_mask(int target, PieceType type, Color attacker_color) {
    return g_tables.step_to[static_cast<std::size_t>(attacker_color)][static_cast<std::size_t>(type)][static_cast<std::size_t>(target)];
}
inline const Bitboard& between_bb(int sq1, int sq2) {
    return g_tables.between[static_cast<std::size_t>(sq1)][static_cast<std::size_t>(sq2)];
}
inline const Bitboard& line_bb(int sq1, int sq2) {
    return g_tables.line[static_cast<std::size_t>(sq1)][static_cast<std::size_t>(sq2)];
}
inline const Bitboard& rook_line(int sq) { return g_tables.rook_lines[static_cast<std::size_t>(sq)]; }
inline const Bitboard& bishop_line(int sq) { return g_tables.bishop_lines[static_cast<std::size_t>(sq)]; }
inline const Bitboard& lance_line(int sq, Color color) {
    return g_tables.lance_lines[static_cast<std::size_t>(color)][static_cast<std::size_t>(sq)];
}

#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
inline Bitboard file_attacks(int from, const Bitboard& occupied) {
    const int row = square_row(from);
    const int file = 8 - square_col(from);
    if (file < 7) {
        const int shift = file * 9;
        const std::uint32_t occ = static_cast<std::uint32_t>((occupied.lo >> (shift + 1)) & 0x7FULL);
        return Bitboard::from_raw(
            static_cast<std::uint64_t>(g_tables.file_bits[static_cast<std::size_t>(row)][occ]) << shift, 0ULL);
    }
    const int shift = (file - 7) * 9;
    const std::uint32_t occ = static_cast<std::uint32_t>((occupied.hi >> (shift + 1)) & 0x7FULL);
    return Bitboard::from_raw(
        0ULL, static_cast<std::uint64_t>(g_tables.file_bits[static_cast<std::size_t>(row)][occ]) << shift);
}

#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
inline Bitboard lance_attacks(int from, Color color, const Bitboard& occupied) {
    const int row = square_row(from);
    const int file = 8 - square_col(from);
    const std::size_t c = static_cast<std::size_t>(color);
    if (file < 7) {
        const int shift = file * 9;
        const std::uint32_t occ = static_cast<std::uint32_t>((occupied.lo >> (shift + 1)) & 0x7FULL);
        return Bitboard::from_raw(
            static_cast<std::uint64_t>(g_tables.lance_bits[c][static_cast<std::size_t>(row)][occ]) << shift, 0ULL);
    }
    const int shift = (file - 7) * 9;
    const std::uint32_t occ = static_cast<std::uint32_t>((occupied.hi >> (shift + 1)) & 0x7FULL);
    return Bitboard::from_raw(
        0ULL, static_cast<std::uint64_t>(g_tables.lance_bits[c][static_cast<std::size_t>(row)][occ]) << shift);
}

#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
inline Bitboard rank_attacks(int from, const Bitboard& occupied) {
    const int row = square_row(from);
    const int col = square_col(from);
    const std::uint64_t r_lo = (((occupied.lo >> row) & kRank6Mask) * kRank6Magic) >> 57;
    const std::uint64_t r_hi = ((occupied.hi >> row) & 1ULL) << 6;
    const Bitboard& base = g_tables.rank0_attacks[static_cast<std::size_t>(col)][r_lo | r_hi];
    return Bitboard::from_raw(base.lo << row, base.hi << row);
}

#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
inline Bitboard rook_attacks(int from, const Bitboard& occupied) {
    return file_attacks(from, occupied) | rank_attacks(from, occupied);
}

#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
inline Bitboard bishop_attacks(int from, const Bitboard& occupied) {
    const DiagMagic& m1 = g_tables.diag1_magic[static_cast<std::size_t>(from)];
    const std::uint64_t d1_lo = (((occupied.lo & m1.mask_lo) >> m1.shift_lo) * kDiag1Magic) >> 57;
    const std::uint64_t d1_hi = ((occupied.hi >> m1.hi_shift) & m1.hi_mask) << m1.hi_bit;
    const DiagMagic& m2 = g_tables.diag2_magic[static_cast<std::size_t>(from)];
    const std::uint64_t d2_lo = (((occupied.lo & m2.mask_lo) >> m2.shift_lo) * kDiag2Magic) >> 57;
    const std::uint64_t d2_hi = ((occupied.hi >> m2.hi_shift) & m2.hi_mask) << m2.hi_bit;
    return g_tables.diag1_attacks[m1.offset + (d1_lo | d1_hi)] |
           g_tables.diag2_attacks[m2.offset + (d2_lo | d2_hi)];
}

inline Bitboard attacks_from(int from, PieceType type, Color color, const Bitboard& occupied) {
    const Bitboard steps = step_attacks(from, type, color);
    switch (type) {
        case PieceType::Lance: return lance_attacks(from, color, occupied);
        case PieceType::Bishop: return bishop_attacks(from, occupied);
        case PieceType::Rook: return rook_attacks(from, occupied);
        case PieceType::Horse: return steps | bishop_attacks(from, occupied);
        case PieceType::Dragon: return steps | rook_attacks(from, occupied);
        default: return steps;
    }
}

inline Bitboard check_targets(PieceType landing_type, Color color, int enemy_king, const Bitboard& occupied) {
    const Bitboard steps = step_attackers_mask(enemy_king, landing_type, color);
    switch (landing_type) {
        case PieceType::Lance: return lance_attacks(enemy_king, opposite(color), occupied);
        case PieceType::Bishop: return bishop_attacks(enemy_king, occupied);
        case PieceType::Rook: return rook_attacks(enemy_king, occupied);
        case PieceType::Horse: return steps | bishop_attacks(enemy_king, occupied);
        case PieceType::Dragon: return steps | rook_attacks(enemy_king, occupied);
        case PieceType::King: return Bitboard{};
        default: return steps;
    }
}

}  // namespace shogi::attacks

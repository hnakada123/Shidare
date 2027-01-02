#include "attacks.h"

namespace shogi::attacks {
namespace {

constexpr int kDirRow[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
constexpr int kDirCol[8] = {0, 0, -1, 1, -1, 1, -1, 1};

enum Dir : int {
    North = 0,
    South = 1,
    West = 2,
    East = 3,
    NorthWest = 4,
    NorthEast = 5,
    SouthWest = 6,
    SouthEast = 7,
};

constexpr int orientation(Color color) { return color == Color::Black ? 1 : -1; }

void add_step(AttackTables& t, Color color, PieceType type, int sq, int dr, int dc) {
    const int sign = orientation(color);
    const int r = square_row(sq) + dr * sign;
    const int c = square_col(sq) + dc * sign;
    if (!is_on_board(r, c)) return;
    const int to = make_square(r, c);
    t.step_from[static_cast<std::size_t>(color)][static_cast<std::size_t>(type)][static_cast<std::size_t>(sq)].set(to);
    t.step_to[static_cast<std::size_t>(color)][static_cast<std::size_t>(type)][static_cast<std::size_t>(to)].set(sq);
}

Bitboard ray_attack(int from, int dr, int dc, const Bitboard& occ) {
    Bitboard out;
    int r = square_row(from) + dr;
    int c = square_col(from) + dc;
    while (is_on_board(r, c)) {
        const int sq = make_square(r, c);
        out.set(sq);
        if (occ.test(sq)) break;
        r += dr;
        c += dc;
    }
    return out;
}

AttackTables build_attack_tables() {
    AttackTables t{};

    for (int r = 0; r < kBoardSize; ++r) {
        for (int c = 0; c < kBoardSize; ++c) {
            const int sq = make_square(r, c);
            t.file_bb[static_cast<std::size_t>(c)].set(sq);
            t.rank_bb[static_cast<std::size_t>(r)].set(sq);
        }
    }

    // rays / between / line / slider lines
    for (int sq = 0; sq < kSquareCount; ++sq) {
        const int row = square_row(sq);
        const int col = square_col(sq);
        std::array<Bitboard, 8> rays{};
        for (int dir = 0; dir < 8; ++dir) {
            int r = row + kDirRow[dir];
            int c = col + kDirCol[dir];
            Bitboard between;
            while (is_on_board(r, c)) {
                const int to = make_square(r, c);
                rays[static_cast<std::size_t>(dir)].set(to);
                t.between[static_cast<std::size_t>(sq)][static_cast<std::size_t>(to)] = between;
                between.set(to);
                r += kDirRow[dir];
                c += kDirCol[dir];
            }
        }
        t.rook_lines[static_cast<std::size_t>(sq)] =
            rays[North] | rays[South] | rays[West] | rays[East];
        t.bishop_lines[static_cast<std::size_t>(sq)] =
            rays[NorthWest] | rays[NorthEast] | rays[SouthWest] | rays[SouthEast];
        t.lance_lines[static_cast<std::size_t>(Color::Black)][static_cast<std::size_t>(sq)] = rays[North];
        t.lance_lines[static_cast<std::size_t>(Color::White)][static_cast<std::size_t>(sq)] = rays[South];

        // 4 軸（縦・横・2対角）の盤端までの直線
        const Bitboard axes[4] = {
            square_bb(sq) | rays[North] | rays[South],
            square_bb(sq) | rays[West] | rays[East],
            square_bb(sq) | rays[NorthWest] | rays[SouthEast],
            square_bb(sq) | rays[NorthEast] | rays[SouthWest],
        };
        for (int a = 0; a < 4; ++a) {
            Bitboard members = axes[a];
            while (members.any()) {
                const int other = members.pop_lsb();
                if (other != sq) {
                    t.line[static_cast<std::size_t>(sq)][static_cast<std::size_t>(other)] = axes[a];
                }
            }
        }
    }

    // 近接利き・敵陣マスク・打ち駒マスク
    static constexpr int kPawn[][2] = {{-1, 0}};
    static constexpr int kKnight[][2] = {{-2, -1}, {-2, 1}};
    static constexpr int kSilver[][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {1, -1}, {1, 1}};
    static constexpr int kGold[][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, 0}};
    static constexpr int kKing[][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}};
    static constexpr int kRookStep[][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    static constexpr int kBishopStep[][2] = {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}};

    for (int ci = 0; ci < 2; ++ci) {
        const Color color = static_cast<Color>(ci);
        for (int sq = 0; sq < kSquareCount; ++sq) {
            for (const auto& d : kPawn) add_step(t, color, PieceType::Pawn, sq, d[0], d[1]);
            for (const auto& d : kKnight) add_step(t, color, PieceType::Knight, sq, d[0], d[1]);
            for (const auto& d : kSilver) add_step(t, color, PieceType::Silver, sq, d[0], d[1]);
            for (const auto& d : kGold) {
                add_step(t, color, PieceType::Gold, sq, d[0], d[1]);
                add_step(t, color, PieceType::ProPawn, sq, d[0], d[1]);
                add_step(t, color, PieceType::ProLance, sq, d[0], d[1]);
                add_step(t, color, PieceType::ProKnight, sq, d[0], d[1]);
                add_step(t, color, PieceType::ProSilver, sq, d[0], d[1]);
            }
            for (const auto& d : kKing) add_step(t, color, PieceType::King, sq, d[0], d[1]);
            for (const auto& d : kRookStep) add_step(t, color, PieceType::Horse, sq, d[0], d[1]);
            for (const auto& d : kBishopStep) add_step(t, color, PieceType::Dragon, sq, d[0], d[1]);

            const int row = square_row(sq);
            if (is_in_promotion_zone(color, row)) t.promo_zone[static_cast<std::size_t>(ci)].set(sq);
            for (int kind = 1; kind < kHandPieceKinds; ++kind) {
                const auto pt = static_cast<PieceType>(kind);
                if (!must_promote(pt, color, row)) {
                    t.drop_masks[static_cast<std::size_t>(ci)][static_cast<std::size_t>(kind)].set(sq);
                }
            }
        }
    }

    // 縦（筋）・香の 9-bit 攻撃表
    for (int row = 0; row < kBoardSize; ++row) {
        for (int occ = 0; occ < 128; ++occ) {
            std::uint16_t north = 0;
            for (int r = row - 1; r >= 0; --r) {
                north |= static_cast<std::uint16_t>(1U << r);
                if (r >= 1 && r <= 7 && ((occ >> (r - 1)) & 1)) break;
            }
            std::uint16_t south = 0;
            for (int r = row + 1; r < kBoardSize; ++r) {
                south |= static_cast<std::uint16_t>(1U << r);
                if (r >= 1 && r <= 7 && ((occ >> (r - 1)) & 1)) break;
            }
            t.file_bits[static_cast<std::size_t>(row)][static_cast<std::size_t>(occ)] =
                static_cast<std::uint16_t>(north | south);
            t.lance_bits[static_cast<std::size_t>(Color::Black)][static_cast<std::size_t>(row)][static_cast<std::size_t>(occ)] = north;
            t.lance_bits[static_cast<std::size_t>(Color::White)][static_cast<std::size_t>(row)][static_cast<std::size_t>(occ)] = south;
        }
    }

    // 段 0 基準の横利き表（他段は << row）。bit k は 1 筋先頭の file=k+1 (col=7-k) に対応。
    for (int col = 0; col < kBoardSize; ++col) {
        const int sq0 = make_square(0, col);
        for (int occ_idx = 0; occ_idx < 128; ++occ_idx) {
            Bitboard occ;
            for (int k = 0; k < 7; ++k) {
                if ((occ_idx >> k) & 1) occ.set(make_square(0, 7 - k));
            }
            t.rank0_attacks[static_cast<std::size_t>(col)][static_cast<std::size_t>(occ_idx)] =
                ray_attack(sq0, 0, -1, occ) | ray_attack(sq0, 0, 1, occ);
        }
    }

    // 対角線可変長圧縮表（file=8-col が増加する方向 dc=-1 に沿う）:
    // Diag1 (dr=+1, dc=-1: bit stride +10) / Diag2 (dr=-1, dc=-1: bit stride +8)
    auto build_diag_dir = [&](int dr, int dc,
                              std::array<DiagMagic, kSquareCount>& magics,
                              std::array<Bitboard, kDiagTableEntries>& table) {
        std::uint32_t cursor = 0;
        for (int sq = 0; sq < kSquareCount; ++sq) {
            int r = square_row(sq);
            int c = square_col(sq);
            // 最小 file（最大 col）端まで戻る
            while (is_on_board(r - dr, c - dc)) {
                r -= dr;
                c -= dc;
            }
            std::array<int, 7> lo_sqs{};
            int lo_cnt = 0;
            int hi_sq = -1;
            while (is_on_board(r, c)) {
                if (r >= 1 && r <= 7 && c >= 1 && c <= 7) {
                    const int s = make_square(r, c);
                    if (bitboard_detail::kSqToBit[static_cast<std::size_t>(s)] < 63) {
                        lo_sqs[static_cast<std::size_t>(lo_cnt++)] = s;
                    } else {
                        hi_sq = s;
                    }
                }
                r += dr;
                c += dc;
            }
            DiagMagic m{};
            m.offset = cursor;
            if (lo_cnt > 0) {
                const int first_bit = bitboard_detail::kSqToBit[static_cast<std::size_t>(lo_sqs[0])];
                m.shift_lo = static_cast<std::uint8_t>(first_bit);
                for (int k = 0; k < lo_cnt; ++k) {
                    const int bit = bitboard_detail::kSqToBit[static_cast<std::size_t>(lo_sqs[static_cast<std::size_t>(k)])];
                    m.mask_lo |= 1ULL << bit;
                }
            }
            m.hi_bit = static_cast<std::uint8_t>(lo_cnt);
            if (hi_sq >= 0) {
                const int hbit = bitboard_detail::kSqToBit[static_cast<std::size_t>(hi_sq)] - 63;
                m.hi_shift = static_cast<std::uint8_t>(hbit);
                m.hi_mask = 1U;
            }
            magics[static_cast<std::size_t>(sq)] = m;

            const int total_bits = lo_cnt + (hi_sq >= 0 ? 1 : 0);
            const int entries = 1 << total_bits;
            for (int idx = 0; idx < entries; ++idx) {
                Bitboard occ;
                for (int k = 0; k < lo_cnt; ++k) {
                    if ((idx >> k) & 1) occ.set(lo_sqs[static_cast<std::size_t>(k)]);
                }
                if (hi_sq >= 0 && ((idx >> lo_cnt) & 1)) occ.set(hi_sq);
                table[cursor + static_cast<std::uint32_t>(idx)] =
                    ray_attack(sq, dr, dc, occ) | ray_attack(sq, -dr, -dc, occ);
            }
            cursor += static_cast<std::uint32_t>(entries);
        }
    };

    build_diag_dir(1, -1, t.diag1_magic, t.diag1_attacks);
    build_diag_dir(-1, -1, t.diag2_magic, t.diag2_attacks);

    return t;
}

}  // namespace

const AttackTables g_tables = build_attack_tables();

// g_tables の初期化後に、手生成と同じ利き計算で成り・不成の両方を集計する。
const CheckOrigins g_check_origins = [] {
    CheckOrigins origins{};
    for (const auto color : {Color::Black, Color::White}) {
        auto& by_king = origins[static_cast<std::size_t>(color)];
        const Bitboard zone = promo_zone(color);
        for (std::size_t pc = 1; pc < by_king[0].size(); ++pc) {
            const auto type = static_cast<PieceType>(pc);
            for (int from = 0; from < kSquareCount; ++from) {
                Bitboard targets = attacks_from(from, type, color, {});
                while (targets.any()) {
                    const int to = targets.pop_lsb();
                    Bitboard kings = attacks_from(to, type, color, {});
                    if (can_promote(type) && (zone.test(from) || zone.test(to))) {
                        kings |= attacks_from(to, promote(type), color, {});
                    }
                    while (kings.any()) by_king[static_cast<std::size_t>(kings.pop_lsb())][pc].set(from);
                }
            }
        }
    }
    return origins;
}();

}  // namespace shogi::attacks

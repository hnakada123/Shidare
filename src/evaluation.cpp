#include "evaluation.h"
#include "evaluation_tables.h"
#include "position.h"
#include "nnue.h"
#include "path_text.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>

namespace shogi {

namespace {

constexpr int kTempoBonus = 12;
// Evaluator の設定番号の払い出し。0 は既定の手作り評価に予約する。
std::atomic<std::uint64_t> last_evaluator_id{0};

std::uint64_t next_evaluator_id() {
    return last_evaluator_id.fetch_add(1, std::memory_order_relaxed) + 1;
}

enum EvaluationFeature : std::size_t {
    Material, PieceSquare, Mobility, Camp, Hanging, RookConfinement,
    HandBonus, KingSafety, Check, Tempo,
};

struct AttackMaps {
    std::array<Bitboard, 2> all{};
    std::array<Bitboard, 2> multiple{};
    std::array<Bitboard, 2> pawn{};
    std::array<Bitboard, 2> ln{};
    std::array<Bitboard, 2> minor{};
    std::array<Bitboard, 2> major{};
    std::array<Bitboard, 2> promo_major{};
};

int orientation(Color color) {
    return color == Color::Black ? 1 : -1;
}

int forward_progress(Color color, int row) {
    return color == Color::Black ? 8 - row : row;
}

struct PrecomputedEvalTables {
    std::array<std::array<std::array<int, kSquareCount>, 15>, 2> pst_mg{};
    std::array<std::array<std::array<int, kSquareCount>, 15>, 2> pst_eg{};
    std::array<int, 15> def_kp_group{};
    std::array<int, 15> atk_kp_group{};
    std::array<int, 15> camp_bonus{};
    std::array<int, 15> guard_weight{};
};

int piece_pst_group(PieceType type) {
    switch (type) {
        case PieceType::Pawn: return 0;
        case PieceType::Lance: return 1;
        case PieceType::Knight: return 2;
        case PieceType::Silver: return 3;
        case PieceType::Gold: return 4;
        case PieceType::Bishop: return 5;
        case PieceType::Rook: return 6;
        case PieceType::King: return 7;
        case PieceType::ProPawn:
        case PieceType::ProLance:
        case PieceType::ProKnight:
        case PieceType::ProSilver: return 8;
        case PieceType::Horse: return 9;
        case PieceType::Dragon: return 10;
        default: return -1;
    }
}

const PrecomputedEvalTables& eval_lut() {
    static const PrecomputedEvalTables lut = [] {
        PrecomputedEvalTables t;
        t.def_kp_group = {-1, 0, 1, 1, 2, 3, 5, 5, -1, 4, 4, 4, 4, 5, 5};
        t.atk_kp_group = {-1, 0, 1, 1, 2, 3, 5, 5, -1, 4, 4, 4, 4, 6, 7};
        t.guard_weight = {3, 4, 3, 3, 12, 14, 3, 3, 3, 10, 10, 10, 10, 3, 3};
        static constexpr std::array<int, 15> kCampIdx = {
            -1, 0, 1, 2, 3, 4, 5, 6, -1, 7, 7, 7, 7, 8, 9,
        };
        for (int pt = 1; pt <= 14; ++pt) {
            if (kCampIdx[pt] >= 0) t.camp_bonus[pt] = eval_tables::kCamp[kCampIdx[pt]];
            const int pg = piece_pst_group(static_cast<PieceType>(pt));
            if (pg < 0) continue;
            for (int side = 0; side < 2; ++side) {
                for (int sq = 0; sq < kSquareCount; ++sq) {
                    const int row = square_row(sq);
                    const int col = square_col(sq);
                    const int r_ori = side == 0 ? row : 8 - row;
                    const int c_sym = std::min(col, 8 - col);
                    const int sym_sq = r_ori * 5 + c_sym;
                    t.pst_mg[side][pt][sq] = eval_tables::kPstMg[pg][sym_sq];
                    t.pst_eg[side][pt][sq] = eval_tables::kPstEg[pg][sym_sq];
                }
            }
        }
        return t;
    }();
    return lut;
}

inline int kp_offset(int dr, int dc) {
    if (dr < -2 || dr > 2 || dc > 2) return -1;
    const int idx = (dr + 2) * 3 + dc;
    if (idx == 6) return -1;
    return idx < 6 ? idx : idx - 1;
}

int drop_pressure(const Position& position, Color defender, int king, const AttackMaps& attacks) {
    const Color attacker = opposite(defender);
    const int us = static_cast<int>(defender);
    const int them = static_cast<int>(attacker);
    const auto empty = ~position.occupied();
    int pressure = 0;
    for (int kind = 1; kind <= 7; ++kind) {
        const auto type = static_cast<PieceType>(kind);
        if (position.hand_count(attacker, type) == 0) continue;
        auto checks = position.check_targets(type, attacker, king, position.occupied()) & empty;
        int threats = 0;
        while (checks.any()) {
            const int square = checks.pop_lsb();
            const int row = square_row(square);
            if (must_promote(type, attacker, row)) continue;
            if (type == PieceType::Pawn && position.has_pawn_on_file(attacker, square_col(square))) continue;
            threats += !attacks.all[us].test(square) ? 3 : (attacks.all[them].test(square) ? 2 : 1);
        }
        pressure += std::min(threats, 12) * (type == PieceType::Gold || type == PieceType::Silver ? 3 : 2);
    }
    return pressure;
}

int king_safety_score(const Position& position,
                      Color color,
                      int progress,
                      const AttackMaps& attacks,
                      bool in_check) {
    const int king_square = position.find_king(color);
    if (king_square == -1) return 0;

    const auto& kt = eval_tables::kKingTac;
    const auto& lut = eval_lut();
    const int row = square_row(king_square);
    const int col = square_col(king_square);
    const int w_mg = 256 - progress;
    const int w_eg = progress;
    const Color enemy = opposite(color);
    const int us = static_cast<int>(color);
    const int them = static_cast<int>(enemy);
    const Bitboard own_occ = position.color_bb(color);
    const Bitboard ring = position.step_attacks_from(king_square, PieceType::King, color);

    int defenders = 0;
    Bitboard friendly_neighbors = ring & own_occ;
    while (friendly_neighbors.any()) {
        const int square = friendly_neighbors.pop_lsb();
        defenders += lut.guard_weight[static_cast<int>(piece_type(position.piece_at(square)))];
    }

    int g1 = 0, g2 = 0, gconn = 0;
    auto guards = position.piece_bb(color, PieceType::Gold) | position.piece_bb(color, PieceType::Silver);
    while (guards.any()) {
        const int gsq = guards.pop_lsb();
        const int dist = std::max(std::abs(square_row(gsq) - row), std::abs(square_col(gsq) - col));
        if (dist == 1) ++g1;
        else if (dist == 2) ++g2;
        if (dist <= 2 && attacks.multiple[us].test(gsq)) ++gconn;
    }

    const Bitboard att_ring = ring & attacks.all[them];
    const int single_att = att_ring.count();
    const int mult_ring = (att_ring & attacks.multiple[them]).count();
    const int total_att = single_att + mult_ring;

    int score = (defenders * kt[0]) / 10 + g1 * kt[1] + g2 * kt[2] + gconn * kt[3];
    int tapered_mg = single_att * kt[4] + mult_ring * kt[6];
    int tapered_eg = single_att * kt[5] + mult_ring * kt[7];

    if (kt[8] != 0) score += (ring & attacks.minor[them]).count() * kt[8];
    if (kt[9] != 0) score += (ring & attacks.major[them]).count() * kt[9];
    if (kt[10] != 0) score += (ring & attacks.promo_major[them]).count() * kt[10];

    if (total_att > 0 || in_check) {
        Bitboard cand = ring & ~own_occ & ~attacks.all[them];
        int safe = 0;
        if (!in_check) {
            safe = cand.count();
        } else {
            auto without_king = position.occupied();
            without_king.reset(king_square);
            while (cand.any()) {
                if (!position.attackers_to(cand.pop_lsb(), enemy, without_king).any()) ++safe;
            }
        }
        score += safe * kt[11];
        if (safe == 0) score += kt[12];
    }

    const int pressure = drop_pressure(position, color, king_square, attacks);
    tapered_mg += (pressure * kt[13]) / 10;
    tapered_eg += (pressure * kt[14]) / 10;

    const int front_delta = -orientation(color);
    int front_empty = 0, front_enemy = 0, front_attacked = 0;
    for (int step = 1; step <= 2; ++step) {
        const int fr = row + front_delta * step;
        if (!is_on_board(fr, col)) continue;
        const int fsq = make_square(fr, col);
        const int fp = position.piece_at(fsq);
        if (fp == 0) ++front_empty;
        else if (piece_color(fp) != color) ++front_enemy;
        if (attacks.all[them].test(fsq)) ++front_attacked;
    }
    score += front_empty * kt[15] + front_enemy * kt[16] + front_attacked * kt[17];

    if (!position.has_pawn_on_file(color, col)) score += kt[18];
    int adj_open = 0;
    if (col > 0 && !position.has_pawn_on_file(color, col - 1)) ++adj_open;
    if (col < 8 && !position.has_pawn_on_file(color, col + 1)) ++adj_open;
    score += adj_open * kt[19];

    if (total_att > 0) {
        const int enemy_hand_power =
            position.hand_count(enemy, PieceType::Pawn) * 1 +
            position.hand_count(enemy, PieceType::Lance) * 2 +
            position.hand_count(enemy, PieceType::Knight) * 3 +
            position.hand_count(enemy, PieceType::Silver) * 4 +
            position.hand_count(enemy, PieceType::Gold) * 5 +
            position.hand_count(enemy, PieceType::Bishop) * 6 +
            position.hand_count(enemy, PieceType::Rook) * 7;
        if (enemy_hand_power > 0) {
            const int inter = std::min(enemy_hand_power, 20) * std::min(total_att, 8);
            tapered_mg += (inter * kt[20]) / 10;
            tapered_eg += (inter * kt[21]) / 10;
        }
    }

    score += (tapered_mg * w_mg + tapered_eg * w_eg) / 256;
    return score;
}

}  // namespace

int evaluation_progress(const Position& position) {
    static constexpr std::array<int, 8> kHandProgressWeight = {0, 2, 3, 3, 4, 4, 6, 7};
    int progress = 0;
    auto occupied = position.occupied();
    while (occupied.any()) {
        const int square = occupied.pop_lsb();
        const int piece = position.piece_at(square);
        const auto type = piece_type(piece);
        const auto base = unpromote(type);
        const int advance = forward_progress(piece_color(piece), square_row(square));
        const int initial = base == PieceType::Pawn ? 2 :
                            (base == PieceType::Bishop || base == PieceType::Rook ? 1 : 0);
        const int weight = base == PieceType::King ? 4 :
                           (base == PieceType::Bishop || base == PieceType::Rook ? 3 : 1);
        progress += std::max(0, advance - initial) * weight;
        if (is_promoted(type)) progress += 6;
    }
    for (int kind = 1; kind <= 7; ++kind) {
        const auto type = static_cast<PieceType>(kind);
        const int count = position.hand_count(Color::Black, type) + position.hand_count(Color::White, type);
        progress += count * kHandProgressWeight[kind];
    }
    return std::min(256, progress * 2);
}

EvaluationFeatures extract_evaluation_features(const Position& position) {
    static constexpr std::array<int, 8> kHandProgressWeight = {0, 2, 3, 3, 4, 4, 6, 7};
    const auto& lut = eval_lut();
    const auto& mob_w = eval_tables::kMobility;
    const auto& st_w = eval_tables::kStruct;
    const auto& hang_w = eval_tables::kHanging;
    const auto& conf_w = eval_tables::kConfinement;

    EvaluationFeatures features{};
    AttackMaps attacks;
    const Bitboard occupied_all = position.occupied();
    const Bitboard black_occ = position.color_bb(Color::Black);
    const Bitboard white_occ = position.color_bb(Color::White);
    const int king_sq[2] = {position.find_king(Color::Black), position.find_king(Color::White)};
    const int king_r[2] = {king_sq[0] >= 0 ? square_row(king_sq[0]) : -1,
                           king_sq[1] >= 0 ? square_row(king_sq[1]) : -1};
    const int king_c[2] = {king_sq[0] >= 0 ? square_col(king_sq[0]) : -1,
                           king_sq[1] >= 0 ? square_col(king_sq[1]) : -1};

    struct MajorEntry {
        Color color;
        PieceType type;
        Bitboard valid_attacks;
    };
    std::array<MajorEntry, 8> majors{};
    int major_count = 0;

    int rook_cnt[2] = {0, 0};
    int bishop_cnt[2] = {0, 0};
    int raw_progress = 0;
    int pst_mg = 0, pst_eg = 0;
    int kp_score = 0;

    auto occupied = occupied_all;
    while (occupied.any()) {
        const int square = occupied.pop_lsb();
        const int piece = position.piece_at(square);
        const Color color = piece_color(piece);
        const int side = static_cast<int>(color);
        const PieceType type = piece_type(piece);
        const int pt = static_cast<int>(type);
        const int row = square_row(square);
        const int col = square_col(square);
        const int sign = color == Color::Black ? 1 : -1;

        const Bitboard piece_attacks = position.attacks_from(square, type, color, occupied_all);
        attacks.multiple[side] |= attacks.all[side] & piece_attacks;
        attacks.all[side] |= piece_attacks;
        if (type == PieceType::Pawn) {
            attacks.pawn[side] |= piece_attacks;
        } else if (type == PieceType::Lance || type == PieceType::Knight) {
            attacks.ln[side] |= piece_attacks;
            attacks.minor[side] |= piece_attacks;
        } else if (type == PieceType::Silver || type == PieceType::Gold ||
                   type == PieceType::ProPawn || type == PieceType::ProLance ||
                   type == PieceType::ProKnight || type == PieceType::ProSilver) {
            attacks.minor[side] |= piece_attacks;
        } else if (type == PieceType::Bishop || type == PieceType::Rook) {
            attacks.major[side] |= piece_attacks;
        } else if (type == PieceType::Horse || type == PieceType::Dragon) {
            attacks.promo_major[side] |= piece_attacks;
        }

        const auto base = unpromote(type);
        const int advance = forward_progress(color, row);
        const int initial = base == PieceType::Pawn ? 2 :
                            (base == PieceType::Bishop || base == PieceType::Rook ? 1 : 0);
        const int pweight = base == PieceType::King ? 4 :
                            (base == PieceType::Bishop || base == PieceType::Rook ? 3 : 1);
        raw_progress += std::max(0, advance - initial) * pweight;
        if (is_promoted(type)) raw_progress += 6;

        features[Material] += sign * eval_tables::kMaterial[pt];
        pst_mg += sign * lut.pst_mg[side][pt][square];
        pst_eg += sign * lut.pst_eg[side][pt][square];
        if (type == PieceType::King) continue;

        const Bitboard own_occ = side == 0 ? black_occ : white_occ;
        const Bitboard valid_att = piece_attacks & ~own_occ;

        switch (type) {
            case PieceType::Pawn:
                if (mob_w[0]) features[Mobility] += sign * valid_att.count() * mob_w[0];
                break;
            case PieceType::Lance:
                if (mob_w[1]) features[Mobility] += sign * valid_att.count() * mob_w[1];
                break;
            case PieceType::Knight:
                if (mob_w[2]) features[Mobility] += sign * valid_att.count() * mob_w[2];
                break;
            case PieceType::Silver:
                if (mob_w[3]) features[Mobility] += sign * valid_att.count() * mob_w[3];
                break;
            case PieceType::Gold:
                if (mob_w[4]) features[Mobility] += sign * valid_att.count() * mob_w[4];
                break;
            case PieceType::ProPawn:
            case PieceType::ProLance:
            case PieceType::ProKnight:
            case PieceType::ProSilver:
                if (mob_w[5]) features[Mobility] += sign * valid_att.count() * mob_w[5];
                break;
            case PieceType::Bishop:
                if (mob_w[6]) features[Mobility] += sign * valid_att.count() * mob_w[6];
                ++bishop_cnt[side];
                if (major_count < 8) majors[major_count++] = {color, type, valid_att};
                break;
            case PieceType::Rook:
                if (mob_w[7]) features[Mobility] += sign * valid_att.count() * mob_w[7];
                ++rook_cnt[side];
                if (major_count < 8) majors[major_count++] = {color, type, valid_att};
                break;
            case PieceType::Horse: {
                if (mob_w[8] != 0 || mob_w[9] != 0) {
                    const int st = (position.step_attacks_from(square, PieceType::Horse, color) & ~own_occ).count();
                    const int tot = valid_att.count();
                    features[Mobility] += sign * ((tot - st) * mob_w[8] + st * mob_w[9]);
                }
                ++bishop_cnt[side];
                if (mob_w[14] && major_count < 8) majors[major_count++] = {color, type, valid_att};
                break;
            }
            case PieceType::Dragon: {
                if (mob_w[10] != 0 || mob_w[11] != 0) {
                    const int st = (position.step_attacks_from(square, PieceType::Dragon, color) & ~own_occ).count();
                    const int tot = valid_att.count();
                    features[Mobility] += sign * ((tot - st) * mob_w[10] + st * mob_w[11]);
                }
                ++rook_cnt[side];
                if (mob_w[15] && major_count < 8) majors[major_count++] = {color, type, valid_att};
                break;
            }
            default:
                break;
        }

        if (is_in_promotion_zone(color, row)) {
            features[Camp] += sign * lut.camp_bonus[pt];
        }

        if (type == PieceType::Rook || type == PieceType::Dragon) {
            const bool own_pawn = position.has_pawn_on_file(color, col);
            if (!own_pawn) {
                if (!position.has_pawn_on_file(opposite(color), col)) {
                    pst_mg += sign * st_w[0];
                    pst_eg += sign * st_w[1];
                } else {
                    pst_mg += sign * st_w[2];
                    pst_eg += sign * st_w[3];
                }
            }
        }

        // 5x5 Own-King Defense KP & Enemy-King Attack KP
        if (king_sq[side] >= 0) {
            const int dr = (row - king_r[side]) * orientation(color);
            const int dc = std::abs(col - king_c[side]);
            const int kpo = kp_offset(dr, dc);
            const int dg = lut.def_kp_group[pt];
            if (kpo >= 0 && dg >= 0) {
                kp_score += sign * eval_tables::kDefKp[dg][kpo];
            }
        }
        const int enemy = 1 - side;
        if (king_sq[enemy] >= 0) {
            const int dr = (row - king_r[enemy]) * orientation(opposite(color));
            const int dc = std::abs(col - king_c[enemy]);
            const int kpo = kp_offset(dr, dc);
            const int ag = lut.atk_kp_group[pt];
            if (kpo >= 0 && ag >= 0) {
                kp_score += sign * eval_tables::kAtkKp[ag][kpo];
            }
        }
    }

    int hand_mg = 0, hand_eg = 0;
    for (int index = 1; index <= static_cast<int>(PieceType::Rook); ++index) {
        const PieceType piece = static_cast<PieceType>(index);
        const int b_count = position.hand_count(Color::Black, piece);
        const int w_count = position.hand_count(Color::White, piece);
        raw_progress += (b_count + w_count) * kHandProgressWeight[index];
        const int diff = b_count - w_count;
        if (diff != 0) {
            features[Material] += diff * eval_tables::kMaterial[index];
            hand_mg += diff * eval_tables::kHandMg[index - 1];
            hand_eg += diff * eval_tables::kHandEg[index - 1];
        }
    }
    const int first_pawn_diff = (position.hand_count(Color::Black, PieceType::Pawn) > 0 ? 1 : 0) -
                                (position.hand_count(Color::White, PieceType::Pawn) > 0 ? 1 : 0);
    if (first_pawn_diff != 0) {
        hand_mg += first_pawn_diff * eval_tables::kHandMg[7];
        hand_eg += first_pawn_diff * eval_tables::kHandEg[7];
    }

    for (int side = 0; side < 2; ++side) {
        const int sign = side == 0 ? 1 : -1;
        if (rook_cnt[side] + position.hand_count(static_cast<Color>(side), PieceType::Rook) >= 2) {
            pst_mg += sign * st_w[8];
            pst_eg += sign * st_w[9];
        }
        if (bishop_cnt[side] + position.hand_count(static_cast<Color>(side), PieceType::Bishop) >= 2) {
            pst_mg += sign * st_w[10];
            pst_eg += sign * st_w[11];
        }
    }

    // Defended pawns bonus (fast bitboard popcount)
    if (st_w[4] != 0 || st_w[5] != 0) {
        const int def_pawns =
            (position.piece_bb(Color::Black, PieceType::Pawn) & attacks.all[0]).count() -
            (position.piece_bb(Color::White, PieceType::Pawn) & attacks.all[1]).count();
        pst_mg += def_pawns * st_w[4];
        pst_eg += def_pawns * st_w[5];
    }

    const int progress = std::min(256, raw_progress * 2);
    const int w_mg = 256 - progress;
    const int w_eg = progress;
    features[PieceSquare] = (pst_mg * w_mg + pst_eg * w_eg) / 256;
    features[HandBonus] = (hand_mg * w_mg + hand_eg * w_eg) / 256;

    // Safe major mobility and Rook/Bishop confinement
    for (int i = 0; i < major_count; ++i) {
        const auto& m = majors[i];
        const int sign = m.color == Color::Black ? 1 : -1;
        const int them = static_cast<int>(opposite(m.color));
        const Bitboard safe = m.valid_attacks & ~attacks.all[them];
        if (m.type == PieceType::Rook) {
            if (mob_w[13]) features[Mobility] += sign * safe.count() * mob_w[13];
            if (safe.none()) features[RookConfinement] -= sign * conf_w[0];
            else if (!safe.more_than_one()) features[RookConfinement] -= sign * conf_w[1];
        } else if (m.type == PieceType::Bishop) {
            if (mob_w[12]) features[Mobility] += sign * safe.count() * mob_w[12];
            if (safe.none()) features[RookConfinement] -= sign * conf_w[2];
            else if (!safe.more_than_one()) features[RookConfinement] -= sign * conf_w[3];
        } else if (m.type == PieceType::Horse) {
            features[Mobility] += sign * safe.count() * mob_w[14];
        } else if (m.type == PieceType::Dragon) {
            features[Mobility] += sign * safe.count() * mob_w[15];
        }
    }

    // Hanging & lesser-attacker threats (bitboard-accelerated)
    const Color stm = position.side_to_move();
    for (int side = 0; side < 2; ++side) {
        const Color color = static_cast<Color>(side);
        const int them = 1 - side;
        const int sign = side == 0 ? 1 : -1;
        const int stm_off = (stm == color) ? 0 : 1;
        const Bitboard own_no_king = (side == 0 ? black_occ : white_occ) & ~position.piece_bb(color, PieceType::King);
        const Bitboard own_pawns = position.piece_bb(color, PieceType::Pawn);
        const Bitboard attacked = own_no_king & attacks.all[them];
        if (attacked.none()) continue;

        const Bitboard undefended = attacked & ~attacks.all[side];
        if (undefended.any()) {
            const int u_pawns = (undefended & own_pawns).count();
            if (u_pawns) features[Hanging] -= sign * u_pawns * hang_w[2 + stm_off];
            Bitboard u_np = undefended & ~own_pawns;
            while (u_np.any()) {
                const int sq = u_np.pop_lsb();
                features[Hanging] -= sign * (piece_value(piece_type(position.piece_at(sq))) * hang_w[stm_off]) / 100;
            }
        }
        const Bitboard defended = attacked & attacks.all[side];
        if (defended.any()) {
            const Bitboard by_pawn = defended & ~own_pawns & attacks.pawn[them];
            if (by_pawn.any()) features[Hanging] -= sign * by_pawn.count() * hang_w[4 + stm_off];

            const Bitboard remaining = defended & ~by_pawn;
            const Bitboard majors_bb = position.piece_bb(color, PieceType::Bishop) |
                                       position.piece_bb(color, PieceType::Rook) |
                                       position.piece_bb(color, PieceType::Horse) |
                                       position.piece_bb(color, PieceType::Dragon);
            const Bitboard maj_by_min = remaining & majors_bb & attacks.minor[them];
            if (maj_by_min.any()) features[Hanging] -= sign * maj_by_min.count() * hang_w[6 + stm_off];

            const Bitboard gs_bb = position.piece_bb(color, PieceType::Silver) |
                                   position.piece_bb(color, PieceType::Gold) |
                                   position.piece_bb(color, PieceType::ProPawn) |
                                   position.piece_bb(color, PieceType::ProLance) |
                                   position.piece_bb(color, PieceType::ProKnight) |
                                   position.piece_bb(color, PieceType::ProSilver);
            const Bitboard gs_by_ln = remaining & ~maj_by_min & gs_bb & attacks.ln[them];
            if (gs_by_ln.any()) features[Hanging] -= sign * gs_by_ln.count() * hang_w[8 + stm_off];
        }
    }

    const bool black_in_check = king_sq[0] >= 0 && attacks.all[1].test(king_sq[0]);
    const bool white_in_check = king_sq[1] >= 0 && attacks.all[0].test(king_sq[1]);

    features[KingSafety] = kp_score +
                           king_safety_score(position, Color::Black, progress, attacks, black_in_check) -
                           king_safety_score(position, Color::White, progress, attacks, white_in_check);
    features[Check] = ((white_in_check ? 1 : 0) - (black_in_check ? 1 : 0)) * eval_tables::kCheckBonus;
    features[Tempo] = stm == Color::Black ? kTempoBonus : -kTempoBonus;
    return features;
}

int evaluate_handcrafted_position(const Position& position,
                                  const EvaluationWeights& weights,
                                  bool default_weights) {
    const auto features = extract_evaluation_features(position);
    if (default_weights) {
        int score = 0;
        for (int value : features) score += value;
        return position.side_to_move() == Color::Black ? score : -score;
    }
    double score = 0;
    for (std::size_t i = 0; i < features.size(); ++i) score += features[i] * weights[i];
    const int rounded = static_cast<int>(std::lround(score));
    return position.side_to_move() == Color::Black ? rounded : -rounded;
}

int evaluate_handcrafted_position(const Position& position) {
    return evaluate_handcrafted_position(position, kDefaultEvaluationWeights, true);
}

bool validate_evaluation_weights(const EvaluationWeights& weights, std::string* error) {
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (!std::isfinite(weights[i]) || weights[i] < 0 || weights[i] > 4) {
            if (error) *error = std::string("Invalid evaluation weight: ") + kEvaluationFeatureNames[i];
            return false;
        }
    }
    if (error) error->clear();
    return true;
}

bool read_evaluation_weights(const std::filesystem::path& path, EvaluationWeights& weights, std::string& error) {
    std::ifstream input(path);
    if (!input) { error = "Cannot open evaluation weights: " + path_to_text(path); return false; }
    std::string magic;
    int version = 0;
    if (!(input >> magic >> version) || magic != "SHIDARE_HCE" || version != 1) {
        error = "Invalid evaluation weights header (expected SHIDARE_HCE 1)";
        return false;
    }
    EvaluationWeights read{};
    for (std::size_t i = 0; i < read.size(); ++i) {
        std::string name;
        if (!(input >> name >> read[i]) || name != kEvaluationFeatureNames[i]) {
            error = std::string("Missing, invalid or out-of-order evaluation weight: ") + kEvaluationFeatureNames[i];
            return false;
        }
    }
    std::string extra;
    if (input >> extra) { error = "Unexpected data after evaluation weights"; return false; }
    weights = read;
    return true;
}

void Evaluator::set_nnue_model(std::shared_ptr<const NnueModel> model) {
    nnue_model_ = std::move(model);
    id_ = next_evaluator_id();
}

bool Evaluator::set_weights(const EvaluationWeights& weights, std::string* error) {
    if (!validate_evaluation_weights(weights, error)) return false;
    weights_ = weights;
    id_ = next_evaluator_id();
    return true;
}

bool Evaluator::load_weights(const std::filesystem::path& path, std::string& error) {
    EvaluationWeights weights{};
    if (!read_evaluation_weights(path, weights, error)) return false;
    return set_weights(weights, &error);
}

void Evaluator::reset_weights() { set_weights(kDefaultEvaluationWeights); }

int Evaluator::evaluate_handcrafted(const Position& position) const {
    return evaluate_handcrafted_position(position, weights_, default_weights());
}

int Evaluator::evaluate(const Position& position) const {
    if (nnue_model_) {
        NnueAccumulator accumulator;
        nnue_model_->refresh(position, accumulator);
        return nnue_model_->evaluate(position, accumulator);
    }
    return evaluate_handcrafted(position);
}

}  // namespace shogi

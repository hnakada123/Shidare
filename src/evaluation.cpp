#include "evaluation.h"
#include "evaluation_tables.h"
#include "nnue.h"
#include "path_text.h"
#include "position.h"
#include "safe_file_io.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace shogi {

namespace {

constexpr int kTempoBonus = 12;
constexpr std::array<int, 8> kHandProgressWeight = {0, 2, 3, 3, 4, 4, 6, 7};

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

struct MajorEntry {
    Color color = Color::Black;
    PieceType type = PieceType::Empty;
    Bitboard valid_attacks{};
};

constexpr int orientation(Color color) {
    return color == Color::Black ? 1 : -1;
}

constexpr int forward_progress(Color color, int row) {
    return color == Color::Black ? 8 - row : row;
}

inline int piece_progress_delta(PieceType type, Color color, int row) {
    const PieceType base = unpromote(type);
    const int advance = forward_progress(color, row);
    const int initial = base == PieceType::Pawn ? 2 :
                        (base == PieceType::Bishop || base == PieceType::Rook ? 1 : 0);
    const int weight = base == PieceType::King ? 4 :
                       (base == PieceType::Bishop || base == PieceType::Rook ? 3 : 1);
    const int adv = advance > initial ? (advance - initial) : 0;
    return adv * weight + (is_promoted(type) ? 6 : 0);
}

constexpr int piece_pst_group(int pt) {
    switch (static_cast<PieceType>(pt)) {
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

struct PrecomputedEvalTables {
    std::array<std::array<std::array<int, kSquareCount>, 15>, 2> pst_mg{};
    std::array<std::array<std::array<int, kSquareCount>, 15>, 2> pst_eg{};
    std::array<int, 15> def_kp_group{-1, 0, 1, 1, 2, 3, 5, 5, -1, 4, 4, 4, 4, 5, 5};
    std::array<int, 15> atk_kp_group{-1, 0, 1, 1, 2, 3, 5, 5, -1, 4, 4, 4, 4, 6, 7};
    std::array<int, 15> guard_weight{3, 4, 3, 3, 12, 14, 3, 3, 3, 10, 10, 10, 10, 3, 3};

    constexpr PrecomputedEvalTables() {
        for (int pt = 1; pt <= 14; ++pt) {
            const int pg = piece_pst_group(pt);
            if (pg < 0) continue;
            for (int side = 0; side < 2; ++side) {
                for (int sq = 0; sq < kSquareCount; ++sq) {
                    const int row = sq / 9;
                    const int col = sq % 9;
                    const int r_ori = side == 0 ? row : 8 - row;
                    const int c_sym = col < (8 - col) ? col : (8 - col);
                    const int sym_sq = r_ori * 5 + c_sym;
                    pst_mg[side][pt][sq] = eval_tables::kPstMg[pg][sym_sq];
                    pst_eg[side][pt][sq] = eval_tables::kPstEg[pg][sym_sq];
                }
            }
        }
    }
};

constexpr PrecomputedEvalTables kEvalLut{};

constexpr int kp_offset(int dr, int dc) {
    if (dr < -2 || dr > 2 || dc > 2) return -1;
    const int idx = (dr + 2) * 3 + dc;
    if (idx == 6) return -1;
    return idx < 6 ? idx : idx - 1;
}

inline int pick_stm_pair(const eval_tables::StmPair& p, bool is_stm) {
    return is_stm ? p.stm : p.opp;
}

void record_piece_attacks(AttackMaps& attacks, int side, PieceType type, Bitboard piece_attacks) {
    attacks.multiple[side] |= attacks.all[side] & piece_attacks;
    attacks.all[side] |= piece_attacks;
    switch (type) {
        case PieceType::Pawn:
            attacks.pawn[side] |= piece_attacks;
            break;
        case PieceType::Lance:
        case PieceType::Knight:
            attacks.ln[side] |= piece_attacks;
            attacks.minor[side] |= piece_attacks;
            break;
        case PieceType::Silver:
        case PieceType::Gold:
        case PieceType::ProPawn:
        case PieceType::ProLance:
        case PieceType::ProKnight:
        case PieceType::ProSilver:
            attacks.minor[side] |= piece_attacks;
            break;
        case PieceType::Bishop:
        case PieceType::Rook:
            attacks.major[side] |= piece_attacks;
            break;
        case PieceType::Horse:
        case PieceType::Dragon:
            attacks.promo_major[side] |= piece_attacks;
            break;
        default:
            break;
    }
}

struct BoardPassResult {
    AttackMaps attacks;
    std::array<MajorEntry, 8> majors{};
    int major_count = 0;
    std::array<int, 2> rook_cnt{{0, 0}};
    std::array<int, 2> bishop_cnt{{0, 0}};
    int raw_progress = 0;
    int pst_mg = 0;
    int pst_eg = 0;
    int kp_score = 0;
};

BoardPassResult evaluate_pieces_and_mobility(const Position& position,
                                             const int king_sq[2],
                                             EvaluationFeatures& features) {
    using namespace eval_tables;
    BoardPassResult out;
    const Bitboard occupied_all = position.occupied();
    const Bitboard color_occ[2] = {position.color_bb(Color::Black), position.color_bb(Color::White)};
    const int king_r[2] = {king_sq[0] >= 0 ? square_row(king_sq[0]) : -1,
                           king_sq[1] >= 0 ? square_row(king_sq[1]) : -1};
    const int king_c[2] = {king_sq[0] >= 0 ? square_col(king_sq[0]) : -1,
                           king_sq[1] >= 0 ? square_col(king_sq[1]) : -1};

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
        const int sign = side == 0 ? 1 : -1;

        const Bitboard piece_attacks = position.attacks_from(square, type, color, occupied_all);
        record_piece_attacks(out.attacks, side, type, piece_attacks);

        out.raw_progress += piece_progress_delta(type, color, row);
        features[Material] += sign * kMaterial[pt];
        out.pst_mg += sign * kEvalLut.pst_mg[side][pt][square];
        out.pst_eg += sign * kEvalLut.pst_eg[side][pt][square];
        if (type == PieceType::King) continue;

        const Bitboard own_occ = color_occ[side];
        const Bitboard valid_att = piece_attacks & ~own_occ;
        switch (type) {
            case PieceType::Lance:
                features[Mobility] += sign * valid_att.count() * kMobility.lance;
                break;
            case PieceType::Knight:
                features[Mobility] += sign * valid_att.count() * kMobility.knight;
                break;
            case PieceType::Silver:
                features[Mobility] += sign * valid_att.count() * kMobility.silver;
                break;
            case PieceType::Bishop:
                features[Mobility] += sign * valid_att.count() * kMobility.bishop;
                ++out.bishop_cnt[side];
                if (out.major_count < 8) out.majors[out.major_count++] = {color, type, valid_att};
                break;
            case PieceType::Rook:
                ++out.rook_cnt[side];
                if (out.major_count < 8) out.majors[out.major_count++] = {color, type, valid_att};
                break;
            case PieceType::Horse: {
                const int st = (position.step_attacks_from(square, PieceType::Horse, color) & ~own_occ).count();
                const int tot = valid_att.count();
                features[Mobility] += sign * ((tot - st) * kMobility.horse_slide + st * kMobility.horse_step);
                ++out.bishop_cnt[side];
                break;
            }
            case PieceType::Dragon: {
                const int st = (position.step_attacks_from(square, PieceType::Dragon, color) & ~own_occ).count();
                features[Mobility] += sign * st * kMobility.dragon_step;
                ++out.rook_cnt[side];
                break;
            }
            default:
                break;
        }

        if (is_in_promotion_zone(color, row)) {
            features[Camp] += sign * kCampBonus[pt];
        }

        if ((type == PieceType::Rook || type == PieceType::Dragon) && !position.has_pawn_on_file(color, col)) {
            const Score file_bonus = !position.has_pawn_on_file(opposite(color), col)
                                         ? kStructure.open_rook_file
                                         : kStructure.semi_open_rook_file;
            out.pst_mg += sign * file_bonus.mg;
            out.pst_eg += sign * file_bonus.eg;
        }

        // 5x5 Own-King Defense KP & Enemy-King Attack KP
        if (king_sq[side] >= 0) {
            const int dr = (row - king_r[side]) * orientation(color);
            const int dc = std::abs(col - king_c[side]);
            const int kpo = kp_offset(dr, dc);
            const int dg = kEvalLut.def_kp_group[pt];
            if (kpo >= 0 && dg >= 0) out.kp_score += sign * kDefKp[dg][kpo];
        }
        const int enemy = 1 - side;
        if (king_sq[enemy] >= 0) {
            const int dr = (row - king_r[enemy]) * orientation(opposite(color));
            const int dc = std::abs(col - king_c[enemy]);
            const int kpo = kp_offset(dr, dc);
            const int ag = kEvalLut.atk_kp_group[pt];
            if (kpo >= 0 && ag >= 0) out.kp_score += sign * kAtkKp[ag][kpo];
        }
    }
    return out;
}

void evaluate_hand_and_structure(const Position& position, BoardPassResult& pass,
                                 EvaluationFeatures& features, int& hand_mg, int& hand_eg) {
    using namespace eval_tables;
    for (int index = 1; index <= static_cast<int>(PieceType::Rook); ++index) {
        const PieceType piece = static_cast<PieceType>(index);
        const int b_count = position.hand_count(Color::Black, piece);
        const int w_count = position.hand_count(Color::White, piece);
        pass.raw_progress += (b_count + w_count) * kHandProgressWeight[index];
        const int diff = b_count - w_count;
        if (diff != 0) {
            features[Material] += diff * kMaterial[index];
            hand_mg += diff * kHand.piece[index - 1].mg;
            hand_eg += diff * kHand.piece[index - 1].eg;
        }
    }
    const int first_pawn_diff = (position.hand_count(Color::Black, PieceType::Pawn) > 0 ? 1 : 0) -
                                (position.hand_count(Color::White, PieceType::Pawn) > 0 ? 1 : 0);
    if (first_pawn_diff != 0) {
        hand_mg += first_pawn_diff * kHand.first_pawn.mg;
        hand_eg += first_pawn_diff * kHand.first_pawn.eg;
    }

    for (int side = 0; side < 2; ++side) {
        const int sign = side == 0 ? 1 : -1;
        const Color color = static_cast<Color>(side);
        if (pass.rook_cnt[side] + position.hand_count(color, PieceType::Rook) >= 2) {
            pass.pst_mg += sign * kStructure.rook_pair.mg;
            pass.pst_eg += sign * kStructure.rook_pair.eg;
        }
        if (pass.bishop_cnt[side] + position.hand_count(color, PieceType::Bishop) >= 2) {
            pass.pst_mg += sign * kStructure.bishop_pair.mg;
            pass.pst_eg += sign * kStructure.bishop_pair.eg;
        }
    }

    const int def_pawns =
        (position.piece_bb(Color::Black, PieceType::Pawn) & pass.attacks.all[0]).count() -
        (position.piece_bb(Color::White, PieceType::Pawn) & pass.attacks.all[1]).count();
    pass.pst_mg += def_pawns * kStructure.defended_pawn.mg;
    pass.pst_eg += def_pawns * kStructure.defended_pawn.eg;
}

void evaluate_major_confinement(const BoardPassResult& pass, EvaluationFeatures& features) {
    using namespace eval_tables;
    for (int i = 0; i < pass.major_count; ++i) {
        const auto& m = pass.majors[i];
        const int sign = m.color == Color::Black ? 1 : -1;
        const int them = static_cast<int>(opposite(m.color));
        const Bitboard safe = m.valid_attacks & ~pass.attacks.all[them];
        if (m.type == PieceType::Rook) {
            features[Mobility] += sign * safe.count() * kMobility.safe_rook;
            if (safe.none()) features[RookConfinement] -= sign * kConfinement.rook_zero_safe;
            else if (!safe.more_than_one()) features[RookConfinement] -= sign * kConfinement.rook_one_safe;
        } else if (m.type == PieceType::Bishop) {
            if (safe.none()) features[RookConfinement] -= sign * kConfinement.bishop_zero_safe;
            else if (!safe.more_than_one()) features[RookConfinement] -= sign * kConfinement.bishop_one_safe;
        }
    }
}

void evaluate_threats(const Position& position, const AttackMaps& attacks, EvaluationFeatures& features) {
    using namespace eval_tables;
    const Color stm = position.side_to_move();
    const Bitboard color_occ[2] = {position.color_bb(Color::Black), position.color_bb(Color::White)};

    for (int side = 0; side < 2; ++side) {
        const Color color = static_cast<Color>(side);
        const int them = 1 - side;
        const int sign = side == 0 ? 1 : -1;
        const bool is_stm = (stm == color);
        const Bitboard own_no_king = color_occ[side] & ~position.piece_bb(color, PieceType::King);
        const Bitboard own_pawns = position.piece_bb(color, PieceType::Pawn);
        const Bitboard attacked = own_no_king & attacks.all[them];
        if (attacked.none()) continue;

        const Bitboard undefended = attacked & ~attacks.all[side];
        if (undefended.any()) {
            const int u_pawns = (undefended & own_pawns).count();
            if (u_pawns) {
                features[Hanging] -= sign * u_pawns * pick_stm_pair(kHanging.undefended_pawn, is_stm);
            }
            const int pct = pick_stm_pair(kHanging.undefended_pct, is_stm);
            Bitboard u_np = undefended & ~own_pawns;
            while (u_np.any()) {
                const int sq = u_np.pop_lsb();
                const int pt = static_cast<int>(piece_type(position.piece_at(sq)));
                // kMaterial を使い、HCE 内の駒価値基準を完全に統一する。
                features[Hanging] -= sign * (kMaterial[pt] * pct) / 100;
            }
        }

        const Bitboard defended = attacked & attacks.all[side];
        if (defended.any()) {
            const Bitboard by_pawn = defended & ~own_pawns & attacks.pawn[them];
            if (by_pawn.any()) {
                features[Hanging] -= sign * by_pawn.count() * pick_stm_pair(kHanging.defended_by_pawn, is_stm);
            }

            const Bitboard remaining = defended & ~by_pawn;
            const Bitboard majors_bb = position.piece_bb(color, PieceType::Bishop) |
                                       position.piece_bb(color, PieceType::Rook) |
                                       position.piece_bb(color, PieceType::Horse) |
                                       position.piece_bb(color, PieceType::Dragon);
            const Bitboard maj_by_min = remaining & majors_bb & attacks.minor[them];
            if (maj_by_min.any()) {
                features[Hanging] -= sign * maj_by_min.count() * pick_stm_pair(kHanging.major_by_minor, is_stm);
            }

            const Bitboard gs_bb = position.piece_bb(color, PieceType::Silver) |
                                   position.piece_bb(color, PieceType::Gold) |
                                   position.piece_bb(color, PieceType::ProPawn) |
                                   position.piece_bb(color, PieceType::ProLance) |
                                   position.piece_bb(color, PieceType::ProKnight) |
                                   position.piece_bb(color, PieceType::ProSilver);
            const Bitboard gs_by_ln = remaining & ~maj_by_min & gs_bb & attacks.ln[them];
            if (gs_by_ln.any()) {
                features[Hanging] -= sign * gs_by_ln.count() * pick_stm_pair(kHanging.gs_by_lance_knight, is_stm);
            }
        }
    }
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

int king_safety_score(const Position& position, Color color, int progress,
                      const AttackMaps& attacks, bool in_check) {
    const int king_square = position.find_king(color);
    if (king_square == -1) return 0;

    const auto& kt = eval_tables::kKingTactical;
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
        defenders += kEvalLut.guard_weight[static_cast<int>(piece_type(position.piece_at(square)))];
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

    int score = (defenders * kt.defender_weight_per_10) / 10 +
                g1 * kt.guard_dist1 + g2 * kt.guard_dist2 + gconn * kt.guard_connected;
    int tapered_mg = single_att * kt.ring_single_attack.mg + mult_ring * kt.ring_multi_attack.mg;
    int tapered_eg = single_att * kt.ring_single_attack.eg + mult_ring * kt.ring_multi_attack.eg;

    score += (ring & attacks.minor[them]).count() * kt.ring_minor_attack;
    score += (ring & attacks.major[them]).count() * kt.ring_major_attack;
    score += (ring & attacks.promo_major[them]).count() * kt.ring_promo_major_attack;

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
        score += safe * kt.safe_escape;
        if (safe == 0) score += kt.no_escape;
    }

    const int pressure = drop_pressure(position, color, king_square, attacks);
    tapered_mg += (pressure * kt.drop_pressure_per_10.mg) / 10;
    tapered_eg += (pressure * kt.drop_pressure_per_10.eg) / 10;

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
    score += front_empty * kt.front_empty + front_enemy * kt.front_enemy + front_attacked * kt.front_attacked;

    if (!position.has_pawn_on_file(color, col)) score += kt.king_open_file;
    int adj_open = 0;
    if (col > 0 && !position.has_pawn_on_file(color, col - 1)) ++adj_open;
    if (col < 8 && !position.has_pawn_on_file(color, col + 1)) ++adj_open;
    score += adj_open * kt.adjacent_open_file;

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
            tapered_mg += (inter * kt.hand_attack_interaction_per_10.mg) / 10;
            tapered_eg += (inter * kt.hand_attack_interaction_per_10.eg) / 10;
        }
    }

    score += (tapered_mg * w_mg + tapered_eg * w_eg) / 256;
    return score;
}

std::uint64_t hash_hce_weights(const EvaluationWeights& weights) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (double w : weights) {
        const double norm = (w == 0.0) ? 0.0 : w;  // -0.0 と +0.0 を同一ハッシュにする
        std::uint64_t bits = 0;
        std::memcpy(&bits, &norm, sizeof(bits));
        h ^= bits;
        h *= 0x100000001b3ULL;
    }
    // 上位 2 ビットをカスタム HCE ドメインタグ (10) に固定し、既定 HCE (0) や NNUE (01) と衝突させない。
    return (h & ((1ULL << 62) - 1ULL)) | (2ULL << 62);
}

}  // namespace

int evaluation_progress(const Position& position) {
    int progress = 0;
    auto occupied = position.occupied();
    while (occupied.any()) {
        const int square = occupied.pop_lsb();
        const int piece = position.piece_at(square);
        progress += piece_progress_delta(piece_type(piece), piece_color(piece), square_row(square));
    }
    for (int kind = 1; kind <= 7; ++kind) {
        const auto type = static_cast<PieceType>(kind);
        const int count = position.hand_count(Color::Black, type) + position.hand_count(Color::White, type);
        progress += count * kHandProgressWeight[kind];
    }
    return std::min(256, progress * 2);
}

EvaluationFeatures extract_evaluation_features(const Position& position) {
    EvaluationFeatures features{};
    const int king_sq[2] = {position.find_king(Color::Black), position.find_king(Color::White)};

    BoardPassResult pass = evaluate_pieces_and_mobility(position, king_sq, features);

    int hand_mg = 0, hand_eg = 0;
    evaluate_hand_and_structure(position, pass, features, hand_mg, hand_eg);

    const int progress = std::min(256, pass.raw_progress * 2);
    const int w_mg = 256 - progress;
    const int w_eg = progress;
    features[PieceSquare] = (pass.pst_mg * w_mg + pass.pst_eg * w_eg) / 256;
    features[HandBonus] = (hand_mg * w_mg + hand_eg * w_eg) / 256;

    evaluate_major_confinement(pass, features);
    evaluate_threats(position, pass.attacks, features);

    const bool black_in_check = king_sq[0] >= 0 && pass.attacks.all[1].test(king_sq[0]);
    const bool white_in_check = king_sq[1] >= 0 && pass.attacks.all[0].test(king_sq[1]);
    features[KingSafety] = pass.kp_score +
                           king_safety_score(position, Color::Black, progress, pass.attacks, black_in_check) -
                           king_safety_score(position, Color::White, progress, pass.attacks, white_in_check);
    features[Check] = ((white_in_check ? 1 : 0) - (black_in_check ? 1 : 0)) * eval_tables::kCheckBonus;
    features[Tempo] = position.side_to_move() == Color::Black ? kTempoBonus : -kTempoBonus;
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
    constexpr std::uint64_t kMaxWeightsFileBytes = 64ULL * 1024ULL;
    BoundedRegularFile file;
    SafeReadError open_err = SafeReadError::None;
    if (!file.open(path, kMaxWeightsFileBytes, /*reject_symlink=*/true, &open_err)) {
        if (open_err == SafeReadError::NotRegularFile) {
            error = "Evaluation weights path is not a regular file: " + path_to_text(path);
        } else if (open_err == SafeReadError::TooLarge) {
            error = "Evaluation weights file is too large: " + path_to_text(path);
        } else {
            error = "Cannot open evaluation weights: " + path_to_text(path);
        }
        return false;
    }
    std::string content;
    SafeReadError read_err = SafeReadError::None;
    if (!file.read_all(content, &read_err)) {
        error = (read_err == SafeReadError::TooLarge)
            ? ("Evaluation weights file is too large: " + path_to_text(path))
            : ("Cannot open evaluation weights: " + path_to_text(path));
        return false;
    }

    std::istringstream input(content);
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

void Evaluator::recompute_id() {
    if (nnue_model_) {
        id_ = nnue_model_->identity_hash();
    } else if (weights_ == kDefaultEvaluationWeights) {
        id_ = 0;
    } else {
        id_ = hash_hce_weights(weights_);
    }
}

void Evaluator::set_nnue_model(std::shared_ptr<const NnueModel> model) {
    nnue_model_ = std::move(model);
    recompute_id();
}

bool Evaluator::set_weights(const EvaluationWeights& weights, std::string* error) {
    if (!validate_evaluation_weights(weights, error)) return false;
    weights_ = weights;
    recompute_id();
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
        return nnue_model_->evaluate_single(position);
    }
    return evaluate_handcrafted(position);
}

}  // namespace shogi

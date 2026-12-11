#include "search_see.h"

#include <algorithm>
#include <array>

#include "attacks.h"
#include "position.h"

namespace shogi {

namespace {

constexpr int capture_value(PieceType type) {
    return piece_value(type) + piece_value(unpromote(type));
}

// 駒種ごとの capture_value はすべて互いに異なるため、この厳密な昇順で最小価値攻撃駒を選べる。
constexpr std::array<PieceType, 14> kSeePieceOrder = {
    PieceType::Pawn,      // 200
    PieceType::Lance,     // 600
    PieceType::Knight,    // 640
    PieceType::ProPawn,   // 650
    PieceType::ProLance,  // 850
    PieceType::ProKnight, // 870
    PieceType::Silver,    // 900
    PieceType::ProSilver, // 1000
    PieceType::Gold,      // 1100
    PieceType::Bishop,    // 1600
    PieceType::Horse,     // 1750
    PieceType::Rook,      // 2000
    PieceType::Dragon,    // 2150
    PieceType::King,      // kInfinity
};

// 歩成りの最大成り価値上昇（550 - 100 = 450）。see_ge の厳密早期確定に用いる。
constexpr int kMaxPromotionGain = piece_value(PieceType::ProPawn) - piece_value(PieceType::Pawn);

struct SelectedAttacker {
    int from = -1;
    PieceType base_type = PieceType::Empty;
    PieceType landing_type = PieceType::Empty;
};

// side の攻撃駒集合から、王手放置・玉の自殺手を除いた最小価値（同価値なら最小 from 升）の駒を選ぶ。
SelectedAttacker pick_least_valuable_attacker(const Position& position,
                                              int target,
                                              Color side,
                                              const Bitboard& side_attackers,
                                              const Bitboard& occupied,
                                              const Bitboard& remaining) {
    const Color enemy = opposite(side);
    const int own_king = position.find_king(side);

    for (const PieceType type : kSeePieceOrder) {
        Bitboard bb = side_attackers & position.piece_bb(side, type);
        if (bb.none()) continue;

        int best_from = -1;
        while (bb.any()) {
            const int from = bb.pop_lsb();
            if (best_from >= 0 && from >= best_from) continue;

            Bitboard next_occupied = occupied;
            next_occupied.reset(from);
            const int king = (type == PieceType::King) ? target : own_king;
            if (king >= 0 &&
                (position.attackers_to(king, enemy, next_occupied) & remaining).any()) {
                continue;
            }
            best_from = from;
        }
        if (best_from >= 0) {
            const bool promo = can_promote(type) &&
                               (is_in_promotion_zone(side, square_row(best_from)) ||
                                is_in_promotion_zone(side, square_row(target)));
            return SelectedAttacker{best_from, type, promo ? promote(type) : type};
        }
    }
    return SelectedAttacker{};
}

int compute_see(const Position& position,
                int from,
                int to,
                bool is_drop,
                PieceType landing_type,
                int initial_gain) {
    Bitboard occupied = position.occupied();
    Bitboard remaining = occupied;
    remaining.reset(to);
    occupied.set(to);
    if (!is_drop) {
        remaining.reset(from);
        occupied.reset(from);
    }

    const Bitboard slid_rooks =
        position.piece_bb(Color::Black, PieceType::Rook) |
        position.piece_bb(Color::Black, PieceType::Dragon) |
        position.piece_bb(Color::White, PieceType::Rook) |
        position.piece_bb(Color::White, PieceType::Dragon);
    const Bitboard slid_bishops =
        position.piece_bb(Color::Black, PieceType::Bishop) |
        position.piece_bb(Color::Black, PieceType::Horse) |
        position.piece_bb(Color::White, PieceType::Bishop) |
        position.piece_bb(Color::White, PieceType::Horse);
    const Bitboard slid_lances_b = position.piece_bb(Color::Black, PieceType::Lance);
    const Bitboard slid_lances_w = position.piece_bb(Color::White, PieceType::Lance);

    const Bitboard& rook_ray_mask = attacks::rook_line(to);
    const Bitboard& bishop_ray_mask = attacks::bishop_line(to);
    const int to_col = square_col(to);

    Bitboard all_attackers =
        (position.attackers_to(to, Color::Black, occupied) |
         position.attackers_to(to, Color::White, occupied)) &
        remaining;

    std::array<int, 64> gains{};
    gains[0] = initial_gain;

    Color side = opposite(position.side_to_move());
    PieceType occupant_type = landing_type;
    int depth = 0;

    while (occupant_type != PieceType::King && depth + 1 < static_cast<int>(gains.size())) {
        const Bitboard side_att = all_attackers & position.color_bb(side);
        if (side_att.none()) break;

        const SelectedAttacker attacker =
            pick_least_valuable_attacker(position, to, side, side_att, occupied, remaining);
        if (attacker.from < 0) break;

        ++depth;
        gains[static_cast<std::size_t>(depth)] =
            capture_value(occupant_type) +
            piece_value(attacker.landing_type) - piece_value(attacker.base_type) -
            gains[static_cast<std::size_t>(depth - 1)];

        occupied.reset(attacker.from);
        remaining.reset(attacker.from);
        all_attackers.reset(attacker.from);

        // 取り返した駒の背後から現れる X-ray 飛び駒だけを差分追加する。
        if (rook_ray_mask.test(attacker.from)) {
            if (slid_rooks.any()) {
                all_attackers |= (attacks::rook_attacks(to, occupied) & slid_rooks) & remaining;
            }
            if (square_col(attacker.from) == to_col) {
                if (slid_lances_b.any()) {
                    all_attackers |=
                        (attacks::lance_attacks(to, Color::White, occupied) & slid_lances_b) &
                        remaining;
                }
                if (slid_lances_w.any()) {
                    all_attackers |=
                        (attacks::lance_attacks(to, Color::Black, occupied) & slid_lances_w) &
                        remaining;
                }
            }
        } else if (bishop_ray_mask.test(attacker.from)) {
            if (slid_bishops.any()) {
                all_attackers |=
                    (attacks::bishop_attacks(to, occupied) & slid_bishops) & remaining;
            }
        }

        occupant_type = attacker.landing_type;
        side = opposite(side);
    }

    while (depth > 0) {
        gains[static_cast<std::size_t>(depth - 1)] =
            -std::max(-gains[static_cast<std::size_t>(depth - 1)],
                      gains[static_cast<std::size_t>(depth)]);
        --depth;
    }
    return gains[0];
}

}  // namespace

int static_exchange_eval(const Position& position, CompactMove move) {
    if (!move.is_valid()) return 0;
    const int to = move.to();
    const bool is_drop = move.is_drop();
    const int from = move.from();
    const PieceType moving_type = is_drop ? move.piece() : piece_type(position.piece_at(from));
    if (moving_type == PieceType::Empty) return 0;
    const PieceType landing_type = move.is_promote() ? promote(moving_type) : moving_type;
    const int captured = position.piece_at(to);
    const int initial_gain = (captured == 0 ? 0 : capture_value(piece_type(captured))) +
                             piece_value(landing_type) - piece_value(moving_type);
    return compute_see(position, from, to, is_drop, landing_type, initial_gain);
}

int static_exchange_eval(const Position& position, const Move& move) {
    if (!move.is_valid()) return 0;
    return static_exchange_eval(position, CompactMove::from_move(move));
}

bool see_ge(const Position& position, CompactMove move, int threshold) {
    if (!move.is_valid()) return 0 >= threshold;
    const int to = move.to();
    const bool is_drop = move.is_drop();
    const int from = move.from();
    const PieceType moving_type = is_drop ? move.piece() : piece_type(position.piece_at(from));
    if (moving_type == PieceType::Empty) return 0 >= threshold;
    const PieceType landing_type = move.is_promote() ? promote(moving_type) : moving_type;
    const int captured = position.piece_at(to);
    const int initial_gain = (captured == 0 ? 0 : capture_value(piece_type(captured))) +
                             piece_value(landing_type) - piece_value(moving_type);

    // 相手が取り返さなくても閾値に届かないなら即座に false。
    if (initial_gain < threshold) return false;
    // 玉で取った、または相手が最大成り付きで取り返しても閾値以上なら即座に true。
    if (landing_type == PieceType::King ||
        initial_gain - capture_value(landing_type) - kMaxPromotionGain >= threshold) {
        return true;
    }
    return compute_see(position, from, to, is_drop, landing_type, initial_gain) >=
           threshold;
}

bool see_ge(const Position& position, const Move& move, int threshold) {
    if (!move.is_valid()) return 0 >= threshold;
    return see_ge(position, CompactMove::from_move(move), threshold);
}

}  // namespace shogi

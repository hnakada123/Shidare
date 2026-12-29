#include "rules.h"

#include <algorithm>

#include "attacks.h"
#include "movegen.h"
#include "position.h"

namespace shogi::rules {

namespace {

constexpr int kBlackTrySquare = 4;
constexpr int kWhiteTrySquare = 8 * kBoardSize + 4;

int hand_points(Hand hand) {
    return hand.count_index(static_cast<int>(PieceType::Pawn)) +
           hand.count_index(static_cast<int>(PieceType::Lance)) +
           hand.count_index(static_cast<int>(PieceType::Knight)) +
           hand.count_index(static_cast<int>(PieceType::Silver)) +
           hand.count_index(static_cast<int>(PieceType::Gold)) +
           (hand.count_index(static_cast<int>(PieceType::Bishop)) +
            hand.count_index(static_cast<int>(PieceType::Rook))) *
               5;
}

Bitboard major_pieces_bb(const Position& position, Color color) {
    return position.piece_bb(color, PieceType::Bishop) |
           position.piece_bb(color, PieceType::Horse) |
           position.piece_bb(color, PieceType::Rook) |
           position.piece_bb(color, PieceType::Dragon);
}

}  // namespace

bool is_try_rule_win(const Position& position, Color color) {
    const int king_square = position.find_king(color);
    if (king_square == -1) return false;
    return king_square == (color == Color::Black ? kBlackTrySquare : kWhiteTrySquare);
}

int handicap_entering_king_bonus(const Position& position, Color color) {
    if (color != Color::White) return 0;
    const EnteringKingRule rule = position.rules().entering_king_rule;
    if (rule != EnteringKingRule::CSARule24H && rule != EnteringKingRule::CSARule27H) {
        return 0;
    }

    int bonus = 0;
    for (int index = 1; index < kHandPieceKinds; ++index) {
        const PieceType base = static_cast<PieceType>(index);
        int total = position.piece_bb(Color::Black, base).count() +
                    position.piece_bb(Color::White, base).count() +
                    position.hand_count(Color::Black, base) +
                    position.hand_count(Color::White, base);
        if (can_promote(base)) {
            const PieceType prom = promote(base);
            total += position.piece_bb(Color::Black, prom).count() +
                     position.piece_bb(Color::White, prom).count();
        }
        const int missing = std::max(0, kTotalPieceCounts[static_cast<std::size_t>(index)] - total);
        bonus += missing * impasse_point_value(base);
    }
    return bonus;
}

int declaration_threshold(const PositionRules& rules, Color color) {
    switch (rules.entering_king_rule) {
        case EnteringKingRule::CSARule24:
        case EnteringKingRule::CSARule24H:
            return 31;
        case EnteringKingRule::CSARule27:
        case EnteringKingRule::CSARule27H:
            return color == Color::Black ? 28 : 27;
        case EnteringKingRule::NoEnteringKing:
        case EnteringKingRule::TryRule:
        default:
            return kInfinity;
    }
}

int impasse_threshold(const PositionRules& rules, Color color) {
    switch (rules.entering_king_rule) {
        case EnteringKingRule::CSARule24:
        case EnteringKingRule::CSARule24H:
            return 24;
        case EnteringKingRule::CSARule27:
        case EnteringKingRule::CSARule27H:
            return color == Color::Black ? 28 : 27;
        case EnteringKingRule::NoEnteringKing:
        case EnteringKingRule::TryRule:
        default:
            return kInfinity;
    }
}

bool is_impasse_position(const Position& position) {
    const int black_king = position.find_king(Color::Black);
    const int white_king = position.find_king(Color::White);
    if (black_king == -1 || white_king == -1) return false;
    if (!is_in_promotion_zone(Color::Black, square_row(black_king)) ||
        !is_in_promotion_zone(Color::White, square_row(white_king))) {
        return false;
    }
    return !position.is_in_check(Color::Black) && !position.is_in_check(Color::White);
}

int impasse_points(const Position& position, Color color) {
    const Bitboard non_king = position.color_bb(color) & ~position.piece_bb(color, PieceType::King);
    const Bitboard majors = major_pieces_bb(position, color);
    return non_king.count() + majors.count() * 4 + hand_points(position.hand(color));
}

int declaration_points(const Position& position, Color color) {
    const Bitboard& zone = attacks::promo_zone(color);
    const Bitboard in_camp =
        position.color_bb(color) & ~position.piece_bb(color, PieceType::King) & zone;
    const Bitboard majors_in_camp = major_pieces_bb(position, color) & zone;
    return in_camp.count() + majors_in_camp.count() * 4 + hand_points(position.hand(color));
}

int pieces_in_opponent_camp(const Position& position, Color color) {
    const Bitboard in_camp = position.color_bb(color) &
                             ~position.piece_bb(color, PieceType::King) &
                             attacks::promo_zone(color);
    return in_camp.count();
}

bool opponent_has_mate_in_one(const Position& position, Color defender) {
    Position attacker_position = position;
    if (attacker_position.side_to_move() != opposite(defender)) {
        attacker_position.set_side_to_move(opposite(defender));
    }

    MoveList checks;
    movegen::generate_moves<GenType::Checks>(attacker_position, checks);
    for (const CompactMove move : checks) {
        StateInfo next_st;
        attacker_position.do_move(move, next_st);
        const bool mated = !attacker_position.has_legal_move();
        attacker_position.undo_move(move);
        if (mated) return true;
    }
    return false;
}

bool can_declare_win(const Position& position) {
    const EnteringKingRule rule = position.rules().entering_king_rule;
    if (rule == EnteringKingRule::NoEnteringKing || rule == EnteringKingRule::TryRule) {
        return false;
    }
    const Color color = position.side_to_move();
    const int king_square = position.find_king(color);
    if (king_square == -1 || !is_in_promotion_zone(color, square_row(king_square))) {
        return false;
    }
    if (position.is_in_check(color)) return false;
    if (pieces_in_opponent_camp(position, color) < 10) return false;
    if (declaration_points(position, color) + handicap_entering_king_bonus(position, color) <
        declaration_threshold(position.rules(), color)) {
        return false;
    }
    return !opponent_has_mate_in_one(position, color);
}

TerminalStatus rule_terminal_status(const Position& position, bool cached_check) {
    const PositionRules& r = position.rules();
    const Color stm = position.side_to_move();
    if (r.entering_king_rule == EnteringKingRule::TryRule) {
        if (is_try_rule_win(position, Color::Black)) {
            return TerminalStatus{
                stm == Color::Black ? TerminalOutcome::Win : TerminalOutcome::Loss,
                TerminalReason::TryRule,
            };
        }
        if (is_try_rule_win(position, Color::White)) {
            return TerminalStatus{
                stm == Color::White ? TerminalOutcome::Win : TerminalOutcome::Loss,
                TerminalReason::TryRule,
            };
        }
    }
    if (r.max_moves_to_draw > 0 && position.ply_count() >= r.max_moves_to_draw &&
        !(cached_check ? position.side_to_move_in_check() : position.is_in_check(stm))) {
        return TerminalStatus{TerminalOutcome::Draw, TerminalReason::MoveLimit};
    }
    if (r.entering_king_rule != EnteringKingRule::NoEnteringKing &&
        r.entering_king_rule != EnteringKingRule::TryRule) {
        if (can_declare_win(position)) {
            return TerminalStatus{TerminalOutcome::Win, TerminalReason::DeclarationWin};
        }
        if (r.impasse_ends_game && is_impasse_position(position)) {
            const Color opp = opposite(stm);
            const int own_points =
                impasse_points(position, stm) + handicap_entering_king_bonus(position, stm);
            const int opponent_points =
                impasse_points(position, opp) + handicap_entering_king_bonus(position, opp);
            const int own_threshold = impasse_threshold(r, stm);
            const int opponent_threshold = impasse_threshold(r, opp);
            if (own_points >= own_threshold && opponent_points >= opponent_threshold) {
                return TerminalStatus{TerminalOutcome::Draw, TerminalReason::Impasse};
            }
            if (own_points < own_threshold && opponent_points >= opponent_threshold) {
                return TerminalStatus{TerminalOutcome::Loss, TerminalReason::Impasse};
            }
            if (own_points >= own_threshold && opponent_points < opponent_threshold) {
                return TerminalStatus{TerminalOutcome::Win, TerminalReason::Impasse};
            }
        }
    }
    return TerminalStatus{};
}

}  // namespace shogi::rules

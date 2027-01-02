#include "movegen.h"

#include <array>

#include "attacks.h"
#include "position.h"

namespace shogi::movegen {

namespace {

// 玉以外の駒種の生成順（全 GenType で同一順序を保ち、Tactical/Quiets/Checks が All の部分列となる）。
constexpr std::array<PieceType, 13> kPieceOrder = {
    PieceType::Pawn,      PieceType::Lance,    PieceType::Knight,   PieceType::Silver,
    PieceType::Gold,      PieceType::Bishop,   PieceType::Rook,     PieceType::ProPawn,
    PieceType::ProLance,  PieceType::ProKnight, PieceType::ProSilver, PieceType::Horse,
    PieceType::Dragon,
};

struct GenContext {
    Color color = Color::Black;
    int king_square = -1;
    Bitboard own_occ;
    Bitboard checkers;
    Bitboard pinned;
    Bitboard move_mask;
    bool in_check = false;
};

// king と enemy 飛び駒の間にちょうど 1 枚だけある自駒（ピン）の集合を返す。
Bitboard compute_pinned(const Position& position, int king_square, Color own_color,
                        const Bitboard& occupied) {
    Bitboard pinned;
    if (king_square < 0) return pinned;
    const Color enemy = opposite(own_color);
    const Bitboard own_occ = position.color_bb(own_color);
    Bitboard snipers = position.aligned_sliders(king_square, enemy);
    while (snipers.any()) {
        const int sniper = snipers.pop_lsb();
        const Bitboard blockers = attacks::between_bb(king_square, sniper) & occupied;
        if (blockers.any() && !blockers.more_than_one()) {
            const int blocker = blockers.lsb();
            if (own_occ.test(blocker)) pinned.set(blocker);
        }
    }
    return pinned;
}

void prepare_context(const Position& position, Color color, GenContext& ctx) {
    ctx.color = color;
    ctx.king_square = position.find_king(color);
    ctx.own_occ = position.color_bb(color);
    ctx.checkers = Bitboard{};
    ctx.pinned = Bitboard{};
    ctx.move_mask = Bitboard::all();
    ctx.in_check = false;

    if (ctx.king_square < 0) return;

    const StateInfo* st = position.state();
    if (st != nullptr && st->checkers_valid && static_cast<Color>(st->side_to_move) == color) {
        ctx.checkers = st->checkers;
    } else {
        ctx.checkers = position.attackers_to(ctx.king_square, opposite(color));
    }
    ctx.in_check = ctx.checkers.any();
    if (ctx.in_check && !ctx.checkers.more_than_one()) {
        const int checker = ctx.checkers.lsb();
        ctx.move_mask = square_bb(checker) | attacks::between_bb(ctx.king_square, checker);
    }
    ctx.pinned = compute_pinned(position, ctx.king_square, color, position.occupied());
}

template <GenType Type>
bool should_keep(const Position& position, CompactMove move, bool in_check) {
    if constexpr (Type == GenType::All || Type == GenType::Evasions) {
        return true;
    } else if constexpr (Type == GenType::Tactical) {
        return in_check || position.piece_at(move.to()) != 0 || move.is_promote();
    } else if constexpr (Type == GenType::Quiets) {
        return !in_check && position.piece_at(move.to()) == 0 && !move.is_promote();
    } else {  // GenType::Checks (fallback path)
        return position.gives_check(move);
    }
}

template <GenType Type>
void emit_board_variants(const Position& position,
                         int from,
                         int to,
                         PieceType piece,
                         bool in_check,
                         MoveList& moves) {
    if constexpr (Type == GenType::Quiets) {
        if (!must_promote(piece, position.side_to_move(), square_row(to))) {
            moves.push_back(CompactMove::make_move(from, to, piece, false));
        }
        return;
    }

    const int target = position.piece_at(to);
    if (!is_empty(target) && piece_type(target) == PieceType::King) return;

    const Color color = position.side_to_move();
    const int from_row = square_row(from);
    const int to_row = square_row(to);
    const bool promo_ok =
        can_promote(piece) &&
        (is_in_promotion_zone(color, from_row) || is_in_promotion_zone(color, to_row));
    const bool promo_req = must_promote(piece, color, to_row);

    if (!promo_req) {
        const CompactMove m = CompactMove::make_move(from, to, piece, false);
        if (should_keep<Type>(position, m, in_check)) moves.push_back(m);
    }
    if (promo_ok) {
        const CompactMove m = CompactMove::make_move(from, to, piece, true);
        if (should_keep<Type>(position, m, in_check)) moves.push_back(m);
    }
}

void emit_checking_variants(const Position& position,
                            int from,
                            int to,
                            PieceType piece,
                            bool plain_checks,
                            bool promoted_checks,
                            MoveList& moves) {
    const int target = position.piece_at(to);
    if (!is_empty(target) && piece_type(target) == PieceType::King) return;

    const Color color = position.side_to_move();
    const int to_row = square_row(to);
    const bool promo_ok =
        can_promote(piece) &&
        (is_in_promotion_zone(color, square_row(from)) || is_in_promotion_zone(color, to_row));
    if (plain_checks && !must_promote(piece, color, to_row)) {
        moves.push_back(CompactMove::make_move(from, to, piece, false));
    }
    if (promoted_checks && promo_ok) {
        moves.push_back(CompactMove::make_move(from, to, piece, true));
    }
}

template <GenType Type>
void generate_king_moves(const Position& position,
                         const GenContext& ctx,
                         const Position::CheckInfo* check_info,
                         MoveList& moves) {
    const int from = ctx.king_square;
    if (from < 0) return;

    const Color color = ctx.color;
    const Color enemy = opposite(color);
    Bitboard targets = attacks::step_attacks(from, PieceType::King, color);
    const bool direct_checks = (Type == GenType::Checks) && check_info != nullptr && !check_info->fallback;

    if constexpr (Type == GenType::Quiets) {
        targets &= ~position.occupied();
    } else if constexpr (Type == GenType::Tactical) {
        targets &= ctx.in_check ? ~ctx.own_occ : position.color_bb(enemy);
    } else {
        targets &= ~ctx.own_occ;
    }
    targets &= ~position.piece_bb(enemy, PieceType::King);
    if (targets.none()) return;

    Bitboard open_line;
    if (direct_checks) {
        if (!check_info->discovered.test(from)) return;
        open_line = attacks::line_bb(check_info->king, from);
        targets &= ~open_line;
        if (targets.none()) return;
    }

    const Bitboard occ_no_king = position.occupied() ^ square_bb(from);
    while (targets.any()) {
        const int to = targets.pop_lsb();
        if (position.is_square_attacked(to, enemy, occ_no_king)) continue;
        const CompactMove m = CompactMove::make_move(from, to, PieceType::King, false);
        if (direct_checks || should_keep<Type>(position, m, ctx.in_check)) {
            moves.push_back(m);
        }
    }
}

template <GenType Type>
void generate_piece_moves(const Position& position,
                          const GenContext& ctx,
                          PieceType type,
                          const Position::CheckInfo* check_info,
                          MoveList& moves) {
    const Color color = ctx.color;
    const Color enemy = opposite(color);
    Bitboard pieces = position.piece_bb(color, type);
    if (pieces.none()) return;

    const bool direct_checks = (Type == GenType::Checks) && check_info != nullptr && !check_info->fallback;
    const bool fast_quiet = (Type == GenType::Quiets);
    const bool fast_tactical = (Type == GenType::Tactical) && !ctx.in_check;
    const bool promotable = can_promote(type);
    const bool is_slider = (type == PieceType::Lance || type == PieceType::Bishop ||
                            type == PieceType::Rook || type == PieceType::Horse ||
                            type == PieceType::Dragon);

    const Bitboard& occ = position.occupied();
    const Bitboard enemy_non_king =
        position.color_bb(enemy) & ~position.piece_bb(enemy, PieceType::King);
    const Bitboard quiet_mask =
        (type == PieceType::Pawn || type == PieceType::Lance || type == PieceType::Knight)
            ? (~occ & attacks::drop_mask(color, type))
            : ~occ;

    Bitboard plain_static;
    Bitboard promo_static;
    if (direct_checks) {
        // 開き王手は移動先からの利きによらないので候補に残す。
        pieces &= attacks::check_origins(check_info->king, type, color) | check_info->discovered;
        if (pieces.none()) return;
        plain_static = check_info->direct[static_cast<std::size_t>(type)];
        if (promotable) {
            promo_static = check_info->direct[static_cast<std::size_t>(promote(type))];
        }
    }

    while (pieces.any()) {
        const int from = pieces.pop_lsb();
        Bitboard targets = is_slider ? attacks::attacks_from(from, type, color, occ)
                                     : attacks::step_attacks(from, type, color);

        if (fast_quiet) {
            targets &= quiet_mask;
        } else if (fast_tactical) {
            if (!promotable) {
                targets &= enemy_non_king;
            } else if (is_in_promotion_zone(color, square_row(from))) {
                targets &= ~ctx.own_occ;
            } else {
                targets &= (enemy_non_king | (attacks::promo_zone(color) & ~occ));
            }
        } else {
            targets &= ~ctx.own_occ;
        }

        targets &= ctx.move_mask;
        if (ctx.pinned.test(from)) {
            targets &= attacks::line_bb(ctx.king_square, from);
        }
        if (targets.none()) continue;

        if (fast_quiet) {
            while (targets.any()) {
                moves.push_back(CompactMove::make_move(from, targets.pop_lsb(), type, false));
            }
            continue;
        }
        if (fast_tactical && !promotable) {
            while (targets.any()) {
                moves.push_back(CompactMove::make_move(from, targets.pop_lsb(), type, false));
            }
            continue;
        }

        if (!direct_checks) {
            while (targets.any()) {
                emit_board_variants<Type>(position, from, targets.pop_lsb(), type, ctx.in_check, moves);
            }
            continue;
        }

        Bitboard plain = plain_static;
        Bitboard promoted = promo_static;
        if (is_slider && plain_static.test(from)) {
            const Bitboard occ_after = occ ^ square_bb(from);
            plain = attacks::check_targets(type, color, check_info->king, occ_after);
            if (promotable) {
                promoted = attacks::check_targets(promote(type), color, check_info->king, occ_after);
            }
        }
        const bool discovered = check_info->discovered.test(from);
        const Bitboard open_line =
            discovered ? attacks::line_bb(check_info->king, from) : Bitboard{};
        Bitboard candidates = targets & (plain | promoted);
        if (discovered) {
            candidates |= targets & ~open_line;
        }
        while (candidates.any()) {
            const int to = candidates.pop_lsb();
            const bool opens = discovered && !open_line.test(to);
            emit_checking_variants(position, from, to, type, plain.test(to) || opens,
                                   promoted.test(to) || opens, moves);
        }
    }
}

template <GenType Type>
void generate_drop_moves(const Position& position,
                         const GenContext& ctx,
                         bool enforce_pawn_drop_mate,
                         const Position::CheckInfo* check_info,
                         MoveList& moves) {
    if constexpr (Type == GenType::Tactical) {
        if (!ctx.in_check) return;
    }

    const Color color = ctx.color;
    const Hand hand = position.hand(color);
    if (hand.empty()) return;

    const bool direct_checks = (Type == GenType::Checks) && check_info != nullptr && !check_info->fallback;
    const Bitboard empty = ~position.occupied() & ctx.move_mask;
    if (empty.none()) return;

    const Bitboard pawn_files =
        hand.count_index(static_cast<int>(PieceType::Pawn)) > 0
            ? position.piece_bb(color, PieceType::Pawn).fill_occupied_files()
            : Bitboard{};

    for (int index = 1; index < kHandPieceKinds; ++index) {
        if (hand.count_index(index) == 0) continue;
        const PieceType piece = static_cast<PieceType>(index);
        Bitboard targets = empty & attacks::drop_mask(color, piece);
        if (piece == PieceType::Pawn) {
            targets &= ~pawn_files;  // 二歩を O(1) 並列マスクで除外
        }
        if (direct_checks) {
            targets &= check_info->direct[static_cast<std::size_t>(index)];
        }
        while (targets.any()) {
            const int to = targets.pop_lsb();
            if (piece == PieceType::Pawn && enforce_pawn_drop_mate &&
                is_pawn_drop_mate(position, to)) {
                continue;
            }
            const CompactMove m = CompactMove::make_drop(to, piece);
            if (direct_checks || should_keep<Type>(position, m, ctx.in_check)) {
                moves.push_back(m);
            }
        }
    }
}

}  // namespace

// 純ビットボードによる打ち歩詰め判定（Position のコピーを一切行わない）。
bool is_pawn_drop_mate(const Position& position, int drop_sq) {
    const Color attacker = position.side_to_move();
    const Color defender = opposite(attacker);
    const int king_sq = position.find_king(defender);
    if (king_sq < 0) return false;

    const bool pawn_checks =
        attacks::step_attackers_mask(king_sq, PieceType::Pawn, attacker).test(drop_sq);
    if (!pawn_checks && position.attackers_to(king_sq, attacker).none()) {
        return false;
    }

    const Bitboard occ_after = position.occupied() | square_bb(drop_sq);
    Bitboard checkers_after = position.attackers_to(king_sq, attacker, occ_after);
    if (pawn_checks) checkers_after.set(drop_sq);
    if (checkers_after.none()) return false;

    // 1. 玉の移動（打った歩の玉取りを含む）で逃げられるか。
    Bitboard king_targets = attacks::step_attacks(king_sq, PieceType::King, defender) &
                            ~position.color_bb(defender) &
                            ~position.piece_bb(attacker, PieceType::King);
    const Bitboard occ_no_king = occ_after ^ square_bb(king_sq);
    const Bitboard pawn_atk = attacks::step_attacks(drop_sq, PieceType::Pawn, attacker);
    while (king_targets.any()) {
        const int to = king_targets.pop_lsb();
        if (to != drop_sq && pawn_atk.test(to)) continue;
        if (!position.is_square_attacked(to, attacker, occ_no_king)) return false;
    }

    // 2. 両王手（不正局面で元から王手 + 歩打ち）は玉以外で応じられない。
    if (checkers_after.more_than_one()) return true;

    const int checker = checkers_after.lsb();
    if (checker != drop_sq && piece_type(position.piece_at(checker)) == PieceType::King) {
        return true;
    }

    // 3. ピンされていない受け方の駒で王手駒を取る（または元からの飛び王手へ移動合いする）。
    const Bitboard pinned = compute_pinned(position, king_sq, defender, occ_after);
    const Bitboard movers = position.color_bb(defender) & ~pinned & ~square_bb(king_sq);
    if ((position.attackers_to(checker, defender, occ_after) & movers).any()) {
        return false;
    }

    Bitboard between = attacks::between_bb(king_sq, checker);
    while (between.any()) {
        if ((position.attackers_to(between.pop_lsb(), defender, occ_after) & movers).any()) {
            return false;
        }
    }
    return true;
}

bool has_non_king_evasion(const Position& position, int king_square, const Bitboard& checkers,
                          bool allow_drops) {
    if (checkers.none()) return true;
    if (checkers.more_than_one()) return false;

    const Color color = position.side_to_move();
    const int checker = checkers.lsb();
    if (piece_type(position.piece_at(checker)) == PieceType::King) return false;

    const Bitboard pinned = compute_pinned(position, king_square, color, position.occupied());
    const Bitboard movers = position.color_bb(color) & ~pinned & ~square_bb(king_square);

    if ((position.attackers_to(checker, color) & movers).any()) return true;

    Bitboard between = attacks::between_bb(king_square, checker);
    if (between.none()) return false;

    Bitboard squares = between;
    while (squares.any()) {
        if ((position.attackers_to(squares.pop_lsb(), color) & movers).any()) return true;
    }
    if (!allow_drops) return false;

    const Hand hand = position.hand(color);
    if (hand.empty()) return false;

    const Bitboard pawn_files =
        hand.count_index(static_cast<int>(PieceType::Pawn)) > 0
            ? position.piece_bb(color, PieceType::Pawn).fill_occupied_files()
            : Bitboard{};
    for (int index = 1; index < kHandPieceKinds; ++index) {
        if (hand.count_index(index) == 0) continue;
        const PieceType piece = static_cast<PieceType>(index);
        Bitboard drops = between & attacks::drop_mask(color, piece);
        if (piece == PieceType::Pawn) {
            drops &= ~pawn_files;
            while (drops.any()) {
                if (!is_pawn_drop_mate(position, drops.pop_lsb())) return true;
            }
            continue;
        }
        if (drops.any()) return true;
    }
    return false;
}

bool has_evasion(const Position& position, int king_square, bool allow_drops) {
    const Color color = position.side_to_move();
    const Color enemy = opposite(color);

    Bitboard king_targets = attacks::step_attacks(king_square, PieceType::King, color) &
                            ~position.color_bb(color) &
                            ~position.piece_bb(enemy, PieceType::King);
    const Bitboard occ_no_king = position.occupied() ^ square_bb(king_square);
    while (king_targets.any()) {
        const int to = king_targets.pop_lsb();
        if (!position.is_square_attacked(to, enemy, occ_no_king)) return true;
    }

    const StateInfo* st = position.state();
    const Bitboard checkers =
        (st != nullptr && st->checkers_valid && static_cast<Color>(st->side_to_move) == color)
            ? st->checkers
            : position.attackers_to(king_square, enemy);
    return has_non_king_evasion(position, king_square, checkers, allow_drops);
}

bool has_legal_move(const Position& position) {
    const int king_square = position.find_king(position.side_to_move());
    if (king_square >= 0 && position.side_to_move_in_check()) {
        return has_evasion(position, king_square, true);
    }
    MoveList moves;
    generate_moves<GenType::All>(position, moves);
    return !moves.empty();
}

bool find_drop_mate_in_one(const Position& position, CompactMove& out_move) {
    const Color attacker = position.side_to_move();
    const Hand hand = position.hand(attacker);
    if (!hand.has_non_pawn()) return false;

    const Color defender = opposite(attacker);
    const int ksq = position.find_king(defender);
    if (ksq < 0) return false;
    // 攻め方玉に王手がかかっている場合は通常生成へ委ねる
    if (position.find_king(attacker) >= 0 && position.is_in_check(attacker)) return false;

    const Bitboard occ = position.occupied();
    const Bitboard empty = ~occ;
    const Bitboard def_occ = position.color_bb(defender);
    const Bitboard atk_king_bb = position.piece_bb(attacker, PieceType::King);
    const Bitboard king_ring = attacks::step_attacks(ksq, PieceType::King, defender);
    const Bitboard king_escapes_base = king_ring & ~def_occ & ~atk_king_bb;
    const Bitboard occ_no_king = occ ^ square_bb(ksq);

    // 玉の安全逃げ升は実際に王手打ち候補が存在したときだけ遅延計算する
    bool escapes_computed = false;
    Bitboard safe_escapes{};
    auto ensure_safe_escapes = [&]() noexcept {
        if (escapes_computed) return;
        escapes_computed = true;
        Bitboard kt = king_escapes_base;
        while (kt.any()) {
            const int sq = kt.pop_lsb();
            if (!position.is_square_attacked(sq, attacker, occ_no_king)) safe_escapes.set(sq);
        }
    };

    const bool def_hand_empty = position.hand(defender).empty();
    const auto try_drop = [&](int drop_sq, PieceType pt) -> bool {
        ensure_safe_escapes();
        const Bitboard drop_bb = square_bb(drop_sq);
        const Bitboard occ_after = occ | drop_bb;
        const Bitboard occ_after_nk = occ_no_king | drop_bb;
        const Bitboard drop_atk = attacks::attacks_from(drop_sq, pt, attacker, occ_after_nk);

        // 1) 現状の安全逃げ升が 1 つでも残るなら即不詰
        if ((safe_escapes & ~(drop_atk | drop_bb)).any()) return false;

        // 2) 玉が打った駒を取れるか（隣接打ちなら攻め方の紐が必須）
        if (king_ring.test(drop_sq) &&
            !position.is_square_attacked(drop_sq, attacker, occ_after_nk)) {
            return false;
        }

        // 3) 駒打ちによって攻め方の既存飛び利きが遮断されて逃げ道が開いていないか確認
        Bitboard rem_esc = king_escapes_base & ~drop_atk & ~drop_bb;
        while (rem_esc.any()) {
            const int sq = rem_esc.pop_lsb();
            if (!position.is_square_attacked(sq, attacker, occ_after_nk)) return false;
        }

        // 4) 玉以外の応手（王手駒取り・移動合い・打ち合い）が無いか確認
        const Bitboard pinned = compute_pinned(position, ksq, defender, occ_after);
        const Bitboard movers = def_occ & ~pinned & ~square_bb(ksq);
        if ((position.attackers_to(drop_sq, defender, occ_after) & movers).any()) return false;

        const Bitboard between = attacks::between_bb(ksq, drop_sq);
        if (between.any()) {
            Bitboard b = between;
            while (b.any()) {
                if ((position.attackers_to(b.pop_lsb(), defender, occ_after) & movers).any()) {
                    return false;
                }
            }
            if (!def_hand_empty) {
                const Hand dh = position.hand(defender);
                const Bitboard def_pawn_files =
                    dh.count_index(static_cast<int>(PieceType::Pawn)) > 0
                        ? position.piece_bb(defender, PieceType::Pawn).fill_occupied_files()
                        : Bitboard{};
                for (int idx = 1; idx < kHandPieceKinds; ++idx) {
                    if (dh.count_index(idx) == 0) continue;
                    const PieceType dp = static_cast<PieceType>(idx);
                    Bitboard drops = between & attacks::drop_mask(defender, dp);
                    if (dp == PieceType::Pawn) {
                        drops &= ~def_pawn_files;
                        // 打ち歩で合駒できる場合（攻め方に玉がなければ打ち歩詰めになり得ない）
                        if (drops.any()) {
                            if (position.find_king(attacker) < 0) return false;
                            // 攻め方玉ありの稀なケースは安全側で通常生成へ委ねる
                            return false;
                        }
                        continue;
                    }
                    if (drops.any()) return false;
                }
            }
        }
        return true;
    };

    // 1 手詰みの出現頻度が高い駒種から検査（歩は打ち歩詰めのため除外）
    static constexpr std::array<PieceType, 6> kDropOrder = {
        PieceType::Gold,   PieceType::Rook,   PieceType::Bishop,
        PieceType::Silver, PieceType::Knight, PieceType::Lance,
    };
    for (const PieceType pt : kDropOrder) {
        if (hand.count(pt) == 0) continue;
        Bitboard targets = empty & attacks::drop_mask(attacker, pt) &
                           attacks::check_targets(pt, attacker, ksq, occ);
        // 玉方が持駒を持つ場合、距離 2 以上の遠隔打ちは合駒可能になりやすいため近接優先で検査
        while (targets.any()) {
            const int sq = targets.pop_lsb();
            if (try_drop(sq, pt)) {
                out_move = CompactMove::make_drop(sq, pt);
                return true;
            }
        }
    }
    return false;
}

bool is_legal_move(const Position& position, const Move& move, bool enforce_pawn_drop_mate) {
    const int type_code = static_cast<int>(move.piece);
    if (move.to < 0 || move.to >= kSquareCount || type_code < 1 || type_code > 14) return false;
    const Color color = position.side_to_move();
    const Color enemy = opposite(color);
    const int target = position.piece_at(move.to);

    if (move.drop) {
        if (move.from != -1 || move.promote || type_code >= kHandPieceKinds || target != 0 ||
            position.hand(color).count_index(type_code) <= 0 ||
            !attacks::drop_mask(color, move.piece).test(move.to)) {
            return false;
        }
        if (move.piece == PieceType::Pawn &&
            position.has_pawn_on_file(color, square_col(move.to))) {
            return false;
        }
    } else {
        if (move.from < 0 || move.from >= kSquareCount || move.from == move.to) return false;
        const int piece = position.piece_at(move.from);
        if (piece == 0 || piece_color(piece) != color || piece_type(piece) != move.piece) {
            return false;
        }
        if (target != 0 &&
            (piece_color(target) == color || piece_type(target) == PieceType::King)) {
            return false;
        }
        if (move.promote) {
            if (!can_promote(move.piece) ||
                !(is_in_promotion_zone(color, square_row(move.from)) ||
                  is_in_promotion_zone(color, square_row(move.to)))) {
                return false;
            }
        } else if (must_promote(move.piece, color, square_row(move.to))) {
            return false;
        }
        if (!attacks::attacks_from(move.from, move.piece, color, position.occupied()).test(move.to)) {
            return false;
        }
        if (move.piece == PieceType::King) {
            if (move.from != position.find_king(color)) return false;
            const Bitboard without_king = position.occupied() ^ square_bb(move.from);
            return !position.is_square_attacked(move.to, enemy, without_king);
        }
    }

    GenContext ctx;
    prepare_context(position, color, ctx);
    if (ctx.checkers.more_than_one() || !ctx.move_mask.test(move.to)) return false;
    if (!move.drop && ctx.pinned.test(move.from) &&
        !attacks::line_bb(ctx.king_square, move.from).test(move.to)) {
        return false;
    }
    return !(move.drop && move.piece == PieceType::Pawn && enforce_pawn_drop_mate &&
             is_pawn_drop_mate(position, move.to));
}

bool is_legal_move(const Position& position, CompactMove move, bool enforce_pawn_drop_mate) {
    if (!move.is_valid()) return false;
    return is_legal_move(position, move.to_move(), enforce_pawn_drop_mate);
}

template <GenType Type>
void generate_moves(const Position& position,
                    MoveList& moves,
                    bool include_drops,
                    bool enforce_pawn_drop_mate) {
    moves.clear();
    const Color color = position.side_to_move();
    GenContext ctx;
    prepare_context(position, color, ctx);

    if constexpr (Type == GenType::Quiets) {
        if (ctx.in_check) return;
    }

    Position::CheckInfo info;
    const Position::CheckInfo* check_info = nullptr;
    if constexpr (Type == GenType::Checks) {
        position.prepare_check_info(info);
        if (info.king < 0) return;
        check_info = &info;
    }

    generate_king_moves<Type>(position, ctx, check_info, moves);
    if (ctx.checkers.more_than_one()) return;

    if constexpr (Type == GenType::All || Type == GenType::Evasions) {
        // 合駒できない単王手。玉移動以外は王手駒を取る手しかない。
        // 王手駒はピンの線上にはないので、ピンされた駒はすべて除外できる。
        if (ctx.in_check && !ctx.move_mask.more_than_one()) {
            const int to = ctx.checkers.lsb();
            const Bitboard captures =
                position.attackers_to(to, color) & ~ctx.pinned & ~square_bb(ctx.king_square);
            if (!captures.more_than_one()) {
                if (captures.any()) {
                    const int from = captures.lsb();
                    emit_board_variants<Type>(position, from, to, piece_type(position.piece_at(from)),
                                              true, moves);
                }
                return;
            }
            for (const PieceType type : kPieceOrder) {
                Bitboard pieces = captures & position.piece_bb(color, type);
                while (pieces.any()) {
                    emit_board_variants<Type>(position, pieces.pop_lsb(), to, type, true, moves);
                }
            }
            return;
        }
    }

    for (const PieceType type : kPieceOrder) {
        if (position.piece_bb(color, type).none()) continue;
        generate_piece_moves<Type>(position, ctx, type, check_info, moves);
    }
    if (include_drops) {
        generate_drop_moves<Type>(position, ctx, enforce_pawn_drop_mate, check_info, moves);
    }
}

template void generate_moves<GenType::All>(const Position&, MoveList&, bool, bool);
template void generate_moves<GenType::Evasions>(const Position&, MoveList&, bool, bool);
template void generate_moves<GenType::Tactical>(const Position&, MoveList&, bool, bool);
template void generate_moves<GenType::Quiets>(const Position&, MoveList&, bool, bool);
template void generate_moves<GenType::Checks>(const Position&, MoveList&, bool, bool);

}  // namespace shogi::movegen

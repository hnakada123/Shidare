#include "mate_prober.h"

#include <algorithm>
#include <array>
#include <cstdlib>

#include "attacks.h"
#include "movegen.h"

namespace shogi::mate_prober {

namespace {

inline bool check_stop(const MateProbeHooks& hooks) {
    if (hooks.should_stop && hooks.should_stop()) {
        if (hooks.aborted) *hooks.aborted = true;
        return true;
    }
    return false;
}

inline void note_node(const MateProbeHooks& hooks) {
    if (hooks.count_node) hooks.count_node();
}

inline void note_seldepth(const MateProbeHooks& hooks, int ply) {
    if (hooks.update_seldepth) hooks.update_seldepth(ply);
}

inline bool is_aborted(const MateProbeHooks& hooks) {
    return hooks.aborted != nullptr && *hooks.aborted;
}

bool mate_search_attack(Position& position,
                        int remaining_ply,
                        int ply,
                        CompactMove prev_move,
                        const MateProbeHooks& hooks,
                        std::vector<Move>* pv) {
    note_seldepth(hooks, ply);
    if (check_stop(hooks)) return false;
    note_node(hooks);

    if (position.terminal_status().is_terminal()) return false;
    if (remaining_ply <= 0) return false;

    if (remaining_ply == 1) {
        CompactMove mate;
        if (!mate_in_one(position, hooks, &mate)) return false;
        if (pv) *pv = {mate.to_move()};
        return true;
    }

    MoveList checks;
    movegen::generate_moves<GenType::Checks>(position, checks);
    if (checks.empty()) return false;

    std::array<MateOrderedMove, MoveList::kCapacity> ordered{};
    const Color attacker = position.side_to_move();
    const int def_king_sq = position.find_king(opposite(attacker));
    const int king_row = def_king_sq >= 0 ? square_row(def_king_sq) : 0;
    const int king_col = def_king_sq >= 0 ? square_col(def_king_sq) : 0;
    const bool prev_was_non_king =
        prev_move.is_valid() && (prev_move.is_drop() || prev_move.to() != def_king_sq);

    std::size_t count = 0;
    for (const CompactMove move : checks) {
        int score = 0;
        if (def_king_sq >= 0) {
            const int cheb = std::max(std::abs(square_row(move.to()) - king_row),
                                      std::abs(square_col(move.to()) - king_col));
            if (cheb <= 1) score += 40;
            else if (move.is_drop() && cheb >= 2) score -= 40 + 10 * (cheb - 2);
            else score -= 10 * cheb;
        }
        if (prev_was_non_king) {
            if (move.to() == prev_move.to()) score += 40;
            else if (!prev_move.is_drop() &&
                     (move.to() == prev_move.from() ||
                      (!move.is_drop() && move.from() == prev_move.from()))) {
                score += 20;
            }
        }
        if (!move.is_drop()) {
            if (move.is_promote()) score += 20;
            if (position.piece_at(move.to()) != 0) score += 20;
        }
        ordered[count++] = MateOrderedMove{move, score};
    }
    if (count > 1) {
        std::sort(ordered.begin(), ordered.begin() + static_cast<std::ptrdiff_t>(count),
                  [](const MateOrderedMove& a, const MateOrderedMove& b) {
                      return a.score > b.score;
                  });
    }

    for (std::size_t i = 0; i < count; ++i) {
        const CompactMove move = ordered[i].move;
        if (ply == 0 && hooks.on_root_move) hooks.on_root_move(position, move, i);
        StateInfo next_st;
        position.do_move(move, next_st);
        std::vector<Move> defense_line;
        std::vector<Move>* next_pv = pv ? &defense_line : nullptr;
        const bool mate = mate_search_defense(position, remaining_ply - 1, ply + 1, move, hooks, next_pv);
        position.undo_move(move);
        if (mate) {
            if (pv) {
                pv->clear();
                pv->push_back(move.to_move());
                pv->insert(pv->end(), defense_line.begin(), defense_line.end());
            }
            return true;
        }
        if (is_aborted(hooks)) return false;
    }
    return false;
}

}  // namespace

void order_mate_checks(const Position& position,
                       const MoveList& checks,
                       CompactMove prev_move,
                       std::vector<MateOrderedMove>& out) {
    out.clear();
    out.reserve(checks.size());
    const Color attacker = position.side_to_move();
    const int def_king_sq = position.find_king(opposite(attacker));
    const int king_row = def_king_sq >= 0 ? square_row(def_king_sq) : 0;
    const int king_col = def_king_sq >= 0 ? square_col(def_king_sq) : 0;
    const bool prev_was_non_king =
        prev_move.is_valid() && (prev_move.is_drop() || prev_move.to() != def_king_sq);

    for (const CompactMove move : checks) {
        int score = 0;
        if (def_king_sq >= 0) {
            const int cheb = std::max(std::abs(square_row(move.to()) - king_row),
                                      std::abs(square_col(move.to()) - king_col));
            if (cheb <= 1) score += 40;
            else if (move.is_drop() && cheb >= 2) score -= 40 + 10 * (cheb - 2);
            else score -= 10 * cheb;
        }
        if (prev_was_non_king) {
            if (move.to() == prev_move.to()) score += 40;
            else if (!prev_move.is_drop() &&
                     (move.to() == prev_move.from() ||
                      (!move.is_drop() && move.from() == prev_move.from()))) {
                score += 20;
            }
        }
        if (!move.is_drop()) {
            if (move.is_promote()) score += 20;
            if (position.piece_at(move.to()) != 0) score += 20;
        }
        out.push_back(MateOrderedMove{move, score});
    }
    if (out.size() > 1) {
        std::sort(out.begin(), out.end(),
                  [](const MateOrderedMove& a, const MateOrderedMove& b) {
                      return a.score > b.score;
                  });
    }
}

void order_mate_evasions(const Position& position,
                         const MoveList& evasions,
                         std::vector<MateOrderedMove>& out) {
    out.clear();
    out.reserve(evasions.size());
    const int def_king_sq = position.find_king(position.side_to_move());
    for (const CompactMove move : evasions) {
        int score = 0;
        if (move.is_drop()) {
            const int kind = static_cast<int>(unpromote(move.piece())) - 1;
            score = 100 - kind * 12;
        } else {
            const bool is_capture = position.piece_at(move.to()) != 0;
            const bool is_king = (def_king_sq >= 0 && move.from() == def_king_sq);
            if (is_king) score = is_capture ? 400 : 300;
            else if (is_capture) score = 350;
            else score = 80;
        }
        out.push_back(MateOrderedMove{move, score});
    }
    if (out.size() > 1) {
        std::sort(out.begin(), out.end(),
                  [](const MateOrderedMove& a, const MateOrderedMove& b) {
                      return a.score > b.score;
                  });
    }
}

bool mate_in_one(Position& position,
                 const MateProbeHooks& hooks,
                 CompactMove* mating_move,
                 MoveList* checks_out) {
    MoveList local_checks;
    MoveList& checks = checks_out ? *checks_out : local_checks;
    movegen::generate_moves<GenType::Checks>(position, checks);
    if (checks.empty()) return false;

    const Color attacker = position.side_to_move();
    const Color defender = opposite(attacker);
    const int ek = position.find_king(defender);
    Bitboard ek_adj;
    Bitboard ek_ring;
    Bitboard unattacked_escapes;
    Bitboard occ_without_ek = position.occupied();
    bool have_escape_filter = false;
    if (ek >= 0) {
        occ_without_ek.reset(ek);
        ek_adj = attacks::step_attacks(ek, PieceType::King, defender);
        ek_ring = ek_adj & ~position.color_bb(defender);
        Bitboard rem = ek_ring;
        while (rem.any()) {
            const int sq = rem.pop_lsb();
            if (position.attackers_to(sq, attacker, occ_without_ek).none()) {
                unattacked_escapes.set(sq);
            }
        }
        have_escape_filter = true;
    }

    for (const CompactMove move : checks) {
        if (check_stop(hooks)) return false;

        if (have_escape_filter) {
            const int to = move.to();
            if (move.is_drop()) {
                if (ek_ring.test(to) &&
                    position.attackers_to(to, attacker, occ_without_ek).none()) {
                    continue;
                }
                if (unattacked_escapes.any()) {
                    Bitboard occ_after = occ_without_ek;
                    occ_after.set(to);
                    Bitboard remaining_escapes = unattacked_escapes;
                    remaining_escapes.reset(to);
                    const Bitboard drop_att = attacks::attacks_from(to, move.piece(), attacker, occ_after);
                    if ((remaining_escapes & ~drop_att).any()) continue;
                }
            } else {
                const int from = move.from();
                Bitboard occ_after = occ_without_ek;
                occ_after.reset(from);
                occ_after.set(to);
                const PieceType landed = move.is_promote() ? promote(move.piece()) : move.piece();
                if (ek_adj.test(to)) {
                    Bitboard defenders = position.attackers_to(to, attacker, occ_after);
                    defenders.reset(from);
                    if (defenders.none()) continue;
                }
                Bitboard rem = unattacked_escapes;
                rem.reset(to);
                if (rem.any()) {
                    const Bitboard move_att = attacks::attacks_from(to, landed, attacker, occ_after);
                    rem &= ~move_att;
                    bool has_safe_escape = false;
                    while (rem.any()) {
                        const int sq = rem.pop_lsb();
                        Bitboard att = position.attackers_to(sq, attacker, occ_after);
                        att.reset(from);
                        if (att.none()) {
                            has_safe_escape = true;
                            break;
                        }
                    }
                    if (has_safe_escape) continue;
                }
            }
        }

        note_node(hooks);
        StateInfo next_st;
        position.do_move(move, next_st);
        const bool no_reply = !position.has_legal_move();
        const bool terminal = no_reply && position.terminal_status().is_terminal();
        position.undo_move(move);
        if (no_reply && !terminal) {
            if (mating_move) *mating_move = move;
            return true;
        }
    }
    return false;
}

int mate_in_three(Position& position,
                  int ply,
                  const MateProbeHooks& hooks,
                  CompactMove* mating_move) {
    const int move_limit = position.rules().max_moves_to_draw;
    if (move_limit > 0 && position.ply_count() + 3 >= move_limit) return 0;
    const Color attacker = position.side_to_move();
    const Color defender = opposite(attacker);
    const int ek = position.find_king(defender);
    if (ek < 0) return 0;

    Bitboard occ_without_ek = position.occupied();
    occ_without_ek.reset(ek);
    const Bitboard ek_adj = attacks::step_attacks(ek, PieceType::King, defender);
    const Bitboard ek_ring = ek_adj & ~position.color_bb(defender);
    int safe_escapes = 0;
    int attacked_ring = 0;
    Bitboard rem = ek_adj;
    while (rem.any()) {
        const int sq = rem.pop_lsb();
        if (position.attackers_to(sq, attacker, occ_without_ek).any()) {
            ++attacked_ring;
        } else if (ek_ring.test(sq)) {
            if (++safe_escapes > 2) return 0;
        }
    }
    if (attacked_ring == 0) return 0;

    MoveList checks;
    movegen::generate_moves<GenType::Checks>(position, checks);
    if (checks.empty() || checks.size() > 10) return 0;

    MoveList evasions;
    MoveList reply_checks;
    for (const CompactMove move : checks) {
        if (check_stop(hooks)) return 0;
        note_node(hooks);
        StateInfo st1;
        position.do_move(move, st1);
        movegen::generate_moves<GenType::Evasions>(position, evasions);
        if (evasions.empty()) {
            bool dummy = false;
            const bool term = position.search_terminal_status(ply + 1, dummy).is_terminal();
            position.undo_move(move);
            if (!term) {
                if (mating_move) *mating_move = move;
                return 1;
            }
            continue;
        }
        if (evasions.size() <= 3) {
            bool dummy = false;
            bool sound = !position.search_terminal_status(ply + 1, dummy).is_terminal();
            bool all_mated = sound;
            if (all_mated) {
                for (const CompactMove ev : evasions) {
                    if (check_stop(hooks)) {
                        all_mated = false;
                        break;
                    }
                    StateInfo st2;
                    position.do_move(ev, st2);
                    const bool term2 = position.search_terminal_status(ply + 2, dummy).is_terminal();
                    const bool m1 = !term2 && mate_in_one(position, hooks, nullptr, &reply_checks);
                    position.undo_move(ev);
                    if (!m1 || is_aborted(hooks)) {
                        all_mated = false;
                        break;
                    }
                }
            }
            position.undo_move(move);
            if (is_aborted(hooks)) return 0;
            if (all_mated) {
                if (mating_move) *mating_move = move;
                return 3;
            }
            continue;
        }
        position.undo_move(move);
    }
    return 0;
}

bool mate_search_defense(Position& position,
                         int remaining_ply,
                         int ply,
                         CompactMove /*prev_move*/,
                         const MateProbeHooks& hooks,
                         std::vector<Move>* pv) {
    note_seldepth(hooks, ply);
    if (check_stop(hooks)) return false;
    note_node(hooks);

    if (position.terminal_status().is_terminal()) return false;
    if (remaining_ply <= 0) {
        return !position.has_legal_move() && position.side_to_move_in_check();
    }

    MoveList evasions;
    movegen::generate_moves<GenType::All>(position, evasions);
    if (evasions.empty()) return position.side_to_move_in_check();

    std::array<MateOrderedMove, MoveList::kCapacity> ordered{};
    const int def_king_sq = position.find_king(position.side_to_move());
    std::size_t count = 0;
    for (const CompactMove move : evasions) {
        int score = 0;
        if (move.is_drop()) {
            const int kind = static_cast<int>(unpromote(move.piece())) - 1;
            score = 100 - kind * 12;
        } else {
            const bool is_capture = position.piece_at(move.to()) != 0;
            const bool is_king = (def_king_sq >= 0 && move.from() == def_king_sq);
            if (is_king) score = is_capture ? 400 : 300;
            else if (is_capture) score = 350;
            else score = 80;
        }
        ordered[count++] = MateOrderedMove{move, score};
    }
    if (count > 1) {
        std::sort(ordered.begin(), ordered.begin() + static_cast<std::ptrdiff_t>(count),
                  [](const MateOrderedMove& a, const MateOrderedMove& b) {
                      return a.score > b.score;
                  });
    }

    CompactMove selected_move{};
    std::vector<Move> selected_line;
    std::size_t selected_length = 0;
    bool has_selected = false;

    for (std::size_t i = 0; i < count; ++i) {
        const CompactMove move = ordered[i].move;
        StateInfo next_st;
        position.do_move(move, next_st);
        std::vector<Move> attack_line;
        std::vector<Move>* next_pv = pv ? &attack_line : nullptr;
        const bool mate = mate_search_attack(position, remaining_ply - 1, ply + 1, move, hooks, next_pv);
        position.undo_move(move);
        if (!mate) return false;
        if (pv) {
            const std::size_t candidate_len = 1 + attack_line.size();
            if (!has_selected || candidate_len > selected_length) {
                has_selected = true;
                selected_move = move;
                selected_length = candidate_len;
                selected_line = std::move(attack_line);
            }
        }
        if (is_aborted(hooks)) return false;
    }

    if (pv) {
        pv->clear();
        if (has_selected) {
            pv->push_back(selected_move.to_move());
            pv->insert(pv->end(), selected_line.begin(), selected_line.end());
        }
    }
    return true;
}

bool find_forced_mate(const Position& position,
                      int max_ply,
                      const MateProbeHooks& hooks,
                      std::vector<Move>& pv) {
    pv.clear();
    const int normalized_ply = std::max(1, max_ply | 1);
    Position work = position;
    return mate_search_attack(work, normalized_ply, 0, CompactMove::none(), hooks, &pv);
}

}  // namespace shogi::mate_prober

#pragma once

// 証明駒・反証駒・Site 計算の純粋数学モジュール（局面への読み取り専用参照のみを使用）。

#include "movegen.h"
#include "position.h"
#include "tsume_proof_types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace shogi::tsume_dom {

inline constexpr std::uint64_t kWhiteAttackerSalt = 0xD6E8FEB86659FD93ULL;

inline std::uint64_t key_from_pos_key(std::uint64_t pos_key) noexcept {
    return pos_key == 0 ? 1 : pos_key;
}

inline std::uint64_t key_of(const Position& pos) noexcept {
    return key_from_pos_key(pos.position_key());
}

// 盤鍵に攻方（attacker）を混入し、同一盤面での異手番（先手攻め／後手攻め）間クロス汚染を防ぐ
inline std::uint64_t board_key_from(std::uint64_t board, Color attacker) noexcept {
    if (attacker == Color::White) board ^= kWhiteAttackerSalt;
    return board == 0 ? 1 : board;
}

inline std::uint64_t board_key_for(const Position& pos, Color attacker) noexcept {
    return board_key_from(pos.board_key(), attacker);
}

inline int hand_kind(PieceType type) noexcept {
    return static_cast<int>(unpromote(type)) - 1;
}

inline PieceType hand_piece(int kind) noexcept {
    return static_cast<PieceType>(kind + 1);
}

inline int total_hand_count(const Position& pos, Color attacker, int kind) noexcept {
    const PieceType pt = hand_piece(kind);
    return pos.hand_count(attacker, pt) + pos.hand_count(opposite(attacker), pt);
}

inline tsume_proof::Site site_of(const Position& pos, Color attacker) noexcept {
    tsume_proof::Site site;
    site.board = board_key_for(pos, attacker);
    for (int kind = 0; kind < tsume_proof::Hand::kKinds; ++kind) {
        site.hand.set(kind, pos.hand_count(attacker, hand_piece(kind)));
    }
    return site;
}

inline tsume_proof::Site site_after_key(std::uint64_t child_board_key, Color attacker,
                                        const tsume_proof::Site& parent_site,
                                        CompactMove move, int captured, bool attack) noexcept {
    tsume_proof::Site next = parent_site;
    next.board = board_key_from(child_board_key, attacker);
    if (attack) {
        if (move.is_drop()) next.hand.remove(hand_kind(move.piece()));
        else if (captured != 0) next.hand.add(hand_kind(piece_type(captured)));
    }
    return next;
}

inline tsume_proof::Site site_after(const Position& child_pos, Color attacker,
                                    const tsume_proof::Site& parent_site,
                                    CompactMove move, int captured, bool attack) noexcept {
    return site_after_key(child_pos.board_key(), attacker, parent_site, move, captured, attack);
}

inline tsume_proof::Hand total_hand(const Position& pos, Color attacker) noexcept {
    tsume_proof::Hand h;
    for (int kind = 0; kind < tsume_proof::Hand::kKinds; ++kind) {
        h.set(kind, total_hand_count(pos, attacker, kind));
    }
    return h;
}

// 玉方が 1 枚も持っていない種類の駒のうち、実際に合駒（打ち合い）として合法に打てる駒種だけを
// 証明駒へ固定する。近接王手・桂王手・両王手では打ち合いが存在しないため不要な固定を避け、
// 優越ヒット率を大幅に高める。王手のかかっていない玉方根ノードのみ安全側で全 0 枚種を固定する。
inline tsume_proof::Hand with_defender_limits(const Position& pos, Color attacker,
                                              tsume_proof::Hand proof_hand,
                                              tsume_proof::Hand attacker_hand) noexcept {
    const Color defender = opposite(attacker);
    const int ksq = pos.find_king(defender);
    if (ksq < 0) return proof_hand;
    const StateInfo* st = pos.state();
    const Bitboard checkers =
        (st != nullptr && st->checkers_valid && static_cast<Color>(st->side_to_move) == defender)
            ? st->checkers
            : pos.attackers_to(ksq, attacker);
    if (checkers.none()) {
        for (int kind = 0; kind < tsume_proof::Hand::kKinds; ++kind) {
            if (pos.hand_count(defender, hand_piece(kind)) == 0 &&
                attacker_hand.count(kind) > proof_hand.count(kind)) {
                proof_hand.set(kind, attacker_hand.count(kind));
            }
        }
        return proof_hand;
    }
    if (checkers.more_than_one()) return proof_hand;
    const Bitboard between = attacks::between_bb(ksq, checkers.lsb());
    if (between.none()) return proof_hand;

    Bitboard pawn_files;
    bool pawn_files_computed = false;
    for (int kind = 0; kind < tsume_proof::Hand::kKinds; ++kind) {
        if (attacker_hand.count(kind) <= proof_hand.count(kind)) continue;
        const PieceType pt = hand_piece(kind);
        if (pos.hand_count(defender, pt) != 0) continue;
        Bitboard drops = between & attacks::drop_mask(defender, pt);
        if (drops.none()) continue;
        if (pt == PieceType::Pawn) {
            if (!pawn_files_computed) {
                pawn_files = pos.piece_bb(defender, PieceType::Pawn).fill_occupied_files();
                pawn_files_computed = true;
            }
            drops &= ~pawn_files;
            if (drops.none()) continue;
        }
        proof_hand.set(kind, attacker_hand.count(kind));
    }
    return proof_hand;
}

// 玉方手番で残り手数 <= 1 かつ合法応手あり（手数制限不詰葉）の厳密反証駒を算出する。
// 打ち合い以外の回避手があれば玉方持駒に依存しないため全種最大（total_hand）、
// 打ち合いのみであれば合法な打ち駒種を 1 枚だけ玉方へ残して他種を最大化する。
inline tsume_proof::Hand defense_timeout_disproof_hand(const Position& pos, Color attacker,
                                                       tsume_proof::Hand site_hand) noexcept {
    const Color defender = opposite(attacker);
    const int ksq = pos.find_king(defender);
    if (ksq < 0) return site_hand;
    const StateInfo* st = pos.state();
    const Bitboard checkers =
        (st != nullptr && st->checkers_valid && static_cast<Color>(st->side_to_move) == defender)
            ? st->checkers
            : pos.attackers_to(ksq, attacker);
    if (checkers.none()) return site_hand;
    tsume_proof::Hand th = total_hand(pos, attacker);
    if (movegen::has_evasion(pos, ksq, false)) {
        return th;
    }
    if (checkers.more_than_one()) return site_hand;
    const Bitboard between = attacks::between_bb(ksq, checkers.lsb());
    if (between.none()) return site_hand;
    Bitboard pawn_files;
    bool pawn_files_computed = false;
    for (int kind = 0; kind < tsume_proof::Hand::kKinds; ++kind) {
        const PieceType pt = hand_piece(kind);
        if (pos.hand_count(defender, pt) <= 0) continue;
        if (pt == PieceType::Pawn && pos.find_king(attacker) >= 0) continue;
        Bitboard drops = between & attacks::drop_mask(defender, pt);
        if (pt == PieceType::Pawn) {
            if (!pawn_files_computed) {
                pawn_files = pos.piece_bb(defender, PieceType::Pawn).fill_occupied_files();
                pawn_files_computed = true;
            }
            drops &= ~pawn_files;
        }
        if (drops.any()) {
            const int tot = th.count(kind);
            if (tot > 0) th.set(kind, tot - 1);
            return th;
        }
    }
    return site_hand;
}

inline tsume_proof::Hand compute_attack_proof_hand(const Position& pos, CompactMove move,
                                                   tsume_proof::Hand child_proof_hand) noexcept {
    tsume_proof::Hand ph = child_proof_hand;
    if (move.is_drop()) {
        ph.add(hand_kind(move.piece()));
    } else if (const int captured = pos.piece_at(move.to()); captured != 0) {
        ph.remove(hand_kind(piece_type(captured)));
    }
    return ph;
}

template <typename ChildT>
inline tsume_proof::Hand compute_defense_proof_hand(const Position& pos, Color attacker,
                                                    const tsume_proof::Site& site,
                                                    const ChildT* children,
                                                    std::size_t count) noexcept {
    tsume_proof::Hand ph;
    for (std::size_t i = 0; i < count; ++i) {
        ph.raise(children[i].conclusion_hand);
    }
    return with_defender_limits(pos, attacker, ph, site.hand);
}

inline tsume_proof::Hand compute_attack_leaf_disproof_hand(const Position& pos, Color attacker,
                                                           const tsume_proof::Site& site) noexcept {
    tsume_proof::Hand dh = site.hand;
    const int def_king_sq = pos.find_king(opposite(attacker));
    if (def_king_sq < 0) return dh;
    const Bitboard empty = ~pos.occupied();
    for (int k = 0; k < tsume_proof::Hand::kKinds; ++k) {
        if (site.hand.count(k) != 0) continue;
        const int tot = total_hand_count(pos, attacker, k);
        if (tot == 0) continue;
        const PieceType pt = hand_piece(k);
        if ((pos.check_targets(pt, attacker, def_king_sq, pos.occupied()) & empty).none()) {
            dh.set(k, tot);
        }
    }
    return dh;
}

// ChildRange は .move (CompactMove) と .conclusion_hand (tsume_proof::Hand) を持つ子スライス
template <typename ChildT>
inline tsume_proof::Hand compute_attack_node_disproof_hand(const Position& pos, Color attacker,
                                                           const tsume_proof::Site& site,
                                                           const ChildT* children,
                                                           std::size_t count) noexcept {
    const int def_king_sq = pos.find_king(opposite(attacker));
    const Bitboard empty = ~pos.occupied();

    tsume_proof::Hand dh;
    for (int k = 0; k < tsume_proof::Hand::kKinds; ++k) {
        const int cur = site.hand.count(k);
        const int max_total = total_hand_count(pos, attacker, k);
        int limit_k = max_total;
        if (limit_k > cur) {
            for (std::size_t j = 0; j < count; ++j) {
                int child_allowed = children[j].conclusion_hand.count(k);
                const CompactMove mv = children[j].move;
                if (mv.is_drop()) {
                    if (hand_kind(mv.piece()) == k) {
                        child_allowed = std::min(max_total, child_allowed + 1);
                    }
                } else {
                    const int cap = pos.piece_at(mv.to());
                    if (cap != 0 && hand_kind(piece_type(cap)) == k) {
                        child_allowed = std::max(0, child_allowed - 1);
                    }
                }
                if (child_allowed < limit_k) limit_k = child_allowed;
                if (limit_k <= cur) {
                    limit_k = cur;
                    break;
                }
            }
        }
        if (cur == 0 && limit_k > 0 && def_king_sq >= 0) {
            const PieceType pt = hand_piece(k);
            if ((pos.check_targets(pt, attacker, def_king_sq, pos.occupied()) & empty).any()) {
                limit_k = 0;
            }
        }
        dh.set(k, std::clamp(limit_k, cur, max_total));
    }
    return dh;
}

inline tsume_proof::Hand compute_defense_disproof_hand(const Position& pos, Color attacker,
                                                       const tsume_proof::Site& site,
                                                       CompactMove refuter_move,
                                                       tsume_proof::Hand refuter_disproof_hand) noexcept {
    tsume_proof::Hand dh = refuter_disproof_hand;
    if (refuter_move.is_drop()) {
        const int dk = hand_kind(refuter_move.piece());
        const int cap = std::max(0, total_hand_count(pos, attacker, dk) - 1);
        if (dh.count(dk) > cap) dh.set(dk, cap);
    }
    for (int k = 0; k < tsume_proof::Hand::kKinds; ++k) {
        const int max_t = total_hand_count(pos, attacker, k);
        const int cur = site.hand.count(k);
        dh.set(k, std::clamp(dh.count(k), cur, max_t));
    }
    return dh;
}

}  // namespace shogi::tsume_dom

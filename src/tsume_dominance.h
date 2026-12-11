#pragma once

// 証明駒・反証駒・Site 計算の純粋数学モジュール（局面への読み取り専用参照のみを使用）。

#include "position.h"
#include "tsume_proof_types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace shogi::tsume_dom {

inline constexpr std::uint64_t kWhiteAttackerSalt = 0xD6E8FEB86659FD93ULL;

inline std::uint64_t key_of(const Position& pos) noexcept {
    const std::uint64_t k = pos.position_key();
    return k == 0 ? 1 : k;
}

// 盤鍵に攻方（attacker）を混入し、同一盤面での異手番（先手攻め／後手攻め）間クロス汚染を防ぐ
inline std::uint64_t board_key_for(const Position& pos, Color attacker) noexcept {
    std::uint64_t board = pos.board_key();
    if (attacker == Color::White) board ^= kWhiteAttackerSalt;
    return board == 0 ? 1 : board;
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

inline tsume_proof::Site site_after(const Position& child_pos, Color attacker,
                                    const tsume_proof::Site& parent_site,
                                    CompactMove move, int captured, bool attack) noexcept {
    tsume_proof::Site next = parent_site;
    next.board = board_key_for(child_pos, attacker);
    if (attack) {
        if (move.is_drop()) next.hand.remove(hand_kind(move.piece()));
        else if (captured != 0) next.hand.add(hand_kind(piece_type(captured)));
    }
    return next;
}

// 玉方が 1 枚も持っていない種類の駒は、攻方が今の枚数を持ち続けることを証明駒に入れる
// （盤が同じなら、攻方の持駒が減った分は玉方が持っていて、合駒に使える）
inline tsume_proof::Hand with_defender_limits(const Position& pos, Color attacker,
                                              tsume_proof::Hand proof_hand,
                                              tsume_proof::Hand attacker_hand) noexcept {
    const Color defender = opposite(attacker);
    for (int kind = 0; kind < tsume_proof::Hand::kKinds; ++kind) {
        if (pos.hand_count(defender, hand_piece(kind)) == 0 &&
            attacker_hand.count(kind) > proof_hand.count(kind)) {
            proof_hand.set(kind, attacker_hand.count(kind));
        }
    }
    return proof_hand;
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

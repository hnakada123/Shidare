#pragma once

// 物性物理学・浸透理論（Percolation Theory）および回路網理論の有効コンダクタンスによる
// 双玉周辺の囲い断熱性・決壊臨界度の計算。
//
// 1. compute_effective_conductance: 玉中心 5x5 格子上の抵抗回路網（敵駒・持ち駒短絡チャネル → 自玉）
//    で離散ラプラシアン緩和を解き、玉へ流れ込む総電流（有効コンダクタンス）を返す（PINN 教師用）。
// 2. king_percolation_pressure: ビットボード演算による超高速な近似浸透圧（通常探索の臨界制御用）。

#include "position.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace shogi {

namespace percolation {

inline float hand_shortcut_potential(const Position& pos, Color attacker) {
    float h = 0.0f;
    h += 0.25f * static_cast<float>(pos.hand_count(attacker, PieceType::Pawn));
    h += 0.65f * static_cast<float>(pos.hand_count(attacker, PieceType::Lance));
    h += 0.80f * static_cast<float>(pos.hand_count(attacker, PieceType::Knight));
    h += 1.40f * static_cast<float>(pos.hand_count(attacker, PieceType::Silver));
    h += 1.85f * static_cast<float>(pos.hand_count(attacker, PieceType::Gold));
    h += 2.30f * static_cast<float>(pos.hand_count(attacker, PieceType::Bishop));
    h += 2.75f * static_cast<float>(pos.hand_count(attacker, PieceType::Rook));
    return std::min(h, 8.0f);
}

// 防御側 defender の玉へ流れ込む攻撃力の有効コンダクタンス（log1p スケール）。
inline float compute_effective_conductance(const Position& pos, Color defender) {
    const int king = pos.find_king(defender);
    if (king < 0) return 0.0f;
    const Color attacker = opposite(defender);
    const int kr = king / kBoardSize;
    const int kc = king % kBoardSize;
    const float h_pot = hand_shortcut_potential(pos, attacker);

    Bitboard occ_no_king = pos.occupied();
    occ_no_king.reset(king);

    // 5x5 局所格子（インデックス (dr+2)*5 + (dc+2)）のノード透過度 g と電位 V。
    std::array<float, 25> cond{};
    std::array<float, 25> pot{};
    std::array<bool, 25> valid{};
    std::array<bool, 25> fixed{};

    for (int dr = -2; dr <= 2; ++dr) {
        const int r = kr + dr;
        if (r < 0 || r >= kBoardSize) continue;
        for (int dc = -2; dc <= 2; ++dc) {
            const int c = kc + dc;
            if (c < 0 || c >= kBoardSize) continue;
            const int idx = (dr + 2) * 5 + (dc + 2);
            const int sq = r * kBoardSize + c;
            valid[idx] = true;
            if (dr == 0 && dc == 0) {
                pot[idx] = 0.0f;
                fixed[idx] = true;
                cond[idx] = 1.0f;
                continue;
            }
            const int piece = pos.piece_at(sq);
            const int atk = pos.attackers_to(sq, attacker, occ_no_king).count();
            const int def = pos.attackers_to(sq, defender, occ_no_king).count();
            if (piece != 0 && piece_color(piece) == attacker) {
                // 盤上の敵駒は攻撃ポテンシャルの湧き出しソース（電位 1.0）。
                pot[idx] = 1.0f;
                fixed[idx] = true;
                cond[idx] = 1.6f + 0.5f * static_cast<float>(atk);
            } else if (piece != 0 && piece_color(piece) == defender) {
                // 自駒の壁: 守られていれば高抵抗、攻撃数が上回れば決壊透過。
                const float overload = atk > def ? (1.2f * static_cast<float>(atk - def)) : 0.0f;
                cond[idx] = (0.25f + 0.35f * static_cast<float>(atk) + overload) /
                            (1.5f + 1.4f * static_cast<float>(def));
                pot[idx] = (atk > def) ? 0.5f : 0.1f;
            } else {
                // 空き升: 敵利き＋持ち駒による長距離短絡チャネル。
                const float drop_ch = (def == 0 ? 0.22f : 0.08f) * h_pot;
                cond[idx] = (0.35f + 0.90f * static_cast<float>(atk) + drop_ch) /
                            (1.0f + 1.1f * static_cast<float>(def));
                pot[idx] = std::min(1.0f, 0.25f * static_cast<float>(atk) + 0.05f * h_pot);
                if (std::abs(dr) == 2 || std::abs(dc) == 2) {
                    // 外縁の敵優勢升は外部戦線との境界ソースとして高電位寄りにする。
                    if (atk > def) {
                        pot[idx] = 0.85f;
                        fixed[idx] = true;
                    }
                }
            }
        }
    }

    // 8 近傍抵抗回路網上の離散ラプラシアン緩和（6 反復で定常電位へ高速収束）。
    static constexpr int kDr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static constexpr int kDc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    for (int iter = 0; iter < 6; ++iter) {
        std::array<float, 25> next = pot;
        for (int dr = -2; dr <= 2; ++dr) {
            for (int dc = -2; dc <= 2; ++dc) {
                const int idx = (dr + 2) * 5 + (dc + 2);
                if (!valid[idx] || fixed[idx]) continue;
                float num = 0.0f;
                float den = 0.0f;
                const float gu = cond[idx];
                for (int d = 0; d < 8; ++d) {
                    const int nr = dr + kDr[d];
                    const int nc = dc + kDc[d];
                    if (nr < -2 || nr > 2 || nc < -2 || nc > 2) continue;
                    const int nidx = (nr + 2) * 5 + (nc + 2);
                    if (!valid[nidx]) continue;
                    // 2 ノード間の直列コンダクタンス（調和平均）
                    const float gv = cond[nidx];
                    const float edge_g = (gu + gv > 1e-6f) ? (2.0f * gu * gv / (gu + gv)) : 0.0f;
                    num += edge_g * pot[nidx];
                    den += edge_g;
                }
                if (den > 1e-6f) next[idx] = num / den;
            }
        }
        pot = next;
    }

    // 玉の隣接 8 近傍から玉（V=0）へ流れ込む総電流 I = Σ g_edge * V(u)
    float total_current = 0.0f;
    for (int d = 0; d < 8; ++d) {
        const int nr = kDr[d];
        const int nc = kDc[d];
        const int nidx = (nr + 2) * 5 + (nc + 2);
        if (!valid[nidx]) continue;
        total_current += cond[nidx] * pot[nidx];
    }
    return std::log1p(std::max(0.0f, total_current));
}

// 探索中の超高速ビットボード版浸透圧（0..16）。
// 玉の周囲 8 マスでの「敵利き貫通（無防備・過負荷侵入可能サイト）」と持ち駒短絡チャネルを数える。
inline int king_percolation_pressure(const Position& pos, Color defender) {
    const int king = pos.find_king(defender);
    if (king < 0) return 0;
    const Color attacker = opposite(defender);
    Bitboard occ_no_king = pos.occupied();
    occ_no_king.reset(king);
    Bitboard ring = pos.step_attacks_from(king, PieceType::King, defender);
    const Bitboard atk_pieces = pos.color_bb(attacker);
    const Bitboard def_pieces = pos.color_bb(defender);

    int pressure = 0;
    int breached_sites = 0;
    while (ring.any()) {
        const int sq = ring.pop_lsb();
        if (atk_pieces.test(sq)) {
            pressure += 3;
            ++breached_sites;
            continue;
        }
        const Bitboard att = pos.attackers_to(sq, attacker, occ_no_king);
        if (att.any()) {
            const Bitboard def = pos.attackers_to(sq, defender, occ_no_king);
            const int ac = att.count();
            const int dc = def.count();
            if (dc == 0) {
                pressure += def_pieces.test(sq) ? 2 : 3;
                ++breached_sites;
            } else if (ac > dc) {
                pressure += 2;
                ++breached_sites;
            } else {
                pressure += 1;
            }
        }
    }
    // すでに 2 箇所以上に浸透口が開いているとき、攻撃側の持ち駒（金銀飛角）が短絡チャネルとして臨界増幅する。
    if (breached_sites >= 1) {
        const int major_hand = pos.hand_count(attacker, PieceType::Gold) +
                               pos.hand_count(attacker, PieceType::Silver) +
                               pos.hand_count(attacker, PieceType::Rook) * 2 +
                               pos.hand_count(attacker, PieceType::Bishop) * 2;
        pressure += std::min(4, (major_hand * breached_sites) / 2);
    }
    return std::min(16, pressure);
}

}  // namespace percolation
}  // namespace shogi

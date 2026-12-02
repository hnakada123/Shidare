#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "types.h"

namespace shogi {

// 探索をまたいで引き継ぐ学習表（手の並べ替え用の履歴と静的評価の補正）。
// 表を追加するときは、ここに宣言して begin_search() と clear() に 1 行ずつ足す。
// ワーカーへの引き継ぎは構造体ごとのコピー代入で行う。
struct SearchHistories {
    static constexpr int kHistoryFromBuckets = kSquareCount + kHandPieceKinds;
    static constexpr std::size_t kPawnHistBuckets = 64;
    static constexpr std::size_t kPawnHistTotal = kPawnHistBuckets * 2 * 15 * kSquareCount;
    static constexpr std::size_t kContBuckets = 64;
    static constexpr std::size_t kContRowStride = 15 * kSquareCount;
    static constexpr std::size_t kContTotal = kContBuckets * kContRowStride;
    static constexpr std::size_t kCorrSize = 16384;
    static constexpr std::size_t kKingCorrSize = kSquareCount * kSquareCount;

    // 手の並べ替え用の履歴
    std::array<std::array<std::array<int, kSquareCount>, kHistoryFromBuckets>, 2> history{};
    std::array<std::array<std::array<std::int16_t, kSquareCount>, 15>, 2> piece_to_history{};
    std::vector<std::int16_t> pawn_history;
    std::vector<std::int16_t> continuation;
    std::vector<std::int16_t> followup;
    std::vector<std::int16_t> followup4;
    std::array<std::array<std::array<std::array<std::int16_t, kSquareCount>, kHistoryFromBuckets>, 4>, 2>
        low_ply_history{};
    std::array<std::array<std::array<Move, kSquareCount>, 15>, 2> countermoves{};
    std::array<std::array<std::array<std::array<std::int16_t, 15>, kSquareCount>, 15>, 2> capture_history{};
    // 静的評価の補正
    std::array<std::array<std::int16_t, kCorrSize>, 2> pawn_corr{};
    std::array<std::array<std::array<std::int16_t, kCorrSize>, 2>, 2> non_pawn_corr{};
    std::array<std::array<std::int16_t, kCorrSize>, 2> cont_corr{};
    std::array<std::array<std::int16_t, kKingCorrSize>, 2> king_corr{};

    // 探索開始時に呼ぶ。可変長の表を確保し、前回までの値を減衰させる。
    // reset が真（棋力制限時）なら、過去の探索の学習を持ち込まないよう全表を空にする。
    void begin_search(bool reset) {
        const auto halve16 = [reset](std::int16_t& value) {
            value = static_cast<std::int16_t>(reset ? 0 : value / 2);
        };
        const auto shrink16 = [reset](std::int16_t& value) {
            value = static_cast<std::int16_t>(reset ? 0 : (value * 3) / 4);
        };
        for (auto& color : history) {
            for (auto& from : color) {
                for (int& value : from) value = reset ? 0 : value / 2;
            }
        }
        for (auto& side : piece_to_history) {
            for (auto& pt : side) std::for_each(pt.begin(), pt.end(), halve16);
        }
        const auto age_vector = [&](std::vector<std::int16_t>& table, std::size_t size) {
            if (table.size() != size) {
                table.assign(size, 0);
            } else {
                std::for_each(table.begin(), table.end(), halve16);
            }
        };
        age_vector(pawn_history, kPawnHistTotal);
        age_vector(continuation, kContTotal);
        age_vector(followup, kContTotal);
        age_vector(followup4, kContTotal);
        for (auto& side : low_ply_history) {
            for (auto& ply : side) {
                for (auto& from : ply) std::for_each(from.begin(), from.end(), halve16);
            }
        }
        for (auto& side : pawn_corr) std::for_each(side.begin(), side.end(), shrink16);
        for (auto& side : non_pawn_corr) {
            for (auto& pc : side) std::for_each(pc.begin(), pc.end(), shrink16);
        }
        for (auto& side : cont_corr) std::for_each(side.begin(), side.end(), shrink16);
        for (auto& side : king_corr) std::for_each(side.begin(), side.end(), shrink16);
        for (auto& side : capture_history) {
            for (auto& captured : side) {
                for (auto& to : captured) std::for_each(to.begin(), to.end(), halve16);
            }
        }
        if (reset) {
            for (auto& color : countermoves) {
                for (auto& piece : color) piece.fill(Move{});
            }
        }
    }

    // 学習済みの値をすべて消す（usinewgame や評価関数の変更時）。確保済みの容量は保つ。
    void clear() {
        for (auto& color : history) {
            for (auto& from : color) from.fill(0);
        }
        for (auto& side : piece_to_history) {
            for (auto& pt : side) pt.fill(0);
        }
        std::fill(pawn_history.begin(), pawn_history.end(), 0);
        std::fill(continuation.begin(), continuation.end(), 0);
        std::fill(followup.begin(), followup.end(), 0);
        std::fill(followup4.begin(), followup4.end(), 0);
        for (auto& side : low_ply_history) {
            for (auto& ply : side) {
                for (auto& from : ply) from.fill(0);
            }
        }
        for (auto& side : pawn_corr) side.fill(0);
        for (auto& side : non_pawn_corr) {
            for (auto& pc : side) pc.fill(0);
        }
        for (auto& side : cont_corr) side.fill(0);
        for (auto& side : king_corr) side.fill(0);
        for (auto& color : countermoves) {
            for (auto& piece : color) piece.fill(Move{});
        }
        for (auto& side : capture_history) {
            for (auto& captured : side) {
                for (auto& to : captured) to.fill(0);
            }
        }
    }
};

}  // namespace shogi

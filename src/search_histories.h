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
    // 二層タイムスケール記憶（低速・長期対局急所層: 冪乗則忘却のカスケードモデル）
    std::array<std::array<std::array<std::int16_t, kSquareCount>, 15>, 2> long_term_history{};
    std::vector<std::int16_t> pawn_history;
    std::vector<std::int16_t> continuation;
    std::vector<std::int16_t> followup;
    std::vector<std::int16_t> followup4;
    std::array<std::array<std::array<std::array<std::int16_t, kSquareCount>, kHistoryFromBuckets>, 4>, 2>
        low_ply_history{};
    std::array<std::array<std::array<Move, kSquareCount>, 15>, 2> countermoves{};
    std::array<std::array<std::array<std::array<std::int16_t, 15>, kSquareCount>, 15>, 2> capture_history{};
    // 静的評価の補正（平均バイアスと、予測符号化用の残差絶対偏差 MAD）
    static constexpr std::uint16_t kInitCorrMad = 220 * 16;
    std::array<std::array<std::int16_t, kCorrSize>, 2> pawn_corr{};
    std::array<std::array<std::array<std::int16_t, kCorrSize>, 2>, 2> non_pawn_corr{};
    std::array<std::array<std::int16_t, kCorrSize>, 2> cont_corr{};
    std::array<std::array<std::int16_t, kKingCorrSize>, 2> king_corr{};
    std::array<std::array<std::uint16_t, kCorrSize>, 2> pawn_corr_mad{};
    std::array<std::array<std::array<std::uint16_t, kCorrSize>, 2>, 2> non_pawn_corr_mad{};
    std::array<std::array<std::uint16_t, kCorrSize>, 2> cont_corr_mad{};
    std::array<std::array<std::uint16_t, kKingCorrSize>, 2> king_corr_mad{};
    bool corr_mad_initialized = false;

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
        // 長期記憶層への記憶固定化（Consolidation）: 短期層で強く一貫した手だけを低速層へ移行し、15/16で緩やかに減衰。
        for (int c = 0; c < 2; ++c) {
            for (int pt = 0; pt < 15; ++pt) {
                for (int sq = 0; sq < kSquareCount; ++sq) {
                    if (reset) {
                        long_term_history[c][pt][sq] = 0;
                    } else {
                        int lt = (static_cast<int>(long_term_history[c][pt][sq]) * 15) / 16;
                        const int fast = static_cast<int>(piece_to_history[c][pt][sq]);
                        if (fast >= 1024 || fast <= -1024) {
                            lt += fast / 8;
                        }
                        long_term_history[c][pt][sq] = static_cast<std::int16_t>(std::clamp(lt, -8192, 8192));
                    }
                }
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
        const auto relax_mad = [reset, init = !corr_mad_initialized](std::uint16_t& value) {
            if (reset || init) {
                value = kInitCorrMad;
            } else {
                // カルマン時間発展: 過去の確信を 1/4 だけ事前不確実性へ戻す。
                value = static_cast<std::uint16_t>((static_cast<int>(value) * 3 + static_cast<int>(kInitCorrMad)) / 4);
            }
        };
        for (auto& side : pawn_corr_mad) std::for_each(side.begin(), side.end(), relax_mad);
        for (auto& side : non_pawn_corr_mad) {
            for (auto& pc : side) std::for_each(pc.begin(), pc.end(), relax_mad);
        }
        for (auto& side : cont_corr_mad) std::for_each(side.begin(), side.end(), relax_mad);
        for (auto& side : king_corr_mad) std::for_each(side.begin(), side.end(), relax_mad);
        corr_mad_initialized = true;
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
        for (auto& side : long_term_history) {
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
        for (auto& side : pawn_corr_mad) side.fill(kInitCorrMad);
        for (auto& side : non_pawn_corr_mad) {
            for (auto& pc : side) pc.fill(kInitCorrMad);
        }
        for (auto& side : cont_corr_mad) side.fill(kInitCorrMad);
        for (auto& side : king_corr_mad) side.fill(kInitCorrMad);
        corr_mad_initialized = true;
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

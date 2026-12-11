#pragma once

// 探索をまたいで引き継ぐ学習表（静かな手履歴・捕獲履歴・応手・評価補正）を 1 クラスに集約。
// CompactMove ベースで L1/L2 効率を高め、MovePicker / SearchWorker への参照・更新 API を提供する。

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "types.h"

namespace shogi {

class Position;

class SearchHistories {
public:
    static constexpr int kHistoryFromBuckets = kSquareCount + kHandPieceKinds;
    static constexpr std::size_t kPawnHistBuckets = 64;
    static constexpr std::size_t kPawnHistTotal = kPawnHistBuckets * 2 * 15 * kSquareCount;
    static constexpr std::size_t kContBuckets = 64;
    static constexpr std::size_t kContRowStride = 15 * kSquareCount;
    static constexpr std::size_t kContTotal = kContBuckets * kContRowStride;
    static constexpr std::size_t kCorrSize = 16384;
    static constexpr std::size_t kKingCorrSize = kSquareCount * kSquareCount;

    // 1 ノード内で多数の静かな手を一括採点するための行ポインタキャッシュ。
    struct QuietContext {
        const std::array<std::array<int, kSquareCount>, kHistoryFromBuckets>* hist_c = nullptr;
        const std::array<std::array<std::int16_t, kSquareCount>, 15>* p2_c = nullptr;
        const std::int16_t* ph_row = nullptr;
        const std::int16_t* c1_row = nullptr;
        const std::int16_t* c2_row = nullptr;
        const std::int16_t* c4_row = nullptr;
        const std::array<std::array<std::int16_t, kSquareCount>, kHistoryFromBuckets>* lp_ply = nullptr;

        int score(CompactMove move) const;
    };

    void begin_search(bool reset);
    void clear();

    static int from_bucket(CompactMove move) {
        return move.is_drop() ? kSquareCount + hand_index(move.piece()) : move.from();
    }

    QuietContext make_quiet_context(Color color, std::uint64_t pawn_key, int ply,
                                    CompactMove prev1, CompactMove prev2, CompactMove prev4) const;

    CompactMove countermove(Color color, CompactMove prev_move) const;
    void record_countermove(Color color, CompactMove prev_move, CompactMove move);

    int quiet_score(Color color, std::uint64_t pawn_key, CompactMove move, int ply,
                    CompactMove prev1, CompactMove prev2, CompactMove prev4) const;
    void record_quiet(Color color, std::uint64_t pawn_key, CompactMove move, int bonus, int ply,
                      CompactMove prev1, CompactMove prev2, CompactMove prev4);

    int capture_score(Color color, CompactMove move, int captured) const;
    void record_capture(Color color, CompactMove move, int captured, int bonus);

    int eval_correction(const Position& position, CompactMove prev1, CompactMove prev2,
                        int max_corr) const;
    void update_correction(const Position& position, CompactMove prev1, CompactMove prev2,
                           int depth, int diff, int max_corr);

private:
    static std::size_t cont_bucket(Color color, CompactMove prev);
    static std::size_t cont_corr_index(CompactMove prev1, CompactMove prev2);

    std::array<std::array<std::array<int, kSquareCount>, kHistoryFromBuckets>, 2> history_{};
    std::array<std::array<std::array<std::int16_t, kSquareCount>, 15>, 2> piece_to_history_{};
    std::vector<std::int16_t> pawn_history_;
    std::vector<std::int16_t> continuation_;
    std::vector<std::int16_t> followup_;
    std::vector<std::int16_t> followup4_;
    std::array<std::array<std::array<std::array<std::int16_t, kSquareCount>, kHistoryFromBuckets>, 4>, 2>
        low_ply_history_{};
    std::array<std::array<std::array<CompactMove, kSquareCount>, 15>, 2> countermoves_{};
    std::array<std::array<std::array<std::array<std::int16_t, 15>, kSquareCount>, 15>, 2>
        capture_history_{};

    std::array<std::array<std::int16_t, kCorrSize>, 2> pawn_corr_{};
    std::array<std::array<std::array<std::int16_t, kCorrSize>, 2>, 2> non_pawn_corr_{};
    std::array<std::array<std::int16_t, kCorrSize>, 2> cont_corr_{};
    std::array<std::array<std::int16_t, kKingCorrSize>, 2> king_corr_{};
};

}  // namespace shogi

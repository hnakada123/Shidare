#pragma once

// 3 モード（Main / Qsearch / ProbCut）を統一する段階的指し手ピッカー。
// Main では TT -> GoodCaptures -> Killers/Countermove -> Quiets -> BadCaptures の順で生成し、
// 早期カットオフ時に将棋特有の膨大な打ち駒生成を丸ごと回避する。

#include <array>
#include <cstddef>
#include <optional>

#include "position.h"
#include "search_histories.h"
#include "types.h"

namespace shogi {

struct ScoredMove {
    CompactMove move{};
    int score = 0;
    int see = 0;
    int history = 0;
};

// ワーカーのプライごとに事前確保する固定容量スクラッチ（ノードごとのヒープ確保ゼロ・小スタック）。
struct MovePickerScratch {
    MoveList gen_list{};
    std::array<ScoredMove, MoveList::kCapacity> scored{};
    std::array<ScoredMove, MoveList::kCapacity> bad{};
};

class MovePicker {
public:
    enum class Mode : int {
        Main = 0,
        Qsearch,
        ProbCut,
    };

    // Main 探索用（通常・王手回避）
    MovePicker(const Position& position,
               const SearchHistories& histories,
               MovePickerScratch& scratch,
               CompactMove tt_move,
               const std::array<CompactMove, 2>& killers,
               CompactMove countermove,
               int ply,
               CompactMove prev1,
               CompactMove prev2,
               CompactMove prev4,
               bool in_check,
               Position::CheckInfo* check_info = nullptr,
               bool* check_info_ready = nullptr);

    // Qsearch 用（通常・王手回避）
    MovePicker(const Position& position,
               const SearchHistories& histories,
               MovePickerScratch& scratch,
               CompactMove tt_move,
               int ply,
               CompactMove prev1,
               CompactMove prev2,
               CompactMove prev4,
               bool in_check,
               bool include_quiet_checks,
               bool prune_quiet_checks_by_see);

    // ProbCut 用（指定 SEE 閾値以上の戦術手のみ）
    MovePicker(const Position& position,
               const SearchHistories& histories,
               MovePickerScratch& scratch,
               CompactMove tt_move,
               int probcut_threshold);

    void skip_quiets() noexcept { skip_quiets_ = true; }
    bool is_single_evasion() const noexcept { return single_evasion_; }

    std::optional<ScoredMove> next();

private:
    enum class Stage : int {
        SingleEvasion = 0,
        TTMove,
        GenTactical,
        GoodCaptures,
        KillersAndCounter,
        GenQuiets,
        Quiets,
        BadCaptures,
        GenEvasions,
        Evasions,
        ScoredList,
        Done,
    };

    ScoredMove pick_best(ScoredMove* arr, std::size_t& idx, std::size_t end);
    bool gives_check_lazy(CompactMove move);
    bool is_emitted_special(CompactMove move) const;
    void score_tactical_main();
    void score_evasions();
    void score_quiets();

    const Position& pos_;
    const SearchHistories& hist_;
    MovePickerScratch& scratch_;
    CompactMove tt_move_{};
    std::array<CompactMove, 2> killers_{};
    CompactMove countermove_{};
    int ply_ = 0;
    CompactMove prev1_{};
    CompactMove prev2_{};
    CompactMove prev4_{};
    bool in_check_ = false;
    bool skip_quiets_ = false;
    bool single_evasion_ = false;
    bool has_quiet_ctx_ = false;
    SearchHistories::QuietContext quiet_ctx_{};

    Position::CheckInfo* check_info_ = nullptr;
    bool* check_info_ready_ = nullptr;

    Stage stage_ = Stage::Done;
    std::size_t cur_ = 0;
    std::size_t end_ = 0;
    std::size_t bad_cur_ = 0;
    std::size_t bad_end_ = 0;

    std::array<CompactMove, 3> specials_{};
    std::size_t special_idx_ = 0;
    std::size_t special_count_ = 0;
    std::array<CompactMove, 3> emitted_specials_{};
    std::size_t emitted_special_count_ = 0;
};

}  // namespace shogi

#include "move_picker.h"

#include <algorithm>
#include <utility>

#include "movegen.h"
#include "search_params.h"
#include "search_see.h"

namespace shogi {

namespace {

constexpr int kTtMoveScore = 4000000;
constexpr int kGoodCaptureBase = 120000;
constexpr int kBadCaptureBase = -100000;
constexpr int kKiller0Bonus = 90000;
constexpr int kKiller1Bonus = 80000;
constexpr int kCountermoveBonus = 75000;

}  // namespace

// Main 探索用
MovePicker::MovePicker(const Position& position,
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
                       Position::CheckInfo* check_info,
                       bool* check_info_ready)
    : pos_(position),
      hist_(histories),
      scratch_(scratch),
      tt_move_(tt_move),
      killers_(killers),
      countermove_(countermove),
      ply_(ply),
      prev1_(prev1),
      prev2_(prev2),
      prev4_(prev4),
      in_check_(in_check),
      check_info_(check_info),
      check_info_ready_(check_info_ready) {
    if (in_check_) {
        movegen::generate_moves<GenType::Evasions>(pos_, scratch_.gen_list);
        if (scratch_.gen_list.empty()) {
            stage_ = Stage::Done;
        } else if (scratch_.gen_list.size() == 1) {
            single_evasion_ = true;
            stage_ = Stage::SingleEvasion;
        } else {
            stage_ = Stage::TTMove;
        }
        return;
    }

    // 静かなキラー・カウンタームーブ候補を重複排除して登録する。
    auto add_special = [&](CompactMove m) {
        if (!m.is_valid() || m == tt_move_) return;
        for (std::size_t i = 0; i < special_count_; ++i) {
            if (specials_[i] == m) return;
        }
        if (special_count_ < specials_.size()) {
            specials_[special_count_++] = m;
        }
    };
    add_special(killers_[0]);
    add_special(killers_[1]);
    add_special(countermove_);
    stage_ = Stage::TTMove;
}

// Qsearch 用
MovePicker::MovePicker(const Position& position,
                       const SearchHistories& histories,
                       MovePickerScratch& scratch,
                       CompactMove tt_move,
                       int ply,
                       CompactMove prev1,
                       CompactMove prev2,
                       CompactMove prev4,
                       bool in_check,
                       bool include_quiet_checks,
                       bool prune_quiet_checks_by_see)
    : pos_(position),
      hist_(histories),
      scratch_(scratch),
      tt_move_(tt_move),
      ply_(ply),
      prev1_(prev1),
      prev2_(prev2),
      prev4_(prev4),
      in_check_(in_check) {
    if (in_check_) {
        movegen::generate_moves<GenType::Evasions>(pos_, scratch_.gen_list);
        if (scratch_.gen_list.empty()) {
            stage_ = Stage::Done;
            return;
        }
        score_evasions();
        stage_ = Stage::ScoredList;
        return;
    }

    movegen::generate_moves<GenType::Tactical>(pos_, scratch_.gen_list);
    if (include_quiet_checks) {
        MoveList checks;
        movegen::generate_moves<GenType::Checks>(pos_, checks);
        for (const CompactMove m : checks) {
            if (pos_.piece_at(m.to()) == 0 && !m.is_promote() &&
                (!prune_quiet_checks_by_see || see_ge(pos_, m, 0))) {
                scratch_.gen_list.push_back(m);
            }
        }
    }
    if (scratch_.gen_list.empty()) {
        stage_ = Stage::Done;
        return;
    }

    const Color mover = pos_.side_to_move();
    const SearchHistories::QuietContext qctx =
        hist_.make_quiet_context(mover, pos_.pawn_key(), ply_, prev1_, prev2_, prev4_);
    end_ = 0;
    for (const CompactMove move : scratch_.gen_list) {
        const int captured = pos_.piece_at(move.to());
        int score = 0;
        if (move == tt_move_) {
            score = kTtMoveScore;
        } else if (captured != 0 || move.is_promote()) {
            const int gain = capture_promo_gain(captured, move.piece(), move.is_promote());
            score = kGoodCaptureBase + 16 * gain - piece_value(move.piece()) +
                    hist_.capture_score(mover, move, captured);
        } else {
            score = 50000 + qctx.score(move);
        }
        scratch_.scored[end_++] = ScoredMove{move, score, 0, 0};
    }
    cur_ = 0;
    stage_ = Stage::ScoredList;
}

// ProbCut 用
MovePicker::MovePicker(const Position& position,
                       const SearchHistories& histories,
                       MovePickerScratch& scratch,
                       CompactMove tt_move,
                       int probcut_threshold)
    : pos_(position),
      hist_(histories),
      scratch_(scratch),
      tt_move_(tt_move) {
    movegen::generate_moves<GenType::Tactical>(pos_, scratch_.gen_list);
    const Color mover = pos_.side_to_move();
    end_ = 0;
    for (const CompactMove m : scratch_.gen_list) {
        const int cap = pos_.piece_at(m.to());
        const int max_gain = capture_promo_gain(cap, m.piece(), m.is_promote());
        if (max_gain < probcut_threshold) continue;
        const int see = static_exchange_eval(pos_, m);
        if (see < probcut_threshold) continue;
        const int sc = (m == tt_move_ ? kTtMoveScore : 0) + 16 * max_gain + see +
                       hist_.capture_score(mover, m, cap);
        scratch_.scored[end_++] = ScoredMove{m, sc, see, 0};
    }
    if (end_ > 1) {
        std::sort(scratch_.scored.begin(), scratch_.scored.begin() + static_cast<std::ptrdiff_t>(end_),
                  [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
    }
    cur_ = 0;
    stage_ = (end_ > 0) ? Stage::ScoredList : Stage::Done;
}

ScoredMove MovePicker::pick_best(ScoredMove* arr, std::size_t& idx, std::size_t end) {
    std::size_t best = idx;
    int best_score = arr[best].score;
    for (std::size_t i = idx + 1; i < end; ++i) {
        if (arr[i].score > best_score) {
            best_score = arr[i].score;
            best = i;
        }
    }
    if (best != idx) std::swap(arr[idx], arr[best]);
    return arr[idx++];
}

bool MovePicker::gives_check_lazy(CompactMove move) {
    if (check_info_ != nullptr && check_info_ready_ != nullptr) {
        if (!*check_info_ready_) {
            pos_.prepare_check_info(*check_info_);
            *check_info_ready_ = true;
        }
        return pos_.gives_check(move, *check_info_);
    }
    return pos_.gives_check(move);
}

bool MovePicker::is_emitted_special(CompactMove move) const {
    for (std::size_t i = 0; i < emitted_special_count_; ++i) {
        if (emitted_specials_[i] == move) return true;
    }
    return false;
}

void MovePicker::score_tactical_main() {
    movegen::generate_moves<GenType::Tactical>(pos_, scratch_.gen_list);
    const Color mover = pos_.side_to_move();
    cur_ = 0;
    end_ = 0;
    bad_cur_ = 0;
    bad_end_ = 0;
    for (const CompactMove move : scratch_.gen_list) {
        if (move == tt_move_) continue;
        const int captured = pos_.piece_at(move.to());
        const int see = static_exchange_eval(pos_, move);
        const int gain = capture_promo_gain(captured, move.piece(), move.is_promote());
        const int score = (see >= 0 ? kGoodCaptureBase : kBadCaptureBase) + 16 * gain + see +
                          hist_.capture_score(mover, move, captured);
        const ScoredMove item{move, score, see, 0};
        if (see < 0) {
            scratch_.bad[bad_end_++] = item;
        } else {
            scratch_.scored[end_++] = item;
        }
    }
}

void MovePicker::score_evasions() {
    const Color mover = pos_.side_to_move();
    if (!has_quiet_ctx_) {
        quiet_ctx_ = hist_.make_quiet_context(mover, pos_.pawn_key(), ply_, prev1_, prev2_, prev4_);
        has_quiet_ctx_ = true;
    }
    cur_ = 0;
    end_ = 0;
    for (const CompactMove move : scratch_.gen_list) {
        if (stage_ == Stage::GenEvasions && move == tt_move_) continue;
        const int captured = pos_.piece_at(move.to());
        int score = 0;
        int see = 0;
        int history = 0;
        if (move == tt_move_) {
            score = kTtMoveScore;
            if (captured != 0 || move.is_promote() || move.piece() != PieceType::King) {
                see = static_exchange_eval(pos_, move);
            }
        } else if (captured != 0 || move.is_promote()) {
            see = static_exchange_eval(pos_, move);
            const int gain = capture_promo_gain(captured, move.piece(), move.is_promote());
            score = (see >= 0 ? kGoodCaptureBase : kBadCaptureBase) + 16 * gain + see +
                    hist_.capture_score(mover, move, captured);
        } else {
            history = quiet_ctx_.score(move);
            if (move.piece() == PieceType::King) {
                score = 30000 + history;
            } else {
                see = static_exchange_eval(pos_, move);
                score = (see >= 0 ? 20000 : -150000) + see + history;
            }
            if (move == killers_[0]) score += kKiller0Bonus;
            else if (move == killers_[1]) score += kKiller1Bonus;
            else if (move == countermove_) score += kCountermoveBonus;
        }
        scratch_.scored[end_++] = ScoredMove{move, score, see, history};
    }
}

void MovePicker::score_quiets() {
    if (!has_quiet_ctx_) {
        quiet_ctx_ =
            hist_.make_quiet_context(pos_.side_to_move(), pos_.pawn_key(), ply_, prev1_, prev2_, prev4_);
        has_quiet_ctx_ = true;
    }
    cur_ = 0;
    end_ = 0;
    if (skip_quiets_) {
        movegen::generate_moves<GenType::Checks>(pos_, scratch_.gen_list);
        for (const CompactMove move : scratch_.gen_list) {
            if (move == tt_move_ || is_emitted_special(move)) continue;
            if (pos_.piece_at(move.to()) != 0 || move.is_promote()) continue;
            const int h = quiet_ctx_.score(move);
            scratch_.scored[end_++] = ScoredMove{move, h, 0, h};
        }
        return;
    }
    movegen::generate_moves<GenType::Quiets>(pos_, scratch_.gen_list);
    for (const CompactMove move : scratch_.gen_list) {
        if (move == tt_move_ || is_emitted_special(move)) continue;
        const int h = quiet_ctx_.score(move);
        scratch_.scored[end_++] = ScoredMove{move, h, 0, h};
    }
}

std::optional<ScoredMove> MovePicker::next() {
    for (;;) {
        switch (stage_) {
            case Stage::SingleEvasion: {
                stage_ = Stage::Done;
                return ScoredMove{scratch_.gen_list[0], kTtMoveScore, 0, 0};
            }
            case Stage::TTMove: {
                stage_ = in_check_ ? Stage::GenEvasions : Stage::GenTactical;
                if (tt_move_.is_valid()) {
                    bool tt_legal = false;
                    if (in_check_) {
                        for (const CompactMove m : scratch_.gen_list) {
                            if (m == tt_move_) {
                                tt_legal = true;
                                break;
                            }
                        }
                    } else {
                        tt_legal = pos_.is_legal_move(tt_move_);
                    }
                    if (tt_legal) {
                        const int see = (pos_.piece_at(tt_move_.to()) != 0 || tt_move_.is_promote())
                                            ? static_exchange_eval(pos_, tt_move_)
                                            : 0;
                        return ScoredMove{tt_move_, kTtMoveScore, see, 0};
                    }
                }
                break;
            }
            case Stage::GenEvasions: {
                score_evasions();
                stage_ = Stage::Evasions;
                break;
            }
            case Stage::Evasions: {
                if (cur_ < end_) return pick_best(scratch_.scored.data(), cur_, end_);
                stage_ = Stage::Done;
                return std::nullopt;
            }
            case Stage::GenTactical: {
                score_tactical_main();
                stage_ = Stage::GoodCaptures;
                break;
            }
            case Stage::GoodCaptures: {
                if (cur_ < end_) return pick_best(scratch_.scored.data(), cur_, end_);
                stage_ = Stage::KillersAndCounter;
                break;
            }
            case Stage::KillersAndCounter: {
                while (special_idx_ < special_count_) {
                    const CompactMove m = specials_[special_idx_++];
                    if (pos_.piece_at(m.to()) != 0 || m.is_promote()) continue;
                    if (!pos_.is_legal_move(m)) continue;
                    if (skip_quiets_ && !gives_check_lazy(m)) continue;
                    if (!has_quiet_ctx_) {
                        quiet_ctx_ = hist_.make_quiet_context(
                            pos_.side_to_move(), pos_.pawn_key(), ply_, prev1_, prev2_, prev4_);
                        has_quiet_ctx_ = true;
                    }
                    const int h = quiet_ctx_.score(m);
                    int bonus = kCountermoveBonus;
                    if (m == killers_[0]) bonus = kKiller0Bonus;
                    else if (m == killers_[1]) bonus = kKiller1Bonus;
                    emitted_specials_[emitted_special_count_++] = m;
                    return ScoredMove{m, bonus + h, 0, h};
                }
                stage_ = Stage::GenQuiets;
                break;
            }
            case Stage::GenQuiets: {
                score_quiets();
                stage_ = Stage::Quiets;
                break;
            }
            case Stage::Quiets: {
                if (skip_quiets_) {
                    while (cur_ < end_) {
                        const ScoredMove item = scratch_.scored[cur_++];
                        if (gives_check_lazy(item.move)) return item;
                    }
                } else if (cur_ < end_) {
                    return pick_best(scratch_.scored.data(), cur_, end_);
                }
                stage_ = Stage::BadCaptures;
                break;
            }
            case Stage::BadCaptures: {
                if (bad_cur_ < bad_end_) return pick_best(scratch_.bad.data(), bad_cur_, bad_end_);
                stage_ = Stage::Done;
                return std::nullopt;
            }
            case Stage::ScoredList: {
                if (cur_ < end_) return pick_best(scratch_.scored.data(), cur_, end_);
                stage_ = Stage::Done;
                return std::nullopt;
            }
            case Stage::Done:
            default:
                return std::nullopt;
        }
    }
}

}  // namespace shogi

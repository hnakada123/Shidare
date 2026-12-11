#include "search_histories.h"

#include <algorithm>
#include <cstdlib>

#include "position.h"

namespace shogi {

namespace {

inline int gravity_update(int value, int bonus) {
    return value + bonus - value * std::abs(bonus) / 16384;
}

}  // namespace

void SearchHistories::begin_search(bool reset) {
    const auto halve16 = [reset](std::int16_t& value) {
        value = static_cast<std::int16_t>(reset ? 0 : value / 2);
    };
    const auto shrink16 = [reset](std::int16_t& value) {
        value = static_cast<std::int16_t>(reset ? 0 : (value * 3) / 4);
    };

    for (auto& color : history_) {
        for (auto& from : color) {
            for (int& value : from) value = reset ? 0 : value / 2;
        }
    }
    for (auto& side : piece_to_history_) {
        for (auto& pt : side) std::for_each(pt.begin(), pt.end(), halve16);
    }

    const auto age_vector = [&](std::vector<std::int16_t>& table, std::size_t size) {
        if (table.size() != size) {
            table.assign(size, 0);
        } else {
            std::for_each(table.begin(), table.end(), halve16);
        }
    };
    age_vector(pawn_history_, kPawnHistTotal);
    age_vector(continuation_, kContTotal);
    age_vector(followup_, kContTotal);
    age_vector(followup4_, kContTotal);

    for (auto& side : low_ply_history_) {
        for (auto& ply : side) {
            for (auto& from : ply) std::for_each(from.begin(), from.end(), halve16);
        }
    }
    for (auto& side : pawn_corr_) std::for_each(side.begin(), side.end(), shrink16);
    for (auto& side : non_pawn_corr_) {
        for (auto& pc : side) std::for_each(pc.begin(), pc.end(), shrink16);
    }
    for (auto& side : cont_corr_) std::for_each(side.begin(), side.end(), shrink16);
    for (auto& side : king_corr_) std::for_each(side.begin(), side.end(), shrink16);
    for (auto& side : capture_history_) {
        for (auto& piece : side) {
            for (auto& to : piece) std::for_each(to.begin(), to.end(), halve16);
        }
    }
    if (reset) {
        for (auto& color : countermoves_) {
            for (auto& piece : color) piece.fill(CompactMove::none());
        }
    }
}

void SearchHistories::clear() {
    for (auto& color : history_) {
        for (auto& from : color) from.fill(0);
    }
    for (auto& side : piece_to_history_) {
        for (auto& pt : side) pt.fill(0);
    }
    std::fill(pawn_history_.begin(), pawn_history_.end(), 0);
    std::fill(continuation_.begin(), continuation_.end(), 0);
    std::fill(followup_.begin(), followup_.end(), 0);
    std::fill(followup4_.begin(), followup4_.end(), 0);
    for (auto& side : low_ply_history_) {
        for (auto& ply : side) {
            for (auto& from : ply) from.fill(0);
        }
    }
    for (auto& side : pawn_corr_) side.fill(0);
    for (auto& side : non_pawn_corr_) {
        for (auto& pc : side) pc.fill(0);
    }
    for (auto& side : cont_corr_) side.fill(0);
    for (auto& side : king_corr_) side.fill(0);
    for (auto& color : countermoves_) {
        for (auto& piece : color) piece.fill(CompactMove::none());
    }
    for (auto& side : capture_history_) {
        for (auto& piece : side) {
            for (auto& to : piece) to.fill(0);
        }
    }
}

std::size_t SearchHistories::cont_bucket(Color color, CompactMove prev) {
    const unsigned a = static_cast<unsigned>(
        prev.to() * 64 + static_cast<int>(prev.piece()) * 4 + (prev.is_drop() ? 2 : 0) +
        static_cast<int>(color));
    return static_cast<std::size_t>((a * 0x9e3779b9U) >> 26) & (kContBuckets - 1);
}

std::size_t SearchHistories::cont_corr_index(CompactMove prev1, CompactMove prev2) {
    const unsigned a = static_cast<unsigned>(
        prev1.to() * 32 + static_cast<int>(prev1.piece()) * 2 + (prev1.is_drop() ? 1 : 0));
    const unsigned b = static_cast<unsigned>(
        prev2.to() * 32 + static_cast<int>(prev2.piece()) * 2 + (prev2.is_drop() ? 1 : 0));
    return static_cast<std::size_t>((a * 0x9e3779b9U) ^ (b * 0x85ebca6bU)) & (kCorrSize - 1);
}

int SearchHistories::QuietContext::score(CompactMove move) const {
    const int fb = from_bucket(move);
    const int pt = static_cast<int>(move.piece());
    const int to = move.to();
    const std::size_t col =
        static_cast<std::size_t>(pt) * kSquareCount + static_cast<std::size_t>(to);
    int h = (*hist_c)[static_cast<std::size_t>(fb)][static_cast<std::size_t>(to)] +
            (*p2_c)[static_cast<std::size_t>(pt)][static_cast<std::size_t>(to)] / 2;
    if (ph_row) h += ph_row[col] / 2;
    if (c1_row) h += c1_row[col];
    if (c2_row) h += c2_row[col];
    if (c4_row) h += c4_row[col] / 2;
    if (lp_ply) h += (*lp_ply)[static_cast<std::size_t>(fb)][static_cast<std::size_t>(to)] * 2;
    return h;
}

SearchHistories::QuietContext SearchHistories::make_quiet_context(
    Color color, std::uint64_t pawn_key, int ply,
    CompactMove prev1, CompactMove prev2, CompactMove prev4) const {
    const std::size_t c = static_cast<std::size_t>(color);
    QuietContext ctx;
    ctx.hist_c = &history_[c];
    ctx.p2_c = &piece_to_history_[c];
    if (!pawn_history_.empty()) {
        const std::size_t pb = static_cast<std::size_t>(pawn_key & (kPawnHistBuckets - 1));
        ctx.ph_row = pawn_history_.data() + ((pb * 2 + c) * 15 * kSquareCount);
    }
    if (!continuation_.empty()) {
        if (prev1.is_valid()) {
            ctx.c1_row = continuation_.data() + cont_bucket(color, prev1) * kContRowStride;
        }
        if (prev2.is_valid()) {
            ctx.c2_row = followup_.data() + cont_bucket(color, prev2) * kContRowStride;
        }
        if (prev4.is_valid()) {
            ctx.c4_row = followup4_.data() + cont_bucket(color, prev4) * kContRowStride;
        }
    }
    if (ply >= 0 && ply < 4) {
        ctx.lp_ply = &low_ply_history_[c][static_cast<std::size_t>(ply)];
    }
    return ctx;
}

CompactMove SearchHistories::countermove(Color color, CompactMove prev_move) const {
    if (!prev_move.is_valid()) return CompactMove::none();
    return countermoves_[static_cast<std::size_t>(color)]
                        [static_cast<std::size_t>(prev_move.piece())]
                        [static_cast<std::size_t>(prev_move.to())];
}

void SearchHistories::record_countermove(Color color, CompactMove prev_move, CompactMove move) {
    if (!prev_move.is_valid()) return;
    countermoves_[static_cast<std::size_t>(color)]
                 [static_cast<std::size_t>(prev_move.piece())]
                 [static_cast<std::size_t>(prev_move.to())] = move;
}

int SearchHistories::quiet_score(Color color, std::uint64_t pawn_key, CompactMove move, int ply,
                                 CompactMove prev1, CompactMove prev2, CompactMove prev4) const {
    return make_quiet_context(color, pawn_key, ply, prev1, prev2, prev4).score(move);
}

void SearchHistories::record_quiet(Color color, std::uint64_t pawn_key, CompactMove move,
                                   int bonus, int ply,
                                   CompactMove prev1, CompactMove prev2, CompactMove prev4) {
    const std::size_t c = static_cast<std::size_t>(color);
    const std::size_t fb = static_cast<std::size_t>(from_bucket(move));
    const std::size_t pt = static_cast<std::size_t>(move.piece());
    const std::size_t to = static_cast<std::size_t>(move.to());

    int& h = history_[c][fb][to];
    h = gravity_update(h, bonus);
    std::int16_t& p2 = piece_to_history_[c][pt][to];
    p2 = static_cast<std::int16_t>(gravity_update(p2, bonus));

    if (!pawn_history_.empty()) {
        const std::size_t pb = static_cast<std::size_t>(pawn_key & (kPawnHistBuckets - 1));
        std::int16_t& ph = pawn_history_[((pb * 2 + c) * 15 + pt) * kSquareCount + to];
        ph = static_cast<std::int16_t>(gravity_update(ph, bonus));
    }
    if (ply >= 0 && ply < 4) {
        std::int16_t& lp = low_ply_history_[c][static_cast<std::size_t>(ply)][fb][to];
        lp = static_cast<std::int16_t>(gravity_update(lp, bonus));
    }
    if (!continuation_.empty()) {
        const std::size_t col = pt * kSquareCount + to;
        if (prev1.is_valid()) {
            std::int16_t& e = continuation_[cont_bucket(color, prev1) * kContRowStride + col];
            e = static_cast<std::int16_t>(gravity_update(e, bonus));
        }
        if (prev2.is_valid()) {
            std::int16_t& e = followup_[cont_bucket(color, prev2) * kContRowStride + col];
            e = static_cast<std::int16_t>(gravity_update(e, bonus));
        }
        if (prev4.is_valid()) {
            std::int16_t& e = followup4_[cont_bucket(color, prev4) * kContRowStride + col];
            e = static_cast<std::int16_t>(gravity_update(e, bonus));
        }
    }
}

int SearchHistories::capture_score(Color color, CompactMove move, int captured) const {
    if (captured == 0) return 0;
    return capture_history_[static_cast<std::size_t>(color)]
                           [static_cast<std::size_t>(move.piece())]
                           [static_cast<std::size_t>(move.to())]
                           [static_cast<std::size_t>(piece_type(captured))];
}

void SearchHistories::record_capture(Color color, CompactMove move, int captured, int bonus) {
    if (captured == 0) return;
    std::int16_t& entry = capture_history_[static_cast<std::size_t>(color)]
                                          [static_cast<std::size_t>(move.piece())]
                                          [static_cast<std::size_t>(move.to())]
                                          [static_cast<std::size_t>(piece_type(captured))];
    entry = static_cast<std::int16_t>(gravity_update(entry, bonus));
}

int SearchHistories::eval_correction(const Position& position, CompactMove prev1,
                                     CompactMove prev2, int max_corr) const {
    const std::size_t stm = static_cast<std::size_t>(position.side_to_move());
    const std::size_t p_idx = static_cast<std::size_t>(position.pawn_key()) & (kCorrSize - 1);
    const std::size_t nb_idx =
        static_cast<std::size_t>(position.non_pawn_key(Color::Black)) & (kCorrSize - 1);
    const std::size_t nw_idx =
        static_cast<std::size_t>(position.non_pawn_key(Color::White)) & (kCorrSize - 1);
    const int bk = position.find_king(Color::Black);
    const int wk = position.find_king(Color::White);
    const bool has_kings = bk >= 0 && wk >= 0;
    const bool has_cont = prev1.is_valid() && prev2.is_valid();

    int corr = pawn_corr_[stm][p_idx] * 6 +
               non_pawn_corr_[stm][0][nb_idx] * 5 +
               non_pawn_corr_[stm][1][nw_idx] * 5;
    if (has_kings) {
        corr += king_corr_[stm][static_cast<std::size_t>(bk * kSquareCount + wk)] * 6;
    }
    if (has_cont) {
        corr += cont_corr_[stm][cont_corr_index(prev1, prev2)] * 4;
    }
    return std::clamp(corr / 256, -max_corr, max_corr);
}

void SearchHistories::update_correction(const Position& position, CompactMove prev1,
                                        CompactMove prev2, int depth, int diff, int max_corr) {
    const std::size_t stm = static_cast<std::size_t>(position.side_to_move());
    const int clamped_diff = std::clamp(diff, -max_corr, max_corr);
    const int target = clamped_diff * 16;
    const int max_entry = max_corr * 16;
    const int weight = std::min(depth + 1, 16);
    const auto update_entry = [&](std::int16_t& entry) {
        const int next = (entry * (256 - weight) + target * weight) / 256;
        entry = static_cast<std::int16_t>(std::clamp(next, -max_entry, max_entry));
    };

    const std::size_t p_idx = static_cast<std::size_t>(position.pawn_key()) & (kCorrSize - 1);
    const std::size_t nb_idx =
        static_cast<std::size_t>(position.non_pawn_key(Color::Black)) & (kCorrSize - 1);
    const std::size_t nw_idx =
        static_cast<std::size_t>(position.non_pawn_key(Color::White)) & (kCorrSize - 1);
    update_entry(pawn_corr_[stm][p_idx]);
    update_entry(non_pawn_corr_[stm][0][nb_idx]);
    update_entry(non_pawn_corr_[stm][1][nw_idx]);

    const int bk = position.find_king(Color::Black);
    const int wk = position.find_king(Color::White);
    if (bk >= 0 && wk >= 0) {
        update_entry(king_corr_[stm][static_cast<std::size_t>(bk * kSquareCount + wk)]);
    }
    if (prev1.is_valid() && prev2.is_valid()) {
        update_entry(cont_corr_[stm][cont_corr_index(prev1, prev2)]);
    }
}

}  // namespace shogi

// NNUE 探索用遅延評価スタック（NnueEvalState）と Finny キャッシュ管理。
// ネットワーク本体（nnue.cpp）やファイル I/O（nnue_io.cpp）から探索木の状態管理を分離する。

#include "nnue.h"
#include "position.h"

#include <utility>

namespace shogi {

void NnueFinnyCache::reset(const NnueModel* model) {
    model_ptr = model;
    for (auto& side_entries : entries) {
        for (auto& entry : side_entries) entry.initialized = false;
    }
}

void NnueEvalState::allocate_for_l1(int l1_half) {
    const std::size_t max_slots = static_cast<std::size_t>(kMaxDepth) + 1;
    if (l1_half_ == l1_half && slots_.size() == max_slots && !stack_ft_.empty()) {
        return;
    }
    l1_half_ = l1_half;
    slots_.assign(max_slots, SlotMeta{});
    stack_ft_.allocate(max_slots * 2 * static_cast<std::size_t>(l1_half));
    stack_psqt_.allocate(max_slots * 2 * static_cast<std::size_t>(kNnueV3Buckets));
    finny_meta_.assign(2 * static_cast<std::size_t>(kNnueV3KingBuckets), NnueRefreshBoard{});
    finny_ft_.allocate(2 * static_cast<std::size_t>(kNnueV3KingBuckets) * static_cast<std::size_t>(l1_half));
    finny_psqt_.allocate(2 * static_cast<std::size_t>(kNnueV3KingBuckets) * static_cast<std::size_t>(kNnueV3Buckets));
}

void NnueEvalState::invalidate_all() {
    for (auto& slot : slots_) {
        slot.computed = {false, false};
        slot.is_null = false;
        slot.alias_ply = -1;
        slot.position_key = 0;
    }
    for (auto& fm : finny_meta_) {
        fm.initialized = false;
    }
}

void NnueEvalState::reset(std::shared_ptr<const NnueModel> model) {
    const std::uint32_t new_crc = model ? model->content_crc32() : 0U;
    const bool model_changed = (model_.get() != model.get()) || (model_crc32_ != new_crc);
    model_ = std::move(model);
    model_crc32_ = new_crc;
    if (!model_) {
        if (!slots_.empty()) invalidate_all();
        return;
    }
    const int new_l1 = model_->hidden_size();
    const bool resized = (l1_half_ != new_l1) || slots_.empty();
    allocate_for_l1(new_l1);
    if (model_changed || resized) {
        invalidate_all();
    }
}

void NnueEvalState::refresh(const Position& position, int ply) {
    SlotMeta& slot = slots_[static_cast<std::size_t>(ply)];
    for (const Color perspective : {Color::Black, Color::White}) {
        const int side = static_cast<int>(perspective);
        const int king = position.find_king(perspective);
        bool mirror = false;
        const int bucket = NnueModel::v3_king_bucket(king, perspective, mirror);
        NnueRefreshBoard& fm = finny_meta(side, bucket);
        model_->refresh_side_finny(position, perspective,
                                   slot_ft(ply, side), slot_psqt(ply, side),
                                   finny_ft(side, bucket), finny_psqt(side, bucket),
                                   fm);
        slot.king_square[side] = king;
        slot.computed[side] = true;
    }
    slot.is_null = false;
    slot.alias_ply = -1;
    slot.position_key = position.position_key();
}

void NnueEvalState::enter_root_child(const Position& root, const Position& child, const Move& move, int captured) {
    const SlotMeta& root_slot = slots_[0];
    if (!root_slot.computed[0] || !root_slot.computed[1] || root_slot.position_key != root.position_key()) {
        refresh(root, 0);
    }
    push_move(child, move, captured, 0);
}

void NnueEvalState::push_dirty(const DirtyPiece& dirty, int ply) {
    SlotMeta& dst = slots_[static_cast<std::size_t>(ply + 1)];
    dst.computed = {false, false};
    dst.is_null = false;
    dst.alias_ply = -1;
    dst.king_square = dirty.king_square;
    dst.position_key = dirty.position_key;
    dst.dirty = dirty;
}

void NnueEvalState::push_move(const Position& child, const Move& move, int captured, int ply) {
    push_dirty(NnueModel::make_dirty_piece(child, move, captured), ply);
}

void NnueEvalState::push_null(int ply) {
    const int src_ply = resolve_alias_ply(ply);
    const SlotMeta& src = slots_[static_cast<std::size_t>(src_ply)];
    SlotMeta& dst = slots_[static_cast<std::size_t>(ply + 1)];
    // 2 KiB コピーを省き、親の実スロットを直接エイリアス参照する。
    dst.computed = {false, false};
    dst.is_null = true;
    dst.alias_ply = src_ply;
    dst.king_square = src.king_square;
    dst.position_key = src.position_key;
}

int NnueEvalState::resolve_alias_ply(int ply) const {
    while (ply > 0 && slots_[static_cast<std::size_t>(ply)].is_null) {
        const int next = slots_[static_cast<std::size_t>(ply)].alias_ply;
        ply = (next >= 0 && next < ply) ? next : (ply - 1);
    }
    return ply;
}

void NnueEvalState::ensure_computed(const Position& position, int ply) {
    const int target = resolve_alias_ply(ply);
    // スタックプローブ（-fstack-clash-protection）や大規模ゼロ初期化を避けるため配列は未初期化に保つ。
    struct SidePlan {
        int chain[kMaxDepth + 1];
        int first_added[4];
        int first_removed[4];
        int chain_len;
        int cur;
        int first_n_add;
        int first_n_sub;
        bool skip;
        bool need_refresh;
    };
    SidePlan plans[2];

    for (int side = 0; side < 2; ++side) {
        SidePlan& plan = plans[side];
        plan.chain_len = 0;
        plan.cur = target;
        plan.first_n_add = 0;
        plan.first_n_sub = 0;
        plan.need_refresh = false;
        if (slots_[static_cast<std::size_t>(target)].computed[side]) {
            plan.skip = true;
            continue;
        }
        plan.skip = false;
        const Color perspective = static_cast<Color>(side);
        int cur = target;
        while (cur > 0 && !slots_[static_cast<std::size_t>(cur)].computed[side]) {
            const int prev = resolve_alias_ply(cur - 1);
            if (slots_[static_cast<std::size_t>(cur)].king_square[side] !=
                slots_[static_cast<std::size_t>(prev)].king_square[side]) {
                plan.need_refresh = true;
                break;
            }
            plan.chain[plan.chain_len++] = cur;
            cur = prev;
        }
        plan.cur = cur;
        if (!plan.need_refresh && slots_[static_cast<std::size_t>(cur)].computed[side] &&
            plan.chain_len > 0) {
            const int first_dst = plan.chain[plan.chain_len - 1];
            NnueModel::collect_dirty_delta(slots_[static_cast<std::size_t>(first_dst)].dirty,
                                           perspective, plan.first_added, plan.first_n_add,
                                           plan.first_removed, plan.first_n_sub);
        }
    }

    // side 0 の AVX2 演算を始める前に side 1 の先頭ステップ重み行を DRAM から先行プリフェッチする。
    if (!plans[1].skip && !plans[1].need_refresh &&
        slots_[static_cast<std::size_t>(plans[1].cur)].computed[1] && plans[1].chain_len > 0) {
        for (int k = 0; k < plans[1].first_n_add; ++k) model_->prefetch_feature(plans[1].first_added[k]);
        for (int k = 0; k < plans[1].first_n_sub; ++k) model_->prefetch_feature(plans[1].first_removed[k]);
    }

    for (int side = 0; side < 2; ++side) {
        const SidePlan& plan = plans[side];
        if (plan.skip) continue;
        const Color perspective = static_cast<Color>(side);
        if (plan.need_refresh || !slots_[static_cast<std::size_t>(plan.cur)].computed[side]) {
            const int king = position.find_king(perspective);
            bool mirror = false;
            const int bucket = NnueModel::v3_king_bucket(king, perspective, mirror);
            NnueRefreshBoard& fm = finny_meta(side, bucket);
            model_->refresh_side_finny(position, perspective,
                                       slot_ft(target, side), slot_psqt(target, side),
                                       finny_ft(side, bucket), finny_psqt(side, bucket),
                                       fm);
            slots_[static_cast<std::size_t>(target)].king_square[side] = king;
            slots_[static_cast<std::size_t>(target)].computed[side] = true;
            continue;
        }

        int src_idx = plan.cur;
        const int top = plan.chain_len - 1;
        int cur_added[4];
        int cur_removed[4];
        int cur_n_add = plan.first_n_add;
        int cur_n_sub = plan.first_n_sub;
        for (int k = 0; k < cur_n_add; ++k) cur_added[k] = plan.first_added[k];
        for (int k = 0; k < cur_n_sub; ++k) cur_removed[k] = plan.first_removed[k];

        for (int i = top; i >= 0; --i) {
            int next_added[4];
            int next_removed[4];
            int next_n_add = 0;
            int next_n_sub = 0;
            if (i > 0) {
                const int next_dst = plan.chain[i - 1];
                NnueModel::collect_dirty_delta(slots_[static_cast<std::size_t>(next_dst)].dirty,
                                               perspective, next_added, next_n_add,
                                               next_removed, next_n_sub);
                for (int k = 0; k < next_n_add; ++k) model_->prefetch_feature(next_added[k]);
                for (int k = 0; k < next_n_sub; ++k) model_->prefetch_feature(next_removed[k]);
            }
            const int dst_idx = plan.chain[i];
            model_->apply_delta_raw(slot_ft(src_idx, side), slot_psqt(src_idx, side),
                                    slot_ft(dst_idx, side), slot_psqt(dst_idx, side),
                                    cur_added, cur_n_add, cur_removed, cur_n_sub);
            slots_[static_cast<std::size_t>(dst_idx)].computed[side] = true;
            src_idx = dst_idx;
            if (i > 0) {
                cur_n_add = next_n_add;
                cur_n_sub = next_n_sub;
                for (int k = 0; k < cur_n_add; ++k) cur_added[k] = next_added[k];
                for (int k = 0; k < cur_n_sub; ++k) cur_removed[k] = next_removed[k];
            }
        }
    }
}

int NnueEvalState::evaluate(const Position& position, int ply) {
    const int target = resolve_alias_ply(ply);
    ensure_computed(position, target);
    return model_->evaluate_raw(position,
                                slot_ft(target, 0), slot_psqt(target, 0),
                                slot_ft(target, 1), slot_psqt(target, 1));
}

int NnueEvalState::evaluate_scalar(const Position& position, int ply) {
    const int target = resolve_alias_ply(ply);
    ensure_computed(position, target);
    return model_->evaluate_scalar_raw(position,
                                       slot_ft(target, 0), slot_psqt(target, 0),
                                       slot_ft(target, 1), slot_psqt(target, 1));
}

}  // namespace shogi

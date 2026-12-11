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
    finny_meta_.assign(2 * static_cast<std::size_t>(kNnueV3KingBuckets), FinnyMeta{});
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
        FinnyMeta& fm = finny_meta(side, bucket);
        model_->refresh_side_finny(position, perspective,
                                   slot_ft(ply, side), slot_psqt(ply, side),
                                   finny_ft(side, bucket), finny_psqt(side, bucket),
                                   fm.board, fm.hands, fm.initialized);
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
    for (int side = 0; side < 2; ++side) {
        if (slots_[static_cast<std::size_t>(target)].computed[side]) continue;
        const Color perspective = static_cast<Color>(side);

        // 計算済みの最も近い祖先まで遡る（null move は alias_ply でスキップ）。
        int chain[kMaxDepth + 1];
        int chain_len = 0;
        int cur = target;
        bool need_refresh = false;
        while (cur > 0 && !slots_[static_cast<std::size_t>(cur)].computed[side]) {
            const int prev = resolve_alias_ply(cur - 1);
            if (slots_[static_cast<std::size_t>(cur)].king_square[side] !=
                slots_[static_cast<std::size_t>(prev)].king_square[side]) {
                need_refresh = true;
                break;
            }
            chain[chain_len++] = cur;
            cur = prev;
        }
        if (need_refresh || !slots_[static_cast<std::size_t>(cur)].computed[side]) {
            const int king = position.find_king(perspective);
            bool mirror = false;
            const int bucket = NnueModel::v3_king_bucket(king, perspective, mirror);
            FinnyMeta& fm = finny_meta(side, bucket);
            model_->refresh_side_finny(position, perspective,
                                       slot_ft(target, side), slot_psqt(target, side),
                                       finny_ft(side, bucket), finny_psqt(side, bucket),
                                       fm.board, fm.hands, fm.initialized);
            slots_[static_cast<std::size_t>(target)].king_square[side] = king;
            slots_[static_cast<std::size_t>(target)].computed[side] = true;
            continue;
        }

        int src_idx = cur;
        for (int i = chain_len - 1; i >= 0; --i) {
            const int dst_idx = chain[i];
            int added[4];
            int removed[4];
            int n_add = 0;
            int n_sub = 0;
            NnueModel::collect_dirty_delta(slots_[static_cast<std::size_t>(dst_idx)].dirty,
                                           perspective, added, n_add, removed, n_sub);
            model_->apply_delta_raw(slot_ft(src_idx, side), slot_psqt(src_idx, side),
                                    slot_ft(dst_idx, side), slot_psqt(dst_idx, side),
                                    added, n_add, removed, n_sub);
            slots_[static_cast<std::size_t>(dst_idx)].computed[side] = true;
            src_idx = dst_idx;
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

// 証明数探索（df-pn）が使う表の実装。

#include "tsume_proof_table.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace shogi::tsume_proof {

namespace {

constexpr std::size_t kEvictSampleCount = 16;

std::size_t floor_power_of_two(std::size_t value, std::size_t min_slots) noexcept {
    std::size_t slots = min_slots;
    while (slots <= std::numeric_limits<std::size_t>::max() / 2 && slots * 2 <= value) {
        slots *= 2;
    }
    return slots;
}

}  // namespace

void Dependencies::add(std::uint64_t key, int depth) {
    shallowest = std::min(shallowest, depth);
    for (int i = 0; i < count; ++i) {
        if (keys[static_cast<std::size_t>(i)] == key) return;
    }
    if (count >= kMaxDependencies) {
        incomplete = true;
        return;
    }
    keys[static_cast<std::size_t>(count++)] = key;
}

void Dependencies::merge(const Dependencies& other) {
    incomplete |= other.incomplete;
    const int other_shallowest = other.shallowest;
    for (int i = 0; i < other.count; ++i) {
        add(other.keys[static_cast<std::size_t>(i)], other_shallowest);
    }
    shallowest = std::min(shallowest, other_shallowest);
}

// ---- ProofChainStore ----

void ProofChainStore::configure(std::size_t max_slots, std::size_t max_entries,
                                std::size_t initial_slots, std::size_t min_slots) {
    max_slots_ = floor_power_of_two(max_slots, min_slots);
    max_entries_ = std::max<std::size_t>(min_slots, max_entries);
    initial_slots_ = std::min(floor_power_of_two(initial_slots, min_slots), max_slots_);
}

void ProofChainStore::clear_keep_capacity() {
    if (heads_.capacity() > 0 && (heads_.size() > 0 || !entries_.empty())) {
        heads_.clear();
    }
    entries_.clear();
    boards_.clear();
    works_.clear();
    free_head_ = 0;
    live_count_ = 0;
    evict_cursor_ = 0;
    discarded_ = 0;
}

void ProofChainStore::reset() {
    heads_.reset(std::min(initial_slots_, max_slots_));
    entries_.clear();
    boards_.clear();
    works_.clear();
    free_head_ = 0;
    live_count_ = 0;
    evict_cursor_ = 0;
    discarded_ = 0;
}

void ProofChainStore::release() {
    heads_.release();
    std::vector<Proof>().swap(entries_);
    std::vector<std::uint64_t>().swap(boards_);
    std::vector<std::uint32_t>().swap(works_);
    free_head_ = 0;
    live_count_ = 0;
    evict_cursor_ = 0;
    discarded_ = 0;
}

std::uint64_t ProofChainStore::eviction_score(std::size_t pos) const noexcept {
    // 深い証明や大きい仕事量で得た証明を強く保護する
    return static_cast<std::uint64_t>(works_[pos]) +
           static_cast<std::uint64_t>(entries_[pos].length) * 4ULL;
}

void ProofChainStore::unlink_entry(std::uint64_t board, std::uint32_t target_idx) noexcept {
    std::uint32_t* head = heads_.find_mutable(board);
    if (head) {
        std::uint32_t* prev_next = head;
        while (*prev_next != 0) {
            if (*prev_next == target_idx) {
                *prev_next = entries_[target_idx - 1].next;
                break;
            }
            prev_next = &entries_[*prev_next - 1].next;
        }
        if (*head == 0) {
            heads_.erase(board);
        }
    }
    boards_[target_idx - 1] = 0;
    works_[target_idx - 1] = 0;
    entries_[target_idx - 1].next = free_head_;
    free_head_ = target_idx;
    if (live_count_ > 0) --live_count_;
    ++discarded_;
}

bool ProofChainStore::evict_one_entry(std::uint64_t protect_board) noexcept {
    const std::size_t n = entries_.size();
    if (n == 0 || live_count_ == 0) return false;
    std::size_t victim_pos = n;
    std::uint64_t victim_score = std::numeric_limits<std::uint64_t>::max();
    std::size_t fallback_pos = n;
    std::uint64_t fallback_score = std::numeric_limits<std::uint64_t>::max();

    const std::size_t step = (n > kEvictSampleCount) ? (n / kEvictSampleCount) : 1;
    std::size_t cursor = evict_cursor_ % n;
    evict_cursor_ = (evict_cursor_ + 1) % n;

    const std::size_t probes = std::min<std::size_t>(n, kEvictSampleCount * 2);
    std::size_t sampled = 0;
    for (std::size_t p = 0; p < probes && sampled < kEvictSampleCount; ++p) {
        const std::uint64_t b = boards_[cursor];
        if (b != 0) {
            ++sampled;
            const std::uint64_t sc = eviction_score(cursor);
            if (b != protect_board) {
                if (sc < victim_score) {
                    victim_score = sc;
                    victim_pos = cursor;
                }
            } else if (sc < fallback_score) {
                fallback_score = sc;
                fallback_pos = cursor;
            }
        }
        cursor += step;
        if (cursor >= n) cursor -= n;
    }
    if (victim_pos == n) victim_pos = fallback_pos;
    if (victim_pos == n) {
        for (std::size_t i = 0; i < n; ++i) {
            if (boards_[i] != 0) {
                victim_pos = i;
                break;
            }
        }
    }
    if (victim_pos == n) return false;
    unlink_entry(boards_[victim_pos], static_cast<std::uint32_t>(victim_pos + 1));
    return true;
}

bool ProofChainStore::evict_one_chain() noexcept {
    const std::size_t n = entries_.size();
    if (n == 0 || live_count_ == 0) {
        heads_.clear();
        return false;
    }
    std::size_t victim_pos = n;
    std::uint64_t victim_score = std::numeric_limits<std::uint64_t>::max();
    const std::size_t step = (n > kEvictSampleCount) ? (n / kEvictSampleCount) : 1;
    std::size_t cursor = evict_cursor_ % n;
    evict_cursor_ = (evict_cursor_ + 1) % n;

    const std::size_t probes = std::min<std::size_t>(n, kEvictSampleCount * 2);
    std::size_t sampled = 0;
    for (std::size_t p = 0; p < probes && sampled < kEvictSampleCount; ++p) {
        if (boards_[cursor] != 0) {
            ++sampled;
            const std::uint64_t sc = eviction_score(cursor);
            if (sc < victim_score) {
                victim_score = sc;
                victim_pos = cursor;
            }
        }
        cursor += step;
        if (cursor >= n) cursor -= n;
    }
    if (victim_pos == n) {
        for (std::size_t i = 0; i < n; ++i) {
            if (boards_[i] != 0) {
                victim_pos = i;
                break;
            }
        }
    }
    if (victim_pos == n) return false;

    const std::uint64_t victim_board = boards_[victim_pos];
    std::uint32_t* head = heads_.find_mutable(victim_board);
    if (head) {
        std::uint32_t idx = *head;
        while (idx != 0) {
            const std::uint32_t next = entries_[idx - 1].next;
            boards_[idx - 1] = 0;
            works_[idx - 1] = 0;
            entries_[idx - 1].next = free_head_;
            free_head_ = idx;
            if (live_count_ > 0) --live_count_;
            ++discarded_;
            idx = next;
        }
        heads_.erase(victim_board);
        return true;
    }
    return false;
}

const Proof* ProofChainStore::find(const Site& site, int remaining) const noexcept {
    if (live_count_ == 0) return nullptr;
    const std::uint32_t* head = heads_.find(site.board);
    if (!head) return nullptr;
    const Proof* best = nullptr;
    for (std::uint32_t index = *head; index != 0;) {
        const Proof& proof = entries_[index - 1];
        if (static_cast<int>(proof.length) <= remaining && site.hand.covers(proof.hand) &&
            (!best || proof.length < best->length)) {
            best = &proof;
        }
        index = proof.next;
    }
    return best;
}

bool ProofChainStore::store(const Site& site, Hand proof_hand, int length, std::uint64_t work,
                            bool* stored_new) {
    if (stored_new) *stored_new = false;
    if (heads_.capacity() == 0) {
        try {
            heads_.reset(std::min(initial_slots_, max_slots_));
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
    std::uint32_t* head = heads_.obtain(site.board, max_slots_);
    if (!head) {
        if (!evict_one_chain()) return false;
        head = heads_.obtain(site.board, max_slots_);
        if (!head) return false;
    }
    const auto value = static_cast<std::uint16_t>(length);
    const std::uint32_t work_sat = saturated(work, kInfinite);

    // チェイン全体を走査し、既知優越があれば終了、被支配エントリは先頭1件を置換し残りのゾンビを全て除去
    std::uint32_t* prev_next = head;
    std::uint32_t replaced_idx = 0;
    while (*prev_next != 0) {
        const std::uint32_t idx = *prev_next;
        Proof& proof = entries_[idx - 1];
        if (replaced_idx == 0 && proof_hand.covers(proof.hand) && proof.length <= value) {
            works_[idx - 1] = std::max(works_[idx - 1], work_sat);
            return true;
        }
        if (proof.hand.covers(proof_hand) && value <= proof.length) {
            if (replaced_idx == 0) {
                proof.hand = proof_hand;
                proof.length = value;
                works_[idx - 1] = std::max(works_[idx - 1], work_sat);
                replaced_idx = idx;
                prev_next = &proof.next;
            } else {
                *prev_next = proof.next;
                boards_[idx - 1] = 0;
                works_[idx - 1] = 0;
                proof.next = free_head_;
                free_head_ = idx;
                --live_count_;
            }
            continue;
        }
        prev_next = &proof.next;
    }
    if (replaced_idx != 0) {
        if (stored_new) *stored_new = true;
        return true;
    }

    if (free_head_ == 0 && entries_.size() >= max_entries_) {
        if (!evict_one_entry(site.board)) return false;
        // evict_one_entry 内で heads_.erase が起き得るため head を再取得する
        head = heads_.obtain(site.board, max_slots_);
        if (!head) {
            if (!evict_one_chain()) return false;
            head = heads_.obtain(site.board, max_slots_);
            if (!head) return false;
        }
    }

    std::uint32_t new_idx = 0;
    if (free_head_ != 0) {
        new_idx = free_head_;
        free_head_ = entries_[new_idx - 1].next;
        entries_[new_idx - 1] = Proof{proof_hand, value, *head};
        boards_[new_idx - 1] = site.board;
        works_[new_idx - 1] = work_sat;
    } else {
        try {
            entries_.push_back(Proof{proof_hand, value, *head});
            boards_.push_back(site.board);
            works_.push_back(work_sat);
        } catch (const std::bad_alloc&) {
            const std::size_t n = std::min({entries_.size(), boards_.size(), works_.size()});
            entries_.resize(n);
            boards_.resize(n);
            works_.resize(n);
            return false;
        }
        new_idx = static_cast<std::uint32_t>(entries_.size());
    }
    *head = new_idx;
    ++live_count_;
    if (stored_new) *stored_new = true;
    return true;
}

// ---- RefutationChainStore ----

void RefutationChainStore::configure(std::size_t max_slots, std::size_t max_entries,
                                     std::size_t initial_slots, std::size_t min_slots) {
    max_slots_ = floor_power_of_two(max_slots, min_slots);
    max_entries_ = std::max<std::size_t>(min_slots, max_entries);
    initial_slots_ = std::min(floor_power_of_two(initial_slots, min_slots), max_slots_);
}

void RefutationChainStore::clear_keep_capacity() {
    if (heads_.capacity() > 0 && (heads_.size() > 0 || !entries_.empty())) {
        heads_.clear();
    }
    entries_.clear();
    boards_.clear();
    works_.clear();
    free_head_ = 0;
    live_count_ = 0;
    evict_cursor_ = 0;
    discarded_ = 0;
}

void RefutationChainStore::reset() {
    heads_.reset(std::min(initial_slots_, max_slots_));
    entries_.clear();
    boards_.clear();
    works_.clear();
    free_head_ = 0;
    live_count_ = 0;
    evict_cursor_ = 0;
    discarded_ = 0;
}

void RefutationChainStore::release() {
    heads_.release();
    std::vector<Refutation>().swap(entries_);
    std::vector<std::uint64_t>().swap(boards_);
    std::vector<std::uint32_t>().swap(works_);
    free_head_ = 0;
    live_count_ = 0;
    evict_cursor_ = 0;
    discarded_ = 0;
}

std::uint64_t RefutationChainStore::eviction_score(std::size_t pos) const noexcept {
    return static_cast<std::uint64_t>(works_[pos]) +
           (entries_[pos].valid_up_to == kRefutedAlways ? 64ULL : 0ULL);
}

void RefutationChainStore::unlink_entry(std::uint64_t board, std::uint32_t target_idx) noexcept {
    std::uint32_t* head = heads_.find_mutable(board);
    if (head) {
        std::uint32_t* prev_next = head;
        while (*prev_next != 0) {
            if (*prev_next == target_idx) {
                *prev_next = entries_[target_idx - 1].next;
                break;
            }
            prev_next = &entries_[*prev_next - 1].next;
        }
        if (*head == 0) {
            heads_.erase(board);
        }
    }
    boards_[target_idx - 1] = 0;
    works_[target_idx - 1] = 0;
    entries_[target_idx - 1].next = free_head_;
    free_head_ = target_idx;
    if (live_count_ > 0) --live_count_;
    ++discarded_;
}

bool RefutationChainStore::evict_one_entry(std::uint64_t protect_board) noexcept {
    const std::size_t n = entries_.size();
    if (n == 0 || live_count_ == 0) return false;
    std::size_t victim_pos = n;
    std::uint64_t victim_score = std::numeric_limits<std::uint64_t>::max();
    std::size_t fallback_pos = n;
    std::uint64_t fallback_score = std::numeric_limits<std::uint64_t>::max();

    const std::size_t step = (n > kEvictSampleCount) ? (n / kEvictSampleCount) : 1;
    std::size_t cursor = evict_cursor_ % n;
    evict_cursor_ = (evict_cursor_ + 1) % n;

    const std::size_t probes = std::min<std::size_t>(n, kEvictSampleCount * 2);
    std::size_t sampled = 0;
    for (std::size_t p = 0; p < probes && sampled < kEvictSampleCount; ++p) {
        const std::uint64_t b = boards_[cursor];
        if (b != 0) {
            ++sampled;
            const std::uint64_t sc = eviction_score(cursor);
            if (b != protect_board) {
                if (sc < victim_score) {
                    victim_score = sc;
                    victim_pos = cursor;
                }
            } else if (sc < fallback_score) {
                fallback_score = sc;
                fallback_pos = cursor;
            }
        }
        cursor += step;
        if (cursor >= n) cursor -= n;
    }
    if (victim_pos == n) victim_pos = fallback_pos;
    if (victim_pos == n) {
        for (std::size_t i = 0; i < n; ++i) {
            if (boards_[i] != 0) {
                victim_pos = i;
                break;
            }
        }
    }
    if (victim_pos == n) return false;
    unlink_entry(boards_[victim_pos], static_cast<std::uint32_t>(victim_pos + 1));
    return true;
}

bool RefutationChainStore::evict_one_chain() noexcept {
    const std::size_t n = entries_.size();
    if (n == 0 || live_count_ == 0) {
        heads_.clear();
        return false;
    }
    std::size_t victim_pos = n;
    std::uint64_t victim_score = std::numeric_limits<std::uint64_t>::max();
    const std::size_t step = (n > kEvictSampleCount) ? (n / kEvictSampleCount) : 1;
    std::size_t cursor = evict_cursor_ % n;
    evict_cursor_ = (evict_cursor_ + 1) % n;

    const std::size_t probes = std::min<std::size_t>(n, kEvictSampleCount * 2);
    std::size_t sampled = 0;
    for (std::size_t p = 0; p < probes && sampled < kEvictSampleCount; ++p) {
        if (boards_[cursor] != 0) {
            ++sampled;
            const std::uint64_t sc = eviction_score(cursor);
            if (sc < victim_score) {
                victim_score = sc;
                victim_pos = cursor;
            }
        }
        cursor += step;
        if (cursor >= n) cursor -= n;
    }
    if (victim_pos == n) {
        for (std::size_t i = 0; i < n; ++i) {
            if (boards_[i] != 0) {
                victim_pos = i;
                break;
            }
        }
    }
    if (victim_pos == n) return false;

    const std::uint64_t victim_board = boards_[victim_pos];
    std::uint32_t* head = heads_.find_mutable(victim_board);
    if (head) {
        std::uint32_t idx = *head;
        while (idx != 0) {
            const std::uint32_t next = entries_[idx - 1].next;
            boards_[idx - 1] = 0;
            works_[idx - 1] = 0;
            entries_[idx - 1].next = free_head_;
            free_head_ = idx;
            if (live_count_ > 0) --live_count_;
            ++discarded_;
            idx = next;
        }
        heads_.erase(victim_board);
        return true;
    }
    return false;
}

const Refutation* RefutationChainStore::find(const Site& site, int remaining) const noexcept {
    if (live_count_ == 0) return nullptr;
    const std::uint32_t* head = heads_.find(site.board);
    if (!head) return nullptr;
    const Refutation* best = nullptr;
    for (std::uint32_t index = *head; index != 0;) {
        const Refutation& entry = entries_[index - 1];
        const bool always = entry.valid_up_to == kRefutedAlways;
        if ((always || static_cast<int>(entry.valid_up_to) >= remaining) &&
            entry.hand.covers(site.hand)) {
            if (always) return &entry;
            best = &entry;
        }
        index = entry.next;
    }
    return best;
}

bool RefutationChainStore::store(const Site& site, Hand disproof_hand, bool limited, int remaining,
                                 std::uint64_t work, bool* stored_new) {
    if (stored_new) *stored_new = false;
    if (heads_.capacity() == 0) {
        try {
            heads_.reset(std::min(initial_slots_, max_slots_));
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
    const std::uint16_t valid =
        limited ? static_cast<std::uint16_t>(
                      std::clamp(remaining, 0, static_cast<int>(kRefutedAlways) - 1))
                : kRefutedAlways;
    const std::uint32_t work_sat = saturated(work, kInfinite);

    std::uint32_t* head = heads_.obtain(site.board, max_slots_);
    if (!head) {
        if (!evict_one_chain()) return false;
        head = heads_.obtain(site.board, max_slots_);
        if (!head) return false;
    }

    std::uint32_t* prev_next = head;
    std::uint32_t replaced_idx = 0;
    while (*prev_next != 0) {
        const std::uint32_t idx = *prev_next;
        Refutation& entry = entries_[idx - 1];
        if (replaced_idx == 0 && entry.hand.covers(disproof_hand) && entry.valid_up_to >= valid) {
            works_[idx - 1] = std::max(works_[idx - 1], work_sat);
            return true;
        }
        if (disproof_hand.covers(entry.hand) && valid >= entry.valid_up_to) {
            if (replaced_idx == 0) {
                entry.hand = disproof_hand;
                entry.valid_up_to = valid;
                works_[idx - 1] = std::max(works_[idx - 1], work_sat);
                replaced_idx = idx;
                prev_next = &entry.next;
            } else {
                *prev_next = entry.next;
                boards_[idx - 1] = 0;
                works_[idx - 1] = 0;
                entry.next = free_head_;
                free_head_ = idx;
                --live_count_;
            }
            continue;
        }
        prev_next = &entry.next;
    }
    if (replaced_idx != 0) {
        if (stored_new) *stored_new = true;
        return true;
    }

    if (free_head_ == 0 && entries_.size() >= max_entries_) {
        if (!evict_one_entry(site.board)) return false;
        head = heads_.obtain(site.board, max_slots_);
        if (!head) {
            if (!evict_one_chain()) return false;
            head = heads_.obtain(site.board, max_slots_);
            if (!head) return false;
        }
    }

    std::uint32_t new_idx = 0;
    if (free_head_ != 0) {
        new_idx = free_head_;
        free_head_ = entries_[new_idx - 1].next;
        entries_[new_idx - 1] = Refutation{disproof_hand, valid, *head};
        boards_[new_idx - 1] = site.board;
        works_[new_idx - 1] = work_sat;
    } else {
        try {
            entries_.push_back(Refutation{disproof_hand, valid, *head});
            boards_.push_back(site.board);
            works_.push_back(work_sat);
        } catch (const std::bad_alloc&) {
            const std::size_t n = std::min({entries_.size(), boards_.size(), works_.size()});
            entries_.resize(n);
            boards_.resize(n);
            works_.resize(n);
            return false;
        }
        new_idx = static_cast<std::uint32_t>(entries_.size());
    }
    *head = new_idx;
    ++live_count_;
    if (stored_new) *stored_new = true;
    return true;
}

// ---- EstimateTable ----

void EstimateTable::set_max_buckets(std::size_t max_buckets) {
    max_buckets_ = floor_power_of_two(max_buckets, kMinSlots);
}

void EstimateTable::prepare(std::size_t initial_buckets) {
    const std::size_t init_size =
        std::min(floor_power_of_two(initial_buckets, kMinSlots), max_buckets_);
    if (buckets_.empty() || buckets_.size() > max_buckets_) {
        std::vector<Bucket>().swap(buckets_);
        buckets_.assign(init_size, Bucket{});
        generation_ = 1;
        prev_gen_ = 0;
        used_ = 0;
        evict_cursor_ = 0;
        return;
    }
    clear(false);
}

void EstimateTable::clear(bool keep_prev_valid) {
    if (buckets_.empty()) {
        prepare();
        return;
    }
    const std::uint32_t old_gen = generation_;
    used_ = 0;
    if (generation_ == std::numeric_limits<std::uint32_t>::max()) {
        for (Bucket& bucket : buckets_) bucket.gens.fill(0);
        generation_ = 1;
        prev_gen_ = 0;
    } else {
        ++generation_;
        prev_gen_ = keep_prev_valid ? old_gen : 0;
    }
}

const Numbers* EstimateTable::find(std::uint64_t key) const noexcept {
    if (buckets_.empty() || used_ == 0) return nullptr;
    const Bucket& bucket = buckets_[static_cast<std::size_t>(key) & (buckets_.size() - 1)];
    for (std::size_t w = 0; w < kWays; ++w) {
        if (bucket.gens[w] == generation_ && bucket.keys[w] == key) return &bucket.values[w];
    }
    return nullptr;
}

const Numbers* EstimateTable::find_or_prev(std::uint64_t key, bool& is_prev) const noexcept {
    is_prev = false;
    if (buckets_.empty() || (used_ == 0 && prev_gen_ == 0)) return nullptr;
    const Bucket& bucket = buckets_[static_cast<std::size_t>(key) & (buckets_.size() - 1)];
    const Numbers* prev_hit = nullptr;
    for (std::size_t w = 0; w < kWays; ++w) {
        if (bucket.keys[w] == key) {
            if (bucket.gens[w] == generation_) return &bucket.values[w];
            if (prev_gen_ != 0 && bucket.gens[w] == prev_gen_) prev_hit = &bucket.values[w];
        }
    }
    if (prev_hit) is_prev = true;
    return prev_hit;
}

void EstimateTable::grow() {
    std::vector<Bucket> next;
    try {
        next.assign(buckets_.size() * 2, Bucket{});
    } catch (const std::bad_alloc&) {
        max_buckets_ = buckets_.size();
        return;
    }
    std::vector<Bucket> old = std::move(buckets_);
    buckets_ = std::move(next);
    const std::size_t mask = buckets_.size() - 1;
    const std::uint32_t gen = generation_;
    used_ = 0;
    prev_gen_ = 0;
    for (const Bucket& src : old) {
        for (std::size_t w = 0; w < kWays; ++w) {
            if (src.gens[w] != gen) continue;
            Bucket& dst = buckets_[static_cast<std::size_t>(src.keys[w]) & mask];
            for (std::size_t dw = 0; dw < kWays; ++dw) {
                if (dst.gens[dw] != gen) {
                    dst.keys[dw] = src.keys[w];
                    dst.values[dw] = src.values[w];
                    dst.gens[dw] = gen;
                    ++used_;
                    break;
                }
            }
        }
    }
}

void EstimateTable::store(std::uint64_t key, Numbers numbers) {
    if (buckets_.empty()) prepare();
    const std::size_t capacity = buckets_.size() * kWays;
    if (buckets_.size() < max_buckets_ && (used_ + 1) * 10 > capacity * 7) {
        grow();
    }
    Bucket& bucket = buckets_[static_cast<std::size_t>(key) & (buckets_.size() - 1)];
    std::size_t empty_way = kWays;
    for (std::size_t w = 0; w < kWays; ++w) {
        if (bucket.gens[w] == generation_) {
            if (bucket.keys[w] == key) {
                bucket.values[w] = numbers;
                return;
            }
        } else if (empty_way == kWays) {
            empty_way = w;
        }
    }
    if (empty_way < kWays) {
        bucket.keys[empty_way] = key;
        bucket.values[empty_way] = numbers;
        bucket.gens[empty_way] = generation_;
        ++used_;
        return;
    }
    // 番地の 4 件がどれも今の世代: 詰みと仮定した見積もり（pn == 0）を避けて、手間の小さいものを置き換える
    const std::size_t start = (evict_cursor_++) & (kWays - 1);
    std::size_t victim = start;
    std::uint64_t min_effort = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < kWays; ++i) {
        const std::size_t w = (start + i) & (kWays - 1);
        const Numbers& v = bucket.values[w];
        if (v.pn == 0) continue;
        const std::uint64_t effort = static_cast<std::uint64_t>(v.pn) + static_cast<std::uint64_t>(v.dn);
        if (effort < min_effort) {
            min_effort = effort;
            victim = w;
        }
    }
    bucket.keys[victim] = key;
    bucket.values[victim] = numbers;
    bucket.gens[victim] = generation_;
}

// ---- PathDisproofTable ----

void PathDisproofTable::set_max_slots(std::size_t max_slots) {
    max_slots_ = floor_power_of_two(max_slots, kMinSlots);
}

void PathDisproofTable::prepare(std::size_t initial_slots) {
    const std::size_t init_size =
        std::min(floor_power_of_two(initial_slots, kMinSlots), max_slots_);
    if (slots_.empty() || slots_.size() > max_slots_) {
        std::vector<Slot>().swap(slots_);
        slots_.assign(init_size, Slot{});
        generation_ = 1;
        used_ = 0;
        return;
    }
    clear();
}

void PathDisproofTable::clear() {
    if (slots_.empty()) {
        prepare();
        return;
    }
    if (used_ == 0) return;
    used_ = 0;
    if (generation_ == std::numeric_limits<std::uint32_t>::max()) {
        for (Slot& slot : slots_) slot.gen = 0;
        generation_ = 1;
    } else {
        ++generation_;
    }
}

const PathDisproof* PathDisproofTable::find(std::uint64_t key) const noexcept {
    if (used_ == 0 || slots_.empty()) return nullptr;
    const std::size_t mask = slots_.size() - 1;
    for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
        const Slot& slot = slots_[i];
        if (slot.gen != generation_) return nullptr;
        if (slot.key == key) return &slot.value;
    }
}

void PathDisproofTable::grow() {
    std::vector<Slot> next;
    try {
        next.assign(slots_.size() * 2, Slot{});
    } catch (const std::bad_alloc&) {
        max_slots_ = slots_.size();
        clear();
        return;
    }
    std::vector<Slot> old = std::move(slots_);
    slots_ = std::move(next);
    const std::uint32_t gen = generation_;
    used_ = 0;
    for (const Slot& slot : old) {
        if (slot.gen == gen) insert_in_current(slot.key, slot.value);
    }
}

void PathDisproofTable::insert_in_current(std::uint64_t key, const PathDisproof& entry) {
    const std::size_t mask = slots_.size() - 1;
    for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
        Slot& slot = slots_[i];
        if (slot.gen != generation_) {
            slot.key = key;
            slot.value = entry;
            slot.gen = generation_;
            ++used_;
            return;
        }
        if (slot.key == key) {
            slot.value = entry;
            return;
        }
    }
}

void PathDisproofTable::store(std::uint64_t key, const PathDisproof& entry) {
    if (slots_.empty()) prepare();
    if ((used_ + 1) * 10 > slots_.size() * 7) {
        if (slots_.size() < max_slots_) {
            grow();
        } else {
            // 覚えは探索を速くするだけなので、上限に達したら世代を進めて空にする
            clear();
        }
    }
    insert_in_current(key, entry);
}

// ---- ProofTable ----

ProofTable::ProofTable(std::size_t verdict_slots, std::size_t initial_slots,
                       std::size_t initial_estimate_buckets,
                       std::size_t initial_path_disproof_slots) {
    set_verdict_slots(verdict_slots);
    set_initial_sizes(initial_slots, initial_estimate_buckets, initial_path_disproof_slots);
}

void ProofTable::set_verdict_slots(std::size_t verdict_slots) {
    verdict_slots_ = floor_power_of_two(verdict_slots, kMinSlots);
    if (!refutation_limits_explicit_) {
        max_refutation_slots_ = verdict_slots_;
        max_refutations_ = verdict_slots_;
    }
    initialized_ = false;
}

void ProofTable::set_proof_limits(std::size_t max_proof_slots, std::size_t max_proofs) {
    max_proof_slots_ = floor_power_of_two(max_proof_slots, kMinSlots);
    max_proofs_ = std::max<std::size_t>(kMinSlots, max_proofs);
    initialized_ = false;
}

void ProofTable::set_refutation_limits(std::size_t max_refutation_slots, std::size_t max_refutations) {
    max_refutation_slots_ = floor_power_of_two(max_refutation_slots, kMinSlots);
    max_refutations_ = std::max<std::size_t>(kMinSlots, max_refutations);
    refutation_limits_explicit_ = true;
    initialized_ = false;
}

void ProofTable::set_estimate_max_buckets(std::size_t max_buckets) {
    estimates_.set_max_buckets(max_buckets);
    initialized_ = false;
}

void ProofTable::set_path_disproof_max_slots(std::size_t max_slots) {
    path_disproofs_.set_max_slots(max_slots);
    initialized_ = false;
}

void ProofTable::set_initial_sizes(std::size_t initial_slots, std::size_t initial_estimate_buckets,
                                   std::size_t initial_path_disproof_slots) {
    initial_slots_ = floor_power_of_two(initial_slots, kMinSlots);
    initial_estimate_buckets_ = floor_power_of_two(initial_estimate_buckets, kMinSlots);
    initial_path_disproof_slots_ = floor_power_of_two(initial_path_disproof_slots, kMinSlots);
    initialized_ = false;
}

void ProofTable::set_local_conclusions_enabled(bool enabled) {
    local_conclusions_enabled_ = enabled;
    if (!enabled) {
        proofs_.release();
        refutations_.release();
    }
    initialized_ = false;
}

void ProofTable::begin_search(bool keep_conclusions) {
    // 仮定詰み表（verdicts_）は深さ 4096 超過時にのみオンデマンド確保する（通常は 0 バイト）
    if (verdicts_.size() > 0) verdicts_.clear();
    if (!initialized_ || !keep_conclusions) {
        verdict_discarded_ = 0;
        if (local_conclusions_enabled_) {
            proofs_.configure(max_proof_slots_, max_proofs_, initial_slots_);
            proofs_.reset();
            refutations_.configure(max_refutation_slots_, max_refutations_, initial_slots_);
            refutations_.reset();
        } else {
            proofs_.release();
            refutations_.release();
        }
        initialized_ = true;
    }
    estimates_.prepare(initial_estimate_buckets_);
    path_disproofs_.prepare(initial_path_disproof_slots_);
}

void ProofTable::begin_run(bool keep_prev_estimates_valid) {
    estimates_.clear(keep_prev_estimates_valid);
    on_path_.clear();
    path_disproofs_.clear();
}

std::uint64_t ProofTable::estimate_key(std::uint64_t key, int depth) noexcept {
    const std::uint64_t mixed = key ^ ((static_cast<std::uint64_t>(depth) + 1) * 0x9E3779B97F4A7C15ULL);
    return mixed == 0 ? 1 : mixed;
}

const Proof* ProofTable::find_proof(const Site& site, int remaining) const noexcept {
    return proofs_.find(site, remaining);
}

bool ProofTable::store_proof(const Site& site, Hand proof_hand, int length, bool* stored_new,
                             std::uint64_t work) {
    return proofs_.store(site, proof_hand, length, work, stored_new);
}

const Refutation* ProofTable::find_refutation(const Site& site, int remaining) const noexcept {
    return refutations_.find(site, remaining);
}

bool ProofTable::store_refutation(const Site& site, Hand disproof_hand, bool limited, int remaining,
                                  std::uint64_t work, bool* stored_new) {
    return refutations_.store(site, disproof_hand, limited, remaining, work, stored_new);
}

Verdict* ProofTable::obtain_verdict(std::uint64_t key) {
    if (verdicts_.capacity() == 0) {
        try {
            verdicts_.reset(std::min<std::size_t>({initial_slots_, verdict_slots_, std::size_t{1} << 12}));
        } catch (const std::bad_alloc&) {
            return nullptr;
        }
    }
    if (Verdict* verdict = verdicts_.obtain(key, verdict_slots_)) return verdict;
    // オンデマンド仮定詰み表が一杯: 仕事量の少ない半分を退避する
    std::vector<std::uint32_t> works;
    works.reserve(verdicts_.size());
    verdicts_.for_each([&works](const Verdict& verdict) { works.push_back(verdict.work); });
    const auto middle = works.begin() + static_cast<std::ptrdiff_t>(works.size() / 2);
    std::nth_element(works.begin(), middle, works.end());
    const std::uint32_t threshold = works.empty() ? 0 : *middle;
    const std::size_t before = verdicts_.size();
    verdicts_.retain([threshold](const Verdict& verdict) { return verdict.work > threshold; });
    verdict_discarded_ += before - verdicts_.size();
    return verdicts_.obtain(key, verdict_slots_);
}

bool ProofTable::store_assumed_mate(std::uint64_t key, std::uint64_t work) {
    Verdict* verdict = obtain_verdict(key);
    if (!verdict) return false;
    verdict->assumed_mate = true;
    verdict->work = std::max(verdict->work, saturated(work, kInfinite));
    return true;
}

const Numbers* ProofTable::find_estimate(std::uint64_t key, int depth) const noexcept {
    return estimates_.find(estimate_key(key, depth));
}

const Numbers* ProofTable::find_estimate_or_prev(std::uint64_t key, int depth, bool& is_prev) const noexcept {
    return estimates_.find_or_prev(estimate_key(key, depth), is_prev);
}

void ProofTable::store_estimate(std::uint64_t key, int depth, Numbers numbers) {
    estimates_.store(estimate_key(key, depth), numbers);
}

bool ProofTable::recall_path_disproof(std::uint64_t key, int remaining, Disproof& disproof) const {
    const PathDisproof* found = path_disproofs_.find(key);
    if (!found || found->valid_up_to < remaining) return false;
    Dependencies current;
    for (int i = 0; i < found->dependencies.count; ++i) {
        const std::uint64_t dependency = found->dependencies.keys[static_cast<std::size_t>(i)];
        const int* on_path = on_path_.find(dependency);
        if (!on_path) return false;  // 頼っている局面が今の手順に無い: この覚えは使えない
        current.add(dependency, *on_path);
    }
    disproof.dependencies = current;
    disproof.limited = found->valid_up_to != kUnlimited;
    return true;
}

void ProofTable::remember_path_disproof(std::uint64_t key, const Dependencies& dependencies,
                                        int valid_up_to) {
    path_disproofs_.store(key, PathDisproof{dependencies, valid_up_to});
}

int ProofTable::local_estimate_hashfull_permille() const noexcept {
    const std::size_t cap = estimates_.max_capacity();
    if (cap == 0) return 0;
    const std::size_t permille = (estimates_.used() * 1000ULL) / cap;
    return static_cast<int>(std::min<std::size_t>(permille, 1000));
}

int ProofTable::hashfull_permille() const noexcept {
    auto ratio = [](std::size_t used, std::size_t cap) -> int {
        if (cap == 0) return 0;
        const std::size_t permille = (used * 1000ULL) / cap;
        return static_cast<int>(std::min<std::size_t>(permille, 1000));
    };
    const int est_load = local_estimate_hashfull_permille();
    if (!local_conclusions_enabled_) return est_load;
    const int proof_load = ratio(proofs_.live_count(), max_proofs_);
    const int ref_load = ratio(refutations_.live_count(), max_refutations_);
    return std::max({proof_load, ref_load, est_load});
}

}  // namespace shogi::tsume_proof

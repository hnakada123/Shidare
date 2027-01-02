#pragma once

// 証明数探索（df-pn。tsume_dfpn.h）が使う表: 詰みの結論（証明駒つき）、局面ごとの不詰の結論、
// 見積もり（証明数・反証数）、今の手順の上の局面、手順に頼る不詰の覚え。

#include "tsume_proof_types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

namespace shogi::tsume_proof {

// 開番地法の表（後方シフト削除＋インプレース Bloom 印つき）。鍵 0 は空きを表す。
template <typename Value>
class HashTable {
public:
    struct Slot {
        std::uint64_t key = 0;
        Value value{};
    };

    static constexpr std::size_t kMarkBitsPerSlot = 8;
    static constexpr std::size_t kSlotBytes = sizeof(Slot) + (kMarkBitsPerSlot / 8);

    void reset(std::size_t slot_count) {
        const std::size_t clamped = std::max<std::size_t>(8, slot_count);
        std::vector<Slot> next_slots(clamped, Slot{});
        std::vector<std::uint64_t> next_marks(std::max<std::size_t>(1, clamped * kMarkBitsPerSlot / 64), 0);
        slots_.swap(next_slots);
        marks_.swap(next_marks);
        used_ = 0;
        erases_since_rebuild_ = 0;
    }

    void clear() {
        if (slots_.empty()) return;
        std::fill(slots_.begin(), slots_.end(), Slot{});
        std::fill(marks_.begin(), marks_.end(), 0);
        used_ = 0;
        erases_since_rebuild_ = 0;
    }

    void release() {
        std::vector<Slot>().swap(slots_);
        std::vector<std::uint64_t>().swap(marks_);
        used_ = 0;
        erases_since_rebuild_ = 0;
    }

    std::size_t size() const noexcept { return used_; }
    std::size_t capacity() const noexcept { return slots_.size(); }

    template <typename Visitor>
    void for_each(Visitor visitor) const {
        for (const Slot& slot : slots_) {
            if (slot.key != 0) visitor(slot.value);
        }
    }

    template <typename Keep>
    void retain(Keep keep) {
        const std::size_t target = std::max<std::size_t>(8, slots_.size());
        std::vector<Slot> next_slots(target, Slot{});
        std::vector<std::uint64_t> next_marks(std::max<std::size_t>(1, target * kMarkBitsPerSlot / 64), 0);
        std::vector<Slot> old = std::move(slots_);
        slots_.swap(next_slots);
        marks_.swap(next_marks);
        used_ = 0;
        erases_since_rebuild_ = 0;
        for (const Slot& slot : old) {
            if (slot.key != 0 && keep(slot.value)) *place(slot.key) = slot.value;
        }
    }

    const Value* find(std::uint64_t key) const noexcept {
        if (slots_.empty() || used_ == 0) return nullptr;
        const std::size_t bit = mark_of(key);
        if (((marks_[bit >> 6] >> (bit & 63)) & 1ULL) == 0) return nullptr;
        const std::size_t mask = slots_.size() - 1;
        for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
            if (slots_[i].key == key) return &slots_[i].value;
            if (slots_[i].key == 0) return nullptr;
        }
    }

    Value* find_mutable(std::uint64_t key) noexcept {
        return const_cast<Value*>(find(key));
    }

    // 鍵の番地を返す（無ければ作る）。max_slots まで広げても空きが無ければ nullptr
    Value* obtain(std::uint64_t key, std::size_t max_slots) {
        if (slots_.empty()) return nullptr;
        if (Value* found = find_mutable(key)) return found;
        if ((used_ + 1) * 10 > slots_.size() * 7) {
            if (slots_.size() >= max_slots) return nullptr;
            std::vector<Slot> next_slots;
            std::vector<std::uint64_t> next_marks;
            try {
                const std::size_t next_size = std::min(slots_.size() * 2, max_slots);
                next_slots.assign(next_size, Slot{});
                next_marks.assign(std::max<std::size_t>(1, next_size * kMarkBitsPerSlot / 64), 0);
            } catch (const std::bad_alloc&) {
                return nullptr;
            }
            std::vector<Slot> old = std::move(slots_);
            slots_ = std::move(next_slots);
            marks_ = std::move(next_marks);
            used_ = 0;
            erases_since_rebuild_ = 0;
            for (const Slot& slot : old) {
                if (slot.key != 0) *place(slot.key) = slot.value;
            }
        }
        return place(key);
    }

    // 後方シフト削除（インライン退避用、一時ヒープ確保ゼロ）
    bool erase(std::uint64_t key) noexcept {
        if (slots_.empty() || used_ == 0) return false;
        const std::size_t mask = slots_.size() - 1;
        std::size_t hole = static_cast<std::size_t>(key) & mask;
        while (slots_[hole].key != key) {
            if (slots_[hole].key == 0) return false;
            hole = (hole + 1) & mask;
        }
        std::size_t cur = (hole + 1) & mask;
        while (slots_[cur].key != 0) {
            const std::size_t ideal = static_cast<std::size_t>(slots_[cur].key) & mask;
            const std::size_t dist_to_hole = (hole - ideal) & mask;
            const std::size_t dist_to_cur = (cur - ideal) & mask;
            if (dist_to_hole < dist_to_cur) {
                slots_[hole] = slots_[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        slots_[hole] = Slot{};
        --used_;
        if (++erases_since_rebuild_ >= slots_.size() / 2) {
            rebuild_marks();
        }
        return true;
    }

private:
    Value* place(std::uint64_t key) noexcept {
        const std::size_t mask = slots_.size() - 1;
        for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
            if (slots_[i].key == 0) {
                slots_[i].key = key;
                ++used_;
                const std::size_t bit = mark_of(key);
                marks_[bit >> 6] |= std::uint64_t{1} << (bit & 63);
                return &slots_[i].value;
            }
        }
    }

    void rebuild_marks() noexcept {
        std::fill(marks_.begin(), marks_.end(), 0);
        for (const Slot& slot : slots_) {
            if (slot.key != 0) {
                const std::size_t bit = mark_of(slot.key);
                marks_[bit >> 6] |= std::uint64_t{1} << (bit & 63);
            }
        }
        erases_since_rebuild_ = 0;
    }

    std::size_t mark_of(std::uint64_t key) const noexcept {
        return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >> 20) &
               (slots_.size() * kMarkBitsPerSlot - 1);
    }

    std::vector<Slot> slots_;
    std::vector<std::uint64_t> marks_;
    std::size_t used_ = 0;
    std::size_t erases_since_rebuild_ = 0;
};

// 盤鍵チェイン付き結論ストアの共通基盤（空きスロット再利用・仕事量ベース退避・チェイン管理）。
// ProofChainStore と RefutationChainStore が共有し、tsume_proof_table.cpp で明示的実体化する。
template <typename Entry>
class ChainStoreBase {
public:
    static constexpr std::size_t kHeadSlotBytes = HashTable<std::uint32_t>::kSlotBytes;
    static constexpr std::size_t kEntryBytes =
        sizeof(Entry) + sizeof(std::uint64_t) + sizeof(std::uint32_t);

    void configure(std::size_t max_slots, std::size_t max_entries, std::size_t initial_slots,
                   std::size_t min_slots = kMinSlots);
    void clear_keep_capacity();
    void reset();
    void release();

    std::size_t live_count() const noexcept { return live_count_; }
    std::size_t max_slots() const noexcept { return max_slots_; }
    std::size_t max_entries() const noexcept { return max_entries_; }
    std::uint64_t discarded() const noexcept { return discarded_; }

protected:
    bool ensure_initialized() noexcept;
    std::uint32_t* obtain_head(std::uint64_t board) noexcept;
    void unlink_entry(std::uint64_t board, std::uint32_t target_idx) noexcept;
    bool evict_one_entry(std::uint64_t protect_board) noexcept;
    bool evict_one_chain() noexcept;
    bool insert_entry(std::uint64_t board, std::uint32_t* head, const Entry& entry,
                      std::uint32_t work_sat) noexcept;

    HashTable<std::uint32_t> heads_;
    std::vector<Entry> entries_;
    std::vector<std::uint64_t> boards_;
    std::vector<std::uint32_t> works_;
    std::uint32_t free_head_ = 0;
    std::size_t live_count_ = 0;
    std::size_t max_slots_ = kMaxProofSlots;
    std::size_t max_entries_ = kMaxProofs;
    std::size_t initial_slots_ = kInitialSlots;
    std::size_t evict_cursor_ = 0;
    std::uint64_t discarded_ = 0;
};

// 盤鍵チェイン付き詰み結論ストア（全チェイン被支配除去＋空きスロット再利用＋インライン仕事量退避）。
// ProofTable（単スレッド）と SharedProofStore（シャード並列）の共通実装。
class ProofChainStore : public ChainStoreBase<Proof> {
public:
    const Proof* find(const Site& site, int remaining) const noexcept;
    bool store(const Site& site, Hand proof_hand, int length, std::uint64_t work,
               bool* stored_new = nullptr);
};

// 盤鍵チェイン付き不詰結論ストア（全チェイン被支配除去＋空きスロット再利用＋インライン仕事量退避）。
class RefutationChainStore : public ChainStoreBase<Refutation> {
public:
    const Refutation* find(const Site& site, int remaining) const noexcept;
    bool store(const Site& site, Hand disproof_hand, bool limited, int remaining,
               std::uint64_t work, bool* stored_new = nullptr);
};

// 今の手順の上にある局面と、その深さ（動的拡張。kMaxDepth 以上の深さでも衝突飽和せず、空時は O(1) クリア）
class PathTable {
public:
    PathTable() : slots_(kInitialSlots) {}

    void clear() {
        if (used_ == 0) return;
        std::fill(slots_.begin(), slots_.end(), Slot{});
        used_ = 0;
    }
    void push(std::uint64_t key, int depth) {
        if ((used_ + 1) * 2 > slots_.size()) {
            grow();
        }
        const std::size_t mask = slots_.size() - 1;
        std::size_t i = static_cast<std::size_t>(key) & mask;
        while (slots_[i].key != 0) i = (i + 1) & mask;
        slots_[i] = {key, depth};
        ++used_;
    }
    void pop(std::uint64_t key) noexcept {
        if (slots_.empty() || used_ == 0) return;
        const std::size_t mask = slots_.size() - 1;
        std::size_t hole = static_cast<std::size_t>(key) & mask;
        while (slots_[hole].key != key) {
            if (slots_[hole].key == 0) return;
            hole = (hole + 1) & mask;
        }
        // Backward-shift deletion: 後続プローブ連鎖の距離不変条件を保ち、ハッシュ衝突時の探索漏れを防ぐ
        std::size_t cur = (hole + 1) & mask;
        while (slots_[cur].key != 0) {
            const std::size_t ideal = static_cast<std::size_t>(slots_[cur].key) & mask;
            const std::size_t dist_to_hole = (hole - ideal) & mask;
            const std::size_t dist_to_cur = (cur - ideal) & mask;
            if (dist_to_hole < dist_to_cur) {
                slots_[hole] = slots_[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        slots_[hole] = Slot{};
        --used_;
    }
    const int* find(std::uint64_t key) const noexcept {
        if (slots_.empty() || used_ == 0) return nullptr;
        const std::size_t mask = slots_.size() - 1;
        for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
            if (slots_[i].key == key) return &slots_[i].depth;
            if (slots_[i].key == 0) return nullptr;
        }
    }
    std::size_t size() const noexcept { return used_; }
    std::size_t capacity() const noexcept { return slots_.size(); }

private:
    struct Slot {
        std::uint64_t key = 0;
        int depth = 0;
    };

    void grow() {
        const std::size_t next_size = slots_.empty() ? kInitialSlots : slots_.size() * 2;
        if (next_size > kMaxSlots) {
            throw std::bad_alloc();
        }
        std::vector<Slot> next_slots(next_size, Slot{});
        const std::size_t mask = next_size - 1;
        for (const Slot& slot : slots_) {
            if (slot.key == 0) continue;
            std::size_t i = static_cast<std::size_t>(slot.key) & mask;
            while (next_slots[i].key != 0) i = (i + 1) & mask;
            next_slots[i] = slot;
        }
        slots_.swap(next_slots);
    }

    static constexpr std::size_t kInitialSlots = 512;
    static constexpr std::size_t kMaxSlots = 1ULL << 20;
    std::vector<Slot> slots_;
    std::size_t used_ = 0;
};

// 見積もり（証明数・反証数）の表。1 つの番地に 4 件。世代を進めるだけで空にでき、
// 番地が埋まったら、その番地の中でいちばん手間の小さい見積もりを置き換える。
class EstimateTable {
public:
    static constexpr std::size_t kWays = 4;

    struct Bucket {
        std::array<std::uint64_t, kWays> keys{};
        std::array<Numbers, kWays> values{};
        std::array<std::uint32_t, kWays> gens{};
    };

    static constexpr std::size_t kBucketBytes = sizeof(Bucket);

    void set_max_buckets(std::size_t max_buckets);
    void prepare(std::size_t initial_buckets = kInitialEstimateBuckets);
    void clear(bool keep_prev_valid = false);
    const Numbers* find(std::uint64_t key) const noexcept;
    // 同一バケット内で現在世代を探し、無ければ直前ラン世代（Settle 単調プライア用）も参照する
    const Numbers* find_or_prev(std::uint64_t key, bool& is_prev) const noexcept;
    void store(std::uint64_t key, Numbers numbers);
    std::size_t used() const noexcept { return used_; }
    std::size_t max_buckets() const noexcept { return max_buckets_; }
    std::size_t max_capacity() const noexcept { return max_buckets_ * kWays; }

private:
    void grow();

    std::vector<Bucket> buckets_;
    std::size_t max_buckets_ = kMaxEstimateBuckets;
    std::uint32_t generation_ = 1;
    std::uint32_t prev_gen_ = 0;
    std::size_t used_ = 0;
    std::uint32_t evict_cursor_ = 0;
};

// 手順の途中の局面に頼る不詰の覚えの表（開番地法。世代を進めるだけで空にできる）
class PathDisproofTable {
public:
    struct Slot {
        std::uint64_t key = 0;
        PathDisproof value;
        std::uint32_t gen = 0;
    };

    static constexpr std::size_t kSlotBytes = sizeof(Slot);

    void set_max_slots(std::size_t max_slots);
    void prepare(std::size_t initial_slots = kInitialPathDisproofSlots);
    void clear();
    const PathDisproof* find(std::uint64_t key) const noexcept;
    void store(std::uint64_t key, const PathDisproof& entry);
    std::size_t max_slots() const noexcept { return max_slots_; }

private:
    static constexpr std::size_t kBloomWords = 1024;  // 65536 bit = 8 KiB (L1 常駐フィルタ)
    static constexpr std::size_t kBloomBits = kBloomWords * 64;

    bool maybe_contains(std::uint64_t key) const noexcept {
        const std::uint64_t h = key * 0x9E3779B97F4A7C15ULL;
        const std::size_t b1 = static_cast<std::size_t>(h >> 48) & (kBloomBits - 1);
        if (((bloom_[b1 >> 6] >> (b1 & 63)) & 1ULL) == 0) return false;
        const std::size_t b2 = static_cast<std::size_t>(h >> 32) & (kBloomBits - 1);
        return ((bloom_[b2 >> 6] >> (b2 & 63)) & 1ULL) != 0;
    }
    void mark_bloom(std::uint64_t key) noexcept {
        const std::uint64_t h = key * 0x9E3779B97F4A7C15ULL;
        const std::size_t b1 = static_cast<std::size_t>(h >> 48) & (kBloomBits - 1);
        const std::size_t b2 = static_cast<std::size_t>(h >> 32) & (kBloomBits - 1);
        bloom_[b1 >> 6] |= std::uint64_t{1} << (b1 & 63);
        bloom_[b2 >> 6] |= std::uint64_t{1} << (b2 & 63);
    }

    void grow();
    void insert_in_current(std::uint64_t key, const PathDisproof& entry);

    std::vector<Slot> slots_;
    std::array<std::uint64_t, kBloomWords> bloom_{};
    std::size_t max_slots_ = kMaxPathDisproofSlots;
    std::uint32_t generation_ = 1;
    std::size_t used_ = 0;
};

// 証明数探索が使う表をまとめたもの。同じ探索のインスタンスで続けて調べるとき、確保した領域を使い回す
class ProofTable {
public:
    // sizeof(...) から直接導出する正確なスロット／エントリ単価（TableLimits::for_memory_mb 用）
    static constexpr std::size_t kVerdictSlotBytes = HashTable<Verdict>::kSlotBytes;
    static constexpr std::size_t kProofHeadSlotBytes = ProofChainStore::kHeadSlotBytes;
    static constexpr std::size_t kProofEntryBytes = ProofChainStore::kEntryBytes;
    static constexpr std::size_t kRefutationHeadSlotBytes = RefutationChainStore::kHeadSlotBytes;
    static constexpr std::size_t kRefutationEntryBytes = RefutationChainStore::kEntryBytes;
    static constexpr std::size_t kEstimateBucketBytes = EstimateTable::kBucketBytes;
    static constexpr std::size_t kPathDisproofSlotBytes = PathDisproofTable::kSlotBytes;

    explicit ProofTable(std::size_t verdict_slots = kMaxVerdictSlotsCap,
                        std::size_t initial_slots = kInitialSlots,
                        std::size_t initial_estimate_buckets = kInitialEstimateBuckets,
                        std::size_t initial_path_disproof_slots = kInitialPathDisproofSlots);

    void set_verdict_slots(std::size_t verdict_slots);
    void set_proof_limits(std::size_t max_proof_slots, std::size_t max_proofs);
    void set_refutation_limits(std::size_t max_refutation_slots, std::size_t max_refutations);
    void set_estimate_max_buckets(std::size_t max_buckets);
    void set_path_disproof_max_slots(std::size_t max_slots);
    void set_initial_sizes(std::size_t initial_slots, std::size_t initial_estimate_buckets,
                           std::size_t initial_path_disproof_slots);
    // 並列探索で SharedProofStore を使うワーカーはローカルの Proof/Refutation 表を確保しない
    void set_local_conclusions_enabled(bool enabled);

    // 1 回の solve() の初めに、結論の表と作業用の表を空にする（確保した見積もり・覚えの表は使い回す）。
    // keep_conclusions == true なら確定済みの Proof / Refutation を継承する。
    void begin_search(bool keep_conclusions = false);
    // 1 回の run()（手数の上限の切り替え・最短の手数の確かめ）の初めに、見積もり・手順・覚えの表を空にする
    void begin_run(bool keep_prev_estimates_valid = false);

    // 盤が同じで、攻方の持駒が足り、remaining 手以内の詰みの結論のうち、いちばん短いもの
    const Proof* find_proof(const Site& site, int remaining) const noexcept;
    bool store_proof(const Site& site, Hand proof_hand, int length, bool* stored_new = nullptr,
                     std::uint64_t work = 1);

    // 盤が同じで、攻方の持駒が反証駒以下かつ remaining 手以内の不詰の結論
    const Refutation* find_refutation(const Site& site, int remaining) const noexcept;
    bool store_refutation(const Site& site, Hand disproof_hand, bool limited, int remaining,
                          std::uint64_t work, bool* stored_new = nullptr);

    const Verdict* find_verdict(std::uint64_t key) const noexcept {
        return verdicts_.size() == 0 ? nullptr : verdicts_.find(key);
    }
    Verdict* obtain_verdict(std::uint64_t key);
    bool store_assumed_mate(std::uint64_t key, std::uint64_t work);

    const Numbers* find_estimate(std::uint64_t key, int depth) const noexcept;
    const Numbers* find_estimate_or_prev(std::uint64_t key, int depth, bool& is_prev) const noexcept;
    void store_estimate(std::uint64_t key, int depth, Numbers numbers);

    PathTable& on_path() noexcept { return on_path_; }
    const PathTable& on_path() const noexcept { return on_path_; }

    bool recall_path_disproof(std::uint64_t key, int remaining, Disproof& disproof) const;
    void remember_path_disproof(std::uint64_t key, const Dependencies& dependencies, int valid_up_to);

    std::uint64_t discarded_verdicts() const noexcept {
        return verdict_discarded_ + proofs_.discarded() + refutations_.discarded();
    }
    int hashfull_permille() const noexcept;
    int local_estimate_hashfull_permille() const noexcept;
    bool is_initialized() const noexcept { return initialized_; }

    std::size_t verdict_slots() const noexcept { return verdict_slots_; }
    std::size_t max_proof_slots() const noexcept { return max_proof_slots_; }
    std::size_t max_proofs() const noexcept { return max_proofs_; }
    std::size_t max_refutation_slots() const noexcept { return max_refutation_slots_; }
    std::size_t max_refutations() const noexcept { return max_refutations_; }
    std::size_t max_estimate_buckets() const noexcept { return estimates_.max_buckets(); }
    std::size_t max_path_disproof_slots() const noexcept { return path_disproofs_.max_slots(); }

private:
    static std::uint64_t estimate_key(std::uint64_t key, int depth) noexcept;

    HashTable<Verdict> verdicts_;  // 深さ 4096 超過時の仮定詰み専用（オンデマンド確保）
    ProofChainStore proofs_;
    RefutationChainStore refutations_;
    EstimateTable estimates_;
    PathTable on_path_;
    PathDisproofTable path_disproofs_;
    std::size_t verdict_slots_ = kMaxVerdictSlotsCap;
    std::size_t max_proof_slots_ = kMaxProofSlots;
    std::size_t max_proofs_ = kMaxProofs;
    std::size_t max_refutation_slots_ = std::size_t{1} << 20;
    std::size_t max_refutations_ = std::size_t{1} << 20;
    bool refutation_limits_explicit_ = false;
    bool local_conclusions_enabled_ = true;
    std::size_t initial_slots_ = kInitialSlots;
    std::size_t initial_estimate_buckets_ = kInitialEstimateBuckets;
    std::size_t initial_path_disproof_slots_ = kInitialPathDisproofSlots;
    std::uint64_t verdict_discarded_ = 0;
    bool initialized_ = false;
};

}  // namespace shogi::tsume_proof

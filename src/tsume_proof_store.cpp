// 並列 df-pn 向けの固定予算・シャード分割共有証明／不詰ストアの実装。

#include "tsume_proof_store.h"

#include <algorithm>

namespace shogi::tsume_proof {

SharedProofStore::SharedProofStore() {
    configure(kMaxProofSlots, kMaxProofs, std::size_t{1} << 20, std::size_t{1} << 20);
}

void SharedProofStore::configure(std::size_t total_proof_slots, std::size_t total_proofs,
                                 std::size_t total_ref_slots, std::size_t total_refs) {
    const std::size_t per_proof_slots = std::max<std::size_t>(kMinShardSlots, total_proof_slots / kShards);
    const std::size_t per_proofs = std::max<std::size_t>(kMinShardSlots, total_proofs / kShards);
    const std::size_t per_ref_slots = std::max<std::size_t>(kMinShardSlots, total_ref_slots / kShards);
    const std::size_t per_refs = std::max<std::size_t>(kMinShardSlots, total_refs / kShards);
    const std::size_t init_proof_slots = std::min<std::size_t>(64, per_proof_slots);
    const std::size_t init_ref_slots = std::min<std::size_t>(64, per_ref_slots);

    total_max_proofs_ = per_proofs * kShards;
    total_max_refs_ = per_refs * kShards;

    for (Shard& shard : shards_) {
        std::lock_guard<std::mutex> lock(shard.mutex);
        shard.proofs.configure(per_proof_slots, per_proofs, init_proof_slots, kMinShardSlots);
        shard.proofs.release();
        shard.refutations.configure(per_ref_slots, per_refs, init_ref_slots, kMinShardSlots);
        shard.refutations.release();
        shard.clear_bloom();
        shard.live_proofs.store(0, std::memory_order_relaxed);
        shard.live_refs.store(0, std::memory_order_relaxed);
        shard.discarded.store(0, std::memory_order_relaxed);
    }
}

void SharedProofStore::clear() {
    for (Shard& shard : shards_) {
        if (shard.live_proofs.load(std::memory_order_relaxed) == 0 &&
            shard.live_refs.load(std::memory_order_relaxed) == 0 &&
            shard.discarded.load(std::memory_order_relaxed) == 0) {
            continue;
        }
        std::lock_guard<std::mutex> lock(shard.mutex);
        shard.proofs.clear_keep_capacity();
        shard.refutations.clear_keep_capacity();
        shard.clear_bloom();
        shard.live_proofs.store(0, std::memory_order_relaxed);
        shard.live_refs.store(0, std::memory_order_relaxed);
        shard.discarded.store(0, std::memory_order_relaxed);
    }
}

SharedProofStore::ConclusionKind SharedProofStore::find_conclusion(const Site& site, int remaining,
                                                                   Proof& out_proof,
                                                                   Refutation& out_ref) const {
    const Shard& shard = shards_[shard_index(site.board)];
    if (!shard.maybe_contains(site.board)) return ConclusionKind::None;
    std::lock_guard<std::mutex> lock(shard.mutex);
    if (const Proof* found_p = shard.proofs.find(site, remaining)) {
        out_proof = *found_p;
        return ConclusionKind::Proof;
    }
    if (const Refutation* found_r = shard.refutations.find(site, remaining)) {
        out_ref = *found_r;
        return ConclusionKind::Refutation;
    }
    return ConclusionKind::None;
}

bool SharedProofStore::find_proof(const Site& site, int remaining, Proof& out) const {
    const Shard& shard = shards_[shard_index(site.board)];
    if (shard.live_proofs.load(std::memory_order_relaxed) == 0 ||
        !shard.maybe_contains(site.board)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(shard.mutex);
    const Proof* found = shard.proofs.find(site, remaining);
    if (!found) return false;
    out = *found;
    return true;
}

bool SharedProofStore::store_proof(const Site& site, Hand proof_hand, int length, std::uint64_t work,
                                   bool* stored_new) {
    Shard& shard = shards_[shard_index(site.board)];
    std::lock_guard<std::mutex> lock(shard.mutex);
    const bool ok = shard.proofs.store(site, proof_hand, length, work, stored_new);
    if (ok) {
        shard.mark_bloom(site.board);
        shard.live_proofs.store(shard.proofs.live_count(), std::memory_order_relaxed);
        shard.discarded.store(shard.proofs.discarded() + shard.refutations.discarded(),
                              std::memory_order_relaxed);
    }
    return ok;
}

bool SharedProofStore::find_refutation(const Site& site, int remaining, Refutation& out) const {
    const Shard& shard = shards_[shard_index(site.board)];
    if (shard.live_refs.load(std::memory_order_relaxed) == 0 ||
        !shard.maybe_contains(site.board)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(shard.mutex);
    const Refutation* found = shard.refutations.find(site, remaining);
    if (!found) return false;
    out = *found;
    return true;
}

bool SharedProofStore::store_refutation(const Site& site, Hand disproof_hand, bool limited,
                                        int remaining, std::uint64_t work, bool* stored_new) {
    Shard& shard = shards_[shard_index(site.board)];
    std::lock_guard<std::mutex> lock(shard.mutex);
    const bool ok = shard.refutations.store(site, disproof_hand, limited, remaining, work, stored_new);
    if (ok) {
        shard.mark_bloom(site.board);
        shard.live_refs.store(shard.refutations.live_count(), std::memory_order_relaxed);
        shard.discarded.store(shard.proofs.discarded() + shard.refutations.discarded(),
                              std::memory_order_relaxed);
    }
    return ok;
}

std::size_t SharedProofStore::proof_count() const noexcept {
    std::size_t total = 0;
    for (const Shard& shard : shards_) {
        total += shard.live_proofs.load(std::memory_order_relaxed);
    }
    return total;
}

std::size_t SharedProofStore::refutation_count() const noexcept {
    std::size_t total = 0;
    for (const Shard& shard : shards_) {
        total += shard.live_refs.load(std::memory_order_relaxed);
    }
    return total;
}

std::uint64_t SharedProofStore::discarded_count() const noexcept {
    std::uint64_t total = 0;
    for (const Shard& shard : shards_) {
        total += shard.discarded.load(std::memory_order_relaxed);
    }
    return total;
}

int SharedProofStore::hashfull_permille() const noexcept {
    auto ratio = [](std::size_t used, std::size_t cap) -> int {
        if (cap == 0) return 0;
        const std::size_t permille = (used * 1000ULL) / cap;
        return static_cast<int>(std::min<std::size_t>(permille, 1000));
    };
    const int p = ratio(proof_count(), total_max_proofs_);
    const int r = ratio(refutation_count(), total_max_refs_);
    return std::max(p, r);
}

}  // namespace shogi::tsume_proof

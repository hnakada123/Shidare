#pragma once

#include "types.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>

namespace shogi {
inline constexpr std::size_t kTtClusterSize = 4;
inline constexpr std::size_t kDefaultHashSizeMb = 16;

enum class BoundType : std::uint8_t {
    Exact = 0,
    Lower,
    Upper,
};

struct TTEntry {
    std::uint64_t key = 0;
    int depth = -1;
    int score = 0;
    BoundType bound = BoundType::Exact;
    Move best_move;
    std::uint8_t generation = 0;
};

struct AtomicTTEntry {
    std::atomic<std::uint64_t> key{0};
    std::atomic<std::uint64_t> payload{0};
};

struct alignas(64) AtomicTTCluster {
    std::array<AtomicTTEntry, kTtClusterSize> entries{};
};

struct TTStorage {
    explicit TTStorage(std::size_t clusters)
        : cluster_count(clusters), cluster_mask(clusters - 1),
          data(std::make_unique<AtomicTTCluster[]>(clusters)),
          move_hints(std::make_unique<AtomicTTEntry[]>(clusters)) {}

    std::size_t cluster_count = 0;
    std::size_t cluster_mask = 0;
    std::unique_ptr<AtomicTTCluster[]> data;
    // Position-only ordering information must never be returned as a score.
    // Included in the advertised Hash budget.
    std::unique_ptr<AtomicTTEntry[]> move_hints;
};

inline std::uint32_t encode_move(const Move& move) {
    const bool valid = move.is_valid();
    const std::uint32_t from = valid ? static_cast<std::uint32_t>(move.from + 1) : 0;
    const std::uint32_t to = valid ? static_cast<std::uint32_t>(move.to) : 0;
    const std::uint32_t piece = valid ? static_cast<std::uint32_t>(move.piece) : 0;
    return from | (to << 7) | (piece << 14) |
           (static_cast<std::uint32_t>(move.promote) << 18) |
           (static_cast<std::uint32_t>(move.drop) << 19);
}

inline Move decode_move(std::uint32_t encoded) {
    Move move;
    move.from = static_cast<int>(encoded & 0x7FU) - 1;
    move.to = static_cast<int>((encoded >> 7) & 0x7FU);
    move.piece = static_cast<PieceType>((encoded >> 14) & 0x0FU);
    move.promote = ((encoded >> 18) & 0x01U) != 0;
    move.drop = ((encoded >> 19) & 0x01U) != 0;
    return move;
}

inline std::uint64_t pack_tt_payload(const TTEntry& entry) {
    const std::uint16_t score_bits = static_cast<std::uint16_t>(static_cast<std::int16_t>(entry.score));
    const std::uint8_t depth_bits = static_cast<std::uint8_t>(std::max(entry.depth, -1) + 1);
    const std::uint64_t move_bits = encode_move(entry.best_move);

    return move_bits | (static_cast<std::uint64_t>(score_bits) << 20) |
           (static_cast<std::uint64_t>(depth_bits) << 36) |
           (static_cast<std::uint64_t>(static_cast<std::uint8_t>(entry.bound)) << 44) |
           (static_cast<std::uint64_t>(entry.generation) << 46);
}

inline TTEntry unpack_tt_entry(std::uint64_t key, std::uint64_t payload) {
    TTEntry entry;
    entry.key = key;
    entry.best_move = decode_move(static_cast<std::uint32_t>(payload & ((1ULL << 20) - 1)));
    entry.score = static_cast<int>(static_cast<std::int16_t>((payload >> 20) & 0xFFFFULL));
    entry.depth = static_cast<int>((payload >> 36) & 0xFFULL) - 1;
    entry.bound = static_cast<BoundType>((payload >> 44) & 0x03ULL);
    entry.generation = static_cast<std::uint8_t>((payload >> 46) & 0xFFULL);
    return entry;
}

class SharedTranspositionTable {
public:
    SharedTranspositionTable() {
        resize_mb(kDefaultHashSizeMb);
    }

    std::uint8_t next_generation() {
        while (true) {
            const std::uint64_t next =
                generation_counter_.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::uint8_t generation = static_cast<std::uint8_t>(next);
            if (generation != 0) {
                return generation;
            }
        }
    }

    std::size_t size_mb() const {
        return hash_size_mb_.load(std::memory_order_relaxed);
    }

    bool resize_mb(std::size_t hash_size_mb) {
        hash_size_mb = std::max<std::size_t>(1, hash_size_mb);
        const std::size_t requested_bytes = hash_size_mb * 1024ULL * 1024ULL;
        const std::size_t cluster_bytes = sizeof(AtomicTTCluster) + sizeof(AtomicTTEntry);
        std::size_t cluster_count = std::max<std::size_t>(1, requested_bytes / cluster_bytes);
        cluster_count = highest_power_of_two(cluster_count);

        try {
            TTStorage storage(cluster_count);
            storage_ = std::move(storage);
            hash_size_mb_.store(hash_size_mb, std::memory_order_relaxed);
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    void prefetch(std::uint64_t key) const {
#if defined(__GNUC__) || defined(__clang__)
        const TTStorage& storage = storage_;
        __builtin_prefetch(&storage.data[index_for(key, storage.cluster_mask)]);
#else
        (void)key;
#endif
    }

    bool probe(std::uint64_t key, TTEntry& out) const {
        if (key == 0) return false;
        const TTStorage& storage = storage_;
        const std::size_t cluster_index = index_for(key, storage.cluster_mask);
        const AtomicTTCluster& cluster = storage.data[cluster_index];

        for (const AtomicTTEntry& atomic_entry : cluster.entries) {
            const std::uint64_t xkey = atomic_entry.key.load(std::memory_order_relaxed);
            const std::uint64_t payload = atomic_entry.payload.load(std::memory_order_relaxed);
            if ((xkey ^ payload) == key && (xkey != 0 || payload != 0)) {
                out = unpack_tt_entry(key, payload);
                return true;
            }
        }
        return false;
    }

    Move probe_move(std::uint64_t key) const {
        if (key == 0) return Move{};
        const auto& hint = storage_.move_hints[index_for(key, storage_.cluster_mask)];
        const std::uint64_t xkey = hint.key.load(std::memory_order_relaxed);
        const std::uint64_t payload = hint.payload.load(std::memory_order_relaxed);
        if ((xkey ^ payload) != key || (xkey == 0 && payload == 0)) return Move{};
        return unpack_tt_entry(key, payload).best_move;
    }

    void store_move(std::uint64_t key, const Move& move, int depth, std::uint8_t generation) {
        if (key == 0 || !move.is_valid()) return;
        auto& hint = storage_.move_hints[index_for(key, storage_.cluster_mask)];
        const std::uint64_t old_xkey = hint.key.load(std::memory_order_relaxed);
        const std::uint64_t old_payload = hint.payload.load(std::memory_order_relaxed);
        if (old_xkey != 0 || old_payload != 0) {
            const auto old = unpack_tt_entry(old_xkey ^ old_payload, old_payload);
            if (old.best_move.is_valid() && old.generation == generation && old.depth > depth) return;
        }
        TTEntry entry;
        entry.key = key;
        entry.best_move = move;
        entry.depth = depth;
        entry.generation = generation;
        const std::uint64_t payload = pack_tt_payload(entry);
        hint.payload.store(payload, std::memory_order_relaxed);
        hint.key.store(key ^ payload, std::memory_order_relaxed);
    }

    void store(const TTEntry& entry) {
        if (entry.key == 0) return;
        const TTStorage& storage = storage_;
        const std::size_t cluster_index = index_for(entry.key, storage.cluster_mask);
        AtomicTTCluster& cluster = storage.data[cluster_index];
        AtomicTTEntry* replacement = &cluster.entries.front();
        TTEntry replacement_entry;
        bool replacement_initialized = false;

        for (AtomicTTEntry& atomic_entry : cluster.entries) {
            const std::uint64_t xkey = atomic_entry.key.load(std::memory_order_relaxed);
            const std::uint64_t old_payload = atomic_entry.payload.load(std::memory_order_relaxed);
            if (xkey == 0 && old_payload == 0) {
                const std::uint64_t payload = pack_tt_payload(entry);
                atomic_entry.payload.store(payload, std::memory_order_relaxed);
                atomic_entry.key.store(entry.key ^ payload, std::memory_order_relaxed);
                return;
            }
            const std::uint64_t stored_key = xkey ^ old_payload;
            const TTEntry current = unpack_tt_entry(stored_key, old_payload);
            if (stored_key == entry.key) {
                if (current.depth > entry.depth && current.generation == entry.generation &&
                    entry.bound != BoundType::Exact) {
                    return;
                }
                TTEntry merged = entry;
                if (!merged.best_move.is_valid() && current.best_move.is_valid()) {
                    merged.best_move = current.best_move;
                }
                const std::uint64_t payload = pack_tt_payload(merged);
                atomic_entry.payload.store(payload, std::memory_order_relaxed);
                atomic_entry.key.store(merged.key ^ payload, std::memory_order_relaxed);
                return;
            }
            if (!replacement_initialized ||
                replacement_score(current, entry.generation) >
                    replacement_score(replacement_entry, entry.generation)) {
                replacement = &atomic_entry;
                replacement_entry = current;
                replacement_initialized = true;
            }
        }

        const std::uint64_t payload = pack_tt_payload(entry);
        replacement->payload.store(payload, std::memory_order_relaxed);
        replacement->key.store(entry.key ^ payload, std::memory_order_relaxed);
    }

    int hashfull_permille(std::uint8_t generation) const {
        if (generation == 0) {
            return 0;
        }

        const TTStorage& storage = storage_;
        constexpr std::size_t kSampleEntries = 1000;
        int used = 0;
        for (std::size_t sample = 0; sample < kSampleEntries; ++sample) {
            const std::size_t entry_index =
                sample * (storage.cluster_count * kTtClusterSize) / kSampleEntries;
            const std::size_t cluster_index = entry_index / kTtClusterSize;
            const std::size_t slot = entry_index % kTtClusterSize;
            const AtomicTTEntry& atomic_entry = storage.data[cluster_index].entries[slot];
            const std::uint64_t xkey = atomic_entry.key.load(std::memory_order_relaxed);
            const std::uint64_t payload = atomic_entry.payload.load(std::memory_order_relaxed);
            if (xkey == 0 && payload == 0) {
                continue;
            }
            const TTEntry entry = unpack_tt_entry(xkey ^ payload, payload);
            if (entry.generation == generation) {
                ++used;
            }
        }
        return used;
    }

private:
    static std::size_t highest_power_of_two(std::size_t value) {
        std::size_t power = 1;
        while ((power << 1) != 0 && (power << 1) <= value) {
            power <<= 1;
        }
        return power;
    }

    static std::size_t replacement_score(const TTEntry& entry, std::uint8_t generation) {
        const std::size_t age_penalty = entry.generation == generation ? 0 : 1024;
        const int bounded_depth = std::max(entry.depth, -1);
        return age_penalty + static_cast<std::size_t>(255 - std::min(bounded_depth + 1, 255));
    }

    static std::size_t index_for(std::uint64_t key, std::size_t cluster_mask) {
        return static_cast<std::size_t>((key ^ (key >> 32)) & cluster_mask);
    }

    TTStorage storage_{1};
    std::atomic<std::uint64_t> generation_counter_{0};
    std::atomic<std::size_t> hash_size_mb_{kDefaultHashSizeMb};
};


} // namespace shogi

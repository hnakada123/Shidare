#include "transposition.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>

namespace shogi {

namespace {

// 同じ局面の結果は、記録済みの方がこの手数より深くなければ新しい結果で置き換える。
constexpr int kSameKeySlack = 4;

std::size_t highest_power_of_two(std::size_t value) {
    std::size_t power = 1;
    while ((power << 1) != 0 && (power << 1) <= value) {
        power <<= 1;
    }
    return power;
}

// payload 64-bit レイアウト:
// bits  0..19: CompactMove raw (20 bit)
// bits 20..35: score (int16)
// bits 36..42: depth + 1 (7 bit, range [-1, 126])
// bits 43..44: bound (2 bit)
// bits 45..49: generation (5 bit, 1..31)
// bits 50..62: static_eval / 2 (13-bit signed, -4096 = kTtNoEval)
// bit  63:     tt_pv
std::uint64_t pack_payload(const CompactTTEntry& entry) {
    const std::uint64_t move_bits = static_cast<std::uint64_t>(entry.best_move.raw() & 0xFFFFFU);
    const std::uint16_t score_bits =
        static_cast<std::uint16_t>(static_cast<std::int16_t>(entry.score));
    const std::uint8_t depth_bits =
        static_cast<std::uint8_t>(std::clamp(entry.depth, -1, 126) + 1);
    const std::uint8_t gen_bits = static_cast<std::uint8_t>(entry.generation & 0x1FU);

    std::int32_t eval_q = -4096;
    if (entry.static_eval != kTtNoEval && std::abs(entry.static_eval) <= 8190) {
        eval_q = std::clamp(
            entry.static_eval >= 0 ? (entry.static_eval + 1) / 2 : (entry.static_eval - 1) / 2,
            -4095, 4095);
    }
    const std::uint64_t eval_bits = static_cast<std::uint64_t>(eval_q & 0x1FFF);
    const std::uint64_t pv_bit = entry.tt_pv ? (1ULL << 63) : 0ULL;

    return move_bits |
           (static_cast<std::uint64_t>(score_bits) << 20) |
           (static_cast<std::uint64_t>(depth_bits) << 36) |
           (static_cast<std::uint64_t>(static_cast<std::uint8_t>(entry.bound) & 0x03U) << 43) |
           (static_cast<std::uint64_t>(gen_bits) << 45) |
           (eval_bits << 50) |
           pv_bit;
}

CompactTTEntry unpack_payload(std::uint64_t key, std::uint64_t payload) {
    CompactTTEntry entry;
    entry.key = key;
    entry.best_move = CompactMove{static_cast<std::uint32_t>(payload & 0xFFFFFU)};
    entry.score = static_cast<int>(static_cast<std::int16_t>((payload >> 20) & 0xFFFFULL));
    entry.depth = static_cast<int>((payload >> 36) & 0x7FULL) - 1;
    entry.bound = static_cast<BoundType>((payload >> 43) & 0x03ULL);
    entry.generation = static_cast<std::uint8_t>((payload >> 45) & 0x1FULL);
    const int raw_eval = static_cast<int>((payload >> 50) & 0x1FFFULL);
    const int signed_eval = (raw_eval & 0x1000) ? (raw_eval - 0x2000) : raw_eval;
    entry.static_eval = (signed_eval == -4096) ? kTtNoEval : (signed_eval * 2);
    entry.tt_pv = ((payload >> 63) & 0x01ULL) != 0;
    return entry;
}

std::size_t replacement_score(const CompactTTEntry& entry, std::uint8_t generation) {
    const std::size_t age_penalty = (entry.generation == generation) ? 0 : 1024;
    const int bounded_depth = std::clamp(entry.depth + (entry.tt_pv ? 2 : 0), -1, 126);
    return age_penalty + static_cast<std::size_t>(127 - (bounded_depth + 1));
}

}  // namespace

TranspositionTable::TranspositionTable(std::size_t hash_size_mb) {
    resize_mb(hash_size_mb);
}

TranspositionTable::~TranspositionTable() = default;

std::uint8_t TranspositionTable::next_generation() {
    while (true) {
        const std::uint64_t next =
            generation_counter_.fetch_add(1, std::memory_order_relaxed) + 1;
        const std::uint8_t gen = static_cast<std::uint8_t>(next & 0x1FULL);
        if (gen != 0) return gen;
    }
}

bool TranspositionTable::clear() {
    if (!clusters_ || cluster_count_ == 0) return resize_mb(size_mb());
    for (std::size_t c = 0; c < cluster_count_; ++c) {
        for (AtomicTTEntry& slot : clusters_[c].entries) {
            slot.key_xor_payload.store(0, std::memory_order_relaxed);
            slot.payload.store(0, std::memory_order_relaxed);
        }
    }
    return true;
}

bool TranspositionTable::resize_mb(std::size_t hash_size_mb) {
    hash_size_mb = std::max<std::size_t>(1, hash_size_mb);
    constexpr std::uint64_t kBytesPerMb = 1024ULL * 1024ULL;
    const std::uint64_t mb64 = static_cast<std::uint64_t>(hash_size_mb);
    const std::uint64_t max_bytes = static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    if (mb64 > max_bytes / kBytesPerMb) {
        return false;
    }
    const std::size_t requested_bytes = static_cast<std::size_t>(mb64 * kBytesPerMb);
    const std::size_t clusters =
        highest_power_of_two(std::max<std::size_t>(1, requested_bytes / sizeof(AtomicTTCluster)));

    try {
        auto next = std::make_unique<AtomicTTCluster[]>(clusters);
        clusters_ = std::move(next);
        cluster_count_ = clusters;
        cluster_mask_ = clusters - 1;
        hash_size_mb_.store(hash_size_mb, std::memory_order_relaxed);
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

bool TranspositionTable::probe(std::uint64_t key, CompactTTEntry& out) const {
    if (key == 0 || !clusters_) return false;
    const AtomicTTCluster& cluster = clusters_[index_for(key, cluster_mask_)];
    for (const AtomicTTEntry& slot : cluster.entries) {
        const std::uint64_t xkey = slot.key_xor_payload.load(std::memory_order_relaxed);
        const std::uint64_t payload = slot.payload.load(std::memory_order_relaxed);
        if ((xkey ^ payload) == key && (xkey != 0 || payload != 0)) {
            out = unpack_payload(key, payload);
            return true;
        }
    }
    return false;
}

bool TranspositionTable::probe(std::uint64_t key, TTEntry& out) const {
    CompactTTEntry compact;
    if (!probe(key, compact)) return false;
    out.key = compact.key;
    out.depth = compact.depth;
    out.score = compact.score;
    out.static_eval = compact.static_eval;
    out.bound = compact.bound;
    out.best_move = compact.best_move.to_move();
    out.generation = compact.generation;
    out.tt_pv = compact.tt_pv;
    return true;
}

void TranspositionTable::store(const CompactTTEntry& entry) {
    if (entry.key == 0 || !clusters_) return;
    AtomicTTCluster& cluster = clusters_[index_for(entry.key, cluster_mask_)];
    const std::uint8_t gen = static_cast<std::uint8_t>(entry.generation & 0x1FU);

    // 4 スロットすべてを走査し、既存同一キーを優先更新する（空きスロットへの重複 shadowing を防止）。
    AtomicTTEntry* same_slot = nullptr;
    CompactTTEntry same_current{};
    AtomicTTEntry* empty_slot = nullptr;
    AtomicTTEntry* victim_slot = &cluster.entries.front();
    std::size_t worst_score = 0;
    bool victim_set = false;

    for (AtomicTTEntry& slot : cluster.entries) {
        const std::uint64_t xkey = slot.key_xor_payload.load(std::memory_order_relaxed);
        const std::uint64_t old_payload = slot.payload.load(std::memory_order_relaxed);
        if (xkey == 0 && old_payload == 0) {
            if (empty_slot == nullptr) empty_slot = &slot;
            continue;
        }
        const std::uint64_t stored_key = xkey ^ old_payload;
        const CompactTTEntry current = unpack_payload(stored_key, old_payload);
        if (stored_key == entry.key) {
            if (same_slot == nullptr) {
                same_slot = &slot;
                same_current = current;
            } else {
                // 並列挿入競合で生じた重複スロットを掃除して shadowing を防ぐ。
                slot.key_xor_payload.store(0, std::memory_order_relaxed);
                slot.payload.store(0, std::memory_order_relaxed);
            }
            continue;
        }
        const std::size_t score = replacement_score(current, gen);
        if (!victim_set || score > worst_score) {
            victim_slot = &slot;
            worst_score = score;
            victim_set = true;
        }
    }

    if (same_slot != nullptr) {
        if (same_current.bound == BoundType::Exact) {
            // 同一キーの Exact エントリは世代をまたいでも浅い深さおよび非 Exact の同深さで劣化させない
            // （キーにルール・評価関数・手数境界が含まれるため、深い Exact 結果や詰み手順は常に上位互換であり、
            //   Lazy SMP で遅れた補助ワーカーの浅い qsearch/PV による破壊を防ぐ）。
            if (same_current.depth > entry.depth ||
                (same_current.depth == entry.depth && entry.bound != BoundType::Exact)) {
                if (same_current.generation != gen) {
                    CompactTTEntry refreshed = same_current;
                    refreshed.generation = gen;
                    const std::uint64_t payload = pack_payload(refreshed);
                    same_slot->payload.store(payload, std::memory_order_relaxed);
                    same_slot->key_xor_payload.store(refreshed.key ^ payload,
                                                     std::memory_order_relaxed);
                }
                return;
            }
        } else if (same_current.generation == gen && same_current.depth > entry.depth + kSameKeySlack &&
                   entry.bound != BoundType::Exact) {
            return;
        }
        CompactTTEntry merged = entry;
        if (!merged.best_move.is_valid() && same_current.best_move.is_valid()) {
            merged.best_move = same_current.best_move;
        }
        if (merged.static_eval == kTtNoEval && same_current.static_eval != kTtNoEval) {
            merged.static_eval = same_current.static_eval;
        }
        merged.tt_pv = merged.tt_pv || same_current.tt_pv;
        const std::uint64_t payload = pack_payload(merged);
        same_slot->payload.store(payload, std::memory_order_relaxed);
        same_slot->key_xor_payload.store(merged.key ^ payload, std::memory_order_relaxed);
        return;
    }

    AtomicTTEntry* dst = (empty_slot != nullptr) ? empty_slot : victim_slot;
    const std::uint64_t payload = pack_payload(entry);
    dst->payload.store(payload, std::memory_order_relaxed);
    dst->key_xor_payload.store(entry.key ^ payload, std::memory_order_relaxed);
}

void TranspositionTable::store(const TTEntry& entry) {
    CompactTTEntry compact;
    compact.key = entry.key;
    compact.depth = entry.depth;
    compact.score = entry.score;
    compact.static_eval = entry.static_eval;
    compact.bound = entry.bound;
    compact.best_move = CompactMove::from_move(entry.best_move);
    compact.generation = entry.generation;
    compact.tt_pv = entry.tt_pv;
    store(compact);
}

int TranspositionTable::hashfull_permille(std::uint8_t generation) const {
    const std::uint8_t gen = static_cast<std::uint8_t>(generation & 0x1FU);
    if (gen == 0 || !clusters_ || cluster_count_ == 0) return 0;

    // 先頭 250 クラスタ（連続 1,000 エントリ = 16 KiB）を走査し、TLB ミスを劇的に抑える。
    const std::size_t sample_clusters = std::min<std::size_t>(cluster_count_, 250);
    std::size_t sampled = 0;
    std::size_t used = 0;
    for (std::size_t c = 0; c < sample_clusters; ++c) {
        for (const AtomicTTEntry& slot : clusters_[c].entries) {
            ++sampled;
            const std::uint64_t xkey = slot.key_xor_payload.load(std::memory_order_relaxed);
            const std::uint64_t payload = slot.payload.load(std::memory_order_relaxed);
            if (xkey == 0 && payload == 0) continue;
            if (static_cast<std::uint8_t>((payload >> 45) & 0x1FULL) == gen) {
                ++used;
            }
        }
    }
    return sampled == 0 ? 0 : static_cast<int>((used * 1000) / sampled);
}

}  // namespace shogi

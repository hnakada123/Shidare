#pragma once

// 64-byte アライン 4-way 置換表（インスタンス所有、lock-free XOR 整合性検証、
// 全スロット走査による重複スロット shadowing 防止、連続先頭 1,000 エントリ hashfull 計測）。

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "types.h"

namespace shogi {

inline constexpr std::size_t kTtClusterSize = 4;
inline constexpr std::size_t kDefaultHashSizeMb = 16;
inline constexpr int kTtNoEval = 32767;

enum class BoundType : std::uint8_t {
    Exact = 0,
    Lower,
    Upper,
};

// 公開互換エントリ（Move 表現）。
struct TTEntry {
    std::uint64_t key = 0;
    int depth = -1;
    int score = 0;
    int static_eval = kTtNoEval;
    BoundType bound = BoundType::Exact;
    Move best_move{};
    std::uint8_t generation = 0;
    bool tt_pv = false;
};

// 探索ホットパス用エントリ（CompactMove 直接格納）。
struct CompactTTEntry {
    std::uint64_t key = 0;
    int depth = -1;
    int score = 0;
    int static_eval = kTtNoEval;
    BoundType bound = BoundType::Exact;
    CompactMove best_move{};
    std::uint8_t generation = 0;
    bool tt_pv = false;
};

class TranspositionTable {
public:
    explicit TranspositionTable(std::size_t hash_size_mb = kDefaultHashSizeMb);
    ~TranspositionTable();
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    std::uint8_t next_generation();
    std::size_t size_mb() const { return hash_size_mb_.load(std::memory_order_relaxed); }

    bool clear();
    bool resize_mb(std::size_t hash_size_mb);

    void prefetch(std::uint64_t key) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&clusters_[index_for(key, cluster_mask_)]);
#else
        (void)key;
#endif
    }

    bool probe(std::uint64_t key, CompactTTEntry& out) const;
    bool probe(std::uint64_t key, TTEntry& out) const;

    void store(const CompactTTEntry& entry);
    void store(const TTEntry& entry);

    int hashfull_permille(std::uint8_t generation) const;

private:
    struct AtomicTTEntry {
        std::atomic<std::uint64_t> key_xor_payload{0};
        std::atomic<std::uint64_t> payload{0};
    };

    struct alignas(64) AtomicTTCluster {
        std::array<AtomicTTEntry, kTtClusterSize> entries{};
    };
    static_assert(sizeof(AtomicTTCluster) == 64, "AtomicTTCluster must fit one 64-byte cache line");

    static std::size_t index_for(std::uint64_t key, std::size_t mask) {
        return static_cast<std::size_t>((key ^ (key >> 32)) & mask);
    }

    std::size_t cluster_count_ = 0;
    std::size_t cluster_mask_ = 0;
    std::unique_ptr<AtomicTTCluster[]> clusters_;
    std::atomic<std::uint64_t> generation_counter_{0};
    std::atomic<std::size_t> hash_size_mb_{kDefaultHashSizeMb};
};

// 既存テスト・呼び出し元互換エイリアス。
using SharedTranspositionTable = TranspositionTable;

}  // namespace shogi

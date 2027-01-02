#pragma once

// 並列 df-pn 向けの固定予算・シャード分割共有証明／不詰ストア。
//
// 全ワーカーが単一の証明・不詰ストアを共有し、ワーカーごとのメモリ複製と
// 131K 件固定上限ハブによる同期停止を根絶する。
// 512 シャード＋各シャードのロックフリー Bloom フィルタにより、未登録局面の照会を
// ロック取得ゼロ（読み取り専用 Shared キャッシュ状態）で弾き、登録済み局面も 1 回のロックで
// Proof / Refutation を同時に照合する。

#include "tsume_proof_table.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace shogi::tsume_proof {

class SharedProofStore {
public:
    static constexpr std::size_t kShards = 512;
    static constexpr std::size_t kShardMask = kShards - 1;

    enum class ConclusionKind : std::uint8_t {
        None = 0,
        Proof,
        Refutation,
    };

    SharedProofStore();

    void configure(std::size_t total_proof_slots, std::size_t total_proofs,
                   std::size_t total_ref_slots, std::size_t total_refs);
    void clear();

    // Proof と Refutation を 1 回のロック（未登録ならロックゼロ）で同時照合する
    ConclusionKind find_conclusion(const Site& site, int remaining,
                                   Proof& out_proof, Refutation& out_ref) const;

    bool find_proof(const Site& site, int remaining, Proof& out) const;
    bool store_proof(const Site& site, Hand proof_hand, int length, std::uint64_t work,
                     bool* stored_new = nullptr);

    bool find_refutation(const Site& site, int remaining, Refutation& out) const;
    bool store_refutation(const Site& site, Hand disproof_hand, bool limited, int remaining,
                          std::uint64_t work, bool* stored_new = nullptr);

    std::size_t proof_count() const noexcept;
    std::size_t refutation_count() const noexcept;
    std::uint64_t discarded_count() const noexcept;
    int hashfull_permille() const noexcept;

private:
    static constexpr std::size_t kBloomWords = 256;  // 16384 bit / shard (総計 1 MiB、高負荷時の飽和抑制)
    static constexpr std::size_t kBloomBits = kBloomWords * 64;

    struct alignas(64) Shard {
        std::array<std::atomic<std::uint64_t>, kBloomWords> bloom{};
        std::atomic<std::size_t> live_proofs{0};
        std::atomic<std::size_t> live_refs{0};
        std::atomic<std::uint64_t> discarded{0};
        alignas(64) mutable std::mutex mutex;
        ProofChainStore proofs;
        RefutationChainStore refutations;

        bool maybe_contains(std::uint64_t board) const noexcept {
            const std::uint64_t h = board * 0x9E3779B97F4A7C15ULL;
            const std::size_t b1 = static_cast<std::size_t>(h >> 53) & (kBloomBits - 1);
            if (((bloom[b1 >> 6].load(std::memory_order_relaxed) >> (b1 & 63)) & 1ULL) == 0) {
                return false;
            }
            const std::size_t b2 = static_cast<std::size_t>(h >> 42) & (kBloomBits - 1);
            return ((bloom[b2 >> 6].load(std::memory_order_relaxed) >> (b2 & 63)) & 1ULL) != 0;
        }

        void mark_bloom(std::uint64_t board) noexcept {
            const std::uint64_t h = board * 0x9E3779B97F4A7C15ULL;
            const std::size_t b1 = static_cast<std::size_t>(h >> 53) & (kBloomBits - 1);
            const std::uint64_t m1 = std::uint64_t{1} << (b1 & 63);
            if ((bloom[b1 >> 6].load(std::memory_order_relaxed) & m1) == 0) {
                bloom[b1 >> 6].fetch_or(m1, std::memory_order_relaxed);
            }
            const std::size_t b2 = static_cast<std::size_t>(h >> 42) & (kBloomBits - 1);
            const std::uint64_t m2 = std::uint64_t{1} << (b2 & 63);
            if ((bloom[b2 >> 6].load(std::memory_order_relaxed) & m2) == 0) {
                bloom[b2 >> 6].fetch_or(m2, std::memory_order_relaxed);
            }
        }

        void clear_bloom() noexcept {
            for (auto& w : bloom) w.store(0, std::memory_order_relaxed);
        }
    };

    static std::size_t shard_index(std::uint64_t board_key) noexcept {
        return static_cast<std::size_t>(board_key ^ (board_key >> 16)) & kShardMask;
    }

    std::array<Shard, kShards> shards_;
    std::size_t total_max_proofs_ = kMaxProofs;
    std::size_t total_max_refs_ = std::size_t{1} << 20;
};

}  // namespace shogi::tsume_proof

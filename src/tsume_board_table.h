#pragma once

// 盤面ハッシュ（持ち駒除く）でクラスタ化した単一の共有統合置換表（Seqlock・7-way SoA）。
//
// 詰み結論（Proof）・不詰結論（Refutation）・途中見積もり（Estimate）を 1 つの 256 バイト
// （4 キャッシュライン）バケットへ統合し、以下を同時に実現する:
//  1) ミス時は先頭 1 キャッシュライン（seq + overflow_epoch + 7 盤鍵）のみの読込みで完結
//  2) 読出しはロック取得・アトミック書込みゼロ（Seqlock + relaxed atomic によるデータ競合フリー）
//  3) 並列ワーカー全員が結論だけでなく途中の (pn, dn) 見積もりも共有し重複探索を削減
//  4) 未確定ノードでも優越関係（持ち駒包含）による (pn, dn) 上下界流用が可能
//  5) 世代カウンタ（conclusion_epoch / search_epoch）により 4GB 表でも O(1) クリア

#include "tsume_proof_types.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace shogi::tsume_proof {

class UnifiedBoardTable {
public:
    static constexpr std::size_t kWays = 7;
    static constexpr std::size_t kBucketBytes = 256;
    static constexpr std::size_t kMinBuckets = 16;

    enum class EntryKind : std::uint8_t {
        Empty = 0,
        Estimate = 1,
        Proof = 2,
        Refutation = 3,
    };

    struct ProbeResult {
        enum class Kind : std::uint8_t {
            Miss = 0,
            Proof,
            Refutation,
            ExactEstimate,
            PrevEstimate,
            DominatedEstimate,
        };

        Kind kind = Kind::Miss;
        Numbers numbers{};
        Hand hand{};
        std::uint16_t aux = 0;           // Proof: length, Refutation: valid_up_to
        std::uint16_t min_dist = 0xFFFF; // 既知の最小深さ（DAG 二重カウント緩和・TCA 用）
        std::uint16_t over_proof_len = kNoLength;  // 残手数超過だが既証明詰みがある場合の最短手数
        bool limited = false;            // Refutation: valid_up_to != kRefutedAlways
        bool has_over_proof = false;

        // DominatedEstimate 用の上下界（優越局面から dn 下界/pn 上界、劣等局面から pn 下界/dn 上界）
        bool has_pn_lb = false;
        bool has_pn_ub = false;
        bool has_dn_lb = false;
        bool has_dn_ub = false;
        std::uint32_t pn_lb = 1;
        std::uint32_t pn_ub = kInfinite;
        std::uint32_t dn_lb = 1;
        std::uint32_t dn_ub = kInfinite;
    };

    UnifiedBoardTable() = default;
    ~UnifiedBoardTable();

    UnifiedBoardTable(const UnifiedBoardTable&) = delete;
    UnifiedBoardTable& operator=(const UnifiedBoardTable&) = delete;

    // 指定バイト予算に収まるバケット数を確保する（mmap / VirtualAlloc により即時 0 ページ確保）。
    bool configure_bytes(std::size_t budget_bytes);
    bool configure_buckets(std::size_t bucket_count);
    void release() noexcept;

    bool is_configured() const noexcept { return buckets_ != nullptr && bucket_count_ > 0; }
    std::size_t bucket_count() const noexcept { return bucket_count_; }
    std::size_t memory_bytes() const noexcept { return bucket_count_ * kBucketBytes; }

    // 新規 solve() 開始時に呼び出す（keep_conclusions == false なら結論・見積もりを O(1) 無効化）。
    void begin_search(bool keep_conclusions) noexcept;

    // 現在の search_epoch と run_tag から Estimate 用の 32-bit 世代タグを合成する。
    std::uint32_t make_estimate_gen(std::uint16_t run_tag) const noexcept {
        return (static_cast<std::uint32_t>(search_epoch_) << 16) | run_tag;
    }
    std::uint16_t search_epoch() const noexcept { return search_epoch_; }

    // 1 回のバケット走査で Proof / Refutation / Estimate（厳密・優越・前世代）を一括照合する。
    void probe(const Site& site, int remaining, std::uint8_t est_depth, std::uint32_t cur_est_gen,
               std::uint32_t prev_est_gen, std::uint32_t fallback_est_gen,
               ProbeResult& out) const noexcept;

    // バケット先頭キャッシュライン（seq + 7 盤鍵）を L1 キャッシュへ先行プリフェッチする。
    void prefetch(std::uint64_t board) const noexcept;

    // 結論のみを高速照会する（follow_line / proven_length / is_refuted_at 用）。
    bool find_proof(const Site& site, int remaining, Proof& out) const noexcept;
    bool find_refutation(const Site& site, int remaining, Refutation& out) const noexcept;

    bool store_proof(const Site& site, Hand proof_hand, int length, std::uint64_t work,
                     bool* stored_new = nullptr) noexcept;
    bool store_refutation(const Site& site, Hand disproof_hand, bool limited, int remaining,
                          std::uint64_t work, bool* stored_new = nullptr) noexcept;
    void store_estimate(const Site& site, std::uint8_t est_depth, std::uint32_t cur_est_gen,
                        Numbers numbers, std::uint64_t work, std::uint16_t depth) noexcept;

    std::size_t proof_count() const noexcept;
    std::size_t refutation_count() const noexcept;
    std::uint64_t discarded_count() const noexcept;
    int hashfull_permille(std::uint32_t cur_est_gen) const noexcept;

private:
    static constexpr std::uint64_t kHandMask = 0x00FFFFFFFFFFFFFFULL;
    static constexpr std::size_t kCounterStripes = 64;

    struct alignas(64) Bucket {
        // キャッシュライン 0（64 バイト）: Seqlock + オーバーフロー世代 + 7 盤鍵
        std::atomic<std::uint32_t> seq{0};
        std::atomic<std::uint16_t> overflow_epoch{0};
        std::atomic<std::uint16_t> evict_cursor{0};
        std::array<std::atomic<std::uint64_t>, kWays> boards{};

        // キャッシュライン 1（64 バイト）: 持駒(0..55) | kind(56..57) | limited(58) | est_depth(59..63)
        std::array<std::atomic<std::uint64_t>, kWays> hand_meta{};
        std::array<std::uint8_t, 8> pad1{};

        // キャッシュライン 2（64 バイト）: Estimate(pn, dn) / Proof(work, length) / Ref(work, valid_up_to)
        std::array<std::atomic<std::uint32_t>, kWays> val1{};
        std::array<std::atomic<std::uint32_t>, kWays> val2{};
        std::array<std::uint8_t, 8> pad2{};

        // キャッシュライン 3（64 バイト）: 世代タグ + 見積もり仕事量 + 最小深さ
        std::array<std::atomic<std::uint32_t>, kWays> gen{};
        std::array<std::atomic<std::uint16_t>, kWays> est_work{};
        std::array<std::atomic<std::uint16_t>, kWays> min_dist{};
        std::array<std::uint8_t, 8> pad3{};
    };

    static_assert(sizeof(Bucket) == kBucketBytes, "UnifiedBoardTable::Bucket must be 256 bytes");
    static_assert(alignof(Bucket) == 64, "UnifiedBoardTable::Bucket must be 64-byte aligned");

    struct alignas(64) CounterStripe {
        std::atomic<std::int64_t> proofs{0};
        std::atomic<std::int64_t> refs{0};
        std::atomic<std::uint64_t> discarded{0};
    };

    static std::uint64_t pack_hand_meta(Hand hand, EntryKind kind, bool limited,
                                        std::uint8_t est_depth) noexcept {
        return (hand.counts & kHandMask) |
               (static_cast<std::uint64_t>(static_cast<std::uint8_t>(kind) & 3U) << 56) |
               (static_cast<std::uint64_t>(limited ? 1U : 0U) << 58) |
               (static_cast<std::uint64_t>(est_depth & 31U) << 59);
    }

    static Hand unpack_hand(std::uint64_t hm) noexcept {
        Hand h;
        h.counts = hm & kHandMask;
        return h;
    }
    static EntryKind unpack_kind(std::uint64_t hm) noexcept {
        return static_cast<EntryKind>((hm >> 56) & 3U);
    }
    static bool unpack_limited(std::uint64_t hm) noexcept { return ((hm >> 58) & 1U) != 0; }
    static std::uint8_t unpack_est_depth(std::uint64_t hm) noexcept {
        return static_cast<std::uint8_t>((hm >> 59) & 31U);
    }

    std::size_t bucket_index(std::uint64_t board) const noexcept;
    std::size_t next_bucket_index(std::size_t idx) const noexcept {
        return (idx + 1 == bucket_count_) ? 0 : (idx + 1);
    }

    static std::uint32_t lock_bucket(Bucket& b) noexcept;
    static void unlock_bucket(Bucket& b, std::uint32_t locked_seq) noexcept;
    void zero_all_buckets() noexcept;
    void reset_counters() noexcept;

    bool store_proof_in_bucket(std::size_t idx, const Site& site, Hand proof_hand, int length,
                               std::uint32_t work_sat, bool allow_spill, bool* stored_new) noexcept;
    bool store_refutation_in_bucket(std::size_t idx, const Site& site, Hand disproof_hand,
                                    std::uint16_t valid, std::uint32_t work_sat, bool allow_spill,
                                    bool* stored_new) noexcept;

    Bucket* buckets_ = nullptr;
    std::size_t bucket_count_ = 0;
    std::size_t alloc_bytes_ = 0;
    bool mapped_memory_ = false;

    std::uint16_t conclusion_epoch_ = 1;
    std::uint16_t search_epoch_ = 1;
    std::array<CounterStripe, kCounterStripes> stripes_{};
};

}  // namespace shogi::tsume_proof

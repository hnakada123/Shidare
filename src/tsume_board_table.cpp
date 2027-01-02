// 盤面ハッシュでクラスタ化した単一の共有統合置換表（Seqlock・7-way）の実装。

#include "tsume_board_table.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace shogi::tsume_proof {

namespace {

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline std::uint64_t mix_board(std::uint64_t board) noexcept {
    std::uint64_t x = board * 0x9E3779B97F4A7C15ULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    return x;
}

inline std::uint64_t conclusion_evict_score(UnifiedBoardTable::EntryKind kind,
                                            std::uint32_t work,
                                            std::uint32_t aux) noexcept {
    if (kind == UnifiedBoardTable::EntryKind::Proof) {
        return static_cast<std::uint64_t>(work) + static_cast<std::uint64_t>(aux) * 4ULL + 32ULL;
    }
    return static_cast<std::uint64_t>(work) + (aux == kRefutedAlways ? 64ULL : 0ULL);
}

inline std::uint16_t pack_work16(std::uint64_t work) noexcept {
    return work >= 65535ULL ? std::uint16_t{65535} : static_cast<std::uint16_t>(work);
}

inline std::size_t ctz32(std::uint32_t mask) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, mask);
    return static_cast<std::size_t>(idx);
#else
    return static_cast<std::size_t>(__builtin_ctz(mask));
#endif
}

}  // namespace

UnifiedBoardTable::~UnifiedBoardTable() {
    release();
}

void UnifiedBoardTable::release() noexcept {
    if (buckets_ != nullptr) {
#if defined(_WIN32)
        if (mapped_memory_) {
            VirtualFree(buckets_, 0, MEM_RELEASE);
        } else {
            _aligned_free(buckets_);
        }
#elif defined(__unix__) || defined(__APPLE__)
        if (mapped_memory_) {
            munmap(buckets_, alloc_bytes_);
        } else {
            std::free(buckets_);
        }
#else
        std::free(buckets_);
#endif
        buckets_ = nullptr;
    }
    bucket_count_ = 0;
    alloc_bytes_ = 0;
    mapped_memory_ = false;
    reset_counters();
}

bool UnifiedBoardTable::configure_bytes(std::size_t budget_bytes) {
    const std::size_t count = std::max<std::size_t>(kMinBuckets, budget_bytes / kBucketBytes);
    return configure_buckets(count);
}

bool UnifiedBoardTable::configure_buckets(std::size_t bucket_count) {
    const std::size_t clamped = std::max<std::size_t>(kMinBuckets, bucket_count);
    if (buckets_ != nullptr && bucket_count_ == clamped) {
        begin_search(false);
        return true;
    }
    release();

    const std::size_t bytes = clamped * kBucketBytes;
    void* mem = nullptr;
    bool mapped = false;
#if defined(_WIN32)
    mem = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (mem != nullptr) {
        mapped = true;
    } else {
        mem = _aligned_malloc(bytes, 64);
        if (mem != nullptr) std::memset(mem, 0, bytes);
    }
#elif defined(__unix__) || defined(__APPLE__)
    mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem != MAP_FAILED) {
        mapped = true;
#if defined(MADV_HUGEPAGE)
        if (bytes >= (std::size_t{2} << 20)) {
            madvise(mem, bytes, MADV_HUGEPAGE);
        }
#endif
    } else {
        mem = nullptr;
        if (posix_memalign(&mem, 64, bytes) == 0 && mem != nullptr) {
            std::memset(mem, 0, bytes);
        } else {
            mem = nullptr;
        }
    }
#else
    mem = std::calloc(clamped, kBucketBytes);
#endif
    if (mem == nullptr) return false;

    buckets_ = static_cast<Bucket*>(mem);
    bucket_count_ = clamped;
    alloc_bytes_ = bytes;
    mapped_memory_ = mapped;
    conclusion_epoch_ = 1;
    search_epoch_ = 1;
    reset_counters();
    return true;
}

void UnifiedBoardTable::zero_all_buckets() noexcept {
    if (buckets_ == nullptr || alloc_bytes_ == 0) return;
#if defined(__unix__) || defined(__APPLE__)
    if (mapped_memory_) {
        // 4GB 級でも物理ページごと即座にゼロリセット（OS ゼロページへ戻す）
        if (madvise(buckets_, alloc_bytes_, MADV_DONTNEED) == 0) {
            return;
        }
    }
#endif
    std::memset(static_cast<void*>(buckets_), 0, alloc_bytes_);
}

void UnifiedBoardTable::reset_counters() noexcept {
    for (CounterStripe& s : stripes_) {
        s.proofs.store(0, std::memory_order_relaxed);
        s.refs.store(0, std::memory_order_relaxed);
        s.discarded.store(0, std::memory_order_relaxed);
    }
}

void UnifiedBoardTable::begin_search(bool keep_conclusions) noexcept {
    if (buckets_ == nullptr) return;
    bool need_zero = false;
    if (!keep_conclusions) {
        if (conclusion_epoch_ == 0xFFFEU) {
            need_zero = true;
            conclusion_epoch_ = 1;
        } else {
            ++conclusion_epoch_;
        }
        reset_counters();
    }
    if (search_epoch_ == 0xFFFEU) {
        need_zero = true;
        search_epoch_ = 1;
        if (!keep_conclusions) conclusion_epoch_ = 1;
    } else {
        ++search_epoch_;
    }
    if (need_zero) {
        zero_all_buckets();
        conclusion_epoch_ = 1;
        search_epoch_ = 1;
        reset_counters();
    }
}

std::size_t UnifiedBoardTable::bucket_index(std::uint64_t board) const noexcept {
    const std::uint64_t h = mix_board(board);
#if defined(__SIZEOF_INT128__)
    __extension__ using Uint128 = unsigned __int128;
    return static_cast<std::size_t>(
        (static_cast<Uint128>(h) * static_cast<Uint128>(bucket_count_)) >> 64);
#elif defined(_MSC_VER) && defined(_M_X64)
    return static_cast<std::size_t>(__umulh(h, static_cast<std::uint64_t>(bucket_count_)));
#else
    return static_cast<std::size_t>(h % bucket_count_);
#endif
}

void UnifiedBoardTable::prefetch(std::uint64_t board) const noexcept {
    if (buckets_ == nullptr || bucket_count_ == 0) return;
    const Bucket* ptr = buckets_ + bucket_index(board);
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#else
    (void)ptr;
#endif
}

std::uint32_t UnifiedBoardTable::lock_bucket(Bucket& b) noexcept {
    std::uint32_t s = b.seq.load(std::memory_order_relaxed);
    while (true) {
        if ((s & 1U) != 0) {
            cpu_pause();
            s = b.seq.load(std::memory_order_relaxed);
            continue;
        }
        if (b.seq.compare_exchange_weak(s, s + 1U, std::memory_order_acquire,
                                        std::memory_order_relaxed)) {
            return s + 1U;
        }
        cpu_pause();
    }
}

void UnifiedBoardTable::unlock_bucket(Bucket& b, std::uint32_t locked_seq) noexcept {
    b.seq.store(locked_seq + 1U, std::memory_order_release);
}

void UnifiedBoardTable::probe(const Site& site, int remaining, std::uint8_t est_depth,
                              std::uint32_t cur_est_gen, std::uint32_t prev_est_gen,
                              std::uint32_t fallback_est_gen, ProbeResult& out) const noexcept {
    out = ProbeResult{};
    if (buckets_ == nullptr || bucket_count_ == 0) return;

    const std::size_t primary_idx = bucket_index(site.board);
    const std::uint32_t conc_ep = conclusion_epoch_;

    bool has_proof = false;
    std::uint16_t best_proof_len = kNoLength;
    Hand best_proof_hand{};

    bool has_over_proof = false;
    std::uint16_t best_over_proof_len = kNoLength;

    bool has_ref = false;
    bool best_ref_always = false;
    std::uint16_t best_ref_valid = 0;
    Hand best_ref_hand{};

    bool has_exact_est = false;
    Numbers exact_est{};
    std::uint16_t exact_min_dist = 0xFFFF;

    bool has_prev_est = false;
    bool prev_is_primary = false;
    Numbers prev_est{};
    std::uint16_t prev_min_dist = 0xFFFF;

    bool has_pn_lb = false;
    bool has_pn_ub = false;
    bool has_dn_lb = false;
    bool has_dn_ub = false;
    std::uint32_t pn_lb = 1;
    std::uint32_t pn_ub = kInfinite;
    std::uint32_t dn_lb = 1;
    std::uint32_t dn_ub = kInfinite;
    std::uint16_t dom_min_dist = 0xFFFF;

    bool need_overflow = false;

    auto scan_one = [&](std::size_t idx, bool is_primary) noexcept {
        const Bucket& b = buckets_[idx];
        while (true) {
            const std::uint32_t s1 = b.seq.load(std::memory_order_acquire);
            if ((s1 & 1U) != 0) {
                cpu_pause();
                continue;
            }
            // キャッシュライン 0 のみを先に走査: 一致なしなら残り 3 キャッシュラインを読まずに終了
            std::uint32_t match_mask = 0;
            for (std::size_t i = 0; i < kWays; ++i) {
                if (b.boards[i].load(std::memory_order_relaxed) == site.board) {
                    match_mask |= (1U << i);
                }
            }
            const std::uint16_t ov =
                is_primary ? b.overflow_epoch.load(std::memory_order_relaxed) : std::uint16_t{0};
            if (match_mask == 0) {
                std::atomic_thread_fence(std::memory_order_acquire);
                if (b.seq.load(std::memory_order_relaxed) != s1) continue;
                if (is_primary && ov == conclusion_epoch_) need_overflow = true;
                return;
            }

            // ローカル結果（リトライ時に親の状態を汚さないよう一時変数へ積む）
            bool l_has_proof = false;
            std::uint16_t l_proof_len = kNoLength;
            Hand l_proof_hand{};

            bool l_has_over_proof = false;
            std::uint16_t l_over_proof_len = kNoLength;

            bool l_has_ref = false;
            bool l_ref_always = false;
            std::uint16_t l_ref_valid = 0;
            Hand l_ref_hand{};

            bool l_has_exact = false;
            Numbers l_exact{};
            std::uint16_t l_exact_md = 0xFFFF;

            bool l_has_prev = false;
            bool l_prev_primary = false;
            Numbers l_prev{};
            std::uint16_t l_prev_md = 0xFFFF;

            bool l_pn_lb_set = false;
            bool l_pn_ub_set = false;
            bool l_dn_lb_set = false;
            bool l_dn_ub_set = false;
            std::uint32_t l_pn_lb = 1;
            std::uint32_t l_pn_ub = kInfinite;
            std::uint32_t l_dn_lb = 1;
            std::uint32_t l_dn_ub = kInfinite;
            std::uint16_t l_dom_md = 0xFFFF;

            std::uint32_t m = match_mask;
            while (m != 0) {
                const std::size_t i = ctz32(m);
                m &= (m - 1U);

                const auto& entry = b.entries[i];
                const std::uint64_t hm = entry.hand_meta.load(std::memory_order_relaxed);
                const EntryKind kind = unpack_kind(hm);
                if (kind == EntryKind::Empty) continue;
                const std::uint32_t g = entry.gen.load(std::memory_order_relaxed);

                if (kind == EntryKind::Proof) {
                    if (g != conc_ep) continue;
                    const std::uint32_t len = entry.val2.load(std::memory_order_relaxed);
                    const Hand eh = unpack_hand(hm);
                    if (site.hand.covers(eh)) {
                        if (static_cast<int>(len) <= remaining) {
                            if (!l_has_proof || static_cast<std::uint16_t>(len) < l_proof_len) {
                                l_has_proof = true;
                                l_proof_len = static_cast<std::uint16_t>(len);
                                l_proof_hand = eh;
                            }
                        } else if (!l_has_over_proof ||
                                   static_cast<std::uint16_t>(len) < l_over_proof_len) {
                            l_has_over_proof = true;
                            l_over_proof_len = static_cast<std::uint16_t>(len);
                        }
                    }
                    continue;
                }
                if (kind == EntryKind::Refutation) {
                    if (g != conc_ep) continue;
                    const std::uint32_t valid = entry.val2.load(std::memory_order_relaxed);
                    const bool always = (valid == kRefutedAlways);
                    if (always || static_cast<int>(valid) >= remaining) {
                        const Hand eh = unpack_hand(hm);
                        if (eh.covers(site.hand)) {
                            if (!l_has_ref || (always && !l_ref_always)) {
                                l_has_ref = true;
                                l_ref_always = always;
                                l_ref_valid = static_cast<std::uint16_t>(valid);
                                l_ref_hand = eh;
                            }
                        }
                    }
                    continue;
                }
                // kind == Estimate（プライマリバケットにのみ格納。結論専用照会 cur_est_gen == 0 時は即スキップ）
                if (!is_primary || cur_est_gen == 0) continue;
                if (g != cur_est_gen && g != prev_est_gen && g != fallback_est_gen) continue;
                const std::uint8_t ed = unpack_est_depth(hm);
                const Hand eh = unpack_hand(hm);
                const std::uint32_t pn = entry.val1.load(std::memory_order_relaxed);
                const std::uint32_t dn = entry.val2.load(std::memory_order_relaxed);
                const std::uint16_t md = entry.min_dist.load(std::memory_order_relaxed);

                if (g == cur_est_gen && ed == est_depth) {
                    if (eh == site.hand) {
                        l_has_exact = true;
                        l_exact = {pn, dn};
                        l_exact_md = md;
                    } else if (pn > 0 && pn < kInfinite && dn > 0 && dn < kInfinite) {
                        if (site.hand.covers(eh)) {
                            // 現局面は eh より優等: true pn <= pn, true dn >= dn
                            if (!l_pn_ub_set || pn < l_pn_ub) {
                                l_pn_ub = pn;
                                l_pn_ub_set = true;
                            }
                            if (!l_dn_lb_set || dn > l_dn_lb) {
                                l_dn_lb = dn;
                                l_dn_lb_set = true;
                            }
                            if (md < l_dom_md) l_dom_md = md;
                        } else if (eh.covers(site.hand)) {
                            // 現局面は eh より劣等: true pn >= pn, true dn <= dn
                            if (!l_pn_lb_set || pn > l_pn_lb) {
                                l_pn_lb = pn;
                                l_pn_lb_set = true;
                            }
                            if (!l_dn_ub_set || dn < l_dn_ub) {
                                l_dn_ub = dn;
                                l_dn_ub_set = true;
                            }
                            if (md < l_dom_md) l_dom_md = md;
                        }
                    }
                } else if (prev_est_gen != 0 && g == prev_est_gen && ed == est_depth &&
                           eh == site.hand && pn > 0 && pn < kInfinite) {
                    l_has_prev = true;
                    l_prev_primary = true;
                    l_prev = {pn, dn};
                    l_prev_md = md;
                } else if (fallback_est_gen != 0 && !l_prev_primary && g == fallback_est_gen &&
                           ed == 0 && eh == site.hand && pn > 0 && pn < kInfinite) {
                    l_has_prev = true;
                    l_prev = {pn, dn};
                    l_prev_md = md;
                }
            }

            std::atomic_thread_fence(std::memory_order_acquire);
            if (b.seq.load(std::memory_order_relaxed) != s1) continue;

            if (is_primary && ov == conclusion_epoch_) need_overflow = true;
            if (l_has_proof && (!has_proof || l_proof_len < best_proof_len)) {
                has_proof = true;
                best_proof_len = l_proof_len;
                best_proof_hand = l_proof_hand;
            }
            if (l_has_over_proof &&
                (!has_over_proof || l_over_proof_len < best_over_proof_len)) {
                has_over_proof = true;
                best_over_proof_len = l_over_proof_len;
            }
            if (l_has_ref && (!has_ref || (l_ref_always && !best_ref_always))) {
                has_ref = true;
                best_ref_always = l_ref_always;
                best_ref_valid = l_ref_valid;
                best_ref_hand = l_ref_hand;
            }
            if (l_has_exact) {
                has_exact_est = true;
                exact_est = l_exact;
                exact_min_dist = l_exact_md;
            }
            if (l_has_prev && (!has_prev_est || (l_prev_primary && !prev_is_primary))) {
                has_prev_est = true;
                prev_is_primary = l_prev_primary;
                prev_est = l_prev;
                prev_min_dist = l_prev_md;
            }
            if (l_pn_lb_set) {
                if (!has_pn_lb || l_pn_lb > pn_lb) pn_lb = l_pn_lb;
                has_pn_lb = true;
            }
            if (l_pn_ub_set) {
                if (!has_pn_ub || l_pn_ub < pn_ub) pn_ub = l_pn_ub;
                has_pn_ub = true;
            }
            if (l_dn_lb_set) {
                if (!has_dn_lb || l_dn_lb > dn_lb) dn_lb = l_dn_lb;
                has_dn_lb = true;
            }
            if (l_dn_ub_set) {
                if (!has_dn_ub || l_dn_ub < dn_ub) dn_ub = l_dn_ub;
                has_dn_ub = true;
            }
            if (l_dom_md < dom_min_dist) dom_min_dist = l_dom_md;
            return;
        }
    };

    scan_one(primary_idx, true);
    if (need_overflow) {
        scan_one(next_bucket_index(primary_idx), false);
    }

    out.has_over_proof = has_over_proof;
    out.over_proof_len = best_over_proof_len;

    if (has_proof) {
        out.kind = ProbeResult::Kind::Proof;
        out.numbers = {0, kInfinite};
        out.hand = best_proof_hand;
        out.aux = best_proof_len;
        return;
    }
    if (has_ref) {
        out.kind = ProbeResult::Kind::Refutation;
        out.numbers = {kInfinite, 0};
        out.hand = best_ref_hand;
        out.aux = best_ref_valid;
        out.limited = !best_ref_always;
        return;
    }
    if (has_exact_est) {
        out.kind = ProbeResult::Kind::ExactEstimate;
        out.numbers = exact_est;
        out.min_dist = exact_min_dist;
        return;
    }
    if (has_prev_est) {
        out.kind = ProbeResult::Kind::PrevEstimate;
        out.numbers = prev_est;
        out.min_dist = prev_min_dist;
        return;
    }
    if (has_pn_lb || has_pn_ub || has_dn_lb || has_dn_ub) {
        out.kind = ProbeResult::Kind::DominatedEstimate;
        out.has_pn_lb = has_pn_lb;
        out.has_pn_ub = has_pn_ub;
        out.has_dn_lb = has_dn_lb;
        out.has_dn_ub = has_dn_ub;
        out.pn_lb = pn_lb;
        out.pn_ub = pn_ub;
        out.dn_lb = dn_lb;
        out.dn_ub = dn_ub;
        out.min_dist = dom_min_dist;
    }
}

bool UnifiedBoardTable::find_proof(const Site& site, int remaining, Proof& out) const noexcept {
    ProbeResult res;
    probe(site, remaining, 0, 0, 0, 0, res);
    if (res.kind == ProbeResult::Kind::Proof) {
        out.hand = res.hand;
        out.length = res.aux;
        out.next = 0;
        return true;
    }
    return false;
}

bool UnifiedBoardTable::find_refutation(const Site& site, int remaining,
                                        Refutation& out) const noexcept {
    ProbeResult res;
    probe(site, remaining, 0, 0, 0, 0, res);
    if (res.kind == ProbeResult::Kind::Refutation) {
        out.hand = res.hand;
        out.valid_up_to = res.aux;
        out.next = 0;
        return true;
    }
    return false;
}

bool UnifiedBoardTable::store_proof(const Site& site, Hand proof_hand, int length,
                                    std::uint64_t work, bool* stored_new) noexcept {
    if (stored_new) *stored_new = false;
    if (buckets_ == nullptr || bucket_count_ == 0) return false;
    const std::uint32_t work_sat = saturated(work, kInfinite);
    const std::size_t idx = bucket_index(site.board);
    if (store_proof_in_bucket(idx, site, proof_hand, length, work_sat, true, stored_new)) {
        return true;
    }
    return store_proof_in_bucket(next_bucket_index(idx), site, proof_hand, length, work_sat, false,
                                 stored_new);
}

bool UnifiedBoardTable::store_proof_in_bucket(std::size_t idx, const Site& site, Hand proof_hand,
                                              int length, std::uint32_t work_sat, bool allow_spill,
                                              bool* stored_new) noexcept {
    Bucket& b = buckets_[idx];
    const std::uint32_t conc_ep = conclusion_epoch_;
    const std::uint32_t search_ep = search_epoch_;
    const std::uint32_t len_u32 = static_cast<std::uint32_t>(std::clamp(length, 0, 0xFFFF));
    CounterStripe& stripe = stripes_[idx & (kCounterStripes - 1)];

    const std::uint32_t locked = lock_bucket(b);

    std::size_t replaced_slot = kWays;
    std::size_t empty_slot = kWays;
    std::size_t best_est_slot = kWays;
    std::uint64_t best_est_score = std::numeric_limits<std::uint64_t>::max();
    std::size_t best_conc_slot = kWays;
    std::uint64_t best_conc_score = std::numeric_limits<std::uint64_t>::max();
    std::int64_t proof_delta = 0;
    std::int64_t ref_delta = 0;
    std::uint64_t disc_delta = 0;

    for (std::size_t i = 0; i < kWays; ++i) {
        const std::uint64_t eb = b.boards[i].load(std::memory_order_relaxed);
        if (eb == 0) {
            if (empty_slot == kWays) empty_slot = i;
            continue;
        }
        auto& entry = b.entries[i];
        const std::uint64_t hm = entry.hand_meta.load(std::memory_order_relaxed);
        const EntryKind kind = unpack_kind(hm);
        const std::uint32_t g = entry.gen.load(std::memory_order_relaxed);

        const bool is_live_conc =
            (kind == EntryKind::Proof || kind == EntryKind::Refutation) && g == conc_ep;
        const bool is_live_est = (kind == EntryKind::Estimate) && ((g >> 16) == search_ep);

        if (!is_live_conc && !is_live_est) {
            if (empty_slot == kWays) empty_slot = i;
            continue;
        }

        if (is_live_conc && kind == EntryKind::Proof && eb == site.board) {
            const Hand eh = unpack_hand(hm);
            const std::uint32_t elen = entry.val2.load(std::memory_order_relaxed);
            const std::uint32_t ework = entry.val1.load(std::memory_order_relaxed);
            if (replaced_slot == kWays && proof_hand.covers(eh) && elen <= len_u32) {
                if (work_sat > ework) entry.val1.store(work_sat, std::memory_order_relaxed);
                unlock_bucket(b, locked);
                return true;
            }
            if (eh.covers(proof_hand) && len_u32 <= elen) {
                if (replaced_slot == kWays) {
                    entry.hand_meta.store(pack_hand_meta(proof_hand, EntryKind::Proof, false, 0),
                                          std::memory_order_relaxed);
                    entry.val1.store(std::max(ework, work_sat), std::memory_order_relaxed);
                    entry.val2.store(len_u32, std::memory_order_relaxed);
                    replaced_slot = i;
                } else {
                    b.boards[i].store(0, std::memory_order_relaxed);
                    entry.hand_meta.store(0, std::memory_order_relaxed);
                    --proof_delta;
                    if (empty_slot == kWays) empty_slot = i;
                }
                continue;
            }
        }

        // 無制限見積もりが新詰み結論に完全包含される場合は即解放してスロットを回収
        if (is_live_est && eb == site.board && unpack_est_depth(hm) == 0 &&
            unpack_hand(hm).covers(proof_hand)) {
            b.boards[i].store(0, std::memory_order_relaxed);
            entry.hand_meta.store(0, std::memory_order_relaxed);
            if (empty_slot == kWays) empty_slot = i;
            continue;
        }

        if (is_live_est) {
            const std::uint64_t sc = entry.est_work.load(std::memory_order_relaxed);
            if (sc < best_est_score) {
                best_est_score = sc;
                best_est_slot = i;
            }
        } else if (is_live_conc) {
            const std::uint64_t sc =
                conclusion_evict_score(kind, entry.val1.load(std::memory_order_relaxed),
                                       entry.val2.load(std::memory_order_relaxed));
            if (sc < best_conc_score) {
                best_conc_score = sc;
                best_conc_slot = i;
            }
        }
    }

    if (replaced_slot != kWays) {
        unlock_bucket(b, locked);
        if (proof_delta != 0) stripe.proofs.fetch_add(proof_delta, std::memory_order_relaxed);
        if (stored_new) *stored_new = true;
        return true;
    }

    std::size_t target = empty_slot;
    if (target == kWays) target = best_est_slot;
    if (target == kWays) {
        if (allow_spill) {
            b.overflow_epoch.store(conclusion_epoch_, std::memory_order_relaxed);
            unlock_bucket(b, locked);
            return false;
        }
        target = best_conc_slot;
        if (target == kWays) {
            const std::uint16_t cur = b.evict_cursor.load(std::memory_order_relaxed);
            target = cur % kWays;
            b.evict_cursor.store(static_cast<std::uint16_t>(cur + 1), std::memory_order_relaxed);
        }
        const EntryKind evicted_kind =
            unpack_kind(b.entries[target].hand_meta.load(std::memory_order_relaxed));
        if (evicted_kind == EntryKind::Proof) --proof_delta;
        else if (evicted_kind == EntryKind::Refutation) --ref_delta;
        ++disc_delta;
    }

    auto& slot = b.entries[target];
    b.boards[target].store(site.board, std::memory_order_relaxed);
    slot.hand_meta.store(pack_hand_meta(proof_hand, EntryKind::Proof, false, 0),
                         std::memory_order_relaxed);
    slot.val1.store(work_sat, std::memory_order_relaxed);
    slot.val2.store(len_u32, std::memory_order_relaxed);
    slot.gen.store(conc_ep, std::memory_order_relaxed);
    slot.est_work.store(0, std::memory_order_relaxed);
    slot.min_dist.store(0xFFFF, std::memory_order_relaxed);
    ++proof_delta;

    unlock_bucket(b, locked);

    if (proof_delta != 0) stripe.proofs.fetch_add(proof_delta, std::memory_order_relaxed);
    if (ref_delta != 0) stripe.refs.fetch_add(ref_delta, std::memory_order_relaxed);
    if (disc_delta != 0) stripe.discarded.fetch_add(disc_delta, std::memory_order_relaxed);
    if (stored_new) *stored_new = true;
    return true;
}

bool UnifiedBoardTable::store_refutation(const Site& site, Hand disproof_hand, bool limited,
                                         int remaining, std::uint64_t work,
                                         bool* stored_new) noexcept {
    if (stored_new) *stored_new = false;
    if (buckets_ == nullptr || bucket_count_ == 0) return false;
    const std::uint16_t valid =
        limited ? static_cast<std::uint16_t>(
                      std::clamp(remaining, 0, static_cast<int>(kRefutedAlways) - 1))
                : kRefutedAlways;
    const std::uint32_t work_sat = saturated(work, kInfinite);
    const std::size_t idx = bucket_index(site.board);
    if (store_refutation_in_bucket(idx, site, disproof_hand, valid, work_sat, true, stored_new)) {
        return true;
    }
    return store_refutation_in_bucket(next_bucket_index(idx), site, disproof_hand, valid, work_sat,
                                      false, stored_new);
}

bool UnifiedBoardTable::store_refutation_in_bucket(std::size_t idx, const Site& site,
                                                   Hand disproof_hand, std::uint16_t valid,
                                                   std::uint32_t work_sat, bool allow_spill,
                                                   bool* stored_new) noexcept {
    Bucket& b = buckets_[idx];
    const std::uint32_t conc_ep = conclusion_epoch_;
    const std::uint32_t search_ep = search_epoch_;
    const std::uint32_t valid_u32 = valid;
    const bool limited = (valid != kRefutedAlways);
    CounterStripe& stripe = stripes_[idx & (kCounterStripes - 1)];

    const std::uint32_t locked = lock_bucket(b);

    std::size_t replaced_slot = kWays;
    std::size_t empty_slot = kWays;
    std::size_t best_est_slot = kWays;
    std::uint64_t best_est_score = std::numeric_limits<std::uint64_t>::max();
    std::size_t best_conc_slot = kWays;
    std::uint64_t best_conc_score = std::numeric_limits<std::uint64_t>::max();
    std::int64_t proof_delta = 0;
    std::int64_t ref_delta = 0;
    std::uint64_t disc_delta = 0;

    for (std::size_t i = 0; i < kWays; ++i) {
        const std::uint64_t eb = b.boards[i].load(std::memory_order_relaxed);
        if (eb == 0) {
            if (empty_slot == kWays) empty_slot = i;
            continue;
        }
        auto& entry = b.entries[i];
        const std::uint64_t hm = entry.hand_meta.load(std::memory_order_relaxed);
        const EntryKind kind = unpack_kind(hm);
        const std::uint32_t g = entry.gen.load(std::memory_order_relaxed);

        const bool is_live_conc =
            (kind == EntryKind::Proof || kind == EntryKind::Refutation) && g == conc_ep;
        const bool is_live_est = (kind == EntryKind::Estimate) && ((g >> 16) == search_ep);

        if (!is_live_conc && !is_live_est) {
            if (empty_slot == kWays) empty_slot = i;
            continue;
        }

        if (is_live_conc && kind == EntryKind::Refutation && eb == site.board) {
            const Hand eh = unpack_hand(hm);
            const std::uint32_t evalid = entry.val2.load(std::memory_order_relaxed);
            const std::uint32_t ework = entry.val1.load(std::memory_order_relaxed);
            if (replaced_slot == kWays && eh.covers(disproof_hand) && evalid >= valid_u32) {
                if (work_sat > ework) entry.val1.store(work_sat, std::memory_order_relaxed);
                unlock_bucket(b, locked);
                return true;
            }
            if (disproof_hand.covers(eh) && valid_u32 >= evalid) {
                if (replaced_slot == kWays) {
                    entry.hand_meta.store(
                        pack_hand_meta(disproof_hand, EntryKind::Refutation, limited, 0),
                        std::memory_order_relaxed);
                    entry.val1.store(std::max(ework, work_sat), std::memory_order_relaxed);
                    entry.val2.store(valid_u32, std::memory_order_relaxed);
                    replaced_slot = i;
                } else {
                    b.boards[i].store(0, std::memory_order_relaxed);
                    entry.hand_meta.store(0, std::memory_order_relaxed);
                    --ref_delta;
                    if (empty_slot == kWays) empty_slot = i;
                }
                continue;
            }
        }

        if (is_live_est && eb == site.board && !limited && disproof_hand.covers(unpack_hand(hm))) {
            b.boards[i].store(0, std::memory_order_relaxed);
            entry.hand_meta.store(0, std::memory_order_relaxed);
            if (empty_slot == kWays) empty_slot = i;
            continue;
        }

        if (is_live_est) {
            const std::uint64_t sc = entry.est_work.load(std::memory_order_relaxed);
            if (sc < best_est_score) {
                best_est_score = sc;
                best_est_slot = i;
            }
        } else if (is_live_conc) {
            const std::uint64_t sc =
                conclusion_evict_score(kind, entry.val1.load(std::memory_order_relaxed),
                                       entry.val2.load(std::memory_order_relaxed));
            if (sc < best_conc_score) {
                best_conc_score = sc;
                best_conc_slot = i;
            }
        }
    }

    if (replaced_slot != kWays) {
        unlock_bucket(b, locked);
        if (ref_delta != 0) stripe.refs.fetch_add(ref_delta, std::memory_order_relaxed);
        if (stored_new) *stored_new = true;
        return true;
    }

    std::size_t target = empty_slot;
    if (target == kWays) target = best_est_slot;
    if (target == kWays) {
        if (allow_spill) {
            b.overflow_epoch.store(conclusion_epoch_, std::memory_order_relaxed);
            unlock_bucket(b, locked);
            return false;
        }
        target = best_conc_slot;
        if (target == kWays) {
            const std::uint16_t cur = b.evict_cursor.load(std::memory_order_relaxed);
            target = cur % kWays;
            b.evict_cursor.store(static_cast<std::uint16_t>(cur + 1), std::memory_order_relaxed);
        }
        const EntryKind evicted_kind =
            unpack_kind(b.entries[target].hand_meta.load(std::memory_order_relaxed));
        if (evicted_kind == EntryKind::Proof) --proof_delta;
        else if (evicted_kind == EntryKind::Refutation) --ref_delta;
        ++disc_delta;
    }

    auto& slot = b.entries[target];
    b.boards[target].store(site.board, std::memory_order_relaxed);
    slot.hand_meta.store(pack_hand_meta(disproof_hand, EntryKind::Refutation, limited, 0),
                         std::memory_order_relaxed);
    slot.val1.store(work_sat, std::memory_order_relaxed);
    slot.val2.store(valid_u32, std::memory_order_relaxed);
    slot.gen.store(conc_ep, std::memory_order_relaxed);
    slot.est_work.store(0, std::memory_order_relaxed);
    slot.min_dist.store(0xFFFF, std::memory_order_relaxed);
    ++ref_delta;

    unlock_bucket(b, locked);

    if (proof_delta != 0) stripe.proofs.fetch_add(proof_delta, std::memory_order_relaxed);
    if (ref_delta != 0) stripe.refs.fetch_add(ref_delta, std::memory_order_relaxed);
    if (disc_delta != 0) stripe.discarded.fetch_add(disc_delta, std::memory_order_relaxed);
    if (stored_new) *stored_new = true;
    return true;
}

void UnifiedBoardTable::store_estimate(const Site& site, std::uint8_t est_depth,
                                       std::uint32_t cur_est_gen, Numbers numbers,
                                       std::uint64_t work, std::uint16_t depth) noexcept {
    if (buckets_ == nullptr || bucket_count_ == 0) return;
    const std::size_t idx = bucket_index(site.board);
    Bucket& b = buckets_[idx];
    const std::uint32_t conc_ep = conclusion_epoch_;
    const std::uint32_t search_ep = search_epoch_;
    const std::uint64_t packed_hm =
        pack_hand_meta(site.hand, EntryKind::Estimate, false, est_depth);
    const std::uint16_t w16 = pack_work16(work);

    const std::uint32_t locked = lock_bucket(b);

    std::size_t empty_slot = kWays;
    std::size_t old_est_slot = kWays;
    std::uint64_t old_est_score = std::numeric_limits<std::uint64_t>::max();
    std::size_t cur_est_slot = kWays;
    std::uint64_t cur_est_score = std::numeric_limits<std::uint64_t>::max();

    for (std::size_t i = 0; i < kWays; ++i) {
        const std::uint64_t eb = b.boards[i].load(std::memory_order_relaxed);
        if (eb == 0) {
            if (empty_slot == kWays) empty_slot = i;
            continue;
        }
        auto& entry = b.entries[i];
        const std::uint64_t hm = entry.hand_meta.load(std::memory_order_relaxed);
        const EntryKind kind = unpack_kind(hm);
        const std::uint32_t g = entry.gen.load(std::memory_order_relaxed);

        const bool is_live_conc =
            (kind == EntryKind::Proof || kind == EntryKind::Refutation) && g == conc_ep;
        const bool is_live_est = (kind == EntryKind::Estimate) && ((g >> 16) == search_ep);

        if (!is_live_conc && !is_live_est) {
            if (empty_slot == kWays) empty_slot = i;
            continue;
        }
        if (is_live_conc) continue;  // 見積もりは確定結論を絶対に追い出さない

        if (eb == site.board && g == cur_est_gen && hm == packed_hm) {
            entry.val1.store(numbers.pn, std::memory_order_relaxed);
            entry.val2.store(numbers.dn, std::memory_order_relaxed);
            const std::uint16_t prev_w = entry.est_work.load(std::memory_order_relaxed);
            if (w16 > prev_w) entry.est_work.store(w16, std::memory_order_relaxed);
            const std::uint16_t prev_d = entry.min_dist.load(std::memory_order_relaxed);
            if (depth < prev_d) entry.min_dist.store(depth, std::memory_order_relaxed);
            unlock_bucket(b, locked);
            return;
        }

        const std::uint32_t epn = entry.val1.load(std::memory_order_relaxed);
        const std::uint32_t edn = entry.val2.load(std::memory_order_relaxed);
        const std::uint64_t ew = entry.est_work.load(std::memory_order_relaxed);
        const std::uint64_t score =
            ew * 4ULL + static_cast<std::uint64_t>(epn) + static_cast<std::uint64_t>(edn);

        if (g != cur_est_gen) {
            if (score < old_est_score) {
                old_est_score = score;
                old_est_slot = i;
            }
        } else if (epn != 0) {
            if (score < cur_est_score) {
                cur_est_score = score;
                cur_est_slot = i;
            }
        }
    }

    std::size_t target = empty_slot;
    if (target == kWays) target = old_est_slot;
    if (target == kWays) target = cur_est_slot;
    if (target == kWays) {
        // 全 7 枠が確定結論（または pn == 0 仮定詰み）で埋まっている場合はスキップ
        unlock_bucket(b, locked);
        return;
    }

    auto& slot = b.entries[target];
    b.boards[target].store(site.board, std::memory_order_relaxed);
    slot.hand_meta.store(packed_hm, std::memory_order_relaxed);
    slot.val1.store(numbers.pn, std::memory_order_relaxed);
    slot.val2.store(numbers.dn, std::memory_order_relaxed);
    slot.gen.store(cur_est_gen, std::memory_order_relaxed);
    slot.est_work.store(w16, std::memory_order_relaxed);
    slot.min_dist.store(depth, std::memory_order_relaxed);

    unlock_bucket(b, locked);
}

std::size_t UnifiedBoardTable::proof_count() const noexcept {
    std::int64_t total = 0;
    for (const CounterStripe& s : stripes_) {
        total += s.proofs.load(std::memory_order_relaxed);
    }
    return total > 0 ? static_cast<std::size_t>(total) : 0;
}

std::size_t UnifiedBoardTable::refutation_count() const noexcept {
    std::int64_t total = 0;
    for (const CounterStripe& s : stripes_) {
        total += s.refs.load(std::memory_order_relaxed);
    }
    return total > 0 ? static_cast<std::size_t>(total) : 0;
}

std::uint64_t UnifiedBoardTable::discarded_count() const noexcept {
    std::uint64_t total = 0;
    for (const CounterStripe& s : stripes_) {
        total += s.discarded.load(std::memory_order_relaxed);
    }
    return total;
}

int UnifiedBoardTable::hashfull_permille(std::uint32_t cur_est_gen) const noexcept {
    if (buckets_ == nullptr || bucket_count_ == 0) return 0;
    const std::size_t sample_buckets = std::min<std::size_t>(bucket_count_, 1024);
    const std::uint32_t conc_ep = conclusion_epoch_;
    std::size_t used = 0;
    for (std::size_t bi = 0; bi < sample_buckets; ++bi) {
        const Bucket& b = buckets_[bi];
        for (std::size_t i = 0; i < kWays; ++i) {
            if (b.boards[i].load(std::memory_order_relaxed) == 0) continue;
            const auto& entry = b.entries[i];
            const EntryKind kind = unpack_kind(entry.hand_meta.load(std::memory_order_relaxed));
            const std::uint32_t g = entry.gen.load(std::memory_order_relaxed);
            if (((kind == EntryKind::Proof || kind == EntryKind::Refutation) && g == conc_ep) ||
                (kind == EntryKind::Estimate && g == cur_est_gen)) {
                ++used;
            }
        }
    }
    const std::size_t total = sample_buckets * kWays;
    return static_cast<int>(std::min<std::size_t>((used * 1000ULL) / total, 1000));
}

}  // namespace shogi::tsume_proof

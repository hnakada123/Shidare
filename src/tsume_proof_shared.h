#pragma once

// 並列 df-pn 用の非同期結論共有ハブ（獲得免疫）・浅層混雑課金テーブル（空間ピグー税）・中断フラグ群。

#include "tsume_proof_table.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace shogi::tsume_proof {

// 最大 3 本の中断フラグをポーリングなしで一括監視する軽量グループ
struct StopGroup {
    std::array<const std::atomic_bool*, 3> flags{{nullptr, nullptr, nullptr}};

    bool is_stopped() const noexcept {
        for (const std::atomic_bool* flag : flags) {
            if (flag != nullptr && flag->load(std::memory_order_relaxed)) return true;
        }
        return false;
    }
};

// 並列 df-pn ワーカー間で経路非依存の確定結論（Proof / Refutation）を低頻度バッチ同期する共有ハブ。
// 数学的健全性:
//   - SharedProof{board, hand, length}: 同一盤面かつ攻方持駒 >= hand なら length 手以内に詰み
//   - SharedRefutation{board, hand, valid_up_to}: 同一盤面かつ攻方持駒 <= hand かつ残手数 <= valid_up_to なら不詰
class SharedLemmaHub {
public:
    struct SharedProof {
        std::uint64_t board = 0;
        Hand hand;
        std::uint16_t length = 0;
        std::uint16_t owner = 0;
    };

    struct SharedRefutation {
        std::uint64_t board = 0;
        Hand hand;
        std::uint16_t valid_up_to = 0;
        std::uint16_t owner = 0;
        std::uint32_t work = 0;
    };

    static constexpr std::size_t kMaxSharedProofs = 131072;
    static constexpr std::size_t kMaxSharedRefs = 131072;

    void set_limits(std::size_t max_proofs, std::size_t max_refs) {
        std::lock_guard<std::mutex> lock(mutex_);
        max_proofs_ = std::max<std::size_t>(1024, max_proofs);
        max_refs_ = std::max<std::size_t>(1024, max_refs);
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        proofs_.clear();
        refs_.clear();
        if (proofs_.capacity() < 4096) proofs_.reserve(4096);
        if (refs_.capacity() < 4096) refs_.reserve(4096);
        proof_count_.store(0, std::memory_order_relaxed);
        ref_count_.store(0, std::memory_order_relaxed);
    }

    std::size_t shared_proof_count() const {
        return proof_count_.load(std::memory_order_relaxed);
    }
    std::size_t shared_ref_count() const {
        return ref_count_.load(std::memory_order_relaxed);
    }

    // ワーカーの出庫バッファを一括登録し、他ワーカーの新着分を取り出す
    void sync(std::uint16_t worker_id,
              std::vector<SharedProof>& out_proofs,
              std::vector<SharedRefutation>& out_refs,
              std::size_t& proof_cursor,
              std::size_t& ref_cursor,
              std::vector<SharedProof>& in_proofs,
              std::vector<SharedRefutation>& in_refs) {
        in_proofs.clear();
        in_refs.clear();
        const bool has_out = !out_proofs.empty() || !out_refs.empty();
        const bool has_in = proof_count_.load(std::memory_order_acquire) > proof_cursor ||
                            ref_count_.load(std::memory_order_acquire) > ref_cursor;
        if (!has_out && !has_in) return;

        std::lock_guard<std::mutex> lock(mutex_);
        if (!out_proofs.empty() && proofs_.size() < max_proofs_) {
            const std::size_t room = max_proofs_ - proofs_.size();
            const std::size_t count = std::min(room, out_proofs.size());
            proofs_.insert(proofs_.end(), out_proofs.begin(),
                           out_proofs.begin() + static_cast<std::ptrdiff_t>(count));
            proof_count_.store(proofs_.size(), std::memory_order_release);
        }
        out_proofs.clear();

        if (!out_refs.empty() && refs_.size() < max_refs_) {
            const std::size_t room = max_refs_ - refs_.size();
            const std::size_t count = std::min(room, out_refs.size());
            refs_.insert(refs_.end(), out_refs.begin(),
                         out_refs.begin() + static_cast<std::ptrdiff_t>(count));
            ref_count_.store(refs_.size(), std::memory_order_release);
        }
        out_refs.clear();

        while (proof_cursor < proofs_.size()) {
            const SharedProof& p = proofs_[proof_cursor++];
            if (p.owner != worker_id) in_proofs.push_back(p);
        }
        while (ref_cursor < refs_.size()) {
            const SharedRefutation& r = refs_[ref_cursor++];
            if (r.owner != worker_id) in_refs.push_back(r);
        }
    }

private:
    std::mutex mutex_;
    std::size_t max_proofs_ = kMaxSharedProofs;
    std::size_t max_refs_ = kMaxSharedRefs;
    std::vector<SharedProof> proofs_;
    std::vector<SharedRefutation> refs_;
    std::atomic<std::size_t> proof_count_{0};
    std::atomic<std::size_t> ref_count_{0};
};

// 並列 df-pn 浅層ブランチの動的散開用・空間ピグー混雑課金テーブル（Virtual Loss、16KB）
class CongestionTable {
public:
    static constexpr std::size_t kSize = 4096;
    static constexpr std::size_t kMask = kSize - 1;

    void clear() {
        for (auto& count : counts_) count.store(0, std::memory_order_relaxed);
    }
    void enter(std::uint64_t key) {
        counts_[index_of(key)].fetch_add(1, std::memory_order_relaxed);
    }
    void leave(std::uint64_t key) {
        counts_[index_of(key)].fetch_sub(1, std::memory_order_relaxed);
    }
    std::uint32_t load(std::uint64_t key) const {
        return counts_[index_of(key)].load(std::memory_order_relaxed);
    }

private:
    static std::size_t index_of(std::uint64_t key) {
        return static_cast<std::uint32_t>(key ^ (key >> 17)) & kMask;
    }

    std::array<std::atomic<std::uint32_t>, kSize> counts_{};
};

// 各ワーカーのバッチ共有入出力バッファとカーソル管理
struct WorkerSyncState {
    std::vector<SharedLemmaHub::SharedProof> out_proofs;
    std::vector<SharedLemmaHub::SharedRefutation> out_refs;
    std::vector<SharedLemmaHub::SharedProof> in_proofs;
    std::vector<SharedLemmaHub::SharedRefutation> in_refs;
    std::size_t proof_cursor = 0;
    std::size_t ref_cursor = 0;

    void reset() {
        out_proofs.clear();
        out_refs.clear();
        in_proofs.clear();
        in_refs.clear();
        proof_cursor = 0;
        ref_cursor = 0;
    }

    void sync_into(SharedLemmaHub& hub, std::uint16_t worker_id, ProofTable& table) {
        hub.sync(worker_id, out_proofs, out_refs, proof_cursor, ref_cursor, in_proofs, in_refs);
        for (const auto& p : in_proofs) {
            table.store_proof(Site{p.board, p.hand}, p.hand, static_cast<int>(p.length));
        }
        for (const auto& r : in_refs) {
            const bool limited = (r.valid_up_to != kRefutedAlways);
            table.store_refutation(Site{r.board, r.hand}, r.hand, limited,
                                   static_cast<int>(r.valid_up_to), r.work);
        }
    }
};

}  // namespace shogi::tsume_proof

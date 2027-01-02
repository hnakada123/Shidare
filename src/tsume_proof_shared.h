#pragma once

// 並列 df-pn 用の浅層混雑課金テーブル（空間ピグー税・キャッシュライン整列）と中断フラグ群。

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace shogi::tsume_proof {

class UnifiedBoardTable;

// 探索中の共有/ローカル UnifiedBoardTable を進捗監視スレッドから寿命安全に参照するためのハンドル。
// 探索ノード展開中は一切ロックせず、solve_request の開始・終了時と定期進捗抽出時のみミューテックスを使う。
class LiveBoardTable {
public:
    void attach(const UnifiedBoardTable* table) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        table_ = table;
        ++users_;
    }

    void detach() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (users_ > 0 && --users_ == 0) table_ = nullptr;
    }

    void update_est_gen(std::uint32_t gen) noexcept {
        est_gen_.store(gen, std::memory_order_relaxed);
    }

    template <typename Fn>
    void with_table(Fn&& fn) const {
        std::lock_guard<std::mutex> lock(mu_);
        if (table_ != nullptr) {
            fn(*table_, est_gen_.load(std::memory_order_relaxed));
        }
    }

private:
    mutable std::mutex mu_;
    const UnifiedBoardTable* table_ = nullptr;
    int users_ = 0;
    std::atomic<std::uint32_t> est_gen_{0};
};

class LiveBoardTableGuard {
public:
    LiveBoardTableGuard(LiveBoardTable* live, const UnifiedBoardTable* table) noexcept
        : live_(live) {
        if (live_ != nullptr && table != nullptr) {
            live_->attach(table);
        } else {
            live_ = nullptr;
        }
    }

    ~LiveBoardTableGuard() {
        if (live_ != nullptr) live_->detach();
    }

    LiveBoardTableGuard(const LiveBoardTableGuard&) = delete;
    LiveBoardTableGuard& operator=(const LiveBoardTableGuard&) = delete;

private:
    LiveBoardTable* live_ = nullptr;
};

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

// 並列 df-pn 浅層ブランチの動的散開用・空間ピグー混雑課金テーブル（Virtual Loss）。
// 各スロットを 64 バイトキャッシュラインへ整列し、複数スレッド間の偽共有を完全に排除する（64 KiB）。
class CongestionTable {
public:
    static constexpr std::size_t kSize = 1024;
    static constexpr std::size_t kMask = kSize - 1;

    void clear() noexcept {
        for (Slot& slot : slots_) {
            slot.count.store(0, std::memory_order_relaxed);
        }
    }
    void enter(std::uint64_t key) noexcept {
        slots_[index_of(key)].count.fetch_add(1, std::memory_order_relaxed);
    }
    void leave(std::uint64_t key) noexcept {
        slots_[index_of(key)].count.fetch_sub(1, std::memory_order_relaxed);
    }
    std::uint32_t load(std::uint64_t key) const noexcept {
        return slots_[index_of(key)].count.load(std::memory_order_relaxed);
    }

private:
    struct alignas(64) Slot {
        std::atomic<std::uint32_t> count{0};
    };

    static std::size_t index_of(std::uint64_t key) noexcept {
        return static_cast<std::size_t>(key ^ (key >> 17) ^ (key >> 34)) & kMask;
    }

    std::array<Slot, kSize> slots_{};
};

}  // namespace shogi::tsume_proof

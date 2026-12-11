#pragma once

// 並列 df-pn 用の浅層混雑課金テーブル（空間ピグー税・キャッシュライン整列）と中断フラグ群。

#include "tsume_proof_table.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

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

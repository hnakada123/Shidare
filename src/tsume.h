#pragma once

#include "parallel.h"
#include "position.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace shogi {

// Limit は「指定深さ内に詰みがない」ことを表し、不詰の証明ではない。
enum class TsumeStatus { Mate, NoMate, Limit, Timeout, Cancelled };

const char* tsume_status_text(TsumeStatus status) noexcept;

struct TsumeRunOptions {
    // 1 回の探索で調べるノード数の上限（0 は無制限）。
    std::uint64_t node_limit = 0;
    // ルート（ply == 0）で除外する初手の一覧（MultiPV 用の複数解探索で使う。nullptr で無効）。
    const std::vector<Move>* excluded_root_moves = nullptr;
    // 探索中の進捗（合算ノード数・共有ノード上限・現在深さ・探索中のルート手 CompactMove::raw()）。
    std::atomic<std::uint64_t>* shared_nodes = nullptr;
    std::uint64_t shared_node_limit = 0;
    std::atomic<int>* progress_depth = nullptr;
    std::atomic<std::uint32_t>* current_move_raw = nullptr;
};

struct TsumeResult {
    TsumeStatus status = TsumeStatus::Limit;
    Move move{};  // 攻方手番: 詰む手 / 玉方手番: 最長抵抗または逃れの手
    int plies = 0;
    std::uint64_t nodes = 0;
};

// 王手の連続による詰みを深さ優先の反復深化で探索する。
// 協調器（TsumeSearch）が共有置換表とワーカースレッド群を所有し、軽量 Worker が探索を実行する。
// 1 つのインスタンスを同時に複数スレッドから使ってはならない。
class TsumeSearch {
public:
    static constexpr int kMaxPlies = 63;

    TsumeSearch();
    ~TsumeSearch();
    TsumeSearch(const TsumeSearch&) = delete;
    TsumeSearch& operator=(const TsumeSearch&) = delete;
    TsumeSearch(TsumeSearch&&) noexcept;
    TsumeSearch& operator=(TsumeSearch&&) noexcept;

    // position から attacker が王手を続けて max_plies 手以内に詰むかを調べる。
    // 深さ 1,3,5,…（玉方手番なら 0,2,4,…）と延ばし、最初に確定した結果を返す。
    // time_limit_ms == 0 は時間無制限（stop による中断は可能）。
    // also_stop（省略可）が true になっても中断する（並行する別の探索が先に結論を出したときに使う）。
    TsumeResult solve(const Position& position, Color attacker, int max_plies,
                      int time_limit_ms, const std::atomic_bool& stop, int threads = 1,
                      const std::atomic_bool* also_stop = nullptr,
                      const TsumeRunOptions& options = {});

    // solve() で確定した詰み（first_result）から詰みまでの全手順を反復深化で復元する。
    // 成功時は line_out に詰み手順を格納して true を返す（消費ノード数は extra_nodes_out へ加算）。
    bool reconstruct_line(const Position& position, Color attacker, const TsumeResult& first_result,
                          bool timed, std::chrono::steady_clock::time_point deadline,
                          const std::atomic_bool& stop, int threads,
                          const std::atomic_bool* also_stop,
                          const TsumeRunOptions& options,
                          std::vector<Move>& line_out,
                          std::uint64_t& extra_nodes_out);

private:
    static constexpr std::uint8_t kUnknown = 0xFF;
    static constexpr std::uint8_t kFlagNoMate = 1;
    static constexpr std::size_t kBucketSize = 4;
    static constexpr std::size_t kInitialBuckets = std::size_t{1} << 12;  // 16K entries (256 KiB)
    static constexpr std::size_t kMaxBuckets = std::size_t{1} << 19;      // 2M entries (32 MiB)

    // ロックレス共有置換表エントリ（16 バイト）。4 件 = 64 バイトキャッシュライン 1 本。
    struct AtomicEntry {
        std::atomic<std::uint64_t> key_xor_data{0};
        std::atomic<std::uint64_t> data{0};
    };

    struct alignas(64) Bucket {
        std::array<AtomicEntry, kBucketSize> entries;
    };
    static_assert(sizeof(Bucket) == 64, "TsumeSearch TT Bucket must be 64 bytes");

    struct Entry {
        std::uint64_t key = 0;
        CompactMove move{};                   // 共通 20-bit CompactMove をそのまま格納
        std::uint16_t generation = 0;         // 0 は空
        std::uint8_t mate_plies = kUnknown;   // 証明済みの詰み手数
        std::uint8_t limit_depth = kUnknown;  // この深さまで詰みなし
        std::uint8_t flags = 0;               // kFlagNoMate: 不詰確定
    };

    struct Worker;

    void prepare_table(Color attacker);
    void grow_table(std::size_t new_buckets);
    void new_generation();
    void insert_entry(const Entry& entry);

    static std::uint64_t pack_entry(const Entry& entry) noexcept;
    static Entry unpack_entry(std::uint64_t key, std::uint64_t data) noexcept;

    Color table_attacker_ = Color::Black;

    std::unique_ptr<Bucket[]> table_;
    std::size_t bucket_count_ = 0;
    std::uint16_t generation_ = 1;
    std::size_t live_entries_ = 0;

    std::unique_ptr<ParallelTeam> team_;
    std::vector<std::unique_ptr<Worker>> workers_;
};

}  // namespace shogi

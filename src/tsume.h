#pragma once

#include "position.h"
#include "parallel.h"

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

struct TsumeResult {
    TsumeStatus status = TsumeStatus::Limit;
    Move move{};  // 攻方手番: 詰む手 / 玉方手番: 最長抵抗または逃れの手
    int plies = 0;
    std::uint64_t nodes = 0;
};

// 王手の連続による詰みを深さ優先の反復深化で探索する。
// 1 つのインスタンスを同時に複数スレッドから使ってはならない（スレッドごとに別インスタンスを持つ）。
class TsumeSearch {
public:
    static constexpr int kMaxPlies = 63;

    TsumeSearch();

    // 1 回の探索で調べるノード数の上限（0 は無制限）。
    void set_node_limit(std::uint64_t limit) { node_limit_ = limit; }
    // ルート（ply == 0）で除外する初手の一覧（MultiPV 用の複数解探索で使う。nullptr で無効）。
    void set_excluded_root_moves(const std::vector<Move>* excluded) { excluded_root_moves_ = excluded; }
    // 探索中の進捗（合算ノード数・共有ノード上限・現在深さ・探索中のルート手）を原子変数へ書き出す。
    void set_live_stats(std::atomic<std::uint64_t>* shared_nodes, std::uint64_t shared_node_limit = 0,
                        std::atomic<int>* progress_depth = nullptr,
                        std::atomic<std::uint16_t>* current_move_packed = nullptr) {
        shared_nodes_ = shared_nodes;
        shared_node_limit_ = shared_node_limit;
        progress_depth_ = progress_depth;
        current_move_packed_ = current_move_packed;
    }
    static Move unpack_root_move(std::uint16_t packed, const Position& position) {
        return unpack_move(packed, position);
    }

    // position から attacker が王手を続けて max_plies 手以内に詰むかを調べる。
    // 深さ 1,3,5,…（玉方手番なら 0,2,4,…）と延ばし、最初に確定した結果を返す。
    // time_limit_ms == 0 は時間無制限（stop による中断は可能）。
    // also_stop（省略可）が true になっても中断する（並行する別の探索が先に結論を出したときに使う）。
    TsumeResult solve(const Position& position, Color attacker, int max_plies,
                      int time_limit_ms, const std::atomic_bool& stop, int threads = 1,
                      const std::atomic_bool* also_stop = nullptr);

private:
    // ロックレス共有置換表エントリ（16 バイト）。
    // key_xor_data に (key ^ data) を保存し、並列読み出し時の不整合（torn read）を弾く。
    struct AtomicEntry {
        std::atomic<std::uint64_t> key_xor_data{0};
        std::atomic<std::uint64_t> data{0};
    };

    // 置換表エントリの内容。詰み・不詰の証明は深さによらず再利用し、
    // 深さ打ち切りは「その深さまで詰みなし」としてだけ使う。
    struct Entry {
        std::uint64_t key = 0;
        std::uint16_t move = 0;               // 圧縮した最善手
        std::uint16_t generation = 0;         // 0 は空
        std::uint8_t mate_plies = kUnknown;   // 証明済みの詰み手数（kUnknown なら未証明）
        std::uint8_t limit_depth = kUnknown;  // この深さまで詰みなし（kUnknown なら未証明）
        std::uint8_t flags = 0;               // kFlagNoMate: 不詰確定
    };

    static constexpr std::uint8_t kUnknown = 0xFF;
    static constexpr std::uint8_t kFlagNoMate = 1;
    static constexpr std::size_t kBucketSize = 4;
    static constexpr std::size_t kInitialTableSize = std::size_t{1} << 12;
    static constexpr std::size_t kParallelMinTableSize = std::size_t{1} << 16;
    static constexpr std::size_t kMaxTableSize = std::size_t{1} << 21;

    TsumeResult visit(int remaining, int ply);
    TsumeResult visit_parallel(int remaining, int ply, const std::vector<Move>& moves);
    void prepare(Color attacker, const std::atomic_bool& stop, const std::atomic_bool* also_stop,
                 std::chrono::steady_clock::time_point deadline);
    void prepare_worker(Color attacker, const std::atomic_bool& stop,
                        const std::atomic_bool* also_stop,
                        std::chrono::steady_clock::time_point deadline,
                        AtomicEntry* shared_table, std::size_t table_size,
                        std::uint16_t generation, std::uint64_t node_limit,
                        std::atomic<std::uint64_t>* shared_nodes,
                        std::uint64_t shared_node_limit);
    bool stop_requested() const {
        return stop_->load(std::memory_order_relaxed) ||
               (also_stop_ != nullptr && also_stop_->load(std::memory_order_relaxed));
    }
    void flush_live_nodes();
    bool node_limit_reached() const;
    bool is_excluded_root_move(const Move& move) const;
    bool probe(std::uint64_t key, int remaining, TsumeResult& result) const;
    void store(std::uint64_t key, int remaining, const TsumeResult& result);
    void insert_entry(const Entry& entry);
    void grow_table(std::size_t new_size);
    void new_generation();
    static std::uint64_t pack_entry(const Entry& entry);
    static Entry unpack_entry(std::uint64_t key, std::uint64_t data);
    static std::uint16_t pack_move(const Move& move);
    static Move unpack_move(std::uint16_t packed, const Position& position);

    Position position_;
    Color attacker_ = Color::Black;
    Color table_attacker_ = Color::Black;
    const std::atomic_bool* stop_ = nullptr;
    const std::atomic_bool* also_stop_ = nullptr;
    std::chrono::steady_clock::time_point deadline_;
    std::uint64_t nodes_ = 0;
    std::uint64_t reported_nodes_ = 0;
    std::uint64_t node_limit_ = 0;
    std::atomic<std::uint64_t>* shared_nodes_ = nullptr;
    std::uint64_t shared_node_limit_ = 0;
    std::atomic<int>* progress_depth_ = nullptr;
    std::atomic<std::uint16_t>* current_move_packed_ = nullptr;
    const std::vector<Move>* excluded_root_moves_ = nullptr;
    std::array<std::vector<Move>, kMaxPlies + 1> move_stack_;
    std::unique_ptr<AtomicEntry[]> owned_table_;
    AtomicEntry* table_ = nullptr;
    std::size_t table_size_ = 0;
    bool shared_table_ = false;
    std::uint16_t generation_ = 1;
    std::size_t live_entries_ = 0;
    std::size_t added_entries_ = 0;
    int threads_ = 1;
    std::unique_ptr<ParallelTeam> team_;
    std::vector<TsumeSearch> workers_;
    const std::atomic_size_t* root_cutoff_ = nullptr;
    std::size_t root_index_ = 0;
};

}  // namespace shogi

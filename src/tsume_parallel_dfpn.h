#pragma once

// 空間ピグー混雑課金＋シャード分割共有証明ストア＋ポートフォリオによる常駐並列 df-pn 探索。

#include "position.h"
#include "tsume_board_table.h"
#include "tsume_dfpn.h"
#include "tsume_proof_shared.h"
#include "tsume_proof_store.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace shogi {

// 常駐ワーカースレッドプールによる並列証明数探索（df-pn）。
//
// 全ワーカーが単一の固定予算・シャード分割 SharedProofStore を共有し、
// 以下の 3 機構を組み合わせてメモリ効率と並列スケーリングを両立する:
//  1) 空間ピグー混雑課金（キャッシュライン整列 CongestionTable）: 浅層で他ワーカー探索中の枝へ課税し自動で別枝へ散開
//  2) シャード分割共有証明／不詰ストア（SharedProofStore）: 256 シャードで即時共有し、8 倍メモリ複製と 131K 上限を撤廃
//  3) ポートフォリオ多様化＋暫定最短手数共有（shared_best_plies）: Worker 0 は標準設定で下限性能を保証
//
// 全ワーカーは StopGroup で local_stop_ / job_stop_ / job_also_stop_ をポーリングなしで直接監視する。
// プール使用中の同時呼び出し・単スレッド時は、再利用可能な単一ソルバスロット（最大 2 基）へ即座にフォールバックする。
class TsumeParallelDfpnSearch {
public:
    using Result = TsumeDfpnSearch::Result;
    using Status = TsumeDfpnSearch::Status;
    static constexpr int kNoPlyLimit = TsumeDfpnSearch::kNoPlyLimit;
    static constexpr int kMaxThreads = 64;

    struct ParallelOptions {
        bool enable_portfolio = true;
        bool enable_pigou = true;
        bool enable_lemma_sharing = true;
        bool enable_shared_best_plies = true;
        int pigou_depth_limit = 64;
        std::uint32_t pigou_mult = 2;
        std::uint32_t pigou_add = 4;
    };

    struct RunOptions {
        bool use_learned_order = false;
        bool verify_min_length = true;
        std::uint64_t node_limit = 0;
        const std::vector<Move>* excluded_root_moves = nullptr;
        std::atomic<std::uint64_t>* shared_nodes = nullptr;
        std::atomic<int>* progress_depth = nullptr;
        std::atomic<int>* progress_hashfull = nullptr;
        std::atomic<int>* progress_best_plies = nullptr;
        tsume_proof::LiveBoardTable* live_board_table = nullptr;
    };

    // 既定スレッド数（論理スレッド数の半分を [1, 4] に収める）
    static int default_thread_count();

    explicit TsumeParallelDfpnSearch(int threads = default_thread_count());
    TsumeParallelDfpnSearch(int threads, ParallelOptions options,
                            TsumeDfpnSearch::TableLimits table_limits = TsumeDfpnSearch::TableLimits{});
    ~TsumeParallelDfpnSearch();
    TsumeParallelDfpnSearch(const TsumeParallelDfpnSearch&) = delete;
    TsumeParallelDfpnSearch& operator=(const TsumeParallelDfpnSearch&) = delete;

    int thread_count() const { return thread_count_; }
    const TsumeDfpnSearch::TableLimits& table_limits() const { return table_limits_; }
    std::size_t last_shared_proofs() const { return shared_board_table_.proof_count(); }
    std::size_t last_shared_refs() const { return shared_board_table_.refutation_count(); }

    void request_abort();

    Result solve(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                 const std::atomic_bool& stop, const std::atomic_bool* also_stop = nullptr,
                 bool use_learned_order = false);

    Result solve_line(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                      const std::atomic_bool& stop, const std::atomic_bool* also_stop = nullptr,
                      bool use_learned_order = false);

    Result solve_ex(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                    const std::atomic_bool& stop, const std::atomic_bool* also_stop,
                    bool want_line, const RunOptions& run_options);

private:
    Result run_search(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                      const std::atomic_bool& stop, const std::atomic_bool* also_stop,
                      bool want_line, const RunOptions& run_options);
    Result run_pooled_single(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                             const std::atomic_bool& stop, const std::atomic_bool* also_stop,
                             bool want_line, const RunOptions& run_options);
    Result collect_result(bool want_line, bool require_exact, bool externally_stopped) const;
    void configure_workers();
    void worker_loop(int worker_index);
    void shutdown();

    int thread_count_ = 1;
    ParallelOptions options_;
    TsumeDfpnSearch::TableLimits table_limits_;
    std::mutex busy_mutex_;

    tsume_proof::UnifiedBoardTable shared_board_table_;
    tsume_proof::CongestionTable congestion_;
    std::atomic<int> shared_best_plies_{tsume_proof::kUnlimited};
    std::atomic_bool aborted_permanently_{false};
    std::atomic_bool local_stop_{false};
    std::atomic<int> winner_{-1};

    std::vector<TsumeDfpnSearch> solvers_;
    std::vector<tsume_internal::DfpnConfig> worker_configs_;
    std::vector<Result> results_;
    std::vector<std::thread> threads_;

    std::mutex fallback_mutex_;
    std::vector<std::unique_ptr<TsumeDfpnSearch>> fallback_idle_;

    Position job_pos_;
    Color job_attacker_ = Color::Black;
    int job_max_plies_ = kNoPlyLimit;
    int job_time_limit_ms_ = 0;
    bool job_want_line_ = false;
    RunOptions job_run_options_{};
    std::atomic<std::uint64_t> internal_shared_nodes_{0};
    const std::atomic_bool* job_stop_ = nullptr;
    const std::atomic_bool* job_also_stop_ = nullptr;

    std::mutex sync_mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::uint64_t epoch_ = 0;
    int active_workers_ = 0;
    bool shutdown_ = false;
};

}  // namespace shogi

#pragma once

// USI エンジンの設定ドメインモデル・非同期探索コントローラ状態機械・メモリ予算調停器。

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "position.h"
#include "search.h"
#include "time_manager.h"
#include "tsume_solver.h"
#include "usi_options.h"

namespace shogi {

class TsumeParallelDfpnSearch;

struct EngineConfig {
    struct SearchDefaults {
        int threads = usi::kDefaultThreads;
        int multi_pv = usi::kDefaultMultiPv;
        bool usi_ponder = usi::kDefaultUsiPonder;
        bool show_currline = false;
        bool show_refutations = false;
        bool limit_strength = false;
        int strength = SearchOptions::kDefaultStrength;
        bool analyse_mode = false;
        int resign_value = usi::kDefaultResignValue;
        std::uint64_t nodes_limit = 0;
        bool use_state_space_time = true;
        bool use_reverse_futility = true;
        bool use_null_move = true;
        bool use_qsearch_pruning = true;
        bool use_dfpn_mate = true;
    } search;

    struct TsumeConfig {
        bool tsume_mode = false;
        bool use_learned_order = false;
        TsumePostSearchLevel post_search_level = TsumePostSearchLevel::MinLength;
        TsumeScoreCalculation score_calculation = TsumeScoreCalculation::Ponanza;
        int pv_interval_ms = 1000;
        bool root_is_and_if_checked = true;
    } tsume;

    TimeSettings time{};
    PositionRules rules = playing_rules();

    struct BookConfig {
        bool own_book = usi::kDefaultOwnBook;
        std::string dir = usi::kDefaultBookDir;
        std::string file = usi::kDefaultBookFile;
        bool loaded = false;
    } book;

    bool eval_file_configured = false;
    bool debug = false;

    // GUI は、両玉が入玉しても詰みか入玉宣言まで対局を続ける。点数だけで終局とみなすと、
    // 攻めるのをやめて入玉を目指し、点数で勝っている局面でも投了を返してしまう。
    static PositionRules playing_rules() {
        PositionRules rules;
        rules.impasse_ends_game = false;
        return rules;
    }

    SearchOptions base_search_options() const;
    SearchOptions parse_go_tokens(const std::vector<std::string>& tokens, std::size_t start_index,
                                  const Position& position, bool apply_limits = true) const;
};

// 通常探索 TT と詰将棋 df-pn プール間で Hash 予算を一元調停する。
class MemoryBudgetCoordinator {
public:
    explicit MemoryBudgetCoordinator(std::size_t initial_hash_mb);
    ~MemoryBudgetCoordinator();

    MemoryBudgetCoordinator(const MemoryBudgetCoordinator&) = delete;
    MemoryBudgetCoordinator& operator=(const MemoryBudgetCoordinator&) = delete;

    std::size_t configured_hash_mb() const { return configured_hash_mb_; }

    // ユーザー指定の Hash 容量へ変更する（詰みプールを先に解放してピークメモリ倍増を防ぐ）。
    bool set_hash_mb(std::size_t requested_mb, Search& search);

    // 通常探索・bench 開始前に詰みプールを解放し、通常探索 TT を設定容量へ復元する。
    bool prepare_for_normal_search(Search& search);

    // go mate 用に df-pn プールを取得する（必要なら通常 TT を 16 MB へ退避する）。
    TsumeParallelDfpnSearch* acquire_dfpn_pool(int dfpn_threads, Search& search);

    void release_tsume_pool();

private:
    static constexpr std::size_t kNormalTtParkMb = 16;

    std::size_t configured_hash_mb_ = 16;
    TsumeDfpnPoolPtr mate_dfpn_pool_;
    std::size_t mate_dfpn_pool_hash_mb_ = 0;
};

enum class SearchMode {
    Idle,
    NormalSearch,
    Pondering,
    MateSearch,
    TsumeSearch,
    Stopping,
};

struct SearchWaitPolicy {
    bool wait_infinite = false;
    bool wait_ponder = false;
    bool wait_until_deadline = false;
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();
    std::function<void()> on_before_wait;
};

// go / go mate / go tsume の非同期スレッド・停止・ponderhit・出力抑止を 1 つの状態機械で管理する。
class SearchController {
public:
    SearchController();
    ~SearchController();

    SearchController(const SearchController&) = delete;
    SearchController& operator=(const SearchController&) = delete;

    using TaskFn = std::function<void(std::atomic_bool& stop, SearchWaitPolicy& wait)>;
    using PublishFn = std::function<void()>;

    void launch(SearchMode mode, SearchWaitPolicy initial_wait, TaskFn task, PublishFn publish);
    void stop(bool report_result = false);
    void ponderhit();

    bool should_suppress_info() const {
        return suppress_info_.load(std::memory_order_acquire);
    }
    std::shared_ptr<std::atomic<std::int64_t>> ponder_hit_time() const {
        return ponder_hit_time_;
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_thread_;
    SearchMode mode_ = SearchMode::Idle;
    std::atomic_bool stop_requested_{false};
    std::atomic_bool suppress_info_{false};
    bool suppress_result_ = false;
    bool ponderhit_ = false;
    std::shared_ptr<std::atomic<std::int64_t>> ponder_hit_time_;
};

}  // namespace shogi

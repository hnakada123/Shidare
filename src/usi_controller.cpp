#include "usi_controller.h"

#include <algorithm>
#include <exception>
#include <system_error>

#include "usi_protocol.h"

namespace shogi {

namespace {

bool is_go_keyword(const std::string& token) {
    static constexpr const char* kKeywords[] = {
        "searchmoves", "depth", "movetime", "ponder", "nodes", "btime", "wtime",
        "binc", "winc", "byoyomi", "infinite", "movestogo", "mate",
    };
    for (const char* kw : kKeywords) {
        if (token == kw) return true;
    }
    return false;
}

}  // namespace

SearchOptions EngineConfig::base_search_options() const {
    SearchOptions options;
    options.use_state_space_time = search.use_state_space_time;
    options.use_reverse_futility = search.use_reverse_futility;
    options.use_null_move = search.use_null_move;
    options.use_qsearch_pruning = search.use_qsearch_pruning;
    options.use_dfpn_mate = search.use_dfpn_mate;
    options.threads = std::clamp(search.threads, 1, usi::kMaxThreads);
    options.multi_pv = std::clamp(search.multi_pv, 1, usi::kMaxMultiPv);
    options.show_currline = search.show_currline;
    options.show_refutations = search.show_refutations;
    options.limit_strength = search.limit_strength && !search.analyse_mode;
    options.strength = search.strength;
    return options;
}

SearchOptions EngineConfig::parse_go_tokens(const std::vector<std::string>& tokens,
                                            std::size_t start_index,
                                            const Position& position,
                                            bool apply_limits) const {
    SearchOptions options = base_search_options();
    int movetime = 0;
    int black_time = 0;
    int white_time = 0;
    int black_inc = 0;
    int white_inc = 0;
    int byoyomi = 0;
    bool has_clock = false;

    for (std::size_t i = start_index; i < tokens.size(); ++i) {
        const std::string& token = tokens[i];
        if (token == "searchmoves") {
            options.restrict_searchmoves = true;
            while (i + 1 < tokens.size() && !is_go_keyword(tokens[i + 1])) {
                options.searchmoves.push_back(tokens[++i]);
            }
        } else if (token == "movestogo" && i + 1 < tokens.size()) {
            options.moves_to_go = std::max(0, usi::parse_int(tokens[++i]));
        } else if (token == "depth" && i + 1 < tokens.size()) {
            options.max_depth = std::clamp(usi::parse_int(tokens[++i], options.max_depth), 1, kMaxDepth);
        } else if (token == "movetime" && i + 1 < tokens.size()) {
            movetime = std::max(1, usi::parse_int(tokens[++i]));
        } else if (token == "ponder") {
            options.ponder = true;
        } else if (token == "nodes" && i + 1 < tokens.size()) {
            options.node_limit = std::max<std::uint64_t>(1, usi::parse_uint64(tokens[++i], 0));
        } else if (token == "btime" && i + 1 < tokens.size()) {
            has_clock = true;
            black_time = usi::parse_int(tokens[++i]);
        } else if (token == "wtime" && i + 1 < tokens.size()) {
            has_clock = true;
            white_time = usi::parse_int(tokens[++i]);
        } else if (token == "binc" && i + 1 < tokens.size()) {
            has_clock = true;
            black_inc = usi::parse_int(tokens[++i]);
        } else if (token == "winc" && i + 1 < tokens.size()) {
            has_clock = true;
            white_inc = usi::parse_int(tokens[++i]);
        } else if (token == "byoyomi" && i + 1 < tokens.size()) {
            has_clock = true;
            byoyomi = usi::parse_int(tokens[++i]);
        } else if (token == "infinite") {
            options.infinite = true;
        }
    }

    if (movetime > 0) {
        options.time_limit_ms = movetime;
    } else if (!options.infinite && has_clock) {
        const bool black_to_move = position.side_to_move() == Color::Black;
        ClockInput clock;
        clock.ply = position.ply_count();
        clock.remaining_ms = black_to_move ? black_time : white_time;
        clock.increment_ms = black_to_move ? black_inc : white_inc;
        clock.byoyomi_ms = byoyomi;
        clock.moves_to_go = options.moves_to_go;
        const TimeAllocation allocation = allocate_time(clock, time);
        options.time_limit_ms = allocation.soft_ms;
        options.hard_time_limit_ms = allocation.hard_ms;
        options.adaptive_time = allocation.adaptive;
        options.byoyomi_only = allocation.byoyomi_only;
    }

    if (apply_limits) {
        if (search.nodes_limit > 0) {
            options.node_limit = options.node_limit > 0
                                     ? std::min(options.node_limit, search.nodes_limit)
                                     : search.nodes_limit;
        }
        options.apply_strength_limit();
    }
    return options;
}

MemoryBudgetCoordinator::MemoryBudgetCoordinator(std::size_t initial_hash_mb)
    : configured_hash_mb_(std::clamp(initial_hash_mb, usi::kMinHashSizeMb, usi::kMaxHashSizeMb)) {}

MemoryBudgetCoordinator::~MemoryBudgetCoordinator() = default;

bool MemoryBudgetCoordinator::set_hash_mb(std::size_t requested_mb, Search& search) {
    requested_mb = std::clamp(requested_mb, usi::kMinHashSizeMb, usi::kMaxHashSizeMb);
    release_tsume_pool();
    if (!search.set_hash_size_mb(requested_mb)) {
        return false;
    }
    configured_hash_mb_ = requested_mb;
    return true;
}

bool MemoryBudgetCoordinator::prepare_for_normal_search(Search& search) {
    if (mate_dfpn_pool_hash_mb_ > 0) {
        release_tsume_pool();
    }
    if (search.hash_size_mb() != configured_hash_mb_) {
        return search.set_hash_size_mb(configured_hash_mb_);
    }
    return true;
}

TsumeParallelDfpnSearch* MemoryBudgetCoordinator::acquire_dfpn_pool(int dfpn_threads, Search& search) {
    // Hash 増加に対して単調増加するメモリ予算（16MB -> 32..256MB の逆転縮小を解消）
    const std::size_t mate_hash_mb = std::max<std::size_t>(kNormalTtParkMb, configured_hash_mb_);
    if (configured_hash_mb_ > kNormalTtParkMb && search.hash_size_mb() > kNormalTtParkMb) {
        search.set_hash_size_mb(kNormalTtParkMb);
    }
    if (!mate_dfpn_pool_ || tsume_dfpn_pool_threads(*mate_dfpn_pool_) != dfpn_threads ||
        mate_dfpn_pool_hash_mb_ != mate_hash_mb) {
        mate_dfpn_pool_.reset();
        mate_dfpn_pool_hash_mb_ = 0;
        try {
            mate_dfpn_pool_ = create_tsume_dfpn_pool(dfpn_threads, mate_hash_mb);
            mate_dfpn_pool_hash_mb_ = mate_hash_mb;
        } catch (const std::exception&) {
            mate_dfpn_pool_.reset();
            mate_dfpn_pool_hash_mb_ = 0;
            return nullptr;
        }
    }
    return mate_dfpn_pool_.get();
}

void MemoryBudgetCoordinator::release_tsume_pool() {
    mate_dfpn_pool_.reset();
    mate_dfpn_pool_hash_mb_ = 0;
}

SearchController::SearchController()
    : ponder_hit_time_(std::make_shared<std::atomic<std::int64_t>>(0)) {}

SearchController::~SearchController() {
    stop(false);
}

void SearchController::launch(SearchMode mode, SearchWaitPolicy initial_wait,
                              TaskFn task, PublishFn publish) {
    stop(false);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        mode_ = mode;
        ponderhit_ = false;
        suppress_result_ = false;
        suppress_info_.store(false, std::memory_order_release);
        stop_requested_.store(false, std::memory_order_release);
        ponder_hit_time_->store(0, std::memory_order_release);
    }

    auto body = [this, wait = std::move(initial_wait),
                 task = std::move(task),
                 publish = std::move(publish)]() mutable {
        if (task) {
            try {
                task(stop_requested_, wait);
            } catch (const std::exception& error) {
                usi::ProtocolOutput{} << "info string search error " << error.what() << std::endl;
                wait.wait_infinite = false;
                wait.wait_ponder = false;
                wait.wait_until_deadline = false;
            }
        }

        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (wait.wait_infinite || wait.wait_ponder) {
                cv_.wait(lock, [this, &wait]() {
                    return stop_requested_.load(std::memory_order_acquire) ||
                           suppress_result_ ||
                           (!wait.wait_infinite && (!wait.wait_ponder || ponderhit_));
                });
            } else if (wait.wait_until_deadline && !suppress_result_) {
                if (wait.on_before_wait) {
                    auto before_wait = std::move(wait.on_before_wait);
                    lock.unlock();
                    before_wait();
                    lock.lock();
                }
                const auto stopped = [this]() {
                    return stop_requested_.load(std::memory_order_acquire) || suppress_result_;
                };
                if (!stopped()) {
                    if (wait.deadline == std::chrono::steady_clock::time_point::max()) {
                        cv_.wait(lock, stopped);
                    } else {
                        cv_.wait_until(lock, wait.deadline, stopped);
                    }
                }
            }

            const bool should_publish = !suppress_result_ && static_cast<bool>(publish);
            if (!should_publish) {
                mode_ = SearchMode::Idle;
                ponderhit_ = false;
            }
            lock.unlock();

            if (should_publish) {
                publish();
                lock.lock();
                mode_ = SearchMode::Idle;
                ponderhit_ = false;
                lock.unlock();
            }
        }
        cv_.notify_all();
    };

    try {
        worker_thread_ = std::thread(std::move(body));
    } catch (const std::system_error& error) {
        usi::ProtocolOutput{} << "info string thread launch failed " << error.what() << std::endl;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            mode_ = SearchMode::Idle;
            ponderhit_ = false;
        }
        cv_.notify_all();
        if (publish) {
            publish();
        }
    }
}

void SearchController::stop(bool report_result) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (mode_ != SearchMode::Idle) {
            mode_ = SearchMode::Stopping;
        }
        suppress_result_ = !report_result;
        suppress_info_.store(!report_result, std::memory_order_release);
        stop_requested_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    mode_ = SearchMode::Idle;
    ponderhit_ = false;
    suppress_result_ = false;
    suppress_info_.store(false, std::memory_order_release);
}

void SearchController::ponderhit() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (mode_ == SearchMode::Pondering) {
        ponderhit_ = true;
        mode_ = SearchMode::NormalSearch;
        ponder_hit_time_->store(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count(),
            std::memory_order_release);
        cv_.notify_all();
    }
}

}  // namespace shogi

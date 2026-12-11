// 詰将棋の解答・玉方応手判定: 反復深化の探索と証明数探索を同時に動かし、先に出た結論を返す。
//
// - 反復深化の探索は、短い問題をすぐ解き、手順も決まった順（候補の順）で選ぶ。ただし調べるのは
//   TsumeSearch::kMaxPlies 手までで、長手数の問題は時間内に調べきれない。「何手かけても詰まない」ことも、
//   王手が尽きる局面でしか確かめられない。
// - 証明数探索は、長手数の詰みと、王手が続くだけで詰まない局面の不詰を確かめられる。
// どちらの結論も「最短の手数の詰み」か「不詰」なので、食い違わない。

#include "tsume_solver.h"

#include "tsume_dfpn.h"
#include "tsume_parallel_dfpn.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>

namespace shogi {

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<int> g_extra_threads{0};
std::mutex g_shared_pool_mutex;
std::shared_ptr<TsumeParallelDfpnSearch> g_shared_pool;

// 1 つの探索の結果（solve_tsume 用）。concluded なら status は Mate か NoMate
struct Outcome {
    bool concluded = false;
    TsumeSolution::Status status = TsumeSolution::Status::Unknown;
    int plies = 0;
    Move best_move{};
    std::vector<Move> line;
    std::uint64_t nodes = 0;
};

// 1 つの探索の結果（solve_tsume_defense 用）
struct DefenseOutcome {
    bool concluded = false;
    TsumeResult result;
};

// line が、position から attacker 側の王手の連続で合法に進み、最後に詰んでいる手順か
bool is_mating_line(Position position, Color attacker, const std::vector<Move>& line) {
    if (line.empty()) {
        return position.side_to_move() != attacker &&
               position.is_in_check(position.side_to_move()) && !position.has_legal_move();
    }
    for (const Move& move : line) {
        if (!move.is_valid()) return false;
        const bool attack = position.side_to_move() == attacker;
        // 合法手かどうかは、USI の表記で合法手と照らして確かめる
        if (!position.apply_usi_move(position.move_to_usi(move))) return false;
        if (attack && !position.is_in_check(position.side_to_move())) return false;
    }
    return position.side_to_move() != attacker && position.is_in_check(position.side_to_move()) &&
           !position.has_legal_move();
}

// 残りの時間（ミリ秒）。時間無制限なら 0、期限を過ぎていれば -1
int remaining_ms(bool timed, Clock::time_point deadline) {
    if (!timed) return 0;
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    return left <= 0 ? -1 : static_cast<int>(left);
}

struct LiveStats {
    std::atomic<std::uint64_t>* shared_nodes = nullptr;
    std::uint64_t shared_node_limit = 0;
    std::atomic<int>* iter_depth = nullptr;
    std::atomic<int>* dfpn_depth = nullptr;
    std::atomic<int>* hashfull = nullptr;
    std::atomic<int>* best_plies = nullptr;
    std::atomic<std::uint16_t>* currmove_packed = nullptr;
};

// 反復深化の探索で解く。detail_level に応じて手数のみ・初手・全手順を返す。
// reached_limit: 上限の手数まで調べて、詰みが無かった
Outcome solve_iteratively(const Position& position, Color attacker, bool timed, Clock::time_point deadline,
                          const std::atomic_bool& stop, const std::atomic_bool& also_stop, int threads,
                          bool auto_budget, TsumeDetailLevel detail_level,
                          const std::vector<Move>* excluded_root_moves, const LiveStats& stats,
                          bool& reached_limit) {
    TsumeThreadBudget::Grant budget_grant;
    const int use_threads = auto_budget
                                ? (budget_grant = TsumeThreadBudget::acquire(), budget_grant.total_threads())
                                : std::max(1, threads);
    TsumeSearch solver;
    solver.set_live_stats(stats.shared_nodes, stats.shared_node_limit, stats.iter_depth,
                          stats.currmove_packed);
    Position work = position;
    std::uint64_t total_nodes = 0;
    const auto solve = [&](int depth, bool at_root) {
        solver.set_excluded_root_moves(at_root ? excluded_root_moves : nullptr);
        const int millis = remaining_ms(timed, deadline);
        if (millis < 0) {
            TsumeResult expired;
            expired.status = TsumeStatus::Timeout;
            return expired;
        }
        TsumeResult res = solver.solve(work, attacker, depth, millis, stop, use_threads, &also_stop);
        total_nodes += res.nodes;
        return res;
    };

    Outcome outcome;
    TsumeResult result = solve(TsumeSearch::kMaxPlies, true);
    outcome.nodes = total_nodes;
    reached_limit = result.status == TsumeStatus::Limit;
    if (result.status == TsumeStatus::NoMate) {
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::NoMate;
        return outcome;
    }
    if (result.status != TsumeStatus::Mate) return outcome;

    if (detail_level == TsumeDetailLevel::LengthOnly) {
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::Mate;
        outcome.plies = result.plies;
        outcome.best_move = result.move;
        return outcome;
    }
    if (detail_level == TsumeDetailLevel::FirstMove) {
        if (result.plies > 0 && !result.move.is_valid()) return outcome;
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::Mate;
        outcome.plies = result.plies;
        outcome.best_move = result.move;
        return outcome;
    }

    std::vector<Move> line;
    while (result.status == TsumeStatus::Mate && result.plies > 0) {
        if (!result.move.is_valid()) break;
        if (!work.apply_usi_move(work.move_to_usi(result.move))) break;
        line.push_back(result.move);
        result = solve(result.plies - 1, false);
    }
    outcome.nodes = total_nodes;
    if (result.status == TsumeStatus::Mate && result.plies == 0 &&
        is_mating_line(position, attacker, line)) {
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::Mate;
        outcome.plies = static_cast<int>(line.size());
        if (!line.empty()) outcome.best_move = line.front();
        outcome.line = std::move(line);
    }
    return outcome;
}

TsumeDfpnSearch::Result run_dfpn(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                                 const std::atomic_bool& stop, const std::atomic_bool& also_stop,
                                 int dfpn_threads, bool auto_budget, bool want_line,
                                 const TsumeParallelDfpnSearch::RunOptions& run_options,
                                 TsumeParallelDfpnSearch* dfpn_pool, std::size_t hash_mb = 0) {
    TsumeThreadBudget::Grant budget_grant;
    if (auto_budget) {
        budget_grant = TsumeThreadBudget::acquire(dfpn_threads);
    }
    if (dfpn_pool != nullptr) {
        return dfpn_pool->solve_ex(position, attacker, max_plies, time_limit_ms, stop, &also_stop,
                                   want_line, run_options);
    }
    const TsumeDfpnSearch::TableLimits limits =
        hash_mb > 0 ? TsumeDfpnSearch::TableLimits::for_memory_mb(
                          std::max<std::size_t>(16, hash_mb / static_cast<std::size_t>(std::max(1, dfpn_threads))))
                    : TsumeDfpnSearch::TableLimits{};
    if (dfpn_threads > 1) {
        TsumeParallelDfpnSearch parallel(dfpn_threads, TsumeParallelDfpnSearch::ParallelOptions{}, limits);
        return parallel.solve_ex(position, attacker, max_plies, time_limit_ms, stop, &also_stop,
                                 want_line, run_options);
    }
    TsumeDfpnSearch solver(limits);
    solver.set_use_learned_order(run_options.use_learned_order);
    solver.set_node_limit(run_options.node_limit);
    TsumeDfpnSearch::SearchOptions opts;
    opts.verify_min_length = run_options.verify_min_length;
    opts.excluded_root_moves = run_options.excluded_root_moves;
    opts.shared_nodes = run_options.shared_nodes;
    opts.shared_node_limit = run_options.shared_nodes != nullptr ? run_options.node_limit : 0;
    opts.progress_depth = run_options.progress_depth;
    opts.progress_hashfull = run_options.progress_hashfull;
    opts.progress_best_plies = run_options.progress_best_plies;
    solver.set_search_options(opts);
    return want_line ? solver.solve_line(position, attacker, max_plies, time_limit_ms, stop, &also_stop)
                     : solver.solve(position, attacker, max_plies, time_limit_ms, stop, &also_stop);
}

// 証明数探索で解く（手数は限らない）。verify_min_length に応じて最短確定または高速発見を行う
Outcome solve_by_proof_numbers(const Position& position, Color attacker, int time_limit_ms,
                               const std::atomic_bool& stop, const std::atomic_bool& also_stop,
                               int dfpn_threads, bool auto_budget,
                               const TsumeParallelDfpnSearch::RunOptions& run_options,
                               TsumeParallelDfpnSearch* dfpn_pool, TsumeDetailLevel detail_level,
                               std::size_t hash_mb) {
    Outcome outcome;
    const bool want_line = (detail_level == TsumeDetailLevel::FullLine);
    TsumeDfpnSearch::Result result =
        run_dfpn(position, attacker, TsumeDfpnSearch::kNoPlyLimit, time_limit_ms, stop, also_stop,
                 dfpn_threads, auto_budget, want_line, run_options, dfpn_pool, hash_mb);
    outcome.nodes = result.nodes;
    if (result.status == TsumeDfpnSearch::Status::NoMate) {
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::NoMate;
    } else if (result.status == TsumeDfpnSearch::Status::Mate &&
               (!run_options.verify_min_length || result.exact)) {
        if (detail_level == TsumeDetailLevel::LengthOnly) {
            outcome.concluded = true;
            outcome.status = TsumeSolution::Status::Mate;
            outcome.plies = result.plies;
            outcome.best_move = result.move;
        } else if (detail_level == TsumeDetailLevel::FirstMove) {
            if (result.plies == 0 || result.move.is_valid()) {
                outcome.concluded = true;
                outcome.status = TsumeSolution::Status::Mate;
                outcome.plies = result.plies;
                outcome.best_move = result.move;
            }
        } else if (static_cast<int>(result.line.size()) == result.plies &&
                   is_mating_line(position, attacker, result.line)) {
            outcome.concluded = true;
            outcome.status = TsumeSolution::Status::Mate;
            outcome.plies = result.plies;
            if (!result.line.empty()) outcome.best_move = result.line.front();
            outcome.line = std::move(result.line);
        }
    }
    return outcome;
}

DefenseOutcome solve_defense_iteratively(const Position& position, Color attacker, int remaining_plies,
                                         bool exact_limit_concludes, int time_limit_ms,
                                         const std::atomic_bool& stop, const std::atomic_bool& also_stop,
                                         int threads, bool auto_budget) {
    TsumeThreadBudget::Grant budget_grant;
    const int use_threads = auto_budget
                                ? (budget_grant = TsumeThreadBudget::acquire(), budget_grant.total_threads())
                                : std::max(1, threads);
    TsumeSearch solver;
    TsumeResult result =
        solver.solve(position, attacker, remaining_plies, time_limit_ms, stop, use_threads, &also_stop);

    const bool limit_concludes = result.status == TsumeStatus::Limit && exact_limit_concludes;
    if (result.status == TsumeStatus::Mate || result.status == TsumeStatus::NoMate || limit_concludes) {
        return DefenseOutcome{true, result};
    }
    if (result.status == TsumeStatus::Limit) {
        result.status = TsumeStatus::Timeout;
    }
    return DefenseOutcome{false, result};
}

DefenseOutcome solve_defense_by_proof_numbers(const Position& position, Color attacker, int max_plies,
                                              int time_limit_ms, const std::atomic_bool& stop,
                                              const std::atomic_bool& also_stop, int dfpn_threads,
                                              bool auto_budget, bool use_learned_order,
                                              TsumeParallelDfpnSearch* dfpn_pool) {
    TsumeParallelDfpnSearch::RunOptions run_opts;
    run_opts.use_learned_order = use_learned_order;
    const TsumeDfpnSearch::Result proof =
        run_dfpn(position, attacker, max_plies, time_limit_ms, stop, also_stop, dfpn_threads, auto_budget,
                 false, run_opts, dfpn_pool);

    TsumeResult result;
    switch (proof.status) {
        case TsumeDfpnSearch::Status::Mate:
            if (!proof.exact) return DefenseOutcome{false, TsumeResult{}};
            result.status = TsumeStatus::Mate;
            result.plies = proof.plies;
            break;
        case TsumeDfpnSearch::Status::TooLong:
            result.status = TsumeStatus::Limit;
            break;
        case TsumeDfpnSearch::Status::NoMate:
            result.status = TsumeStatus::NoMate;
            break;
        case TsumeDfpnSearch::Status::Unknown:
        case TsumeDfpnSearch::Status::Cancelled:
            return DefenseOutcome{false, TsumeResult{}};
    }
    result.move = proof.move;
    result.nodes = proof.nodes;
    return DefenseOutcome{true, result};
}

struct ThreadJoiner {
    std::thread& thread;
    std::atomic_bool& stop_flag;
    ~ThreadJoiner() {
        stop_flag.store(true, std::memory_order_relaxed);
        if (thread.joinable()) thread.join();
    }
};

struct FinishedNotifier {
    std::mutex& mtx;
    std::condition_variable& cv;
    bool& finished;
    ~FinishedNotifier() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            finished = true;
        }
        cv.notify_all();
    }
};

struct SingleRunResult {
    TsumeSolution::Status status = TsumeSolution::Status::Unknown;
    int plies = 0;
    Move best_move{};
    std::vector<Move> line;
    bool by_proof_number = false;
    bool exhausted = false;
};

SingleRunResult solve_single_dual(const Position& position, Color attacker, bool timed,
                                  Clock::time_point deadline, const std::atomic_bool& stop,
                                  int threads, const TsumeSolveOptions& options,
                                  const std::vector<Move>* excluded_root_moves,
                                  const LiveStats& stats, TsumeParallelDfpnSearch* dfpn_pool) {
    const Clock::time_point run_start = Clock::now();
    const int rem_ms = remaining_ms(timed, deadline);
    if (rem_ms < 0) return SingleRunResult{};

    const bool auto_budget = threads <= 0;
    const int dfpn_threads =
        dfpn_pool != nullptr
            ? dfpn_pool->thread_count()
            : (auto_budget ? TsumeParallelDfpnSearch::default_thread_count()
                           : tsume_dfpn_thread_count(threads));
    const int iter_threads = auto_budget ? 1 : std::max(1, threads - dfpn_threads);
    const bool verify_min_length = (options.post_search_level == TsumePostSearchLevel::MinLength);
    const int effective_grace_ms =
        (verify_min_length && options.detail_level != TsumeDetailLevel::LengthOnly)
            ? std::max(0, options.grace_ms)
            : 0;

    TsumeParallelDfpnSearch::RunOptions dfpn_opts;
    dfpn_opts.use_learned_order = options.use_learned_order;
    dfpn_opts.verify_min_length = verify_min_length;
    dfpn_opts.node_limit = options.node_limit;
    dfpn_opts.excluded_root_moves = excluded_root_moves;
    dfpn_opts.shared_nodes = stats.shared_nodes;
    dfpn_opts.progress_depth = stats.dfpn_depth;
    dfpn_opts.progress_hashfull = stats.hashfull;
    dfpn_opts.progress_best_plies = stats.best_plies;

    std::atomic_bool stop_iterative{false};
    std::atomic_bool stop_proof{false};
    std::mutex mutex;
    std::condition_variable iterative_finished_cv;
    bool iterative_finished = false;

    Outcome proof;
    std::thread proof_thread([&]() {
        try {
            proof = solve_by_proof_numbers(position, attacker, rem_ms, stop, stop_proof, dfpn_threads,
                                           auto_budget, dfpn_opts, dfpn_pool, options.detail_level,
                                           options.hash_mb);
        } catch (...) {
            proof = Outcome{};
        }
        if (!proof.concluded) return;
        if (proof.status == TsumeSolution::Status::Mate && effective_grace_ms > 0) {
            std::unique_lock<std::mutex> lock(mutex);
            iterative_finished_cv.wait_until(
                lock, run_start + std::chrono::milliseconds(effective_grace_ms),
                [&]() { return iterative_finished || stop.load(std::memory_order_relaxed); });
        }
        stop_iterative.store(true, std::memory_order_relaxed);
    });

    Outcome iterative;
    bool reached_limit = false;
    {
        ThreadJoiner joiner{proof_thread, stop_proof};
        {
            FinishedNotifier notifier{mutex, iterative_finished_cv, iterative_finished};
            try {
                iterative = solve_iteratively(position, attacker, timed, deadline, stop, stop_iterative,
                                              iter_threads, auto_budget, options.detail_level,
                                              excluded_root_moves, stats, reached_limit);
            } catch (...) {
                iterative = Outcome{};
            }
        }
        if (!iterative.concluded) {
            proof_thread.join();
        }
    }

    SingleRunResult out;
    if (iterative.concluded || proof.concluded) {
        Outcome& chosen = iterative.concluded ? iterative : proof;
        out.status = chosen.status;
        out.plies = chosen.plies;
        out.best_move = chosen.best_move;
        out.line = std::move(chosen.line);
        out.by_proof_number = !iterative.concluded;
    } else if (stop.load(std::memory_order_relaxed)) {
        out.status = TsumeSolution::Status::Cancelled;
    } else {
        const bool hit_node_limit =
            options.node_limit > 0 && stats.shared_nodes != nullptr &&
            stats.shared_nodes->load(std::memory_order_relaxed) >= options.node_limit;
        out.exhausted = reached_limit && !hit_node_limit && (!timed || Clock::now() < deadline);
    }
    return out;
}

}  // namespace

void TsumeThreadBudget::Grant::release() noexcept {
    if (extra_ > 0) {
        g_extra_threads.fetch_sub(extra_, std::memory_order_release);
        extra_ = 0;
    }
}

int TsumeThreadBudget::max_extra_threads() noexcept {
    const unsigned int hw = std::thread::hardware_concurrency();
    const int ideal = hw > 0 ? static_cast<int>(hw) : 4;
    return std::clamp(ideal / 2, 1, 4) - 1;
}

TsumeThreadBudget::Grant TsumeThreadBudget::acquire(int maximum) noexcept {
    const int limit = max_extra_threads();
    const int want_extra = std::max(0, maximum - 1);
    int used = g_extra_threads.load(std::memory_order_acquire);
    int granted = 0;
    do {
        granted = std::clamp(limit - used, 0, want_extra);
    } while (granted > 0 &&
             !g_extra_threads.compare_exchange_weak(used, used + granted, std::memory_order_acq_rel,
                                                    std::memory_order_acquire));
    return Grant(granted);
}

int tsume_dfpn_thread_count(int threads) {
    return std::clamp(threads, 1, TsumeParallelDfpnSearch::kMaxThreads);
}

std::shared_ptr<TsumeParallelDfpnSearch> shared_tsume_dfpn_pool() {
    std::lock_guard<std::mutex> lock(g_shared_pool_mutex);
    if (!g_shared_pool) {
        g_shared_pool = std::make_shared<TsumeParallelDfpnSearch>();
    }
    return g_shared_pool;
}

void abort_shared_tsume_dfpn_pool() {
    std::shared_ptr<TsumeParallelDfpnSearch> old;
    {
        std::lock_guard<std::mutex> lock(g_shared_pool_mutex);
        old = std::move(g_shared_pool);
    }
    if (old) old->request_abort();
}

TsumeSolution solve_tsume(const Position& position, int time_limit_ms, const std::atomic_bool& stop,
                          int threads, int grace_ms, bool use_learned_order,
                          TsumeParallelDfpnSearch* dfpn_pool, TsumeDetailLevel detail_level) {
    TsumeSolveOptions opts;
    opts.post_search_level = TsumePostSearchLevel::MinLength;
    opts.root_is_and_if_checked = false;
    opts.node_limit = 0;
    opts.multi_pv = 1;
    opts.grace_ms = grace_ms;
    opts.use_learned_order = use_learned_order;
    opts.detail_level = detail_level;
    return solve_tsume_ex(position, time_limit_ms, stop, threads, opts, dfpn_pool);
}

TsumeSolution solve_tsume_ex(const Position& position, int time_limit_ms, const std::atomic_bool& stop,
                             int threads, const TsumeSolveOptions& options,
                             TsumeParallelDfpnSearch* dfpn_pool) {
    if (stop.load(std::memory_order_relaxed)) {
        TsumeSolution cancelled;
        cancelled.status = TsumeSolution::Status::Cancelled;
        return cancelled;
    }

    const Clock::time_point start = Clock::now();
    const bool timed = time_limit_ms > 0;
    const Clock::time_point deadline =
        timed ? start + std::chrono::milliseconds(time_limit_ms) : Clock::time_point::max();
    const bool root_is_and =
        options.root_is_and_if_checked && position.is_in_check(position.side_to_move());
    const Color attacker =
        root_is_and ? opposite(position.side_to_move()) : position.side_to_move();

    auto elapsed_ms_now = [&]() -> std::int64_t {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    };

    // AND ノードで既に詰んでいる（0 手詰み）場合
    if (root_is_and && !position.has_legal_move()) {
        TsumeSolution solved;
        solved.status = TsumeSolution::Status::Mate;
        solved.plies = 0;
        solved.nodes = 1;
        solved.alternatives.push_back(TsumeAlternative{0, Move{}, {}});
        if (options.progress_cb) {
            TsumeProgressInfo info;
            info.depth = 0;
            info.seldepth = 0;
            info.has_mate = true;
            info.mate_plies = 0;
            info.nodes = 1;
            info.elapsed_ms = elapsed_ms_now();
            options.progress_cb(info);
        }
        return solved;
    }

    std::atomic<std::uint64_t> shared_nodes{0};
    std::atomic<int> iter_depth{0};
    std::atomic<int> dfpn_depth{0};
    std::atomic<int> hashfull{0};
    std::atomic<int> best_plies{0};
    std::atomic<std::uint16_t> currmove_packed{0};
    const LiveStats stats{&shared_nodes, options.node_limit, &iter_depth, &dfpn_depth,
                          &hashfull,     &best_plies,        &currmove_packed};

    std::mutex progress_cb_mutex;
    std::mutex progress_wait_mutex;
    std::condition_variable progress_cv;
    bool search_done = false;
    bool emitted_any_progress = false;
    std::atomic<int> current_multipv_rank{1};
    const int target_pv = root_is_and ? 1 : std::clamp(options.multi_pv, 1, 32);
    const bool show_multipv = target_pv > 1;
    const int interval_ms = std::max(50, options.progress_interval_ms);

    std::thread progress_thread;
    if (options.progress_cb) {
        progress_thread = std::thread([&]() {
            std::unique_lock<std::mutex> lock(progress_wait_mutex);
            while (!search_done && !stop.load(std::memory_order_relaxed)) {
                progress_cv.wait_for(lock, std::chrono::milliseconds(interval_ms), [&]() {
                    return search_done || stop.load(std::memory_order_relaxed);
                });
                if (search_done || stop.load(std::memory_order_relaxed)) break;
                const std::uint64_t nodes = shared_nodes.load(std::memory_order_relaxed);
                if (nodes == 0) continue;
                const int id = iter_depth.load(std::memory_order_relaxed);
                const int dd = dfpn_depth.load(std::memory_order_relaxed);
                const int bp = best_plies.load(std::memory_order_relaxed);
                const int hf = hashfull.load(std::memory_order_relaxed);
                const std::uint16_t cm = currmove_packed.load(std::memory_order_relaxed);

                TsumeProgressInfo info;
                info.depth = id > 0 ? id : dd;
                info.seldepth = std::max(id, dd);
                info.multipv = current_multipv_rank.load(std::memory_order_relaxed);
                info.show_multipv = show_multipv;
                if (bp > 0) {
                    info.has_mate = true;
                    info.mate_plies = bp;
                    info.upperbound = true;
                }
                info.nodes = nodes;
                info.elapsed_ms = elapsed_ms_now();
                info.hashfull_permille = hf;
                if (cm != 0) info.currmove = TsumeSearch::unpack_root_move(cm, position);

                std::lock_guard<std::mutex> cb_lock(progress_cb_mutex);
                if (!search_done) {
                    options.progress_cb(info);
                    emitted_any_progress = true;
                }
            }
        });
    }

    auto stop_progress_thread = [&]() {
        if (!progress_thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(progress_wait_mutex);
            search_done = true;
        }
        progress_cv.notify_all();
        progress_thread.join();
    };

    std::vector<Move> excluded;
    std::vector<TsumeAlternative> alternatives;
    TsumeSolution::Status last_status = TsumeSolution::Status::Unknown;
    bool first_by_proof = false;
    bool last_exhausted = false;

    for (int pv_idx = 0; pv_idx < target_pv; ++pv_idx) {
        if (stop.load(std::memory_order_relaxed)) {
            last_status = TsumeSolution::Status::Cancelled;
            break;
        }
        if (timed && remaining_ms(true, deadline) < 0) {
            last_status = TsumeSolution::Status::Unknown;
            break;
        }
        if (options.node_limit > 0 && shared_nodes.load(std::memory_order_relaxed) >= options.node_limit) {
            last_status = TsumeSolution::Status::Unknown;
            break;
        }

        current_multipv_rank.store(pv_idx + 1, std::memory_order_relaxed);
        best_plies.store(0, std::memory_order_relaxed);
        currmove_packed.store(0, std::memory_order_relaxed);

        const std::vector<Move>* excl_ptr = excluded.empty() ? nullptr : &excluded;
        SingleRunResult run = solve_single_dual(position, attacker, timed, deadline, stop, threads,
                                                options, excl_ptr, stats, dfpn_pool);
        if (pv_idx == 0) first_by_proof = run.by_proof_number;
        last_status = run.status;
        last_exhausted = run.exhausted;

        if (run.status == TsumeSolution::Status::Mate) {
            alternatives.push_back(TsumeAlternative{run.plies, run.best_move, std::move(run.line)});
            std::stable_sort(alternatives.begin(), alternatives.end(),
                             [](const TsumeAlternative& a, const TsumeAlternative& b) {
                                 return a.plies < b.plies;
                             });
            if (options.progress_cb) {
                const std::uint64_t nodes = std::max<std::uint64_t>(
                    1, shared_nodes.load(std::memory_order_relaxed));
                const int hf = hashfull.load(std::memory_order_relaxed);
                const std::int64_t elapsed = elapsed_ms_now();
                std::lock_guard<std::mutex> cb_lock(progress_cb_mutex);
                for (std::size_t rank = 0; rank < alternatives.size(); ++rank) {
                    const TsumeAlternative& alt = alternatives[rank];
                    TsumeProgressInfo info;
                    info.depth = alt.plies;
                    info.seldepth = std::max(alt.plies, dfpn_depth.load(std::memory_order_relaxed));
                    info.multipv = static_cast<int>(rank) + 1;
                    info.show_multipv = show_multipv;
                    info.has_mate = true;
                    info.mate_plies = alt.plies;
                    info.upperbound = false;
                    info.nodes = nodes;
                    info.elapsed_ms = elapsed;
                    info.hashfull_permille = hf;
                    info.pv = alt.line;
                    options.progress_cb(info);
                    emitted_any_progress = true;
                }
            }
            if (!run.best_move.is_valid() || run.plies <= 0) break;
            excluded.push_back(run.best_move);
            continue;
        }
        // NoMate: 残りの王手はすべて不詰なので全解列挙終了。Unknown / Cancelled もここで終了。
        break;
    }

    stop_progress_thread();

    TsumeSolution solution;
    solution.nodes = shared_nodes.load(std::memory_order_relaxed);
    if (!alternatives.empty()) {
        solution.status = TsumeSolution::Status::Mate;
        solution.plies = alternatives.front().plies;
        solution.best_move = alternatives.front().best_move;
        solution.line = alternatives.front().line;
        solution.alternatives = std::move(alternatives);
        solution.by_proof_number = first_by_proof;
    } else {
        solution.status = last_status;
        solution.by_proof_number = first_by_proof;
        solution.exhausted = last_exhausted;
        if (options.progress_cb && (emitted_any_progress || solution.nodes > 0)) {
            const int id = iter_depth.load(std::memory_order_relaxed);
            const int dd = dfpn_depth.load(std::memory_order_relaxed);
            TsumeProgressInfo info;
            info.depth = id > 0 ? id : dd;
            info.seldepth = std::max(id, dd);
            info.multipv = 1;
            info.show_multipv = show_multipv;
            info.nodes = solution.nodes;
            info.elapsed_ms = elapsed_ms_now();
            info.hashfull_permille = hashfull.load(std::memory_order_relaxed);
            options.progress_cb(info);
        }
    }
    return solution;
}

TsumeResult solve_tsume_defense(const Position& position, Color attacker, int remaining_plies,
                                int time_limit_ms, const std::atomic_bool& stop, int threads,
                                int grace_ms, bool use_learned_order,
                                TsumeParallelDfpnSearch* dfpn_pool) {
    if (stop.load(std::memory_order_relaxed)) {
        TsumeResult cancelled;
        cancelled.status = TsumeStatus::Cancelled;
        return cancelled;
    }

    const Clock::time_point start = Clock::now();
    const bool exact_limit_concludes = remaining_plies <= TsumeSearch::kMaxPlies;
    const int max_plies = std::max(remaining_plies, 0);
    const int normalized_limit_ms = time_limit_ms > 0 ? time_limit_ms : 0;
    const bool auto_budget = threads <= 0;
    const int dfpn_threads =
        dfpn_pool != nullptr
            ? dfpn_pool->thread_count()
            : (auto_budget ? TsumeParallelDfpnSearch::default_thread_count()
                           : tsume_dfpn_thread_count(threads));
    const int iter_threads = auto_budget ? 1 : std::max(1, threads - dfpn_threads);

    std::atomic_bool stop_iterative{false};
    std::atomic_bool stop_proof{false};
    std::mutex mutex;
    std::condition_variable iterative_finished_cv;
    bool iterative_finished = false;

    DefenseOutcome proof;
    std::thread proof_thread([&]() {
        try {
            proof = solve_defense_by_proof_numbers(position, attacker, max_plies, normalized_limit_ms,
                                                   stop, stop_proof, dfpn_threads, auto_budget,
                                                   use_learned_order, dfpn_pool);
        } catch (...) {
            proof = DefenseOutcome{};
        }
        if (!proof.concluded) return;
        {
            std::unique_lock<std::mutex> lock(mutex);
            iterative_finished_cv.wait_until(
                lock, start + std::chrono::milliseconds(std::max(0, grace_ms)),
                [&]() { return iterative_finished || stop.load(std::memory_order_relaxed); });
        }
        stop_iterative.store(true, std::memory_order_relaxed);
    });

    DefenseOutcome iterative;
    {
        ThreadJoiner joiner{proof_thread, stop_proof};
        {
            FinishedNotifier notifier{mutex, iterative_finished_cv, iterative_finished};
            try {
                iterative = solve_defense_iteratively(position, attacker, remaining_plies,
                                                      exact_limit_concludes, normalized_limit_ms, stop,
                                                      stop_iterative, iter_threads, auto_budget);
            } catch (...) {
                iterative = DefenseOutcome{};
            }
        }
        if (!iterative.concluded) {
            proof_thread.join();
        }
    }

    if (iterative.concluded) return iterative.result;
    if (proof.concluded) return proof.result;

    TsumeResult unresolved;
    unresolved.status =
        stop.load(std::memory_order_relaxed) ? TsumeStatus::Cancelled : TsumeStatus::Timeout;
    return unresolved;
}

}  // namespace shogi

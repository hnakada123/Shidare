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
};

// 1 つの探索の結果（solve_tsume_defense 用）
struct DefenseOutcome {
    bool concluded = false;
    TsumeResult result;
};

// line が、position から合法手だけで進み、攻方の手がどれも王手で、最後に詰んでいる手順か
bool is_mating_line(Position position, const std::vector<Move>& line) {
    if (line.empty()) return false;
    const Color attacker = position.side_to_move();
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

// 反復深化の探索で解く。detail_level に応じて手数のみ・初手・全手順を返す。
// reached_limit: 上限の手数まで調べて、詰みが無かった
Outcome solve_iteratively(const Position& position, Color attacker, bool timed, Clock::time_point deadline,
                          const std::atomic_bool& stop, const std::atomic_bool& also_stop, int threads,
                          bool auto_budget, TsumeDetailLevel detail_level, bool& reached_limit) {
    TsumeThreadBudget::Grant budget_grant;
    const int use_threads = auto_budget
                                ? (budget_grant = TsumeThreadBudget::acquire(), budget_grant.total_threads())
                                : std::max(1, threads);
    TsumeSearch solver;
    Position work = position;
    const auto solve = [&](int depth) {
        const int millis = remaining_ms(timed, deadline);
        if (millis < 0) {
            TsumeResult expired;
            expired.status = TsumeStatus::Timeout;
            return expired;
        }
        return solver.solve(work, attacker, depth, millis, stop, use_threads, &also_stop);
    };

    Outcome outcome;
    TsumeResult result = solve(TsumeSearch::kMaxPlies);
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
        result = solve(result.plies - 1);
    }
    if (result.status == TsumeStatus::Mate && result.plies == 0 && is_mating_line(position, line)) {
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::Mate;
        outcome.plies = static_cast<int>(line.size());
        outcome.best_move = line.front();
        outcome.line = std::move(line);
    }
    return outcome;
}

TsumeDfpnSearch::Result run_dfpn(const Position& position, Color attacker, int max_plies, int time_limit_ms,
                                 const std::atomic_bool& stop, const std::atomic_bool& also_stop,
                                 int dfpn_threads, bool auto_budget, bool want_line, bool use_learned_order,
                                 TsumeParallelDfpnSearch* dfpn_pool) {
    TsumeThreadBudget::Grant budget_grant;
    if (auto_budget) {
        budget_grant = TsumeThreadBudget::acquire(dfpn_threads);
    }
    if (dfpn_pool != nullptr) {
        return want_line
                   ? dfpn_pool->solve_line(position, attacker, max_plies, time_limit_ms, stop, &also_stop,
                                           use_learned_order)
                   : dfpn_pool->solve(position, attacker, max_plies, time_limit_ms, stop, &also_stop,
                                      use_learned_order);
    }
    if (dfpn_threads > 1) {
        TsumeParallelDfpnSearch parallel(dfpn_threads);
        return want_line
                   ? parallel.solve_line(position, attacker, max_plies, time_limit_ms, stop, &also_stop,
                                         use_learned_order)
                   : parallel.solve(position, attacker, max_plies, time_limit_ms, stop, &also_stop,
                                    use_learned_order);
    }
    TsumeDfpnSearch solver;
    solver.set_use_learned_order(use_learned_order);
    return want_line ? solver.solve_line(position, attacker, max_plies, time_limit_ms, stop, &also_stop)
                     : solver.solve(position, attacker, max_plies, time_limit_ms, stop, &also_stop);
}

// 証明数探索で解く（手数は限らない）。最短の手数を確かめ、detail_level を満たす詰みだけを結論にする
Outcome solve_by_proof_numbers(const Position& position, Color attacker, int time_limit_ms,
                               const std::atomic_bool& stop, const std::atomic_bool& also_stop,
                               int dfpn_threads, bool auto_budget, bool use_learned_order,
                               TsumeParallelDfpnSearch* dfpn_pool, TsumeDetailLevel detail_level) {
    Outcome outcome;
    const bool want_line = (detail_level == TsumeDetailLevel::FullLine);
    TsumeDfpnSearch::Result result =
        run_dfpn(position, attacker, TsumeDfpnSearch::kNoPlyLimit, time_limit_ms, stop, also_stop,
                 dfpn_threads, auto_budget, want_line, use_learned_order, dfpn_pool);
    if (result.status == TsumeDfpnSearch::Status::NoMate) {
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::NoMate;
    } else if (result.status == TsumeDfpnSearch::Status::Mate && result.exact) {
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
                   is_mating_line(position, result.line)) {
            outcome.concluded = true;
            outcome.status = TsumeSolution::Status::Mate;
            outcome.plies = result.plies;
            outcome.best_move = result.line.front();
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
    const TsumeDfpnSearch::Result proof =
        run_dfpn(position, attacker, max_plies, time_limit_ms, stop, also_stop, dfpn_threads, auto_budget,
                 false, use_learned_order, dfpn_pool);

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
    if (stop.load(std::memory_order_relaxed)) {
        TsumeSolution cancelled;
        cancelled.status = TsumeSolution::Status::Cancelled;
        return cancelled;
    }

    const Clock::time_point start = Clock::now();
    const bool timed = time_limit_ms > 0;
    const Clock::time_point deadline =
        timed ? start + std::chrono::milliseconds(time_limit_ms) : Clock::time_point::max();
    const Color attacker = position.side_to_move();
    const bool auto_budget = threads <= 0;
    const int dfpn_threads =
        dfpn_pool != nullptr
            ? dfpn_pool->thread_count()
            : (auto_budget ? TsumeParallelDfpnSearch::default_thread_count()
                           : tsume_dfpn_thread_count(threads));
    const int iter_threads = auto_budget ? 1 : std::max(1, threads - dfpn_threads);

    std::atomic_bool stop_iterative{false};  // 証明数探索の結論を使うと決めた
    std::atomic_bool stop_proof{false};      // 反復深化の探索が終わり、証明数探索の結論が要らなくなった
    std::mutex mutex;
    std::condition_variable iterative_finished_cv;
    bool iterative_finished = false;

    Outcome proof;
    std::thread proof_thread([&]() {
        try {
            proof = solve_by_proof_numbers(position, attacker, time_limit_ms, stop, stop_proof,
                                           dfpn_threads, auto_budget, use_learned_order, dfpn_pool,
                                           detail_level);
        } catch (...) {
            // 表を確保できないときなど。結論なしにして、反復深化の探索に任せる
            proof = Outcome{};
        }
        if (!proof.concluded) return;
        if (proof.status == TsumeSolution::Status::Mate &&
            detail_level != TsumeDetailLevel::LengthOnly) {
            std::unique_lock<std::mutex> lock(mutex);
            iterative_finished_cv.wait_until(
                lock, start + std::chrono::milliseconds(std::max(0, grace_ms)),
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
                                              iter_threads, auto_budget, detail_level, reached_limit);
            } catch (...) {
                iterative = Outcome{};
            }
        }
        // 反復深化の探索が結論を出せなかったら、証明数探索の結論（か、時間切れ・停止）を待つ
        if (!iterative.concluded) {
            proof_thread.join();
        }
    }

    TsumeSolution solution;
    if (iterative.concluded || proof.concluded) {
        Outcome& chosen = iterative.concluded ? iterative : proof;
        solution.status = chosen.status;
        solution.plies = chosen.plies;
        solution.best_move = chosen.best_move;
        solution.line = std::move(chosen.line);
        solution.by_proof_number = !iterative.concluded;
    } else if (stop.load(std::memory_order_relaxed)) {
        solution.status = TsumeSolution::Status::Cancelled;
    } else {
        solution.exhausted = reached_limit && (!timed || Clock::now() < deadline);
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

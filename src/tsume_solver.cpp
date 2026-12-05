// 詰将棋の解答: 反復深化の探索と証明数探索を同時に動かし、先に出た結論を返す。
//
// - 反復深化の探索は、短い問題をすぐ解き、手順も決まった順（候補の順）で選ぶ。ただし調べるのは
//   TsumeSearch::kMaxPlies 手までで、長手数の問題は時間内に調べきれない。「何手かけても詰まない」ことも、
//   王手が尽きる局面でしか確かめられない。
// - 証明数探索は、長手数の詰みと、王手が続くだけで詰まない局面の不詰を確かめられる。
// どちらの結論も「最短の手数の詰み」か「不詰」なので、食い違わない。

#include "tsume_solver.h"

#include "tsume.h"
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

// 1 つの探索の結果。concluded なら status は Mate か NoMate
struct Outcome {
    bool concluded = false;
    TsumeSolution::Status status = TsumeSolution::Status::Unknown;
    std::vector<Move> line;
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

// 反復深化の探索で解く。詰みなら、子の局面の証明を使い回して、最長抵抗の応手を含む手順を再構成する。
// reached_limit: 上限の手数まで調べて、詰みが無かった
Outcome solve_iteratively(const Position& position, Color attacker, bool timed, Clock::time_point deadline,
                          const std::atomic_bool& stop, const std::atomic_bool& also_stop, int threads,
                          bool& reached_limit) {
    TsumeSearch solver;
    Position work = position;
    const auto solve = [&](int depth) {
        const int millis = remaining_ms(timed, deadline);
        if (millis < 0) {
            TsumeResult expired;
            expired.status = TsumeStatus::Timeout;
            return expired;
        }
        return solver.solve(work, attacker, depth, millis, stop, threads, &also_stop);
    };

    Outcome outcome;
    TsumeResult result = solve(TsumeSearch::kMaxPlies);
    reached_limit = result.status == TsumeStatus::Limit;
    if (result.status == TsumeStatus::NoMate) {
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::NoMate;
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
        outcome.line = std::move(line);
    }
    return outcome;
}

// 証明数探索で解く（手数は限らない）。最短の手数を確かめ、手順をたどれた詰みだけを結論にする
Outcome solve_by_proof_numbers(const Position& position, Color attacker, int time_limit_ms,
                               const std::atomic_bool& stop, const std::atomic_bool& also_stop,
                               int dfpn_threads, bool use_learned_order,
                               TsumeParallelDfpnSearch* dfpn_pool) {
    Outcome outcome;
    TsumeDfpnSearch::Result result;
    if (dfpn_pool != nullptr) {
        result = dfpn_pool->solve_line(position, attacker, TsumeDfpnSearch::kNoPlyLimit,
                                       time_limit_ms, stop, &also_stop, use_learned_order);
    } else if (dfpn_threads > 1) {
        TsumeParallelDfpnSearch parallel(dfpn_threads);
        result = parallel.solve_line(position, attacker, TsumeDfpnSearch::kNoPlyLimit,
                                     time_limit_ms, stop, &also_stop, use_learned_order);
    } else {
        TsumeDfpnSearch solver;
        solver.set_use_learned_order(use_learned_order);
        result = solver.solve_line(position, attacker, TsumeDfpnSearch::kNoPlyLimit,
                                   time_limit_ms, stop, &also_stop);
    }
    if (result.status == TsumeDfpnSearch::Status::NoMate) {
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::NoMate;
    } else if (result.status == TsumeDfpnSearch::Status::Mate && result.exact &&
               static_cast<int>(result.line.size()) == result.plies && is_mating_line(position, result.line)) {
        outcome.concluded = true;
        outcome.status = TsumeSolution::Status::Mate;
        outcome.line = std::move(result.line);
    }
    return outcome;
}

}  // namespace

int tsume_dfpn_thread_count(int threads) {
    return std::clamp(threads, 1, TsumeParallelDfpnSearch::kMaxThreads);
}

TsumeSolution solve_tsume(const Position& position, int time_limit_ms, const std::atomic_bool& stop,
                          int threads, int grace_ms, bool use_learned_order,
                          TsumeParallelDfpnSearch* dfpn_pool) {
    const Clock::time_point start = Clock::now();
    const bool timed = time_limit_ms > 0;
    const Clock::time_point deadline =
        timed ? start + std::chrono::milliseconds(time_limit_ms) : Clock::time_point::max();
    const Color attacker = position.side_to_move();
    const int dfpn_threads =
        dfpn_pool != nullptr ? dfpn_pool->thread_count() : tsume_dfpn_thread_count(threads);
    const int iter_threads = std::max(1, threads - dfpn_threads);

    std::atomic_bool stop_iterative{false};  // 証明数探索の結論を使うと決めた
    std::atomic_bool stop_proof{false};      // 反復深化の探索が終わり、証明数探索の結論が要らなくなった
    std::mutex mutex;
    std::condition_variable iterative_finished_cv;
    bool iterative_finished = false;

    Outcome proof;
    std::thread proof_thread([&]() {
        try {
            proof = solve_by_proof_numbers(position, attacker, time_limit_ms, stop, stop_proof,
                                           dfpn_threads, use_learned_order, dfpn_pool);
        } catch (...) {
            // 表を確保できないときなど。結論なしにして、反復深化の探索に任せる
            proof = Outcome{};
        }
        if (!proof.concluded) return;
        if (proof.status == TsumeSolution::Status::Mate) {
            std::unique_lock<std::mutex> lock(mutex);
            iterative_finished_cv.wait_until(lock, start + std::chrono::milliseconds(std::max(0, grace_ms)),
                                             [&]() { return iterative_finished; });
        }
        stop_iterative.store(true, std::memory_order_relaxed);
    });
    // 反復深化の探索が例外で終わっても、スレッドを残さない
    struct Joiner {
        std::thread& thread;
        std::atomic_bool& stop_flag;
        ~Joiner() {
            stop_flag.store(true, std::memory_order_relaxed);
            if (thread.joinable()) thread.join();
        }
    };

    Outcome iterative;
    bool reached_limit = false;
    {
        Joiner joiner{proof_thread, stop_proof};
        struct Notifier {
            std::mutex& mutex;
            std::condition_variable& cv;
            bool& finished;
            ~Notifier() {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    finished = true;
                }
                cv.notify_all();
            }
        };
        {
            Notifier notifier{mutex, iterative_finished_cv, iterative_finished};
            iterative = solve_iteratively(position, attacker, timed, deadline, stop, stop_iterative,
                                          iter_threads, reached_limit);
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
        solution.line = std::move(chosen.line);
        solution.by_proof_number = !iterative.concluded;
    } else if (stop.load(std::memory_order_relaxed)) {
        solution.status = TsumeSolution::Status::Cancelled;
    } else {
        solution.exhausted = reached_limit && (!timed || Clock::now() < deadline);
    }
    return solution;
}

}  // namespace shogi

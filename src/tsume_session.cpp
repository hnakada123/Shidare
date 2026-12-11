// 詰将棋デュアル競走セッション（TsumeSession）の実装。

#include "tsume_session.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>

namespace shogi {

namespace {

using Clock = std::chrono::steady_clock;

enum class RaceTermination : std::uint8_t {
    None = 0,
    Solved,
    DepthOrTableLimit,
    Timeout,
    NodeLimit,
    Cancelled,
};

struct LiveStats {
    std::atomic<std::uint64_t> shared_nodes{0};
    std::uint64_t shared_node_limit = 0;
    std::atomic<int> iter_depth{0};
    std::atomic<int> dfpn_depth{0};
    std::atomic<int> hashfull{0};
    std::atomic<int> best_plies{0};
    std::atomic<std::uint32_t> current_move_raw{0};

    void reset_for_pv() noexcept {
        iter_depth.store(0, std::memory_order_relaxed);
        dfpn_depth.store(0, std::memory_order_relaxed);
        best_plies.store(0, std::memory_order_relaxed);
        current_move_raw.store(0, std::memory_order_relaxed);
    }
};

struct AttackOutcome {
    bool concluded = false;
    TsumeSolution::Status status = TsumeSolution::Status::Unknown;
    int plies = 0;
    Move best_move{};
    std::vector<Move> line;
    std::uint64_t nodes = 0;
    RaceTermination termination = RaceTermination::None;
};

struct DefenseOutcome {
    bool concluded = false;
    TsumeResult result{};
};

int remaining_ms(bool timed, Clock::time_point deadline) noexcept {
    if (!timed) return 0;
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    return left <= 0 ? -1 : static_cast<int>(left);
}

RaceTermination map_dfpn_termination(TsumeDfpnSearch::TerminationReason reason) noexcept {
    using T = TsumeDfpnSearch::TerminationReason;
    switch (reason) {
        case T::Solved: return RaceTermination::Solved;
        case T::Cancelled: return RaceTermination::Cancelled;
        case T::Timeout: return RaceTermination::Timeout;
        case T::NodeLimit: return RaceTermination::NodeLimit;
        case T::TableOrDepthLimit: return RaceTermination::DepthOrTableLimit;
        case T::None: return RaceTermination::None;
    }
    return RaceTermination::None;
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

// 攻撃・防御で共通のデュアル競走ハーネス（反復深化と df-pn を並行実行し、猶予時間つきで勝者を採用）
template <typename OutcomeT, typename IterFn, typename ProofFn, typename WaitGracePred>
std::pair<OutcomeT, OutcomeT> run_dual_race(const std::atomic_bool& stop, int grace_ms,
                                            Clock::time_point run_start, IterFn&& iter_fn,
                                            ProofFn&& proof_fn, WaitGracePred&& needs_grace) {
    std::atomic_bool stop_iterative{false};
    std::atomic_bool stop_proof{false};
    std::mutex wait_mutex;
    std::condition_variable iterative_finished_cv;
    bool iterative_finished = false;

    OutcomeT proof{};
    std::thread proof_thread([&]() {
        try {
            proof = proof_fn(stop_proof);
        } catch (...) {
            proof = OutcomeT{};
        }
        if (!proof.concluded) return;
        if (grace_ms > 0 && needs_grace(proof)) {
            std::unique_lock<std::mutex> lock(wait_mutex);
            iterative_finished_cv.wait_until(
                lock, run_start + std::chrono::milliseconds(grace_ms),
                [&]() { return iterative_finished || stop.load(std::memory_order_relaxed); });
        }
        stop_iterative.store(true, std::memory_order_relaxed);
    });

    OutcomeT iterative{};
    {
        ThreadJoiner joiner{proof_thread, stop_proof};
        {
            FinishedNotifier notifier{wait_mutex, iterative_finished_cv, iterative_finished};
            try {
                iterative = iter_fn(stop_iterative);
            } catch (...) {
                iterative = OutcomeT{};
            }
        }
        if (!iterative.concluded) {
            proof_thread.join();
        }
    }
    return {std::move(iterative), std::move(proof)};
}

// RAII 進捗通知スレッド: 待機ロックを解放してからコールバックを呼び、任意の return/例外時に自動停止する
class ProgressReporter {
public:
    ProgressReporter(const std::function<void(const TsumeProgressInfo&)>& cb, int interval_ms,
                     bool show_multipv, Clock::time_point start, const std::atomic_bool& stop,
                     const LiveStats& stats)
        : cb_(cb),
          show_multipv_(show_multipv),
          start_(start),
          stop_(stop),
          stats_(stats) {
        if (!cb_) return;
        const int clamped_interval = std::max(50, interval_ms);
        worker_ = std::thread([this, clamped_interval]() { run_loop(clamped_interval); });
    }

    ~ProgressReporter() { stop(); }

    ProgressReporter(const ProgressReporter&) = delete;
    ProgressReporter& operator=(const ProgressReporter&) = delete;

    void set_multipv_rank(int rank) noexcept {
        current_rank_.store(rank, std::memory_order_relaxed);
    }

    void emit_alternatives(const std::vector<TsumeAlternative>& alternatives) {
        if (!cb_) return;
        const std::uint64_t nodes =
            std::max<std::uint64_t>(1, stats_.shared_nodes.load(std::memory_order_relaxed));
        const int hf = stats_.hashfull.load(std::memory_order_relaxed);
        const std::int64_t elapsed = elapsed_ms_now();
        const int dd = stats_.dfpn_depth.load(std::memory_order_relaxed);

        std::lock_guard<std::mutex> cb_lock(cb_mutex_);
        for (std::size_t rank = 0; rank < alternatives.size(); ++rank) {
            const TsumeAlternative& alt = alternatives[rank];
            TsumeProgressInfo info;
            info.depth = alt.plies;
            info.seldepth = std::max(alt.plies, dd);
            info.multipv = static_cast<int>(rank) + 1;
            info.show_multipv = show_multipv_;
            info.has_mate = true;
            info.mate_plies = alt.plies;
            info.upperbound = false;
            info.nodes = nodes;
            info.elapsed_ms = elapsed;
            info.hashfull_permille = hf;
            info.pv = alt.line;
            cb_(info);
            emitted_any_.store(true, std::memory_order_relaxed);
        }
    }

    void emit_final_non_mate(std::uint64_t total_nodes) {
        if (!cb_) return;
        if (!emitted_any_.load(std::memory_order_relaxed) && total_nodes == 0) return;
        const int id = stats_.iter_depth.load(std::memory_order_relaxed);
        const int dd = stats_.dfpn_depth.load(std::memory_order_relaxed);
        TsumeProgressInfo info;
        info.depth = id > 0 ? id : dd;
        info.seldepth = std::max(id, dd);
        info.multipv = 1;
        info.show_multipv = show_multipv_;
        info.nodes = total_nodes;
        info.elapsed_ms = elapsed_ms_now();
        info.hashfull_permille = stats_.hashfull.load(std::memory_order_relaxed);
        std::lock_guard<std::mutex> cb_lock(cb_mutex_);
        cb_(info);
    }

    void stop() {
        if (!worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(wait_mutex_);
            done_ = true;
        }
        wait_cv_.notify_all();
        worker_.join();
    }

private:
    std::int64_t elapsed_ms_now() const noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_).count();
    }

    void run_loop(int interval_ms) {
        while (true) {
            {
                std::unique_lock<std::mutex> lock(wait_mutex_);
                wait_cv_.wait_for(lock, std::chrono::milliseconds(interval_ms), [this]() {
                    return done_ || stop_.load(std::memory_order_relaxed);
                });
                if (done_ || stop_.load(std::memory_order_relaxed)) break;
            }
            // wait_mutex_ を解放した状態でスナップショットを作成しコールバックを実行する
            const std::uint64_t nodes = stats_.shared_nodes.load(std::memory_order_relaxed);
            if (nodes == 0) continue;
            const int id = stats_.iter_depth.load(std::memory_order_relaxed);
            const int dd = stats_.dfpn_depth.load(std::memory_order_relaxed);
            const int bp = stats_.best_plies.load(std::memory_order_relaxed);
            const int hf = stats_.hashfull.load(std::memory_order_relaxed);
            const std::uint32_t cm = stats_.current_move_raw.load(std::memory_order_relaxed);

            TsumeProgressInfo info;
            info.depth = id > 0 ? id : dd;
            info.seldepth = std::max(id, dd);
            info.multipv = current_rank_.load(std::memory_order_relaxed);
            info.show_multipv = show_multipv_;
            if (bp > 0) {
                // KomoringHeights / 特定 GUI 互換のため、最短確定前の暫定詰み手数は upperbound のまま維持する
                info.has_mate = true;
                info.mate_plies = bp;
                info.upperbound = true;
            }
            info.nodes = nodes;
            info.elapsed_ms = elapsed_ms_now();
            info.hashfull_permille = hf;
            if (cm != 0) info.currmove = CompactMove(cm).to_move();

            std::lock_guard<std::mutex> cb_lock(cb_mutex_);
            {
                std::lock_guard<std::mutex> done_lock(wait_mutex_);
                if (done_) break;
            }
            cb_(info);
            emitted_any_.store(true, std::memory_order_relaxed);
        }
    }

    const std::function<void(const TsumeProgressInfo&)>& cb_;
    bool show_multipv_ = false;
    Clock::time_point start_;
    const std::atomic_bool& stop_;
    const LiveStats& stats_;

    std::mutex wait_mutex_;
    std::condition_variable wait_cv_;
    bool done_ = false;
    std::mutex cb_mutex_;
    std::atomic<int> current_rank_{1};
    std::atomic_bool emitted_any_{false};
    std::thread worker_;
};

}  // namespace

bool TsumeSession::verify_mating_line(const Position& position, Color attacker,
                                      const std::vector<Move>& line) {
    Position cur = position;
    if (line.empty()) {
        return cur.side_to_move() != attacker && cur.is_in_check(cur.side_to_move()) &&
               !cur.has_legal_move();
    }
    std::deque<StateInfo> states;
    for (const Move& move : line) {
        if (!move.is_valid()) return false;
        const CompactMove cm = CompactMove::from_move(move);
        if (!cur.is_legal_move(cm)) return false;
        const bool attack = cur.side_to_move() == attacker;
        cur.do_move(cm, states.emplace_back());
        if (attack && !cur.is_in_check(cur.side_to_move())) return false;
    }
    return cur.side_to_move() != attacker && cur.is_in_check(cur.side_to_move()) &&
           !cur.has_legal_move();
}

TsumeDfpnSearch::Result TsumeSession::run_dfpn(const Position& position, Color attacker,
                                               int max_plies, int time_limit_ms,
                                               const std::atomic_bool& stop,
                                               const std::atomic_bool& also_stop,
                                               int requested_threads, bool auto_budget,
                                               bool want_line,
                                               const TsumeParallelDfpnSearch::RunOptions& run_options,
                                               TsumeParallelDfpnSearch* external_pool,
                                               std::size_t hash_mb) {
    TsumeThreadBudget::Grant budget_grant;
    int effective_threads = std::max(1, requested_threads);
    if (auto_budget) {
        budget_grant = TsumeThreadBudget::acquire(effective_threads);
        if (external_pool == nullptr) {
            // 取得したスレッド予算を実際に並列度へ適用する
            effective_threads = budget_grant.total_threads();
        }
    }
    if (external_pool != nullptr) {
        return external_pool->solve_ex(position, attacker, max_plies, time_limit_ms, stop, &also_stop,
                                       want_line, run_options);
    }

    const TsumeDfpnSearch::TableLimits limits =
        hash_mb > 0 ? TsumeDfpnSearch::TableLimits::for_memory_mb(hash_mb)
                    : TsumeDfpnSearch::TableLimits{};

    if (effective_threads > 1) {
        if (!session_dfpn_pool_ || session_dfpn_threads_ != effective_threads ||
            session_dfpn_hash_mb_ != hash_mb) {
            session_dfpn_pool_ = std::make_unique<TsumeParallelDfpnSearch>(
                effective_threads, TsumeParallelDfpnSearch::ParallelOptions{}, limits);
            session_dfpn_threads_ = effective_threads;
            session_dfpn_hash_mb_ = hash_mb;
        }
        return session_dfpn_pool_->solve_ex(position, attacker, max_plies, time_limit_ms, stop,
                                            &also_stop, want_line, run_options);
    }

    if (!session_dfpn_single_ || session_dfpn_hash_mb_ != hash_mb) {
        session_dfpn_single_ = std::make_unique<TsumeDfpnSearch>(limits, true);
        session_dfpn_hash_mb_ = hash_mb;
    }
    tsume_internal::DfpnConfig cfg;
    cfg.use_learned_order = run_options.use_learned_order;

    tsume_internal::SolveRequest req;
    req.max_plies = max_plies;
    req.time_limit_ms = time_limit_ms;
    req.node_limit = run_options.node_limit;
    req.want_line = want_line;
    req.verify_min_length = run_options.verify_min_length;
    req.excluded_root_moves = run_options.excluded_root_moves;

    tsume_internal::SolveObserver obs;
    obs.stops = tsume_proof::StopGroup{{{&stop, &also_stop, nullptr}}};
    obs.shared_nodes = run_options.shared_nodes;
    obs.shared_node_limit = run_options.shared_nodes != nullptr ? run_options.node_limit : 0;
    obs.progress_depth = run_options.progress_depth;
    obs.progress_hashfull = run_options.progress_hashfull;
    obs.progress_best_plies = run_options.progress_best_plies;

    return session_dfpn_single_->solve_request(position, attacker, cfg, req, obs);
}

TsumeSolution TsumeSession::solve_attack(const Position& position, int time_limit_ms,
                                         const std::atomic_bool& stop, int threads,
                                         const TsumeSolveOptions& options,
                                         TsumeParallelDfpnSearch* external_pool) {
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
            info.elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
            options.progress_cb(info);
        }
        return solved;
    }

    LiveStats stats;
    stats.shared_node_limit = options.node_limit;
    const int target_pv = root_is_and ? 1 : std::clamp(options.multi_pv, 1, 32);
    const bool show_multipv = target_pv > 1;
    const bool auto_budget = threads <= 0;
    const int dfpn_threads =
        external_pool != nullptr
            ? external_pool->thread_count()
            : (auto_budget ? TsumeParallelDfpnSearch::default_thread_count()
                           : tsume_dfpn_thread_count(threads));
    const int iter_threads = auto_budget ? 1 : std::max(1, threads - dfpn_threads);
    const bool verify_min_length = (options.post_search_level == TsumePostSearchLevel::MinLength);
    const int effective_grace_ms =
        (verify_min_length && options.detail_level != TsumeDetailLevel::LengthOnly)
            ? std::max(0, options.grace_ms)
            : 0;

    ProgressReporter reporter(options.progress_cb, options.progress_interval_ms, show_multipv,
                              start, stop, stats);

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
        const int rem_ms = remaining_ms(timed, deadline);
        if (rem_ms < 0) {
            last_status = TsumeSolution::Status::Unknown;
            break;
        }
        if (options.node_limit > 0 &&
            stats.shared_nodes.load(std::memory_order_relaxed) >= options.node_limit) {
            last_status = TsumeSolution::Status::Unknown;
            break;
        }

        reporter.set_multipv_rank(pv_idx + 1);
        stats.reset_for_pv();

        const std::vector<Move>* excl_ptr = excluded.empty() ? nullptr : &excluded;
        const Clock::time_point run_start = Clock::now();

        TsumeParallelDfpnSearch::RunOptions dfpn_opts;
        dfpn_opts.use_learned_order = options.use_learned_order;
        dfpn_opts.verify_min_length = verify_min_length;
        dfpn_opts.node_limit = options.node_limit;
        dfpn_opts.excluded_root_moves = excl_ptr;
        dfpn_opts.shared_nodes = &stats.shared_nodes;
        dfpn_opts.progress_depth = &stats.dfpn_depth;
        dfpn_opts.progress_hashfull = &stats.hashfull;
        dfpn_opts.progress_best_plies = &stats.best_plies;

        auto run_iterative = [&](const std::atomic_bool& stop_iter) -> AttackOutcome {
            TsumeThreadBudget::Grant budget_grant;
            const int use_threads =
                auto_budget
                    ? (budget_grant = TsumeThreadBudget::acquire(), budget_grant.total_threads())
                    : std::max(1, iter_threads);
            iterative_solver_.set_node_limit(options.node_limit);
            iterative_solver_.set_live_stats(&stats.shared_nodes, stats.shared_node_limit,
                                             &stats.iter_depth, &stats.current_move_raw);
            Position work = position;
            std::deque<StateInfo> line_states;
            std::uint64_t total_nodes = 0;
            const auto step_solve = [&](int depth, bool at_root) {
                iterative_solver_.set_excluded_root_moves(at_root ? excl_ptr : nullptr);
                const int millis = remaining_ms(timed, deadline);
                if (millis < 0) {
                    TsumeResult expired;
                    expired.status = TsumeStatus::Timeout;
                    return expired;
                }
                TsumeResult res = iterative_solver_.solve(work, attacker, depth, millis, stop,
                                                          use_threads, &stop_iter);
                total_nodes += res.nodes;
                return res;
            };

            AttackOutcome outcome;
            TsumeResult res = step_solve(TsumeSearch::kMaxPlies, true);
            outcome.nodes = total_nodes;
            if (res.status == TsumeStatus::Limit) {
                outcome.termination = RaceTermination::DepthOrTableLimit;
                return outcome;
            }
            if (res.status == TsumeStatus::Timeout) {
                outcome.termination = RaceTermination::Timeout;
                return outcome;
            }
            if (res.status == TsumeStatus::Cancelled) {
                outcome.termination = RaceTermination::Cancelled;
                return outcome;
            }
            if (res.status == TsumeStatus::NoMate) {
                outcome.concluded = true;
                outcome.status = TsumeSolution::Status::NoMate;
                outcome.termination = RaceTermination::Solved;
                return outcome;
            }

            if (options.detail_level == TsumeDetailLevel::LengthOnly) {
                outcome.concluded = true;
                outcome.status = TsumeSolution::Status::Mate;
                outcome.plies = res.plies;
                outcome.best_move = res.move;
                outcome.termination = RaceTermination::Solved;
                return outcome;
            }
            if (options.detail_level == TsumeDetailLevel::FirstMove) {
                if (res.plies > 0 && !res.move.is_valid()) return outcome;
                outcome.concluded = true;
                outcome.status = TsumeSolution::Status::Mate;
                outcome.plies = res.plies;
                outcome.best_move = res.move;
                outcome.termination = RaceTermination::Solved;
                return outcome;
            }

            std::vector<Move> line;
            while (res.status == TsumeStatus::Mate && res.plies > 0) {
                if (!res.move.is_valid()) break;
                const CompactMove cm = CompactMove::from_move(res.move);
                if (!work.is_legal_move(cm)) break;
                work.do_move(cm, line_states.emplace_back());
                line.push_back(res.move);
                res = step_solve(res.plies - 1, false);
            }
            outcome.nodes = total_nodes;
            if (res.status == TsumeStatus::Mate && res.plies == 0 &&
                verify_mating_line(position, attacker, line)) {
                outcome.concluded = true;
                outcome.status = TsumeSolution::Status::Mate;
                outcome.plies = static_cast<int>(line.size());
                if (!line.empty()) outcome.best_move = line.front();
                outcome.line = std::move(line);
                outcome.termination = RaceTermination::Solved;
            }
            return outcome;
        };

        auto run_proof = [&](const std::atomic_bool& stop_proof) -> AttackOutcome {
            AttackOutcome outcome;
            const bool want_line = (options.detail_level == TsumeDetailLevel::FullLine);
            TsumeDfpnSearch::Result res = run_dfpn(position, attacker, TsumeDfpnSearch::kNoPlyLimit,
                                                   rem_ms, stop, stop_proof, dfpn_threads,
                                                   auto_budget, want_line, dfpn_opts, external_pool,
                                                   options.hash_mb);
            outcome.nodes = res.nodes;
            outcome.termination = map_dfpn_termination(res.termination);
            if (res.status == TsumeDfpnSearch::Status::NoMate) {
                outcome.concluded = true;
                outcome.status = TsumeSolution::Status::NoMate;
            } else if (res.status == TsumeDfpnSearch::Status::Mate &&
                       (!verify_min_length || res.exact)) {
                if (options.detail_level == TsumeDetailLevel::LengthOnly) {
                    outcome.concluded = true;
                    outcome.status = TsumeSolution::Status::Mate;
                    outcome.plies = res.plies;
                    outcome.best_move = res.move;
                } else if (options.detail_level == TsumeDetailLevel::FirstMove) {
                    if (res.plies == 0 || res.move.is_valid()) {
                        outcome.concluded = true;
                        outcome.status = TsumeSolution::Status::Mate;
                        outcome.plies = res.plies;
                        outcome.best_move = res.move;
                    }
                } else if (static_cast<int>(res.line.size()) == res.plies &&
                           verify_mating_line(position, attacker, res.line)) {
                    outcome.concluded = true;
                    outcome.status = TsumeSolution::Status::Mate;
                    outcome.plies = res.plies;
                    if (!res.line.empty()) outcome.best_move = res.line.front();
                    outcome.line = std::move(res.line);
                }
            }
            return outcome;
        };

        auto [iterative, proof] = run_dual_race<AttackOutcome>(
            stop, effective_grace_ms, run_start, run_iterative, run_proof,
            [](const AttackOutcome& p) { return p.status == TsumeSolution::Status::Mate; });

        if (iterative.concluded || proof.concluded) {
            AttackOutcome& chosen = iterative.concluded ? iterative : proof;
            if (pv_idx == 0) first_by_proof = !iterative.concluded;
            last_status = chosen.status;
            last_exhausted = false;
            if (chosen.status == TsumeSolution::Status::Mate) {
                alternatives.push_back(
                    TsumeAlternative{chosen.plies, chosen.best_move, std::move(chosen.line)});
                std::stable_sort(alternatives.begin(), alternatives.end(),
                                 [](const TsumeAlternative& a, const TsumeAlternative& b) {
                                     return a.plies < b.plies;
                                 });
                reporter.emit_alternatives(alternatives);
                if (!chosen.best_move.is_valid() || chosen.plies <= 0) break;
                excluded.push_back(chosen.best_move);
                continue;
            }
            break;
        }

        if (stop.load(std::memory_order_relaxed)) {
            last_status = TsumeSolution::Status::Cancelled;
            last_exhausted = false;
        } else {
            last_status = TsumeSolution::Status::Unknown;
            // 明示的な TerminationReason のみで exhausted を判定（壁時計推測を廃止）
            last_exhausted = (iterative.termination == RaceTermination::DepthOrTableLimit &&
                              proof.termination == RaceTermination::DepthOrTableLimit);
        }
        break;
    }

    reporter.stop();

    TsumeSolution solution;
    solution.nodes = stats.shared_nodes.load(std::memory_order_relaxed);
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
        reporter.emit_final_non_mate(solution.nodes);
    }
    return solution;
}

TsumeResult TsumeSession::solve_defense(const Position& position, Color attacker, int remaining_plies,
                                        int time_limit_ms, const std::atomic_bool& stop, int threads,
                                        int grace_ms, bool use_learned_order,
                                        TsumeParallelDfpnSearch* external_pool) {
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
        external_pool != nullptr
            ? external_pool->thread_count()
            : (auto_budget ? TsumeParallelDfpnSearch::default_thread_count()
                           : tsume_dfpn_thread_count(threads));
    const int iter_threads = auto_budget ? 1 : std::max(1, threads - dfpn_threads);

    auto run_iterative = [&](const std::atomic_bool& stop_iter) -> DefenseOutcome {
        TsumeThreadBudget::Grant budget_grant;
        const int use_threads =
            auto_budget
                ? (budget_grant = TsumeThreadBudget::acquire(), budget_grant.total_threads())
                : std::max(1, iter_threads);
        TsumeResult res = iterative_solver_.solve(position, attacker, remaining_plies,
                                                  normalized_limit_ms, stop, use_threads, &stop_iter);
        const bool limit_concludes = res.status == TsumeStatus::Limit && exact_limit_concludes;
        if (res.status == TsumeStatus::Mate || res.status == TsumeStatus::NoMate || limit_concludes) {
            return DefenseOutcome{true, res};
        }
        if (res.status == TsumeStatus::Limit) res.status = TsumeStatus::Timeout;
        return DefenseOutcome{false, res};
    };

    auto run_proof = [&](const std::atomic_bool& stop_proof) -> DefenseOutcome {
        TsumeParallelDfpnSearch::RunOptions run_opts;
        run_opts.use_learned_order = use_learned_order;
        const TsumeDfpnSearch::Result proof =
            run_dfpn(position, attacker, max_plies, normalized_limit_ms, stop, stop_proof,
                     dfpn_threads, auto_budget, false, run_opts, external_pool, 0);
        TsumeResult res;
        switch (proof.status) {
            case TsumeDfpnSearch::Status::Mate:
                if (!proof.exact) return DefenseOutcome{false, TsumeResult{}};
                res.status = TsumeStatus::Mate;
                res.plies = proof.plies;
                break;
            case TsumeDfpnSearch::Status::TooLong:
                res.status = TsumeStatus::Limit;
                break;
            case TsumeDfpnSearch::Status::NoMate:
                res.status = TsumeStatus::NoMate;
                break;
            case TsumeDfpnSearch::Status::Unknown:
            case TsumeDfpnSearch::Status::Cancelled:
                return DefenseOutcome{false, TsumeResult{}};
        }
        res.move = proof.move;
        res.nodes = proof.nodes;
        return DefenseOutcome{true, res};
    };

    auto [iterative, proof] = run_dual_race<DefenseOutcome>(
        stop, std::max(0, grace_ms), start, run_iterative, run_proof,
        [](const DefenseOutcome& p) { return p.result.status == TsumeStatus::Mate; });

    if (iterative.concluded) return iterative.result;
    if (proof.concluded) return proof.result;

    TsumeResult unresolved;
    unresolved.status =
        stop.load(std::memory_order_relaxed) ? TsumeStatus::Cancelled : TsumeStatus::Timeout;
    return unresolved;
}

}  // namespace shogi

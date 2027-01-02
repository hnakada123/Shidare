// 詰将棋デュアル競走セッション（TsumeSession）の実装。

#include "tsume_session.h"

#include "movegen.h"
#include "tsume_board_table.h"
#include "tsume_dominance.h"
#include "tsume_proof_shared.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_set>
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
    tsume_proof::LiveBoardTable live_board_table{};

    void reset_for_pv() noexcept {
        iter_depth.store(0, std::memory_order_relaxed);
        dfpn_depth.store(0, std::memory_order_relaxed);
        best_plies.store(0, std::memory_order_relaxed);
        current_move_raw.store(0, std::memory_order_relaxed);
    }
};

struct LivePvSnapshot {
    std::vector<Move> pv;
    Move currmove{};
    bool has_score_cp = false;
    int score_cp = 0;
    bool has_mate = false;
    int mate_plies = 0;
};

int compute_tsume_score_cp(std::uint64_t pn, std::uint64_t dn, TsumeScoreCalculation calc,
                           bool root_is_and, bool& out_has_score) noexcept {
    if (calc == TsumeScoreCalculation::None) {
        out_has_score = false;
        return 0;
    }
    out_has_score = true;
    int cp = 0;
    switch (calc) {
        case TsumeScoreCalculation::None:
            out_has_score = false;
            return 0;
        case TsumeScoreCalculation::Dn:
            cp = static_cast<int>(std::min<std::uint64_t>(dn, 30000ULL));
            break;
        case TsumeScoreCalculation::MinusPn:
            cp = -static_cast<int>(std::min<std::uint64_t>(pn, 30000ULL));
            break;
        case TsumeScoreCalculation::Ponanza:
            if (pn == 0) {
                cp = 30000;
            } else if (dn == 0) {
                cp = -30000;
            } else {
                const double ratio = static_cast<double>(dn) / static_cast<double>(pn);
                const long long raw = std::llround(600.0 * std::log(ratio));
                cp = static_cast<int>(std::clamp<long long>(raw, -30000LL, 30000LL));
            }
            break;
    }
    return root_is_and ? -cp : cp;
}

bool move_in_list(CompactMove mv, const std::vector<CompactMove>& list) noexcept {
    for (const CompactMove item : list) {
        if (item == mv) return true;
    }
    return false;
}

// 共有 UnifiedBoardTable から探索スレッド非停止・ロックフリーで途中 PV と擬似評価値を抽出する。
LivePvSnapshot extract_live_pv(const Position& root_pos, Color attacker, bool root_is_and,
                               const std::vector<CompactMove>& excluded_root,
                               const tsume_proof::UnifiedBoardTable& table, std::uint32_t est_gen,
                               int best_plies, TsumeScoreCalculation score_calc,
                               const std::atomic_bool& stop_a,
                               const std::atomic_bool& stop_b) {
    using PR = tsume_proof::UnifiedBoardTable::ProbeResult;
    using tsume_proof::kInfinite;
    using tsume_proof::kMaxDepth;
    using tsume_proof::kNoLength;
    using tsume_proof::kUnlimited;

    LivePvSnapshot out;
    if (!table.is_configured()) return out;

    const auto cancelled = [&]() noexcept {
        return stop_a.load(std::memory_order_relaxed) || stop_b.load(std::memory_order_relaxed);
    };

    // 暫定詰みが既に見つかっている場合は証明エントリを優先して辿り、暫定詰み手順を抽出する
    int mate_budget = best_plies;
    if (mate_budget > 0 && excluded_root.empty()) {
        tsume_proof::Proof rp;
        if (table.find_proof(tsume_dom::site_of(root_pos, attacker), mate_budget, rp) &&
            static_cast<int>(rp.length) < mate_budget) {
            mate_budget = static_cast<int>(rp.length);
        }
    }

    if (mate_budget > 0) {
        out.has_mate = true;
        out.mate_plies = mate_budget;

        Position cur = root_pos;
        std::deque<StateInfo> states;
        std::unordered_set<std::uint64_t> visited_keys;
        visited_keys.reserve(static_cast<std::size_t>(std::min(mate_budget + 8, 2048)));
        visited_keys.insert(cur.position_key());

        MoveList moves;
        int budget = mate_budget;
        const int max_steps = std::min(mate_budget, kMaxDepth);
        for (int step = 0; step < max_steps && budget > 0; ++step) {
            if (cancelled()) break;
            const bool attack = (cur.side_to_move() == attacker);
            const tsume_proof::Site cur_site = tsume_dom::site_of(cur, attacker);
            if (attack) {
                movegen::generate_moves<GenType::Checks>(cur, moves);
                if (moves.empty()) break;

                CompactMove best_mv{};
                int best_len = kNoLength;
                for (const CompactMove mv : moves) {
                    if (step == 0 && move_in_list(mv, excluded_root)) continue;
                    std::uint64_t cpk = 0;
                    std::uint64_t cbk = 0;
                    cur.tsume_keys_after(mv, cpk, cbk);
                    if (visited_keys.count(cpk) != 0) continue;
                    const tsume_proof::Site csite = tsume_dom::site_after_key(
                        cbk, attacker, cur_site, mv, cur.piece_at(mv.to()), true);
                    tsume_proof::Proof p;
                    if (table.find_proof(csite, budget - 1, p)) {
                        if (static_cast<int>(p.length) < best_len) {
                            best_len = static_cast<int>(p.length);
                            best_mv = mv;
                        }
                    }
                }
                // 暫定短縮直後は子局面の証明長が budget - 1 を一時的に上回る場合があるため kUnlimited でも照合
                if (best_mv.is_none()) {
                    for (const CompactMove mv : moves) {
                        if (step == 0 && move_in_list(mv, excluded_root)) continue;
                        std::uint64_t cpk = 0;
                        std::uint64_t cbk = 0;
                        cur.tsume_keys_after(mv, cpk, cbk);
                        if (visited_keys.count(cpk) != 0) continue;
                        const tsume_proof::Site csite = tsume_dom::site_after_key(
                            cbk, attacker, cur_site, mv, cur.piece_at(mv.to()), true);
                        tsume_proof::Proof p;
                        if (table.find_proof(csite, kUnlimited, p)) {
                            if (static_cast<int>(p.length) < best_len) {
                                best_len = static_cast<int>(p.length);
                                best_mv = mv;
                            }
                        }
                    }
                }
                // 0 手詰み葉は置換表へ格納しないため、残 3 手以下または未発見時に直接確認する
                if (budget <= 3 || best_mv.is_none()) {
                    for (const CompactMove mv : moves) {
                        if (step == 0 && move_in_list(mv, excluded_root)) continue;
                        StateInfo st;
                        cur.do_tsume_move(mv, st, true);
                        const bool mated = !cur.has_legal_move();
                        cur.undo_move(mv);
                        if (mated) {
                            best_mv = mv;
                            best_len = 0;
                            break;
                        }
                    }
                }
                if (best_mv.is_none()) break;
                out.pv.push_back(best_mv.to_move());
                cur.do_tsume_move(best_mv, states.emplace_back(), true);
                visited_keys.insert(cur.position_key());
                if (best_len == 0) break;
                budget = best_len;
            } else {
                movegen::generate_moves<GenType::All>(cur, moves);
                if (moves.empty()) break;

                CompactMove best_mv{};
                int best_len = -1;
                for (const CompactMove mv : moves) {
                    std::uint64_t cpk = 0;
                    std::uint64_t cbk = 0;
                    cur.tsume_keys_after(mv, cpk, cbk);
                    if (visited_keys.count(cpk) != 0) continue;
                    const tsume_proof::Site csite = tsume_dom::site_after_key(
                        cbk, attacker, cur_site, mv, cur.piece_at(mv.to()), false);
                    tsume_proof::Proof p;
                    if (table.find_proof(csite, budget - 1, p)) {
                        if (static_cast<int>(p.length) > best_len) {
                            best_len = static_cast<int>(p.length);
                            best_mv = mv;
                        }
                    }
                }
                if (best_mv.is_none()) {
                    for (const CompactMove mv : moves) {
                        std::uint64_t cpk = 0;
                        std::uint64_t cbk = 0;
                        cur.tsume_keys_after(mv, cpk, cbk);
                        if (visited_keys.count(cpk) != 0) continue;
                        const tsume_proof::Site csite = tsume_dom::site_after_key(
                            cbk, attacker, cur_site, mv, cur.piece_at(mv.to()), false);
                        tsume_proof::Proof p;
                        if (table.find_proof(csite, kUnlimited, p)) {
                            if (static_cast<int>(p.length) > best_len) {
                                best_len = static_cast<int>(p.length);
                                best_mv = mv;
                            }
                        }
                    }
                }
                if (best_mv.is_none() && moves.size() == 1) {
                    best_mv = moves[0];
                    best_len = std::max(0, budget - 1);
                }
                if (best_mv.is_none()) break;
                out.pv.push_back(best_mv.to_move());
                cur.do_tsume_move(best_mv, states.emplace_back(), false);
                visited_keys.insert(cur.position_key());
                budget = best_len;
            }
        }
        if (!out.pv.empty()) out.currmove = out.pv.front();
        return out;
    }

    // 詰み未発見（Phase 1）: ルート子の (pn, dn) を集計して擬似評価値を算出し、最有力 PV を辿る
    constexpr int kMaxLivePvDepth = 2048;
    const std::uint32_t gen0 = (est_gen != 0) ? est_gen : table.make_estimate_gen(0);

    Position cur = root_pos;
    std::deque<StateInfo> states;
    std::unordered_set<std::uint64_t> visited_keys;
    visited_keys.reserve(512);
    visited_keys.insert(cur.position_key());

    MoveList moves;
    bool in_proven_subtree = false;
    for (int step = 0; step < kMaxLivePvDepth; ++step) {
        if (cancelled()) break;
        const bool attack = (cur.side_to_move() == attacker);
        const tsume_proof::Site cur_site = tsume_dom::site_of(cur, attacker);
        if (attack) {
            movegen::generate_moves<GenType::Checks>(cur, moves);
        } else {
            movegen::generate_moves<GenType::All>(cur, moves);
        }
        if (moves.empty()) break;

        bool any_visited = false;
        bool any_proven = false;
        bool all_proven = true;
        int root_min_proof = kNoLength;
        int root_max_proof = 0;
        std::uint64_t root_pn_sum = 0;
        std::uint64_t root_dn_sum = 0;
        std::uint32_t root_pn_min = kInfinite;
        std::uint32_t root_dn_min = kInfinite;
        int root_move_count = 0;

        CompactMove best_mv{};
        bool best_is_proof = false;
        bool best_is_exact = false;
        int best_proof_len = attack ? kNoLength : -1;
        std::uint32_t best_pn = kInfinite;
        std::uint32_t best_dn = attack ? 0 : kInfinite;

        for (const CompactMove mv : moves) {
            if (step == 0 && move_in_list(mv, excluded_root)) continue;
            ++root_move_count;

            std::uint64_t cpk = 0;
            std::uint64_t cbk = 0;
            cur.tsume_keys_after(mv, cpk, cbk);
            const tsume_proof::Site csite = tsume_dom::site_after_key(
                cbk, attacker, cur_site, mv, cur.piece_at(mv.to()), attack);

            PR pr;
            table.probe(csite, kUnlimited, 0, gen0, 0, 0, pr);

            bool visited = false;
            bool is_exact = false;
            bool is_proof = false;
            bool is_ref = false;
            int plen = kNoLength;
            std::uint32_t pn = 1;
            std::uint32_t dn = 1;

            switch (pr.kind) {
                case PR::Kind::Proof:
                    visited = true;
                    is_exact = true;
                    is_proof = true;
                    plen = static_cast<int>(pr.aux);
                    pn = 0;
                    dn = kInfinite;
                    break;
                case PR::Kind::Refutation:
                    visited = true;
                    is_exact = true;
                    is_ref = true;
                    pn = kInfinite;
                    dn = 0;
                    break;
                case PR::Kind::ExactEstimate:
                    visited = true;
                    is_exact = true;
                    pn = pr.numbers.pn;
                    dn = pr.numbers.dn;
                    break;
                case PR::Kind::DominatedEstimate:
                    visited = true;
                    pn = pr.has_pn_ub ? pr.pn_ub : (pr.has_pn_lb ? pr.pn_lb : 1U);
                    dn = pr.has_dn_lb ? pr.dn_lb : (pr.has_dn_ub ? pr.dn_ub : 1U);
                    break;
                case PR::Kind::PrevEstimate:
                case PR::Kind::Miss:
                    break;
            }

            if (step == 0) {
                if (visited) {
                    any_visited = true;
                    if (is_proof) {
                        any_proven = true;
                        root_min_proof = std::min(root_min_proof, plen);
                        root_max_proof = std::max(root_max_proof, plen);
                    } else {
                        all_proven = false;
                    }
                    if (pn < root_pn_min) root_pn_min = pn;
                    if (dn < root_dn_min) root_dn_min = dn;
                    root_pn_sum += pn;
                    root_dn_sum += dn;
                } else {
                    all_proven = false;
                    root_pn_sum += 1;
                    root_dn_sum += 1;
                }
            }

            if (!visited || visited_keys.count(cpk) != 0) continue;

            if (attack) {
                if (is_ref) continue;
                bool better = false;
                if (best_mv.is_none()) {
                    better = true;
                } else if (is_proof != best_is_proof) {
                    better = is_proof;
                } else if (is_proof) {
                    better = plen < best_proof_len;
                } else if (pn != best_pn) {
                    better = pn < best_pn;
                } else if (is_exact != best_is_exact) {
                    better = is_exact;
                } else {
                    better = dn > best_dn;
                }
                if (better) {
                    best_mv = mv;
                    best_is_proof = is_proof;
                    best_is_exact = is_exact;
                    best_proof_len = plen;
                    best_pn = pn;
                    best_dn = dn;
                }
            } else {
                bool better = false;
                if (in_proven_subtree) {
                    if (is_proof && (best_mv.is_none() || plen > best_proof_len)) {
                        better = true;
                    }
                } else if (best_mv.is_none()) {
                    better = true;
                } else if (is_proof != best_is_proof) {
                    // 未確定ノードでは未証明（探索中）の応手を優先して辿る
                    better = !is_proof;
                } else if (is_proof) {
                    better = plen > best_proof_len;
                } else if (dn != best_dn) {
                    better = dn < best_dn;
                } else if (is_exact != best_is_exact) {
                    better = is_exact;
                } else {
                    better = pn > best_pn;
                }
                if (better) {
                    best_mv = mv;
                    best_is_proof = is_proof;
                    best_is_exact = is_exact;
                    best_proof_len = plen;
                    best_pn = pn;
                    best_dn = dn;
                }
            }
        }

        if (step == 0 && any_visited && root_move_count > 0) {
            if ((attack && any_proven) || (!attack && all_proven)) {
                out.has_mate = true;
                out.mate_plies = 1 + (attack ? root_min_proof : root_max_proof);
            } else {
                const std::uint64_t r_pn = attack ? std::uint64_t{root_pn_min} : root_pn_sum;
                const std::uint64_t r_dn = attack ? root_dn_sum : std::uint64_t{root_dn_min};
                out.score_cp =
                    compute_tsume_score_cp(r_pn, r_dn, score_calc, root_is_and, out.has_score_cp);
            }
        }

        if (!attack && best_mv.is_none() && step > 0 && moves.size() == 1) {
            std::uint64_t cpk = 0;
            std::uint64_t cbk = 0;
            cur.tsume_keys_after(moves[0], cpk, cbk);
            if (visited_keys.count(cpk) == 0) {
                best_mv = moves[0];
            }
        }
        if (best_mv.is_none()) break;
        if (best_is_proof) in_proven_subtree = true;
        out.pv.push_back(best_mv.to_move());
        cur.do_tsume_move(best_mv, states.emplace_back(), attack);
        visited_keys.insert(cur.position_key());
        if (best_is_proof && best_proof_len == 0) break;
    }

    if (!out.pv.empty()) out.currmove = out.pv.front();
    return out;
}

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
                     const LiveStats& stats, const Position& root_pos, Color attacker,
                     bool root_is_and, TsumeScoreCalculation score_calc)
        : cb_(cb),
          show_multipv_(show_multipv),
          start_(start),
          stop_(stop),
          stats_(stats),
          root_pos_(root_pos),
          attacker_(attacker),
          root_is_and_(root_is_and),
          score_calc_(score_calc) {
        if (!cb_ || interval_ms <= 0) return;
        const int clamped_interval = std::max(50, interval_ms);
        worker_ = std::thread([this, clamped_interval]() { run_loop(clamped_interval); });
    }

    ~ProgressReporter() { stop(); }

    ProgressReporter(const ProgressReporter&) = delete;
    ProgressReporter& operator=(const ProgressReporter&) = delete;

    void set_multipv_context(int rank, const std::vector<Move>& excluded) {
        std::lock_guard<std::mutex> lock(ctx_mutex_);
        current_rank_.store(rank, std::memory_order_relaxed);
        excluded_root_.clear();
        excluded_root_.reserve(excluded.size());
        for (const Move& m : excluded) {
            const CompactMove cm = CompactMove::from_move(m);
            if (!cm.is_none()) excluded_root_.push_back(cm);
        }
        last_reported_best_plies_.store(0, std::memory_order_relaxed);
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
            if (alt.best_move.is_valid()) info.currmove = alt.best_move;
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
        done_flag_.store(true, std::memory_order_relaxed);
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
        const auto interval = std::chrono::milliseconds(interval_ms);
        const auto poll = std::chrono::milliseconds(std::min(interval_ms, 50));
        Clock::time_point next_emit = start_ + interval;

        while (true) {
            {
                std::unique_lock<std::mutex> lock(wait_mutex_);
                wait_cv_.wait_for(lock, poll, [this]() {
                    return done_ || stop_.load(std::memory_order_relaxed);
                });
                if (done_ || stop_.load(std::memory_order_relaxed)) break;
            }
            const Clock::time_point now = Clock::now();
            const int bp = stats_.best_plies.load(std::memory_order_relaxed);
            const int prev_bp = last_reported_best_plies_.load(std::memory_order_relaxed);
            const bool mate_improved = (bp > 0 && (prev_bp == 0 || bp < prev_bp));
            const bool timer_due = (now >= next_emit);
            if (!mate_improved && !timer_due) continue;
            if (timer_due) {
                while (next_emit <= now) next_emit += interval;
            }

            // wait_mutex_ を解放した状態でスナップショットを作成しコールバックを実行する
            const std::uint64_t nodes = stats_.shared_nodes.load(std::memory_order_relaxed);
            if (nodes == 0) continue;
            const int id = stats_.iter_depth.load(std::memory_order_relaxed);
            const int dd = stats_.dfpn_depth.load(std::memory_order_relaxed);
            const int hf = stats_.hashfull.load(std::memory_order_relaxed);
            const std::uint32_t cm = stats_.current_move_raw.load(std::memory_order_relaxed);

            std::vector<CompactMove> excluded_copy;
            {
                std::lock_guard<std::mutex> lock(ctx_mutex_);
                excluded_copy = excluded_root_;
            }

            LivePvSnapshot live;
            stats_.live_board_table.with_table(
                [&](const tsume_proof::UnifiedBoardTable& tbl, std::uint32_t gen) {
                    live = extract_live_pv(root_pos_, attacker_, root_is_and_, excluded_copy, tbl,
                                           gen, bp, score_calc_, stop_, done_flag_);
                });
            if (done_flag_.load(std::memory_order_relaxed) ||
                stop_.load(std::memory_order_relaxed)) {
                break;
            }

            TsumeProgressInfo info;
            info.multipv = current_rank_.load(std::memory_order_relaxed);
            info.show_multipv = show_multipv_;
            if (bp > 0 || live.has_mate) {
                // KomoringHeights / 特定 GUI 互換のため、最短確定前の暫定詰み手数は upperbound のまま維持する
                info.has_mate = true;
                info.mate_plies = (bp > 0 && (!live.has_mate || bp <= live.mate_plies))
                                      ? bp
                                      : live.mate_plies;
                info.upperbound = true;
                last_reported_best_plies_.store(info.mate_plies, std::memory_order_relaxed);
            } else if (live.has_score_cp) {
                info.has_score_cp = true;
                info.score_cp = live.score_cp;
            }
            info.nodes = nodes;
            info.elapsed_ms = elapsed_ms_now();
            info.hashfull_permille = hf;
            info.pv = std::move(live.pv);
            if (live.currmove.is_valid()) {
                info.currmove = live.currmove;
            } else if (cm != 0) {
                info.currmove = CompactMove(cm).to_move();
            }
            info.depth = !info.pv.empty() ? static_cast<int>(info.pv.size())
                                          : (id > 0 ? id : dd);
            info.seldepth = std::max({info.depth, id, dd});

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
    const Position& root_pos_;
    Color attacker_ = Color::Black;
    bool root_is_and_ = false;
    TsumeScoreCalculation score_calc_ = TsumeScoreCalculation::Ponanza;

    std::mutex wait_mutex_;
    std::condition_variable wait_cv_;
    bool done_ = false;
    std::atomic_bool done_flag_{false};
    std::mutex ctx_mutex_;
    std::vector<CompactMove> excluded_root_;
    std::mutex cb_mutex_;
    std::atomic<int> current_rank_{1};
    std::atomic<int> last_reported_best_plies_{0};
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
    obs.live_board_table = run_options.live_board_table;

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
                              start, stop, stats, position, attacker, root_is_and,
                              options.score_calculation);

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

        reporter.set_multipv_context(pv_idx + 1, excluded);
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
        dfpn_opts.live_board_table = &stats.live_board_table;

        auto run_iterative = [&](const std::atomic_bool& stop_iter) -> AttackOutcome {
            TsumeThreadBudget::Grant budget_grant;
            const int use_threads =
                auto_budget
                    ? (budget_grant = TsumeThreadBudget::acquire(), budget_grant.total_threads())
                    : std::max(1, iter_threads);
            TsumeRunOptions iter_opts;
            iter_opts.node_limit = options.node_limit;
            iter_opts.excluded_root_moves = excl_ptr;
            iter_opts.shared_nodes = &stats.shared_nodes;
            iter_opts.shared_node_limit = stats.shared_node_limit;
            iter_opts.progress_depth = &stats.iter_depth;
            iter_opts.current_move_raw = &stats.current_move_raw;

            AttackOutcome outcome;
            const int init_ms = remaining_ms(timed, deadline);
            // 反復深化は短手数専用のため、長手数問題で CPU コアを延々と奪わないよう上限時間で打ち切る
            const int iter_cap_ms =
                (effective_grace_ms > 0) ? std::max(effective_grace_ms, 1500) : 300;
            const int iter_budget_ms =
                (init_ms <= 0 || init_ms > iter_cap_ms) ? iter_cap_ms : init_ms;
            TsumeResult res;
            if (init_ms < 0) {
                res.status = TsumeStatus::Timeout;
            } else {
                res = iterative_solver_.solve(position, attacker, TsumeSearch::kMaxPlies,
                                              iter_budget_ms, stop, use_threads, &stop_iter,
                                              iter_opts);
            }
            std::uint64_t total_nodes = res.nodes;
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
            const bool built = iterative_solver_.reconstruct_line(
                position, attacker, res, timed, deadline, stop, use_threads, &stop_iter, iter_opts,
                line, total_nodes);
            outcome.nodes = total_nodes;
            if (built && verify_mating_line(position, attacker, line)) {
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

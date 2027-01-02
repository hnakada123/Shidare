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

// 途中 PV の抽出条件（ルート局面と進捗の設定）。
struct LivePvQuery {
    const Position& root;
    Color attacker;
    bool root_is_and;
    const std::vector<CompactMove>& excluded_root;  // MultiPV で既に確定した初手
    int best_plies;                                 // 暫定詰みの手数（0 は未発見）
    TsumeScoreCalculation score_calc;
};

// ルートから PV を 1 手ずつ進めるカーソル。現局面の候補手・子局面の鍵・既出局面の判定をまとめる。
class PvCursor {
public:
    struct Child {
        tsume_proof::Site site;
        bool repeated = false;  // PV に既に現れた局面へ戻る
    };

    explicit PvCursor(const LivePvQuery& query) : pos_(query.root), attacker_(query.attacker) {
        enter_position();
        if (query.excluded_root.empty()) return;
        const MoveList all = moves_;
        moves_.clear();
        for (const CompactMove move : all) {
            if (std::find(query.excluded_root.begin(), query.excluded_root.end(), move) ==
                query.excluded_root.end()) {
                moves_.push_back(move);
            }
        }
    }

    PvCursor(const PvCursor&) = delete;
    PvCursor& operator=(const PvCursor&) = delete;

    bool attack() const noexcept { return attack_; }
    // 攻方は王手、玉方は全応手（ルートでは除外手を除く）
    const MoveList& moves() const noexcept { return moves_; }

    Child child(CompactMove move) const {
        std::uint64_t position_key = 0;
        std::uint64_t board_key = 0;
        pos_.tsume_keys_after(move, position_key, board_key);
        return {tsume_dom::site_after_key(board_key, attacker_, site_, move,
                                          pos_.piece_at(move.to()), attack_),
                visited_keys_.count(position_key) != 0};
    }

    // 指した時点で応手が残らない王手を返す（無ければ none）
    CompactMove find_mate_in_one() {
        for (const CompactMove move : moves_) {
            StateInfo state;
            pos_.do_tsume_move(move, state, true);
            const bool mated = !pos_.has_legal_move();
            pos_.undo_move(move);
            if (mated) return move;
        }
        return {};
    }

    void advance(CompactMove move) {
        pos_.do_tsume_move(move, states_.emplace_back(), attack_);
        enter_position();
    }

private:
    void enter_position() {
        attack_ = pos_.side_to_move() == attacker_;
        site_ = tsume_dom::site_of(pos_, attacker_);
        visited_keys_.insert(pos_.position_key());
        if (attack_) {
            movegen::generate_moves<GenType::Checks>(pos_, moves_);
        } else {
            movegen::generate_moves<GenType::All>(pos_, moves_);
        }
    }

    Position pos_;
    Color attacker_;
    bool attack_ = false;
    tsume_proof::Site site_;
    MoveList moves_;
    std::deque<StateInfo> states_;
    std::unordered_set<std::uint64_t> visited_keys_;
};

struct ProvenChild {
    CompactMove move{};
    int length = 0;
};

// remaining 手以内の詰みが証明済みの子から、攻方は最短、玉方は最長の手を選ぶ（無ければ move は none）
ProvenChild select_proven_child(const PvCursor& cursor, const tsume_proof::UnifiedBoardTable& table,
                                int remaining) {
    const bool attack = cursor.attack();
    ProvenChild best{{}, attack ? tsume_proof::kNoLength : -1};
    for (const CompactMove move : cursor.moves()) {
        const PvCursor::Child child = cursor.child(move);
        tsume_proof::Proof proof;
        if (child.repeated || !table.find_proof(child.site, remaining, proof)) continue;
        const int length = static_cast<int>(proof.length);
        if (attack ? length < best.length : length > best.length) best = {move, length};
    }
    return best;
}

// 暫定詰みの手数。ルートにより短い証明があればそれを採る（除外手があるときは別の初手の証明なので使わない）
int provisional_mate_plies(const LivePvQuery& query, const tsume_proof::UnifiedBoardTable& table) {
    if (query.best_plies <= 0 || !query.excluded_root.empty()) return query.best_plies;
    tsume_proof::Proof proof;
    const tsume_proof::Site site = tsume_dom::site_of(query.root, query.attacker);
    if (!table.find_proof(site, query.best_plies, proof)) return query.best_plies;
    return std::min(query.best_plies, static_cast<int>(proof.length));
}

// 暫定詰みの手順を、証明済みの子を辿って抽出する。
std::vector<Move> extract_mate_pv(PvCursor& cursor, const tsume_proof::UnifiedBoardTable& table,
                                  int mate_plies, const tsume_proof::StopGroup& stops) {
    std::vector<Move> pv;
    const int max_steps = std::min(mate_plies, tsume_proof::kMaxDepth);
    int budget = mate_plies;
    for (int step = 0; step < max_steps && budget > 0 && !stops.is_stopped(); ++step) {
        ProvenChild next = select_proven_child(cursor, table, budget - 1);
        // 暫定短縮の直後は、子局面の証明長が budget - 1 を一時的に上回る場合がある
        if (next.move.is_none()) {
            next = select_proven_child(cursor, table, tsume_proof::kUnlimited);
        }
        if (cursor.attack()) {
            // 0 手詰みの葉は置換表へ格納しないため、残り 3 手以下または未発見のときは直接確認する
            if (budget <= 3 || next.move.is_none()) {
                const CompactMove mate = cursor.find_mate_in_one();
                if (!mate.is_none()) next = {mate, 0};
            }
        } else if (next.move.is_none() && cursor.moves().size() == 1) {
            next = {cursor.moves()[0], budget - 1};
        }
        if (next.move.is_none()) break;
        pv.push_back(next.move.to_move());
        cursor.advance(next.move);
        budget = next.length;
    }
    return pv;
}

// 置換表から読んだ子局面の状態。未訪問は (pn, dn) = (1, 1) とみなす。
struct ChildEval {
    CompactMove move{};
    bool visited = false;
    bool exact = false;    // 優越関係による上下界ではなく、その局面自身の値
    bool proven = false;   // 詰みを証明済み（proof_length 手）
    bool refuted = false;  // 不詰を証明済み
    bool repeated = false;
    int proof_length = tsume_proof::kNoLength;
    std::uint32_t pn = 1;
    std::uint32_t dn = 1;
};

ChildEval evaluate_child(const PvCursor& cursor, CompactMove move,
                         const tsume_proof::UnifiedBoardTable& table, std::uint32_t est_gen) {
    using Probe = tsume_proof::UnifiedBoardTable::ProbeResult;
    const PvCursor::Child child = cursor.child(move);
    Probe probe;
    table.probe(child.site, tsume_proof::kUnlimited, 0, est_gen, 0, 0, probe);

    ChildEval eval;
    eval.move = move;
    eval.repeated = child.repeated;
    switch (probe.kind) {
        case Probe::Kind::Proof:
            eval.visited = eval.exact = eval.proven = true;
            eval.proof_length = static_cast<int>(probe.aux);
            eval.pn = 0;
            eval.dn = tsume_proof::kInfinite;
            break;
        case Probe::Kind::Refutation:
            eval.visited = eval.exact = eval.refuted = true;
            eval.pn = tsume_proof::kInfinite;
            eval.dn = 0;
            break;
        case Probe::Kind::ExactEstimate:
            eval.visited = eval.exact = true;
            eval.pn = probe.numbers.pn;
            eval.dn = probe.numbers.dn;
            break;
        case Probe::Kind::DominatedEstimate:
            eval.visited = true;
            eval.pn = probe.has_pn_ub ? probe.pn_ub : (probe.has_pn_lb ? probe.pn_lb : 1U);
            eval.dn = probe.has_dn_lb ? probe.dn_lb : (probe.has_dn_ub ? probe.dn_ub : 1U);
            break;
        case Probe::Kind::PrevEstimate:
        case Probe::Kind::Miss:
            break;
    }
    return eval;
}

// 攻方: 証明済みの最短、次に pn 最小、厳密値、dn 最大の順で優先する
bool is_better_attack(const ChildEval& a, const ChildEval& b) noexcept {
    if (a.proven != b.proven) return a.proven;
    if (a.proven) return a.proof_length < b.proof_length;
    if (a.pn != b.pn) return a.pn < b.pn;
    if (a.exact != b.exact) return a.exact;
    return a.dn > b.dn;
}

// 玉方: 未証明（探索中）の応手、次に dn 最小、厳密値、pn 最大の順で優先する。証明済み同士は最長を採る
bool is_better_defense(const ChildEval& a, const ChildEval& b) noexcept {
    if (a.proven != b.proven) return !a.proven;
    if (a.proven) return a.proof_length > b.proof_length;
    if (a.dn != b.dn) return a.dn < b.dn;
    if (a.exact != b.exact) return a.exact;
    return a.pn > b.pn;
}

// 次に辿る子を選ぶ（無ければ move は none）。証明済みの部分木に入った後の玉方は、証明済みの応手だけを辿る。
ChildEval select_search_child(const std::vector<ChildEval>& children, bool attack,
                              bool in_proven_subtree) {
    ChildEval best;
    for (const ChildEval& child : children) {
        if (!child.visited || child.repeated) continue;
        if (attack ? child.refuted : (in_proven_subtree && !child.proven)) continue;
        if (best.move.is_none() ||
            (attack ? is_better_attack(child, best) : is_better_defense(child, best))) {
            best = child;
        }
    }
    return best;
}

// ルートの子の (pn, dn) を AND/OR 木の規則で集計し、詰み手数または擬似評価値を out へ書く。
void summarize_root(const std::vector<ChildEval>& children, bool attack, const LivePvQuery& query,
                    LivePvSnapshot& out) {
    bool any_visited = false;
    bool any_proven = false;
    bool all_proven = true;
    int shortest = tsume_proof::kNoLength;
    int longest = 0;
    std::uint64_t pn_sum = 0;
    std::uint64_t dn_sum = 0;
    std::uint32_t pn_min = tsume_proof::kInfinite;
    std::uint32_t dn_min = tsume_proof::kInfinite;
    for (const ChildEval& child : children) {
        pn_sum += child.pn;
        dn_sum += child.dn;
        all_proven = all_proven && child.proven;
        if (!child.visited) continue;
        any_visited = true;
        pn_min = std::min(pn_min, child.pn);
        dn_min = std::min(dn_min, child.dn);
        if (!child.proven) continue;
        any_proven = true;
        shortest = std::min(shortest, child.proof_length);
        longest = std::max(longest, child.proof_length);
    }
    if (!any_visited) return;
    if (attack ? any_proven : all_proven) {
        out.has_mate = true;
        out.mate_plies = 1 + (attack ? shortest : longest);
        return;
    }
    out.score_cp = compute_tsume_score_cp(attack ? pn_min : pn_sum, attack ? dn_sum : dn_min,
                                          query.score_calc, query.root_is_and, out.has_score_cp);
}

// 詰み未発見のとき、ルートの評価値と最有力の手順を (pn, dn) から抽出する。
void extract_search_pv(PvCursor& cursor, const LivePvQuery& query,
                       const tsume_proof::UnifiedBoardTable& table, std::uint32_t est_gen,
                       const tsume_proof::StopGroup& stops, LivePvSnapshot& out) {
    constexpr int kMaxLivePvDepth = 2048;
    bool in_proven_subtree = false;
    std::vector<ChildEval> children;
    for (int step = 0; step < kMaxLivePvDepth && !stops.is_stopped(); ++step) {
        const bool attack = cursor.attack();
        const MoveList& moves = cursor.moves();
        children.clear();
        for (const CompactMove move : moves) {
            children.push_back(evaluate_child(cursor, move, table, est_gen));
        }
        if (step == 0) summarize_root(children, attack, query, out);

        ChildEval next = select_search_child(children, attack, in_proven_subtree);
        // 強制の応手は、置換表に無くても（ルート以外では）辿る
        if (!attack && next.move.is_none() && step > 0 && moves.size() == 1 &&
            !children[0].repeated) {
            next.move = moves[0];
        }
        if (next.move.is_none()) break;
        out.pv.push_back(next.move.to_move());
        if (next.proven && next.proof_length == 0) break;
        in_proven_subtree = in_proven_subtree || next.proven;
        cursor.advance(next.move);
    }
}

// 共有 UnifiedBoardTable から探索スレッド非停止・ロックフリーで途中 PV と擬似評価値を抽出する。
LivePvSnapshot extract_live_pv(const LivePvQuery& query, const tsume_proof::UnifiedBoardTable& table,
                               std::uint32_t est_gen, const tsume_proof::StopGroup& stops) {
    LivePvSnapshot out;
    if (!table.is_configured()) return out;

    PvCursor cursor(query);
    const int mate_plies = provisional_mate_plies(query, table);
    if (mate_plies > 0) {
        out.has_mate = true;
        out.mate_plies = mate_plies;
        out.pv = extract_mate_pv(cursor, table, mate_plies, stops);
    } else {
        extract_search_pv(cursor, query, table, est_gen != 0 ? est_gen : table.make_estimate_gen(0),
                          stops, out);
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
            const LivePvQuery query{root_pos_, attacker_, root_is_and_, excluded_copy, bp, score_calc_};
            const tsume_proof::StopGroup stops{{{&stop_, &done_flag_, nullptr}}};
            stats_.live_board_table.with_table(
                [&](const tsume_proof::UnifiedBoardTable& tbl, std::uint32_t gen) {
                    live = extract_live_pv(query, tbl, gen, stops);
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

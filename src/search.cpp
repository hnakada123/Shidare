// 通常探索の入口。Search::Run が 1 回の探索の段取りを受け持つ:
//   1. ワーカーの準備（置換表の世代・キーの salt・共有状態）
//   2. 反復が 1 つも終わらないときに返す手（fallback）の選択
//   3. 短手数の詰みの事前確認
//   4. 反復深化（単一スレッド / 根の手の分担 / Lazy SMP）と、Lazy SMP の投票
// ノード探索は search_worker.cpp、根の探索部品は search_root.cpp にある。

#include "search.h"
#include "search_worker.h"
#include "tsume_dfpn.h"
#include "nnue_features.h"
#include "cpu_time.h"
#include "transposition.h"

#include <algorithm>
#include <cmath>
#include <memory>

namespace shogi {

namespace {

SharedTranspositionTable& shared_tt() {
    static SharedTranspositionTable table;
    return table;
}

// 局面のルール（手数制限・入玉規則）が違う探索の結果を置換表で混ぜない。
std::uint64_t rules_salt(const PositionRules& rules) {
    const std::uint64_t rules_bits =
        (static_cast<std::uint64_t>(rules.max_moves_to_draw) << 8) ^
        (static_cast<std::uint64_t>(rules.entering_king_rule) << 1) ^
        static_cast<std::uint64_t>(rules.generate_all_legal_moves);
    return mix_search_salt(rules_bits + 0x517cc1b727220a95ULL);
}

// 棋力制限時は探索ごとに別のキーを使い、過去の深い探索の結果で制限を迂回しない。
std::uint64_t strength_limit_salt() {
    static std::atomic<std::uint64_t> counter{0};
    constexpr std::uint64_t increment = 0x9e3779b97f4a7c15ULL;
    return mix_search_salt(counter.fetch_add(increment, std::memory_order_relaxed) + 0xd1b54a32d192ed03ULL);
}

bool invalid_search_root(const Position& root) {
    return root.find_king(Color::Black) < 0 || root.find_king(Color::White) < 0 ||
           root.is_in_check(opposite(root.side_to_move()));
}

}  // namespace

void SearchOptions::apply_strength_limit() {
    if (!limit_strength) return;
    strength = std::clamp(strength, kMinStrength, kMaxStrength);
    // 0 は1級として扱う。段級位は未校正の目安で、探索量だけを段階的に制限する。
    const int level = strength <= 0 ? std::min(strength, -1) - kMinStrength
                                   : strength - kMinStrength - 1;
    std::uint64_t budget = std::uint64_t{256} << (level / 2);
    if (level % 2 != 0) budget = budget * 3 / 2;
    max_depth = std::min(max_depth, 1 + level / 3);
    node_limit = node_limit == 0 ? budget : std::min(node_limit, budget);
}

// ---------------------------------------------------------------------------
// Search::Run: 1 回の find_best_move

class Search::Run {
public:
    Run(Search& search, const Position& root, const SearchOptions& requested, std::atomic_bool& stop,
        const std::function<void(const SearchInfo&)>& on_info);
    ~Run();
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;

    SearchResult execute();

private:
    void prepare_workers();
    void choose_fallback();
    bool probe_mate();
    bool probe_endgame_dfpn(int max_plies, int known_no_mate_plies,
                            std::uint64_t node_limit, int time_limit_ms,
                            std::vector<Move>& pv);
    bool find_mate_parallel(std::vector<Move>& pv);
    void iterate(bool split);
    RootPass search_root_split(std::vector<RootMove>& root_moves, int depth, int alpha, int beta);
    void run_lazy_smp();
    void vote_lazy_results();
    bool coordinator_should_stop(bool split);
    std::uint64_t reported_nodes() const;
    SearchWorker& worker(std::size_t index) { return *search_.workers_[index]; }

    Search& search_;
    const Position& root_;
    SearchOptions options_;
    SearchProgress progress_;
    SearchShared shared_;
    SearchWorker& main_;
    std::uint8_t tt_generation_ = 0;
    std::uint64_t tt_key_salt_ = 0;
    std::vector<Move> legal_;
    int multi_pv_ = 1;
    std::size_t worker_count_ = 1;
    bool lazy_smp_ = false;
    Move fallback_;
    int last_hashfull_ = 0;
    SearchResult result_;
};

Search::Run::Run(Search& search, const Position& root, const SearchOptions& requested, std::atomic_bool& stop,
                 const std::function<void(const SearchInfo&)>& on_info)
    : search_(search), root_(root), options_(requested), shared_(stop), main_(*search.main_) {
    options_.apply_strength_limit();
    SharedTranspositionTable& tt = search_.active_tt();
    tt_generation_ = tt.next_generation();
    tt_key_salt_ = SearchWorker::base_key_salt(search_.evaluator_, options_) ^ rules_salt(root.rules());
    if (options_.limit_strength) tt_key_salt_ ^= strength_limit_salt();

    progress_.callback = on_info;
    progress_.root = root;
    progress_.cpu_start = process_cpu_seconds();
    shared_.progress = &progress_;

    SearchWorker::StartParams params;
    params.options = &options_;
    params.evaluator = &search_.evaluator_;
    params.tt = &tt;
    params.shared = &shared_;
    params.start_time = std::chrono::steady_clock::now();
    params.tt_generation = tt_generation_;
    params.tt_key_salt = tt_key_salt_;
    main_.start(params);
}

Search::Run::~Run() {
    // 共有状態と通知先はこの Run と一緒に消える。早期 return・例外でもワーカーから参照を外す。
    main_.finish();
    for (auto& worker : search_.workers_) {
        if (worker) worker->finish();
    }
}

SearchResult Search::Run::execute() {
    result_.terminal = root_.terminal_status();
    if (result_.terminal.is_terminal()) {
        result_.score_cp = terminal_score(result_.terminal, 0);
        result_.elapsed_ms = main_.time().elapsed_ms();
        result_.hashfull_permille = main_.hashfull_permille();
        return result_;
    }

    legal_ = options_.restrict_searchmoves ? root_.generate_legal_moves() : root_.generate_search_legal_moves();
    if (options_.restrict_searchmoves) {
        legal_.erase(std::remove_if(legal_.begin(), legal_.end(), [&](const Move& move) {
            return std::find(options_.searchmoves.begin(), options_.searchmoves.end(), root_.move_to_usi(move)) ==
                   options_.searchmoves.end();
        }), legal_.end());
    }
    if (legal_.empty()) {
        result_.elapsed_ms = main_.time().elapsed_ms();
        if (root_.is_in_check(root_.side_to_move()) && !root_.has_legal_move()) {
            result_.score_cp = -kMateScore;
            SearchInfo info;
            info.score_cp = result_.score_cp;
            info.elapsed_ms = result_.elapsed_ms;
            main_.emit_info(info);
        }
        return result_;
    }
    main_.set_root_static_eval(root_.side_to_move_in_check() ? kTtNoEval : main_.evaluate_position(root_));
    multi_pv_ = std::max(1, std::min(options_.multi_pv, static_cast<int>(legal_.size())));
    const int thread_count = std::max(1, std::min({options_.threads, 128, static_cast<int>(legal_.size())}));
    worker_count_ = static_cast<std::size_t>(thread_count);
    lazy_smp_ = thread_count > 1 && multi_pv_ == 1 && !options_.show_refutations &&
                !options_.limit_strength && options_.aspiration_window_cp >= 10 && options_.max_depth >= 2 &&
                (options_.node_limit == 0 || options_.node_limit > 1024);
    progress_.threads = thread_count;
    progress_.lines.resize(worker_count_);
    progress_.refutations.resize(legal_.size());
    if (worker_count_ > 1) prepare_workers();

    choose_fallback();
    shared_.nodes.store(main_.local_nodes(), std::memory_order_relaxed);
    if (probe_mate()) return result_;
    shared_.nodes.store(main_.local_nodes(), std::memory_order_relaxed);

    last_hashfull_ = main_.hashfull_permille();
    if (lazy_smp_) {
        run_lazy_smp();
    } else {
        iterate(worker_count_ > 1);
    }

    if (!result_.has_best_move) {
        result_.best_move = fallback_;
        result_.has_best_move = true;
        result_.elapsed_ms = main_.time().elapsed_ms();
        result_.nodes = reported_nodes();
    }
    result_.hashfull_permille = last_hashfull_;
    if (options_.show_refutations) {
        SearchInfo info;
        info.has_score = false;
        info.depth = result_.completed_depth;
        info.seldepth = main_.seldepth();
        info.elapsed_ms = main_.time().elapsed_ms();
        info.nodes = reported_nodes();
        info.hashfull_permille = last_hashfull_;
        {
            std::lock_guard<std::mutex> lock(progress_.mutex);
            info.refutations = progress_.refutations;
        }
        main_.emit_info(info);
    }
    return result_;
}

void Search::Run::prepare_workers() {
    auto& team = search_.team_;
    if (!team || team->size() != worker_count_) team = std::make_unique<ParallelTeam>(static_cast<int>(worker_count_));
    search_.ensure_workers(worker_count_);
    SearchWorker::StartParams params;
    params.options = &options_;
    params.evaluator = &search_.evaluator_;
    params.tt = &search_.active_tt();
    params.shared = &shared_;
    params.start_time = main_.time().start_time();
    params.tt_generation = tt_generation_;
    params.tt_key_salt = tt_key_salt_;
    params.count_shared_nodes = true;
    for (std::size_t i = 0; i < worker_count_; ++i) {
        SearchWorker& w = worker(i);
        params.worker_index = i;
        w.start(params);
        // 根の手を分担するときは主ワーカーの履歴表から始める（Lazy SMP では各自の表を育てる）。
        if (!lazy_smp_) w.set_histories(main_.histories());
        w.set_root_static_eval(main_.root_static_eval());
    }
}

void Search::Run::choose_fallback() {
    // 反復が 1 つも終わらない小さな予算でも、生成順ではなく評価した手を返す。
    fallback_ = legal_.front();
    const bool need_full_fallback = options_.limit_strength ||
        (options_.node_limit > 0 && options_.node_limit < 512) ||
        (!options_.infinite && options_.time_limit_ms > 0 && options_.time_limit_ms < 5);
    int fallback_score = -kInfinity;
    if (!need_full_fallback) {
        const Move tt_move = main_.root_tt_move(root_);
        for (const Move& move : legal_) {
            const int score = main_.move_order_score(root_, move, 0, tt_move);
            if (score > fallback_score) {
                fallback_score = score;
                fallback_ = move;
            }
        }
        return;
    }
    for (const Move& move : legal_) {
        if (main_.should_stop()) break;
        main_.count_node();
        Position child = root_;
        child.do_move(move);
        const auto terminal = child.terminal_status();
        int score = terminal.is_terminal() ? -terminal_score(terminal, 1) : -main_.evaluate_position(child);
        if (!terminal.is_terminal() && !options_.limit_strength) {
            if (child.is_in_check(child.side_to_move()) && !child.has_legal_move()) {
                score = kMateScore - 1;
            } else if (main_.mate_in_one(child)) {
                score = -kMateScore + 2;
            }
            if (main_.aborted()) break;
        }
        if (score > fallback_score) {
            fallback_score = score;
            fallback_ = move;
        }
    }
}

bool Search::Run::probe_mate() {
    // 1 手詰めと、予算を絞った 5 手以内の詰みの確認。通常の深い探索では中盤の王手の多い局面で
    // 持ち時間を食わないよう、予算を小さくする。
    const bool deep_search = options_.max_depth > kMateSearchMaxPly;
    const std::uint64_t max_probe_nodes = deep_search ? 1024ULL : 8192ULL;
    const std::uint64_t probe_nodes = options_.node_limit > 0
        ? std::max<std::uint64_t>(1, options_.node_limit / (deep_search ? 16 : 8)) : max_probe_nodes;
    const std::uint64_t start_nodes = main_.current_nodes();
    const std::uint64_t node_limit = start_nodes + std::min<std::uint64_t>(max_probe_nodes, probe_nodes);
    const int time_limit_ms = (!options_.infinite && options_.time_limit_ms > 0)
        ? main_.time().elapsed_ms() + std::max(1, options_.time_limit_ms / (deep_search ? 32 : 8)) : 0;
    main_.set_mate_probe_limits(node_limit, time_limit_ms);
    main_.set_iteration_depth(kMateSearchMaxPly);
    if (worker_count_ > 1) {
        for (std::size_t i = 0; i < worker_count_; ++i) {
            worker(i).set_mate_probe_limits(node_limit, time_limit_ms);
            worker(i).set_iteration_depth(kMateSearchMaxPly);
        }
    }

    std::vector<Move> mating_line;
    const bool allowed = !options_.limit_strength && !options_.restrict_searchmoves;
    const bool run_probe = allowed &&
        (options_.infinite || options_.max_depth >= 3 || options_.time_limit_ms >= 200) &&
        (!deep_search || main_.root_static_eval() == kTtNoEval || main_.root_static_eval() >= -200);
    int probe_depth = kMateSearchMaxPly;
    if (run_probe) {
        if (worker_count_ > 1) {
            find_mate_parallel(mating_line);
        } else {
            main_.find_forced_mate(root_, kMateSearchMaxPly, mating_line);
        }
        // 5手の確認が終わり、王手も予算も残る終盤だけを主ワーカーで延長する。
        // 同じ局所上限を使うため、長手数に届かなくても通常探索の予算を使い切らない。
        if (options_.use_endgame_mate_probe && mating_line.empty() &&
            options_.max_depth >= kEndgameMatePly && multi_pv_ == 1 && !options_.show_refutations &&
            main_.current_nodes() > start_nodes + 1 && main_.root_static_eval() != kTtNoEval &&
            main_.root_static_eval() >= 0 && nnue_features::v3_bucket_of(root_) >= 5 &&
            !main_.aborted() && (time_limit_ms == 0 || main_.time().elapsed_ms() < time_limit_ms) &&
            !main_.should_stop()) {
            probe_depth = kEndgameMatePly;
            main_.set_iteration_depth(probe_depth);
            main_.find_forced_mate(root_, probe_depth, mating_line);
            // 7手でも詰まず予算が残る場合は、小型再利用 df-pn（9→11→13→15手）で長手数詰みを確認する。
            if (mating_line.empty() && !main_.aborted() &&
                options_.max_depth >= kEndgameMatePly + 2 &&
                (time_limit_ms == 0 || main_.time().elapsed_ms() < time_limit_ms) &&
                !main_.should_stop()) {
                const int dfpn_max_plies = std::min(options_.max_depth, 15);
                if (probe_endgame_dfpn(dfpn_max_plies, kEndgameMatePly, node_limit, time_limit_ms,
                                       mating_line)) {
                    probe_depth = std::max(kEndgameMatePly, static_cast<int>(mating_line.size()));
                }
            }
        }
    } else if (allowed) {
        Position work = root_;
        Move mate;
        if (main_.mate_in_one(work, &mate)) mating_line.push_back(mate);
    }

    if (!mating_line.empty()) {
        result_.best_move = mating_line.front();
        result_.has_best_move = true;
        result_.score_cp = kMateScore - static_cast<int>(mating_line.size());
        result_.completed_depth = probe_depth;
        result_.nodes = main_.current_nodes();
        result_.elapsed_ms = main_.time().elapsed_ms();
        result_.hashfull_permille = main_.hashfull_permille();
        SearchInfo info;
        info.depth = probe_depth;
        info.seldepth = probe_depth;
        info.hashfull_permille = result_.hashfull_permille;
        info.score_cp = result_.score_cp;
        info.nodes = result_.nodes;
        info.elapsed_ms = result_.elapsed_ms;
        info.multipv = 1;
        info.show_multipv = multi_pv_ > 1;
        info.pv = main_.format_pv(root_, mating_line);
        result_.pv = info.pv;
        if (options_.show_refutations) info.refutations.push_back(info.pv);
        main_.emit_info(info);
        return true;
    }

    main_.clear_mate_probe();
    if (worker_count_ > 1) {
        for (std::size_t i = 0; i < worker_count_; ++i) worker(i).clear_mate_probe();
    }
    return false;
}

bool Search::Run::probe_endgame_dfpn(int max_plies, int known_no_mate_plies,
                                     std::uint64_t node_limit, int time_limit_ms,
                                     std::vector<Move>& pv) {
    pv.clear();
    const std::uint64_t used_nodes = main_.current_nodes();
    if (used_nodes >= node_limit) return false;
    const std::uint64_t node_budget = node_limit - used_nodes;

    // 対局規則との 100% 整合:
    // 1) トライルールや相手玉の入玉宣言が可能な陣地では df-pn 単独証明を使わない。
    // 2) 棋譜履歴に 3 回出現済みの局面がある場合は千日手回避のため使わない
    //    （2 回以下なら、同一局面に戻らない df-pn 証明木の全経路で 4 回目＝千日手は発生しない）。
    const Color attacker = root_.side_to_move();
    const Color defender = opposite(attacker);
    const EnteringKingRule ek_rule = root_.rules().entering_king_rule;
    if (ek_rule == EnteringKingRule::TryRule) return false;
    if (ek_rule != EnteringKingRule::NoEnteringKing) {
        const int def_king = root_.find_king(defender);
        if (def_king < 0) return false;
        const int def_row = square_row(def_king);
        const bool defender_in_promo_zone = (defender == Color::Black) ? (def_row <= 2) : (def_row >= 6);
        if (defender_in_promo_zone) return false;
    }
    if (root_.has_threefold_in_history()) return false;

    int effective_max = std::min(max_plies, options_.max_depth);
    const int draw_limit = root_.rules().max_moves_to_draw;
    if (draw_limit > 0) {
        const int plies_left = draw_limit - root_.ply_count();
        if (plies_left < kEndgameMatePly) return false;
        effective_max = std::min(effective_max, plies_left);
    }
    if (effective_max < kEndgameMatePly) return false;

    int millis = 0;
    if (time_limit_ms > 0) {
        millis = time_limit_ms - main_.time().elapsed_ms();
        if (millis <= 0) return false;
    }

    if (!search_.endgame_dfpn_) {
        TsumeDfpnSearch::TableLimits limits;
        limits.verdict_slots = 4096;
        limits.initial_slots = 512;
        limits.initial_estimate_buckets = 256;
        limits.initial_path_disproof_slots = 256;
        search_.endgame_dfpn_ = std::make_unique<TsumeDfpnSearch>(limits);
    }
    TsumeDfpnSearch& dfpn = *search_.endgame_dfpn_;
    dfpn.set_node_limit(node_budget);
    const TsumeDfpnSearch::Result res =
        dfpn.solve_bounded_line(root_, attacker, effective_max, millis, *shared_.stop, nullptr,
                                known_no_mate_plies);
    main_.add_local_nodes(res.nodes);
    if (res.status != TsumeDfpnSearch::Status::Mate || !res.exact ||
        res.line.empty() || static_cast<int>(res.line.size()) != res.plies ||
        res.plies > effective_max) {
        return false;
    }

    // 対局規則（千日手・手数制限・入玉・合法性・王手連続・最終詰み）をルートから厳密検証する。
    Position verify = root_;
    for (const Move& move : res.line) {
        if (!move.is_valid() || !verify.is_legal_move(move)) return false;
        const bool attack_turn = verify.side_to_move() == attacker;
        MoveUndo undo;
        verify.make_search_move(move, undo);
        if (verify.terminal_status().is_terminal()) return false;
        if (attack_turn && !verify.is_in_check(verify.side_to_move())) return false;
    }
    if (verify.side_to_move() != defender || !verify.is_in_check(defender) || verify.has_legal_move()) {
        return false;
    }
    pv = res.line;
    return true;
}

bool Search::Run::find_mate_parallel(std::vector<Move>& pv) {
    pv.clear();
    if (main_.should_stop()) return false;
    std::vector<Move> checks;
    root_.generate_checking_moves(checks);
    std::vector<OrderedMove> moves;
    main_.order_mate_checks(root_, checks, 0, moves);
    if (moves.size() < 2) return main_.find_forced_mate(root_, kMateSearchMaxPly, pv);
    main_.count_node();
    std::vector<std::vector<Move>> lines(moves.size());
    // 詰みが見つかった手のうち最も前の手の番号。それより後ろの手の探索は打ち切る。
    std::atomic_size_t cutoff{moves.size()};
    search_.team_->run(moves.size(), [&](std::size_t index, std::size_t worker_index) {
        if (index > cutoff.load(std::memory_order_relaxed)) return;
        SearchWorker& w = worker(worker_index);
        w.begin_root_move(root_, moves[index].move, index);
        w.set_mate_cutoff(&cutoff, index);
        w.clear_aborted();
        Position child = root_;
        child.do_move(moves[index].move);
        if (w.mate_search_defense(child, kMateSearchMaxPly - 1, 1, &lines[index]) && !w.aborted()) {
            lines[index].insert(lines[index].begin(), moves[index].move);
            std::size_t previous = cutoff.load(std::memory_order_relaxed);
            while (index < previous && !cutoff.compare_exchange_weak(previous, index, std::memory_order_relaxed)) {}
        } else {
            lines[index].clear();
        }
        w.publish_line(true);
    });
    for (std::size_t i = 0; i < worker_count_; ++i) {
        SearchWorker& w = worker(i);
        w.flush_nodes();
        w.set_mate_cutoff(nullptr, 0);
        w.clear_aborted();
        main_.add_local_nodes(w.take_local_nodes());
        w.restart_time_checks();
    }
    const std::size_t selected = cutoff.load(std::memory_order_relaxed);
    if (selected == moves.size() || main_.should_stop()) return false;
    pv = std::move(lines[selected]);
    return true;
}

std::uint64_t Search::Run::reported_nodes() const {
    if (worker_count_ > 1) return shared_.nodes.load(std::memory_order_relaxed) + main_.pending_nodes();
    return main_.current_nodes();
}

bool Search::Run::coordinator_should_stop(bool split) {
    if (!split) return main_.should_stop();
    // 根の手を分担するとき、主ワーカー自身は探索しないので共有のノード数と時間だけを見る。
    if (shared_.stop->load(std::memory_order_relaxed)) return true;
    if (options_.node_limit > 0 && reported_nodes() >= options_.node_limit) return true;
    return main_.time().hard_limit_reached();
}

void Search::Run::iterate(bool split) {
    Move previous_best = fallback_;
    int stable_iterations = 0;
    int previous_score = 0;
    int previous_iteration_ms = 0;
    std::vector<std::uint64_t> previous_nodes(legal_.size(), 0);

    for (int depth = 1; depth <= options_.max_depth; ++depth) {
        if (coordinator_should_stop(split)) break;
        if (shared_.lazy_smp && options_.use_replica_tempering) {
            main_.consume_replica_discovery(root_);
        }
        main_.set_iteration_depth(depth);
        if (split) {
            for (std::size_t i = 0; i < worker_count_; ++i) worker(i).set_iteration_depth(depth);
        }

        auto root_moves = main_.order_root_moves(root_, legal_, previous_best, previous_nodes, false);
        AspirationWindow window = main_.aspiration_window(
            depth, multi_pv_ == 1 ? result_.completed_depth : 0, result_.score_cp, 0);
        if (options_.show_refutations) {
            std::lock_guard<std::mutex> lock(progress_.mutex);
            for (std::size_t i = 0; i < root_moves.size(); ++i) {
                progress_.refutations[i] = root_.move_to_usi(root_moves[i].move);
            }
        }

        RootPass pass;
        for (;;) {
            for (auto& root_move : root_moves) {
                root_move.score = -kInfinity;
                root_move.bound = ScoreBound::Upper;
            }
            if (split) {
                pass = search_root_split(root_moves, depth, window.alpha, window.beta);
            } else {
                pass = multi_pv_ == 1 ? main_.search_root_pvs(root_, root_moves, depth, window.alpha, window.beta)
                                      : main_.search_root_multipv(root_, root_moves, depth);
                last_hashfull_ = main_.hashfull_permille();
            }
            if (main_.aborted() || !pass.found || window.contains(pass.best_score)) break;
            // 狭い窓を外れた値は、局面全体の上限・下限として通知する。
            // 完了深さと bestmove は全窓での再探索が完了するまで更新しない。
            SearchInfo info;
            info.depth = depth;
            info.seldepth = main_.seldepth();
            info.score_cp = pass.best_score;
            info.score_bound = pass.best_score <= window.alpha ? ScoreBound::Upper : ScoreBound::Lower;
            info.elapsed_ms = main_.time().elapsed_ms();
            info.nodes = reported_nodes();
            info.hashfull_permille = last_hashfull_;
            info.pv = main_.build_pv(root_, pass.best_move, pv_length(depth, pass.best_score));
            main_.emit_info(info);
            window.widen(pass.best_score);
        }
        if (main_.aborted() || !pass.found) break;

        const Move best_move = pass.best_move;
        const int best_score = pass.best_score;
        stable_iterations = previous_best == best_move ? stable_iterations + 1 : 0;
        const int score_drop = result_.completed_depth > 0 ? previous_score - best_score : 0;
        previous_score = best_score;
        previous_best = best_move;
        record_root_nodes(previous_nodes, legal_, root_moves);
        SearchWorker& winner = split ? worker(root_moves[pass.best_index].worker_index) : main_;
        if (split && !options_.limit_strength) main_.set_histories(winner.histories());
        main_.store_root_result(root_, depth, best_score, best_move);
        const std::string pv = winner.build_pv(root_, best_move, pv_length(depth, best_score));

        result_.best_move = best_move;
        result_.has_best_move = true;
        result_.score_cp = best_score;
        result_.completed_depth = depth;
        if (shared_.lazy_smp && depth <= kMaxDepth) {
            shared_.completed_depths[static_cast<std::size_t>(depth)].fetch_add(1, std::memory_order_relaxed);
            if (options_.use_replica_tempering) {
                shared_.main_best_score.store(best_score, std::memory_order_relaxed);
                shared_.main_completed_depth.store(depth, std::memory_order_relaxed);
                shared_.main_best_move_bits.store(encode_move(best_move), std::memory_order_relaxed);
            }
        }
        result_.nodes = reported_nodes();
        result_.elapsed_ms = main_.time().elapsed_ms();
        result_.hashfull_permille = last_hashfull_;

        SearchInfo info;
        info.depth = depth;
        info.seldepth = main_.seldepth();
        info.hashfull_permille = last_hashfull_;
        info.nodes = result_.nodes;
        info.elapsed_ms = result_.elapsed_ms;
        if (multi_pv_ == 1) {
            result_.pv = pv;
            info.score_cp = best_score;
            info.pv = pv;
            main_.emit_info(info);
        } else {
            std::sort(root_moves.begin(), root_moves.end(), [](const RootMove& lhs, const RootMove& rhs) {
                if (lhs.score != rhs.score) return lhs.score > rhs.score;
                return lhs.order_score > rhs.order_score;
            });
            result_.best_move = root_moves.front().move;
            result_.score_cp = root_moves.front().score;
            for (int pv_index = 0; pv_index < multi_pv_; ++pv_index) {
                RootMove& root_move = root_moves[static_cast<std::size_t>(pv_index)];
                if (split) {
                    root_move.pv = worker(root_move.worker_index).build_pv(
                        root_, root_move.move, pv_length(depth, root_move.score));
                }
                info.score_cp = root_move.score;
                info.multipv = pv_index + 1;
                info.show_multipv = true;
                info.pv = root_move.pv;
                main_.emit_info(info);
            }
            result_.pv = root_moves.front().pv;
        }

        IterationSummary iteration;
        iteration.depth = depth;
        iteration.stable_iterations = stable_iterations;
        iteration.score_drop = score_drop;
        iteration.score_cp = best_score;
        iteration.iteration_ms = result_.elapsed_ms - previous_iteration_ms;
        iteration.mate_found = std::abs(best_score) >= kMateThreshold;
        iteration.single_legal_move = legal_.size() == 1;
        iteration.multi_pv = multi_pv_ != 1;
        if (depth >= 5 && !split && multi_pv_ == 1) {
            std::uint64_t total_nodes = 0;
            for (const auto& root_move : root_moves) total_nodes += root_move.nodes;
            if (total_nodes > 0) {
                iteration.best_move_node_fraction = static_cast<double>(root_moves[pass.best_index].nodes) /
                                                    static_cast<double>(total_nodes);
            }
        }
        main_.time_mut().observe_iteration(iteration);
        if (main_.time().should_stop_after_iteration(iteration)) break;
        previous_iteration_ms = result_.elapsed_ms;
    }

    // 統計力学のヘルムホルツ自由エネルギー（F = U - TS）による接戦ルート手のロバスト最終選択。
    if (options_.use_free_energy_root && multi_pv_ == 1 && !options_.limit_strength &&
        !options_.restrict_searchmoves && result_.has_best_move && result_.completed_depth >= 5 &&
        std::abs(result_.score_cp) < kDecisiveThreshold && legal_.size() >= 2) {
        std::uint64_t total_prev_nodes = 0;
        for (std::uint64_t n : previous_nodes) total_prev_nodes += n;
        struct FeCandidate {
            Move move;
            int score;
            int free_energy;
        };
        std::vector<FeCandidate> cands;
        const int best_entropy = main_.root_move_entropy_bonus(root_, result_.best_move);
        cands.push_back({result_.best_move, result_.score_cp, result_.score_cp + best_entropy});

        const int min_tt_depth = std::max(2, result_.completed_depth - 4);
        SharedTranspositionTable& tt = search_.active_tt();
        for (std::size_t i = 0; i < legal_.size(); ++i) {
            const Move& m = legal_[i];
            if (m == result_.best_move) continue;
            if (total_prev_nodes > 0 && previous_nodes[i] * 10 < total_prev_nodes) continue;
            Position child = root_;
            if (!child.do_move(m) || child.terminal_status().is_terminal()) continue;
            TTEntry entry;
            if (!tt.probe(child.position_key() ^ tt_key_salt_, entry)) continue;
            if (entry.depth < min_tt_depth) continue;
            const int child_score = -entry.score;
            if (std::abs(child_score) >= kDecisiveThreshold) continue;
            // Exact または接戦（30 cp 以内）と確認できた対抗手のみ比較対象にする。
            if (entry.bound == BoundType::Exact && child_score >= result_.score_cp - 30) {
                const int ent = main_.root_move_entropy_bonus(root_, m);
                cands.push_back({m, child_score, child_score + ent});
            }
        }
        if (cands.size() >= 2) {
            const auto best_it = std::max_element(cands.begin(), cands.end(),
                [](const FeCandidate& a, const FeCandidate& b) {
                    if (a.free_energy != b.free_energy) return a.free_energy < b.free_energy;
                    return a.score < b.score;
                });
            if (best_it->move != result_.best_move) {
                result_.best_move = best_it->move;
                result_.score_cp = best_it->score;
                result_.pv = main_.build_pv(root_, result_.best_move,
                                            pv_length(result_.completed_depth, result_.score_cp));
            }
        }
    }
}

RootPass Search::Run::search_root_split(std::vector<RootMove>& root_moves, int depth, int alpha, int beta) {
    // Young brothers wait: 1 手目で alpha を確定させてから残りの手をワーカーに配る。
    // 残りの手は共有の alpha を使った null window で調べる。
    std::atomic_int shared_alpha{alpha};
    std::size_t first_parallel = 0;
    if (multi_pv_ == 1) {
        SearchWorker& first = worker(0);
        RootMove& front = root_moves.front();
        first.begin_root_move(root_, front.move, 0);
        front.score = first.search_root_move(root_, front.move, depth, alpha, beta);
        front.bound = front.score <= alpha ? ScoreBound::Upper
                                           : (front.score >= beta ? ScoreBound::Lower : ScoreBound::Exact);
        front.worker_index = 0;
        first.record_refutation(root_, front.move, depth, 0);
        first.publish_line(true);
        first.flush_nodes();
        shared_alpha.store(std::max(alpha, front.score));
        first_parallel = 1;
    }
    search_.team_->run(root_moves.size() - first_parallel, [&](std::size_t task, std::size_t worker_index) {
        const std::size_t index = task + first_parallel;
        RootMove& root_move = root_moves[index];
        SearchWorker& w = worker(worker_index);
        if (w.aborted()) return;
        const int local_alpha = multi_pv_ == 1 ? shared_alpha.load(std::memory_order_relaxed) : -kInfinity;
        if (multi_pv_ == 1 && local_alpha >= beta) return;
        w.begin_root_move(root_, root_move.move, index);
        int score = w.search_root_move(root_, root_move.move, depth, local_alpha,
                                       multi_pv_ == 1 ? local_alpha + 1 : kInfinity);
        if (multi_pv_ == 1 && !w.aborted() && score > local_alpha && score < beta) {
            score = w.search_root_move(root_, root_move.move, depth, local_alpha, beta);
        }
        root_move.score = score;
        root_move.bound = multi_pv_ > 1 ? ScoreBound::Exact
            : (score <= local_alpha ? ScoreBound::Upper : (score >= beta ? ScoreBound::Lower : ScoreBound::Exact));
        if (!w.aborted() && multi_pv_ == 1) {
            int old = shared_alpha.load(std::memory_order_relaxed);
            while (score > old && !shared_alpha.compare_exchange_weak(old, score, std::memory_order_relaxed)) {}
        }
        w.record_refutation(root_, root_move.move, depth, index);
        w.publish_line(true);
        root_move.worker_index = worker_index;
    });
    for (std::size_t i = 0; i < worker_count_; ++i) worker(i).flush_nodes();
    for (std::size_t i = 0; i < worker_count_; ++i) main_.merge_seldepth(worker(i).seldepth());
    last_hashfull_ = main_.hashfull_permille();
    for (std::size_t i = 0; i < worker_count_; ++i) {
        if (worker(i).aborted()) {
            main_.mark_aborted();
            break;
        }
    }

    RootPass pass;
    if (main_.aborted()) return pass;
    for (std::size_t index = 0; index < root_moves.size(); ++index) {
        const RootMove& root_move = root_moves[index];
        // 共有 alpha での fail-low は上限に過ぎない。同じ値の上限が、別のワーカーで先に
        // 確定した最善の兄弟手を押しのけてはならない。
        if (!pass.found || prefer_root_score(root_move.score, root_move.bound, pass.best_score,
                                             root_moves[pass.best_index].bound)) {
            pass.found = true;
            pass.best_score = root_move.score;
            pass.best_move = root_move.move;
            pass.best_index = index;
        }
    }
    return pass;
}

void Search::Run::run_lazy_smp() {
    shared_.lazy_smp = true;
    shared_.worker_count = worker_count_;
    main_.configure_replica_temp(worker_count_);
    for (std::size_t i = 1; i < worker_count_; ++i) {
        worker(i).set_lazy_helper(true);
        worker(i).configure_replica_temp(worker_count_);
    }
    main_.set_count_shared_nodes(true);
    struct Cleanup {
        Run& run;
        ~Cleanup() {
            run.shared_.helpers_stop.store(true, std::memory_order_release);
            run.main_.set_count_shared_nodes(false);
        }
    } cleanup{*this};

    search_.team_->run_all([&](std::size_t worker_index) {
        if (worker_index == 0) {
            // 主ワーカーが終われば（例外を含む）補助ワーカーも止める。
            struct SignalStop {
                std::atomic_bool& flag;
                ~SignalStop() { flag.store(true, std::memory_order_release); }
            } signal_stop{shared_.helpers_stop};
            iterate(false);
            main_.flush_nodes();
        } else {
            SearchWorker& helper = worker(worker_index);
            helper.run_lazy_helper(root_, legal_, fallback_, options_.max_depth);
            helper.flush_nodes();
        }
    });
    for (std::size_t i = 1; i < worker_count_; ++i) {
        worker(i).flush_nodes();
        main_.merge_seldepth(worker(i).seldepth());
    }
    vote_lazy_results();
    if (result_.has_best_move) result_.nodes = shared_.nodes.load(std::memory_order_relaxed);
}

void Search::Run::vote_lazy_results() {
    // 主ワーカーと補助ワーカーの結果を、完了深さで重み付けした評価値で投票して選ぶ。
    struct Vote {
        Move move;
        int score;
        int depth;
        int temp_band;
    };
    std::vector<Vote> votes;
    votes.reserve(worker_count_);
    if (result_.has_best_move && result_.completed_depth > 0) {
        votes.push_back({result_.best_move, result_.score_cp, result_.completed_depth, 0});
    }
    for (std::size_t i = 1; i < worker_count_; ++i) {
        const auto& completed = worker(i).lazy_result();
        if (completed.depth > 0 && completed.best_move.is_valid()) {
            votes.push_back({completed.best_move, completed.score, completed.depth, completed.temp_band});
        }
    }
    if (votes.size() < 2) return;

    std::size_t chosen_index = 0;
    bool mate_found = false;
    for (std::size_t i = 0; i < votes.size(); ++i) {
        if (votes[i].score >= kMateThreshold && (!mate_found || votes[i].score > votes[chosen_index].score)) {
            mate_found = true;
            chosen_index = i;
        }
    }
    if (!mate_found) {
        const auto clamped = [](int score) { return std::clamp(score, -kDecisiveThreshold, kDecisiveThreshold); };
        int min_score = clamped(votes.front().score);
        for (const auto& vote : votes) min_score = std::min(min_score, clamped(vote.score));
        const int vote_offset = main_.eval().params().smp_vote_offset;
        // 同じ手の票は、その手が最初に現れた位置に集める。
        std::vector<std::int64_t> move_weights(votes.size(), 0);
        std::vector<bool> has_cold(votes.size(), false);
        std::vector<bool> has_hot(votes.size(), false);
        for (std::size_t i = 0; i < votes.size(); ++i) {
            const std::int64_t weight = static_cast<std::int64_t>(clamped(votes[i].score) - min_score + vote_offset) *
                                        static_cast<std::int64_t>(votes[i].depth);
            for (std::size_t j = 0; j < votes.size(); ++j) {
                if (votes[j].move == votes[i].move) {
                    move_weights[j] += weight;
                    if (votes[i].temp_band <= 0) has_cold[j] = true;
                    if (votes[i].temp_band >= 1) has_hot[j] = true;
                    break;
                }
            }
        }
        if (options_.use_replica_tempering) {
            // 低温（深掘り）と高温（障壁緩和）の双方が一致して支持する手＝広い谷にある真の好手へ合意ボーナス。
            for (std::size_t j = 0; j < votes.size(); ++j) {
                if (has_cold[j] && has_hot[j]) {
                    move_weights[j] = (move_weights[j] * 6) / 5;
                }
            }
        }
        std::size_t best_group = 0;
        for (std::size_t i = 1; i < votes.size(); ++i) {
            if (move_weights[i] > move_weights[best_group]) best_group = i;
        }
        // 選ばれた手の票のうち、最も深く（同じなら高い評価値で）読んだものを代表にする。
        chosen_index = best_group;
        for (std::size_t i = 0; i < votes.size(); ++i) {
            if (votes[i].move == votes[best_group].move &&
                (votes[i].depth > votes[chosen_index].depth ||
                 (votes[i].depth == votes[chosen_index].depth && votes[i].score > votes[chosen_index].score))) {
                chosen_index = i;
            }
        }
    }
    const Vote& chosen = votes[chosen_index];
    if (result_.has_best_move && chosen.move == result_.best_move && chosen.depth <= result_.completed_depth) {
        return;
    }
    result_.best_move = chosen.move;
    result_.has_best_move = true;
    result_.score_cp = chosen.score;
    result_.completed_depth = std::max(result_.completed_depth, chosen.depth);
    result_.nodes = shared_.nodes.load(std::memory_order_relaxed);
    result_.elapsed_ms = main_.time().elapsed_ms();
    result_.pv = main_.build_pv(root_, chosen.move, pv_length(result_.completed_depth, chosen.score));
    SearchInfo info;
    info.depth = result_.completed_depth;
    info.seldepth = main_.seldepth();
    info.hashfull_permille = last_hashfull_;
    info.score_cp = result_.score_cp;
    info.nodes = result_.nodes;
    info.elapsed_ms = result_.elapsed_ms;
    info.pv = result_.pv;
    main_.emit_info(info);
}

// ---------------------------------------------------------------------------
// Search

Search::Search() : main_(std::make_unique<SearchWorker>()) {}

Search::Search(Evaluator evaluator) : evaluator_(std::move(evaluator)), main_(std::make_unique<SearchWorker>()) {}

Search::~Search() = default;

std::size_t Search::hash_size_mb() {
    return shared_tt().size_mb();
}

bool Search::set_hash_size_mb(std::size_t hash_size_mb) {
    return shared_tt().resize_mb(hash_size_mb);
}

bool Search::clear_hash() {
    return shared_tt().clear();
}

bool Search::set_private_hash_mb(std::size_t hash_size_mb) {
    if (hash_size_mb == 0) {
        own_tt_.reset();
        return true;
    }
    if (!own_tt_) own_tt_ = std::make_unique<SharedTranspositionTable>();
    return own_tt_->resize_mb(hash_size_mb);
}

SharedTranspositionTable& Search::active_tt() const {
    return own_tt_ ? *own_tt_ : shared_tt();
}

void Search::ensure_workers(std::size_t count) {
    while (workers_.size() < count) workers_.push_back(std::make_unique<SearchWorker>());
}

std::optional<int> Search::mate_distance(int score) {
    if (score >= kMateThreshold && score <= kMateScore) return kMateScore - score;
    if (score <= -kMateThreshold && score >= -kMateScore) return -kMateScore - score;
    return std::nullopt;
}

bool Search::is_decisive_score(int score) {
    return std::abs(score) >= kDecisiveThreshold;
}

void Search::clear_learning() {
    main_->clear_learning();
    for (auto& worker : workers_) {
        if (worker) worker->clear_learning();
    }
}

QsearchResult Search::qsearch_leaf(const Position& root, const SearchOptions& requested,
                                   std::atomic_bool& stop, int max_qply) {
    if (invalid_search_root(root)) {
        QsearchResult invalid;
        invalid.leaf_sfen = root.to_sfen();
        invalid.reason = "invalid_position";
        return invalid;
    }
    SearchOptions options = requested;
    options.threads = 1;
    options.limit_strength = false;
    options.show_currline = false;
    options.show_refutations = false;
    if (!options.node_limit) options.node_limit = 100000;
    SearchShared shared(stop);
    SearchWorker::StartParams params;
    params.options = &options;
    params.evaluator = &evaluator_;
    params.tt = &active_tt();
    params.shared = &shared;
    params.start_time = std::chrono::steady_clock::now();
    params.tt_generation = active_tt().next_generation();
    params.tt_key_salt = SearchWorker::base_key_salt(evaluator_, options);
    main_->start(params);
    struct Finish {
        SearchWorker& worker;
        ~Finish() { worker.finish(); }
    } finish{*main_};
    return main_->trace_quiescence(root, max_qply);
}

EvaluationSamples Search::sample_qsearch_positions(const Position& root, const SearchOptions& requested,
                                                   std::atomic_bool& stop, std::size_t limit,
                                                   std::uint64_t seed) {
    if (invalid_search_root(root)) return {};
    // Reproducible reservoir membership requires the same cold search, not a
    // shortened search satisfied by a previous diagnostic's cached scores.
    if (!clear_hash()) return {};
    clear_learning();
    SearchOptions options = requested;
    options.threads = 1;
    options.limit_strength = false;
    options.show_currline = false;
    options.show_refutations = false;
    if (!options.node_limit) options.node_limit = 3000;
    main_->begin_sampling(root, limit, seed);
    struct EndSampling {
        SearchWorker& worker;
        ~EndSampling() { worker.end_sampling(); }
    } end_sampling{*main_};
    const auto search_result = find_best_move(root, options, stop, [](const SearchInfo&) {});
    EvaluationSamples samples = main_->end_sampling();
    samples.nodes = search_result.nodes;
    return samples;
}

SearchResult Search::find_best_move(const Position& root,
                                    const SearchOptions& options,
                                    std::atomic_bool& stop,
                                    const std::function<void(const SearchInfo&)>& on_info) {
    Run run(*this, root, options, stop, on_info);
    return run.execute();
}

}  // namespace shogi

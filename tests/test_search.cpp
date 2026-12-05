// 探索窓の境界値、再探索、初手制限による置換表への影響を検証する。
#include "search.h"
#include "evaluation.h"
#include "percolation.h"
#include "test_support.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <vector>

using namespace shogi;

namespace {

void test_callback_lifetime(int threads) {
    enum class Exit { Normal, Terminal, NoMoves, Cancelled, Exception };
    for (const auto exit : {Exit::Normal, Exit::Terminal, Exit::NoMoves,
                            Exit::Cancelled, Exit::Exception}) {
        Position root;
        SearchOptions options;
        options.threads = threads;
        options.max_depth = 1;
        if (exit == Exit::Terminal) {
            PositionRules rules;
            rules.max_moves_to_draw = 1;
            root.set_rules(rules);
            CHECK(root.apply_usi_move("7g7f"));
            CHECK(root.terminal_status().is_terminal());
        }
        if (exit == Exit::NoMoves) options.restrict_searchmoves = true;
        std::atomic_bool stop{exit == Exit::Cancelled};
        auto search = std::make_shared<Search>();
        std::weak_ptr<Search> lifetime = search;
        auto captured = std::make_shared<int>(0);
        std::weak_ptr<int> captured_lifetime = captured;
        bool caught = false;
        try {
            search->find_best_move(root, options, stop,
                [search, captured, exit](const SearchInfo&) {
                    ++*captured;
                    if (exit == Exit::Exception) throw std::runtime_error("callback test");
                });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK_EQ(caught, (exit == Exit::Exception));
        if (exit == Exit::Normal || exit == Exit::Exception) CHECK(*captured > 0);
        // 同期呼び出しが戻った時点で通知先を解放し、探索器との循環参照も残さない。
        captured.reset();
        CHECK(captured_lifetime.expired());
        search.reset();
        CHECK(lifetime.expired());
        // 修正前でも、失敗したテスト自身が探索器とスレッドを残さないようにする。
        if (auto retained = lifetime.lock()) {
            options.restrict_searchmoves = true;
            options.searchmoves.clear();
            retained->find_best_move(root, options, stop, [](const SearchInfo&) {});
        }
    }
}

TEST_CASE(search_qsearch_diagnostics) {
    Search search;
    SearchOptions options;
    options.node_limit = 100000;
    std::atomic_bool stop{false};
    for (const auto* sfen : {
            "4k4/9/9/4r4/4P4/9/9/9/4K4 b - 1",
            "4k4/9/3r5/3P5/9/9/9/9/4K4 b - 1",
            "4k4/9/9/9/9/9/9/4r4/4K4 b - 1"}) {
        Position root;
        CHECK(root.set_sfen(sfen));
        const auto result = search.qsearch_leaf(root, options, stop);
        CHECK(result.complete);
        CHECK(!result.terminal && !result.leaf_in_check);
        CHECK(!result.pv.empty());
        Position replay = root;
        for (const auto& move : result.pv) CHECK(replay.apply_usi_move(move));
        CHECK_EQ(replay.to_sfen(), result.leaf_sfen);
        CHECK(Evaluator{}.evaluate(replay) == result.leaf_score_cp);
        CHECK(result.score_cp == (result.pv.size() % 2 ? -1 : 1) * result.leaf_score_cp);
        CHECK(result.nodes > 0 && result.nodes <= options.node_limit);
        CHECK_EQ(search.qsearch_leaf(root, options, stop, 0).reason, "horizon_limit");
    }
    Position root;
    stop = true;
    const auto stopped = search.qsearch_leaf(root, options, stop);
    CHECK(!stopped.complete && stopped.reason == "resource_limit");
    stop = false;
    CHECK(root.set_sfen("4k4/4G4/4R4/9/9/9/9/9/4K4 w - 1"));
    const auto terminal = search.qsearch_leaf(root, options, stop);
    CHECK(terminal.terminal && !terminal.complete && terminal.reason == "terminal");
    CHECK(root.set_sfen("4k4/9/9/9/9/9/9/9/9 b P 1", true));
    CHECK_EQ(search.qsearch_leaf(root, options, stop).reason, "invalid_position");
    CHECK(search.sample_qsearch_positions(root, options, stop).positions.empty());
    root.set_startpos();
    options.node_limit = 3000;
    const auto samples = search.sample_qsearch_positions(root, options, stop, 8, 42);
    CHECK(!samples.positions.empty() && samples.positions.size() <= 8);
    CHECK(samples.nodes <= 3000 && samples.eligible_positions >= samples.positions.size());
    for (const auto& sample : samples.positions) {
        Position replay = root;
        for (const auto& move : sample.moves) CHECK(replay.apply_usi_move(move));
        CHECK_EQ(replay.to_sfen(), sample.sfen);
        CHECK(!replay.is_in_check(replay.side_to_move()));
        CHECK(Evaluator{}.evaluate(replay) == sample.score_cp);
    }
    const auto repeated = search.sample_qsearch_positions(root, options, stop, 8, 42);
    CHECK_EQ(repeated.eligible_positions, samples.eligible_positions);
    CHECK_EQ(repeated.positions.size(), samples.positions.size());
    for (std::size_t i = 0; i < repeated.positions.size(); ++i)
        CHECK_EQ(repeated.positions[i].sfen, samples.positions[i].sfen);
}

TEST_CASE(search_pruning_option_tt_isolation) {
    Position root;
    CHECK(root.apply_usi_move("7g7f"));
    CHECK(root.apply_usi_move("3c3d"));
    std::atomic_bool stop{false};
    SearchOptions ordinary;
    ordinary.max_depth = 3;
    for (int variant = 0; variant < 4; ++variant) {
        CHECK(Search::set_hash_size_mb(1));
        Search warm;
        warm.find_best_move(root, ordinary, stop, [](const SearchInfo&) {});
        SearchOptions changed = ordinary;
        changed.use_reverse_futility = variant != 0 && variant != 3;
        changed.use_null_move = variant != 1 && variant != 3;
        changed.use_qsearch_pruning = variant != 2 && variant != 3;
        Search probe;
        const auto cached = probe.find_best_move(root, changed, stop, [](const SearchInfo&) {});
        CHECK(Search::set_hash_size_mb(1));
        Search clean;
        const auto fresh = clean.find_best_move(root, changed, stop, [](const SearchInfo&) {});
        CHECK_EQ(cached.score_cp, fresh.score_cp);
        CHECK_EQ(cached.pv, fresh.pv);
        CHECK_EQ(cached.nodes, fresh.nodes);
    }
}

}  // namespace

TEST_CASE(search_prefer_root_score) {
    // A late-finishing fail-low sibling can tie the alpha established by an
    // exact winner, but it has not proved that it achieves that score.
    CHECK(!prefer_root_score(200, ScoreBound::Upper, 200, ScoreBound::Exact));
    CHECK(prefer_root_score(200, ScoreBound::Exact, 200, ScoreBound::Upper));
    CHECK(prefer_root_score(300, ScoreBound::Lower, 200, ScoreBound::Exact));
    CHECK(prefer_root_score(-100, ScoreBound::Upper, -200, ScoreBound::Upper));
}

TEST_CASE(search_quiet_mate_beyond_frontier) {
    // The mating gold move is quiet and occurs beyond depth two's frontier.
    // A restricted first move disables the separate root mate precheck.
    for (const int threads : {1, 4}) {
        Position mate;
        CHECK(mate.set_sfen("9/9/9/R8/4K4/9/1k2+S4/9/3+N5 b RG2b3g3s3n4l18p 1"));
        CHECK(mate.apply_usi_move("G*9g"));
        CHECK(mate.apply_usi_move("8g8h"));
        Search search;
        SearchOptions options;
        options.threads = threads;
        options.max_depth = 2;
        options.restrict_searchmoves = true;
        options.searchmoves = {"R*8g"};
        std::atomic_bool stop{false};
        CHECK(Search::set_hash_size_mb(1));
        const auto result = search.find_best_move(mate, options, stop, [](const SearchInfo&) {});
        CHECK_EQ(Search::mate_distance(result.score_cp), 3);
        CHECK_EQ(result.pv, "R*8g 8h9i 9g9h");
        const auto repeated = search.find_best_move(mate, options, stop, [](const SearchInfo&) {});
        CHECK_EQ(Search::mate_distance(repeated.score_cp), 3);
        CHECK_EQ(repeated.pv, "R*8g 8h9i 9g9h");
    }
}

// Gen2A 自己対局の終盤。5手では詰まず、7手なら全応手を読み切れる。
TEST_CASE(search_bounded_endgame_mate_probe) {
    Position root;
    CHECK(root.set_sfen("lR5nl/3g2k2/1+Npppp1p1/8p/1S2P1g2/PSPP1P2P/1P2K2R1/2S2G2L/L3s1b2 b GN5Pbn 131"));
    std::atomic_bool stop{false};
    SearchOptions options;
    options.use_endgame_mate_probe = true;
    options.max_depth = 7;
    options.node_limit = 16384;
    const auto ignore_info = [](const SearchInfo&) {};
    for (int threads : {1, 3}) {
        Search search;
        options.threads = threads;
        const auto result = search.find_best_move(root, options, stop, ignore_info);
        CHECK_EQ(Search::mate_distance(result.score_cp), 7);
        CHECK(result.nodes <= options.node_limit / 16);
        Position replay = root;
        std::istringstream line(result.pv);
        int plies = 0;
        for (std::string move; line >> move; ++plies) CHECK(replay.apply_usi_move(move));
        CHECK_EQ(plies, 7);
        CHECK(replay.side_to_move_in_check() && !replay.has_legal_move());
    }

    Search search;
    options.threads = 1;
    options.restrict_searchmoves = true;
    options.searchmoves = {"5g6g"};
    const auto restricted = search.find_best_move(root, options, stop, ignore_info);
    CHECK_EQ(root.move_to_usi(restricted.best_move), "5g6g");
    options.restrict_searchmoves = false;

    options.node_limit = 8;
    const auto tiny = search.find_best_move(root, options, stop, ignore_info);
    CHECK(tiny.has_best_move && tiny.nodes <= 8);
    CHECK(!Search::mate_distance(tiny.score_cp));
    options.node_limit = 16384;

    PositionRules rules = root.rules();
    // 6手目の応手の直後に手数引き分けになる場合は、末端の1手詰判定に渡さない。
    rules.max_moves_to_draw = root.ply_count() + 6;
    root.set_rules(rules);
    CHECK(!Search::mate_distance(search.find_best_move(root, options, stop, ignore_info).score_cp));
    // 上限に達した局面でも王手がかかっていれば局面ルールは詰みを優先する。
    rules.max_moves_to_draw += 1;
    root.set_rules(rules);
    CHECK_EQ(Search::mate_distance(search.find_best_move(root, options, stop, ignore_info).score_cp), 7);
}

TEST_CASE(search_move_limit_horizon_isolation) {
    // Same board at a different move-limit horizon cannot reuse an exact score.
    {
        Search search;
        SearchOptions options;
        options.max_depth = 2;
        options.use_move_hints = true;
        options.restrict_searchmoves = true;
        options.searchmoves = {"7g7f"};
        std::atomic_bool stop{false};
        Position opening, near_limit;
        CHECK(near_limit.set_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 499"));
        CHECK(Search::set_hash_size_mb(1));
        search.find_best_move(opening, options, stop, [](const SearchInfo&) {});
        const auto cached = search.find_best_move(near_limit, options, stop, [](const SearchInfo&) {});
        CHECK(Search::set_hash_size_mb(1));
        const auto fresh = search.find_best_move(near_limit, options, stop, [](const SearchInfo&) {});
        CHECK(cached.completed_depth == 2 && fresh.completed_depth == 2);
        CHECK(cached.score_cp == 0 && fresh.score_cp == 0);
    }
}

TEST_CASE(search_root_options_and_callbacks) {
    for (const int threads : {1, 4}) {
        test_callback_lifetime(threads);
        Position root;
        root.set_startpos();
        SearchOptions options;
        options.threads = threads;
        options.max_depth = 4;
        options.aspiration_min_depth = 2;
        options.aspiration_window_cp = 1;
        Search search;
        std::atomic_bool stop{false};
        CHECK(Search::set_hash_size_mb(1));
        std::vector<SearchInfo> reports;
        const auto result = search.find_best_move(root, options, stop, [&](const SearchInfo& info) {
            reports.push_back(info);
        });
        CHECK_EQ(result.completed_depth, options.max_depth);
        bool lower = false;
        bool upper = false;
        for (const auto& info : reports) {
            if (info.score_bound == ScoreBound::Exact) continue;
            const auto exact = std::find_if(reports.begin(), reports.end(), [&](const SearchInfo& candidate) {
                return candidate.depth == info.depth && candidate.score_bound == ScoreBound::Exact;
            });
            CHECK(exact != reports.end());
            if (exact == reports.end()) continue;
            if (info.score_bound == ScoreBound::Lower) {
                lower = true;
                CHECK_MSG(info.score_cp <= exact->score_cp,
                          "t=" + std::to_string(threads) + " d=" + std::to_string(info.depth) +
                              " lower=" + std::to_string(info.score_cp) +
                              " exact=" + std::to_string(exact->score_cp));
            } else {
                upper = true;
                CHECK_MSG(info.score_cp >= exact->score_cp,
                          "t=" + std::to_string(threads) + " d=" + std::to_string(info.depth) +
                              " upper=" + std::to_string(info.score_cp) +
                              " exact=" + std::to_string(exact->score_cp));
            }
        }
        CHECK(lower && upper);
        CHECK(Search::set_hash_size_mb(1));
        SearchOptions full_window = options;
        full_window.aspiration_window_cp = 0;
        const auto reference = search.find_best_move(root, full_window, stop, [](const SearchInfo&) {});
        CHECK_MSG(reference.score_cp == result.score_cp,
                  "t=" + std::to_string(threads) + " ref=" + std::to_string(reference.score_cp) +
                      " res=" + std::to_string(result.score_cp));

        // 境界値の通知直後に止めても、未完了の反復を確定結果にしない。
        CHECK(Search::set_hash_size_mb(1));
        int interrupted_depth = 0;
        const auto interrupted = search.find_best_move(root, options, stop, [&](const SearchInfo& info) {
            if (info.score_bound != ScoreBound::Exact) {
                interrupted_depth = info.depth;
                stop.store(true);
            }
        });
        CHECK(interrupted_depth > 0);
        CHECK_EQ(interrupted.completed_depth, interrupted_depth - 1);
        stop.store(false);

        // 制限した初手の評価を、制限なしの局面全体の確定値として再利用しない。
        SearchOptions restricted = full_window;
        restricted.restrict_searchmoves = true;
        restricted.searchmoves = {"9g9f"};
        CHECK(Search::set_hash_size_mb(1));
        const auto selected = search.find_best_move(root, restricted, stop, [](const SearchInfo&) {});
        CHECK(selected.has_best_move && root.move_to_usi(selected.best_move) == "9g9f");
        const auto unrestricted = search.find_best_move(root, full_window, stop, [](const SearchInfo&) {});
        CHECK_EQ(unrestricted.score_cp, reference.score_cp);
        restricted.searchmoves.clear();
        const auto empty = search.find_best_move(root, restricted, stop, [](const SearchInfo&) {});
        CHECK(!empty.has_best_move);
    }

}

TEST_CASE(search_evaluation_revision_isolation) {
    // Evaluation revisions and strength-limit nonces have distinct namespaces.
    // A first limited search after a model change must not read deep normal TT.
    {
        Evaluator evaluator;
        evaluator.set_nnue_model(nullptr);
        Search search(evaluator);
        SearchOptions normal;
        normal.max_depth = 4;
        normal.restrict_searchmoves = true;
        normal.searchmoves = {"7g7f", "2g2f"};
        SearchOptions limited = normal;
        limited.limit_strength = true;
        limited.strength = -9;
        Position position;
        std::atomic_bool stop{false};
        search.find_best_move(position, normal, stop, [](const SearchInfo&) {});
        const auto cached = search.find_best_move(position, limited, stop, [](const SearchInfo&) {});
        CHECK(Search::set_hash_size_mb(1));
        const auto fresh = search.find_best_move(position, limited, stop, [](const SearchInfo&) {});
        CHECK_EQ(cached.score_cp, fresh.score_cp);
        CHECK_EQ(cached.pv, fresh.pv);
        CHECK_EQ(cached.nodes, fresh.nodes);
    }

}

TEST_CASE(search_strength_limit) {
    // 制限を切ったときは棋力値を無視し、明示的な探索上限は制限中も守る。
    SearchOptions limits;
    limits.strength = SearchOptions::kMinStrength;
    limits.max_depth = 4;
    limits.node_limit = 100000;
    limits.apply_strength_limit();
    CHECK(limits.max_depth == 4 && limits.node_limit == 100000);
    limits.limit_strength = true;
    limits.max_depth = 1;
    limits.node_limit = 1;
    limits.apply_strength_limit();
    CHECK(limits.max_depth == 1 && limits.node_limit == 1);

    Position root;
    root.set_startpos();
    Search search;
    std::atomic_bool stop{false};
    SearchOptions strong;
    strong.max_depth = 5;
    strong.use_move_hints = true;
    search.find_best_move(root, strong, stop, [](const SearchInfo&) {});
    SearchOptions weak;
    weak.use_move_hints = true;
    weak.limit_strength = true;
    weak.strength = -9;
    // 強い探索の後でも、同じ弱い探索を繰り返しても、深い置換表を流用しない。
    const auto after_strong = search.find_best_move(root, weak, stop, [](const SearchInfo&) {});
    const auto repeated = search.find_best_move(root, weak, stop, [](const SearchInfo&) {});
    CHECK(Search::set_hash_size_mb(1));
    const auto fresh = search.find_best_move(root, weak, stop, [](const SearchInfo&) {});
    CHECK(fresh.has_best_move);
    for (const auto& result : {after_strong, repeated}) {
        CHECK_EQ(result.score_cp, fresh.score_cp);
        CHECK_EQ(result.pv, fresh.pv);
        CHECK_EQ(result.completed_depth, fresh.completed_depth);
        CHECK_EQ(result.nodes, fresh.nodes);
    }
    // 制限中の共有置換表からも複数手の合法な読み筋を再構成できる。
    CHECK(fresh.completed_depth >= 2);
    CHECK(fresh.pv.find(' ') != std::string::npos);

    for (const int threads : {1, 4}) {
        weak.threads = threads;
        weak.strength = -15;
        weak.multi_pv = 2;
        weak.restrict_searchmoves = true;
        weak.searchmoves = {"7g7f", "2g2f"};
        const auto limited = search.find_best_move(root, weak, stop, [&](const SearchInfo& info) {
            CHECK(info.depth <= 1);
            CHECK(info.nodes <= 256 + static_cast<std::uint64_t>(threads));
        });
        CHECK(limited.has_best_move);
        CHECK_EQ(limited.completed_depth, 1);
        const auto move = root.move_to_usi(limited.best_move);
        CHECK(move == "7g7f" || move == "2g2f");

        // 時間指定があっても、5手詰の事前確認で棋力制限を迂回しない。
        Position mate;
        CHECK(mate.set_sfen("9/9/6R1+R/5k3/9/7+S1/9/9/4K4 b 2b4g3s4n4l18p 1"));
        weak.restrict_searchmoves = false;
        weak.time_limit_ms = 5000;
        weak.show_refutations = true;
        const auto limited_mate = search.find_best_move(mate, weak, stop, [&](const SearchInfo& info) {
            CHECK(info.depth <= 1);
            CHECK(info.nodes <= 256 + static_cast<std::uint64_t>(threads));
        });
        CHECK(limited_mate.has_best_move);
        CHECK(limited_mate.completed_depth <= 1);
    }

}

TEST_CASE(search_qsearch_drop_mate_in_one) {
    // Classic head-gold (Atamakin) drop mate in 1 inside quiescence::mate_in_one():
    // White playing 8i8h allows Black G*5b (defended by Black Pawn on 5c).
    {
        Position drop_mate;
        CHECK(drop_mate.set_sfen("3lkl3/3p1p3/4P4/9/9/9/9/9/1g2K4 w G 1"));
        Search s;
        SearchOptions opts;
        opts.max_depth = 1;
        opts.restrict_searchmoves = true;
        opts.searchmoves = {"8i8h"};
        std::atomic_bool stop_flag{false};
        const auto res = s.find_best_move(drop_mate, opts, stop_flag, [](const SearchInfo&) {});
        CHECK(res.has_best_move && drop_mate.move_to_usi(res.best_move) == "8i8h");
        CHECK_EQ(Search::mate_distance(res.score_cp), -2);
    }
}

TEST_CASE(search_science_options_and_percolation) {
    // 浸透理論: 鉄壁の初期局面より敵駒が肉薄した危険局面の方が有効コンダクタンス・浸透圧ともに大きい。
    Position safe;
    Position danger;
    CHECK(danger.set_sfen("4k4/9/9/9/9/9/4g4/4r4/4K4 b G2S 1"));
    const float g_safe = percolation::compute_effective_conductance(safe, Color::Black);
    const float g_danger = percolation::compute_effective_conductance(danger, Color::Black);
    CHECK(g_danger > g_safe);
    CHECK(percolation::king_percolation_pressure(danger, Color::Black) >
          percolation::king_percolation_pressure(safe, Color::Black));

    // 各科学探索オプションが単一スレッドで決定的に完走し、4T レプリカ交換も合法手を返す。
    Position root;
    CHECK(root.apply_usi_move("7g7f"));
    CHECK(root.apply_usi_move("3c3d"));
    for (int mode = 0; mode < 4; ++mode) {
        Search s1;
        Search s2;
        s1.set_private_hash_mb(2);
        s2.set_private_hash_mb(2);
        SearchOptions opts;
        opts.node_limit = 4000;
        opts.use_precision_correction = (mode == 0);
        opts.use_eligibility_history = (mode == 1);
        opts.use_free_energy_root = (mode == 2);
        opts.use_percolation_pruning = (mode == 3);
        std::atomic_bool stop{false};
        const auto r1 = s1.find_best_move(root, opts, stop, [](const SearchInfo&) {});
        const auto r2 = s2.find_best_move(root, opts, stop, [](const SearchInfo&) {});
        CHECK(r1.has_best_move && r2.has_best_move);
        CHECK_EQ(root.move_to_usi(r1.best_move), root.move_to_usi(r2.best_move));
        CHECK_EQ(r1.score_cp, r2.score_cp);
    }
    {
        Search smp;
        smp.set_private_hash_mb(2);
        SearchOptions opts;
        opts.threads = 4;
        opts.node_limit = 8000;
        opts.use_replica_tempering = true;
        std::atomic_bool stop{false};
        const auto r = smp.find_best_move(root, opts, stop, [](const SearchInfo&) {});
        CHECK(r.has_best_move);
        CHECK(root.is_legal_move(r.best_move));
    }
}

// 終盤の小型 df-pn 延長プローブ（9〜15手詰）と、手数上限・千日手履歴の規則整合を検証する。
TEST_CASE(search_endgame_dfpn_probe_and_rule_safety) {
    // 5手・7手では詰まないが 9 手で詰む実戦終盤局面
    Position root;
    CHECK(root.set_sfen("lg1s1S1gk/4p+N3/1p3pnpg/p1B3p2/1+R7/8L/P1K1PP2L/1P7/L6+b1 b R2S2N7Pgp 147"));
    std::atomic_bool stop{false};
    SearchOptions options;
    options.use_endgame_mate_probe = true;
    options.max_depth = 15;
    options.node_limit = 16384;
    const auto ignore_info = [](const SearchInfo&) {};

    Search search;
    search.set_private_hash_mb(2);
    const auto res = search.find_best_move(root, options, stop, ignore_info);
    CHECK_EQ(Search::mate_distance(res.score_cp), 9);
    CHECK(res.nodes <= options.node_limit / 16);
    {
        Position replay = root;
        std::istringstream line(res.pv);
        int plies = 0;
        for (std::string mv; line >> mv; ++plies) CHECK(replay.apply_usi_move(mv));
        CHECK_EQ(plies, 9);
        CHECK(replay.side_to_move_in_check() && !replay.has_legal_move());
    }

    // 手数制限が 8 手先なら 9 手詰は採用せず、9 手先なら採用する。
    PositionRules rules = root.rules();
    rules.max_moves_to_draw = root.ply_count() + 8;
    root.set_rules(rules);
    const auto limited = search.find_best_move(root, options, stop, ignore_info);
    CHECK(!Search::mate_distance(limited.score_cp));
    rules.max_moves_to_draw = root.ply_count() + 9;
    root.set_rules(rules);
    const auto exact_limit = search.find_best_move(root, options, stop, ignore_info);
    CHECK_EQ(Search::mate_distance(exact_limit.score_cp), 9);

    // 同一局面の履歴回数検出（2 回以下は false、3 回出現で true）。
    Position rep;
    CHECK(!rep.has_threefold_in_history());
    for (int cycle = 0; cycle < 2; ++cycle) {
        CHECK(rep.apply_usi_move("2h3h"));
        CHECK(rep.apply_usi_move("8b7b"));
        CHECK(rep.apply_usi_move("3h2h"));
        CHECK(rep.apply_usi_move("7b8b"));
        if (cycle == 0) CHECK(!rep.has_threefold_in_history());
    }
    CHECK(rep.has_threefold_in_history());
}

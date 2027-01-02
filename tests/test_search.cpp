// 探索窓の境界値、再探索、初手制限による置換表への影響を検証する。
#include "search.h"
#include "search_diagnostics.h"
#include "search_worker.h"
#include "evaluation.h"
#include "movegen.h"
#include "test_support.h"
#include "transposition.h"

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
    Evaluator evaluator;
    SearchOptions options;
    options.node_limit = 100000;
    std::atomic_bool stop{false};
    for (const auto* sfen : {
            "4k4/9/9/4r4/4P4/9/9/9/4K4 b - 1",
            "4k4/9/3r5/3P5/9/9/9/9/4K4 b - 1",
            "4k4/9/9/9/9/9/9/4r4/4K4 b - 1"}) {
        Position root;
        CHECK(root.set_sfen(sfen));
        const auto result = diagnose_qsearch_leaf(evaluator, root, options, stop);
        CHECK(result.complete);
        CHECK(!result.terminal && !result.leaf_in_check);
        CHECK(!result.pv.empty());
        Position replay = root;
        for (const auto& move : result.pv) CHECK(replay.apply_usi_move(move));
        CHECK_EQ(replay.to_sfen(), result.leaf_sfen);
        CHECK(Evaluator{}.evaluate(replay) == result.leaf_score_cp);
        CHECK(result.score_cp == (result.pv.size() % 2 ? -1 : 1) * result.leaf_score_cp);
        CHECK(result.nodes > 0 && result.nodes <= options.node_limit);
        CHECK_EQ(diagnose_qsearch_leaf(evaluator, root, options, stop, 0).reason, "horizon_limit");
    }
    Position root;
    stop = true;
    const auto stopped = diagnose_qsearch_leaf(evaluator, root, options, stop);
    CHECK(!stopped.complete && stopped.reason == "resource_limit");
    stop = false;
    CHECK(root.set_sfen("4k4/4G4/4R4/9/9/9/9/9/4K4 w - 1"));
    const auto terminal = diagnose_qsearch_leaf(evaluator, root, options, stop);
    CHECK(terminal.terminal && !terminal.complete && terminal.reason == "terminal");
    CHECK(root.set_sfen("4k4/9/9/9/9/9/9/9/9 b P 1", true));
    CHECK_EQ(diagnose_qsearch_leaf(evaluator, root, options, stop).reason, "invalid_position");
    CHECK(sample_search_positions(evaluator, root, options, stop).positions.empty());
    root.set_startpos();
    options.node_limit = 3000;
    const auto samples = sample_search_positions(evaluator, root, options, stop, 8, 42);
    CHECK(!samples.positions.empty() && samples.positions.size() <= 8);
    CHECK(samples.nodes <= 3000 && samples.eligible_positions >= samples.positions.size());
    for (const auto& sample : samples.positions) {
        Position replay = root;
        for (const auto& move : sample.moves) CHECK(replay.apply_usi_move(move));
        CHECK_EQ(replay.to_sfen(), sample.sfen);
        CHECK(!replay.is_in_check(replay.side_to_move()));
        CHECK(Evaluator{}.evaluate(replay) == sample.score_cp);
    }
    const auto repeated = sample_search_positions(evaluator, root, options, stop, 8, 42);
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
        Search search(1);
        search.find_best_move(root, ordinary, stop, [](const SearchInfo&) {});
        search.clear_learning();
        SearchOptions changed = ordinary;
        changed.use_reverse_futility = variant != 0 && variant != 3;
        changed.use_null_move = variant != 1 && variant != 3;
        changed.use_qsearch_pruning = variant != 2 && variant != 3;
        const auto cached = search.find_best_move(root, changed, stop, [](const SearchInfo&) {});
        Search clean(1);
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
        Search search(1);
        SearchOptions options;
        options.threads = threads;
        options.max_depth = 2;
        options.restrict_searchmoves = true;
        options.searchmoves = {"R*8g"};
        std::atomic_bool stop{false};
        const auto result = search.find_best_move(mate, options, stop, [](const SearchInfo&) {});
        CHECK_EQ(Search::mate_distance(result.score_cp), 3);
        CHECK_EQ(result.pv, "R*8g 8h9i 9g9h");
        const auto repeated = search.find_best_move(mate, options, stop, [](const SearchInfo&) {});
        CHECK_EQ(Search::mate_distance(repeated.score_cp), 3);
        CHECK_EQ(repeated.pv, "R*8g 8h9i 9g9h");
    }
}

TEST_CASE(search_move_limit_horizon_isolation) {
    // Same board at a different move-limit horizon cannot reuse an exact score.
    {
        Search search(1);
        SearchOptions options;
        options.max_depth = 2;
        options.restrict_searchmoves = true;
        options.searchmoves = {"7g7f"};
        std::atomic_bool stop{false};
        Position opening, near_limit;
        CHECK(near_limit.set_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 499"));
        search.find_best_move(opening, options, stop, [](const SearchInfo&) {});
        const auto cached = search.find_best_move(near_limit, options, stop, [](const SearchInfo&) {});
        CHECK(search.clear_hash());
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
        Search search(4);
        std::atomic_bool stop{false};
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
        CHECK(search.clear_hash());
        search.clear_learning();
        SearchOptions full_window = options;
        full_window.aspiration_window_cp = 0;
        const auto reference = search.find_best_move(root, full_window, stop, [](const SearchInfo&) {});
        if (threads == 1) {
            CHECK_MSG(reference.score_cp == result.score_cp,
                      "t=" + std::to_string(threads) + " ref=" + std::to_string(reference.score_cp) +
                          " res=" + std::to_string(result.score_cp));
        } else {
            // 並列ルート分割では LMP・履歴と共有 TT の競合により数 cp の差が生じうる。
            CHECK_MSG(std::abs(reference.score_cp - result.score_cp) <= 20,
                      "t=" + std::to_string(threads) + " ref=" + std::to_string(reference.score_cp) +
                          " res=" + std::to_string(result.score_cp));
        }

        // 境界値の通知直後に止めても、未完了の反復を確定結果にしない。
        CHECK(search.clear_hash());
        search.clear_learning();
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
        CHECK(search.clear_hash());
        search.clear_learning();
        const auto selected = search.find_best_move(root, restricted, stop, [](const SearchInfo&) {});
        CHECK(selected.has_best_move && root.move_to_usi(selected.best_move) == "9g9f");
        const auto unrestricted = search.find_best_move(root, full_window, stop, [](const SearchInfo&) {});
        if (threads == 1) {
            CHECK_EQ(unrestricted.score_cp, reference.score_cp);
        } else {
            CHECK_MSG(std::abs(unrestricted.score_cp - reference.score_cp) <= 20,
                      "t=" + std::to_string(threads) + " ref=" + std::to_string(reference.score_cp) +
                          " unres=" + std::to_string(unrestricted.score_cp));
        }
        restricted.searchmoves.clear();
        const auto empty = search.find_best_move(root, restricted, stop, [](const SearchInfo&) {});
        CHECK(!empty.has_best_move);
    }

    // aspiration_window_cp は std::optional<int> として未指定と明示 30 を区別する。
    SearchOptions opt_default;
    CHECK(!opt_default.aspiration_window_cp.has_value());
    opt_default.aspiration_window_cp = 30;
    CHECK(opt_default.aspiration_window_cp.has_value() && *opt_default.aspiration_window_cp == 30);
}

TEST_CASE(search_interrupted_iteration_result) {
    // 反復の途中で止まったときは、その反復で最善手を上回ると確かめた手だけを採用する。
    // どこで止まっても、最後に通知した読み筋と返す手・評価値が一致していなければならない。
    int adopted = 0;
    Search search(4);
    for (const char* sfen : {"lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
                             "lnsg2snl/1r3k1p1/p1ppppg1p/9/9/2P3R2/P2PPPP1P/1SG1K1S2/LN3G1NL b B3Pbp 25",
                             "ln1gk2nl/1rs3gs1/2pppp1pp/p4bp2/9/PP7/1GPPPPP1P/1B2G1SR1/LNS1K2NL b 2P 23",
                             "ln1g2snl/2s2k3/p1ppppg1p/9/9/6P2/PP1PPP2P/2G1K4/LNS2GSNL b RB2Prb3p 27"}) {
        Position root;
        CHECK(root.set_sfen(sfen));
        for (std::uint64_t nodes = 600; nodes <= 4000; nodes += 170) {
            SearchOptions options;
            options.node_limit = nodes;
            CHECK(search.clear_hash());
            search.clear_learning();
            std::atomic_bool stop{false};
            std::vector<SearchInfo> lines;
            const auto result = search.find_best_move(root, options, stop, [&](const SearchInfo& info) {
                if (info.has_score && !info.pv.empty()) lines.push_back(info);
            });
            CHECK(result.has_best_move && root.is_legal_move(result.best_move));
            CHECK(!lines.empty());
            if (lines.empty()) continue;
            const std::string best = root.move_to_usi(result.best_move);
            CHECK_EQ(result.pv.substr(0, result.pv.find(' ')), best);
            if (lines.back().pv == result.pv) CHECK_EQ(lines.back().score_cp, result.score_cp);
            const auto complete = std::find_if(lines.rbegin(), lines.rend(), [&](const SearchInfo& info) {
                return info.depth == result.completed_depth && info.score_bound == ScoreBound::Exact;
            });
            if (complete == lines.rend() || complete->pv.substr(0, complete->pv.find(' ')) == best) continue;
            // 最後まで読み終えた反復と違う手を返すのは、次の反復で上回った手だけ。
            ++adopted;
            CHECK_EQ(lines.back().depth, result.completed_depth + 1);
            CHECK_EQ(lines.back().pv, result.pv);
        }
    }
    CHECK(adopted > 0);
}

TEST_CASE(search_evaluation_revision_isolation) {
    // Evaluation revisions and strength-limit nonces have distinct namespaces.
    // A first limited search after a model change must not read deep normal TT.
    {
        Evaluator evaluator;
        evaluator.set_nnue_model(nullptr);
        Search search(evaluator, 1);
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
        CHECK(search.clear_hash());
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
    Search search(1);
    std::atomic_bool stop{false};
    SearchOptions strong;
    strong.max_depth = 5;
    search.find_best_move(root, strong, stop, [](const SearchInfo&) {});
    SearchOptions weak;
    weak.limit_strength = true;
    weak.strength = -9;
    // 強い探索の後でも、同じ弱い探索を繰り返しても、深い置換表を流用しない。
    const auto after_strong = search.find_best_move(root, weak, stop, [](const SearchInfo&) {});
    const auto repeated = search.find_best_move(root, weak, stop, [](const SearchInfo&) {});
    CHECK(search.clear_hash());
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

TEST_CASE(search_root_mate_prefers_shortest) {
    // 根の詰み確認は、王手の並び順によらず最短の詰みを選ぶ。5 手で読んで最初に見つけた詰みを
    // 指すと、次の局面でまた別の 5 手詰を選び、いつまでも詰まし終わらないことがある。
    struct Case { const char* sfen; int plies; };
    for (const Case& c : {Case{"lr6l/3g2s2/5gnpp/2kp1p3/9/pPsPP3P/4S1N2/1K3P3/LNG5L w 2BSN5Prg3p 1", 1},
                          Case{"l1k4nl/4g1G2/p1sp1p1pp/6p2/9/9/P1PP1PPPP/6r2/LK1G3+bL w BG4Pr3s3np 1", 3}}) {
        Position root;
        CHECK(root.set_sfen(c.sfen));
        for (const int threads : {1, 4}) {
            Evaluator evaluator;
            evaluator.set_nnue_model(nullptr);
            Search search(evaluator, 1);
            SearchOptions options;
            options.threads = threads;
            options.max_depth = 4;
            std::atomic_bool stop{false};
            const auto result = search.find_best_move(root, options, stop, [](const SearchInfo&) {});
            CHECK_EQ(Search::mate_distance(result.score_cp), c.plies);
            Position play = root;
            std::istringstream line(result.pv);
            int plies = 0;
            for (std::string move; line >> move; ++plies) CHECK(play.apply_usi_move(move));
            CHECK_EQ(plies, c.plies);
            CHECK(play.side_to_move_in_check() && !play.has_legal_move());
        }
    }
}

TEST_CASE(search_qsearch_pruned_evasions_are_not_mate) {
    // 静止探索は、王手への応手のうち駒損になるものを省く。読んだ応手がすべて詰まされても、
    // 省いた応手が残っていれば詰みとは限らないので、詰みの点数を親へ返してはならない。
    struct Case { const char* sfen; const char* move; };
    for (const Case& c : {Case{"l2B3nl/k2G2S2/p1+P5p/3gp4/N3s4/2p6/P1P3P1P/4KS3/L+r4GN+r w 2Pbgsnl7p 1", "B*6e"},
                          Case{"l+R7/3gk1s2/p2s3ln/2pp2p2/1P2pN3/1BP3S2/PS1P5/1K1+n1r3/LN7 b BGL7P2g2p 1", "L*7g"}}) {
        Position root;
        CHECK(root.set_sfen(c.sfen));
        Position child = root;
        CHECK(child.apply_usi_move(c.move));
        Evaluator evaluator;
        evaluator.set_nnue_model(nullptr);
        SearchOptions options;
        options.max_depth = 1;
        std::atomic_bool stop{false};
        TranspositionTable table(1);
        SearchShared shared(stop);
        SearchWorker worker;
        worker.start({&options, &evaluator, &table, &shared});
        std::vector<Move> mate;
        CHECK(!worker.find_forced_mate(child, 5, mate));
        worker.prepare_root(root);
        MoveList legal;
        movegen::generate_moves<GenType::All>(root, legal);
        const auto move = std::find_if(legal.begin(), legal.end(), [&](CompactMove m) {
            return root.move_to_usi(m.to_move()) == c.move;
        });
        CHECK(move != legal.end());
        if (move == legal.end()) continue;
        const int score = worker.search_root_move(root, *move, 1, -5000, -4999);
        CHECK_MSG(score > -kDecisiveThreshold, std::string(c.move) + " score=" + std::to_string(score));
        worker.finish();
    }
}

TEST_CASE(search_plays_on_after_impasse) {
    // 両玉が入玉して点数が決まった局面でも、宣言があるまで終局させない GUI は指し手を求めてくる。
    // 点数による終局を外した規則では、終局とみなさずに読む。
    struct Case { const char* sfen; TerminalOutcome outcome; };
    for (const Case& c : {Case{"l3pK1nS/9/p8/2PB2ppp/1p2np3/P3l1GBP/1P1P1kNS1/9/L5g2 b 2R2SN2P2gl4p 155",
                               TerminalOutcome::Win},
                          Case{"l3+S4/9/5K+P2/p1gp1S2G/9/PP1PS1+B2/1+p1SPP1+p+l/6pk1/LNb+n1r3 w 2GN4Prnl3p 156",
                               TerminalOutcome::Draw},
                          Case{"l1+L6/6G+P1/4K4/p4p3/6p2/1p1P1n1pp/PPpG5/2+n2+B3/Lkg1+R4 w RBG4S2NL4P3p 148",
                               TerminalOutcome::Loss}}) {
        Position root;
        CHECK(root.set_sfen(c.sfen));
        const TerminalStatus status = root.terminal_status();
        CHECK(status.outcome == c.outcome && status.reason == TerminalReason::Impasse);
        PositionRules rules;
        rules.impasse_ends_game = false;
        root.set_rules(rules);
        CHECK(!root.terminal_status().is_terminal());
        for (const int threads : {1, 4}) {
            Evaluator evaluator;
            evaluator.set_nnue_model(nullptr);
            Search search(evaluator, 1);
            SearchOptions options;
            options.threads = threads;
            options.max_depth = 4;
            std::atomic_bool stop{false};
            const auto result = search.find_best_move(root, options, stop, [](const SearchInfo&) {});
            CHECK(!result.terminal.is_terminal());
            CHECK_EQ(result.completed_depth, options.max_depth);
            CHECK(result.has_best_move && root.apply_usi_move(root.move_to_usi(result.best_move)));
            CHECK(root.set_sfen(c.sfen));
        }
    }
}

TEST_CASE(search_position_threefold_in_history) {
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

TEST_CASE(search_dfpn_finds_real_game_mates_and_respects_rules) {
    // 1) 実戦局面（両玉あり・11 手詰）を通常探索の短時間予算でも見逃さず詰み手順を指すこと
    const char* real_mate11 =
        "l2K3+R1/6g1p/4G2p1/pN1+B4L/2P2+r1L1/1p2p4/PP2P1+pk1/8L/7S1 b B2G2S3N4Ps4p 175";
    for (const int threads : {1, 2}) {
        Position root;
        CHECK(root.set_sfen(real_mate11));
        PositionRules rules;
        rules.impasse_ends_game = false;
        root.set_rules(rules);

        Evaluator evaluator;
        evaluator.set_nnue_model(nullptr);
        Search search(evaluator, 16);
        SearchOptions opts;
        opts.threads = threads;
        opts.time_limit_ms = 500;
        std::atomic_bool stop{false};
        const SearchResult res = search.find_best_move(root, opts, stop, [](const SearchInfo&) {});
        CHECK(res.has_best_move);
        CHECK_MSG(res.score_cp >= kMateThreshold,
                  "expected mate score, got " + std::to_string(res.score_cp));
        // 実戦局面には複数の詰み筋（S*2h 11手詰・G*1g 17手詰等）があるため、返却 PV 全体が合法な詰みであることを検証
        Position replay = root;
        std::istringstream iss(res.pv);
        std::string tok;
        int plies = 0;
        while (iss >> tok) {
            CHECK_MSG(replay.apply_usi_move(tok), "illegal pv move: " + tok);
            ++plies;
        }
        CHECK(plies > 0 && (plies % 2) == 1);
        CHECK(replay.is_in_check(replay.side_to_move()) && !replay.has_legal_move());
    }

    // 2) 31 手詰（初手 2f3e 唯一）を並列通常探索（Tier 1/2 df-pn）で検出できること
    {
        const char* mate31 =
            "6+L2/7g1/5G3/3G2kN+b/4L2P+P/6+N+P1/7L1/9/9 b S2rbg3s2nl15p 1";
        Position root;
        CHECK(root.set_sfen(mate31, true));
        PositionRules rules;
        rules.impasse_ends_game = false;
        root.set_rules(rules);

        Evaluator evaluator;
        evaluator.set_nnue_model(nullptr);
        Search search(evaluator, 32);
        SearchOptions opts;
        opts.threads = 2;
        opts.time_limit_ms = 2000;
        std::atomic_bool stop{false};
        const SearchResult res = search.find_best_move(root, opts, stop, [](const SearchInfo&) {});
        CHECK(res.has_best_move);
        CHECK_MSG(res.score_cp >= kMateThreshold,
                  "expected 31-ply mate score, got " + std::to_string(res.score_cp));
        CHECK_EQ(root.move_to_usi(res.best_move), std::string("2f3e"));
    }

    // 3) MaxMovesToDraw で詰み手数より先に手数上限へ達する場合は df-pn が誤って詰み扱いしないこと
    {
        Position root;
        CHECK(root.set_sfen(real_mate11));
        PositionRules rules;
        rules.impasse_ends_game = false;
        rules.max_moves_to_draw = root.ply_count() + 9;  // 残り 9 手では 11 手詰は間に合わない
        root.set_rules(rules);

        Evaluator evaluator;
        evaluator.set_nnue_model(nullptr);
        Search search(evaluator, 16);
        SearchOptions opts;
        opts.threads = 1;
        opts.max_depth = 6;
        std::atomic_bool stop{false};
        const SearchResult res = search.find_best_move(root, opts, stop, [](const SearchInfo&) {});
        CHECK(res.has_best_move);
        CHECK_MSG(res.score_cp < kMateThreshold,
                  "must not report 11-ply mate when max_moves_to_draw only allows 9 plies");
    }
}

// USI 拡張コマンド bench（探索・詰み探索の計測）と perft（指し手生成の検証）。

#include "usi_bench.h"

#include "movegen.h"
#include "parallel.h"
#include "tsume.h"
#include "usi_options.h"
#include "usi_protocol.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

namespace shogi {

using namespace usi;

namespace {

struct BenchCase {
    const char* name;
    const char* position_command;
};

// bench tsume の固定局面。bench/bench_tsume.py も同じ局面を go tsume で計測する
struct TsumeBenchCase {
    const char* name;
    const char* sfen;
    const char* moves;
    bool attack;
    int depth;
};

const std::vector<TsumeBenchCase>& tsume_bench_suite() {
    static const std::vector<TsumeBenchCase> suite = {
        {"mate5-1", "9/9/6R1+R/5k3/9/7+S1/9/9/9 b 2b4g3s4n4l18p 1", "", true, 5},
        {"mate5-2", "9/9/9/R8/9/9/1k2+S4/9/3+N5 b RG2b3g3s3n4l18p 1", "", true, 5},
        {"mate5-3", "9/9/9/9/9/9/7+S1/5G2k/9 b RSr2b3g2s4n4l18p 1", "", true, 5},
        {"mate5-4", "5k3/9/9/3+P1B1N1/9/9/9/9/9 b RSrb4g3s3n4l17p 1", "", true, 5},
        {"mate5-5", "1l7/k8/9/G8/3+R5/9/9/9/9 b R2b3g4s4n3l18p 1", "", true, 5},
        {"defense6", "5k3/9/9/3+P1B1N1/9/9/9/9/9 b RSrb4g3s3n4l17p 1", "S*4b", false, 6},
        {"nomate3", "9/9/9/9/9/2k6/4r4/9/9 b RBSLb4g3s4n3l18p 1", "", true, 3},
        {"nomate5", "9/9/9/9/9/2k6/4r4/9/9 b RBSLb4g3s4n3l18p 1", "", true, 5},
    };
    return suite;
}

struct PerftStats {
    std::uint64_t nodes = 0;
    std::uint64_t captures = 0;
    std::uint64_t promotions = 0;
    std::uint64_t checks = 0;
    std::uint64_t mates = 0;

    PerftStats& operator+=(const PerftStats& other) {
        nodes += other.nodes;
        captures += other.captures;
        promotions += other.promotions;
        checks += other.checks;
        mates += other.mates;
        return *this;
    }
};

PerftStats perft_stats(Position& position, int depth, std::vector<MoveList>& move_lists, int ply) {
    PerftStats stats;
    if (depth <= 0) {
        stats.nodes = 1;
        return stats;
    }

    MoveList& moves = move_lists[static_cast<std::size_t>(ply)];
    movegen::generate_moves<GenType::All>(position, moves);
    if (depth == 1) {
        Position::CheckInfo check_info;
        position.prepare_check_info(check_info);
        stats.nodes = moves.size();
        for (const CompactMove move : moves) {
            if (!move.is_drop() && position.piece_at(move.to()) != 0) ++stats.captures;
            if (move.is_promote()) ++stats.promotions;
            if (position.gives_check(move, check_info)) {
                ++stats.checks;
                StateInfo st;
                position.do_move(move, st);
                if (!position.has_legal_move()) ++stats.mates;
                position.undo_move(move);
            }
        }
        return stats;
    }

    for (const CompactMove move : moves) {
        StateInfo st;
        position.do_move(move, st);
        stats += perft_stats(position, depth - 1, move_lists, ply + 1);
        position.undo_move(move);
    }
    return stats;
}

PerftStats perft_stats_for_root_move(const Position& position, CompactMove move, int depth) {
    Position child = position;
    StateInfo st;
    child.do_move(move, st);
    if (depth == 1) {
        PerftStats stats;
        stats.nodes = 1;
        stats.captures = st.captured != 0 ? 1 : 0;
        stats.promotions = move.is_promote() ? 1 : 0;
        if (child.side_to_move_in_check()) {
            stats.checks = 1;
            if (!child.has_legal_move()) stats.mates = 1;
        }
        return stats;
    }
    std::vector<MoveList> move_lists(static_cast<std::size_t>(depth - 1));
    return perft_stats(child, depth - 1, move_lists, 0);
}

const std::array<BenchCase, 6>& bench_suite() {
    static constexpr std::array<BenchCase, 6> kSuite{{
        {"startpos", "position startpos"},
        {"double-pawn-push",
         "position startpos moves 7g7f 3c3d 2g2f 8c8d 2f2e 8d8e 2e2d"},
        {"rook-pawn-race",
         "position startpos moves 2g2f 8c8d 2f2e 8d8e 2e2d 8e8f 2d2c+ 8f8g+"},
        {"rook-recapture",
         "position startpos moves 7g7f 8c8d 2g2f 3c3d 2f2e 4a3b 2e2d 2c2d 2h2d"},
        {"bishop-exchange",
         "position startpos moves 7g7f 3c3d 8h2b+ 3a2b"},
        {"castle-shape",
         "position startpos moves 7g7f 3c3d 6i7h 4a3b 7i6h 8c8d 5g5f 5c5d 6h7g"},
    }};
    return kSuite;
}

}  // namespace

void BenchRunner::run(const std::vector<std::string>& tokens,
                      const Position& current_position,
                      bool position_valid,
                      const EngineConfig& config,
                      Search& search,
                      MemoryBudgetCoordinator& memory) {
    if (tokens.size() >= 2 && tokens[1] == "tsume") {
        run_tsume(tokens, config.search.threads);
        return;
    }

    if (!memory.prepare_for_normal_search(search)) {
        ProtocolOutput{} << "info string hash resize_failed " << memory.configured_hash_mb() << std::endl;
    }

    int depth = 5;
    bool depth_explicit = false;
    bool current_only = false;
    std::uint64_t node_limit = 0;
    for (std::size_t i = 1; i < tokens.size(); ++i) {
        if (tokens[i] == "depth" && i + 1 < tokens.size()) {
            depth = std::clamp(parse_int(tokens[++i], depth), 1, kMaxDepth);
            depth_explicit = true;
        } else if (tokens[i] == "nodes" && i + 1 < tokens.size()) {
            node_limit = std::max<std::uint64_t>(1, parse_uint64(tokens[++i], 0));
        } else if (tokens[i] == "current") {
            current_only = true;
        } else if (i == 1) {
            depth = std::clamp(parse_int(tokens[i], depth), 1, kMaxDepth);
            depth_explicit = true;
        }
    }
    if (node_limit > 0 && !depth_explicit) {
        depth = kMaxDepth;
    }

    struct BenchWorkItem {
        std::string name;
        Position position;
    };

    std::vector<BenchWorkItem> items;
    if (current_only) {
        if (!position_valid) {
            ProtocolOutput{} << "info string bench invalid_position" << std::endl;
            return;
        }
        items.push_back(BenchWorkItem{"current", current_position});
    } else {
        for (const BenchCase& entry : bench_suite()) {
            Position position;
            position.set_rules(config.rules);
            if (!load_position_from_command(entry.position_command, position)) {
                ProtocolOutput{} << "info string bench setup_failed " << entry.name << std::endl;
                continue;
            }
            items.push_back(BenchWorkItem{entry.name, position});
        }
    }

    if (items.empty()) {
        ProtocolOutput{} << "info string bench no_positions" << std::endl;
        return;
    }

    SearchOptions options = config.base_search_options();
    options.limit_strength = false;
    options.multi_pv = 1;
    options.show_currline = false;
    options.show_refutations = false;
    options.max_depth = depth;
    options.node_limit = node_limit;

    const auto total_start = std::chrono::steady_clock::now();
    std::uint64_t total_nodes = 0;
    int total_hashfull = 0;
    int max_hashfull = 0;

    for (std::size_t i = 0; i < items.size(); ++i) {
        std::atomic_bool stop{false};
        const SearchResult result =
            search.find_best_move(items[i].position, options, stop, [](const SearchInfo&) {});
        total_nodes += result.nodes;
        total_hashfull += result.hashfull_permille;
        max_hashfull = std::max(max_hashfull, result.hashfull_permille);

        std::string bestmove = "resign";
        if (result.terminal.outcome == TerminalOutcome::Win &&
            result.terminal.reason == TerminalReason::DeclarationWin) {
            bestmove = "win";
        } else if (result.has_best_move) {
            bestmove = items[i].position.move_to_usi(result.best_move);
        }

        ProtocolOutput{} << "info string bench " << (i + 1) << "/" << items.size() << " "
                         << items[i].name << " depth " << depth << " nodes " << result.nodes
                         << " time " << result.elapsed_ms << " nps "
                         << compute_nps(result.nodes, result.elapsed_ms) << " hashfull "
                         << result.hashfull_permille << " bestmove " << bestmove
                         << std::endl;
    }

    const auto total_end = std::chrono::steady_clock::now();
    const auto total_ms = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(total_end - total_start).count());
    ProtocolOutput out;
    out << "info string bench total positions " << items.size() << " depth " << depth
        << " nodes " << total_nodes << " time " << total_ms << " nps "
        << compute_nps(total_nodes, total_ms);
    if (node_limit > 0) {
        out << " node_limit " << node_limit;
    }
    out << " hashfull_avg " << (total_hashfull / static_cast<int>(items.size()))
        << " hashfull_max " << max_hashfull << std::endl;
}

void BenchRunner::run_tsume(const std::vector<std::string>& tokens, int threads) {
    int millis = 600000;
    for (std::size_t i = 2; i + 1 < tokens.size(); i += 2) {
        if (tokens[i] == "movetime") {
            millis = std::clamp(parse_int(tokens[i + 1], millis), 1, kMaxOptionMillis);
        }
    }

    const int clamped_threads = std::clamp(threads, 1, kMaxThreads);
    const auto& suite = tsume_bench_suite();
    std::uint64_t total_nodes = 0;
    std::uint64_t total_ms = 0;
    for (std::size_t i = 0; i < suite.size(); ++i) {
        const TsumeBenchCase& entry = suite[i];
        Position position;
        std::string command = std::string("position sfen ") + entry.sfen;
        if (entry.moves[0] != '\0') {
            command += std::string(" moves ") + entry.moves;
        }
        if (!load_position_from_tokens(split_tokens(command), 1, position, {true})) {
            ProtocolOutput{} << "info string bench tsume setup_failed " << entry.name << std::endl;
            continue;
        }
        const Color attacker =
            entry.attack ? position.side_to_move() : opposite(position.side_to_move());
        std::atomic_bool stop{false};
        TsumeSearch solver;
        const auto start = std::chrono::steady_clock::now();
        const TsumeResult result = solver.solve(position, attacker, entry.depth, millis, stop,
                                                clamped_threads);
        const auto end = std::chrono::steady_clock::now();
        const auto elapsed_ms = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());
        total_nodes += result.nodes;
        total_ms += elapsed_ms;
        ProtocolOutput{} << "info string bench tsume " << (i + 1) << "/" << suite.size() << " "
                         << entry.name << " depth " << entry.depth << " status "
                         << tsume_status_text(result.status) << " move "
                         << (result.move.is_valid() ? position.move_to_usi(result.move) : "none")
                         << " plies " << result.plies << " nodes " << result.nodes << " time "
                         << elapsed_ms << " nps " << compute_nps(result.nodes, elapsed_ms) << std::endl;
    }
    ProtocolOutput{} << "info string bench tsume total positions " << suite.size() << " nodes "
                     << total_nodes << " time " << total_ms << " nps "
                     << compute_nps(total_nodes, total_ms) << std::endl;
}

void PerftRunner::run(const std::vector<std::string>& tokens,
                      const Position& position,
                      bool position_valid,
                      int threads) {
    if (!position_valid) {
        ProtocolOutput{} << "info string perft invalid_position" << std::endl;
        return;
    }

    int depth = 1;
    bool divide = false;
    for (std::size_t i = 1; i < tokens.size(); ++i) {
        if (tokens[i] == "depth" && i + 1 < tokens.size()) {
            depth = std::clamp(parse_int(tokens[++i], depth), 0, kMaxDepth);
        } else if (tokens[i] == "divide") {
            divide = true;
        } else if (i == 1) {
            depth = std::clamp(parse_int(tokens[i], depth), 0, kMaxDepth);
        }
    }

    Position snapshot = position;
    const auto start = std::chrono::steady_clock::now();
    PerftStats total;

    const int requested_threads = std::clamp(threads, 1, kMaxThreads);
    if (depth > 0 && (divide || (requested_threads > 1 && depth >= 3))) {
        MoveList moves;
        movegen::generate_moves<GenType::All>(snapshot, moves);
        std::vector<PerftStats> results(moves.size());
        const int count = depth >= 3 ? std::min(requested_threads, static_cast<int>(moves.size())) : 1;
        bool parallel_ran = false;
        if (count > 1) {
            // 常駐スレッドをエンジンに保持せず、必要時だけ生成して終了時に確実に回収する。
            try {
                ParallelTeam team(count);
                team.run(moves.size(), [&](std::size_t index, std::size_t) {
                    results[index] = perft_stats_for_root_move(snapshot, moves[index], depth);
                });
                parallel_ran = true;
            } catch (const std::exception&) {
                parallel_ran = false;
            }
        }
        if (!parallel_ran) {
            for (std::size_t i = 0; i < moves.size(); ++i) {
                results[i] = perft_stats_for_root_move(snapshot, moves[i], depth);
            }
        }
        for (std::size_t i = 0; i < moves.size(); ++i) {
            const PerftStats& child_stats = results[i];
            total += child_stats;
            if (!divide) continue;
            ProtocolOutput{} << snapshot.move_to_usi(moves[i]) << ": " << child_stats.nodes
                             << " captures " << child_stats.captures << " promotions "
                             << child_stats.promotions << " checks " << child_stats.checks
                             << " mates " << child_stats.mates << std::endl;
        }
    } else {
        std::vector<MoveList> move_lists(static_cast<std::size_t>(depth));
        total = perft_stats(snapshot, depth, move_lists, 0);
    }

    const auto end = std::chrono::steady_clock::now();
    const auto elapsed_ms = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());

    ProtocolOutput out;
    out << "info string perft depth " << depth << " nodes " << total.nodes
        << " captures " << total.captures << " promotions " << total.promotions
        << " checks " << total.checks << " mates " << total.mates << " time "
        << elapsed_ms << " nps " << compute_nps(total.nodes, elapsed_ms);
    if (divide) {
        out << " divide";
    }
    out << std::endl;
}

}  // namespace shogi

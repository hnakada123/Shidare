// USI プロトコルの入口。単一トークン化ディスパッチ・永続 OptionRegistry・SearchController により
// 通常探索・詰み探索・定跡・診断・ベンチマークを統合する。

#include "usi_engine.h"

#include "engine_paths.h"
#include "nnue.h"
#include "path_text.h"
#include "tsume.h"
#include "tsume_dfpn.h"
#include "tsume_parallel_dfpn.h"
#include "usi_bench.h"
#include "usi_diagnostics.h"
#include "usi_protocol.h"
#include "version.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace shogi {

using namespace usi;

namespace {

std::string extract_ponder_move(const std::string& pv) {
    const auto tokens = split_tokens(pv);
    return tokens.size() >= 2 ? tokens[1] : std::string{};
}

}  // namespace

UsiEngine::UsiEngine() : memory_(search_.hash_size_mb()) {
    build_options();
}

UsiEngine::~UsiEngine() {
    controller_.stop(false);
}

void UsiEngine::loop() {
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        line = line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
        handle_line(line);
        const auto tokens = split_tokens(line);
        if (!tokens.empty() && tokens[0] == "quit") {
            break;
        }
    }
}

void UsiEngine::handle_line(const std::string& line) {
    const auto tokens = split_tokens(line);
    if (tokens.empty()) return;

    const std::string& cmd = tokens[0];
    if (cmd == "debug") {
        if (tokens.size() == 2 && (tokens[1] == "on" || tokens[1] == "off")) {
            config_.debug = (tokens[1] == "on");
            if (config_.debug) ProtocolOutput{} << "info string debug on" << std::endl;
        }
        return;
    }
    if (config_.debug) {
        ProtocolOutput{} << "info string debug received " << line << std::endl;
    }

    if (cmd == "usi") {
        ProtocolOutput out;
        out << "id name " << kEngineName << " " << kEngineVersion << '\n';
        out << "id author hnakada123\n";
        options_.write_usi_options(out);
        out << "usiok\n";
        // 公開版には利用制限がないため、コピー保護の確認は常に利用可を返す。
        out << "copyprotection checking\ncopyprotection ok\n";
        return;
    }

    if (cmd == "eval") {
        DiagnosticsRunner::handle(tokens, position_, position_valid_, evaluator_, config_,
                                  [this]() { controller_.stop(false); });
        return;
    }

    if (cmd == "isready") {
        handle_isready();
        return;
    }

    if (cmd == "usinewgame") {
        controller_.stop(false);
        search_.clear_learning();
        position_.set_startpos();
        position_.set_rules(config_.rules);
        position_valid_ = true;
        mate_position_valid_ = true;
        return;
    }

    if (cmd == "position") {
        controller_.stop(false);
        position_valid_ = set_position(tokens);
        if (!position_valid_ && !mate_position_valid_) {
            ProtocolOutput{} << "info string invalid position" << std::endl;
        }
        return;
    }

    if (cmd == "bench") {
        controller_.stop(false);
        BenchRunner::run(tokens, position_, config_, search_, memory_);
        return;
    }

    if (cmd == "perft") {
        controller_.stop(false);
        PerftRunner::run(tokens, position_, config_.search.threads);
        return;
    }

    if (cmd == "go") {
        if (tokens.size() >= 2 && tokens[1] == "tsume") {
            start_tsume(tokens);
        } else if (tokens.size() >= 2 && tokens[1] == "mate") {
            start_mate(tokens);
        } else {
            start_search(tokens);
        }
        return;
    }

    if (cmd == "stop") {
        controller_.stop(true);
        return;
    }

    if (cmd == "ponderhit") {
        controller_.ponderhit();
        return;
    }

    if (cmd == "setoption") {
        set_option(line);
        return;
    }

    if (cmd == "gameover" || cmd == "quit") {
        controller_.stop(false);
        return;
    }
}

void UsiEngine::handle_isready() {
    if (!config_.eval_file_configured && !evaluator_.nnue_model()) {
        const auto bundled_eval = default_bundled_eval_path();
        if (!bundled_eval.empty()) {
            std::string error;
            auto model = NnueModel::load(bundled_eval, error);
            if (!error.empty()) {
                ProtocolOutput{} << "info string EvalFile load failed: " << error << std::endl;
            } else {
                // 評価関数と置換表は探索スレッドが参照しているため、初回遅延読込で差し替える場合のみ
                // 実行中の探索を停止して bestmove を返してから差し替える。
                controller_.stop(true);
                evaluator_.set_nnue_model(std::move(model));
                install_evaluator();
                ProtocolOutput{} << "info string evaluation NNUE " << path_to_text(bundled_eval) << std::endl;
            }
        }
        config_.eval_file_configured = true;
    }
    if (!config_.book.loaded && config_.book.own_book && config_.book.file != kNoBook) {
        const auto book_path = resolve_book_path(config_.book.dir, config_.book.file);
        if (book_.load(book_path)) {
            ProtocolOutput{} << "info string book loaded " << path_to_text(book_path) << std::endl;
        } else {
            ProtocolOutput{} << "info string book not found " << path_to_text(book_path) << std::endl;
        }
        config_.book.loaded = true;
    }
    ProtocolOutput{} << "readyok" << std::endl;
}

void UsiEngine::set_option(const std::string& line) {
    const auto parsed = parse_setoption_command(line);
    if (!parsed.has_value()) {
        return;
    }
    options_.apply(
        parsed->name, parsed->value,
        [this](InvalidationPolicy policy) {
            if (policy == InvalidationPolicy::StopSearch || policy == InvalidationPolicy::ClearSearch) {
                controller_.stop(false);
            }
        },
        [this](InvalidationPolicy policy) {
            if (policy == InvalidationPolicy::ClearSearch) {
                search_.clear_hash();
                search_.clear_learning();
            }
        });
}

void UsiEngine::build_options() {
    const auto set_rule = [this](auto&& update) {
        update(config_.rules);
        update_position_rules();
    };
    const TimeSettings time_defaults;

    options_.add(check_option("USI_Ponder", kDefaultUsiPonder,
                              [this](bool v) { config_.search.usi_ponder = v; }));
    options_.add(spin_option("MultiPV", kDefaultMultiPv, 1, kMaxMultiPv,
                             [this](int v) { config_.search.multi_pv = v; }));
    options_.add_alias("USI_MultiPV", "MultiPV", false);
    options_.add(check_option("USI_ShowCurrLine", false,
                              [this](bool v) { config_.search.show_currline = v; }));
    options_.add(check_option("USI_ShowRefutations", false,
                              [this](bool v) { config_.search.show_refutations = v; }));
    options_.add(check_option("USI_LimitStrength", false,
                              [this](bool v) { config_.search.limit_strength = v; }));
    options_.add(check_option("UseStateSpaceTime", true,
                              [this](bool v) { config_.search.use_state_space_time = v; }));
    options_.add(check_option("UseReverseFutility", true,
                              [this](bool v) { config_.search.use_reverse_futility = v; },
                              InvalidationPolicy::ClearSearch));
    options_.add(check_option("UseNullMove", true,
                              [this](bool v) { config_.search.use_null_move = v; },
                              InvalidationPolicy::ClearSearch));
    options_.add(check_option("UseQsearchPruning", true,
                              [this](bool v) { config_.search.use_qsearch_pruning = v; },
                              InvalidationPolicy::ClearSearch));
    options_.add(spin_option("USI_Strength", SearchOptions::kDefaultStrength, SearchOptions::kMinStrength,
                             SearchOptions::kMaxStrength,
                             [this](int v) { config_.search.strength = v; }));
    options_.add(check_option("USI_AnalyseMode", false,
                              [this](bool v) { config_.search.analyse_mode = v; }));

    const std::string bundled_eval_default = default_bundled_eval_option_value();
    options_.add(string_option(
        "EvalFile", bundled_eval_default.empty() ? "<empty>" : bundled_eval_default,
        [this](const std::string& value) {
            config_.eval_file_configured = true;
            std::string error;
            auto model = value.empty() || value == "<empty>"
                             ? nullptr
                             : NnueModel::load(resolve_engine_asset(AssetKind::EvalFile, value), error);
            if (!error.empty()) {
                ProtocolOutput{} << "info string EvalFile load failed: " << error << std::endl;
            } else {
                evaluator_.set_nnue_model(std::move(model));
                install_evaluator();
                ProtocolOutput{} << "info string evaluation "
                                 << (evaluator_.nnue_model() ? "NNUE" : "handcrafted") << std::endl;
            }
        },
        InvalidationPolicy::StopSearch));

    options_.add(string_option(
        "EvalWeights", "<empty>",
        [this](const std::string& value) {
            std::string error;
            if (value.empty() || value == "<empty>") {
                evaluator_.reset_weights();
            } else {
                evaluator_.load_weights(resolve_engine_asset(AssetKind::EvalWeights, value), error);
            }
            if (!error.empty()) {
                ProtocolOutput{} << "info string EvalWeights load failed: " << error << std::endl;
            } else {
                install_evaluator();
                ProtocolOutput{} << "info string EvalWeights loaded" << std::endl;
            }
        },
        InvalidationPolicy::StopSearch));

    options_.add(spin_option("Threads", kDefaultThreads, 1, kMaxThreads,
                             [this](int v) { config_.search.threads = v; }));

    Option hash = spin_option("Hash", static_cast<int>(memory_.configured_hash_mb()),
                              static_cast<int>(kMinHashSizeMb), static_cast<int>(kMaxHashSizeMb),
                              nullptr, InvalidationPolicy::StopSearch);
    hash.dynamic_default = [this]() { return std::to_string(memory_.configured_hash_mb()); };
    hash.apply = [this](const std::string& value) {
        const std::size_t current_mb = memory_.configured_hash_mb();
        const std::size_t requested_mb = std::clamp<std::size_t>(
            parse_uint64(value, current_mb), kMinHashSizeMb, kMaxHashSizeMb);
        if (!memory_.set_hash_mb(requested_mb, search_)) {
            ProtocolOutput{} << "info string hash resize_failed " << requested_mb << std::endl;
        }
    };
    options_.add(hash);
    options_.add_alias("USI_Hash", "Hash", true);

    options_.add(spin_option("MinimumThinkingTime", time_defaults.minimum_thinking_time_ms, 0,
                             kMaxOptionMillis,
                             [this](int v) { config_.time.minimum_thinking_time_ms = v; }));
    options_.add(spin_option("NetworkDelay", time_defaults.network_delay_ms, 0, kMaxOptionMillis,
                             [this](int v) { config_.time.network_delay_ms = v; }));
    options_.add(spin_option("NetworkDelay2", time_defaults.network_delay2_ms, 0, kMaxOptionMillis,
                             [this](int v) { config_.time.network_delay2_ms = v; }));
    options_.add(spin_option("SlowMover", time_defaults.slow_mover, 1, kMaxSlowMover,
                             [this](int v) { config_.time.slow_mover = v; }));
    options_.add(spin_option("ResignValue", kDefaultResignValue, 0, kMaxResignValue,
                             [this](int v) { config_.search.resign_value = v; }));

    Option max_moves = spin_option("MaxMovesToDraw", config_.rules.max_moves_to_draw, 0, kMaxOptionMillis,
                                   [set_rule](int v) {
                                       set_rule([v](PositionRules& r) { r.max_moves_to_draw = v; });
                                   });
    max_moves.dynamic_default = [this]() { return std::to_string(config_.rules.max_moves_to_draw); };
    options_.add(std::move(max_moves));

    options_.add(combo_option(
        "EnteringKingRule", "CSARule24",
        {"NoEnteringKing", "CSARule24", "CSARule24H", "CSARule27", "CSARule27H", "TryRule"},
        [set_rule](const std::string& value) {
            if (const auto rule = parse_entering_king_rule(value); rule.has_value()) {
                set_rule([rule](PositionRules& r) { r.entering_king_rule = *rule; });
            }
        }));

    Option gen_all = check_option("GenerateAllLegalMoves", config_.rules.generate_all_legal_moves,
                                  [set_rule](bool v) {
                                      set_rule([v](PositionRules& r) { r.generate_all_legal_moves = v; });
                                  });
    gen_all.dynamic_default = [this]() {
        return config_.rules.generate_all_legal_moves ? "true" : "false";
    };
    options_.add(std::move(gen_all));

    Option own_book = check_option("USI_OwnBook", kDefaultOwnBook, nullptr);
    own_book.apply = [this](const std::string& value) {
        config_.book.own_book = parse_bool_option(value, config_.book.own_book);
    };
    options_.add(std::move(own_book));

    options_.add(string_option("BookDir", kDefaultBookDir, [this](const std::string& value) {
        if (!value.empty()) {
            config_.book.dir = value;
            config_.book.loaded = false;
            book_.clear();
        }
    }));

    // 任意の定跡ファイル名を指定できるよう BookFile は string 型とする（no_book で無効化）。
    options_.add(string_option("BookFile", kDefaultBookFile, [this](const std::string& value) {
        if (!value.empty()) {
            config_.book.file = value;
            config_.book.loaded = false;
            book_.clear();
        }
    }));

    options_.add(check_option("UseLearnedTsumeOrder", false,
                              [this](bool v) { config_.tsume.use_learned_order = v; }));
    options_.add(combo_option(
        "PostSearchLevel", "MinLength", {"None", "MinLength"},
        [this](const std::string& value) {
            if (value == "None") config_.tsume.post_search_level = TsumePostSearchLevel::None;
            else if (value == "MinLength") config_.tsume.post_search_level = TsumePostSearchLevel::MinLength;
        }));
    options_.add(check_option("RootIsAndNodeIfChecked", true,
                              [this](bool v) { config_.tsume.root_is_and_if_checked = v; }));
    options_.add(spin_option_i64("NodesLimit", 0, 0, kMaxNodesLimit, [this](long long value) {
        config_.search.nodes_limit = static_cast<std::uint64_t>(std::max(0LL, value));
    }));
    options_.add(check_option("TsumeMode", false,
                              [this](bool v) { config_.tsume.tsume_mode = v; },
                              InvalidationPolicy::StopSearch));
}

void UsiEngine::install_evaluator() {
    search_.set_evaluator(evaluator_);
    search_.clear_hash();
    search_.clear_learning();
}

void UsiEngine::update_position_rules() {
    position_.set_rules(config_.rules);
}

bool UsiEngine::book_enabled_for(const SearchOptions& options) const {
    // 解析・棋力制限・先読み・無制限探索では定跡を使わず、毎回探索する。
    return !config_.search.analyse_mode && !options.limit_strength && config_.book.own_book &&
           config_.book.file != kNoBook && book_.is_loaded() && !options.ponder && !options.infinite;
}

bool UsiEngine::set_position(const std::vector<std::string>& tokens) {
    mate_position_valid_ = false;
    if (tokens.size() < 2) {
        return false;
    }

    Position next;
    next.set_rules(config_.rules);
    const bool valid = load_position_from_tokens(tokens, 1, next, {config_.tsume.tsume_mode});
    if (!valid) {
        // 標準 go mate は専用オプションなしで攻方玉のない局面を受け取れる。
        next = Position{};
        next.set_rules(config_.rules);
        if (!load_position_from_tokens(tokens, 1, next, {true})) return false;
    }

    position_ = std::move(next);
    mate_position_valid_ = true;
    return valid;
}

void UsiEngine::start_search(const std::vector<std::string>& tokens) {
    controller_.stop(false);
    if (!memory_.prepare_for_normal_search(search_)) {
        ProtocolOutput{} << "info string hash resize_failed " << memory_.configured_hash_mb() << std::endl;
    }

    const Position snapshot = position_;
    SearchOptions options = config_.parse_go_tokens(tokens, 1, snapshot);
    options.ponder_hit_time = options.ponder ? controller_.ponder_hit_time() : nullptr;

    if (config_.debug) {
        ProtocolOutput{} << "info string debug search time_limit_ms " << options.time_limit_ms
                         << " hard_time_limit_ms " << options.hard_time_limit_ms
                         << " movestogo " << options.moves_to_go << " threads " << options.threads
                         << " restricted " << options.restrict_searchmoves
                         << " analyse_mode " << config_.search.analyse_mode
                         << " limit_strength " << options.limit_strength
                         << " strength " << options.strength << " depth_limit " << options.max_depth
                         << " node_limit " << options.node_limit << std::endl;
    }

    const bool valid = position_valid_ && snapshot.find_king(Color::Black) >= 0 &&
                       snapshot.find_king(Color::White) >= 0;

    if (valid && book_enabled_for(options)) {
        const auto* allowed = options.restrict_searchmoves ? &options.searchmoves : nullptr;
        if (const auto book_move = book_.select(snapshot, allowed)) {
            const BookEntry& entry = book_move->entry;
            ProtocolOutput{} << "info string book hit " << entry.best_move << " score " << entry.score
                             << " depth " << entry.depth << " count " << entry.count << std::endl;
            ProtocolOutput out;
            out << "bestmove " << entry.best_move;
            if (config_.search.usi_ponder && book_move->ponder_playable) {
                out << " ponder " << entry.ponder_move;
            }
            out << std::endl;
            return;
        }
    }

    const int resign_value = config_.search.analyse_mode ? kMaxResignValue : config_.search.resign_value;
    const bool show_ponder = !config_.search.analyse_mode && config_.search.usi_ponder;
    auto shared_result = std::make_shared<SearchResult>();

    SearchWaitPolicy wait;
    wait.wait_infinite = options.infinite;
    wait.wait_ponder = options.ponder;

    controller_.launch(
        options.ponder ? SearchMode::Pondering : SearchMode::NormalSearch, std::move(wait),
        [this, snapshot, options, valid, shared_result](std::atomic_bool& stop, SearchWaitPolicy&) mutable {
            if (valid) {
                *shared_result = search_.find_best_move(snapshot, options, stop, [this](const SearchInfo& info) {
                    print_info(info);
                });
            } else {
                ProtocolOutput{} << "info string invalid position for normal search" << std::endl;
            }
        },
        [this, snapshot, resign_value, show_ponder, shared_result]() {
            report_bestmove(*shared_result, snapshot, resign_value, show_ponder);
        });
}

void UsiEngine::start_mate(const std::vector<std::string>& tokens) {
    controller_.stop(false);
    const bool infinite = tokens.size() == 3 && tokens[2] == "infinite";
    const int millis = tokens.size() == 3 ? parse_int(tokens[2], -1) : -1;
    const bool root_is_and =
        config_.tsume.root_is_and_if_checked && position_.is_in_check(position_.side_to_move());
    const bool target_king_ok = root_is_and
                                    ? (position_.find_king(position_.side_to_move()) >= 0)
                                    : (position_.find_king(opposite(position_.side_to_move())) >= 0);
    if (!mate_position_valid_ || !target_king_ok || (!infinite && millis < 0)) {
        ProtocolOutput{} << "info string invalid go mate or position" << std::endl;
        ProtocolOutput{} << "checkmate timeout" << std::endl;
        return;
    }

    using Clock = std::chrono::steady_clock;
    const auto deadline = infinite ? Clock::time_point::max()
                                   : Clock::now() + std::chrono::milliseconds(millis);
    const Position snapshot = position_;
    const int threads = std::clamp(config_.search.threads, 1, kMaxThreads);
    const int dfpn_threads = tsume_dfpn_thread_count(threads);
    TsumeParallelDfpnSearch* dfpn_pool = memory_.acquire_dfpn_pool(dfpn_threads, search_);

    const TsumePostSearchLevel post_level = config_.tsume.post_search_level;
    const bool root_and_opt = config_.tsume.root_is_and_if_checked;
    const std::uint64_t node_limit = config_.search.nodes_limit;
    const int multi_pv = std::clamp(config_.search.multi_pv, 1, kMaxMultiPv);
    const bool learned = config_.tsume.use_learned_order;

    auto response = std::make_shared<std::string>("timeout");

    controller_.launch(
        SearchMode::MateSearch, SearchWaitPolicy{},
        [this, snapshot, threads, dfpn_pool, deadline, infinite, post_level, root_and_opt,
         root_is_and, node_limit, multi_pv, learned, response](std::atomic_bool& stop,
                                                              SearchWaitPolicy& wait) {
            TsumeSolution solution;
            const int remaining = infinite ? 0 : static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count());
            if (infinite || remaining > 0) {
                TsumeSolveOptions solve_opts;
                solve_opts.post_search_level = post_level;
                solve_opts.root_is_and_if_checked = root_and_opt;
                solve_opts.node_limit = node_limit;
                solve_opts.multi_pv = multi_pv;
                solve_opts.grace_ms = kTsumeSolverGraceMs;
                solve_opts.use_learned_order = learned;
                solve_opts.detail_level = TsumeDetailLevel::FullLine;
                solve_opts.progress_cb = [this, &snapshot, root_is_and](const TsumeProgressInfo& info) {
                    print_mate_info(info, snapshot, root_is_and);
                };
                solution = solve_tsume_ex(snapshot, remaining, stop, threads, solve_opts, dfpn_pool);
            }

            if (solution.status == TsumeSolution::Status::NoMate) {
                *response = "nomate";
            } else if (solution.status == TsumeSolution::Status::Mate) {
                Position work = snapshot;
                std::string pv;
                for (const Move& move : solution.line) {
                    if (!pv.empty()) pv += ' ';
                    pv += work.move_to_usi(move);
                    MoveUndo step_undo;
                    work.make_move(move, step_undo);
                }
                *response = std::move(pv);
            }

            if (solution.exhausted) {
                wait.wait_until_deadline = true;
                wait.deadline = deadline;
                wait.on_before_wait = []() {
                    ProtocolOutput{} << "info string mate search limit reached (iterative deepening "
                                     << TsumeSearch::kMaxPlies << " plies, proof-number search "
                                     << TsumeDfpnSearch::kMaxPlies << " plies or its tables)" << std::endl;
                };
            }
        },
        [response]() {
            if (response->empty()) {
                ProtocolOutput{} << "checkmate" << std::endl;
            } else {
                ProtocolOutput{} << "checkmate " << *response << std::endl;
            }
        });
}

void UsiEngine::start_tsume(const std::vector<std::string>& tokens) {
    controller_.stop(false);
    if (!position_valid_ || tokens.size() < 3 || (tokens[2] != "attack" && tokens[2] != "defense")) {
        ProtocolOutput{} << "tsume invalid" << std::endl;
        return;
    }
    const Position snapshot = position_;
    const Color attacker = tokens[2] == "attack" ? snapshot.side_to_move()
                                                 : opposite(snapshot.side_to_move());
    if (snapshot.find_king(opposite(attacker)) < 0) {
        ProtocolOutput{} << "tsume invalid" << std::endl;
        return;
    }
    int depth = 31;
    int millis = 5000;
    for (std::size_t i = 3; i + 1 < tokens.size(); i += 2) {
        if (tokens[i] == "depth") depth = std::clamp(parse_int(tokens[i + 1], 31), 1, 63);
        if (tokens[i] == "movetime") millis = std::clamp(parse_int(tokens[i + 1], 5000), 1, 600000);
    }
    const int threads = std::clamp(config_.search.threads, 1, kMaxThreads);
    auto shared_result = std::make_shared<TsumeResult>();

    controller_.launch(
        SearchMode::TsumeSearch, SearchWaitPolicy{},
        [snapshot, attacker, depth, millis, threads, shared_result](std::atomic_bool& stop,
                                                                    SearchWaitPolicy&) {
            TsumeSearch solver;
            *shared_result = solver.solve(snapshot, attacker, depth, millis, stop, threads);
        },
        [snapshot, shared_result]() {
            const TsumeResult& result = *shared_result;
            ProtocolOutput{} << "tsume " << tsume_status_text(result.status) << " move "
                             << (result.move.is_valid() ? snapshot.move_to_usi(result.move) : "none")
                             << " plies " << result.plies << " nodes " << result.nodes << std::endl;
        });
}

void UsiEngine::report_bestmove(const SearchResult& result, const Position& snapshot,
                                int resign_value, bool show_ponder) const {
    if (result.terminal.outcome == TerminalOutcome::Win &&
        result.terminal.reason == TerminalReason::DeclarationWin) {
        ProtocolOutput{} << "bestmove win" << std::endl;
        return;
    }
    if (result.terminal.is_terminal()) {
        ProtocolOutput{} << "info string terminal " << terminal_reason_text(result.terminal) << " "
                         << terminal_outcome_text(result.terminal) << std::endl;
        ProtocolOutput{} << "bestmove resign" << std::endl;
        return;
    }
    if (!result.has_best_move || result.score_cp <= -resign_value) {
        ProtocolOutput{} << "bestmove resign" << std::endl;
        return;
    }

    ProtocolOutput out;
    out << "bestmove " << snapshot.move_to_usi(result.best_move);
    if (show_ponder) {
        const std::string ponder = extract_ponder_move(result.pv);
        if (!ponder.empty()) {
            out << " ponder " << ponder;
        }
    }
    out << std::endl;
}

void UsiEngine::print_info(const SearchInfo& info) const {
    if (controller_.should_suppress_info()) return;
    ProtocolOutput out;
    out << "info depth " << info.depth << " seldepth " << info.seldepth;
    if (info.show_multipv) {
        out << " multipv " << info.multipv;
    }
    if (info.has_score) {
        if (const auto mate = Search::mate_distance(info.score_cp)) {
            out << " score mate " << *mate;
        } else {
            out << " score cp " << info.score_cp;
        }
        if (info.score_bound == ScoreBound::Lower) out << " lowerbound";
        if (info.score_bound == ScoreBound::Upper) out << " upperbound";
    }
    out << " nodes " << info.nodes << " time " << info.elapsed_ms
        << " nps " << compute_nps(info.nodes, info.elapsed_ms)
        << " hashfull " << info.hashfull_permille;
    if (info.cpuload_permille >= 0) out << " cpuload " << info.cpuload_permille;
    if (!info.current_move.empty()) out << " currmove " << info.current_move;
    if (info.current_move_number > 0) out << " currmovenumber " << info.current_move_number;
    if (!info.pv.empty()) out << " pv " << info.pv;
    out << std::endl;
    for (std::size_t i = 0; i < info.current_lines.size(); ++i) {
        out << "info currline " << (i + 1);
        if (!info.current_lines[i].empty()) out << " " << info.current_lines[i];
        out << '\n';
    }
    for (const auto& line : info.refutations) {
        if (!line.empty()) out << "info refutation " << line << '\n';
    }
}

void UsiEngine::print_mate_info(const TsumeProgressInfo& info, const Position& snapshot,
                                bool root_is_and) const {
    if (controller_.should_suppress_info()) return;
    ProtocolOutput out;
    out << "info depth " << info.depth << " seldepth " << info.seldepth;
    if (info.show_multipv) {
        out << " multipv " << info.multipv;
    }
    if (info.has_mate) {
        if (root_is_and) {
            if (info.mate_plies == 0) out << " score mate -0";
            else out << " score mate -" << info.mate_plies;
        } else {
            out << " score mate " << info.mate_plies;
        }
        // KomoringHeights / 対応 GUI 互換のため、最短未確定の N 手詰み通知には upperbound を付与する。
        if (info.upperbound) out << " upperbound";
    }
    out << " nodes " << info.nodes << " time " << info.elapsed_ms
        << " nps " << compute_nps(info.nodes, info.elapsed_ms)
        << " hashfull " << info.hashfull_permille;
    if (info.currmove.is_valid()) {
        out << " currmove " << snapshot.move_to_usi(info.currmove);
    }
    if (!info.pv.empty()) {
        Position work = snapshot;
        out << " pv";
        for (const Move& move : info.pv) {
            out << ' ' << work.move_to_usi(move);
            MoveUndo step_undo;
            work.make_move(move, step_undo);
        }
    }
    out << std::endl;
}

}  // namespace shogi

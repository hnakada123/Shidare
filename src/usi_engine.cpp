// USI プロトコルの入口。コマンドを解釈し、探索・詰み探索・定跡・オプションへ振り分ける。
// bench と perft は usi_bench.cpp、eval 系の診断は usi_diagnostics.cpp にある。

#include "usi_engine.h"
#include "engine_paths.h"
#include "evaluation.h"
#include "nnue.h"
#include "path_text.h"
#include "tsume.h"
#include "tsume_dfpn.h"
#include "tsume_parallel_dfpn.h"
#include "tsume_solver.h"
#include "usi_protocol.h"
#include "version.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <vector>

namespace shogi {

using namespace usi;

namespace {

std::string extract_ponder_move(const std::string& pv) {
    std::istringstream iss(pv);
    std::string bestmove;
    std::string ponder;
    if (!(iss >> bestmove) || !(iss >> ponder)) {
        return {};
    }
    return ponder;
}

}  // namespace

UsiEngine::UsiEngine() : hash_size_mb_(Search::hash_size_mb()) {}

UsiEngine::~UsiEngine() {
    stop_search();
}

void UsiEngine::loop() {
    std::string line;
    while (std::getline(std::cin, line)) {
        // CRLF とコマンド前後の空白を許容する。
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        line = line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
        handle_line(line);
        if (line == "quit") {
            break;
        }
    }
}

void UsiEngine::handle_line(const std::string& line) {
    const auto command_tokens = split_tokens(line);
    if (command_tokens.empty()) return;
    if (command_tokens[0] == "debug") {
        if (command_tokens.size() == 2 &&
            (command_tokens[1] == "on" || command_tokens[1] == "off")) {
            debug_.store(command_tokens[1] == "on");
            if (debug_.load()) ProtocolOutput{} << "info string debug on" << std::endl;
        }
        return;
    }
    if (debug_.load()) ProtocolOutput{} << "info string debug received " << line << std::endl;
    if (line == "usi") {
        ProtocolOutput{} << "id name " << kEngineName << " " << kEngineVersion << std::endl;
        ProtocolOutput{} << "id author hnakada123" << std::endl;
        for (const auto& option : options()) {
            if (option.listed) ProtocolOutput{} << option_line(option) << std::endl;
        }
        ProtocolOutput{} << "usiok" << std::endl;
        // 公開版には利用制限がないため、コピー保護の確認は常に利用可を返す。
        ProtocolOutput{} << "copyprotection checking\ncopyprotection ok\n";
        return;
    }
    if (handle_diagnostic_command(line)) return;
    if (line == "isready") {
        if (!eval_file_configured_ && !evaluator_.nnue_model()) {
            const auto bundled_eval = default_bundled_eval_path();
            if (!bundled_eval.empty()) {
                std::string error;
                auto model = NnueModel::load(bundled_eval, error);
                if (!error.empty()) {
                    ProtocolOutput{} << "info string EvalFile load failed: " << error << std::endl;
                } else {
                    // 評価関数と置換表は探索スレッドが参照している。手順に反して探索中に最初の isready が
                    // 届いた場合も、差し替える前に探索を止める（stop と同じく bestmove は返す）。
                    stop_search(true);
                    evaluator_.set_nnue_model(std::move(model));
                    install_evaluator();
                    ProtocolOutput{} << "info string evaluation NNUE " << path_to_text(bundled_eval) << std::endl;
                }
            }
            eval_file_configured_ = true;
        }
        if (!book_loaded_ && usi_own_book_ && book_file_ != kNoBook) {
            const auto book_path = resolve_book_path(book_dir_, book_file_);
            if (book_.load(book_path)) {
                ProtocolOutput{} << "info string book loaded " << path_to_text(book_path) << std::endl;
            } else {
                ProtocolOutput{} << "info string book not found " << path_to_text(book_path) << std::endl;
            }
            book_loaded_ = true;
        }
        ProtocolOutput{} << "readyok" << std::endl;
        return;
    }
    if (line == "usinewgame") {
        stop_search();
        search_.clear_learning();
        std::lock_guard<std::mutex> lock(mutex_);
        position_.set_startpos();
        position_valid_ = true;
        mate_position_valid_ = true;
        return;
    }
    if (line.rfind("position ", 0) == 0) {
        stop_search();
        position_valid_ = set_position(line);
        if (!position_valid_ && !mate_position_valid_) {
            ProtocolOutput{} << "info string invalid position" << std::endl;
        }
        return;
    }
    if (line.rfind("bench", 0) == 0) {
        run_bench(line);
        return;
    }
    if (line.rfind("perft", 0) == 0) {
        run_perft(line);
        return;
    }
    if (line.rfind("go tsume ", 0) == 0) {
        start_tsume(line);
        return;
    }
    if (line == "go mate" || line.rfind("go mate ", 0) == 0) {
        start_mate(line);
        return;
    }
    if (line == "go" || line.rfind("go ", 0) == 0) {
        start_search(line);
        return;
    }
    if (line == "stop") {
        stop_search(true);
        return;
    }
    if (line == "ponderhit") {
        std::lock_guard<std::mutex> lock(search_state_mutex_);
        if (pondering_) {
            ponderhit_ = true;
            if (ponder_hit_time_) ponder_hit_time_->store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count(), std::memory_order_release);
            search_state_cv_.notify_all();
        }
        return;
    }
    if (line.rfind("setoption ", 0) == 0) {
        set_option(line);
        return;
    }
    if (line == "gameover" || line.rfind("gameover ", 0) == 0) {
        stop_search();
        return;
    }
    if (line == "quit") {
        stop_search();
    }
}

void UsiEngine::set_option(const std::string& line) {
    const auto tokens = split_tokens(line);
    if (tokens.size() < 3 || tokens[0] != "setoption" || tokens[1] != "name") {
        return;
    }

    std::string value_token;
    for (std::size_t i = 3; i + 1 < tokens.size(); ++i) {
        if (tokens[i] == "value") {
            value_token = tokens[i + 1];
            for (std::size_t j = i + 2; j < tokens.size(); ++j) value_token += " " + tokens[j];
            break;
        }
    }

    const auto table = options();
    if (const Option* option = find_option(table, tokens[2])) {
        option->apply(value_token);
    }
}

std::vector<Option> UsiEngine::options() {
    // 置換表と履歴を捨てる。評価関数や枝刈りの設定が変わり、以前の探索結果が使えないとき。
    const auto reset_search = [this]() {
        Search::clear_hash();
        search_.clear_learning();
    };
    const auto set_rule = [this](auto&& update) {
        update(position_rules_);
        update_position_rules();
    };
    const TimeSettings time_defaults;

    std::vector<Option> table;
    table.push_back(check_option("USI_Ponder", kDefaultUsiPonder, [this](bool value) { usi_ponder_.store(value); }));
    table.push_back(spin_option("MultiPV", kDefaultMultiPv, 1, kMaxMultiPv,
                                [this](int value) { multi_pv_.store(value); }));
    table.push_back(alias_option("USI_MultiPV", table.back(), false));
    table.push_back(check_option("USI_ShowCurrLine", false, [this](bool value) { show_currline_.store(value); }));
    table.push_back(check_option("USI_ShowRefutations", false,
                                 [this](bool value) { show_refutations_.store(value); }));
    table.push_back(check_option("USI_LimitStrength", false, [this](bool value) { limit_strength_ = value; }));
    table.push_back(check_option("UseMoveHints", false, [this, reset_search](bool value) {
        stop_search();
        use_move_hints_ = value;
        reset_search();
    }));
    table.push_back(check_option("UseEndgameMateProbe", false, [this](bool value) {
        use_endgame_mate_probe_ = value;
    }));
    table.push_back(check_option("UsePrecisionCorrection", false, [this, reset_search](bool value) {
        stop_search();
        use_precision_correction_ = value;
        reset_search();
    }));
    table.push_back(check_option("UseStateSpaceTime", true, [this](bool value) {
        use_state_space_time_ = value;
    }));
    table.push_back(check_option("UseReplicaTempering", false, [this, reset_search](bool value) {
        stop_search();
        use_replica_tempering_ = value;
        reset_search();
    }));
    table.push_back(check_option("UseEligibilityHistory", false, [this, reset_search](bool value) {
        stop_search();
        use_eligibility_history_ = value;
        reset_search();
    }));
    table.push_back(check_option("UseFreeEnergyRoot", false, [this](bool value) {
        use_free_energy_root_ = value;
    }));
    table.push_back(check_option("UseRgPruning", false, [this, reset_search](bool value) {
        stop_search();
        use_rg_pruning_ = value;
        reset_search();
    }));
    table.push_back(check_option("UsePercolationPruning", false, [this, reset_search](bool value) {
        stop_search();
        use_percolation_pruning_ = value;
        reset_search();
    }));
    table.push_back(check_option("UseTempoPruning", false, [this, reset_search](bool value) {
        stop_search();
        use_tempo_pruning_ = value;
        reset_search();
    }));
    table.push_back(check_option("UsePhaseGainSchedule", false, [this, reset_search](bool value) {
        stop_search();
        use_phase_gain_schedule_ = value;
        reset_search();
    }));
    const auto pruning_option = [this, reset_search](const char* name, bool UsiEngine::*flag) {
        return check_option(name, true, [this, reset_search, flag](bool value) {
            stop_search();
            this->*flag = value;
            reset_search();
        });
    };
    table.push_back(pruning_option("UseReverseFutility", &UsiEngine::use_reverse_futility_));
    table.push_back(pruning_option("UseNullMove", &UsiEngine::use_null_move_));
    table.push_back(pruning_option("UseQsearchPruning", &UsiEngine::use_qsearch_pruning_));
    table.push_back(spin_option("USI_Strength", SearchOptions::kDefaultStrength, SearchOptions::kMinStrength,
                                SearchOptions::kMaxStrength, [this](int value) { strength_ = value; }));
    table.push_back(check_option("USI_AnalyseMode", false, [this](bool value) { analyse_mode_ = value; }));
    const std::string bundled_eval_default = default_bundled_eval_option_value();
    table.push_back(string_option(
        "EvalFile", bundled_eval_default.empty() ? "<empty>" : bundled_eval_default,
        [this](const std::string& value) {
            stop_search();
            eval_file_configured_ = true;
            std::string error;
            auto model = value.empty() || value == "<empty>" ? nullptr
                                                             : NnueModel::load(resolve_eval_file_path(value), error);
            if (!error.empty()) {
                ProtocolOutput{} << "info string EvalFile load failed: " << error << std::endl;
            } else {
                evaluator_.set_nnue_model(std::move(model));
                install_evaluator();
                ProtocolOutput{} << "info string evaluation " << (evaluator_.nnue_model() ? "NNUE" : "handcrafted")
                                 << std::endl;
            }
        }));
    table.push_back(string_option("EvalWeights", "<empty>", [this](const std::string& value) {
        stop_search();
        std::string error;
        if (value.empty() || value == "<empty>") evaluator_.reset_weights();
        else evaluator_.load_weights(path_from_text(value), error);
        if (!error.empty()) {
            ProtocolOutput{} << "info string EvalWeights load failed: " << error << std::endl;
        } else {
            install_evaluator();
            ProtocolOutput{} << "info string EvalWeights loaded" << std::endl;
        }
    }));
    table.push_back(spin_option("Threads", kDefaultThreads, 1, kMaxThreads,
                                [this](int value) { threads_.store(value); }));
    // 既定値として現在の容量を示す。巨大な値も 64 ビットで読んでから範囲に収める。
    Option hash = spin_option("Hash", static_cast<int>(hash_size_mb_), static_cast<int>(kMinHashSizeMb),
                              static_cast<int>(kMaxHashSizeMb), nullptr);
    hash.apply = [this](const std::string& value) {
        const std::size_t requested_mb = std::clamp<std::size_t>(
            parse_uint64(value, hash_size_mb_), kMinHashSizeMb, kMaxHashSizeMb);
        stop_search();
        // 先に詰み探索プールを解放してピークメモリ倍増を防いでから通常置換表を再確保する
        mate_dfpn_pool_.reset();
        mate_dfpn_pool_hash_mb_ = 0;
        if (!Search::set_hash_size_mb(requested_mb)) {
            ProtocolOutput{} << "info string hash resize_failed " << requested_mb << std::endl;
        } else {
            hash_size_mb_ = requested_mb;
        }
    };
    table.push_back(hash);
    table.push_back(alias_option("USI_Hash", hash, true));
    table.push_back(spin_option("MinimumThinkingTime", time_defaults.minimum_thinking_time_ms, 0, kMaxOptionMillis,
                                [this](int value) { time_settings_.minimum_thinking_time_ms = value; }));
    table.push_back(spin_option("NetworkDelay", time_defaults.network_delay_ms, 0, kMaxOptionMillis,
                                [this](int value) { time_settings_.network_delay_ms = value; }));
    table.push_back(spin_option("NetworkDelay2", time_defaults.network_delay2_ms, 0, kMaxOptionMillis,
                                [this](int value) { time_settings_.network_delay2_ms = value; }));
    table.push_back(spin_option("SlowMover", time_defaults.slow_mover, 1, kMaxSlowMover,
                                [this](int value) { time_settings_.slow_mover = value; }));
    table.push_back(spin_option("ResignValue", kDefaultResignValue, 0, kMaxResignValue,
                                [this](int value) { resign_value_ = value; }));
    // 対局規則は現在の値を既定値として示し、変更は現局面にも反映する。
    table.push_back(spin_option("MaxMovesToDraw", position_rules_.max_moves_to_draw, 0, kMaxOptionMillis,
                                [set_rule](int value) {
                                    set_rule([value](PositionRules& rules) { rules.max_moves_to_draw = value; });
                                }));
    table.push_back(combo_option(
        "EnteringKingRule", "CSARule24",
        {"NoEnteringKing", "CSARule24", "CSARule24H", "CSARule27", "CSARule27H", "TryRule"},
        [set_rule](const std::string& value) {
            if (const auto rule = parse_entering_king_rule(value); rule.has_value()) {
                set_rule([rule](PositionRules& rules) { rules.entering_king_rule = *rule; });
            }
        }));
    table.push_back(check_option("GenerateAllLegalMoves", position_rules_.generate_all_legal_moves,
                                 [set_rule](bool value) {
                                     set_rule([value](PositionRules& rules) {
                                         rules.generate_all_legal_moves = value;
                                     });
                                 }));
    // 読めない値では現在の設定を保つ。
    Option own_book = check_option("USI_OwnBook", kDefaultOwnBook, nullptr);
    own_book.apply = [this](const std::string& value) { usi_own_book_ = parse_bool_option(value, usi_own_book_); };
    table.push_back(own_book);
    table.push_back(string_option("BookDir", kDefaultBookDir, [this](const std::string& value) {
        if (!value.empty()) {
            book_dir_ = value;
            book_loaded_ = false;
        }
    }));
    table.push_back(combo_option("BookFile", kDefaultBookFile, {kNoBook, kDefaultBookFile},
                                 [this](const std::string& value) {
                                     if (!value.empty()) {
                                         book_file_ = value;
                                         book_loaded_ = false;
                                     }
                                 }));
    table.push_back(check_option("UseLearnedTsumeOrder", false, [this](bool value) {
        use_learned_tsume_order_ = value;
    }));
    table.push_back(combo_option("PostSearchLevel", "MinLength", {"None", "MinLength"},
                                 [this](const std::string& value) {
                                     if (value == "None") {
                                         post_search_level_ = TsumePostSearchLevel::None;
                                     } else if (value == "MinLength") {
                                         post_search_level_ = TsumePostSearchLevel::MinLength;
                                     }
                                 }));
    table.push_back(check_option("RootIsAndNodeIfChecked", true, [this](bool value) {
        root_is_and_if_checked_ = value;
    }));
    table.push_back(spin_option_i64("NodesLimit", 0, 0, kMaxNodesLimit, [this](long long value) {
        nodes_limit_ = static_cast<std::uint64_t>(std::max(0LL, value));
    }));
    table.push_back(check_option("TsumeMode", false, [this](bool value) {
        stop_search();
        tsume_mode_ = value;
    }));
    return table;
}

void UsiEngine::install_evaluator() {
    search_.set_evaluator(evaluator_);
    Search::clear_hash();
    search_.clear_learning();
}

void UsiEngine::update_position_rules() {
    std::lock_guard<std::mutex> lock(mutex_);
    apply_position_rules(position_);
}

void UsiEngine::apply_position_rules(Position& position) const {
    position.set_rules(position_rules_);
}

void UsiEngine::stop_search(bool report_bestmove) {
    {
        std::lock_guard<std::mutex> lock(search_state_mutex_);
        suppress_bestmove_ = !report_bestmove;
        suppress_info_.store(!report_bestmove, std::memory_order_release);
    }
    stop_requested_.store(true);
    search_state_cv_.notify_all();
    if (search_thread_.joinable()) {
        search_thread_.join();
    }
    std::lock_guard<std::mutex> lock(search_state_mutex_);
    pondering_ = false;
    ponderhit_ = false;
    suppress_bestmove_ = false;
    suppress_info_.store(false, std::memory_order_release);
}

void UsiEngine::start_search(const std::string& line) {
    stop_search();
    // 詰み探索向けに大容量プールを保持していた場合は解放し、通常探索の置換表を設定容量へ戻す
    if (mate_dfpn_pool_hash_mb_ > 0) {
        mate_dfpn_pool_.reset();
        mate_dfpn_pool_hash_mb_ = 0;
    }
    if (Search::hash_size_mb() != hash_size_mb_) {
        if (!Search::set_hash_size_mb(hash_size_mb_)) {
            ProtocolOutput{} << "info string hash resize_failed " << hash_size_mb_ << std::endl;
        }
    }
    stop_requested_.store(false);

    Position snapshot;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot = position_;
    }
    SearchOptions options = parse_go_options(line);
    ponder_hit_time_ = options.ponder ? std::make_shared<std::atomic<std::int64_t>>(0) : nullptr;
    options.ponder_hit_time = ponder_hit_time_;
    if (debug_.load()) {
        ProtocolOutput{} << "info string debug search time_limit_ms " << options.time_limit_ms
            << " hard_time_limit_ms " << options.hard_time_limit_ms
            << " movestogo " << options.moves_to_go << " threads " << options.threads
            << " restricted " << options.restrict_searchmoves
            << " analyse_mode " << analyse_mode_ << " limit_strength " << options.limit_strength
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
            if (usi_ponder_.load() && book_move->ponder_playable) {
                out << " ponder " << entry.ponder_move;
            }
            out << std::endl;
            return;
        }
    }

    {
        std::lock_guard<std::mutex> lock(search_state_mutex_);
        pondering_ = options.ponder;
        ponderhit_ = false;
        suppress_bestmove_ = false;
    }
    const int resign_value = analyse_mode_ ? kMaxResignValue : resign_value_;
    const bool show_ponder = !analyse_mode_ && usi_ponder_.load();

    search_thread_ = std::thread([this, snapshot, options, resign_value, show_ponder, valid]() mutable {
        SearchResult result;
        if (valid) {
            result = search_.find_best_move(snapshot, options, stop_requested_, [&](const SearchInfo& info) {
                print_info(info);
            });
        } else {
            ProtocolOutput{} << "info string invalid position for normal search" << std::endl;
        }

        {
            std::unique_lock<std::mutex> lock(search_state_mutex_);
            search_state_cv_.wait(lock, [this, &options]() {
                return stop_requested_.load() || suppress_bestmove_ ||
                       (!options.infinite && (!options.ponder || ponderhit_));
            });
            if (!suppress_bestmove_) report_bestmove(result, snapshot, resign_value, show_ponder);
            pondering_ = false;
            ponderhit_ = false;
        }

        search_state_cv_.notify_all();
    });
}

bool UsiEngine::book_enabled_for(const SearchOptions& options) const {
    // 解析・棋力制限・先読み・無制限探索では定跡を使わず、毎回探索する。
    return !analyse_mode_ && !options.limit_strength && usi_own_book_ && book_file_ != kNoBook &&
           book_.is_loaded() && !options.ponder && !options.infinite;
}

void UsiEngine::start_mate(const std::string& line) {
    stop_search();
    const auto tokens = split_tokens(line);
    const bool infinite = tokens.size() == 3 && tokens[2] == "infinite";
    const int millis = tokens.size() == 3 ? parse_int(tokens[2], -1) : -1;
    const bool root_is_and =
        root_is_and_if_checked_ && position_.is_in_check(position_.side_to_move());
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
    const int threads = std::clamp(threads_.load(), 1, kMaxThreads);
    const int dfpn_threads = tsume_dfpn_thread_count(threads);
    // Hash / USI_Hash が既定（16MB）より大きく設定されている場合は総容量を df-pn ワーカー間で按分する。
    // 通常探索 TT と二重確保しないよう、詰み探索中は通常 TT を既定最小サイズ（16MB）へ退避する。
    constexpr std::size_t kNormalTtParkMb = 16;
    const std::size_t mate_hash_mb = hash_size_mb_ > kNormalTtParkMb ? hash_size_mb_ : 0;
    if (mate_hash_mb > 0 && Search::hash_size_mb() > kNormalTtParkMb) {
        Search::set_hash_size_mb(kNormalTtParkMb);
    }
    if (!mate_dfpn_pool_ || mate_dfpn_pool_->thread_count() != dfpn_threads ||
        mate_dfpn_pool_hash_mb_ != mate_hash_mb) {
        mate_dfpn_pool_.reset();
        const TsumeDfpnSearch::TableLimits limits =
            mate_hash_mb == 0
                ? TsumeDfpnSearch::TableLimits{}
                : TsumeDfpnSearch::TableLimits::for_memory_mb(
                      std::max<std::size_t>(16, mate_hash_mb / static_cast<std::size_t>(dfpn_threads)));
        mate_dfpn_pool_ = std::make_unique<TsumeParallelDfpnSearch>(
            dfpn_threads, TsumeParallelDfpnSearch::ParallelOptions{}, limits);
        mate_dfpn_pool_hash_mb_ = mate_hash_mb;
    }
    TsumeParallelDfpnSearch* dfpn_pool = mate_dfpn_pool_.get();
    const TsumePostSearchLevel post_level = post_search_level_;
    const bool root_and_opt = root_is_and_if_checked_;
    const std::uint64_t node_limit = nodes_limit_;
    const int multi_pv = std::clamp(multi_pv_.load(), 1, kMaxMultiPv);
    const bool learned = use_learned_tsume_order_;

    stop_requested_.store(false);
    suppress_info_.store(false, std::memory_order_release);
    search_thread_ = std::thread([this, snapshot, threads, dfpn_pool, deadline, infinite,
                                  post_level, root_and_opt, root_is_and, node_limit, multi_pv,
                                  learned]() {
        // 反復深化の探索と証明数探索を同時に動かし、先に出た結論を使う（tsume_solver.h）。
        // 0 ミリ秒の指定は、探索せずに時間切れにする。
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
            solution = solve_tsume_ex(snapshot, remaining, stop_requested_, threads, solve_opts,
                                      dfpn_pool);
        }

        std::string response = "timeout";
        if (solution.status == TsumeSolution::Status::NoMate) {
            response = "nomate";
        } else if (solution.status == TsumeSolution::Status::Mate) {
            // 手順は solve_tsume_ex が合法性と最後の詰みを確かめている。
            Position work = snapshot;
            std::string pv;
            for (const Move& move : solution.line) {
                if (!pv.empty()) pv += ' ';
                pv += work.move_to_usi(move);
                MoveUndo step_undo;
                work.make_move(move, step_undo);
            }
            response = pv;
        }

        std::unique_lock<std::mutex> lock(search_state_mutex_);
        if (solution.exhausted && !suppress_bestmove_) {
            // 続けても結論は出ない。時間切れの応答は、期限か stop まで待ってから返す。
            ProtocolOutput{} << "info string mate search limit reached (iterative deepening "
                             << TsumeSearch::kMaxPlies << " plies, proof-number search "
                             << TsumeDfpnSearch::kMaxPlies << " plies or its tables)" << std::endl;
            const auto stopped = [this]() { return stop_requested_.load() || suppress_bestmove_; };
            if (infinite) search_state_cv_.wait(lock, stopped);
            else search_state_cv_.wait_until(lock, deadline, stopped);
        }
        if (!suppress_bestmove_) {
            if (response.empty()) {
                ProtocolOutput{} << "checkmate" << std::endl;
            } else {
                ProtocolOutput{} << "checkmate " << response << std::endl;
            }
        }
        search_state_cv_.notify_all();
    });
}

void UsiEngine::start_tsume(const std::string& line) {
    stop_search();
    const auto tokens = split_tokens(line);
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
    stop_requested_.store(false);
    const int threads = std::clamp(threads_.load(), 1, kMaxThreads);
    search_thread_ = std::thread([this, snapshot, attacker, depth, millis, threads]() {
        TsumeSearch solver;
        const auto result = solver.solve(snapshot, attacker, depth, millis, stop_requested_, threads);
        std::lock_guard<std::mutex> lock(search_state_mutex_);
        if (!suppress_bestmove_) {
            ProtocolOutput{} << "tsume " << tsume_status_text(result.status) << " move "
                      << (result.move.is_valid() ? snapshot.move_to_usi(result.move) : "none")
                      << " plies " << result.plies << " nodes " << result.nodes << std::endl;
        }
    });
}

void UsiEngine::report_bestmove(const SearchResult& result,
                                const Position& snapshot,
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

bool UsiEngine::set_position(const std::string& line) {
    mate_position_valid_ = false;
    const auto tokens = split_tokens(line);
    if (tokens.size() < 2) {
        return false;
    }

    Position next;
    apply_position_rules(next);
    const bool valid = load_position_from_tokens(tokens, 1, next, {tsume_mode_});
    if (!valid) {
        // 標準 go mate は専用オプションなしで攻方玉のない局面を受け取れる。
        next = Position{};
        apply_position_rules(next);
        if (!load_position_from_tokens(tokens, 1, next, {true})) return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    position_ = next;
    mate_position_valid_ = true;
    return valid;
}

SearchOptions UsiEngine::parse_go_options(const std::string& line) const {
    SearchOptions options;
    options.limit_strength = limit_strength_ && !analyse_mode_;
    options.use_move_hints = use_move_hints_;
    options.use_endgame_mate_probe = use_endgame_mate_probe_;
    options.use_precision_correction = use_precision_correction_;
    options.use_state_space_time = use_state_space_time_;
    options.use_replica_tempering = use_replica_tempering_;
    options.use_eligibility_history = use_eligibility_history_;
    options.use_free_energy_root = use_free_energy_root_;
    options.use_rg_pruning = use_rg_pruning_;
    options.use_percolation_pruning = use_percolation_pruning_;
    options.use_tempo_pruning = use_tempo_pruning_;
    options.use_phase_gain_schedule = use_phase_gain_schedule_;
    options.use_reverse_futility = use_reverse_futility_;
    options.use_null_move = use_null_move_;
    options.use_qsearch_pruning = use_qsearch_pruning_;
    options.strength = strength_;
    options.show_currline = show_currline_.load();
    options.show_refutations = show_refutations_.load();
    options.multi_pv = std::clamp(multi_pv_.load(), 1, kMaxMultiPv);
    options.threads = std::clamp(threads_.load(), 1, kMaxThreads);
    const auto tokens = split_tokens(line);

    int movetime = 0;
    int black_time = 0;
    int white_time = 0;
    int black_inc = 0;
    int white_inc = 0;
    int byoyomi = 0;
    bool has_clock = false;

    for (std::size_t i = 1; i < tokens.size(); ++i) {
        const std::string& token = tokens[i];
        if (token == "searchmoves") {
            options.restrict_searchmoves = true;
            const std::vector<std::string> keywords = {"searchmoves", "depth", "movetime", "ponder",
                "nodes", "btime", "wtime", "binc", "winc", "byoyomi", "infinite", "movestogo", "mate"};
            while (i + 1 < tokens.size() && std::find(keywords.begin(), keywords.end(), tokens[i + 1]) == keywords.end()) {
                options.searchmoves.push_back(tokens[++i]);
            }
        } else if (token == "movestogo" && i + 1 < tokens.size()) {
            options.moves_to_go = std::max(0, parse_int(tokens[++i]));
        } else if (token == "depth" && i + 1 < tokens.size()) {
            options.max_depth = std::clamp(parse_int(tokens[++i], options.max_depth), 1, kMaxDepth);
        } else if (token == "movetime" && i + 1 < tokens.size()) {
            movetime = std::max(1, parse_int(tokens[++i]));
        } else if (token == "ponder") {
            options.ponder = true;
        } else if (token == "nodes" && i + 1 < tokens.size()) {
            options.node_limit = std::max<std::uint64_t>(1, parse_uint64(tokens[++i], 0));
        } else if (token == "btime" && i + 1 < tokens.size()) {
            has_clock = true;
            black_time = parse_int(tokens[++i]);
        } else if (token == "wtime" && i + 1 < tokens.size()) {
            has_clock = true;
            white_time = parse_int(tokens[++i]);
        } else if (token == "binc" && i + 1 < tokens.size()) {
            has_clock = true;
            black_inc = parse_int(tokens[++i]);
        } else if (token == "winc" && i + 1 < tokens.size()) {
            has_clock = true;
            white_inc = parse_int(tokens[++i]);
        } else if (token == "byoyomi" && i + 1 < tokens.size()) {
            has_clock = true;
            byoyomi = parse_int(tokens[++i]);
        } else if (token == "infinite") {
            options.infinite = true;
        }
    }

    if (movetime > 0) {
        options.time_limit_ms = movetime;
    } else if (!options.infinite && has_clock) {
        bool black_to_move = true;
        ClockInput clock;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            black_to_move = position_.side_to_move() == Color::Black;
            clock.ply = position_.ply_count();
        }
        clock.remaining_ms = black_to_move ? black_time : white_time;
        clock.increment_ms = black_to_move ? black_inc : white_inc;
        clock.byoyomi_ms = byoyomi;
        clock.moves_to_go = options.moves_to_go;
        const TimeAllocation allocation = allocate_time(clock, time_settings_);
        options.time_limit_ms = allocation.soft_ms;
        options.hard_time_limit_ms = allocation.hard_ms;
        options.adaptive_time = allocation.adaptive;
        options.byoyomi_only = allocation.byoyomi_only;
    }

    if (nodes_limit_ > 0) {
        options.node_limit =
            options.node_limit > 0 ? std::min(options.node_limit, nodes_limit_) : nodes_limit_;
    }

    options.apply_strength_limit();
    return options;
}

void UsiEngine::print_info(const SearchInfo& info) const {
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
    if (suppress_info_.load(std::memory_order_acquire)) return;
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

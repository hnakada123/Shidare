// NNUE 学習用の .sdata を自己対局で作る。
//   教師（Teacher）: 内蔵の探索（既定）か、--usi-teacher で指定した外部 USI エンジン
//   対局: 開始局面 → ランダムな数手 → 教師の手で終局・判定まで指し、静かな局面を記録する
//   --convert-jsonl: 互換 CLI（共通 sdata_io::convert_jsonl_to_sdata へ委譲）

#include "evaluation.h"
#include "nnue.h"
#include "path_text.h"
#include "position.h"
#include "sdata_encode.h"
#include "sdata_io.h"
#include "search.h"
#include "search_diagnostics.h"
#include "search_params.h"
#include "usi_subprocess.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

struct DatagenConfig {
    std::string output_path;
    std::string mpv_output_path;
    std::string eval_file;
    std::string opponent_eval_file;
    std::string opening_sfens_path;
    std::string convert_jsonl_path;
    std::string usi_teacher_path;
    std::vector<std::pair<std::string, std::string>> usi_options;
    bool append = false;
    std::uint64_t target_positions = 100000;
    std::uint64_t target_mpv_groups = 0;
    int threads = 8;
    std::uint64_t nodes = 5000;
    std::uint64_t mpv_nodes = 10000;
    int mpv_width = 5;
    double mpv_prob = 0.30;
    int mpv_min_ply = 8;
    int mpv_max_ply = 160;
    int max_depth = 12;
    int usi_depth = 0;
    std::size_t hash_mb = 4;
    int min_random_plies = 8;
    int max_random_plies = 12;
    int min_record_ply = 8;
    int max_plies = 280;
    int score_limit = 3500;
    int opening_eval_limit = 1000;
    int adjudicate_cp = 2500;
    int adjudicate_count = 5;
    int draw_adjudicate_ply = 100;
    int draw_adjudicate_cp = 15;
    int draw_adjudicate_count = 12;
    double random_move_prob = 0.0;
    double softmax_prob = 0.0;
    int softmax_max_ply = 60;
    int softmax_multipv = 4;
    double softmax_temp = 35.0;
    int softmax_margin = 90;
    double record_prob = 1.0;
    std::optional<double> endgame_record_prob;
    int max_qsearch_gap = 0;
    std::uint64_t seed = 20260101ULL;
};

struct OptionSpec {
    const char* name;
    const char* value;
    const char* help;
    std::function<bool(DatagenConfig&, const std::string&)> apply;
};

template <typename T, typename Parse>
std::function<bool(DatagenConfig&, const std::string&)> set_value(T DatagenConfig::*field, Parse parse) {
    return [field, parse](DatagenConfig& cfg, const std::string& text) {
        cfg.*field = parse(text);
        return true;
    };
}

std::function<bool(DatagenConfig&, const std::string&)> set_string(std::string DatagenConfig::*field) {
    return set_value(field, [](const std::string& text) { return text; });
}

std::function<bool(DatagenConfig&, const std::string&)> set_int_at_least(int DatagenConfig::*field, int minimum) {
    return set_value(field, [minimum](const std::string& text) { return std::max(minimum, std::stoi(text)); });
}

const std::vector<OptionSpec>& option_table() {
    static const std::vector<OptionSpec> table = {
        {"--output", "PATH", "Output .sdata file (required)", set_string(&DatagenConfig::output_path)},
        {"--positions", "N", "Target training positions (default 100000)",
         set_value(&DatagenConfig::target_positions, [](const std::string& t) { return std::stoull(t); })},
        {"--threads", "T", "Worker threads (default 8)", set_int_at_least(&DatagenConfig::threads, 1)},
        {"--nodes", "N", "Nodes per search move (default 5000)",
         set_value(&DatagenConfig::nodes, [](const std::string& t) { return std::stoull(t); })},
        {"--depth", "D", "Max search depth for native mode (default 12)",
         set_int_at_least(&DatagenConfig::max_depth, 1)},
        {"--hash-mb", "M", "Private TT size per thread in MB (default 4)",
         set_value(&DatagenConfig::hash_mb,
                   [](const std::string& t) { return std::max<std::size_t>(1, std::stoull(t)); })},
        {"--eval-file", "PATH", "NNUE file for native mode; HCE if omitted", set_string(&DatagenConfig::eval_file)},
        {"--opponent-eval-file", "PATH", "Second NNUE for cross-species coevolution self-play (native mode)",
         set_string(&DatagenConfig::opponent_eval_file)},
        {"--usi-teacher", "PATH", "External USI engine as teacher (POSIX only)",
         set_string(&DatagenConfig::usi_teacher_path)},
        {"--usi-option", "NAME=VALUE", "Extra USI option for --usi-teacher (repeatable)",
         [](DatagenConfig& cfg, const std::string& text) {
             if (text.find_first_of("\r\n\0", 0, 3) != std::string::npos) {
                 std::cerr << "Invalid --usi-option (control characters not allowed)\n";
                 return false;
             }
             const auto eq = text.find('=');
             if (eq == std::string::npos || eq == 0) {
                 std::cerr << "Invalid --usi-option (expected NAME=VALUE): " << text << "\n";
                 return false;
             }
             cfg.usi_options.emplace_back(text.substr(0, eq), text.substr(eq + 1));
             return true;
         }},
        {"--usi-depth", "D", "Send \"go depth D\" to --usi-teacher instead of \"go nodes N\"",
         set_int_at_least(&DatagenConfig::usi_depth, 0)},
        {"--opening-sfens", "PATH", "File with opening SFENs, one per line ('#' comments)",
         set_string(&DatagenConfig::opening_sfens_path)},
        {"--min-random-plies", "N", "Min random opening plies (default 8)",
         set_int_at_least(&DatagenConfig::min_random_plies, 0)},
        {"--max-random-plies", "N", "Max random opening plies (default 12)",
         set_int_at_least(&DatagenConfig::max_random_plies, 0)},
        {"--opening-eval-limit", "C", "Reject openings whose |score| exceeds C (default 1000)",
         set_int_at_least(&DatagenConfig::opening_eval_limit, 100)},
        {"--min-record-ply", "N", "Min ply to record positions (default 8)",
         set_int_at_least(&DatagenConfig::min_record_ply, 0)},
        {"--max-plies", "N", "Max plies per game (default 280)", set_int_at_least(&DatagenConfig::max_plies, 20)},
        {"--score-limit", "C", "Max |score_cp| recorded (default 3500)",
         set_int_at_least(&DatagenConfig::score_limit, 100)},
        {"--record-prob", "P", "Probability of recording an eligible position (default 1.0)",
         set_value(&DatagenConfig::record_prob,
                   [](const std::string& t) { return std::clamp(std::stod(t), 0.01, 1.0); })},
        {"--endgame-record-prob", "P", "Recording probability for NNUE buckets 6 and 7 (default: --record-prob)",
         [](DatagenConfig& cfg, const std::string& text) {
             std::size_t end = 0;
             const double p = std::stod(text, &end);
             if (end != text.size() || !(p >= 0.0 && p <= 1.0)) return false;
             cfg.endgame_record_prob = p;
             return true;
         }},
        {"--max-qsearch-gap", "CP", "Native teacher: require settled qsearch within CP of label (0 disables)",
         set_int_at_least(&DatagenConfig::max_qsearch_gap, 0)},
        {"--adjudicate-cp", "C", "Adjudicate a win at |score| >= C (default 2500)",
         set_int_at_least(&DatagenConfig::adjudicate_cp, 200)},
        {"--adjudicate-count", "K", "Consecutive plies for win adjudication (default 5)",
         set_int_at_least(&DatagenConfig::adjudicate_count, 1)},
        {"--draw-adjudicate-ply", "N", "Earliest ply for draw adjudication (default 100)",
         set_int_at_least(&DatagenConfig::draw_adjudicate_ply, 0)},
        {"--draw-adjudicate-cp", "C", "Adjudicate a draw at |score| <= C (default 15)",
         set_int_at_least(&DatagenConfig::draw_adjudicate_cp, 0)},
        {"--draw-adjudicate-count", "K", "Consecutive plies for draw adjudication (default 12)",
         set_int_at_least(&DatagenConfig::draw_adjudicate_count, 1)},
        {"--random-move-prob", "P", "Exploration move probability before --min-record-ply (default 0.0)",
         set_value(&DatagenConfig::random_move_prob, [](const std::string& t) { return std::stod(t); })},
        {"--softmax-prob", "P", "Native teacher: temperature-softmax MultiPV branch probability (default 0.0)",
         [](DatagenConfig& cfg, const std::string& text) {
             std::size_t end = 0;
             const double p = std::stod(text, &end);
             if (end != text.size() || !(p >= 0.0 && p <= 1.0)) return false;
             cfg.softmax_prob = p;
             return true;
         }},
        {"--softmax-max-ply", "N", "Max ply for --softmax-prob branching (default 60)",
         set_int_at_least(&DatagenConfig::softmax_max_ply, 0)},
        {"--softmax-multipv", "K", "MultiPV width for --softmax-prob branching (2..16, default 4)",
         [](DatagenConfig& cfg, const std::string& text) {
             const int k = std::stoi(text);
             if (k < 2 || k > 16) return false;
             cfg.softmax_multipv = k;
             return true;
         }},
        {"--softmax-temp", "T", "Softmax temperature in cp for branching (>= 1.0, default 35.0)",
         [](DatagenConfig& cfg, const std::string& text) {
             std::size_t end = 0;
             const double temp = std::stod(text, &end);
             if (end != text.size() || !(temp >= 1.0)) return false;
             cfg.softmax_temp = temp;
             return true;
         }},
        {"--softmax-margin", "CP", "Max cp drop from best move allowed in softmax branching (default 90)",
         set_int_at_least(&DatagenConfig::softmax_margin, 0)},
        {"--mpv-output", "PATH", "Output .mpv MultiPV sibling-group file (584B/group)",
         set_string(&DatagenConfig::mpv_output_path)},
        {"--mpv-groups", "N", "Target MultiPV sibling groups for --mpv-output (default: --positions)",
         set_value(&DatagenConfig::target_mpv_groups, [](const std::string& t) { return std::stoull(t); })},
        {"--mpv-nodes", "N", "Search nodes per MultiPV group root (default 10000)",
         set_value(&DatagenConfig::mpv_nodes,
                   [](const std::string& t) { return std::max<std::uint64_t>(200, std::stoull(t)); })},
        {"--mpv-width", "K", "MultiPV width for sibling-group search (2..12, default 5)",
         [](DatagenConfig& cfg, const std::string& text) {
             const int k = std::stoi(text);
             if (k < 2 || k > 12) return false;
             cfg.mpv_width = k;
             return true;
         }},
        {"--mpv-prob", "P", "Probability of sampling an eligible ply for --mpv-output (default 0.30)",
         [](DatagenConfig& cfg, const std::string& text) {
             std::size_t end = 0;
             const double p = std::stod(text, &end);
             if (end != text.size() || !(p > 0.0 && p <= 1.0)) return false;
             cfg.mpv_prob = p;
             return true;
         }},
        {"--mpv-min-ply", "N", "Min ply for --mpv-output group sampling (default 8)",
         set_int_at_least(&DatagenConfig::mpv_min_ply, 0)},
        {"--mpv-max-ply", "N", "Max ply for --mpv-output group sampling (default 160)",
         set_int_at_least(&DatagenConfig::mpv_max_ply, 1)},
        {"--seed", "S", "RNG seed (default 20260101)",
         set_value(&DatagenConfig::seed, [](const std::string& t) { return std::stoull(t); })},
        {"--append", nullptr, "Append to an existing output .sdata file",
         [](DatagenConfig& cfg, const std::string&) { return cfg.append = true; }},
        {"--convert-jsonl", "PATH",
         "Convert a JSONL teacher dataset to .sdata and exit. Keys: sfen,\n"
         "score_cp, wdl (1=win, 0.5=draw, 0=loss), optional perspective\n"
         "(\"black\" or side to move) and source_game",
         set_string(&DatagenConfig::convert_jsonl_path)},
    };
    return table;
}

void print_usage(const char* prog) {
    constexpr int kColumn = 25;
    std::cerr << "Usage: " << prog << " --output PATH [options]\n";
    for (const auto& option : option_table()) {
        const std::string head = std::string(option.name) + (option.value ? std::string(" ") + option.value : "");
        std::cerr << "  " << std::left << std::setw(kColumn) << head << ' ';
        for (const char c : std::string(option.help)) {
            std::cerr << c;
            if (c == '\n') std::cerr << std::string(kColumn + 3, ' ');
        }
        std::cerr << "\n";
    }
}

int parse_args(int argc, char** argv, DatagenConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") return 1;
        const auto& table = option_table();
        const auto it = std::find_if(table.begin(), table.end(),
                                     [&](const OptionSpec& option) { return arg == option.name; });
        if (it == table.end()) {
            std::cerr << "Unknown option: " << arg << "\n";
            return 2;
        }
        std::string value;
        if (it->value) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                return 2;
            }
            value = argv[++i];
        }
        try {
            if (!it->apply(cfg, value)) return 2;
        } catch (const std::exception&) {
            std::cerr << "Invalid value for " << arg << ": " << value << "\n";
            return 2;
        }
    }
    if (cfg.output_path.empty() && cfg.mpv_output_path.empty()) return 2;
    if (!cfg.convert_jsonl_path.empty() && cfg.output_path.empty()) return 2;
    if (!cfg.mpv_output_path.empty() && cfg.target_mpv_groups == 0) {
        cfg.target_mpv_groups = cfg.target_positions;
    }
    if ((cfg.max_qsearch_gap > 0 || !cfg.opponent_eval_file.empty() || cfg.softmax_prob > 0.0 ||
         !cfg.mpv_output_path.empty()) &&
        !cfg.usi_teacher_path.empty()) {
        std::cerr << "Native-only options cannot be combined with --usi-teacher\n";
        return 2;
    }
    cfg.max_random_plies = std::max(cfg.max_random_plies, cfg.min_random_plies);
    return 0;
}

using TeacherResult = shogi::native_tools::UsiAnalysisResult;

struct SoftmaxCandidate {
    shogi::Move move{};
    int score_cp = 0;
};

class Teacher {
public:
    virtual ~Teacher() = default;
    virtual void new_game() = 0;
    virtual TeacherResult analyze(const shogi::Position& position, const std::string& position_command,
                                  bool quick) = 0;
    virtual std::vector<SoftmaxCandidate> analyze_multipv(const shogi::Position&, int) { return {}; }
    virtual std::vector<SoftmaxCandidate> analyze_multipv_budget(const shogi::Position&, int, std::uint64_t) {
        return {};
    }
    virtual bool failed() const { return false; }
};

class NativeTeacher final : public Teacher {
public:
    NativeTeacher(const shogi::Evaluator& evaluator, const DatagenConfig& cfg)
        : search_(evaluator, cfg.hash_mb), verify_scores_(cfg.max_qsearch_gap > 0) {
        play_.threads = 1;
        play_.node_limit = cfg.nodes;
        play_.max_depth = cfg.max_depth;
        quick_.threads = 1;
        quick_.node_limit = std::min<std::uint64_t>(cfg.nodes, 1500);
        quick_.max_depth = 5;
    }

    void new_game() override { search_.clear_learning(); }

    TeacherResult analyze(const shogi::Position& position, const std::string&, bool quick) override {
        stop_.store(false, std::memory_order_relaxed);
        const auto found = search_.find_best_move(position, quick ? quick_ : play_, stop_,
                                                  [](const shogi::SearchInfo&) {});
        TeacherResult result;
        result.has_move = found.has_best_move;
        result.move = found.best_move;
        result.score_cp = found.score_cp;
        result.decisive = shogi::Search::is_decisive_score(found.score_cp);
        result.exact = result.has_move && !result.decisive && (!verify_scores_ || found.completed_depth > 0);
        result.terminal = found.terminal;
        return result;
    }

    std::vector<SoftmaxCandidate> analyze_multipv(const shogi::Position& position, int multipv) override {
        return analyze_multipv_budget(position, multipv,
                                      std::max<std::uint64_t>(1000, (play_.node_limit * 2) / 3));
    }

    std::vector<SoftmaxCandidate> analyze_multipv_budget(const shogi::Position& position,
                                                         int multipv,
                                                         std::uint64_t node_budget) override {
        const auto legal = position.generate_legal_moves();
        const int target_k = std::min(multipv, static_cast<int>(legal.size()));
        if (target_k < 2) return {};

        shogi::SearchOptions opts = play_;
        opts.multi_pv = target_k;
        opts.node_limit = std::max<std::uint64_t>(200, node_budget);
        stop_.store(false, std::memory_order_relaxed);

        struct Slot {
            bool seen = false;
            bool valid_cp = false;
            SoftmaxCandidate cand{};
        };

        int current_depth = 0;
        std::vector<Slot> stage(static_cast<std::size_t>(target_k));
        std::vector<SoftmaxCandidate> settled;

        search_.find_best_move(position, opts, stop_, [&](const shogi::SearchInfo& info) {
            if (!info.has_score || info.depth <= 0 || info.multipv < 1 || info.multipv > target_k) return;
            if (info.depth != current_depth) {
                current_depth = info.depth;
                std::fill(stage.begin(), stage.end(), Slot{});
            }
            Slot& slot = stage[static_cast<std::size_t>(info.multipv - 1)];
            slot.seen = true;
            slot.valid_cp = false;
            if (info.score_bound == shogi::ScoreBound::Exact &&
                !shogi::Search::is_decisive_score(info.score_cp) && !info.pv.empty()) {
                const std::size_t sp = info.pv.find(' ');
                const std::string_view first_tok =
                    sp == std::string::npos ? std::string_view(info.pv) : std::string_view(info.pv).substr(0, sp);
                const auto parsed = position.parse_usi_move(first_tok);
                if (parsed.has_value()) {
                    slot.valid_cp = true;
                    slot.cand = SoftmaxCandidate{*parsed, info.score_cp};
                }
            }

            bool all_seen = true;
            for (const auto& item : stage) {
                if (!item.seen) {
                    all_seen = false;
                    break;
                }
            }
            if (all_seen) {
                std::vector<SoftmaxCandidate> exact_cands;
                exact_cands.reserve(static_cast<std::size_t>(target_k));
                for (const auto& item : stage) {
                    if (item.valid_cp) exact_cands.push_back(item.cand);
                }
                if (exact_cands.size() >= 2) {
                    std::stable_sort(exact_cands.begin(), exact_cands.end(),
                                     [](const SoftmaxCandidate& a, const SoftmaxCandidate& b) {
                                         return a.score_cp > b.score_cp;
                                     });
                    settled = std::move(exact_cands);
                }
            }
        });
        return settled;
    }

private:
    shogi::Search search_;
    bool verify_scores_;
    shogi::SearchOptions play_;
    shogi::SearchOptions quick_;
    std::atomic_bool stop_{false};
};

class ExternalUsiTeacher final : public Teacher {
public:
    explicit ExternalUsiTeacher(const DatagenConfig& cfg)
        : client_(make_client_cfg(cfg)) {}

    bool start() { return client_.start(); }
    void new_game() override { client_.new_game(); }
    bool failed() const override { return client_.failed(); }

    TeacherResult analyze(const shogi::Position& position, const std::string& position_command,
                          bool quick) override {
        return client_.analyze(position, position_command, quick);
    }

private:
    static shogi::native_tools::UsiSubprocessConfig make_client_cfg(const DatagenConfig& cfg) {
        shogi::native_tools::UsiSubprocessConfig c;
        c.executable_path = cfg.usi_teacher_path;
        c.hash_mb = cfg.hash_mb;
        c.nodes = cfg.nodes;
        c.usi_depth = cfg.usi_depth;
        c.extra_options = cfg.usi_options;
        return c;
    }

    shogi::native_tools::UsiSubprocessClient client_;
};

std::unique_ptr<Teacher> make_teacher(const DatagenConfig& cfg, const shogi::Evaluator& evaluator) {
    if (cfg.usi_teacher_path.empty()) return std::make_unique<NativeTeacher>(evaluator, cfg);
    auto teacher = std::make_unique<ExternalUsiTeacher>(cfg);
    if (!teacher->start()) return nullptr;
    return teacher;
}

class GameLine {
public:
    void start(const std::string& sfen) {
        command_ = sfen.empty() ? "position startpos" : "position sfen " + sfen;
        has_moves_ = false;
    }
    void push(const std::string& move) {
        if (!has_moves_) {
            command_ += " moves";
            has_moves_ = true;
        }
        command_ += ' ';
        command_ += move;
    }
    const std::string& command() const { return command_; }

private:
    std::string command_;
    bool has_moves_ = false;
};

int black_wdl_of(const shogi::TerminalStatus& status, shogi::Color stm) noexcept {
    const bool black = stm == shogi::Color::Black;
    switch (status.outcome) {
        case shogi::TerminalOutcome::Win: return black ? 2 : 0;
        case shogi::TerminalOutcome::Loss: return black ? 0 : 2;
        default: return 1;
    }
}

class Adjudicator {
public:
    explicit Adjudicator(const DatagenConfig& cfg) : cfg_(cfg) {}

    std::optional<int> observe(int black_score, int ply, int stm_score) noexcept {
        if (black_score >= cfg_.adjudicate_cp) {
            ++black_streak_;
            white_streak_ = draw_streak_ = 0;
            if (black_streak_ >= cfg_.adjudicate_count) return 2;
        } else if (black_score <= -cfg_.adjudicate_cp) {
            ++white_streak_;
            black_streak_ = draw_streak_ = 0;
            if (white_streak_ >= cfg_.adjudicate_count) return 0;
        } else {
            black_streak_ = white_streak_ = 0;
            if (ply >= cfg_.draw_adjudicate_ply && std::abs(stm_score) <= cfg_.draw_adjudicate_cp) {
                if (++draw_streak_ >= cfg_.draw_adjudicate_count) return 1;
            } else {
                draw_streak_ = 0;
            }
        }
        return std::nullopt;
    }

private:
    const DatagenConfig& cfg_;
    int black_streak_ = 0;
    int white_streak_ = 0;
    int draw_streak_ = 0;
};

struct Totals {
    std::mutex out_mutex;
    shogi::sdata_io::AlignedBinaryStream<shogi::SdataRecord>* out = nullptr;
    shogi::sdata_io::AlignedBinaryStream<shogi::SdataMpvGroup>* mpv_out = nullptr;
    std::atomic_bool write_failed{false};
    std::atomic<int> teacher_failures{0};
    std::atomic<std::uint64_t> positions{0};
    std::atomic<std::uint64_t> mpv_groups{0};
    std::atomic<std::uint64_t> games{0};
    std::atomic<std::uint64_t> black_wins{0};
    std::atomic<std::uint64_t> draws{0};
    std::atomic<std::uint64_t> white_wins{0};
    std::atomic<std::uint64_t> softmax_branches{0};
    std::atomic<std::uint64_t> next_game_id{0};
    std::array<std::uint64_t, shogi::kNnueV3Buckets> recorded_buckets{};
    std::array<std::uint64_t, shogi::kNnueV3Buckets> recorded_mpv_buckets{};
    std::chrono::steady_clock::time_point start;
};

void encode_move_policy(const shogi::Move& mv,
                        shogi::Color stm,
                        std::uint8_t& out_to,
                        std::uint8_t& out_from_or_drop,
                        std::uint8_t& out_action) noexcept {
    const bool white = (stm == shogi::Color::White);
    out_to = static_cast<std::uint8_t>(white ? (80 - mv.to) : mv.to);
    const int pt = std::clamp(static_cast<int>(mv.piece), 1, 14);
    if (mv.drop) {
        const int hand_pt = std::clamp(pt, 1, 7);
        out_from_or_drop = static_cast<std::uint8_t>(81 + (hand_pt - 1));
        out_action = static_cast<std::uint8_t>(21 + (hand_pt - 1));
    } else {
        out_from_or_drop = static_cast<std::uint8_t>(white ? (80 - mv.from) : mv.from);
        if (mv.promote) {
            const int base_pt = std::clamp(pt, 1, 7);
            out_action = static_cast<std::uint8_t>(14 + (base_pt - 1));
        } else {
            out_action = static_cast<std::uint8_t>(pt - 1);
        }
    }
}

class GameWorker {
public:
    GameWorker(const DatagenConfig& cfg, const std::vector<std::string>& openings, Teacher& teacher,
               Teacher* opp_teacher, Totals& totals, int tid, const shogi::Evaluator& evaluator)
        : cfg_(cfg), openings_(openings), teacher_(teacher), opp_teacher_(opp_teacher),
          evaluator_(evaluator), totals_(totals), tid_(tid),
          rng_(cfg.seed ^ (static_cast<std::uint64_t>(tid + 1) * 0x9e3779b97f4a7c15ULL)) {
        rules_.max_moves_to_draw = cfg.max_plies;
        rules_.entering_king_rule = shogi::EnteringKingRule::CSARule24;
        rules_.generate_all_legal_moves = true;
        records_.reserve(256);
        mpv_records_.reserve(64);
    }

    bool done() const noexcept {
        const bool sdata_done =
            cfg_.output_path.empty() || totals_.positions.load(std::memory_order_relaxed) >= cfg_.target_positions;
        const bool mpv_done =
            cfg_.mpv_output_path.empty() ||
            totals_.mpv_groups.load(std::memory_order_relaxed) >= cfg_.target_mpv_groups;
        return sdata_done && mpv_done;
    }

    void run() {
        while (!done() &&
               !totals_.write_failed.load(std::memory_order_relaxed) && !teacher_.failed() &&
               (!opp_teacher_ || !opp_teacher_->failed())) {
            const std::uint64_t game_id = totals_.next_game_id.fetch_add(1, std::memory_order_relaxed);
            shogi::Position pos;
            pos.set_rules(rules_);
            GameLine line;
            if (!choose_opening(pos, line)) continue;
            teacher_.new_game();
            if (opp_teacher_) opp_teacher_->new_game();
            const int black_wdl = play(pos, line, game_id);
            if (teacher_.failed() || (opp_teacher_ && opp_teacher_->failed())) break;
            finish_game(black_wdl);
        }
        if (teacher_.failed()) {
            totals_.teacher_failures.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(totals_.out_mutex);
            std::cerr << "[datagen] worker " << tid_
                      << ": USI teacher exited or stopped responding; this worker stops\n";
        }
    }

private:
    bool choose_opening(shogi::Position& pos, GameLine& line) {
        for (int attempt = 0; attempt < 8 && !teacher_.failed(); ++attempt) {
            std::string sfen;
            if (!openings_.empty()) sfen = openings_[rng_() % openings_.size()];
            if (sfen.empty() || !pos.set_sfen(sfen)) {
                sfen.clear();
                pos.set_startpos();
            }
            line.start(sfen);
            pos.set_rules(rules_);
            const int span = cfg_.max_random_plies - cfg_.min_random_plies + 1;
            const int random_plies =
                cfg_.min_random_plies + static_cast<int>(rng_() % static_cast<std::uint64_t>(span));
            bool ok = true;
            for (int r = 0; r < random_plies && ok; ++r) {
                const auto legal = pos.terminal_status().is_terminal() ? std::vector<shogi::Move>{}
                                                                       : pos.generate_legal_moves();
                if (legal.empty()) {
                    ok = false;
                    break;
                }
                const auto& move = legal[rng_() % legal.size()];
                const std::string usi = pos.move_to_usi(move);
                ok = pos.do_move(move);
                if (ok) line.push(usi);
            }
            if (!ok || pos.terminal_status().is_terminal()) continue;
            const auto check = teacher_.analyze(pos, line.command(), true);
            if (check.has_move && check.exact && !check.decisive &&
                std::abs(check.score_cp) <= cfg_.opening_eval_limit) {
                return true;
            }
        }
        return false;
    }

    int play(shogi::Position& pos, GameLine& line, std::uint64_t game_id) {
        records_.clear();
        mpv_records_.clear();
        const bool swap_species = (opp_teacher_ != nullptr) && ((game_id & 1ULL) != 0ULL);
        Adjudicator adjudicator(cfg_);
        for (int ply = 0; ply < cfg_.max_plies; ++ply) {
            const auto terminal = pos.terminal_status();
            if (terminal.is_terminal()) return black_wdl_of(terminal, pos.side_to_move());

            const bool use_opp = (opp_teacher_ != nullptr) &&
                                 ((pos.side_to_move() == shogi::Color::White) != swap_species);
            Teacher& active_teacher = use_opp ? *opp_teacher_ : teacher_;

            std::vector<SoftmaxCandidate> precomputed_mpv;
            const bool sampled_mpv = maybe_record_mpv_group(pos, active_teacher, game_id, precomputed_mpv);

            TeacherResult result;
            if (sampled_mpv && !precomputed_mpv.empty()) {
                result.has_move = true;
                result.move = precomputed_mpv.front().move;
                result.score_cp = precomputed_mpv.front().score_cp;
                result.decisive = false;
                result.exact = true;
            } else {
                result = active_teacher.analyze(pos, line.command(), false);
            }
            if (active_teacher.failed()) return 1;
            if (!result.has_move) {
                return result.terminal.is_terminal()
                           ? black_wdl_of(result.terminal, pos.side_to_move())
                           : black_wdl_of({shogi::TerminalOutcome::Loss, shogi::TerminalReason::None},
                                          pos.side_to_move());
            }

            shogi::Move played = result.move;
            bool random_move = false;
            bool softmax_branched = false;
            if (cfg_.random_move_prob > 0.0 && pos.ply_count() < cfg_.min_record_ply &&
                !pos.is_in_check(pos.side_to_move()) && uniform_(rng_) < cfg_.random_move_prob) {
                const auto legal = pos.generate_legal_moves();
                if (!legal.empty()) {
                    played = legal[rng_() % legal.size()];
                    random_move = true;
                }
            } else if (cfg_.softmax_prob > 0.0 && pos.ply_count() < cfg_.softmax_max_ply &&
                       result.exact && !result.decisive && !pos.is_in_check(pos.side_to_move()) &&
                       uniform_(rng_) < cfg_.softmax_prob) {
                const auto cands = !precomputed_mpv.empty()
                                       ? precomputed_mpv
                                       : active_teacher.analyze_multipv(pos, cfg_.softmax_multipv);
                if (cands.size() >= 2) {
                    int best_sc = cands.front().score_cp;
                    for (const auto& c : cands) best_sc = std::max(best_sc, c.score_cp);
                    std::vector<const SoftmaxCandidate*> eligible;
                    std::vector<double> weights;
                    double sum_w = 0.0;
                    for (const auto& c : cands) {
                        if (c.score_cp + cfg_.softmax_margin < best_sc) continue;
                        const double w =
                            std::exp(static_cast<double>(c.score_cp - best_sc) / cfg_.softmax_temp);
                        eligible.push_back(&c);
                        weights.push_back(w);
                        sum_w += w;
                    }
                    if (eligible.size() >= 2 && sum_w > 0.0) {
                        double pick = uniform_(rng_) * sum_w;
                        const SoftmaxCandidate* chosen = eligible.back();
                        for (std::size_t i = 0; i < eligible.size(); ++i) {
                            pick -= weights[i];
                            if (pick <= 0.0) {
                                chosen = eligible[i];
                                break;
                            }
                        }
                        if (chosen->move != result.move) {
                            played = chosen->move;
                            softmax_branched = true;
                            totals_.softmax_branches.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            }
            if (!cfg_.output_path.empty() && !random_move && !softmax_branched) record(pos, result, game_id);

            if (result.exact || result.decisive) {
                const int black_score =
                    pos.side_to_move() == shogi::Color::Black ? result.score_cp : -result.score_cp;
                if (const auto verdict = adjudicator.observe(black_score, pos.ply_count(), result.score_cp)) {
                    return *verdict;
                }
            }

            const std::string usi = pos.move_to_usi(played);
            if (!pos.do_move(played)) break;
            line.push(usi);
        }
        return 1;
    }

    void record(const shogi::Position& pos, const TeacherResult& result, std::uint64_t game_id) {
        const shogi::Move& best = result.move;
        const bool tactical = (!best.drop && pos.piece_at(best.to) != 0) || best.promote || pos.gives_check(best);
        const int label_cp = result.score_cp;
        if (!result.exact || result.decisive || pos.ply_count() < cfg_.min_record_ply ||
            pos.is_in_check(pos.side_to_move()) || tactical || std::abs(label_cp) > cfg_.score_limit) {
            return;
        }

        double probability = cfg_.record_prob;
        if (cfg_.endgame_record_prob && shogi::nnue_features::v3_bucket_of(pos) >= 6) {
            probability = *cfg_.endgame_record_prob;
        }
        if (probability < 1.0 && uniform_(rng_) >= probability) return;
        if (cfg_.max_qsearch_gap > 0) {
            shogi::SearchOptions limits;
            limits.node_limit = 512;
            std::atomic_bool stop{false};
            const auto quiet = shogi::diagnose_qsearch_leaf(evaluator_, pos, limits, stop);
            if (!quiet.complete || std::abs(quiet.score_cp - result.score_cp) > cfg_.max_qsearch_gap) return;
        }
        shogi::SdataRecord rec;
        if (shogi::encode_sdata(pos, label_cp, 1, static_cast<std::uint16_t>(pos.ply_count()), game_id, rec)) {
            records_.push_back(rec);
        }
    }

    bool maybe_record_mpv_group(const shogi::Position& pos,
                                Teacher& active_teacher,
                                std::uint64_t game_id,
                                std::vector<SoftmaxCandidate>& out_cands) {
        if (cfg_.mpv_output_path.empty() ||
            totals_.mpv_groups.load(std::memory_order_relaxed) >= cfg_.target_mpv_groups) {
            return false;
        }
        const int ply = pos.ply_count();
        if (ply < cfg_.mpv_min_ply || ply > cfg_.mpv_max_ply || pos.is_in_check(pos.side_to_move())) {
            return false;
        }
        double prob = cfg_.mpv_prob;
        if (cfg_.endgame_record_prob && shogi::nnue_features::v3_bucket_of(pos) >= 6) {
            prob *= *cfg_.endgame_record_prob;
        }
        if (prob <= 0.0 || (prob < 1.0 && uniform_(rng_) >= prob)) {
            return false;
        }

        const int root_static = std::clamp(evaluator_.evaluate(pos), -32000, 32000);
        shogi::SearchOptions q_limits;
        q_limits.node_limit = 512;
        std::atomic_bool q_stop{false};
        const auto root_q = shogi::diagnose_qsearch_leaf(evaluator_, pos, q_limits, q_stop, 12);
        // 起点局面自身が駒取り合戦の最中（静止探索と静的評価が大きく乖離）であれば除外し、静かな意思決定点に絞る。
        if (!root_q.complete || std::abs(root_q.score_cp) > cfg_.score_limit ||
            std::abs(root_q.score_cp - root_static) > 220) {
            return false;
        }

        out_cands = active_teacher.analyze_multipv_budget(pos, cfg_.mpv_width, cfg_.mpv_nodes);
        if (out_cands.size() < 2 || std::abs(out_cands.front().score_cp) > cfg_.score_limit) {
            return !out_cands.empty();
        }

        shogi::SdataMpvGroup grp{};
        grp.root_static_cp = static_cast<std::int16_t>(root_static);
        grp.root_qsearch_cp = static_cast<std::int16_t>(std::clamp(root_q.score_cp, -32000, 32000));

        std::array<std::uint64_t, 4> seen_keys{};
        int valid_k = 0;

        for (std::size_t ci = 0; ci < out_cands.size() && valid_k < 4; ++ci) {
            const auto& cand = out_cands[ci];
            if (std::abs(cand.score_cp) > cfg_.score_limit) {
                if (ci == 0) return true;
                continue;
            }
            shogi::Position child = pos;
            if (!child.do_move(cand.move) || child.terminal_status().is_terminal()) {
                if (ci == 0) return true;
                continue;
            }
            std::atomic_bool cq_stop{false};
            const auto cq = shogi::diagnose_qsearch_leaf(evaluator_, child, q_limits, cq_stop, 12);
            if (!cq.complete) {
                if (ci == 0) return true;
                continue;
            }
            shogi::Position leaf = child;
            bool pv_ok = true;
            for (const auto& u : cq.pv) {
                if (!leaf.apply_usi_move(u)) {
                    pv_ok = false;
                    break;
                }
            }
            if (!pv_ok || leaf.terminal_status().is_terminal() || leaf.is_in_check(leaf.side_to_move())) {
                if (ci == 0) return true;
                continue;
            }

            const std::uint64_t lkey = leaf.position_key();
            bool dup = false;
            for (int j = 0; j < valid_k; ++j) {
                if (seen_keys[static_cast<std::size_t>(j)] == lkey) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                if (ci == 0) return true;
                continue;
            }

            const std::int8_t sign = (leaf.side_to_move() == pos.side_to_move()) ? 1 : -1;
            const int leaf_cp = static_cast<int>(sign) * cand.score_cp;
            if (!shogi::encode_sdata(leaf, leaf_cp, 1, static_cast<std::uint16_t>(leaf.ply_count()), game_id,
                                     grp.leaves[valid_k])) {
                if (ci == 0) return true;
                continue;
            }

            seen_keys[static_cast<std::size_t>(valid_k)] = lkey;
            grp.child_scores_cp[valid_k] = static_cast<std::int16_t>(std::clamp(cand.score_cp, -32000, 32000));
            grp.signs[valid_k] = sign;
            std::uint8_t c_to = 0, c_fd = 0, c_act = 0;
            encode_move_policy(cand.move, pos.side_to_move(), c_to, c_fd, c_act);
            grp.child_to_sq[valid_k] = c_to;
            if (valid_k == 0) {
                grp.best_to_sq = c_to;
                grp.best_from_or_drop = c_fd;
                grp.best_piece_action = c_act;
            }
            ++valid_k;
        }

        if (valid_k < 2) return true;
        grp.num_children = static_cast<std::uint8_t>(valid_k);
        if (!shogi::encode_sdata(pos, grp.child_scores_cp[0], 1, static_cast<std::uint16_t>(ply), game_id, grp.root)) {
            return true;
        }
        if (shogi::sdata_mpv_group_valid(grp)) {
            mpv_records_.push_back(grp);
        }
        return true;
    }

    void finish_game(int black_wdl) {
        for (auto& rec : records_) rec.wdl = static_cast<std::uint8_t>(rec.stm == 0 ? black_wdl : 2 - black_wdl);
        for (auto& grp : mpv_records_) {
            grp.root.wdl = static_cast<std::uint8_t>(grp.root.stm == 0 ? black_wdl : 2 - black_wdl);
            for (int k = 0; k < grp.num_children; ++k) {
                auto& lf = grp.leaves[k];
                lf.wdl = static_cast<std::uint8_t>(lf.stm == 0 ? black_wdl : 2 - black_wdl);
            }
        }
        if (black_wdl == 2) totals_.black_wins.fetch_add(1, std::memory_order_relaxed);
        else if (black_wdl == 0) totals_.white_wins.fetch_add(1, std::memory_order_relaxed);
        else totals_.draws.fetch_add(1, std::memory_order_relaxed);

        const auto games = totals_.games.fetch_add(1, std::memory_order_relaxed) + 1;
        if (records_.empty() && mpv_records_.empty()) return;
        std::lock_guard<std::mutex> lock(totals_.out_mutex);
        if (totals_.write_failed.load(std::memory_order_relaxed)) return;

        std::uint64_t after_pos = totals_.positions.load(std::memory_order_relaxed);
        if (totals_.out != nullptr && !records_.empty() && after_pos < cfg_.target_positions) {
            const std::uint64_t take = std::min<std::uint64_t>(records_.size(), cfg_.target_positions - after_pos);
            if (!totals_.out->write(records_.data(), static_cast<std::size_t>(take))) {
                totals_.write_failed.store(true, std::memory_order_relaxed);
                std::cerr << "[datagen] cannot write " << cfg_.output_path << "; stopping\n";
                return;
            }
            for (std::size_t i = 0; i < take; ++i) ++totals_.recorded_buckets[records_[i].bucket];
            after_pos += take;
            totals_.positions.store(after_pos, std::memory_order_relaxed);
        }

        std::uint64_t after_mpv = totals_.mpv_groups.load(std::memory_order_relaxed);
        if (totals_.mpv_out != nullptr && !mpv_records_.empty() && after_mpv < cfg_.target_mpv_groups) {
            const std::uint64_t take = std::min<std::uint64_t>(mpv_records_.size(), cfg_.target_mpv_groups - after_mpv);
            if (!totals_.mpv_out->write(mpv_records_.data(), static_cast<std::size_t>(take))) {
                totals_.write_failed.store(true, std::memory_order_relaxed);
                std::cerr << "[datagen] cannot write " << cfg_.mpv_output_path << "; stopping\n";
                return;
            }
            for (std::size_t i = 0; i < take; ++i) ++totals_.recorded_mpv_buckets[mpv_records_[i].root.bucket];
            after_mpv += take;
            totals_.mpv_groups.store(after_mpv, std::memory_order_relaxed);
        }

        const bool finished_targets =
            (totals_.out == nullptr || after_pos >= cfg_.target_positions) &&
            (totals_.mpv_out == nullptr || after_mpv >= cfg_.target_mpv_groups);
        if (games % 50 == 0 || finished_targets) {
            const double elapsed = std::max(
                1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - totals_.start).count());
            std::cerr << "[datagen] games=" << games;
            if (totals_.out != nullptr) {
                std::cerr << " pos=" << after_pos << "/" << cfg_.target_positions
                          << " (" << std::fixed << std::setprecision(1) << (static_cast<double>(after_pos) / elapsed)
                          << " pos/s)";
            }
            if (totals_.mpv_out != nullptr) {
                std::cerr << " mpv=" << after_mpv << "/" << cfg_.target_mpv_groups
                          << " (" << std::fixed << std::setprecision(1) << (static_cast<double>(after_mpv) / elapsed)
                          << " grp/s)";
            }
            std::cerr << " B/D/W=" << totals_.black_wins.load(std::memory_order_relaxed) << "/"
                      << totals_.draws.load(std::memory_order_relaxed) << "/"
                      << totals_.white_wins.load(std::memory_order_relaxed) << "\n";
        }
    }

    const DatagenConfig& cfg_;
    const std::vector<std::string>& openings_;
    Teacher& teacher_;
    Teacher* opp_teacher_ = nullptr;
    const shogi::Evaluator& evaluator_;
    Totals& totals_;
    int tid_;
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> uniform_{0.0, 1.0};
    shogi::PositionRules rules_;
    std::vector<shogi::SdataRecord> records_;
    std::vector<shogi::SdataMpvGroup> mpv_records_;
};

bool load_openings(const std::string& path, std::vector<std::string>& openings) {
    if (path.empty()) return true;
    std::ifstream in(shogi::path_from_text(path));
    if (!in) {
        std::cerr << "Cannot open opening sfens file: " << path << "\n";
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line[0] != '#') openings.push_back(line);
    }
    std::cerr << "[datagen] loaded " << openings.size() << " opening SFENs\n";
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    DatagenConfig cfg;
    const int parsed = parse_args(argc, argv, cfg);
    if (parsed != 0) {
        print_usage(argv[0]);
        return parsed == 1 ? 0 : 2;
    }
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    if (!cfg.convert_jsonl_path.empty()) {
        shogi::sdata_io::ConvertJsonlOptions opt;
        opt.input_path = cfg.convert_jsonl_path;
        opt.output_path = cfg.output_path;
        opt.append = cfg.append;
        opt.score_limit = cfg.score_limit;
        return shogi::sdata_io::convert_jsonl_to_sdata(opt);
    }

    const bool usi_teacher = !cfg.usi_teacher_path.empty();
#if defined(_WIN32)
    if (usi_teacher) {
        std::cerr << "--usi-teacher is only supported on POSIX systems\n";
        return 1;
    }
#endif

    shogi::Evaluator evaluator;
    if (usi_teacher) {
        std::cerr << "[datagen] USI teacher mode: " << cfg.usi_teacher_path << " threads=" << cfg.threads
                  << " nodes=" << cfg.nodes << "\n";
    } else if (!cfg.eval_file.empty()) {
        std::string error;
        auto model = shogi::NnueModel::load(cfg.eval_file, error);
        if (!model) {
            std::cerr << "Failed to load eval file '" << cfg.eval_file << "': " << error << "\n";
            return 1;
        }
        evaluator.set_nnue_model(std::move(model));
        std::cerr << "[datagen] native mode loaded NNUE: " << cfg.eval_file << "\n";
    } else {
        std::cerr << "[datagen] native mode using default HCE\n";
    }

    shogi::Evaluator opp_evaluator;
    bool has_opp_evaluator = false;
    if (!cfg.opponent_eval_file.empty()) {
        std::string error;
        auto model = shogi::NnueModel::load(cfg.opponent_eval_file, error);
        if (!model) {
            std::cerr << "Failed to load opponent eval file '" << cfg.opponent_eval_file << "': " << error << "\n";
            return 1;
        }
        opp_evaluator.set_nnue_model(std::move(model));
        has_opp_evaluator = true;
        std::cerr << "[datagen] cross-species opponent NNUE: " << cfg.opponent_eval_file << "\n";
    }

    std::vector<std::string> openings;
    if (!load_openings(cfg.opening_sfens_path, openings)) return 1;

    shogi::sdata_io::AlignedBinaryStream<shogi::SdataRecord> out;
    shogi::sdata_io::AlignedBinaryStream<shogi::SdataMpvGroup> mpv_out;
    std::string io_error;
    if (!cfg.output_path.empty() && !out.open(cfg.output_path, cfg.append, io_error)) {
        std::cerr << io_error << "\n";
        return 1;
    }
    if (!cfg.mpv_output_path.empty() && !mpv_out.open(cfg.mpv_output_path, cfg.append, io_error)) {
        std::cerr << io_error << "\n";
        return 1;
    }

    Totals totals;
    totals.out = cfg.output_path.empty() ? nullptr : &out;
    totals.mpv_out = cfg.mpv_output_path.empty() ? nullptr : &mpv_out;
    totals.next_game_id.store(cfg.seed * 1000003ULL + 1ULL);
    totals.start = std::chrono::steady_clock::now();

    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(cfg.threads));
    for (int tid = 0; tid < cfg.threads; ++tid) {
        threads.emplace_back([&, tid] {
            const auto teacher = make_teacher(cfg, evaluator);
            std::unique_ptr<Teacher> opp_teacher = has_opp_evaluator ? make_teacher(cfg, opp_evaluator) : nullptr;
            if (!teacher || (has_opp_evaluator && !opp_teacher)) {
                totals.teacher_failures.fetch_add(1, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lock(totals.out_mutex);
                std::cerr << "[datagen] worker " << tid << " failed to start USI teacher\n";
                return;
            }
            GameWorker(cfg, openings, *teacher, opp_teacher.get(), totals, tid, evaluator).run();
        });
    }
    for (auto& thread : threads) thread.join();
    bool closed = true;
    if (!cfg.output_path.empty() && !out.close(io_error)) {
        std::cerr << io_error << "\n";
        closed = false;
    }
    if (!cfg.mpv_output_path.empty() && !mpv_out.close(io_error)) {
        std::cerr << io_error << "\n";
        closed = false;
    }

    const double elapsed =
        std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - totals.start).count());
    std::cerr << "[datagen] DONE: " << totals.positions.load() << " positions, "
              << totals.mpv_groups.load() << " mpv_groups from " << totals.games.load()
              << " games in " << std::fixed << std::setprecision(2) << elapsed << "s ("
              << (static_cast<double>(totals.positions.load()) / elapsed) << " pos/s, "
              << (static_cast<double>(totals.mpv_groups.load()) / elapsed) << " grp/s)"
              << " softmax_branches=" << totals.softmax_branches.load() << "\n";
    if (!cfg.output_path.empty()) {
        std::cerr << "[datagen] recorded positions by NNUE bucket (0..7):";
        for (const auto count : totals.recorded_buckets) std::cerr << " " << count;
        std::cerr << "\n";
    }
    if (!cfg.mpv_output_path.empty()) {
        std::cerr << "[datagen] recorded mpv_groups by NNUE bucket (0..7):";
        for (const auto count : totals.recorded_mpv_buckets) std::cerr << " " << count;
        std::cerr << "\n";
    }
    if (!closed || totals.write_failed.load()) return 1;
    if (const int failures = totals.teacher_failures.load(); failures > 0) {
        std::cerr << "[datagen] FAILED: " << failures << " worker(s) lost their USI teacher; "
                  << "the output holds only games finished before that\n";
        return 1;
    }
    return 0;
}

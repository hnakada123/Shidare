// NNUE 学習用の .sdata を自己対局で作る。
//   教師（Teacher）: 内蔵の探索（既定）か、--usi-teacher で指定した外部 USI エンジン
//   対局: 開始局面 → ランダムな数手 → 教師の手で終局・判定まで指し、静かな局面を記録する
//   --convert-jsonl: 外部で作った JSONL の教師データを .sdata に変換して終わる

#include "evaluation.h"
#include "nnue.h"
#include "percolation.h"
#include "position.h"
#include "sdata_encode.h"
#include "search.h"
#include "search_params.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

struct DatagenConfig {
    std::string output_path;
    std::string eval_file;
    std::string opponent_eval_file;
    std::string rg_sidecar_path;
    std::string pinn_sidecar_path;
    std::string tempo_sidecar_path;
    std::string midgraph_sidecar_path;
    std::string extract_midgraph_in;
    double tempo_prob = 0.45;
    std::string opening_sfens_path;
    std::string convert_jsonl_path;
    std::string usi_teacher_path;
    std::vector<std::pair<std::string, std::string>> usi_options;
    bool append = false;
    std::uint64_t target_positions = 100000;
    int threads = 8;
    std::uint64_t nodes = 5000;
    int max_depth = 12;
    int usi_depth = 0;  // > 0 なら --usi-teacher に "go nodes N" ではなく "go depth D" を送る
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
    double record_prob = 1.0;
    std::optional<double> endgame_record_prob;
    int max_qsearch_gap = 0;
    bool endgame_mate_probe = false;
    // 科学理論 datagen オプション（既定はすべて無効で既存動作と完全一致）
    double free_energy_temp = 0.0;     // #5: >0 なら MultiPV=4 から自由エネルギー F=U+λT ln Σ exp((v-vmax)/T)
    int immune_clone_gap = 0;          // #6: >0 なら |score - static_eval| >= gap の抗原局面でクローン超変異
    int immune_clones = 2;             // #6: 1抗原あたりのクローン分岐数
    std::uint64_t seed = 20260101ULL;
};

// ---------------------------------------------------------------------------
// コマンドライン

struct OptionSpec {
    const char* name;
    const char* value;  // 値を取らないフラグなら nullptr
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
        {"--rg-sidecar", "PATH", "Write int16 shallow/static eval sidecar aligned with .sdata (for RG beta head)",
         set_string(&DatagenConfig::rg_sidecar_path)},
        {"--pinn-sidecar", "PATH", "Write float[2] king percolation conductance sidecar aligned with .sdata",
         set_string(&DatagenConfig::pinn_sidecar_path)},
        {"--tempo-sidecar", "PATH", "Write int16 opposite-STM score sidecar (-32768=skip) for no-arbitrage tempo training",
         set_string(&DatagenConfig::tempo_sidecar_path)},
        {"--tempo-prob", "P", "Probability of opposite-STM tempo search on midgame records (default 0.45)",
         set_value(&DatagenConfig::tempo_prob, [](const std::string& t) { return std::clamp(std::stod(t), 0.0, 1.0); })},
        {"--midgraph-sidecar", "PATH", "Write float[4] midgame graph invariants sidecar aligned with .sdata",
         set_string(&DatagenConfig::midgraph_sidecar_path)},
        {"--extract-midgraph-in", "PATH", "Offline mode: read existing .sdata and write float[4] midgraph sidecar to --output",
         set_string(&DatagenConfig::extract_midgraph_in)},
        {"--free-energy-temp", "T", "Helmholtz free-energy teacher temperature in cp via MultiPV=4 (0 disables)",
         set_value(&DatagenConfig::free_energy_temp, [](const std::string& t) { return std::max(0.0, std::stod(t)); })},
        {"--immune-clone-gap", "CP", "Trigger clonal somatic-hypermutation branches when |score-static|>=CP (0 disables)",
         set_int_at_least(&DatagenConfig::immune_clone_gap, 0)},
        {"--immune-clones", "K", "Clonal mutation branches per detected antigen position (default 2)",
         set_int_at_least(&DatagenConfig::immune_clones, 1)},
        {"--usi-teacher", "PATH", "External USI engine as teacher (POSIX only)",
         set_string(&DatagenConfig::usi_teacher_path)},
        {"--usi-option", "NAME=VALUE", "Extra USI option for --usi-teacher (repeatable)",
         [](DatagenConfig& cfg, const std::string& text) {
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
        {"--endgame-mate-probe", nullptr, "Enable the native teacher's UseEndgameMateProbe search option",
         [](DatagenConfig& cfg, const std::string&) { return cfg.endgame_mate_probe = true; }},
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

// 0: 成功、1: --help、2: 引数の誤り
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
    if (cfg.output_path.empty()) return 2;
    if ((cfg.max_qsearch_gap > 0 || cfg.endgame_mate_probe || !cfg.opponent_eval_file.empty() ||
         cfg.free_energy_temp > 0.0 || cfg.immune_clone_gap > 0 || !cfg.tempo_sidecar_path.empty()) &&
        !cfg.usi_teacher_path.empty()) {
        std::cerr << "Native-only options cannot be combined with --usi-teacher\n";
        return 2;
    }
    cfg.max_random_plies = std::max(cfg.max_random_plies, cfg.min_random_plies);
    return 0;
}

// ---------------------------------------------------------------------------
// 教師

// 教師が 1 局面について返したもの。手がなければ terminal がその理由（不明なら手番側の負け）。
struct TeacherResult {
    bool has_move = false;
    shogi::Move move;
    int score_cp = 0;          // 手番側から見た値
    int label_score_cp = 0;    // 記録用スコア（自由エネルギー有効時は F = U + λTS、通常は score_cp と同じ）
    bool has_label_score = false;
    bool exact = false;        // 局面の評価としての値
    bool decisive = false;     // 詰み・宣言勝ちなど勝敗が決まった値
    shogi::TerminalStatus terminal;
};

class Teacher {
public:
    virtual ~Teacher() = default;
    virtual void new_game() = 0;
    // quick は開始局面の確認に使う浅い探索。position_command は同じ局面の USI の position コマンド。
    virtual TeacherResult analyze(const shogi::Position& position, const std::string& position_command,
                                  bool quick) = 0;
    // 教師が使えなくなった（外部エンジンが終了した・書き込めない）。以後の結果は対局の判定に使えない。
    virtual bool failed() const { return false; }
};

#if !defined(_WIN32)
// 外部エンジンが返す "score cp N" の N。読めなければ nullopt。巨大な値は符号反転や abs で
// あふれないよう丸める（記録の上限 --score-limit よりずっと大きいので、記録されないことは変わらない）。
// 外部エンジンを教師にする UsiTeacher（POSIX のみ）だけが使う。
std::optional<int> parse_score_cp(const char* text) {
    constexpr long long kBound = 1000000;
    char* end = nullptr;
    const long long value = std::strtoll(text, &end, 10);
    if (end == text) return std::nullopt;
    return static_cast<int>(std::clamp(value, -kBound, kBound));
}
#endif

class NativeTeacher final : public Teacher {
public:
    NativeTeacher(const shogi::Evaluator& evaluator, const DatagenConfig& cfg)
        : search_(evaluator), verify_scores_(cfg.max_qsearch_gap > 0), fe_temp_(cfg.free_energy_temp) {
        search_.set_private_hash_mb(cfg.hash_mb);
        play_.threads = 1;
        play_.node_limit = cfg.nodes;
        play_.max_depth = cfg.max_depth;
        play_.use_endgame_mate_probe = cfg.endgame_mate_probe;
        if (fe_temp_ > 0.0) play_.multi_pv = 4;
        quick_.threads = 1;
        quick_.node_limit = std::min<std::uint64_t>(cfg.nodes, 1500);
        quick_.max_depth = 5;
    }

    void new_game() override { search_.clear_learning(); }

    TeacherResult analyze(const shogi::Position& position, const std::string&, bool quick) override {
        stop_.store(false, std::memory_order_relaxed);
        std::array<int, 4> mpv_scores{};
        int mpv_depth = -1;
        int mpv_count = 0;
        const bool collect_fe = (!quick && fe_temp_ > 0.0);
        const auto found = search_.find_best_move(position, quick ? quick_ : play_, stop_,
                                                  [&](const shogi::SearchInfo& info) {
            if (!collect_fe || !info.has_score || info.multipv < 1 || info.multipv > 4) return;
            if (info.depth > mpv_depth) {
                mpv_depth = info.depth;
                mpv_count = 0;
            }
            if (info.depth == mpv_depth) {
                mpv_scores[static_cast<std::size_t>(info.multipv - 1)] = info.score_cp;
                mpv_count = std::max(mpv_count, info.multipv);
            }
        });
        TeacherResult result;
        result.has_move = found.has_best_move;
        result.move = found.best_move;
        result.score_cp = found.score_cp;
        result.label_score_cp = found.score_cp;
        result.decisive = shogi::Search::is_decisive_score(found.score_cp);
        // 予算切れで最初の深さも完了しなかった場合の仮の値は静止探索との比較に使えない。
        result.exact = result.has_move && !result.decisive && (!verify_scores_ || found.completed_depth > 0);
        result.terminal = found.terminal;
        if (collect_fe && result.exact && mpv_count >= 2) {
            int vmax = mpv_scores[0];
            for (int i = 1; i < mpv_count; ++i) vmax = std::max(vmax, mpv_scores[i]);
            if (std::abs(vmax) < shogi::kDecisiveThreshold) {
                double z = 0.0;
                for (int i = 0; i < mpv_count; ++i) {
                    if (std::abs(mpv_scores[i]) >= shogi::kDecisiveThreshold) continue;
                    const double diff = static_cast<double>(mpv_scores[i] - vmax) / fe_temp_;
                    if (diff > -12.0) z += std::exp(diff);
                }
                if (z > 0.0) {
                    // 統計力学のヘルムホルツ自由エネルギー F = U + λ * T * ln(Z/K):
                    // 手広い局面（複数候補が僅差）を高く、孤立した1本道（評価ノイズの恐れ）を割り引く。
                    const double entropy_shift = 0.35 * fe_temp_ * std::log(z / static_cast<double>(mpv_count));
                    result.label_score_cp = std::clamp(
                        static_cast<int>(std::lround(static_cast<double>(vmax) + entropy_shift)),
                        -shogi::kDecisiveThreshold + 1, shogi::kDecisiveThreshold - 1);
                    result.has_label_score = true;
                }
            }
        }
        return result;
    }

private:
    shogi::Search search_;
    bool verify_scores_;
    double fe_temp_ = 0.0;
    shogi::SearchOptions play_;
    shogi::SearchOptions quick_;
    std::atomic_bool stop_{false};
};

#if !defined(_WIN32)
// 子プロセスとして動かす USI エンジン。
class UsiTeacher final : public Teacher {
public:
    explicit UsiTeacher(const DatagenConfig& cfg) : cfg_(cfg) {}
    ~UsiTeacher() override { close_process(); }
    UsiTeacher(const UsiTeacher&) = delete;
    UsiTeacher& operator=(const UsiTeacher&) = delete;

    bool start() {
        int in_pipe[2]{-1, -1};
        int out_pipe[2]{-1, -1};
        // 他のワーカーが同時に起動する教師へパイプの端が漏れると、相手が終了しても EOF にならない。
        // close-on-exec にして、各子プロセスには自分の標準入出力だけを渡す（dup2 先は継承される）。
        const auto close_all = [&]() {
            for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1]}) {
                if (fd >= 0) close(fd);
            }
        };
        if (!make_cloexec_pipe(in_pipe) || !make_cloexec_pipe(out_pipe)) {
            close_all();
            return false;
        }
        const pid_t pid = fork();
        if (pid < 0) {
            close_all();
            return false;
        }
        if (pid == 0) {
            dup2(in_pipe[0], STDIN_FILENO);
            dup2(out_pipe[1], STDOUT_FILENO);
            close(in_pipe[0]);
            close(in_pipe[1]);
            close(out_pipe[0]);
            close(out_pipe[1]);
            execl(cfg_.usi_teacher_path.c_str(), cfg_.usi_teacher_path.c_str(), nullptr);
            _exit(127);
        }
        close(in_pipe[0]);
        close(out_pipe[1]);
        pid_ = pid;
        to_child_ = fdopen(in_pipe[1], "w");
        from_child_ = fdopen(out_pipe[0], "r");
        if (!to_child_ || !from_child_) return false;

        send("usi");
        std::string line;
        bool has_usi_hash = false;
        bool has_hash = false;
        bool has_book_file = false;
        bool has_own_book = false;
        while (read_line(line)) {
            if (line.find("option name USI_Hash ") == 0) has_usi_hash = true;
            if (line.find("option name Hash ") == 0) has_hash = true;
            if (line.find("option name BookFile ") == 0) has_book_file = true;
            if (line.find("option name USI_OwnBook ") == 0) has_own_book = true;
            if (line == "usiok") break;
        }
        send("setoption name Threads value 1");
        if (has_hash) send("setoption name Hash value " + std::to_string(cfg_.hash_mb));
        else if (has_usi_hash) send("setoption name USI_Hash value " + std::to_string(cfg_.hash_mb));
        if (has_own_book) send("setoption name USI_OwnBook value false");
        if (has_book_file) send("setoption name BookFile value no_book");
        send("setoption name EnteringKingRule value CSARule24");
        send("setoption name ResignValue value 99999");
        send("setoption name MaxMovesToDraw value 0");
        for (const auto& [name, value] : cfg_.usi_options) send("setoption name " + name + " value " + value);
        return wait_ready() && !failed_;
    }

    void new_game() override {
        send("usinewgame");
        wait_ready();
    }

    bool failed() const override { return failed_; }

    TeacherResult analyze(const shogi::Position& position, const std::string& position_command,
                          bool quick) override {
        TeacherResult result;
        send(position_command);
        if (cfg_.usi_depth > 0) {
            send("go depth " + std::to_string(quick ? std::min(cfg_.usi_depth, 5) : cfg_.usi_depth));
        } else {
            send("go nodes " + std::to_string(quick ? std::min<std::uint64_t>(cfg_.nodes, 1500) : cfg_.nodes));
        }
        std::string best;
        std::string line;
        bool answered = false;
        while (!answered && read_line(line)) {
            if (line.rfind("info ", 0) == 0) {
                if (line.find("lowerbound") != std::string::npos || line.find("upperbound") != std::string::npos) {
                    continue;
                }
                if (const auto cp = line.find(" score cp "); cp != std::string::npos) {
                    if (const auto value = parse_score_cp(line.c_str() + cp + 10)) {
                        result.score_cp = *value;
                        result.exact = true;
                        result.decisive = false;
                    }
                } else if (const auto mate = line.find(" score mate "); mate != std::string::npos) {
                    result.score_cp = line[mate + 12] == '-' ? -kMateScoreCp : kMateScoreCp;
                    result.exact = false;
                    result.decisive = true;
                }
            } else if (line.rfind("bestmove ", 0) == 0) {
                std::istringstream fields(line);
                std::string token;
                fields >> token >> best;
                answered = true;
            }
        }
        if (!answered) return TeacherResult{};  // エンジンが終了した: 呼び出し側が failed() で打ち切る
        if (best == "win") {
            result.terminal = {shogi::TerminalOutcome::Win, shogi::TerminalReason::DeclarationWin};
        } else if (best.empty() || best == "resign") {
            result.terminal.outcome = shogi::TerminalOutcome::Loss;
        } else if (const auto move = position.parse_usi_move(best)) {
            result.has_move = true;
            result.move = *move;
        }
        return result;
    }

private:
    // "score mate" を記録しない決着の値として扱うときの大きさ
    static constexpr int kMateScoreCp = 29000;

    bool wait_ready() {
        send("isready");
        std::string line;
        while (read_line(line)) {
            if (line == "readyok") return true;
        }
        return false;
    }

    void send(const std::string& command) {
        if (!to_child_ || failed_) return;
        // 終了したエンジンへの書き込みは EPIPE になる（SIGPIPE は main で無視している）。
        if (std::fputs(command.c_str(), to_child_) == EOF || std::fputc('\n', to_child_) == EOF ||
            std::fflush(to_child_) != 0) {
            failed_ = true;
        }
    }

    bool read_line(std::string& out) {
        if (!from_child_ || failed_) return false;
        out.clear();
        char buf[1024];
        while (std::fgets(buf, sizeof(buf), from_child_)) {
            out.append(buf);
            if (!out.empty() && out.back() == '\n') {
                while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
                return true;
            }
        }
        // 出力の終わり: エンジンが終了した。途中までの行は使わない。
        failed_ = true;
        return false;
    }

    static bool make_cloexec_pipe(int fds[2]) {
#if defined(__linux__)
        return pipe2(fds, O_CLOEXEC) == 0;
#else
        if (pipe(fds) != 0) return false;
        return fcntl(fds[0], F_SETFD, FD_CLOEXEC) == 0 && fcntl(fds[1], F_SETFD, FD_CLOEXEC) == 0;
#endif
    }

    void close_process() {
        if (to_child_) {
            send("quit");
            std::fclose(to_child_);
            to_child_ = nullptr;
        }
        if (from_child_) {
            std::fclose(from_child_);
            from_child_ = nullptr;
        }
        if (pid_ > 0) {
            int status = 0;
            waitpid(pid_, &status, 0);
            pid_ = -1;
        }
    }

    const DatagenConfig& cfg_;
    pid_t pid_ = -1;
    FILE* to_child_ = nullptr;
    FILE* from_child_ = nullptr;
    bool failed_ = false;
};
#endif

std::unique_ptr<Teacher> make_teacher(const DatagenConfig& cfg, const shogi::Evaluator& evaluator) {
    if (cfg.usi_teacher_path.empty()) return std::make_unique<NativeTeacher>(evaluator, cfg);
#if !defined(_WIN32)
    auto teacher = std::make_unique<UsiTeacher>(cfg);
    if (!teacher->start()) return nullptr;
    return teacher;
#else
    return nullptr;
#endif
}

// ---------------------------------------------------------------------------
// 対局

// 対局中の局面と、それを教師に伝える USI の position コマンド。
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

// 先手から見た勝敗（0=負, 1=分, 2=勝）。status は stm 側から見た終局。
int black_wdl_of(const shogi::TerminalStatus& status, shogi::Color stm) {
    const bool black = stm == shogi::Color::Black;
    switch (status.outcome) {
        case shogi::TerminalOutcome::Win: return black ? 2 : 0;
        case shogi::TerminalOutcome::Loss: return black ? 0 : 2;
        default: return 1;
    }
}

// 評価値が続けて一方に大きく傾いたら勝ち、終盤に互角が続いたら引き分けとする。
class Adjudicator {
public:
    explicit Adjudicator(const DatagenConfig& cfg) : cfg_(cfg) {}

    // 判定がついたら先手から見た勝敗を返す。
    std::optional<int> observe(int black_score, int ply, int stm_score) {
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

// 出力の .sdata。バッファを通さず記録単位で書く（open_output を参照）。
struct FileCloser {
    void operator()(std::FILE* file) const {
        if (file) std::fclose(file);
    }
};
using OutputFile = std::unique_ptr<std::FILE, FileCloser>;

bool write_records(std::FILE* out, const shogi::SdataRecord* records, std::size_t count) {
    return count == 0 || std::fwrite(records, sizeof(shogi::SdataRecord), count, out) == count;
}

struct Totals {
    std::mutex out_mutex;
    std::FILE* out = nullptr;
    std::FILE* rg_out = nullptr;
    std::FILE* pinn_out = nullptr;
    std::FILE* tempo_out = nullptr;
    std::FILE* midgraph_out = nullptr;
    std::atomic_bool write_failed{false};
    std::atomic<int> teacher_failures{0};
    std::atomic<std::uint64_t> positions{0};
    std::atomic<std::uint64_t> games{0};
    std::atomic<std::uint64_t> immune_antigens{0};
    std::atomic<std::uint64_t> immune_clones_recorded{0};
    std::atomic<std::uint64_t> black_wins{0};
    std::atomic<std::uint64_t> draws{0};
    std::atomic<std::uint64_t> white_wins{0};
    std::atomic<std::uint64_t> next_game_id{0};
    std::array<std::uint64_t, shogi::kNnueV3Buckets> recorded_buckets{};
    std::chrono::steady_clock::time_point start;
};

std::array<float, 4> compute_midgraph_invariants(const shogi::Position& pos) {
    using namespace shogi;
    const Color stm = pos.side_to_move();
    const Color opp = opposite(stm);
    const Bitboard occ = pos.occupied();
    const int k_stm = pos.find_king(stm);
    const int k_opp = pos.find_king(opp);

    // 1. Central control balance on ranks 4..6 (rows 3..5, squares 27..53)
    int central_diff = 0;
    for (int sq = 27; sq < 54; ++sq) {
        central_diff += pos.attackers_to(sq, stm, occ).count() - pos.attackers_to(sq, opp, occ).count();
    }

    // 2. Non-king-box hanging/overloaded pieces, 3. Major piece mobility, 4. Idle back-rank pieces
    constexpr std::uint64_t kBlackCampLo = (1ULL << 27) - 1ULL;  // rows 0..2 (White camp / Black promo)
    constexpr std::uint64_t kWhiteCampLo = ~((1ULL << 54) - 1ULL);
    const Bitboard black_promo_zone(kBlackCampLo, 0ULL);
    const Bitboard white_promo_zone(kWhiteCampLo, Bitboard::kHiMask);
    constexpr std::uint64_t kMidLo = ((1ULL << 27) - 1ULL) << 27;
    const Bitboard b_active_zone(kBlackCampLo | kMidLo, 0ULL);
    const Bitboard w_active_zone(kMidLo | kWhiteCampLo, Bitboard::kHiMask);

    float overload[2] = {0.0f, 0.0f};
    int major_mob[2] = {0, 0};
    int idle_cnt[2] = {0, 0};

    Bitboard rem = occ;
    while (rem.any()) {
        const int sq = rem.pop_lsb();
        const int p = pos.piece_at(sq);
        const Color owner = piece_color(p);
        const PieceType pt = piece_type(p);
        if (pt == PieceType::King) continue;
        const int oi = (owner == stm) ? 0 : 1;
        const int own_king = (owner == stm) ? k_stm : k_opp;
        const int r = sq / kBoardSize;
        const int c = sq % kBoardSize;
        const bool in_king_box = (own_king >= 0) &&
            (std::abs(r - own_king / kBoardSize) <= 1 && std::abs(c - own_king % kBoardSize) <= 1);
        if (!in_king_box) {
            const int atk = pos.attackers_to(sq, opposite(owner), occ).count();
            const int def = pos.attackers_to(sq, owner, occ).count();
            if (atk > def) {
                float w = 1.0f;
                if (pt == PieceType::Bishop || pt == PieceType::Rook || pt == PieceType::Horse || pt == PieceType::Dragon) w = 3.0f;
                else if (pt == PieceType::Silver || pt == PieceType::Gold || is_promoted(pt)) w = 2.0f;
                overload[oi] += w;
            }
        }
        if (pt == PieceType::Bishop || pt == PieceType::Rook || pt == PieceType::Horse || pt == PieceType::Dragon) {
            const Bitboard att = pos.attacks_from(sq, pt, owner, occ) & ~pos.color_bb(owner);
            const Bitboard enemy_zone = (owner == Color::Black) ? black_promo_zone : white_promo_zone;
            major_mob[oi] += att.count() + (att & enemy_zone).count();
        }
        if (pt == PieceType::Knight || pt == PieceType::Silver || pt == PieceType::Gold ||
            pt == PieceType::Bishop || pt == PieceType::Rook) {
            const bool back2 = (owner == Color::Black) ? (r >= 7) : (r <= 1);
            if (back2) {
                const Bitboard active_zone = (owner == Color::Black) ? b_active_zone : w_active_zone;
                if ((pos.attacks_from(sq, pt, owner, occ) & active_zone).none() &&
                    pos.attackers_to(sq, owner, occ).count() <= 1) {
                    ++idle_cnt[oi];
                }
            }
        }
    }

    return {
        std::clamp(static_cast<float>(central_diff) / 18.0f, -3.0f, 3.0f),
        std::clamp((overload[1] - overload[0]) / 4.0f, -3.0f, 3.0f),
        std::clamp(static_cast<float>(major_mob[0] - major_mob[1]) / 14.0f, -3.0f, 3.0f),
        std::clamp(static_cast<float>(idle_cnt[1] - idle_cnt[0]) / 3.0f, -3.0f, 3.0f),
    };
}

bool sdata_to_position(const shogi::SdataRecord& rec, shogi::Position& out_pos) {
    using namespace shogi;
    std::array<int, kSquareCount> board{};
    const int n = std::min<int>(rec.piece_count, 40);
    for (int i = 0; i < n; ++i) {
        const int sq = static_cast<int>(rec.pieces[i] >> 5);
        const int code = static_cast<int>(rec.pieces[i] & 31);
        if (sq >= 0 && sq < kSquareCount && code >= 1 && code <= 28) {
            board[static_cast<std::size_t>(sq)] = (code <= 14) ? code : -(code - 14);
        }
    }
    static constexpr const char* kBlackPiece[15] = {
        "", "P", "L", "N", "S", "G", "B", "R", "K", "+P", "+L", "+N", "+S", "+B", "+R"};
    static constexpr const char* kWhitePiece[15] = {
        "", "p", "l", "n", "s", "g", "b", "r", "k", "+p", "+l", "+n", "+s", "+b", "+r"};
    std::string sfen;
    sfen.reserve(128);
    for (int r = 0; r < kBoardSize; ++r) {
        if (r) sfen.push_back('/');
        int empty = 0;
        for (int c = 0; c < kBoardSize; ++c) {
            const int p = board[static_cast<std::size_t>(r * kBoardSize + c)];
            if (p == 0) {
                ++empty;
            } else {
                if (empty) { sfen.push_back(static_cast<char>('0' + empty)); empty = 0; }
                sfen += (p > 0) ? kBlackPiece[p] : kWhitePiece[-p];
            }
        }
        if (empty) sfen.push_back(static_cast<char>('0' + empty));
    }
    sfen += (rec.stm == 0) ? " b " : " w ";
    static constexpr char kHandChar[2][7] = {
        {'P', 'L', 'N', 'S', 'G', 'B', 'R'},
        {'p', 'l', 'n', 's', 'g', 'b', 'r'},
    };
    std::string hand;
    for (int c = 0; c < 2; ++c) {
        for (int t = 6; t >= 0; --t) {
            const int cnt = rec.hands[c][t];
            if (cnt > 1) hand += std::to_string(cnt);
            if (cnt >= 1) hand.push_back(kHandChar[c][t]);
        }
    }
    sfen += hand.empty() ? "-" : hand;
    sfen += " 1";
    return out_pos.set_sfen(sfen);
}

int extract_midgraph_sidecar(const DatagenConfig& cfg) {
    std::ifstream in(cfg.extract_midgraph_in, std::ios::binary | std::ios::ate);
    if (!in) {
        std::cerr << "Cannot open input .sdata: " << cfg.extract_midgraph_in << "\n";
        return 1;
    }
    const std::size_t byte_size = static_cast<std::size_t>(in.tellg());
    if (byte_size == 0 || byte_size % sizeof(shogi::SdataRecord) != 0) {
        std::cerr << "Invalid .sdata size: " << byte_size << "\n";
        return 1;
    }
    const std::size_t n = byte_size / sizeof(shogi::SdataRecord);
    in.seekg(0);
    std::vector<shogi::SdataRecord> recs(n);
    if (!in.read(reinterpret_cast<char*>(recs.data()), static_cast<std::streamsize>(byte_size))) {
        std::cerr << "Failed reading .sdata\n";
        return 1;
    }
    std::vector<std::array<float, 4>> out(n);
    const auto t0 = std::chrono::steady_clock::now();
    const int nthreads = std::max(1, cfg.threads);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        const std::size_t begin = (n * static_cast<std::size_t>(t)) / static_cast<std::size_t>(nthreads);
        const std::size_t end = (n * static_cast<std::size_t>(t + 1)) / static_cast<std::size_t>(nthreads);
        workers.emplace_back([&, begin, end] {
            shogi::Position pos;
            for (std::size_t i = begin; i < end; ++i) {
                if (sdata_to_position(recs[i], pos)) {
                    out[i] = compute_midgraph_invariants(pos);
                } else {
                    out[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    OutputFile fp(std::fopen(cfg.output_path.c_str(), "wb"));
    if (!fp || std::fwrite(out.data(), sizeof(std::array<float, 4>), n, fp.get()) != n ||
        std::fclose(fp.release()) != 0) {
        std::cerr << "Cannot write midgraph sidecar: " << cfg.output_path << "\n";
        return 1;
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "[extract-midgraph] wrote " << n << " x float[4] in " << std::fixed << std::setprecision(2)
              << dt << "s -> " << cfg.output_path << "\n";
    return 0;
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
        if (cfg.max_qsearch_gap > 0) {
            // 記録用の静止探索は、指し手を選ぶ教師の置換表や履歴を更新しない。
            quiet_search_ = std::make_unique<shogi::Search>(evaluator);
            quiet_search_->set_private_hash_mb(1);
        }
        if (!cfg.tempo_sidecar_path.empty()) {
            tempo_search_ = std::make_unique<shogi::Search>(evaluator);
            tempo_search_->set_private_hash_mb(std::min<std::size_t>(cfg.hash_mb, 4));
            tempo_opts_.threads = 1;
            tempo_opts_.node_limit = std::max<std::uint64_t>(2000, cfg.nodes / 2);
            tempo_opts_.max_depth = cfg.max_depth;
        }
        records_.reserve(256);
        rg_records_.reserve(256);
        pinn_records_.reserve(256);
        tempo_records_.reserve(256);
        midgraph_records_.reserve(256);
    }

    void run() {
        while (totals_.positions.load(std::memory_order_relaxed) < cfg_.target_positions &&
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
            // 教師が途中で使えなくなった対局は、勝敗も局面も信用できないので記録しない。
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
    // 開始局面からランダムに数手進め、教師の浅い探索で互角に近い局面を選ぶ（8 回まで）。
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
            const int random_plies = cfg_.min_random_plies + static_cast<int>(rng_() % static_cast<std::uint64_t>(span));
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

    // 終局・判定まで指し、先手から見た勝敗を返す。記録する局面は records_ に集める。
    int play(shogi::Position& pos, GameLine& line, std::uint64_t game_id) {
        records_.clear();
        rg_records_.clear();
        pinn_records_.clear();
        tempo_records_.clear();
        midgraph_records_.clear();
        antigens_in_game_ = 0;
        const bool swap_species = (opp_teacher_ != nullptr) && ((game_id & 1ULL) != 0ULL);
        Adjudicator adjudicator(cfg_);
        for (int ply = 0; ply < cfg_.max_plies; ++ply) {
            const auto terminal = pos.terminal_status();
            if (terminal.is_terminal()) return black_wdl_of(terminal, pos.side_to_move());

            const bool use_opp = (opp_teacher_ != nullptr) &&
                                 ((pos.side_to_move() == shogi::Color::White) != swap_species);
            Teacher& active_teacher = use_opp ? *opp_teacher_ : teacher_;
            const auto result = active_teacher.analyze(pos, line.command(), false);
            if (active_teacher.failed()) return 1;  // run() が対局ごと捨てる
            if (!result.has_move) {
                // 手がなく終局の理由も分からなければ、手番側の負けとする。
                return result.terminal.is_terminal()
                    ? black_wdl_of(result.terminal, pos.side_to_move())
                    : black_wdl_of({shogi::TerminalOutcome::Loss, shogi::TerminalReason::None},
                                   pos.side_to_move());
            }

            shogi::Move played = result.move;
            bool random_move = false;
            if (cfg_.random_move_prob > 0.0 && pos.ply_count() < cfg_.min_record_ply &&
                !pos.is_in_check(pos.side_to_move()) && uniform_(rng_) < cfg_.random_move_prob) {
                const auto legal = pos.generate_legal_moves();
                if (!legal.empty()) {
                    played = legal[rng_() % legal.size()];
                    random_move = true;
                }
            }
            if (!random_move) record(pos, result, game_id, /*allow_clone=*/true);

            if (result.exact || result.decisive) {
                const int black_score = pos.side_to_move() == shogi::Color::Black ? result.score_cp : -result.score_cp;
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

    // 王手がかかっていない、静かな手（駒取り・成り・王手以外）が最善の局面だけを記録する。
    void record(const shogi::Position& pos, const TeacherResult& result, std::uint64_t game_id, bool allow_clone) {
        const shogi::Move& best = result.move;
        const bool tactical = (!best.drop && pos.piece_at(best.to) != 0) || best.promote || pos.gives_check(best);
        const int label_cp = result.has_label_score ? result.label_score_cp : result.score_cp;
        if (!result.exact || result.decisive || pos.ply_count() < cfg_.min_record_ply ||
            pos.is_in_check(pos.side_to_move()) || tactical || std::abs(label_cp) > cfg_.score_limit) {
            return;
        }
        const int static_cp = (totals_.rg_out != nullptr || cfg_.immune_clone_gap > 0)
            ? evaluator_.evaluate(pos) : 0;
        const bool is_antigen = allow_clone && cfg_.immune_clone_gap > 0 && antigens_in_game_ < 6 &&
                                std::abs(result.score_cp - static_cp) >= cfg_.immune_clone_gap;

        double probability = cfg_.record_prob;
        if (cfg_.endgame_record_prob && shogi::nnue_features::v3_bucket_of(pos) >= 6) {
            probability = *cfg_.endgame_record_prob;
        }
        // 適応免疫: 抗原（NNUE盲点）と判定した局面はサンプリング間引きせず確実に捕捉する。
        if (!is_antigen && probability < 1.0 && uniform_(rng_) >= probability) return;
        if (quiet_search_) {
            shogi::SearchOptions limits;
            limits.node_limit = 512;
            std::atomic_bool stop{false};
            const auto quiet = quiet_search_->qsearch_leaf(pos, limits, stop);
            if (!quiet.complete || std::abs(quiet.score_cp - result.score_cp) > cfg_.max_qsearch_gap) return;
        }
        shogi::SdataRecord rec;
        if (shogi::encode_sdata(pos, label_cp, 1, static_cast<std::uint16_t>(pos.ply_count()), game_id, rec)) {
            records_.push_back(rec);
            if (totals_.rg_out != nullptr) {
                rg_records_.push_back(static_cast<std::int16_t>(std::clamp(static_cp, -32000, 32000)));
            }
            if (totals_.pinn_out != nullptr) {
                const shogi::Color stm = pos.side_to_move();
                const float g_atk = shogi::percolation::compute_effective_conductance(pos, shogi::opposite(stm));
                const float g_def = shogi::percolation::compute_effective_conductance(pos, stm);
                pinn_records_.push_back({g_atk, g_def});
            }
            if (totals_.tempo_out != nullptr) {
                std::int16_t opp_sc = -32768;
                if (tempo_search_ && pos.ply_count() >= 18 && pos.ply_count() <= 115 &&
                    !pos.is_in_check(shogi::opposite(pos.side_to_move())) &&
                    uniform_(rng_) < cfg_.tempo_prob) {
                    shogi::Position flipped = pos;
                    flipped.make_search_null_move();
                    std::atomic_bool stop_t{false};
                    const auto tres = tempo_search_->find_best_move(
                        flipped, tempo_opts_, stop_t, [](const shogi::SearchInfo&) {});
                    if (tres.has_best_move && !tres.terminal.is_terminal() &&
                        std::abs(tres.score_cp) <= cfg_.score_limit) {
                        opp_sc = static_cast<std::int16_t>(std::clamp(tres.score_cp, -30000, 30000));
                    }
                }
                tempo_records_.push_back(opp_sc);
            }
            if (totals_.midgraph_out != nullptr) {
                midgraph_records_.push_back(compute_midgraph_invariants(pos));
            }
        }

        // 適応免疫クローン増殖・体細胞超変異: 盲点抗原の近傍局面を強制分岐・深掘りして面で潰す。
        if (is_antigen) {
            ++antigens_in_game_;
            totals_.immune_antigens.fetch_add(1, std::memory_order_relaxed);
            auto legal = pos.generate_search_legal_moves();
            std::shuffle(legal.begin(), legal.end(), rng_);
            int spawned = 0;
            for (const shogi::Move& mut : legal) {
                if (spawned >= cfg_.immune_clones) break;
                if (mut == best) continue;
                shogi::Position child = pos;
                if (!child.do_move(mut) || child.terminal_status().is_terminal()) continue;
                if (child.is_in_check(child.side_to_move())) continue;
                const auto mut_res = teacher_.analyze(child, "", false);
                if (teacher_.failed()) break;
                const std::size_t before = records_.size();
                record(child, mut_res, game_id, /*allow_clone=*/false);
                if (records_.size() > before) {
                    totals_.immune_clones_recorded.fetch_add(1, std::memory_order_relaxed);
                }
                ++spawned;
            }
        }
    }

    void finish_game(int black_wdl) {
        for (auto& rec : records_) rec.wdl = static_cast<std::uint8_t>(rec.stm == 0 ? black_wdl : 2 - black_wdl);
        if (black_wdl == 2) totals_.black_wins.fetch_add(1, std::memory_order_relaxed);
        else if (black_wdl == 0) totals_.white_wins.fetch_add(1, std::memory_order_relaxed);
        else totals_.draws.fetch_add(1, std::memory_order_relaxed);

        const auto games = totals_.games.fetch_add(1, std::memory_order_relaxed) + 1;
        if (records_.empty()) return;
        std::lock_guard<std::mutex> lock(totals_.out_mutex);
        const std::uint64_t current = totals_.positions.load(std::memory_order_relaxed);
        if (current >= cfg_.target_positions) return;
        const std::uint64_t take = std::min<std::uint64_t>(records_.size(), cfg_.target_positions - current);
        if (totals_.write_failed.load(std::memory_order_relaxed)) return;
        bool ok = write_records(totals_.out, records_.data(), static_cast<std::size_t>(take));
        if (ok && totals_.rg_out != nullptr) {
            ok = std::fwrite(rg_records_.data(), sizeof(std::int16_t), static_cast<std::size_t>(take), totals_.rg_out) ==
                 static_cast<std::size_t>(take);
        }
        if (ok && totals_.pinn_out != nullptr) {
            ok = std::fwrite(pinn_records_.data(), sizeof(std::array<float, 2>), static_cast<std::size_t>(take),
                             totals_.pinn_out) == static_cast<std::size_t>(take);
        }
        if (ok && totals_.tempo_out != nullptr) {
            ok = std::fwrite(tempo_records_.data(), sizeof(std::int16_t), static_cast<std::size_t>(take),
                             totals_.tempo_out) == static_cast<std::size_t>(take);
        }
        if (ok && totals_.midgraph_out != nullptr) {
            ok = std::fwrite(midgraph_records_.data(), sizeof(std::array<float, 4>), static_cast<std::size_t>(take),
                             totals_.midgraph_out) == static_cast<std::size_t>(take);
        }
        if (!ok) {
            totals_.write_failed.store(true, std::memory_order_relaxed);
            std::cerr << "[datagen] cannot write " << cfg_.output_path << " (or sidecar); stopping\n";
            return;
        }
        for (std::size_t i = 0; i < take; ++i) ++totals_.recorded_buckets[records_[i].bucket];
        const std::uint64_t after = current + take;
        totals_.positions.store(after, std::memory_order_relaxed);
        if (games % 50 == 0 || after >= cfg_.target_positions) {
            const double elapsed = std::max(
                1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - totals_.start).count());
            std::cerr << "[datagen] games=" << games << " pos=" << after << "/" << cfg_.target_positions
                      << " (" << std::fixed << std::setprecision(1) << (static_cast<double>(after) / elapsed)
                      << " pos/s)"
                      << " B/D/W=" << totals_.black_wins.load(std::memory_order_relaxed) << "/"
                      << totals_.draws.load(std::memory_order_relaxed) << "/"
                      << totals_.white_wins.load(std::memory_order_relaxed) << "\n";
        }
    }

    const DatagenConfig& cfg_;
    const std::vector<std::string>& openings_;
    Teacher& teacher_;
    Teacher* opp_teacher_ = nullptr;
    const shogi::Evaluator& evaluator_;
    std::unique_ptr<shogi::Search> quiet_search_;
    std::unique_ptr<shogi::Search> tempo_search_;
    shogi::SearchOptions tempo_opts_;
    Totals& totals_;
    int tid_;
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> uniform_{0.0, 1.0};
    shogi::PositionRules rules_;
    std::vector<shogi::SdataRecord> records_;
    std::vector<std::int16_t> rg_records_;
    std::vector<std::array<float, 2>> pinn_records_;
    std::vector<std::int16_t> tempo_records_;
    std::vector<std::array<float, 4>> midgraph_records_;
    int antigens_in_game_ = 0;
};

// ---------------------------------------------------------------------------
// JSONL の変換

bool extract_json_string(const std::string& line, const std::string& key, std::string& out) {
    const std::string needle = "\"" + key + "\"";
    auto pos = line.find(needle);
    if (pos == std::string::npos) return false;
    pos = line.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos = line.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    std::string value;
    for (std::size_t i = pos + 1; i < line.size(); ++i) {
        if (line[i] == '\\' && i + 1 < line.size()) {
            value.push_back(line[++i]);
        } else if (line[i] == '"') {
            out = std::move(value);
            return true;
        } else {
            value.push_back(line[i]);
        }
    }
    return false;
}

bool extract_json_number(const std::string& line, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    auto pos = line.find(needle);
    if (pos == std::string::npos) return false;
    pos = line.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    char* end = nullptr;
    const double val = std::strtod(line.c_str() + pos, &end);
    if (end == line.c_str() + pos) return false;
    out = val;
    return true;
}

std::uint64_t fnv1a_64(const std::string& s) {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

// 出力を開く。--append では既存ファイルが記録の途中で切れていないことを先に確かめる。
// 書き込みはバッファを通さず記録単位で行い、途中で止まってもファイルが記録の途中で切れないようにする。
OutputFile open_output(const DatagenConfig& cfg) {
    if (cfg.append) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(cfg.output_path, ec);
        if (!ec && size % sizeof(shogi::SdataRecord) != 0) {
            std::cerr << "Cannot append to " << cfg.output_path << ": size " << size << " is not a multiple of "
                      << sizeof(shogi::SdataRecord) << " bytes\n";
            return nullptr;
        }
    }
    OutputFile out(std::fopen(cfg.output_path.c_str(), cfg.append ? "ab" : "wb"));
    if (!out || std::setvbuf(out.get(), nullptr, _IONBF, 0) != 0) {
        std::cerr << "Cannot open output file: " << cfg.output_path << "\n";
        return nullptr;
    }
#if !defined(_WIN32)
    // 教師の子プロセスに出力ファイルを継承させない（ワーカーを起動する前に開くので競合しない）。
    if (fcntl(fileno(out.get()), F_SETFD, FD_CLOEXEC) != 0) {
        std::cerr << "Cannot configure output file: " << cfg.output_path << "\n";
        return nullptr;
    }
#endif
    return out;
}

bool close_output(OutputFile out, const std::string& path) {
    if (std::fclose(out.release()) != 0) {
        std::cerr << "Cannot write output file: " << path << "\n";
        return false;
    }
    return true;
}

int convert_jsonl_to_sdata(const DatagenConfig& cfg) {
    std::ifstream in(cfg.convert_jsonl_path);
    if (!in) {
        std::cerr << "Cannot open input JSONL: " << cfg.convert_jsonl_path << "\n";
        return 1;
    }
    OutputFile out = open_output(cfg);
    if (!out) return 1;
    std::vector<shogi::SdataRecord> pending;
    pending.reserve(4096);
    const auto flush_pending = [&]() {
        const bool ok = write_records(out.get(), pending.data(), pending.size());
        pending.clear();
        return ok;
    };
    std::string line;
    std::uint64_t written = 0;
    std::uint64_t skipped = 0;
    std::uint64_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty()) continue;
        std::string sfen;
        double score_d = 0.0;
        if (!extract_json_string(line, "sfen", sfen) || !extract_json_number(line, "score_cp", score_d)) {
            ++skipped;
            continue;
        }
        shogi::Position pos;
        if (!pos.set_sfen(sfen)) {
            ++skipped;
            continue;
        }
        // score_cp と wdl は同じ視点。先手視点なら後手番の局面で手番側の視点に直す。
        std::string perspective;
        const bool flip = extract_json_string(line, "perspective", perspective) && perspective == "black" &&
                          pos.side_to_move() == shogi::Color::White;
        // nan・inf・int に収まらない値は llround で意味のない値になるため、記録せずに飛ばす。
        if (!std::isfinite(score_d) || std::abs(score_d) > 1e9) {
            ++skipped;
            continue;
        }
        if (flip) score_d = -score_d;
        const int score_cp = static_cast<int>(std::llround(score_d));
        if (std::abs(score_cp) > cfg.score_limit) {
            ++skipped;
            continue;
        }
        std::uint8_t wdl = 1;
        double wdl_d = 0.5;
        if (extract_json_number(line, "wdl", wdl_d)) {
            if (!std::isfinite(wdl_d)) {
                ++skipped;
                continue;
            }
            wdl = wdl_d > 0.75 ? 2 : (wdl_d < 0.25 ? 0 : 1);
            if (flip) wdl = static_cast<std::uint8_t>(2 - wdl);
        }
        std::string source_game;
        const std::uint64_t game_id = extract_json_string(line, "source_game", source_game)
            ? fnv1a_64(source_game)
            : (0x9e3779b97f4a7c15ULL ^ (line_no / 32));
        shogi::SdataRecord rec;
        if (!shogi::encode_sdata(pos, score_cp, wdl, static_cast<std::uint16_t>(pos.ply_count()), game_id, rec)) {
            ++skipped;
            continue;
        }
        pending.push_back(rec);
        ++written;
        if (pending.size() >= 4096 && !flush_pending()) {
            std::cerr << "Cannot write output file: " << cfg.output_path << "\n";
            return 1;
        }
    }
    if (!flush_pending()) {
        std::cerr << "Cannot write output file: " << cfg.output_path << "\n";
        return 1;
    }
    if (!close_output(std::move(out), cfg.output_path)) return 1;
    std::cerr << "[convert-jsonl] wrote " << written << " records (" << skipped << " skipped) to "
              << cfg.output_path << "\n";
    return 0;
}

bool load_openings(const std::string& path, std::vector<std::string>& openings) {
    if (path.empty()) return true;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Cannot open opening sfens file: " << path << "\n";
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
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
    // 教師エンジンが終了した後の書き込みで、プロセスごと黙って終わらないようにする（EPIPE で検出する）。
    std::signal(SIGPIPE, SIG_IGN);
#endif
    if (!cfg.convert_jsonl_path.empty()) return convert_jsonl_to_sdata(cfg);
    if (!cfg.extract_midgraph_in.empty()) return extract_midgraph_sidecar(cfg);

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

    OutputFile out = open_output(cfg);
    if (!out) return 1;
    OutputFile rg_out;
    if (!cfg.rg_sidecar_path.empty()) {
        rg_out.reset(std::fopen(cfg.rg_sidecar_path.c_str(), cfg.append ? "ab" : "wb"));
        if (!rg_out) {
            std::cerr << "Cannot open RG sidecar: " << cfg.rg_sidecar_path << "\n";
            return 1;
        }
    }
    OutputFile pinn_out;
    if (!cfg.pinn_sidecar_path.empty()) {
        pinn_out.reset(std::fopen(cfg.pinn_sidecar_path.c_str(), cfg.append ? "ab" : "wb"));
        if (!pinn_out) {
            std::cerr << "Cannot open PINN sidecar: " << cfg.pinn_sidecar_path << "\n";
            return 1;
        }
    }
    OutputFile tempo_out;
    if (!cfg.tempo_sidecar_path.empty()) {
        tempo_out.reset(std::fopen(cfg.tempo_sidecar_path.c_str(), cfg.append ? "ab" : "wb"));
        if (!tempo_out) {
            std::cerr << "Cannot open tempo sidecar: " << cfg.tempo_sidecar_path << "\n";
            return 1;
        }
    }
    OutputFile midgraph_out;
    if (!cfg.midgraph_sidecar_path.empty()) {
        midgraph_out.reset(std::fopen(cfg.midgraph_sidecar_path.c_str(), cfg.append ? "ab" : "wb"));
        if (!midgraph_out) {
            std::cerr << "Cannot open midgraph sidecar: " << cfg.midgraph_sidecar_path << "\n";
            return 1;
        }
    }

    Totals totals;
    totals.out = out.get();
    totals.rg_out = rg_out.get();
    totals.pinn_out = pinn_out.get();
    totals.tempo_out = tempo_out.get();
    totals.midgraph_out = midgraph_out.get();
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
    bool closed = close_output(std::move(out), cfg.output_path);
    if (rg_out) closed = close_output(std::move(rg_out), cfg.rg_sidecar_path) && closed;
    if (pinn_out) closed = close_output(std::move(pinn_out), cfg.pinn_sidecar_path) && closed;
    if (tempo_out) closed = close_output(std::move(tempo_out), cfg.tempo_sidecar_path) && closed;
    if (midgraph_out) closed = close_output(std::move(midgraph_out), cfg.midgraph_sidecar_path) && closed;
    if (cfg.immune_clone_gap > 0) {
        std::cerr << "[datagen] immune antigens=" << totals.immune_antigens.load()
                  << " clones_recorded=" << totals.immune_clones_recorded.load() << "\n";
    }

    const double elapsed =
        std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - totals.start).count());
    std::cerr << "[datagen] DONE: " << totals.positions.load() << " positions from " << totals.games.load()
              << " games in " << std::fixed << std::setprecision(2) << elapsed << "s ("
              << (static_cast<double>(totals.positions.load()) / elapsed) << " pos/s)\n";
    std::cerr << "[datagen] recorded positions by NNUE bucket (0..7):";
    for (const auto count : totals.recorded_buckets) std::cerr << " " << count;
    std::cerr << "\n";
    if (!closed || totals.write_failed.load()) return 1;
    if (const int failures = totals.teacher_failures.load(); failures > 0) {
        std::cerr << "[datagen] FAILED: " << failures << " worker(s) lost their USI teacher; "
                  << "the output holds only games finished before that\n";
        return 1;
    }
    return 0;
}

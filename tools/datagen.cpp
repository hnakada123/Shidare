#include "evaluation.h"
#include "nnue.h"
#include "position.h"
#include "sdata_encode.h"
#include "search.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

struct DatagenConfig {
    std::string output_path;
    std::string eval_file;
    std::string opening_sfens_path;
    std::string convert_jsonl_path;
    std::string usi_teacher_path;
    std::vector<std::pair<std::string, std::string>> usi_options;
    bool append = false;
    std::uint64_t target_positions = 100000;
    int threads = 8;
    std::uint64_t nodes = 5000;
    int max_depth = 12;
    int usi_depth = 0;  // If > 0 in --usi-teacher mode, send "go depth D" instead of "go nodes N".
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
    std::uint64_t seed = 20260101ULL;
};

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " --output PATH [options]\n"
              << "  --positions N            Target training positions (default 100000)\n"
              << "  --threads T              Worker threads (default 8)\n"
              << "  --nodes N                Nodes per search move (default 5000)\n"
              << "  --depth D                Max search depth for native mode (default 12)\n"
              << "  --hash-mb M              Private TT size per thread in MB (default 4)\n"
              << "  --eval-file PATH         NNUE file (v1/v2/v3); HCE if omitted\n"
              << "  --usi-teacher PATH       Optional external USI engine for Gen 0 bootstrap\n"
              << "  --usi-option NAME=VALUE  Extra USI option for --usi-teacher (repeatable)\n"
              << "  --opening-sfens PATH     Optional file with opening SFENs (one per line)\n"
              << "  --min-random-plies N     Min random opening plies (default 8)\n"
              << "  --max-random-plies N     Max random opening plies (default 12)\n"
              << "  --min-record-ply N       Min ply to record positions (default 8)\n"
              << "  --max-plies N            Max plies per game (default 280)\n"
              << "  --score-limit C          Max |score_cp| recorded (default 3500)\n"
              << "  --adjudicate-cp C        Adjudicate win threshold (default 2500)\n"
              << "  --adjudicate-count K     Consecutive plies for adjudication (default 5)\n"
              << "  --random-move-prob P     Midgame exploration move probability (default 0.0)\n"
              << "  --seed S                 RNG seed (default 20260101)\n"
              << "  --append                 Append to existing output .sdata file\n"
              << "  --convert-jsonl PATH     Convert JSONL teacher dataset to .sdata and exit\n";
}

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

#if !defined(_WIN32)
class UsiSubprocess {
public:
    UsiSubprocess() = default;
    ~UsiSubprocess() { close_process(); }
    UsiSubprocess(const UsiSubprocess&) = delete;
    UsiSubprocess& operator=(const UsiSubprocess&) = delete;

    bool start(const std::string& path,
               std::size_t hash_mb,
               const std::vector<std::pair<std::string, std::string>>& extra_opts) {
        int in_pipe[2]{-1, -1};
        int out_pipe[2]{-1, -1};
        if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) return false;
        const pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(in_pipe[0], STDIN_FILENO);
            dup2(out_pipe[1], STDOUT_FILENO);
            close(in_pipe[0]);
            close(in_pipe[1]);
            close(out_pipe[0]);
            close(out_pipe[1]);
            execl(path.c_str(), path.c_str(), nullptr);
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
        if (has_hash) send("setoption name Hash value " + std::to_string(hash_mb));
        else if (has_usi_hash) send("setoption name USI_Hash value " + std::to_string(hash_mb));
        if (has_own_book) send("setoption name USI_OwnBook value false");
        if (has_book_file) send("setoption name BookFile value no_book");
        send("setoption name EnteringKingRule value CSARule24");
        send("setoption name ResignValue value 99999");
        send("setoption name MaxMovesToDraw value 0");
        for (const auto& kv : extra_opts) {
            send("setoption name " + kv.first + " value " + kv.second);
        }
        send("isready");
        while (read_line(line)) {
            if (line == "readyok") return true;
        }
        return false;
    }

    void new_game() {
        send("usinewgame");
        send("isready");
        std::string line;
        while (read_line(line)) {
            if (line == "readyok") break;
        }
    }

    bool analyze(const std::string& pos_cmd,
                 std::uint64_t nodes,
                 int fixed_depth,
                 std::string& best_move_str,
                 int& score_cp,
                 bool& has_cp,
                 bool& is_mate) {
        send(pos_cmd);
        if (fixed_depth > 0) {
            send("go depth " + std::to_string(fixed_depth));
        } else {
            send("go nodes " + std::to_string(nodes));
        }
        best_move_str.clear();
        score_cp = 0;
        has_cp = false;
        is_mate = false;
        std::string line;
        while (read_line(line)) {
            if (line.rfind("info ", 0) == 0) {
                const bool is_bound = (line.find("lowerbound") != std::string::npos) ||
                                      (line.find("upperbound") != std::string::npos);
                if (is_bound) continue;
                const auto cp_pos = line.find(" score cp ");
                if (cp_pos != std::string::npos) {
                    score_cp = std::atoi(line.c_str() + cp_pos + 10);
                    has_cp = true;
                    is_mate = false;
                } else {
                    const auto mate_pos = line.find(" score mate ");
                    if (mate_pos != std::string::npos) {
                        const char* p = line.c_str() + mate_pos + 12;
                        is_mate = true;
                        has_cp = false;
                        score_cp = (*p == '-') ? -29000 : 29000;
                    }
                }
            } else if (line.rfind("bestmove ", 0) == 0) {
                std::istringstream iss(line);
                std::string tok;
                iss >> tok >> best_move_str;
                return true;
            }
        }
        return false;
    }

private:
    void send(const std::string& cmd) {
        if (!to_child_) return;
        std::fputs(cmd.c_str(), to_child_);
        std::fputc('\n', to_child_);
        std::fflush(to_child_);
    }

    bool read_line(std::string& out) {
        if (!from_child_) return false;
        out.clear();
        char buf[1024];
        while (std::fgets(buf, sizeof(buf), from_child_)) {
            out.append(buf);
            if (!out.empty() && out.back() == '\n') {
                while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
                return true;
            }
        }
        return !out.empty();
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

    pid_t pid_ = -1;
    FILE* to_child_ = nullptr;
    FILE* from_child_ = nullptr;
};
#endif

int convert_jsonl_to_sdata(const DatagenConfig& cfg) {
    std::ifstream in(cfg.convert_jsonl_path);
    if (!in) {
        std::cerr << "Cannot open input JSONL: " << cfg.convert_jsonl_path << "\n";
        return 1;
    }
    std::ofstream out(cfg.output_path,
                      std::ios::binary | (cfg.append ? std::ios::app : std::ios::trunc));
    if (!out) {
        std::cerr << "Cannot open output sdata: " << cfg.output_path << "\n";
        return 1;
    }
    std::string line;
    std::uint64_t written = 0;
    std::uint64_t skipped = 0;
    std::uint64_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty()) continue;
        std::string sfen;
        double score_d = 0.0;
        if (!extract_json_string(line, "sfen", sfen) ||
            !extract_json_number(line, "score_cp", score_d)) {
            ++skipped;
            continue;
        }
        shogi::Position pos;
        if (!pos.set_sfen(sfen)) {
            ++skipped;
            continue;
        }
        std::string perspective;
        if (extract_json_string(line, "perspective", perspective) && perspective == "black" &&
            pos.side_to_move() == shogi::Color::White) {
            score_d = -score_d;
        }
        const int score_cp = static_cast<int>(std::llround(score_d));
        if (std::abs(score_cp) > cfg.score_limit) {
            ++skipped;
            continue;
        }
        std::uint8_t wdl = 1;
        double wdl_d = 0.0;
        if (extract_json_number(line, "wdl", wdl_d)) {
            if (wdl_d > 1.5 || wdl_d > 0.75) wdl = 2;
            else if (wdl_d < 0.25) wdl = 0;
            else wdl = 1;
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
        out.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
        ++written;
    }
    out.flush();
    std::cerr << "[convert-jsonl] wrote " << written << " records (" << skipped << " skipped) to "
              << cfg.output_path << "\n";
    return 0;
}

bool find_move_from_usi(const shogi::Position& pos, const std::string& usi_str, shogi::Move& out_move) {
    const auto legal = pos.generate_legal_moves();
    for (const auto& mv : legal) {
        if (pos.move_to_usi(mv) == usi_str) {
            out_move = mv;
            return true;
        }
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    DatagenConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--output") cfg.output_path = need("--output");
        else if (arg == "--eval-file") cfg.eval_file = need("--eval-file");
        else if (arg == "--usi-teacher") cfg.usi_teacher_path = need("--usi-teacher");
        else if (arg == "--usi-option") {
            const std::string kv = need("--usi-option");
            const auto eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) {
                std::cerr << "Invalid --usi-option (expected NAME=VALUE): " << kv << "\n";
                return 2;
            }
            cfg.usi_options.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        }
        else if (arg == "--opening-sfens") cfg.opening_sfens_path = need("--opening-sfens");
        else if (arg == "--convert-jsonl") cfg.convert_jsonl_path = need("--convert-jsonl");
        else if (arg == "--append") cfg.append = true;
        else if (arg == "--positions") cfg.target_positions = std::stoull(need("--positions"));
        else if (arg == "--threads") cfg.threads = std::max(1, std::stoi(need("--threads")));
        else if (arg == "--nodes") cfg.nodes = std::stoull(need("--nodes"));
        else if (arg == "--depth") cfg.max_depth = std::max(1, std::stoi(need("--depth")));
        else if (arg == "--usi-depth") cfg.usi_depth = std::max(0, std::stoi(need("--usi-depth")));
        else if (arg == "--hash-mb") cfg.hash_mb = std::max<std::size_t>(1, std::stoull(need("--hash-mb")));
        else if (arg == "--min-random-plies") cfg.min_random_plies = std::max(0, std::stoi(need("--min-random-plies")));
        else if (arg == "--max-random-plies") cfg.max_random_plies = std::max(0, std::stoi(need("--max-random-plies")));
        else if (arg == "--min-record-ply") cfg.min_record_ply = std::max(0, std::stoi(need("--min-record-ply")));
        else if (arg == "--max-plies") cfg.max_plies = std::max(20, std::stoi(need("--max-plies")));
        else if (arg == "--score-limit") cfg.score_limit = std::max(100, std::stoi(need("--score-limit")));
        else if (arg == "--opening-eval-limit") cfg.opening_eval_limit = std::max(100, std::stoi(need("--opening-eval-limit")));
        else if (arg == "--adjudicate-cp") cfg.adjudicate_cp = std::max(200, std::stoi(need("--adjudicate-cp")));
        else if (arg == "--adjudicate-count") cfg.adjudicate_count = std::max(1, std::stoi(need("--adjudicate-count")));
        else if (arg == "--random-move-prob") cfg.random_move_prob = std::stod(need("--random-move-prob"));
        else if (arg == "--record-prob") cfg.record_prob = std::clamp(std::stod(need("--record-prob")), 0.01, 1.0);
        else if (arg == "--seed") cfg.seed = std::stoull(need("--seed"));
        else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }
    if (cfg.output_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    if (cfg.max_random_plies < cfg.min_random_plies) {
        cfg.max_random_plies = cfg.min_random_plies;
    }
    if (!cfg.convert_jsonl_path.empty()) {
        return convert_jsonl_to_sdata(cfg);
    }

    const bool use_usi_teacher = !cfg.usi_teacher_path.empty();
#if defined(_WIN32)
    if (use_usi_teacher) {
        std::cerr << "--usi-teacher is only supported on POSIX systems\n";
        return 1;
    }
#endif

    shogi::Evaluator evaluator;
    if (!use_usi_teacher) {
        if (!cfg.eval_file.empty()) {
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
    } else {
        std::cerr << "[datagen] USI teacher mode: " << cfg.usi_teacher_path
                  << " threads=" << cfg.threads << " nodes=" << cfg.nodes << "\n";
    }

    std::vector<std::string> opening_sfens;
    if (!cfg.opening_sfens_path.empty()) {
        std::ifstream sf_in(cfg.opening_sfens_path);
        if (!sf_in) {
            std::cerr << "Cannot open opening sfens file: " << cfg.opening_sfens_path << "\n";
            return 1;
        }
        std::string line;
        while (std::getline(sf_in, line)) {
            if (!line.empty() && line[0] != '#') opening_sfens.push_back(line);
        }
        std::cerr << "[datagen] loaded " << opening_sfens.size() << " opening SFENs\n";
    }

    std::ofstream out(cfg.output_path,
                      std::ios::binary | (cfg.append ? std::ios::app : std::ios::trunc));
    if (!out) {
        std::cerr << "Cannot open output file: " << cfg.output_path << "\n";
        return 1;
    }

    std::mutex out_mutex;
    std::atomic<std::uint64_t> total_positions{0};
    std::atomic<std::uint64_t> total_games{0};
    std::atomic<std::uint64_t> black_wins{0};
    std::atomic<std::uint64_t> draws{0};
    std::atomic<std::uint64_t> white_wins{0};
    std::atomic<std::uint64_t> next_game_id{cfg.seed * 1000003ULL + 1ULL};
    const auto t_start = std::chrono::steady_clock::now();

    auto worker_fn = [&](int tid) {
        std::mt19937_64 rng(cfg.seed ^ (static_cast<std::uint64_t>(tid + 1) * 0x9e3779b97f4a7c15ULL));
        std::uniform_real_distribution<double> uni(0.0, 1.0);

        shogi::Search search(evaluator);
        if (!use_usi_teacher) search.set_private_hash_mb(cfg.hash_mb);
        std::atomic_bool stop{false};

#if !defined(_WIN32)
        std::unique_ptr<UsiSubprocess> usi_proc;
        if (use_usi_teacher) {
            usi_proc = std::make_unique<UsiSubprocess>();
            if (!usi_proc->start(cfg.usi_teacher_path, cfg.hash_mb, cfg.usi_options)) {
                std::lock_guard<std::mutex> lock(out_mutex);
                std::cerr << "[datagen] worker " << tid << " failed to start USI teacher\n";
                return;
            }
        }
#endif

        shogi::PositionRules rules;
        rules.max_moves_to_draw = cfg.max_plies;
        rules.entering_king_rule = shogi::EnteringKingRule::CSARule24;
        rules.generate_all_legal_moves = true;

        shogi::SearchOptions play_opts;
        play_opts.threads = 1;
        play_opts.node_limit = cfg.nodes;
        play_opts.max_depth = cfg.max_depth;

        shogi::SearchOptions check_opts;
        check_opts.threads = 1;
        check_opts.node_limit = std::min<std::uint64_t>(cfg.nodes, 1500);
        check_opts.max_depth = 5;

        const auto noop_info = [](const shogi::SearchInfo&) {};
        std::vector<shogi::SdataRecord> game_records;
        game_records.reserve(256);
        std::string pos_cmd;
        pos_cmd.reserve(2048);

        auto run_search = [&](const shogi::Position& pos,
                              const std::string& usi_pos_cmd,
                              std::uint64_t node_budget,
                              bool is_opening_check,
                              shogi::Move& best_move,
                              int& score_cp,
                              bool& has_move,
                              bool& has_exact_cp,
                              bool& is_mate_score,
                              shogi::TerminalStatus& term_out) {
            has_move = false;
            has_exact_cp = false;
            is_mate_score = false;
            score_cp = 0;
            term_out = shogi::TerminalStatus{};
            if (!use_usi_teacher) {
                stop.store(false, std::memory_order_relaxed);
                const auto res = search.find_best_move(pos, is_opening_check ? check_opts : play_opts, stop, noop_info);
                has_move = res.has_best_move;
                best_move = res.best_move;
                score_cp = res.score_cp;
                is_mate_score = std::abs(score_cp) > 25000;
                has_exact_cp = has_move && !is_mate_score;
                term_out = res.terminal;
                return;
            }
#if !defined(_WIN32)
            std::string mv_str;
            const int fixed_d = cfg.usi_depth > 0 ? (is_opening_check ? std::min(cfg.usi_depth, 5) : cfg.usi_depth) : 0;
            if (!usi_proc->analyze(usi_pos_cmd, node_budget, fixed_d, mv_str, score_cp, has_exact_cp, is_mate_score)) {
                return;
            }
            if (mv_str == "win") {
                term_out.outcome = shogi::TerminalOutcome::Win;
                term_out.reason = shogi::TerminalReason::DeclarationWin;
                return;
            }
            if (mv_str.empty() || mv_str == "resign") {
                term_out.outcome = shogi::TerminalOutcome::Loss;
                return;
            }
            if (find_move_from_usi(pos, mv_str, best_move)) {
                has_move = true;
            }
#else
            (void)usi_pos_cmd;
            (void)node_budget;
#endif
        };

        while (total_positions.load(std::memory_order_relaxed) < cfg.target_positions) {
            const std::uint64_t game_id = next_game_id.fetch_add(1, std::memory_order_relaxed);
            shogi::Position pos;
            pos.set_rules(rules);

            bool opening_ok = false;
            for (int attempt = 0; attempt < 8 && !opening_ok; ++attempt) {
                pos_cmd.clear();
                if (!opening_sfens.empty()) {
                    const auto& sfen = opening_sfens[rng() % opening_sfens.size()];
                    if (pos.set_sfen(sfen)) {
                        pos_cmd = "position sfen " + sfen;
                    } else {
                        pos.set_startpos();
                        pos_cmd = "position startpos";
                    }
                } else {
                    pos.set_startpos();
                    pos_cmd = "position startpos";
                }
                pos.set_rules(rules);
                const int rand_span = cfg.max_random_plies - cfg.min_random_plies + 1;
                const int n_rand = cfg.min_random_plies + static_cast<int>(rng() % static_cast<std::uint64_t>(rand_span));
                bool aborted_open = false;
                bool has_moves_prefix = false;
                for (int r = 0; r < n_rand; ++r) {
                    if (pos.terminal_status().is_terminal()) {
                        aborted_open = true;
                        break;
                    }
                    const auto legal = pos.generate_legal_moves();
                    if (legal.empty()) {
                        aborted_open = true;
                        break;
                    }
                    const auto& mv = legal[rng() % legal.size()];
                    const std::string mv_usi = pos.move_to_usi(mv);
                    if (!pos.do_move(mv)) {
                        aborted_open = true;
                        break;
                    }
                    if (!has_moves_prefix) {
                        pos_cmd += " moves";
                        has_moves_prefix = true;
                    }
                    pos_cmd += ' ';
                    pos_cmd += mv_usi;
                }
                if (aborted_open || pos.terminal_status().is_terminal()) continue;
                shogi::Move check_mv;
                int check_cp = 0;
                bool check_has = false;
                bool check_has_cp = false;
                bool check_mate = false;
                shogi::TerminalStatus check_term;
                run_search(pos, pos_cmd, std::min<std::uint64_t>(cfg.nodes, 1500), true,
                           check_mv, check_cp, check_has, check_has_cp, check_mate, check_term);
                if (!check_has || !check_has_cp || check_mate) continue;
                if (std::abs(check_cp) <= cfg.opening_eval_limit) {
                    opening_ok = true;
                }
            }
            if (!opening_ok) continue;

#if !defined(_WIN32)
            if (use_usi_teacher) usi_proc->new_game();
#endif
            if (!use_usi_teacher) search.clear_learning();

            game_records.clear();
            int black_wdl = 1;
            int win_streak_black = 0;
            int win_streak_white = 0;
            int draw_streak = 0;
            bool has_moves_prefix = (pos_cmd.find(" moves") != std::string::npos);

            for (int ply = 0; ply < cfg.max_plies; ++ply) {
                const auto term = pos.terminal_status();
                if (term.is_terminal()) {
                    if (term.outcome == shogi::TerminalOutcome::Win) {
                        black_wdl = (pos.side_to_move() == shogi::Color::Black) ? 2 : 0;
                    } else if (term.outcome == shogi::TerminalOutcome::Loss) {
                        black_wdl = (pos.side_to_move() == shogi::Color::Black) ? 0 : 2;
                    } else {
                        black_wdl = 1;
                    }
                    break;
                }

                shogi::Move best_move;
                int score_cp = 0;
                bool has_best_move = false;
                bool has_exact_cp = false;
                bool is_mate_score = false;
                shogi::TerminalStatus res_term;
                run_search(pos, pos_cmd, cfg.nodes, false,
                           best_move, score_cp, has_best_move, has_exact_cp, is_mate_score, res_term);
                if (!has_best_move) {
                    if (res_term.is_terminal()) {
                        if (res_term.outcome == shogi::TerminalOutcome::Win) {
                            black_wdl = (pos.side_to_move() == shogi::Color::Black) ? 2 : 0;
                        } else if (res_term.outcome == shogi::TerminalOutcome::Loss) {
                            black_wdl = (pos.side_to_move() == shogi::Color::Black) ? 0 : 2;
                        } else {
                            black_wdl = 1;
                        }
                    } else {
                        black_wdl = (pos.side_to_move() == shogi::Color::Black) ? 0 : 2;
                    }
                    break;
                }

                shogi::Move played = best_move;
                bool is_random_move = false;
                if (cfg.random_move_prob > 0.0 && pos.ply_count() < cfg.min_record_ply &&
                    !pos.is_in_check(pos.side_to_move()) && uni(rng) < cfg.random_move_prob) {
                    const auto legal = pos.generate_legal_moves();
                    if (!legal.empty()) {
                        played = legal[rng() % legal.size()];
                        is_random_move = true;
                    }
                }

                const bool in_check = pos.is_in_check(pos.side_to_move());
                const bool tactical = (!best_move.drop && pos.piece_at(best_move.to) != 0) ||
                                      best_move.promote || pos.gives_check(best_move);
                if (!is_random_move &&
                    has_exact_cp &&
                    !is_mate_score &&
                    pos.ply_count() >= cfg.min_record_ply &&
                    !in_check &&
                    !tactical &&
                    std::abs(score_cp) <= cfg.score_limit &&
                    (cfg.record_prob >= 0.9999 || uni(rng) < cfg.record_prob)) {
                    shogi::SdataRecord rec;
                    if (shogi::encode_sdata(pos, score_cp, 1,
                                            static_cast<std::uint16_t>(pos.ply_count()), game_id, rec)) {
                        game_records.push_back(rec);
                    }
                }

                if (has_exact_cp || is_mate_score) {
                    const int black_score = (pos.side_to_move() == shogi::Color::Black) ? score_cp : -score_cp;
                    if (black_score >= cfg.adjudicate_cp) {
                        ++win_streak_black;
                        win_streak_white = 0;
                        draw_streak = 0;
                        if (win_streak_black >= cfg.adjudicate_count) {
                            black_wdl = 2;
                            break;
                        }
                    } else if (black_score <= -cfg.adjudicate_cp) {
                        ++win_streak_white;
                        win_streak_black = 0;
                        draw_streak = 0;
                        if (win_streak_white >= cfg.adjudicate_count) {
                            black_wdl = 0;
                            break;
                        }
                    } else {
                        win_streak_black = 0;
                        win_streak_white = 0;
                        if (pos.ply_count() >= cfg.draw_adjudicate_ply &&
                            std::abs(score_cp) <= cfg.draw_adjudicate_cp) {
                            ++draw_streak;
                            if (draw_streak >= cfg.draw_adjudicate_count) {
                                black_wdl = 1;
                                break;
                            }
                        } else {
                            draw_streak = 0;
                        }
                    }
                }

                const std::string played_usi = pos.move_to_usi(played);
                if (!pos.do_move(played)) break;
                if (!has_moves_prefix) {
                    pos_cmd += " moves";
                    has_moves_prefix = true;
                }
                pos_cmd += ' ';
                pos_cmd += played_usi;
            }

            for (auto& rec : game_records) {
                rec.wdl = static_cast<std::uint8_t>(rec.stm == 0 ? black_wdl : (2 - black_wdl));
            }
            if (black_wdl == 2) black_wins.fetch_add(1, std::memory_order_relaxed);
            else if (black_wdl == 0) white_wins.fetch_add(1, std::memory_order_relaxed);
            else draws.fetch_add(1, std::memory_order_relaxed);

            const auto g = total_games.fetch_add(1, std::memory_order_relaxed) + 1;
            if (!game_records.empty()) {
                std::lock_guard<std::mutex> lock(out_mutex);
                const std::uint64_t cur = total_positions.load(std::memory_order_relaxed);
                if (cur < cfg.target_positions) {
                    const std::uint64_t take =
                        std::min<std::uint64_t>(game_records.size(), cfg.target_positions - cur);
                    out.write(reinterpret_cast<const char*>(game_records.data()),
                              static_cast<std::streamsize>(take * sizeof(shogi::SdataRecord)));
                    const std::uint64_t after = cur + take;
                    total_positions.store(after, std::memory_order_relaxed);
                    if (g % 50 == 0 || after >= cfg.target_positions) {
                        const double elapsed = std::max(
                            1e-3,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
                        std::cerr << "[datagen] games=" << g
                                  << " pos=" << after << "/" << cfg.target_positions
                                  << " (" << std::fixed << std::setprecision(1)
                                  << (static_cast<double>(after) / elapsed) << " pos/s)"
                                  << " B/D/W=" << black_wins.load(std::memory_order_relaxed)
                                  << "/" << draws.load(std::memory_order_relaxed)
                                  << "/" << white_wins.load(std::memory_order_relaxed) << "\n";
                    }
                }
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(cfg.threads));
    for (int t = 0; t < cfg.threads; ++t) threads.emplace_back(worker_fn, t);
    for (auto& th : threads) th.join();
    out.flush();
    out.close();

    const double elapsed = std::max(
        1e-3,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    std::cerr << "[datagen] DONE: " << total_positions.load() << " positions from "
              << total_games.load() << " games in " << std::fixed << std::setprecision(2)
              << elapsed << "s (" << (static_cast<double>(total_positions.load()) / elapsed) << " pos/s)\n";
    return 0;
}

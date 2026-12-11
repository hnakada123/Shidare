#include "usi_subprocess.h"

#include "usi_protocol.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <mutex>
#include <optional>
#include <thread>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace shogi::native_tools {

namespace {

#if !defined(_WIN32)
std::mutex g_spawn_mutex;

bool make_cloexec_pipe(int fds[2]) noexcept {
#if defined(__linux__)
    return pipe2(fds, O_CLOEXEC) == 0;
#else
    if (pipe(fds) != 0) return false;
    return fcntl(fds[0], F_SETFD, FD_CLOEXEC) == 0 && fcntl(fds[1], F_SETFD, FD_CLOEXEC) == 0;
#endif
}

bool wait_pid_with_timeout(pid_t pid, int timeout_ms) noexcept {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        int status = 0;
        const pid_t got = waitpid(pid, &status, WNOHANG);
        if (got == pid || got < 0) return true;
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}
#endif

bool contains_unsafe_usi_char(const std::string& text) noexcept {
    for (char ch : text) {
        if (ch == '\r' || ch == '\n' || ch == '\0') return true;
    }
    return false;
}

// トークンベースで USI info 行から score cp / score mate を厳密抽出する。
// info string や multipv > 1、lowerbound / upperbound の誤認を防止する。
void parse_usi_info_line(const std::string& line, int mate_score_cp, UsiAnalysisResult& result) {
    const std::vector<std::string> tokens = shogi::usi::split_tokens(line);
    if (tokens.size() < 2 || tokens[0] != "info") return;

    bool has_cp = false;
    bool has_mate = false;
    int cp_value = 0;
    int mate_sign = 1;

    for (std::size_t i = 1; i < tokens.size(); ++i) {
        const std::string& tok = tokens[i];
        if (tok == "string") {
            // "info string ..." は自由テキストなので以降を評価値として解釈しない
            return;
        }
        if (tok == "multipv" && i + 1 < tokens.size()) {
            const int pv_rank = shogi::usi::parse_int(tokens[++i], 1);
            if (pv_rank != 1) return;
        } else if (tok == "lowerbound" || tok == "upperbound") {
            return;
        } else if (tok == "score" && i + 2 < tokens.size()) {
            const std::string& kind = tokens[i + 1];
            const std::string& val_tok = tokens[i + 2];
            if (kind == "cp") {
                constexpr long long kBound = 1000000;
                const long long parsed = shogi::usi::parse_int64(val_tok, kBound + 1);
                if (parsed != kBound + 1) {
                    cp_value = static_cast<int>(std::clamp(parsed, -kBound, kBound));
                    has_cp = true;
                    has_mate = false;
                }
                i += 2;
            } else if (kind == "mate") {
                mate_sign = (!val_tok.empty() && val_tok[0] == '-') ? -1 : 1;
                has_mate = true;
                has_cp = false;
                i += 2;
            }
        }
    }

    if (has_cp) {
        result.score_cp = cp_value;
        result.exact = true;
        result.decisive = false;
    } else if (has_mate) {
        result.score_cp = mate_sign * mate_score_cp;
        result.exact = false;
        result.decisive = true;
    }
}

}  // namespace

UsiSubprocessClient::UsiSubprocessClient(const UsiSubprocessConfig& cfg) : cfg_(cfg) {}

UsiSubprocessClient::~UsiSubprocessClient() {
    close_process();
}

bool UsiSubprocessClient::start() {
#if defined(_WIN32)
    failed_ = true;
    return false;
#else
    for (const auto& [name, value] : cfg_.extra_options) {
        if (name.empty() || contains_unsafe_usi_char(name) || contains_unsafe_usi_char(value)) {
            failed_ = true;
            return false;
        }
    }

    int in_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    const auto close_all = [&]() {
        for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1]}) {
            if (fd >= 0) close(fd);
        }
    };

    pid_t pid = -1;
    {
        // マルチスレッド環境での fork + pipe 作成を直列化し FD 漏洩とロック競合を防ぐ
        std::lock_guard<std::mutex> lock(g_spawn_mutex);
        if (!make_cloexec_pipe(in_pipe) || !make_cloexec_pipe(out_pipe)) {
            close_all();
            failed_ = true;
            return false;
        }
        pid = fork();
        if (pid < 0) {
            close_all();
            failed_ = true;
            return false;
        }
        if (pid == 0) {
            if (out_pipe[1] == STDIN_FILENO) {
                const int moved = fcntl(out_pipe[1], F_DUPFD_CLOEXEC, 3);
                if (moved < 0) _exit(127);
                close(out_pipe[1]);
                out_pipe[1] = moved;
            }
            if (in_pipe[0] != STDIN_FILENO) {
                if (dup2(in_pipe[0], STDIN_FILENO) < 0) _exit(127);
                close(in_pipe[0]);
            } else if (fcntl(STDIN_FILENO, F_SETFD, 0) < 0) {
                _exit(127);
            }
            if (out_pipe[1] != STDOUT_FILENO) {
                if (dup2(out_pipe[1], STDOUT_FILENO) < 0) _exit(127);
                close(out_pipe[1]);
            } else if (fcntl(STDOUT_FILENO, F_SETFD, 0) < 0) {
                _exit(127);
            }
            if (in_pipe[1] != STDIN_FILENO && in_pipe[1] != STDOUT_FILENO) close(in_pipe[1]);
            if (out_pipe[0] != STDIN_FILENO && out_pipe[0] != STDOUT_FILENO) close(out_pipe[0]);
            execl(cfg_.executable_path.c_str(), cfg_.executable_path.c_str(), nullptr);
            _exit(127);
        }
        close(in_pipe[0]);
        close(out_pipe[1]);
    }

    pid_ = pid;
    to_child_ = fdopen(in_pipe[1], "w");
    from_child_ = fdopen(out_pipe[0], "r");
    if (!to_child_ || !from_child_) {
        if (!to_child_) close(in_pipe[1]);
        if (!from_child_) close(out_pipe[0]);
        failed_ = true;
        return false;
    }

    send("usi");
    std::string line;
    bool has_usi_hash = false;
    bool has_hash = false;
    bool has_book_file = false;
    bool has_own_book = false;
    while (read_line(line)) {
        if (line.rfind("option name USI_Hash ", 0) == 0) has_usi_hash = true;
        if (line.rfind("option name Hash ", 0) == 0) has_hash = true;
        if (line.rfind("option name BookFile ", 0) == 0) has_book_file = true;
        if (line.rfind("option name USI_OwnBook ", 0) == 0) has_own_book = true;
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
    for (const auto& [name, value] : cfg_.extra_options) {
        send("setoption name " + name + " value " + value);
    }
    return wait_ready() && !failed_;
#endif
}

void UsiSubprocessClient::new_game() {
    send("usinewgame");
    wait_ready();
}

UsiAnalysisResult UsiSubprocessClient::analyze(const Position& position,
                                               const std::string& position_command, bool quick) {
    UsiAnalysisResult result;
    send(position_command);
    if (cfg_.usi_depth > 0) {
        send("go depth " + std::to_string(quick ? std::min(cfg_.usi_depth, 5) : cfg_.usi_depth));
    } else {
        send("go nodes " +
             std::to_string(quick ? std::min<std::uint64_t>(cfg_.nodes, 1500) : cfg_.nodes));
    }

    std::string best;
    std::string line;
    bool answered = false;
    while (!answered && read_line(line)) {
        if (line.rfind("info ", 0) == 0) {
            parse_usi_info_line(line, kMateScoreCp, result);
        } else if (line.rfind("bestmove ", 0) == 0) {
            const std::vector<std::string> tokens = shogi::usi::split_tokens(line);
            if (tokens.size() >= 2) best = tokens[1];
            answered = true;
        }
    }
    if (!answered) return UsiAnalysisResult{};
    if (best == "win") {
        result.terminal = {TerminalOutcome::Win, TerminalReason::DeclarationWin};
    } else if (best.empty() || best == "resign") {
        result.terminal.outcome = TerminalOutcome::Loss;
    } else if (const auto move = position.parse_usi_move(best)) {
        result.has_move = true;
        result.move = *move;
    }
    return result;
}

bool UsiSubprocessClient::wait_ready() {
    send("isready");
    std::string line;
    while (read_line(line)) {
        if (line == "readyok") return true;
    }
    return false;
}

void UsiSubprocessClient::send(const std::string& command) {
    if (!to_child_ || failed_) return;
    if (contains_unsafe_usi_char(command)) {
        failed_ = true;
        return;
    }
    if (std::fputs(command.c_str(), to_child_) == EOF || std::fputc('\n', to_child_) == EOF ||
        std::fflush(to_child_) != 0) {
        failed_ = true;
    }
}

bool UsiSubprocessClient::read_line(std::string& out) {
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
    failed_ = true;
    return false;
}

void UsiSubprocessClient::close_process() {
    if (to_child_) {
        send("quit");
        std::fclose(to_child_);
        to_child_ = nullptr;
    }
    if (from_child_) {
        std::fclose(from_child_);
        from_child_ = nullptr;
    }
#if !defined(_WIN32)
    if (pid_ > 0) {
        if (!wait_pid_with_timeout(pid_, 1500)) {
            kill(pid_, SIGTERM);
            if (!wait_pid_with_timeout(pid_, 1000)) {
                kill(pid_, SIGKILL);
                int status = 0;
                waitpid(pid_, &status, 0);
            }
        }
        pid_ = -1;
    }
#endif
}

}  // namespace shogi::native_tools

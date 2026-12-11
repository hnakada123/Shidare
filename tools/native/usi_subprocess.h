#pragma once

// 外部 USI エンジンを子プロセスとして安全に起動・対話・タイムアウト終了するクライアント（POSIX 専用）。
// - fork() 起動をプロセス内 mutex で直列化し、マルチスレッド起動時の FD 漏洩競合を防止
// - shidare_usi の字句分割（split_tokens）を用いて info string / multipv > 1 の誤認を解消
// - 終了時に quit → 待機 → SIGTERM → SIGKILL の段階的タイムアウト回収を保証

#include "position.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/types.h>
#endif

namespace shogi::native_tools {

struct UsiSubprocessConfig {
    std::string executable_path;
    std::size_t hash_mb = 4;
    std::uint64_t nodes = 5000;
    int usi_depth = 0;
    std::vector<std::pair<std::string, std::string>> extra_options;
};

struct UsiAnalysisResult {
    bool has_move = false;
    Move move{};
    int score_cp = 0;
    bool exact = false;
    bool decisive = false;
    TerminalStatus terminal{};
};

class UsiSubprocessClient {
public:
    explicit UsiSubprocessClient(const UsiSubprocessConfig& cfg);
    ~UsiSubprocessClient();

    UsiSubprocessClient(const UsiSubprocessClient&) = delete;
    UsiSubprocessClient& operator=(const UsiSubprocessClient&) = delete;

    bool start();
    void new_game();
    UsiAnalysisResult analyze(const Position& position, const std::string& position_command,
                              bool quick);
    bool failed() const noexcept { return failed_; }

private:
    static constexpr int kMateScoreCp = 29000;

    bool wait_ready();
    void send(const std::string& command);
    bool read_line(std::string& out);
    void close_process();

    UsiSubprocessConfig cfg_;
#if !defined(_WIN32)
    pid_t pid_ = -1;
#endif
    std::FILE* to_child_ = nullptr;
    std::FILE* from_child_ = nullptr;
    bool failed_ = false;
};

}  // namespace shogi::native_tools

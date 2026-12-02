#include "usi_protocol.h"

#include <iostream>
#include <mutex>

namespace shogi::usi {

ProtocolOutput::~ProtocolOutput() {
    static std::mutex output_mutex;
    std::lock_guard<std::mutex> lock(output_mutex);
    std::cout << str() << std::flush;
}

std::vector<std::string> split_tokens(const std::string& line) {
    std::istringstream iss(line);
    std::vector<std::string> tokens;
    std::string token;
    while (iss >> token) {
        tokens.push_back(token);
    }
    return tokens;
}

int parse_int(const std::string& token, int fallback) {
    try {
        return std::stoi(token);
    } catch (...) {
        return fallback;
    }
}

std::uint64_t parse_uint64(const std::string& token, std::uint64_t fallback) {
    try {
        return std::stoull(token);
    } catch (...) {
        return fallback;
    }
}

bool parse_bool_option(const std::string& token, bool fallback) {
    if (token == "true" || token == "1") {
        return true;
    }
    if (token == "false" || token == "0") {
        return false;
    }
    return fallback;
}

std::optional<EnteringKingRule> parse_entering_king_rule(const std::string& token) {
    if (token == "NoEnteringKing") {
        return EnteringKingRule::NoEnteringKing;
    }
    if (token == "CSARule24") {
        return EnteringKingRule::CSARule24;
    }
    if (token == "CSARule24H") {
        return EnteringKingRule::CSARule24H;
    }
    if (token == "CSARule27") {
        return EnteringKingRule::CSARule27;
    }
    if (token == "CSARule27H") {
        return EnteringKingRule::CSARule27H;
    }
    if (token == "TryRule") {
        return EnteringKingRule::TryRule;
    }
    return std::nullopt;
}

bool load_position_from_tokens(const std::vector<std::string>& tokens,
                               std::size_t index,
                               Position& next, const PositionLoadOptions& options) {
    if (tokens.size() <= index) {
        return false;
    }

    if (tokens[index] == "startpos") {
        next.set_startpos();
        ++index;
    } else if (tokens[index] == "sfen") {
        if (tokens.size() < index + 5) {
            return false;
        }
        const std::string sfen =
            tokens[index + 1] + " " + tokens[index + 2] + " " + tokens[index + 3] + " " +
            tokens[index + 4];
        if (!next.set_sfen(sfen, options.tsume)) {
            return false;
        }
        index += 5;
    } else {
        return false;
    }

    if (index < tokens.size()) {
        if (tokens[index] != "moves") return false;
        ++index;
        for (; index < tokens.size(); ++index) {
            if (options.reject_after_terminal && next.terminal_status().is_terminal()) return false;
            if (!next.apply_usi_move(tokens[index])) return false;
        }
    }

    return true;
}

bool load_position_from_command(const std::string& line, Position& next) {
    const auto tokens = split_tokens(line);
    if (tokens.empty() || tokens[0] != "position") {
        return false;
    }
    return load_position_from_tokens(tokens, 1, next);
}

std::uint64_t compute_nps(std::uint64_t nodes, std::uint64_t elapsed_ms) {
    if (elapsed_ms == 0) {
        return nodes * 1000;
    }
    return nodes * 1000 / elapsed_ms;
}

const char* terminal_reason_text(const TerminalStatus& status) {
    switch (status.reason) {
        case TerminalReason::DeclarationWin:
            return "declaration_win";
        case TerminalReason::Repetition:
            return "repetition";
        case TerminalReason::PerpetualCheck:
            return "perpetual_check";
        case TerminalReason::Impasse:
            return "impasse";
        case TerminalReason::MoveLimit:
            return "move_limit";
        case TerminalReason::TryRule:
            return "try_rule";
        case TerminalReason::None:
        default:
            return "none";
    }
}

const char* terminal_outcome_text(const TerminalStatus& status) {
    switch (status.outcome) {
        case TerminalOutcome::Win:
            return "win";
        case TerminalOutcome::Draw:
            return "draw";
        case TerminalOutcome::Loss:
            return "loss";
        case TerminalOutcome::None:
        default:
            return "none";
    }
}

const char* tsume_status_text(TsumeStatus status) {
    switch (status) {
        case TsumeStatus::Mate: return "mate";
        case TsumeStatus::NoMate: return "nomate";
        case TsumeStatus::Limit: return "depthlimit";
        case TsumeStatus::Timeout: return "timeout";
        case TsumeStatus::Cancelled: return "cancelled";
    }
    return "unknown";
}

}  // namespace shogi::usi

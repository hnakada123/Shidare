#include "usi_protocol.h"

#include <charconv>
#include <iostream>
#include <mutex>

namespace shogi::usi {

namespace {

constexpr bool is_ws(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

}  // namespace

ProtocolOutput::~ProtocolOutput() {
    static std::mutex output_mutex;
    std::lock_guard<std::mutex> lock(output_mutex);
    std::cout << str() << std::flush;
}

std::vector<std::string> split_tokens(std::string_view line) {
    std::vector<std::string> tokens;
    std::size_t pos = 0;
    while (pos < line.size()) {
        while (pos < line.size() && is_ws(line[pos])) ++pos;
        if (pos >= line.size()) break;
        const std::size_t start = pos;
        while (pos < line.size() && !is_ws(line[pos])) ++pos;
        tokens.emplace_back(line.substr(start, pos - start));
    }
    return tokens;
}

std::optional<ParsedSetOption> parse_setoption_command(std::string_view line) {
    std::size_t pos = 0;
    auto next_span = [&]() -> std::pair<std::size_t, std::size_t> {
        while (pos < line.size() && is_ws(line[pos])) ++pos;
        const std::size_t start = pos;
        while (pos < line.size() && !is_ws(line[pos])) ++pos;
        return {start, pos};
    };

    const auto [c0, c1] = next_span();
    if (line.substr(c0, c1 - c0) != "setoption") return std::nullopt;
    const auto [k0, k1] = next_span();
    if (line.substr(k0, k1 - k0) != "name") return std::nullopt;

    const auto [n0, n1] = next_span();
    if (n0 == n1) return std::nullopt;

    ParsedSetOption parsed;
    parsed.name.assign(line.substr(n0, n1 - n0));

    // オプション名と "value" の間に続く語があれば名前に含め、"value" 以降の生文字列を保持する。
    while (true) {
        const auto [t0, t1] = next_span();
        if (t0 == t1) break;
        const std::string_view tok = line.substr(t0, t1 - t0);
        if (tok == "value") {
            parsed.has_value = true;
            // "value" 直後の区切り空白を 1 つ（連続空白がパスの先頭にならないよう全区切り空白）飛ばし、
            // 以降の連続空白を含む生文字列を末尾の \r/\n のみ落としてそのまま渡す。
            while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
            std::size_t end = line.size();
            while (end > pos && (line[end - 1] == '\r' || line[end - 1] == '\n')) --end;
            parsed.value.assign(line.substr(pos, end - pos));
            break;
        }
        parsed.name.push_back(' ');
        parsed.name.append(tok);
    }
    return parsed;
}

int parse_int(std::string_view token, int fallback) {
    if (token.empty()) return fallback;
    int value = 0;
    const char* begin = token.data();
    const char* end = begin + token.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) return fallback;
    return value;
}

long long parse_int64(std::string_view token, long long fallback) {
    if (token.empty()) return fallback;
    long long value = 0;
    const char* begin = token.data();
    const char* end = begin + token.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) return fallback;
    return value;
}

std::uint64_t parse_uint64(std::string_view token, std::uint64_t fallback) {
    if (token.empty() || token[0] == '-') return fallback;
    std::uint64_t value = 0;
    const char* begin = token.data();
    const char* end = begin + token.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) return fallback;
    return value;
}

bool parse_bool_option(std::string_view token, bool fallback) {
    if (token == "true" || token == "1") return true;
    if (token == "false" || token == "0") return false;
    return fallback;
}

std::optional<EnteringKingRule> parse_entering_king_rule(std::string_view token) {
    if (token == "NoEnteringKing") return EnteringKingRule::NoEnteringKing;
    if (token == "CSARule24") return EnteringKingRule::CSARule24;
    if (token == "CSARule24H") return EnteringKingRule::CSARule24H;
    if (token == "CSARule27") return EnteringKingRule::CSARule27;
    if (token == "CSARule27H") return EnteringKingRule::CSARule27H;
    if (token == "TryRule") return EnteringKingRule::TryRule;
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

bool load_position_from_command(std::string_view line, Position& next) {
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
        case TerminalReason::DeclarationWin: return "declaration_win";
        case TerminalReason::Repetition: return "repetition";
        case TerminalReason::PerpetualCheck: return "perpetual_check";
        case TerminalReason::Impasse: return "impasse";
        case TerminalReason::MoveLimit: return "move_limit";
        case TerminalReason::TryRule: return "try_rule";
        case TerminalReason::None:
        default: return "none";
    }
}

const char* terminal_outcome_text(const TerminalStatus& status) {
    switch (status.outcome) {
        case TerminalOutcome::Win: return "win";
        case TerminalOutcome::Draw: return "draw";
        case TerminalOutcome::Loss: return "loss";
        case TerminalOutcome::None:
        default: return "none";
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

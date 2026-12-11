#pragma once

// USI の入出力に共通する小さな部品: 1 行単位の排他出力、字句の分割、数値と真偽値の厳密読み取り、
// setoption 生文字列スライス、position コマンドの解釈、終局理由・詰み探索結果の表記。

#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "position.h"
#include "tsume.h"

namespace shogi::usi {

// 一行分を組み立ててから排他出力する。isready と探索通知の混在を防ぐ。
class ProtocolOutput : public std::ostringstream {
public:
    ~ProtocolOutput() override;
};

struct ParsedSetOption {
    std::string name;
    std::string value;
    bool has_value = false;
};

std::vector<std::string> split_tokens(std::string_view line);
// setoption name <name> [value <raw-value>] をパースし、value 内の連続空白をそのまま保持する。
std::optional<ParsedSetOption> parse_setoption_command(std::string_view line);

// 読めない値は fallback を返す（すべて std::from_chars で厳密検証する）。
int parse_int(std::string_view token, int fallback = 0);
long long parse_int64(std::string_view token, long long fallback = 0);
std::uint64_t parse_uint64(std::string_view token, std::uint64_t fallback = 0);
// true/1 と false/0 以外は fallback を返す。
bool parse_bool_option(std::string_view token, bool fallback = false);
std::optional<EnteringKingRule> parse_entering_king_rule(std::string_view token);

struct PositionLoadOptions {
    bool tsume = false;                  // 詰将棋の局面として読む（攻め方の玉がない局面も受け付ける）
    bool reject_after_terminal = false;  // 終局した局面に続く手を不正とする
};
// tokens[index] 以降の "startpos|sfen ... [moves ...]" を next に読み込む。規則は next のものを使う。
bool load_position_from_tokens(const std::vector<std::string>& tokens, std::size_t index, Position& next,
                               const PositionLoadOptions& options = {});
// "position ..." の 1 行を next に読み込む。
bool load_position_from_command(std::string_view line, Position& next);

std::uint64_t compute_nps(std::uint64_t nodes, std::uint64_t elapsed_ms);
const char* terminal_reason_text(const TerminalStatus& status);
const char* terminal_outcome_text(const TerminalStatus& status);
const char* tsume_status_text(TsumeStatus status);

}  // namespace shogi::usi

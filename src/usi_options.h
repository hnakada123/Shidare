#pragma once

// USI オプションの宣言。名前・型・既定値・範囲と、値を受け取ったときの処理を 1 か所にまとめ、
// usi への応答（option name ...）と setoption の両方がこの表を使う。

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace shogi::usi {

inline constexpr int kDefaultMultiPv = 1;
inline constexpr int kMaxMultiPv = 32;
inline constexpr int kDefaultThreads = 1;
inline constexpr int kMaxThreads = 128;
inline constexpr bool kDefaultUsiPonder = false;
inline constexpr std::size_t kMinHashSizeMb = 1;
inline constexpr std::size_t kMaxHashSizeMb = 65536;
inline constexpr int kDefaultResignValue = 99999;
inline constexpr int kMaxResignValue = 99999;
inline constexpr int kMaxOptionMillis = 600000;
inline constexpr int kMaxSlowMover = 1000;
inline constexpr long long kMaxNodesLimit = 10000000000LL;
inline constexpr bool kDefaultOwnBook = true;
inline constexpr const char* kDefaultBookDir = "book";
inline constexpr const char* kDefaultBookFile = "shidare_book.db";
inline constexpr const char* kNoBook = "no_book";

enum class OptionType { Check, Spin, Combo, String };

struct Option {
    std::string name;
    OptionType type = OptionType::String;
    std::string default_value;
    long long min = 0;               // spin の範囲
    long long max = 0;
    std::vector<std::string> vars;   // combo の選択肢
    bool listed = true;              // false なら usi には出さず setoption だけで受け付ける別名
    std::function<void(const std::string& value)> apply;  // setoption の value 以降の文字列を受け取る
};

// check: true/1 と false/0 以外は既定値として扱う。
Option check_option(std::string name, bool default_value, std::function<void(bool)> apply);
// spin: 読めない値は既定値とし、範囲に収めてから渡す。
Option spin_option(std::string name, int default_value, int min, int max, std::function<void(int)> apply);
Option spin_option_i64(std::string name, long long default_value, long long min, long long max,
                       std::function<void(long long)> apply);
Option combo_option(std::string name, std::string default_value, std::vector<std::string> vars,
                    std::function<void(const std::string&)> apply);
Option string_option(std::string name, std::string default_value, std::function<void(const std::string&)> apply);
// 同じ処理を別の名前で受け付ける。
Option alias_option(std::string name, Option target, bool listed);

// usi コマンドへ返す "option name ..." の 1 行（改行なし）。
std::string option_line(const Option& option);
const Option* find_option(const std::vector<Option>& options, const std::string& name);

}  // namespace shogi::usi

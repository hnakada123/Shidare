#pragma once

// USI オプションレジストリ。コンストラクタで 1 回だけ構築し、
// usi 応答と O(1) の setoption 適用・無効化ポリシー・combo 厳密検証を一元管理する。

#include <cstddef>
#include <functional>
#include <ostream>
#include <string>
#include <unordered_map>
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

enum class OptionType { Check, Spin, Combo, String, Filename };

// オプション適用前後に必要な探索状態への影響。
enum class InvalidationPolicy {
    None,         // 次の go から自然に反映
    StopSearch,   // 実行中の探索を止めてから適用
    ClearSearch,  // 探索を止めて適用した後、置換表と履歴を消去
};

struct Option {
    std::string name;
    OptionType type = OptionType::String;
    std::string default_value;
    std::function<std::string()> dynamic_default;  // 設定時は usi 応答で現在値を既定値欄に出す
    long long min = 0;                             // spin の範囲
    long long max = 0;
    std::vector<std::string> vars;                 // combo の許可値
    bool listed = true;                            // false なら usi には出さず setoption のみ受理
    InvalidationPolicy invalidation = InvalidationPolicy::None;
    std::function<void(const std::string& value)> apply;
};

Option check_option(std::string name, bool default_value, std::function<void(bool)> apply,
                    InvalidationPolicy invalidation = InvalidationPolicy::None);
Option spin_option(std::string name, int default_value, int min, int max, std::function<void(int)> apply,
                   InvalidationPolicy invalidation = InvalidationPolicy::None);
Option spin_option_i64(std::string name, long long default_value, long long min, long long max,
                       std::function<void(long long)> apply,
                       InvalidationPolicy invalidation = InvalidationPolicy::None);
// combo: vars に含まれない値は無視する（厳密検証）。
Option combo_option(std::string name, std::string default_value, std::vector<std::string> vars,
                    std::function<void(const std::string&)> apply,
                    InvalidationPolicy invalidation = InvalidationPolicy::None);
Option string_option(std::string name, std::string default_value, std::function<void(const std::string&)> apply,
                     InvalidationPolicy invalidation = InvalidationPolicy::None);
Option filename_option(std::string name, std::string default_value, std::function<void(const std::string&)> apply,
                       InvalidationPolicy invalidation = InvalidationPolicy::None);
Option alias_option(std::string name, Option target, bool listed);

// usi コマンドへ返す "option name ..." の 1 行（改行なし）。
std::string option_line(const Option& option);

class OptionRegistry {
public:
    void add(Option option);
    void add_alias(std::string alias_name, const std::string& target_name, bool listed);

    const Option* find(const std::string& name) const;
    bool apply(const std::string& name, const std::string& value,
               const std::function<void(InvalidationPolicy)>& before_apply,
               const std::function<void(InvalidationPolicy)>& after_apply) const;

    void write_usi_options(std::ostream& out) const;
    const std::vector<Option>& all() const { return options_; }

private:
    std::vector<Option> options_;
    std::unordered_map<std::string, std::size_t> index_by_name_;
};

}  // namespace shogi::usi

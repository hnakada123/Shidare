#include "usi_options.h"

#include "usi_protocol.h"

#include <algorithm>
#include <utility>

namespace shogi::usi {

Option check_option(std::string name, bool default_value, std::function<void(bool)> apply) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::Check;
    option.default_value = default_value ? "true" : "false";
    option.apply = [default_value, apply = std::move(apply)](const std::string& value) {
        apply(parse_bool_option(value, default_value));
    };
    return option;
}

Option spin_option(std::string name, int default_value, int min, int max, std::function<void(int)> apply) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::Spin;
    option.default_value = std::to_string(default_value);
    option.min = min;
    option.max = max;
    option.apply = [default_value, min, max, apply = std::move(apply)](const std::string& value) {
        apply(std::clamp(parse_int(value, default_value), min, max));
    };
    return option;
}

Option spin_option_i64(std::string name, long long default_value, long long min, long long max,
                       std::function<void(long long)> apply) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::Spin;
    option.default_value = std::to_string(default_value);
    option.min = min;
    option.max = max;
    option.apply = [default_value, min, max, apply = std::move(apply)](const std::string& value) {
        long long parsed = default_value;
        try {
            std::size_t used = 0;
            const long long v = std::stoll(value, &used);
            if (used == value.size()) parsed = v;
        } catch (...) {
        }
        apply(std::clamp(parsed, min, max));
    };
    return option;
}

Option combo_option(std::string name, std::string default_value, std::vector<std::string> vars,
                    std::function<void(const std::string&)> apply) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::Combo;
    option.default_value = std::move(default_value);
    option.vars = std::move(vars);
    option.apply = std::move(apply);
    return option;
}

Option string_option(std::string name, std::string default_value, std::function<void(const std::string&)> apply) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::String;
    option.default_value = std::move(default_value);
    option.apply = std::move(apply);
    return option;
}

Option alias_option(std::string name, Option target, bool listed) {
    target.name = std::move(name);
    target.listed = listed;
    return target;
}

std::string option_line(const Option& option) {
    std::string line = "option name " + option.name + " type ";
    switch (option.type) {
        case OptionType::Check:
            line += "check default " + option.default_value;
            break;
        case OptionType::Spin:
            line += "spin default " + option.default_value + " min " + std::to_string(option.min) + " max " +
                    std::to_string(option.max);
            break;
        case OptionType::Combo:
            line += "combo default " + option.default_value;
            for (const auto& var : option.vars) line += " var " + var;
            break;
        case OptionType::String:
            line += "string default " + option.default_value;
            break;
    }
    return line;
}

const Option* find_option(const std::vector<Option>& options, const std::string& name) {
    const auto it = std::find_if(options.begin(), options.end(),
                                 [&](const Option& option) { return option.name == name; });
    return it == options.end() ? nullptr : &*it;
}

}  // namespace shogi::usi

#include "usi_options.h"

#include "usi_protocol.h"

#include <algorithm>
#include <utility>

namespace shogi::usi {

Option check_option(std::string name, bool default_value, std::function<void(bool)> apply,
                    InvalidationPolicy invalidation) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::Check;
    option.default_value = default_value ? "true" : "false";
    option.invalidation = invalidation;
    option.apply = [default_value, apply = std::move(apply)](const std::string& value) {
        if (apply) apply(parse_bool_option(value, default_value));
    };
    return option;
}

Option spin_option(std::string name, int default_value, int min, int max, std::function<void(int)> apply,
                   InvalidationPolicy invalidation) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::Spin;
    option.default_value = std::to_string(default_value);
    option.min = min;
    option.max = max;
    option.invalidation = invalidation;
    option.apply = [default_value, min, max, apply = std::move(apply)](const std::string& value) {
        if (apply) apply(std::clamp(parse_int(value, default_value), min, max));
    };
    return option;
}

Option spin_option_i64(std::string name, long long default_value, long long min, long long max,
                       std::function<void(long long)> apply, InvalidationPolicy invalidation) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::Spin;
    option.default_value = std::to_string(default_value);
    option.min = min;
    option.max = max;
    option.invalidation = invalidation;
    option.apply = [default_value, min, max, apply = std::move(apply)](const std::string& value) {
        if (apply) apply(std::clamp(parse_int64(value, default_value), min, max));
    };
    return option;
}

Option combo_option(std::string name, std::string default_value, std::vector<std::string> vars,
                    std::function<void(const std::string&)> apply, InvalidationPolicy invalidation) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::Combo;
    option.default_value = std::move(default_value);
    option.vars = std::move(vars);
    option.invalidation = invalidation;
    const auto allowed = option.vars;
    option.apply = [allowed, apply = std::move(apply)](const std::string& value) {
        if (std::find(allowed.begin(), allowed.end(), value) == allowed.end()) {
            return;
        }
        if (apply) apply(value);
    };
    return option;
}

Option string_option(std::string name, std::string default_value, std::function<void(const std::string&)> apply,
                     InvalidationPolicy invalidation) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::String;
    option.default_value = std::move(default_value);
    option.invalidation = invalidation;
    option.apply = std::move(apply);
    return option;
}

Option filename_option(std::string name, std::string default_value, std::function<void(const std::string&)> apply,
                       InvalidationPolicy invalidation) {
    Option option;
    option.name = std::move(name);
    option.type = OptionType::Filename;
    option.default_value = std::move(default_value);
    option.invalidation = invalidation;
    option.apply = std::move(apply);
    return option;
}

Option alias_option(std::string name, Option target, bool listed) {
    target.name = std::move(name);
    target.listed = listed;
    return target;
}

std::string option_line(const Option& option) {
    const std::string def = option.dynamic_default ? option.dynamic_default() : option.default_value;
    std::string line = "option name " + option.name + " type ";
    switch (option.type) {
        case OptionType::Check:
            line += "check default " + def;
            break;
        case OptionType::Spin:
            line += "spin default " + def + " min " + std::to_string(option.min) + " max " +
                    std::to_string(option.max);
            break;
        case OptionType::Combo:
            line += "combo default " + def;
            for (const auto& var : option.vars) line += " var " + var;
            break;
        case OptionType::String:
            line += "string default " + def;
            break;
        case OptionType::Filename:
            line += "filename default " + def;
            break;
    }
    return line;
}

void OptionRegistry::add(Option option) {
    const std::size_t idx = options_.size();
    index_by_name_[option.name] = idx;
    options_.push_back(std::move(option));
}

void OptionRegistry::add_alias(std::string alias_name, const std::string& target_name, bool listed) {
    const Option* target = find(target_name);
    if (!target) return;
    add(alias_option(std::move(alias_name), *target, listed));
}

const Option* OptionRegistry::find(const std::string& name) const {
    const auto it = index_by_name_.find(name);
    return it == index_by_name_.end() ? nullptr : &options_[it->second];
}

bool OptionRegistry::apply(const std::string& name, const std::string& value,
                           const std::function<void(InvalidationPolicy)>& before_apply,
                           const std::function<void(InvalidationPolicy)>& after_apply) const {
    const Option* option = find(name);
    if (!option) return false;
    if (before_apply) before_apply(option->invalidation);
    if (option->apply) option->apply(value);
    if (after_apply) after_apply(option->invalidation);
    return true;
}

void OptionRegistry::write_usi_options(std::ostream& out) const {
    for (const auto& option : options_) {
        if (option.listed) {
            out << option_line(option) << '\n';
        }
    }
}

}  // namespace shogi::usi

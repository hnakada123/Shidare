// USI 拡張コマンド eval（評価値・特徴量・静止探索・学習用局面の診断）。

#include "usi_diagnostics.h"

#include "search_diagnostics.h"
#include "usi_protocol.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>

namespace shogi {

using namespace usi;

namespace {

class JsonWriter {
public:
    explicit JsonWriter(std::ostream& out) : out_(out) {}

    void write_string(std::string_view s) {
        out_.put('"');
        for (char ch : s) {
            switch (ch) {
                case '"': out_ << "\\\""; break;
                case '\\': out_ << "\\\\"; break;
                case '\b': out_ << "\\b"; break;
                case '\f': out_ << "\\f"; break;
                case '\n': out_ << "\\n"; break;
                case '\r': out_ << "\\r"; break;
                case '\t': out_ << "\\t"; break;
                default:
                    if (static_cast<unsigned char>(ch) < 0x20U) {
                        static constexpr char kHex[] = "0123456789abcdef";
                        out_ << "\\u00" << kHex[(ch >> 4) & 0xF] << kHex[ch & 0xF];
                    } else {
                        out_.put(ch);
                    }
                    break;
            }
        }
        out_.put('"');
    }

    void write_key(std::string_view key, bool leading_comma = false) {
        if (leading_comma) out_.put(',');
        write_string(key);
        out_.put(':');
    }

    void write_bool(bool value) { out_ << (value ? "true" : "false"); }

    template <typename Int>
    void write_int(Int value) { out_ << value; }

    void write_string_array(const std::vector<std::string>& items) {
        out_.put('[');
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (i) out_.put(',');
            write_string(items[i]);
        }
        out_.put(']');
    }

    std::ostream& raw() { return out_; }

private:
    std::ostream& out_;
};

}  // namespace

bool DiagnosticsRunner::handle(const std::vector<std::string>& tokens,
                               const Position& position,
                               bool position_valid,
                               const Evaluator& evaluator,
                               const EngineConfig& config,
                               const std::function<void()>& before_run) {
    if (tokens.empty() || tokens[0] != "eval") {
        return false;
    }

    if (tokens.size() >= 2 && tokens[1] == "sample") {
        if (before_run) before_run();
        SearchOptions options = config.parse_go_tokens(tokens, 2, position);
        options.node_limit = options.node_limit ? options.node_limit : 3000;
        std::size_t limit = 64;
        std::uint64_t seed = 1;
        for (std::size_t i = 2; i + 1 < tokens.size(); ++i) {
            if (tokens[i] == "limit") {
                limit = static_cast<std::size_t>(std::clamp(parse_int(tokens[++i], 64), 1, 1024));
            } else if (tokens[i] == "seed") {
                seed = parse_uint64(tokens[++i], 1);
            }
        }
        std::atomic_bool stop{false};
        const auto result = position_valid
                                ? sample_search_positions(evaluator, position, options, stop, limit, seed)
                                : EvaluationSamples{};
        ProtocolOutput out;
        out << "info string samples ";
        JsonWriter json(out);
        json.raw() << '{';
        json.write_key("nodes");
        json.write_int(result.nodes);
        json.write_key("eligible_positions", true);
        json.write_int(result.eligible_positions);
        json.write_key("positions", true);
        json.raw() << '[';
        for (std::size_t i = 0; i < result.positions.size(); ++i) {
            if (i) json.raw() << ',';
            const auto& sample = result.positions[i];
            json.raw() << '{';
            json.write_key("sfen");
            json.write_string(sample.sfen);
            json.write_key("score_cp", true);
            json.write_int(sample.score_cp);
            json.write_key("ply", true);
            json.write_int(sample.ply);
            json.write_key("moves", true);
            json.write_string_array(sample.moves);
            json.raw() << '}';
        }
        json.raw() << "]}" << std::endl;
        return true;
    }

    if (tokens.size() >= 2 && tokens[1] == "qsearch") {
        if (before_run) before_run();
        SearchOptions options = config.parse_go_tokens(tokens, 2, position);
        options.node_limit = options.node_limit ? options.node_limit : 100000;
        int max_qply = 12;
        for (std::size_t i = 2; i + 1 < tokens.size(); ++i) {
            if (tokens[i] == "maxply") {
                max_qply = std::clamp(parse_int(tokens[++i], 12), 0, 12);
            }
        }
        std::atomic_bool stop{false};
        auto result = QsearchResult{};
        if (position_valid) result = diagnose_qsearch_leaf(evaluator, position, options, stop, max_qply);
        else result.reason = "invalid_position";

        ProtocolOutput out;
        out << "info string qsearch ";
        JsonWriter json(out);
        json.raw() << '{';
        json.write_key("score_cp");
        json.write_int(result.score_cp);
        json.write_key("leaf_score_cp", true);
        json.write_int(result.leaf_score_cp);
        json.write_key("pv", true);
        json.write_string_array(result.pv);
        json.write_key("leaf_sfen", true);
        json.write_string(result.leaf_sfen);
        json.write_key("leaf_in_check", true);
        json.write_bool(result.leaf_in_check);
        json.write_key("complete", true);
        json.write_bool(result.complete);
        json.write_key("terminal", true);
        json.write_bool(result.terminal);
        json.write_key("nodes", true);
        json.write_int(result.nodes);
        json.write_key("reason", true);
        json.write_string(result.reason);
        json.raw() << '}' << std::endl;
        return true;
    }

    if (tokens.size() == 2 && tokens[1] == "features") {
        if (before_run) before_run();
        if (!position_valid) {
            ProtocolOutput{} << "info string eval_features {\"error\":\"invalid_position\"}" << std::endl;
            return true;
        }
        const auto features = extract_evaluation_features(position);
        ProtocolOutput out;
        out << "info string eval_features ";
        JsonWriter json(out);
        json.raw() << '{';
        json.write_key("perspective");
        json.write_string("black");
        json.write_key("names", true);
        json.raw() << '[';
        for (std::size_t i = 0; i < features.size(); ++i) {
            if (i) json.raw() << ',';
            json.write_string(kEvaluationFeatureNames[i]);
        }
        json.raw() << ']';
        json.write_key("values", true);
        json.raw() << '[';
        for (std::size_t i = 0; i < features.size(); ++i) {
            if (i) json.raw() << ',';
            json.write_int(features[i]);
        }
        json.raw() << ']';
        json.write_key("sfen", true);
        json.write_string(position.to_sfen());
        json.raw() << '}' << std::endl;
        return true;
    }

    if (tokens.size() == 1) {
        if (before_run) before_run();
        if (!position_valid) {
            ProtocolOutput{} << "info string eval invalid_position" << std::endl;
            return true;
        }
        ProtocolOutput{} << "info string eval " << evaluator.evaluate(position)
                         << " hce " << evaluator.evaluate_handcrafted(position)
                         << " progress " << evaluation_progress(position) << std::endl;
        return true;
    }

    return false;
}

}  // namespace shogi

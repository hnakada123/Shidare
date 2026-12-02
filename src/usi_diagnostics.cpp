// USI 拡張コマンド eval（評価値・特徴量・静止探索・学習用局面の診断）。

#include "evaluation.h"
#include "usi_engine.h"
#include "usi_protocol.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>

namespace shogi {

using namespace usi;

bool UsiEngine::handle_diagnostic_command(const std::string& line) {
    if (line == "eval sample" || line.rfind("eval sample ", 0) == 0) {
        stop_search();
        SearchOptions options = parse_go_options("go " + line.substr(11));
        options.node_limit = options.node_limit ? options.node_limit : 3000;
        std::size_t limit = 64;
        std::uint64_t seed = 1;
        const auto tokens = split_tokens(line);
        for (std::size_t i = 2; i + 1 < tokens.size(); ++i) {
            if (tokens[i] == "limit") limit = static_cast<std::size_t>(std::clamp(parse_int(tokens[++i], 64), 1, 1024));
            else if (tokens[i] == "seed") seed = parse_uint64(tokens[++i], 1);
        }
        std::atomic_bool stop{false};
        Search diagnostic(evaluator_);
        const auto result = position_valid_ ? diagnostic.sample_qsearch_positions(position_, options, stop, limit, seed)
                                            : EvaluationSamples{};
        ProtocolOutput out;
        out << "info string samples {\"nodes\":" << result.nodes
            << ",\"eligible_positions\":" << result.eligible_positions << ",\"positions\":[";
        for (std::size_t i = 0; i < result.positions.size(); ++i) {
            if (i) out << ',';
            const auto& sample = result.positions[i];
            out << "{\"sfen\":\"" << sample.sfen << "\",\"score_cp\":" << sample.score_cp
                << ",\"ply\":" << sample.ply << ",\"moves\":[";
            for (std::size_t j = 0; j < sample.moves.size(); ++j) {
                if (j) out << ',';
                out << '\"' << sample.moves[j] << '\"';
            }
            out << "]}";
        }
        out << "]}" << std::endl;
        return true;
    }
    if (line == "eval qsearch" || line.rfind("eval qsearch ", 0) == 0) {
        stop_search();
        SearchOptions options = parse_go_options("go " + line.substr(12));
        options.node_limit = options.node_limit ? options.node_limit : 100000;
        int max_qply = 12;
        const auto tokens = split_tokens(line);
        for (std::size_t i = 2; i + 1 < tokens.size(); ++i)
            if (tokens[i] == "maxply") max_qply = std::clamp(parse_int(tokens[++i], 12), 0, 12);
        std::atomic_bool stop{false};
        Search diagnostic(evaluator_);
        auto result = QsearchResult{};
        if (position_valid_) result = diagnostic.qsearch_leaf(position_, options, stop, max_qply);
        else result.reason = "invalid_position";
        ProtocolOutput out;
        out << "info string qsearch {\"score_cp\":" << result.score_cp
            << ",\"leaf_score_cp\":" << result.leaf_score_cp << ",\"pv\":[";
        for (std::size_t i = 0; i < result.pv.size(); ++i) {
            if (i) out << ',';
            out << '\"' << result.pv[i] << '\"';
        }
        out << "],\"leaf_sfen\":\"" << result.leaf_sfen << "\",\"leaf_in_check\":"
            << (result.leaf_in_check ? "true" : "false") << ",\"complete\":"
            << (result.complete ? "true" : "false") << ",\"terminal\":"
            << (result.terminal ? "true" : "false") << ",\"nodes\":" << result.nodes
            << ",\"reason\":\"" << result.reason << "\"}" << std::endl;
        return true;
    }
    if (line == "eval features") {
        stop_search();
        const auto features = extract_evaluation_features(position_);
        ProtocolOutput out;
        out << "info string eval_features {\"perspective\":\"black\",\"names\":[";
        for (std::size_t i = 0; i < features.size(); ++i) {
            if (i) out << ',';
            out << '\"' << kEvaluationFeatureNames[i] << '\"';
        }
        out << "],\"values\":[";
        for (std::size_t i = 0; i < features.size(); ++i) {
            if (i) out << ',';
            out << features[i];
        }
        out << "],\"sfen\":\"" << position_.to_sfen() << "\"}" << std::endl;
        return true;
    }
    if (line == "eval") {
        stop_search();
        ProtocolOutput{} << "info string eval " << evaluator_.evaluate(position_)
                         << " hce " << evaluator_.evaluate_handcrafted(position_)
                         << " progress " << evaluation_progress(position_) << std::endl;
        return true;
    }
    return false;
}

}  // namespace shogi

#include "evaluation.h"
#include "position.h"
#include "test_support.h"

#include <cmath>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>

using namespace shogi;

int run_evaluation_weights_tests() {
    const auto previous = get_evaluation_weights();
    reset_evaluation_weights();
    Position position;
    std::mt19937 random(714);
    for (int ply = 0; ply < 150; ++ply) {
        const auto features = extract_evaluation_features(position);
        const int score = std::accumulate(features.begin(), features.end(), 0);
        CHECK(evaluate_handcrafted_position(position) ==
              (position.side_to_move() == Color::Black ? score : -score));
        const auto moves = position.generate_legal_moves();
        if (moves.empty()) break;
        position.do_move(moves[random() % moves.size()]);
    }
    position.set_startpos();
    auto weights = kDefaultEvaluationWeights;
    weights.back() = 2;
    std::string error;
    const auto generation = get_evaluation_generation();
    CHECK(set_evaluation_weights(weights, &error));
    CHECK(error.empty());
    CHECK(get_evaluation_generation() > generation);
    CHECK(evaluate_handcrafted_position(position) == 24);
    const auto valid_generation = get_evaluation_generation();
    for (double invalid : {-1.0, 4.01, std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity()}) {
        auto bad = weights;
        bad[0] = invalid;
        CHECK(!set_evaluation_weights(bad, &error));
        CHECK(!error.empty());
        CHECK(get_evaluation_weights() == weights);
        CHECK(get_evaluation_generation() == valid_generation);
    }
    const auto path = std::filesystem::temp_directory_path() /
        ("shidare-hce-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::ostringstream contents;
    contents << "SHIDARE_HCE 1\n";
    for (std::size_t i = 0; i < weights.size(); ++i)
        contents << kEvaluationFeatureNames[i] << ' ' << weights[i] << '\n';
    const auto write = [&](const std::string& text) { std::ofstream file(path); file << text; };
    write(contents.str());
    CHECK(load_evaluation_weights(path.string(), error));
    CHECK(get_evaluation_weights() == weights);
    const auto loaded_generation = get_evaluation_generation();
    for (const auto& invalid : {std::string("SHIDARE_HCE 2\n"), std::string("SHIDARE_HCE 1\nmaterial nan\n"),
                               contents.str() + "unexpected 1\n", contents.str().substr(0, 40)}) {
        write(invalid);
        CHECK(!load_evaluation_weights(path.string(), error));
        CHECK(!error.empty());
        CHECK(get_evaluation_weights() == weights);
        CHECK(get_evaluation_generation() == loaded_generation);
    }
    std::filesystem::remove(path);
    CHECK(!load_evaluation_weights(path.string(), error));
    CHECK(get_evaluation_generation() == loaded_generation);
    CHECK(set_evaluation_weights(previous));
    return test_support::failure_count();
}

#include "evaluation.h"
#include "position.h"
#include "test_fixtures.h"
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

TEST_CASE(evaluation_weights) {
    Evaluator evaluator;
    Position position;
    std::mt19937 random(714);
    for (int ply = 0; ply < 150; ++ply) {
        const auto features = extract_evaluation_features(position);
        const int score = std::accumulate(features.begin(), features.end(), 0);
        CHECK(evaluator.evaluate_handcrafted(position) ==
              (position.side_to_move() == Color::Black ? score : -score));
        const auto moves = position.generate_legal_moves();
        if (moves.empty()) break;
        position.do_move(moves[random() % moves.size()]);
    }
    position.set_startpos();
    auto weights = kDefaultEvaluationWeights;
    weights.back() = 2;
    std::string error;
    const auto id = evaluator.id();
    CHECK(evaluator.set_weights(weights, &error));
    CHECK(error.empty());
    CHECK(evaluator.id() != id);
    CHECK_EQ(evaluator.evaluate_handcrafted(position), 24);
    CHECK_EQ(evaluator.evaluate(position), 24);
    // 他の Evaluator と既定の手作り評価には影響しない。
    CHECK_EQ(evaluate_handcrafted_position(position), 12);
    CHECK(Evaluator{}.evaluate(position) == 12);
    const auto valid_id = evaluator.id();
    for (double invalid : {-1.0, 4.01, std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity()}) {
        auto bad = weights;
        bad[0] = invalid;
        CHECK(!evaluator.set_weights(bad, &error));
        CHECK(!error.empty());
        CHECK_EQ(evaluator.weights(), weights);
        CHECK_EQ(evaluator.id(), valid_id);
    }
    const test_fixtures::TempPath temp(".hce");
    const auto& path = temp.path();
    std::ostringstream contents;
    contents << "SHIDARE_HCE 1\n";
    for (std::size_t i = 0; i < weights.size(); ++i)
        contents << kEvaluationFeatureNames[i] << ' ' << weights[i] << '\n';
    const auto write = [&](const std::string& text) { std::ofstream file(path); file << text; };
    write(contents.str());
    Evaluator loaded;
    CHECK(loaded.load_weights(path.string(), error));
    CHECK_EQ(loaded.weights(), weights);
    const auto loaded_id = loaded.id();
    CHECK(loaded_id != 0);
    for (const auto& invalid : {std::string("SHIDARE_HCE 2\n"), std::string("SHIDARE_HCE 1\nmaterial nan\n"),
                               contents.str() + "unexpected 1\n", contents.str().substr(0, 40)}) {
        write(invalid);
        CHECK(!loaded.load_weights(path.string(), error));
        CHECK(!error.empty());
        CHECK_EQ(loaded.weights(), weights);
        CHECK_EQ(loaded.id(), loaded_id);
    }
    std::filesystem::remove(path);
    CHECK(!loaded.load_weights(path.string(), error));
    CHECK_EQ(loaded.id(), loaded_id);

    // ディレクトリおよび上限超過（>64 KiB）の重みファイルは拒否する。
    const test_fixtures::TempPath dir_holder("-dir");
    std::error_code ec;
    std::filesystem::create_directories(dir_holder.path(), ec);
    CHECK(!ec);
    CHECK(!loaded.load_weights(dir_holder.path(), error));
    CHECK(error.find("not a regular file") != std::string::npos);

    write(std::string(70000, 'A'));
    CHECK(!loaded.load_weights(path, error));
    CHECK(error.find("too large") != std::string::npos);

    loaded.reset_weights();
    CHECK(loaded.default_weights());
    CHECK(loaded.id() != loaded_id);
}

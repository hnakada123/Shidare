#include "test_fixtures.h"

#include <atomic>
#include <chrono>
#include <system_error>

namespace test_fixtures {

using namespace shogi;

Position rotate(const Position& position) {
    Position result;
    result.clear_board();
    for (int square = 0; square < kSquareCount; ++square) {
        const int piece = position.piece_at(square);
        if (piece) result.set_piece(kSquareCount - 1 - square, opposite(piece_color(piece)), piece_type(piece));
    }
    for (const Color color : {Color::Black, Color::White}) {
        for (int kind = 1; kind <= 7; ++kind) {
            const auto type = static_cast<PieceType>(kind);
            result.set_hand_count(opposite(color), type, position.hand_count(color, type));
        }
    }
    result.set_side_to_move(opposite(position.side_to_move()));
    return result;
}

TempPath::TempPath(const std::string& suffix) {
    static std::atomic<unsigned> counter{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("shidare-test-" + std::to_string(stamp) + "-" + std::to_string(counter.fetch_add(1)) + suffix);
}

TempPath::~TempPath() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
}

NnueV3Parameters random_v3_parameters(int l1_half, int l2, NnueV3Activation activation, std::uint32_t seed) {
    NnueV3Parameters p;
    p.l1_half = l1_half;
    p.l2 = l2;
    p.activation = activation;
    // SCReLU は両視点の l1_half 個ずつをそのまま、Pairwise は組の積で半分にして FC1 に入れる。
    const int fc1_in = activation == NnueV3Activation::SCReLU ? l1_half * 2 : l1_half;
    std::uint32_t state = seed;
    const auto uniform = [&state](int span, int offset) {
        state = state * 1664525U + 1013904223U;
        return static_cast<int>((state >> 16) % static_cast<std::uint32_t>(span)) - offset;
    };
    p.ft_bias.resize(static_cast<std::size_t>(l1_half));
    p.ft_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * l1_half);
    p.psqt_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * kNnueV3Buckets);
    for (auto& w : p.ft_bias) w = static_cast<std::int16_t>(uniform(90, 20));
    for (auto& w : p.ft_weights) w = static_cast<std::int16_t>(uniform(41, 20));
    for (auto& w : p.psqt_weights) w = uniform(401, 200);
    for (auto& bucket : p.buckets) {
        bucket.fc1_bias.resize(static_cast<std::size_t>(l2));
        bucket.fc1_weights.resize(static_cast<std::size_t>(l2) * fc1_in);
        bucket.fc2_weights.resize(static_cast<std::size_t>(kNnueV3L3) * l2);
        for (auto& v : bucket.fc1_bias) v = uniform(8001, 4000);
        for (auto& v : bucket.fc1_weights) v = static_cast<std::int8_t>(uniform(255, 127));
        for (auto& v : bucket.fc2_bias) v = uniform(8001, 4000);
        for (auto& v : bucket.fc2_weights) v = static_cast<std::int8_t>(uniform(255, 127));
        bucket.fc3_bias = uniform(20001, 10000);
        for (auto& v : bucket.fc3_weights) v = static_cast<std::int16_t>(uniform(4001, 2000));
    }
    p.tempo = 7;
    return p;
}

}  // namespace test_fixtures

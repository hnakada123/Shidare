#include "evaluation.h"
#include "nnue.h"
#include "position.h"
#include "test_support.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

using namespace shogi;

namespace {
Position rotate(const Position& position) {
    Position result;
    result.clear_board();
    for (int square = 0; square < 81; ++square) {
        const int piece = position.piece_at(square);
        if (piece) result.set_piece(80 - square, opposite(piece_color(piece)), piece_type(piece));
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

std::size_t feature_index(const std::string& name) {
    const auto found = std::find_if(kEvaluationFeatureNames.begin(), kEvaluationFeatureNames.end(),
                                  [&](const char* candidate) { return name == candidate; });
    CHECK(found != kEvaluationFeatureNames.end());
    return static_cast<std::size_t>(found - kEvaluationFeatureNames.begin());
}

Position safety_base() {
    Position position;
    position.clear_board();
    position.set_piece(make_square(8, 4), Color::Black, PieceType::King);
    position.set_piece(make_square(0, 0), Color::White, PieceType::King);
    return position;
}

int king_moves(const Position& position) {
    int count = 0;
    for (const Move& move : position.generate_legal_moves()) {
        if (move.piece == PieceType::King) ++count;
    }
    return count;
}

// Compare the actual king-safety component, independently of PST, mobility,
// hand bonuses and configurable weights. The paired constructions also keep
// material, progress, king squares and current-check status identical.
void check_safety_pair(const Position& safer, const Position& exposed) {
    const auto safety = feature_index("king_safety");
    const auto material = feature_index("material");
    const auto check = feature_index("check");
    for (const Color defender : {Color::Black, Color::White}) {
        const Position good = defender == Color::Black ? safer : rotate(safer);
        const Position bad = defender == Color::Black ? exposed : rotate(exposed);
        const auto good_features = extract_evaluation_features(good);
        const auto bad_features = extract_evaluation_features(bad);
        const int sign = defender == Color::Black ? 1 : -1;
        CHECK(good_features[material] == bad_features[material]);
        CHECK(good_features[check] == bad_features[check]);
        CHECK(evaluation_progress(good) == evaluation_progress(bad));
        CHECK(good.find_king(Color::Black) == bad.find_king(Color::Black));
        CHECK(good.find_king(Color::White) == bad.find_king(Color::White));
        CHECK_MSG(sign * good_features[safety] > sign * bad_features[safety],
                  "safer=" + good.to_sfen() + " exposed=" + bad.to_sfen());
    }
}

void test_king_safety_features() {
    // Moving the same gold and silver sideways changes their proximity to
    // their own king while preserving advancement and the opposing king's area.
    Position near = safety_base(), far = safety_base();
    near.set_piece(make_square(7, 3), Color::Black, PieceType::Gold);
    near.set_piece(make_square(7, 5), Color::Black, PieceType::Silver);
    far.set_piece(make_square(7, 0), Color::Black, PieceType::Gold);
    far.set_piece(make_square(7, 8), Color::Black, PieceType::Silver);
    check_safety_pair(near, far);

    // Both guards stay adjacent to the king at the same ranks. On the left
    // they defend one another as well as being covered by the king; separated
    // across the king they each have only the king's protection.
    Position connected = safety_base(), separated = safety_base();
    connected.set_piece(make_square(7, 3), Color::Black, PieceType::Gold);
    separated.set_piece(make_square(7, 3), Color::Black, PieceType::Gold);
    connected.set_piece(make_square(8, 3), Color::Black, PieceType::Silver);
    separated.set_piece(make_square(8, 5), Color::Black, PieceType::Silver);
    for (const Color defender : {Color::Black, Color::White}) {
        const Position good = defender == Color::Black ? connected : rotate(connected);
        const Position bad = defender == Color::Black ? separated : rotate(separated);
        const int gold = defender == Color::Black ? make_square(7, 3) : 80 - make_square(7, 3);
        CHECK(good.attackers_to(gold, defender).count() == 2);
        CHECK(bad.attackers_to(gold, defender).count() == 1);
        CHECK(king_moves(good) == king_moves(bad));
    }
    check_safety_pair(connected, separated);

    // The rook controls the rank above the king and the knight controls its
    // right-hand neighbor. Move the same pawn between that already-unsafe
    // neighbor and the king's sole safe flight square. Adjacency/material and
    // enemy pressure remain equal; a friendly-occupied square is not a flight.
    Position open = safety_base(), blocked = safety_base();
    for (Position* position : {&open, &blocked}) {
        position->set_piece(make_square(7, 0), Color::White, PieceType::Rook);
        position->set_piece(make_square(6, 6), Color::White, PieceType::Knight);
    }
    open.set_piece(make_square(8, 5), Color::Black, PieceType::Pawn);
    blocked.set_piece(make_square(8, 3), Color::Black, PieceType::Pawn);
    for (const Color defender : {Color::Black, Color::White}) {
        const Position good = defender == Color::Black ? open : rotate(open);
        const Position bad = defender == Color::Black ? blocked : rotate(blocked);
        CHECK(!good.is_in_check(defender));
        CHECK(!bad.is_in_check(defender));
        CHECK(king_moves(good) == 1);
        CHECK(king_moves(bad) == 0);
    }
    check_safety_pair(open, blocked);

    // Transfer the opponent's same gold from a remote square to its hand.
    // Its advancement on that rank matches the hand's progress contribution;
    // neither the board gold nor its attacks touch either king's neighborhood.
    Position board_gold = safety_base(), hand_gold = safety_base();
    board_gold.set_piece(make_square(4, 0), Color::White, PieceType::Gold);
    CHECK(hand_gold.set_hand_count(Color::White, PieceType::Gold, 1));
    for (const Color defender : {Color::Black, Color::White}) {
        Position position = defender == Color::Black ? hand_gold : rotate(hand_gold);
        position.set_side_to_move(opposite(defender));
        const auto checks = position.generate_checking_moves();
        CHECK(std::any_of(checks.begin(), checks.end(), [](const Move& move) {
            return move.drop && move.piece == PieceType::Gold;
        }));
    }
    check_safety_pair(board_gold, hand_gold);
}

void check_incremental(const NnueModel& model, const Position& before, const Move& move,
                       const NnueAccumulator& parent) {
    Position after = before;
    CHECK(after.do_move(move));
    NnueAccumulator incremental, full, alias = parent;
    model.update(after, move, move.drop ? 0 : before.piece_at(move.to), parent, incremental);
    model.refresh(after, full);
    CHECK(incremental.values == full.values);
    CHECK(incremental.king_square == full.king_square);
    CHECK(incremental.position_key == after.position_key());
    CHECK(model.evaluate(after, incremental) == model.evaluate(after, full));
    model.update(before, move, after, alias, alias);
    CHECK(alias.values == full.values);
    Position reversed = rotate(after);
    NnueAccumulator reverse_acc;
    model.refresh(reversed, reverse_acc);
    CHECK(model.evaluate(after, full) == model.evaluate(reversed, reverse_acc));
}
}  // namespace

int run_evaluation_tests() {
    test_king_safety_features();
    Position root;
    CHECK(evaluation_progress(root) == 0);
    CHECK(evaluate_handcrafted_position(root) == 12);
    CHECK(root.apply_usi_move("7g7f"));
    CHECK(evaluation_progress(root) > 0);
    CHECK(root.apply_usi_move("3c3d"));
    CHECK(root.apply_usi_move("8h2b+"));
    CHECK(evaluation_progress(root) > 10);
    CHECK(evaluate_handcrafted_position(root) == evaluate_handcrafted_position(rotate(root)));

    NnueParameters parameters;
    parameters.input_weights.resize(kNnueFeatureCount * kNnueHidden);
    std::uint32_t random = 2026;
    for (auto& weight : parameters.input_weights) {
        random = random * 1664525U + 1013904223U;
        weight = static_cast<std::int16_t>(int((random >> 16) % 7) - 3);
    }
    for (int i = 0; i < kNnueHidden; ++i) {
        parameters.bias[i] = 30 + i;
        parameters.output_weights[i] = static_cast<std::int16_t>((i % 2 ? -1 : 1) * (100 + i * 11));
    }
    std::string error;
    const auto model = NnueModel::create(std::move(parameters), error);
    CHECK_MSG(model != nullptr, error);
    if (!model) return test_support::failure_count();
    CHECK(error.empty());

    // Include ordinary moves, captures of promoted pieces, drops, promotions,
    // king moves (one transform refresh), absent kings, and null side changes.
    for (const std::string& sfen : {
             std::string(kStartposSfen),
             std::string("4k4/4+p4/4P4/9/9/9/9/9/4K4 b RBGSNL 1"),
             std::string("4k4/9/9/4+r4/4R4/9/9/9/4K4 b P 1")}) {
        Position position;
        CHECK(position.set_sfen(sfen));
        NnueAccumulator parent;
        model->refresh(position, parent);
        for (const auto& move : position.generate_legal_moves()) check_incremental(*model, position, move, parent);
        const Position null = position.make_null_move();
        NnueAccumulator null_acc;
        model->refresh(null, null_acc);
        CHECK(null_acc.values == parent.values);
        CHECK(model->evaluate(null, null_acc) + model->evaluate(position, parent) == 24);
    }
    Position missing;
    missing.clear_board();
    missing.set_piece(40, Color::Black, PieceType::Pawn);
    NnueAccumulator missing_acc;
    model->refresh(missing, missing_acc);
    CHECK(NnueModel::active_features(missing, Color::Black).front() >= 81 * kNnueFeaturesPerKing);

    std::mt19937 rng(42);
    Position position;
    NnueAccumulator parent;
    model->refresh(position, parent);
    for (int ply = 0; ply < 160; ++ply) {
        const auto moves = position.generate_legal_moves();
        if (moves.empty() || position.terminal_status().is_terminal()) break;
        const auto move = moves[rng() % moves.size()];
        check_incremental(*model, position, move, parent);
        const int captured = move.drop ? 0 : position.piece_at(move.to);
        CHECK(position.do_move(move));
        model->update(position, move, captured, parent, parent);
        CHECK(evaluation_progress(position) == evaluation_progress(rotate(position)));
        CHECK(evaluate_handcrafted_position(position) == evaluate_handcrafted_position(rotate(position)));
    }

    const auto generation = get_evaluation_generation();
    set_nnue_model(model);
    CHECK(get_evaluation_generation() != generation);
    CHECK(evaluate_position(position) == model->evaluate(position, parent));
    set_nnue_model({});
    CHECK(evaluate_position(position) == evaluate_handcrafted_position(position));

    const auto name = std::string("shidare-nnue-test-") +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto path = std::filesystem::temp_directory_path() / (name + ".nnue");
    CHECK_MSG(model->save(path.string(), error), error);
    const auto restored = NnueModel::load(path.string(), error);
    CHECK_MSG(restored != nullptr, error);
    if (restored) {
        NnueAccumulator loaded;
        restored->refresh(position, loaded);
        CHECK(loaded.values == parent.values);
        CHECK(restored->evaluate(position, loaded) == model->evaluate(position, parent));
    }
    // A bit flip in a valid-size payload must be rejected, not silently used.
    {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekg(100);
        char byte = 0;
        file.read(&byte, 1);
        byte ^= 1;
        file.seekp(100);
        file.write(&byte, 1);
    }
    CHECK(!NnueModel::load(path.string(), error));
    CHECK(error.find("checksum") != std::string::npos);
    CHECK(model->save(path.string(), error));
    {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(12);  // feature dimension in the format header
        const char wrong_dimension = 0;
        file.write(&wrong_dimension, 1);
    }
    CHECK(!NnueModel::load(path.string(), error));
    CHECK(error.find("format") != std::string::npos);
    {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file << "SHIDNN01";
    }
    CHECK(!NnueModel::load(path.string(), error));
    CHECK(!error.empty());
    std::filesystem::remove(path);
    CHECK(!NnueModel::load(path.string(), error));
    NnueParameters invalid;
    CHECK(!NnueModel::create(std::move(invalid), error));
    invalid.input_weights.assign(kNnueFeatureCount * kNnueHidden, 0);
    invalid.input_weights.front() = 5000;
    CHECK(!NnueModel::create(std::move(invalid), error));
    CHECK(error.find("range") != std::string::npos);
    // Exercise channels beyond the legacy width through make/unmake, including
    // a king refresh and a promoted capture. Python tests cover the file ABI.
    NnueParameters wide_parameters;
    wide_parameters.hidden = kNnueMaxHidden;
    wide_parameters.input_weights.resize(kNnueFeatureCount * kNnueMaxHidden);
    for (std::size_t i = 0; i < wide_parameters.input_weights.size(); ++i)
        wide_parameters.input_weights[i] = static_cast<std::int16_t>(int(i % 7) - 3);
    for (int i = 0; i < kNnueMaxHidden; ++i) {
        wide_parameters.bias[i] = 40;
        wide_parameters.output_weights[i] = static_cast<std::int16_t>(i % 2 ? -100 : 100);
    }
    const auto wide = NnueModel::create(std::move(wide_parameters), error);
    CHECK_MSG(wide != nullptr, error);
    if (wide) {
        Position test;
        CHECK(test.set_sfen("4k4/4+p4/4P4/9/9/9/9/9/4K4 b RBGSNL 1"));
        NnueAccumulator acc;
        wide->refresh(test, acc);
        for (const auto& move : test.generate_legal_moves()) check_incremental(*wide, test, move, acc);
    }
    return test_support::failure_count();
}

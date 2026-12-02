// 手作り評価（HCE）の特徴量と対称性。NNUE は test_nnue.cpp。

#include "evaluation.h"
#include "position.h"
#include "test_fixtures.h"
#include "test_support.h"

#include <algorithm>
#include <random>
#include <string>

using namespace shogi;
using test_fixtures::rotate;

namespace {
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
        CHECK_EQ(good_features[material], bad_features[material]);
        CHECK_EQ(good_features[check], bad_features[check]);
        CHECK_EQ(evaluation_progress(good), evaluation_progress(bad));
        CHECK_EQ(good.find_king(Color::Black), bad.find_king(Color::Black));
        CHECK_EQ(good.find_king(Color::White), bad.find_king(Color::White));
        CHECK_MSG(sign * good_features[safety] > sign * bad_features[safety],
                  "safer=" + good.to_sfen() + " exposed=" + bad.to_sfen());
    }
}

TEST_CASE(evaluation_king_safety_features) {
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
        CHECK_EQ(good.attackers_to(gold, defender).count(), 2);
        CHECK_EQ(bad.attackers_to(gold, defender).count(), 1);
        CHECK_EQ(king_moves(good), king_moves(bad));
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
        CHECK_EQ(king_moves(good), 1);
        CHECK_EQ(king_moves(bad), 0);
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

TEST_CASE(evaluation_progress_and_symmetry) {
    Position root;
    CHECK_EQ(evaluation_progress(root), 0);
    CHECK_EQ(evaluate_handcrafted_position(root), 12);
    CHECK(root.apply_usi_move("7g7f"));
    CHECK(evaluation_progress(root) > 0);
    CHECK(root.apply_usi_move("3c3d"));
    CHECK(root.apply_usi_move("8h2b+"));
    CHECK(evaluation_progress(root) > 10);
    CHECK_EQ(evaluate_handcrafted_position(root), evaluate_handcrafted_position(rotate(root)));

    // 先後を入れ替えた局面の進行度・評価値は、対局のどの局面でも同じ。
    std::mt19937 rng(42);
    Position position;
    for (int ply = 0; ply < 160; ++ply) {
        const auto moves = position.generate_legal_moves();
        if (moves.empty() || position.terminal_status().is_terminal()) break;
        CHECK(position.do_move(moves[rng() % moves.size()]));
        CHECK_EQ(evaluation_progress(position), evaluation_progress(rotate(position)));
        CHECK_EQ(evaluate_handcrafted_position(position), evaluate_handcrafted_position(rotate(position)));
    }
}
}  // namespace

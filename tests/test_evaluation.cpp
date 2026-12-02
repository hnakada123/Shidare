#include "evaluation.h"
#include "nnue.h"
#include "position.h"
#include "sdata_encode.h"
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

    Evaluator evaluator;
    CHECK(evaluator.id() == 0);
    evaluator.set_nnue_model(model);
    const auto nnue_id = evaluator.id();
    CHECK(nnue_id != 0);
    CHECK(evaluator.evaluate(position) == model->evaluate(position, parent));
    // 評価関数の設定は Evaluator ごとに独立している。
    CHECK(Evaluator{}.evaluate(position) == evaluate_handcrafted_position(position));
    evaluator.set_nnue_model({});
    CHECK(evaluator.id() != nnue_id);
    CHECK(evaluator.evaluate(position) == evaluate_handcrafted_position(position));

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

    // NNUE v3 (HalfKA_hm + Pairwise ClippedReLU + 3-layer MLP x 8 buckets + PSQT) tests.
    {
        auto make_v3_params = [](int l1_half) {
            NnueV3Parameters p;
            p.l1_half = l1_half;
            p.ft_bias.resize(l1_half);
            p.ft_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * l1_half);
            p.psqt_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * kNnueV3Buckets);
            std::uint32_t s = 0x51a7e123U;
            auto next = [&]() -> std::uint32_t {
                s = s * 1664525U + 1013904223U;
                return s;
            };
            for (int i = 0; i < l1_half; ++i) {
                p.ft_bias[i] = static_cast<std::int16_t>(int((next() >> 16) % 90) - 20);
            }
            for (auto& w : p.ft_weights) {
                w = static_cast<std::int16_t>(int((next() >> 16) % 41) - 20);
            }
            for (auto& w : p.psqt_weights) {
                w = static_cast<std::int32_t>(int((next() >> 16) % 401) - 200);
            }
            for (int b = 0; b < kNnueV3Buckets; ++b) {
                auto& bk = p.buckets[b];
                bk.fc1_weights.resize(static_cast<std::size_t>(kNnueV3L2) * l1_half);
                for (auto& v : bk.fc1_bias) v = static_cast<std::int32_t>(int((next() >> 16) % 8001) - 4000);
                for (auto& v : bk.fc1_weights) v = static_cast<std::int8_t>(int((next() >> 16) % 255) - 127);
                for (auto& v : bk.fc2_bias) v = static_cast<std::int32_t>(int((next() >> 16) % 8001) - 4000);
                for (auto& v : bk.fc2_weights) v = static_cast<std::int8_t>(int((next() >> 16) % 255) - 127);
                bk.fc3_bias = static_cast<std::int32_t>(int((next() >> 16) % 20001) - 10000);
                for (auto& v : bk.fc3_weights) v = static_cast<std::int16_t>(int((next() >> 16) % 4001) - 2000);
            }
            p.tempo = 7;
            return p;
        };

        auto check_v3_acc_eq = [](const NnueAccumulator& a, const NnueAccumulator& b, int l1) {
            for (int side = 0; side < 2; ++side) {
                for (int j = 0; j < l1; ++j) {
                    if (a.v3_ft[side][j] != b.v3_ft[side][j]) return false;
                }
                if (a.v3_psqt[side] != b.v3_psqt[side]) return false;
            }
            return a.king_square == b.king_square;
        };

        auto mirror_horizontal = [](const Position& src) {
            Position dst;
            dst.clear_board();
            for (int sq = 0; sq < kSquareCount; ++sq) {
                const int piece = src.piece_at(sq);
                if (piece) {
                    const int r = square_row(sq);
                    const int c = square_col(sq);
                    dst.set_piece(make_square(r, 8 - c), piece_color(piece), piece_type(piece));
                }
            }
            for (const Color color : {Color::Black, Color::White}) {
                for (int t = 1; t <= 7; ++t) {
                    const auto pt = static_cast<PieceType>(t);
                    dst.set_hand_count(color, pt, src.hand_count(color, pt));
                }
            }
            dst.set_side_to_move(src.side_to_move());
            return dst;
        };

        std::string v3_err;
        auto v3_model = NnueModel::create_v3(make_v3_params(kNnueV3DefaultL1), v3_err);
        CHECK_MSG(v3_model != nullptr, v3_err);
        CHECK(v3_model && v3_model->is_v3() && v3_model->hidden_size() == kNnueV3DefaultL1);

        if (v3_model) {
            NnueFinnyCache finny;
            // Verify horizontal mirroring invariance when both kings are off the center file.
            Position asym;
            CHECK(asym.set_sfen("2k6/2g6/2p6/9/9/9/6P2/6G2/6K2 b RB 1"));
            Position asym_m = mirror_horizontal(asym);
            NnueAccumulator acc_a, acc_m;
            v3_model->refresh(asym, acc_a);
            v3_model->refresh(asym_m, acc_m);
            CHECK(v3_model->evaluate(asym, acc_a) == v3_model->evaluate(asym_m, acc_m));
            CHECK(v3_model->evaluate(asym, acc_a) == v3_model->evaluate_v3_scalar(asym, acc_a));

            // Verify incremental, Finny, rotation, and scalar vs AVX2 parity on tactical SFENs.
            for (const std::string& sfen : {
                     std::string(kStartposSfen),
                     std::string("4k4/4+p4/4P4/9/9/9/9/9/4K4 b RBGSNL 1"),
                     std::string("2k6/9/9/4+r4/4R4/9/9/9/6K2 b P 1")}) {
                Position pos;
                CHECK(pos.set_sfen(sfen));
                NnueAccumulator v3_parent;
                v3_model->refresh(pos, v3_parent, &finny);
                NnueAccumulator full_root;
                v3_model->refresh(pos, full_root, nullptr);
                CHECK(check_v3_acc_eq(v3_parent, full_root, kNnueV3DefaultL1));
                CHECK(v3_model->evaluate(pos, v3_parent) == v3_model->evaluate_v3_scalar(pos, v3_parent));
                for (const auto& move : pos.generate_legal_moves()) {
                    Position after = pos;
                    CHECK(after.do_move(move));
                    NnueAccumulator inc, full, finny_full, alias = v3_parent;
                    v3_model->update(after, move, move.drop ? 0 : pos.piece_at(move.to), v3_parent, inc, &finny);
                    v3_model->refresh(after, full, nullptr);
                    v3_model->refresh(after, finny_full, &finny);
                    v3_model->update(pos, move, after, alias, alias, &finny);
                    CHECK(check_v3_acc_eq(inc, full, kNnueV3DefaultL1));
                    CHECK(check_v3_acc_eq(finny_full, full, kNnueV3DefaultL1));
                    CHECK(check_v3_acc_eq(alias, full, kNnueV3DefaultL1));
                    const int score_fast = v3_model->evaluate(after, inc);
                    const int score_scalar = v3_model->evaluate_v3_scalar(after, full);
                    CHECK(score_fast == score_scalar);
                    Position rot = rotate(after);
                    NnueAccumulator rot_acc;
                    v3_model->refresh(rot, rot_acc, nullptr);
                    CHECK(v3_model->evaluate(rot, rot_acc) == score_fast);
                }
            }

            // Missing-king safety check.
            Position missing_v3;
            missing_v3.clear_board();
            missing_v3.set_piece(40, Color::Black, PieceType::Pawn);
            NnueAccumulator missing_v3_acc, missing_v3_finny;
            v3_model->refresh(missing_v3, missing_v3_acc, nullptr);
            v3_model->refresh(missing_v3, missing_v3_finny, &finny);
            CHECK(check_v3_acc_eq(missing_v3_acc, missing_v3_finny, kNnueV3DefaultL1));
            CHECK(v3_model->evaluate(missing_v3, missing_v3_acc) ==
                  v3_model->evaluate_v3_scalar(missing_v3, missing_v3_acc));

            // Random 160-ply game testing lazy accumulator chains (skipping plies + null moves + Finny).
            std::mt19937 rng_v3(777);
            Position game;
            std::vector<NnueAccumulator> stack(65);
            v3_model->refresh(game, stack[0], &finny);
            int sply = 0;
            for (int step = 0; step < 160; ++step) {
                const auto moves = game.generate_legal_moves();
                if (moves.empty() || game.terminal_status().is_terminal()) break;
                const auto move = moves[rng_v3() % moves.size()];
                const int captured = move.drop ? 0 : game.piece_at(move.to);
                CHECK(game.do_move(move));
                if (sply >= 60) {
                    v3_model->refresh(game, stack[0], &finny);
                    sply = 0;
                } else {
                    v3_model->mark_dirty(game, move, captured, stack[sply + 1]);
                    ++sply;
                }
                // Deliberately resolve only every 3rd ply (or after a null move) to exercise lazy chains.
                if (step % 3 == 2) {
                    if (step % 9 == 8 && sply < 62 && !game.is_in_check(game.side_to_move())) {
                        Position null_pos = game.make_null_move();
                        v3_model->mark_null(stack[sply], stack[sply + 1]);
                        v3_model->ensure_v3(null_pos, stack.data(), sply + 1, &finny);
                        NnueAccumulator ref_null;
                        v3_model->refresh(null_pos, ref_null, nullptr);
                        CHECK(check_v3_acc_eq(stack[sply + 1], ref_null, kNnueV3DefaultL1));
                        CHECK(v3_model->evaluate(null_pos, stack[sply + 1]) ==
                              v3_model->evaluate_v3_scalar(null_pos, ref_null));
                    }
                    v3_model->ensure_v3(game, stack.data(), sply, &finny);
                    NnueAccumulator ref_full;
                    v3_model->refresh(game, ref_full, nullptr);
                    CHECK(check_v3_acc_eq(stack[sply], ref_full, kNnueV3DefaultL1));
                    CHECK(v3_model->evaluate(game, stack[sply]) ==
                          v3_model->evaluate_v3_scalar(game, ref_full));
                }
            }

            // Save / load / CRC / corruption / invalid-range tests for SHIDNN01 v3.
            const auto v3_path = std::filesystem::temp_directory_path() / (name + "-v3.nnue");
            CHECK_MSG(v3_model->save(v3_path.string(), v3_err), v3_err);
            const auto loaded_v3 = NnueModel::load(v3_path.string(), v3_err);
            CHECK_MSG(loaded_v3 != nullptr, v3_err);
            if (loaded_v3) {
                CHECK(loaded_v3->is_v3() && loaded_v3->hidden_size() == kNnueV3DefaultL1);
                NnueAccumulator a1, a2;
                v3_model->refresh(game, a1, nullptr);
                loaded_v3->refresh(game, a2, nullptr);
                CHECK(check_v3_acc_eq(a1, a2, kNnueV3DefaultL1));
                CHECK(v3_model->evaluate(game, a1) == loaded_v3->evaluate(game, a2));
            }
            {
                std::fstream file(v3_path, std::ios::binary | std::ios::in | std::ios::out);
                file.seekg(128);
                char byte = 0;
                file.read(&byte, 1);
                byte ^= 1;
                file.seekp(128);
                file.write(&byte, 1);
            }
            CHECK(!NnueModel::load(v3_path.string(), v3_err));
            CHECK(v3_err.find("checksum") != std::string::npos);
            std::filesystem::remove(v3_path);

            // Reject int8 == -128 in FC1/FC2 (prevents AVX2 maddubs saturation).
            auto bad_p = make_v3_params(kNnueV3MinL1);
            bad_p.buckets[0].fc1_weights[0] = static_cast<std::int8_t>(-128);
            CHECK(!NnueModel::create_v3(std::move(bad_p), v3_err));
            CHECK(v3_err.find("range") != std::string::npos);

            // Verify SdataRecord encode/decode matches NnueModel::active_features_v3 bit-for-bit.
            SdataRecord srec;
            CHECK(encode_sdata(game, 123, 2, 42, 9999, srec));
            CHECK(srec.bucket == NnueModel::v3_bucket(game));
            for (const Color persp : {Color::Black, Color::White}) {
                auto ref_f = NnueModel::active_features_v3(game, persp);
                std::int32_t dec_buf[128];
                int dec_n = 0;
                decode_sdata_perspective(srec, persp, false, false, dec_buf, dec_n);
                std::vector<int> dec_f(dec_buf, dec_buf + dec_n);
                std::sort(ref_f.begin(), ref_f.end());
                std::sort(dec_f.begin(), dec_f.end());
                CHECK(ref_f == dec_f);
            }

            // Verify max-width l1_half=1024 Pairwise CReLU AVX2 vs scalar bit-exact parity.
            {
                auto p1024 = make_v3_params(kNnueV3MaxL1);
                auto m1024 = NnueModel::create_v3(std::move(p1024), v3_err);
                CHECK_MSG(m1024 != nullptr, v3_err);
                if (m1024) {
                    NnueAccumulator a1024;
                    m1024->refresh(game, a1024, nullptr);
                    CHECK(m1024->evaluate(game, a1024) == m1024->evaluate_v3_scalar(game, a1024));
                }
            }

            // SHIDNN01 v4 (SCReLU 2*l1_half -> l2 -> 32 -> 1) bit-exact AVX2 vs scalar & save/load tests for l2=32 and l2=64.
            for (const int test_l2 : {32, 64}) {
                NnueV3Parameters v4p;
                v4p.l1_half = 128;
                v4p.l2 = test_l2;
                v4p.activation = NnueV3Activation::SCReLU;
                const int fc1_in = v4p.l1_half * 2;
                v4p.ft_bias.resize(v4p.l1_half);
                v4p.ft_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * v4p.l1_half);
                v4p.psqt_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * kNnueV3Buckets);
                std::uint32_t s4 = 0x72a1c305U ^ static_cast<std::uint32_t>(test_l2);
                auto next4 = [&]() -> std::uint32_t {
                    s4 = s4 * 1664525U + 1013904223U;
                    return s4;
                };
                for (auto& v : v4p.ft_bias) v = static_cast<std::int16_t>(int((next4() >> 16) % 90) - 20);
                for (auto& v : v4p.ft_weights) v = static_cast<std::int16_t>(int((next4() >> 16) % 41) - 20);
                for (auto& v : v4p.psqt_weights) v = static_cast<std::int32_t>(int((next4() >> 16) % 401) - 200);
                for (int b = 0; b < kNnueV3Buckets; ++b) {
                    auto& bk = v4p.buckets[b];
                    bk.fc1_bias.resize(test_l2);
                    bk.fc1_weights.resize(static_cast<std::size_t>(test_l2) * fc1_in);
                    bk.fc2_weights.resize(static_cast<std::size_t>(kNnueV3L3) * test_l2);
                    for (auto& v : bk.fc1_bias) v = static_cast<std::int32_t>(int((next4() >> 16) % 8001) - 4000);
                    for (auto& v : bk.fc1_weights) v = static_cast<std::int8_t>(int((next4() >> 16) % 255) - 127);
                    for (auto& v : bk.fc2_bias) v = static_cast<std::int32_t>(int((next4() >> 16) % 8001) - 4000);
                    for (auto& v : bk.fc2_weights) v = static_cast<std::int8_t>(int((next4() >> 16) % 255) - 127);
                    bk.fc3_bias = static_cast<std::int32_t>(int((next4() >> 16) % 20001) - 10000);
                    for (auto& v : bk.fc3_weights) v = static_cast<std::int16_t>(int((next4() >> 16) % 4001) - 2000);
                }
                v4p.tempo = 5;
                auto v4_model = NnueModel::create_v3(std::move(v4p), v3_err);
                CHECK_MSG(v4_model != nullptr, v3_err);
                if (v4_model) {
                    NnueAccumulator a4;
                    v4_model->refresh(game, a4, nullptr);
                    CHECK(v4_model->evaluate(game, a4) == v4_model->evaluate_v3_scalar(game, a4));
                    const auto v4_path = std::filesystem::temp_directory_path() /
                                         (name + "-v4-" + std::to_string(test_l2) + ".nnue");
                    CHECK_MSG(v4_model->save(v4_path.string(), v3_err), v3_err);
                    auto loaded_v4 = NnueModel::load(v4_path.string(), v3_err);
                    CHECK_MSG(loaded_v4 != nullptr, v3_err);
                    if (loaded_v4) {
                        NnueAccumulator a4_l;
                        loaded_v4->refresh(game, a4_l, nullptr);
                        CHECK(v4_model->evaluate(game, a4) == loaded_v4->evaluate(game, a4_l));
                        CHECK(loaded_v4->evaluate(game, a4_l) == loaded_v4->evaluate_v3_scalar(game, a4_l));
                    }
                    std::filesystem::remove(v4_path);
                }
            }
        }
    }
    return test_support::failure_count();
}

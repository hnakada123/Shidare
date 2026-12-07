// NNUE: 差分更新と全計算の一致、ファイルの保存・読み込みと破損検出、v3/v4 の AVX2 と
// スカラー実装の一致、.sdata の特徴量との一致。

#include "evaluation.h"
#include "nnue.h"
#include "path_text.h"
#include "position.h"
#include "sdata_encode.h"
#include "test_fixtures.h"
#include "test_support.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace shogi;
using test_fixtures::random_v3_parameters;
using test_fixtures::rotate;
using test_fixtures::TempPath;

namespace {

// 駒取り・成り・打ち・玉移動（全計算になる）を含む局面。
const char* const kTacticalSfens[] = {
    kStartposSfen,
    "4k4/4+p4/4P4/9/9/9/9/9/4K4 b RBGSNL 1",
    "4k4/9/9/4+r4/4R4/9/9/9/4K4 b P 1",
};

Position random_game(unsigned seed, int plies) {
    std::mt19937 rng(seed);
    Position position;
    for (int ply = 0; ply < plies; ++ply) {
        const auto moves = position.generate_legal_moves();
        if (moves.empty() || position.terminal_status().is_terminal()) break;
        position.do_move(moves[rng() % moves.size()]);
    }
    return position;
}

std::shared_ptr<const NnueModel> legacy_model() {
    static const auto model = [] {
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
        auto created = NnueModel::create(std::move(parameters), error);
        CHECK_MSG(created != nullptr, error);
        CHECK(error.empty());
        return created;
    }();
    return model;
}

std::shared_ptr<const NnueModel> v3_model() {
    static const auto model = [] {
        std::string error;
        auto created = NnueModel::create_v3(random_v3_parameters(kNnueV3DefaultL1), error);
        CHECK_MSG(created != nullptr, error);
        CHECK(created && created->is_v3() && created->hidden_size() == kNnueV3DefaultL1);
        return created;
    }();
    return model;
}

void check_incremental(const NnueModel& model, const Position& before, const Move& move,
                       const NnueAccumulator& parent) {
    Position after = before;
    CHECK(after.do_move(move));
    NnueAccumulator incremental, full, alias = parent;
    model.update(after, move, move.drop ? 0 : before.piece_at(move.to), parent, incremental);
    model.refresh(after, full);
    CHECK_EQ(incremental.values, full.values);
    CHECK_EQ(incremental.king_square, full.king_square);
    CHECK_EQ(incremental.position_key, after.position_key());
    CHECK_EQ(model.evaluate(after, incremental), model.evaluate(after, full));
    model.update(before, move, after, alias, alias);
    CHECK_EQ(alias.values, full.values);
    Position reversed = rotate(after);
    NnueAccumulator reverse_acc;
    model.refresh(reversed, reverse_acc);
    CHECK_EQ(model.evaluate(after, full), model.evaluate(reversed, reverse_acc));
}

bool same_v3_accumulator(const NnueAccumulator& a, const NnueAccumulator& b, int l1) {
    for (int side = 0; side < 2; ++side) {
        for (int j = 0; j < l1; ++j) {
            if (a.v3_ft[side][j] != b.v3_ft[side][j]) return false;
        }
        if (a.v3_psqt[side] != b.v3_psqt[side]) return false;
    }
    return a.king_square == b.king_square;
}

Position mirror_horizontal(const Position& src) {
    Position dst;
    dst.clear_board();
    for (int sq = 0; sq < kSquareCount; ++sq) {
        const int piece = src.piece_at(sq);
        if (piece) dst.set_piece(make_square(square_row(sq), 8 - square_col(sq)), piece_color(piece), piece_type(piece));
    }
    for (const Color color : {Color::Black, Color::White}) {
        for (int t = 1; t <= 7; ++t) {
            const auto pt = static_cast<PieceType>(t);
            dst.set_hand_count(color, pt, src.hand_count(color, pt));
        }
    }
    dst.set_side_to_move(src.side_to_move());
    return dst;
}

void flip_byte(const std::filesystem::path& path, std::streamoff offset) {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekg(offset);
    char byte = 0;
    file.read(&byte, 1);
    byte ^= 1;
    file.seekp(offset);
    file.write(&byte, 1);
}

// ---------------------------------------------------------------------------
// 旧形式（v1/v2）

TEST_CASE(nnue_incremental_matches_refresh) {
    const auto model = legacy_model();
    if (!model) return;
    for (const char* sfen : kTacticalSfens) {
        Position position;
        CHECK(position.set_sfen(sfen));
        NnueAccumulator parent;
        model->refresh(position, parent);
        for (const auto& move : position.generate_legal_moves()) check_incremental(*model, position, move, parent);
        // パスは手番だけを変える。
        const Position null = position.make_null_move();
        NnueAccumulator null_acc;
        model->refresh(null, null_acc);
        CHECK_EQ(null_acc.values, parent.values);
        CHECK_EQ(model->evaluate(null, null_acc) + model->evaluate(position, parent), 24);
    }
    Position missing;
    missing.clear_board();
    missing.set_piece(40, Color::Black, PieceType::Pawn);
    NnueAccumulator missing_acc;
    model->refresh(missing, missing_acc);
    CHECK(NnueModel::active_features(missing, Color::Black).front() >= 81 * kNnueFeaturesPerKing);
}

TEST_CASE(nnue_random_game_incremental) {
    const auto model = legacy_model();
    if (!model) return;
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
    }
    NnueAccumulator full;
    model->refresh(position, full);
    CHECK_EQ(parent.values, full.values);
}

TEST_CASE(nnue_evaluator_switches_models) {
    const auto model = legacy_model();
    if (!model) return;
    const Position position = random_game(42, 160);
    NnueAccumulator accumulator;
    model->refresh(position, accumulator);
    Evaluator evaluator;
    CHECK_EQ(evaluator.id(), 0U);
    evaluator.set_nnue_model(model);
    const auto nnue_id = evaluator.id();
    CHECK(nnue_id != 0);
    CHECK_EQ(evaluator.evaluate(position), model->evaluate(position, accumulator));
    // 評価関数の設定は Evaluator ごとに独立している。
    CHECK_EQ(Evaluator{}.evaluate(position), evaluate_handcrafted_position(position));
    evaluator.set_nnue_model({});
    CHECK(evaluator.id() != nnue_id);
    CHECK_EQ(evaluator.evaluate(position), evaluate_handcrafted_position(position));
}

TEST_CASE(nnue_save_load_and_corruption) {
    const auto model = legacy_model();
    if (!model) return;
    const Position position = random_game(42, 160);
    NnueAccumulator expected;
    model->refresh(position, expected);
    std::string error;
    const TempPath path(".nnue");
    CHECK_MSG(model->save(path.string(), error), error);
    const auto restored = NnueModel::load(path.string(), error);
    CHECK_MSG(restored != nullptr, error);
    if (restored) {
        NnueAccumulator loaded;
        restored->refresh(position, loaded);
        CHECK_EQ(loaded.values, expected.values);
        CHECK_EQ(restored->evaluate(position, loaded), model->evaluate(position, expected));
    }
    // A bit flip in a valid-size payload must be rejected, not silently used.
    flip_byte(path.path(), 100);
    CHECK(!NnueModel::load(path.string(), error));
    CHECK(error.find("checksum") != std::string::npos);
    CHECK(model->save(path.string(), error));
    {
        std::fstream file(path.path(), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(12);  // feature dimension in the format header
        const char wrong_dimension = 0;
        file.write(&wrong_dimension, 1);
    }
    CHECK(!NnueModel::load(path.string(), error));
    CHECK(error.find("format") != std::string::npos);
    {
        std::ofstream file(path.path(), std::ios::binary | std::ios::trunc);
        file << "SHIDNN01";
    }
    CHECK(!NnueModel::load(path.string(), error));
    CHECK(!error.empty());
    std::filesystem::remove(path.path());
    CHECK(!NnueModel::load(path.string(), error));
}

// 日本語を含むフォルダーに置いたモデルも読み込める（Windows では幅広文字のパスで開くので、
// ANSI コードページに依存しない）。パスと文字列の変換（path_to_text と path_from_text）も往復で戻る。
TEST_CASE(nnue_load_from_non_ascii_directory) {
    const auto model = legacy_model();
    if (!model) return;
    namespace fs = std::filesystem;
    std::string error;
    const TempPath saved(".nnue");
    CHECK_MSG(model->save(saved.string(), error), error);
    const TempPath base("-dir");
    const fs::path directory = base.path() / fs::u8path("評価関数 フォルダー");
    std::error_code ec;
    fs::create_directories(directory, ec);
    CHECK_MSG(!ec, ec.message());
    const fs::path copied = directory / "shidare.nnue";
    fs::copy_file(saved.path(), copied, ec);
    CHECK_MSG(!ec, ec.message());
    CHECK_MSG(NnueModel::load(copied, error) != nullptr, error);
    CHECK(path_from_text(path_to_text(copied)) == copied);
    fs::remove_all(base.path(), ec);
}

TEST_CASE(nnue_rejects_invalid_parameters) {
    std::string error;
    NnueParameters invalid;
    CHECK(!NnueModel::create(std::move(invalid), error));
    invalid.input_weights.assign(kNnueFeatureCount * kNnueHidden, 0);
    invalid.input_weights.front() = 5000;
    CHECK(!NnueModel::create(std::move(invalid), error));
    CHECK(error.find("range") != std::string::npos);
}

TEST_CASE(nnue_wide_hidden_layer) {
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
    std::string error;
    const auto wide = NnueModel::create(std::move(wide_parameters), error);
    CHECK_MSG(wide != nullptr, error);
    if (!wide) return;
    Position test;
    CHECK(test.set_sfen("4k4/4+p4/4P4/9/9/9/9/9/4K4 b RBGSNL 1"));
    NnueAccumulator acc;
    wide->refresh(test, acc);
    for (const auto& move : test.generate_legal_moves()) check_incremental(*wide, test, move, acc);
}

// ---------------------------------------------------------------------------
// v3（HalfKA_hm + Pairwise ClippedReLU + 3 層 MLP × 8 バケット + PSQT）

TEST_CASE(nnue_v3_mirror_symmetry) {
    const auto model = v3_model();
    if (!model) return;
    // Verify horizontal mirroring invariance when both kings are off the center file.
    Position asym;
    CHECK(asym.set_sfen("2k6/2g6/2p6/9/9/9/6P2/6G2/6K2 b RB 1"));
    const Position asym_m = mirror_horizontal(asym);
    NnueAccumulator acc_a, acc_m;
    model->refresh(asym, acc_a);
    model->refresh(asym_m, acc_m);
    CHECK_EQ(model->evaluate(asym, acc_a), model->evaluate(asym_m, acc_m));
    CHECK_EQ(model->evaluate(asym, acc_a), model->evaluate_v3_scalar(asym, acc_a));
}

TEST_CASE(nnue_v3_incremental_finny_and_scalar_parity) {
    const auto model = v3_model();
    if (!model) return;
    NnueFinnyCache finny;
    for (const char* sfen : {kStartposSfen, "4k4/4+p4/4P4/9/9/9/9/9/4K4 b RBGSNL 1",
                             "2k6/9/9/4+r4/4R4/9/9/9/6K2 b P 1"}) {
        Position pos;
        CHECK(pos.set_sfen(sfen));
        NnueAccumulator parent, full_root;
        model->refresh(pos, parent, &finny);
        model->refresh(pos, full_root, nullptr);
        CHECK(same_v3_accumulator(parent, full_root, kNnueV3DefaultL1));
        CHECK_EQ(model->evaluate(pos, parent), model->evaluate_v3_scalar(pos, parent));
        for (const auto& move : pos.generate_legal_moves()) {
            Position after = pos;
            CHECK(after.do_move(move));
            NnueAccumulator inc, full, finny_full, alias = parent;
            model->update(after, move, move.drop ? 0 : pos.piece_at(move.to), parent, inc, &finny);
            model->refresh(after, full, nullptr);
            model->refresh(after, finny_full, &finny);
            model->update(pos, move, after, alias, alias, &finny);
            CHECK(same_v3_accumulator(inc, full, kNnueV3DefaultL1));
            CHECK(same_v3_accumulator(finny_full, full, kNnueV3DefaultL1));
            CHECK(same_v3_accumulator(alias, full, kNnueV3DefaultL1));
            const int score_fast = model->evaluate(after, inc);
            CHECK_EQ(score_fast, model->evaluate_v3_scalar(after, full));
            const Position rot = rotate(after);
            NnueAccumulator rot_acc;
            model->refresh(rot, rot_acc, nullptr);
            CHECK_EQ(model->evaluate(rot, rot_acc), score_fast);
        }
    }

    Position missing;
    missing.clear_board();
    missing.set_piece(40, Color::Black, PieceType::Pawn);
    NnueAccumulator missing_acc, missing_finny;
    model->refresh(missing, missing_acc, nullptr);
    model->refresh(missing, missing_finny, &finny);
    CHECK(same_v3_accumulator(missing_acc, missing_finny, kNnueV3DefaultL1));
    CHECK_EQ(model->evaluate(missing, missing_acc), model->evaluate_v3_scalar(missing, missing_acc));
}

TEST_CASE(nnue_v3_lazy_accumulator_chain) {
    // Random 160-ply game testing lazy accumulator chains (skipping plies + null moves + Finny).
    const auto model = v3_model();
    if (!model) return;
    NnueFinnyCache finny;
    std::mt19937 rng(777);
    Position game;
    std::vector<NnueAccumulator> stack(65);
    model->refresh(game, stack[0], &finny);
    int sply = 0;
    for (int step = 0; step < 160; ++step) {
        const auto moves = game.generate_legal_moves();
        if (moves.empty() || game.terminal_status().is_terminal()) break;
        const auto move = moves[rng() % moves.size()];
        const int captured = move.drop ? 0 : game.piece_at(move.to);
        CHECK(game.do_move(move));
        if (sply >= 60) {
            model->refresh(game, stack[0], &finny);
            sply = 0;
        } else {
            model->mark_dirty(game, move, captured, stack[sply + 1]);
            ++sply;
        }
        // Deliberately resolve only every 3rd ply (or after a null move) to exercise lazy chains.
        if (step % 3 != 2) continue;
        if (step % 9 == 8 && sply < 62 && !game.is_in_check(game.side_to_move())) {
            const Position null_pos = game.make_null_move();
            model->mark_null(stack[sply], stack[sply + 1]);
            model->ensure_v3(null_pos, stack.data(), sply + 1, &finny);
            NnueAccumulator ref_null;
            model->refresh(null_pos, ref_null, nullptr);
            CHECK(same_v3_accumulator(stack[sply + 1], ref_null, kNnueV3DefaultL1));
            CHECK_EQ(model->evaluate(null_pos, stack[sply + 1]), model->evaluate_v3_scalar(null_pos, ref_null));
        }
        model->ensure_v3(game, stack.data(), sply, &finny);
        NnueAccumulator ref_full;
        model->refresh(game, ref_full, nullptr);
        CHECK(same_v3_accumulator(stack[sply], ref_full, kNnueV3DefaultL1));
        CHECK_EQ(model->evaluate(game, stack[sply]), model->evaluate_v3_scalar(game, ref_full));
    }
}

TEST_CASE(nnue_v3_save_load_and_corruption) {
    const auto model = v3_model();
    if (!model) return;
    const Position game = random_game(777, 160);
    std::string error;
    const TempPath path("-v3.nnue");
    CHECK_MSG(model->save(path.string(), error), error);
    const auto loaded = NnueModel::load(path.string(), error);
    CHECK_MSG(loaded != nullptr, error);
    if (loaded) {
        CHECK(loaded->is_v3() && loaded->hidden_size() == kNnueV3DefaultL1);
        NnueAccumulator a1, a2;
        model->refresh(game, a1, nullptr);
        loaded->refresh(game, a2, nullptr);
        CHECK(same_v3_accumulator(a1, a2, kNnueV3DefaultL1));
        CHECK_EQ(model->evaluate(game, a1), loaded->evaluate(game, a2));
    }
    flip_byte(path.path(), 128);
    CHECK(!NnueModel::load(path.string(), error));
    CHECK(error.find("checksum") != std::string::npos);
}

TEST_CASE(nnue_v3_rejects_saturating_weights) {
    // Reject int8 == -128 in FC1/FC2 (prevents AVX2 maddubs saturation).
    auto bad = random_v3_parameters(kNnueV3MinL1);
    bad.buckets[0].fc1_weights[0] = static_cast<std::int8_t>(-128);
    std::string error;
    CHECK(!NnueModel::create_v3(std::move(bad), error));
    CHECK(error.find("range") != std::string::npos);
}

constexpr int kHandLimitsForTest[7] = {18, 4, 4, 4, 4, 2, 2};

TEST_CASE(nnue_v3_sdata_features_match) {
    // Verify SdataRecord encode/decode matches NnueModel::active_features_v3 bit-for-bit.
    const Position game = random_game(777, 160);
    SdataRecord record;
    CHECK(encode_sdata(game, 123, 2, 42, 9999, record));
    CHECK_EQ(int(record.bucket), NnueModel::v3_bucket(game));
    CHECK_EQ(sdata_v3_bucket(record), NnueModel::v3_bucket(game));
    CHECK(sdata_record_valid(record));
    SdataRecord corrupt = record;
    corrupt.wdl = 3;
    CHECK(!sdata_record_valid(corrupt));
    corrupt = record;
    corrupt.king_sq[1] = static_cast<std::int8_t>(kSquareCount);
    CHECK(!sdata_record_valid(corrupt));
    // 持ち駒の枚数・駒の総数・盤上の駒の欄も検査する（特徴量を水増しした記録を拒否する）。
    corrupt = record;
    corrupt.hands[0][0] = 19;
    CHECK(!sdata_record_valid(corrupt));
    corrupt = record;
    corrupt.hands[1][6] = 3;
    CHECK(!sdata_record_valid(corrupt));
    corrupt = record;
    for (int c = 0; c < 2; ++c) {
        for (int t = 0; t < 7; ++t) corrupt.hands[c][t] = static_cast<std::uint8_t>(kHandLimitsForTest[t]);
    }
    CHECK(!sdata_record_valid(corrupt));
    if (record.piece_count > 0) {
        corrupt = record;
        corrupt.pieces[0] = static_cast<std::uint16_t>((record.pieces[0] & ~31U) | 29U);
        CHECK(!sdata_record_valid(corrupt));
        corrupt = record;
        corrupt.pieces[0] = static_cast<std::uint16_t>((kSquareCount << 5) | (record.pieces[0] & 31U));
        CHECK(!sdata_record_valid(corrupt));
    }
    for (const Color perspective : {Color::Black, Color::White}) {
        auto expected = NnueModel::active_features_v3(game, perspective);
        std::int32_t buffer[128];
        int count = 0;
        decode_sdata_perspective(record, perspective, false, buffer, count);
        std::vector<int> decoded(buffer, buffer + count);
        std::sort(expected.begin(), expected.end());
        std::sort(decoded.begin(), decoded.end());
        CHECK_EQ(expected, decoded);
    }
}

TEST_CASE(nnue_v3_max_width_scalar_parity) {
    // Verify max-width l1_half=1024 Pairwise CReLU AVX2 vs scalar bit-exact parity.
    const Position game = random_game(777, 160);
    std::string error;
    const auto model = NnueModel::create_v3(random_v3_parameters(kNnueV3MaxL1), error);
    CHECK_MSG(model != nullptr, error);
    if (!model) return;
    NnueAccumulator accumulator;
    model->refresh(game, accumulator, nullptr);
    CHECK_EQ(model->evaluate(game, accumulator), model->evaluate_v3_scalar(game, accumulator));
}

// ---------------------------------------------------------------------------
// v4（SCReLU 2*l1_half -> l2 -> 32 -> 1）

TEST_CASE(nnue_v4_scalar_parity_and_save_load) {
    const Position game = random_game(777, 160);
    for (const int l2 : {32, 64}) {
        std::string error;
        const auto model = NnueModel::create_v3(
            random_v3_parameters(128, l2, NnueV3Activation::SCReLU, 0x72a1c305U ^ static_cast<std::uint32_t>(l2)),
            error);
        CHECK_MSG(model != nullptr, error);
        if (!model) continue;
        NnueAccumulator accumulator;
        model->refresh(game, accumulator, nullptr);
        CHECK_EQ(model->evaluate(game, accumulator), model->evaluate_v3_scalar(game, accumulator));
        const TempPath path("-v4-" + std::to_string(l2) + ".nnue");
        CHECK_MSG(model->save(path.string(), error), error);
        const auto loaded = NnueModel::load(path.string(), error);
        CHECK_MSG(loaded != nullptr, error);
        if (!loaded) continue;
        NnueAccumulator loaded_acc;
        loaded->refresh(game, loaded_acc, nullptr);
        CHECK_EQ(model->evaluate(game, accumulator), loaded->evaluate(game, loaded_acc));
        CHECK_EQ(loaded->evaluate(game, loaded_acc), loaded->evaluate_v3_scalar(game, loaded_acc));
    }
}

// ---------------------------------------------------------------------------
// v5（くりこみ群 RG ベータ関数マルチヘッド）

TEST_CASE(nnue_v5_rg_head_parity_and_save_load) {
    const Position game = random_game(888, 120);
    NnueV3Parameters params = random_v3_parameters(128, 32, NnueV3Activation::PairwiseCReLU, 0x55aa1234U);
    params.has_rg_head = true;
    for (int b = 0; b < kNnueV3Buckets; ++b) {
        params.buckets[b].rg_bias = (b - 3) * 8192;
        for (int i = 0; i < kNnueV3L3; ++i) {
            params.buckets[b].rg_weights[i] = static_cast<std::int16_t>(((i * 37 + b * 19) % 400) - 200);
        }
    }
    std::string error;
    const auto model = NnueModel::create_v3(std::move(params), error);
    CHECK_MSG(model != nullptr, error);
    if (!model) return;
    CHECK(model->has_rg_head());
    NnueAccumulator acc;
    model->refresh(game, acc, nullptr);
    int beta_avx = 0;
    int beta_scalar = 0;
    const int eval_avx = model->evaluate(game, acc, &beta_avx);
    const int eval_scalar = model->evaluate_v3_scalar(game, acc, &beta_scalar);
    CHECK_EQ(eval_avx, eval_scalar);
    CHECK_EQ(beta_avx, beta_scalar);

    const TempPath path("-v5-rg.nnue");
    CHECK_MSG(model->save(path.string(), error), error);
    const auto loaded = NnueModel::load(path.string(), error);
    CHECK_MSG(loaded != nullptr, error);
    if (!loaded) return;
    CHECK(loaded->has_rg_head());
    NnueAccumulator loaded_acc;
    loaded->refresh(game, loaded_acc, nullptr);
    int beta_loaded = 0;
    CHECK_EQ(loaded->evaluate(game, loaded_acc, &beta_loaded), eval_scalar);
    CHECK_EQ(beta_loaded, beta_scalar);
}

// ---------------------------------------------------------------------------
// v6（接触秩序変数バケット）および反対手番スワップ評価（テンポ価格）

TEST_CASE(nnue_v6_contact_buckets_and_flipped_parity) {
    const Position game = random_game(999, 70);
    NnueV3Parameters params = random_v3_parameters(128, 32, NnueV3Activation::PairwiseCReLU, 0x66bb4321U);
    params.contact_buckets = true;
    std::string error;
    const auto model = NnueModel::create_v3(std::move(params), error);
    CHECK_MSG(model != nullptr, error);
    if (!model) return;
    CHECK(model->uses_contact_buckets());

    NnueAccumulator acc;
    model->refresh(game, acc, nullptr);
    const int eval_avx = model->evaluate(game, acc);
    const int eval_scalar = model->evaluate_v3_scalar(game, acc);
    const int flip_avx = model->evaluate_flipped(game, acc);
    const int flip_scalar = model->evaluate_v3_scalar(game, acc, nullptr, true);
    CHECK_EQ(eval_avx, eval_scalar);
    CHECK_EQ(flip_avx, flip_scalar);

    // 実際に手番だけ反転させた局面で通常評価した値と evaluate_flipped が一致することを検証。
    Position flipped_pos = game;
    flipped_pos.make_search_null_move();
    NnueAccumulator flipped_acc;
    model->refresh(flipped_pos, flipped_acc, nullptr);
    CHECK_EQ(flip_avx, model->evaluate(flipped_pos, flipped_acc));

    const TempPath path("-v6-contact.nnue");
    CHECK_MSG(model->save(path.string(), error), error);
    const auto loaded = NnueModel::load(path.string(), error);
    CHECK_MSG(loaded != nullptr, error);
    if (!loaded) return;
    CHECK(loaded->uses_contact_buckets());
    NnueAccumulator loaded_acc;
    loaded->refresh(game, loaded_acc, nullptr);
    CHECK_EQ(loaded->evaluate(game, loaded_acc), eval_scalar);
    CHECK_EQ(loaded->evaluate_flipped(game, loaded_acc), flip_scalar);
}

}  // namespace

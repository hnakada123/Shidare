// NNUE: 差分更新と全計算の一致、ファイルの保存・読み込みと破損検出、v3/v4 の AVX2 と
// スカラー実装の一致、.sdata の特徴量との一致。

#include "evaluation.h"
#include "nnue.h"
#include "nnue_kernels.h"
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
#include <type_traits>
#include <vector>

using namespace shogi;
using test_fixtures::random_v3_parameters;
using test_fixtures::rotate;
using test_fixtures::TempPath;

namespace {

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
// v3（HalfKA_hm + Pairwise ClippedReLU + 3 層 MLP × 8 バケット + PSQT）

TEST_CASE(nnue_evaluator_switches_models) {
    const auto model = v3_model();
    if (!model) return;
    const Position position = random_game(42, 160);
    NnueAccumulator accumulator;
    model->refresh(position, accumulator, nullptr);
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

// 日本語を含むフォルダーに置いたモデルも読み込める（Windows では幅広文字のパスで開くので、
// ANSI コードページに依存しない）。パスと文字列の変換（path_to_text と path_from_text）も往復で戻る。
TEST_CASE(nnue_load_from_non_ascii_directory) {
    const auto model = v3_model();
    if (!model) return;
    namespace fs = std::filesystem;
    std::string error;
    const TempPath saved(".nnue");
    CHECK_MSG(model->save(saved.path(), error), error);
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
    NnueV3Parameters empty;
    CHECK(!NnueModel::create_v3(std::move(empty), error));
    auto out_of_range = random_v3_parameters(kNnueV3MinL1);
    out_of_range.ft_weights.front() = 5000;
    CHECK(!NnueModel::create_v3(std::move(out_of_range), error));
    CHECK(error.find("range") != std::string::npos);
}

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
    // Random 160-ply game testing compact NnueEvalState lazy chains (skipping plies + null-move aliasing + 46-bucket Finny).
    const auto model = v3_model();
    if (!model) return;
    NnueEvalState state;
    state.reset(model);
    std::mt19937 rng(777);
    Position game;
    state.refresh(game, 0);
    int sply = 0;
    for (int step = 0; step < 160; ++step) {
        const auto moves = game.generate_legal_moves();
        if (moves.empty() || game.terminal_status().is_terminal()) break;
        const auto move = moves[rng() % moves.size()];
        const int captured = move.drop ? 0 : game.piece_at(move.to);
        CHECK(game.do_move(move));
        if (sply >= 60) {
            state.refresh(game, 0);
            sply = 0;
        } else {
            state.push_move(game, move, captured, sply);
            ++sply;
        }
        // Deliberately resolve only every 3rd ply (or after a null move) to exercise lazy chains and null aliasing.
        if (step % 3 != 2) continue;
        if (step % 9 == 8 && sply < 62 && !game.is_in_check(game.side_to_move())) {
            const Position null_pos = game.make_null_move();
            state.push_null(sply);
            NnueAccumulator ref_null;
            model->refresh(null_pos, ref_null, nullptr);
            const int expected_null = model->evaluate_v3_scalar(null_pos, ref_null);
            CHECK_EQ(state.evaluate(null_pos, sply + 1), expected_null);
            CHECK_EQ(state.evaluate_scalar(null_pos, sply + 1), expected_null);
        }
        NnueAccumulator ref_full;
        model->refresh(game, ref_full, nullptr);
        const int expected = model->evaluate_v3_scalar(game, ref_full);
        CHECK_EQ(state.evaluate(game, sply), expected);
        CHECK_EQ(state.evaluate_scalar(game, sply), expected);
    }
}

TEST_CASE(nnue_v3_save_load_and_corruption) {
    const auto model = v3_model();
    if (!model) return;
    const Position game = random_game(777, 160);
    std::string error;
    const TempPath path("-v3.nnue");
    CHECK_MSG(model->save(path.path(), error), error);
    const auto loaded = NnueModel::load(path.path(), error);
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
    CHECK(!NnueModel::load(path.path(), error));
    CHECK(error.find("checksum") != std::string::npos);

    CHECK(model->save(path.path(), error));
    {
        std::fstream file(path.path(), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(12);  // feature dimension in the format header
        const char wrong_dimension = 0;
        file.write(&wrong_dimension, 1);
    }
    CHECK(!NnueModel::load(path.path(), error));
    CHECK(error.find("format") != std::string::npos);

    {
        std::ofstream file(path.path(), std::ios::binary | std::ios::trunc);
        file << "SHIDNN01";
    }
    CHECK(!NnueModel::load(path.path(), error));
    CHECK(!error.empty());

    std::filesystem::remove(path.path());
    CHECK(!NnueModel::load(path.path(), error));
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

TEST_CASE(nnue_v3_fc1_grouping_never_saturates) {
    // fc1 の重みの大きさに応じて 16 bit のまま足し合わせる個数が変わる。
    // 入力も重みも最大の組み合わせで、境目の前後の値がスカラー計算と一致するかを確かめる。
    const Position game = random_game(777, 80);
    for (const int magnitude : {20, 21, 22, 31, 32, 33, 127}) {
        NnueV3Parameters params = random_v3_parameters(kNnueV3DefaultL1);
        std::fill(params.ft_weights.begin(), params.ft_weights.end(), std::int16_t{0});
        std::fill(params.ft_bias.begin(), params.ft_bias.end(), std::int16_t{2047});
        std::mt19937 rng(static_cast<unsigned>(magnitude));
        for (auto& bucket : params.buckets) {
            const std::size_t inputs = bucket.fc1_weights.size() / static_cast<std::size_t>(params.l2);
            for (std::size_t i = 0; i < bucket.fc1_weights.size(); ++i) {
                // 出力 0 は全部正、出力 1 は全部負、残りは符号を混ぜる。
                const std::size_t output = i / inputs;
                const bool positive = output == 0 || (output != 1 && (rng() & 1U) != 0);
                bucket.fc1_weights[i] = static_cast<std::int8_t>(positive ? magnitude : -magnitude);
            }
        }
        std::string error;
        const auto model = NnueModel::create_v3(std::move(params), error);
        CHECK_MSG(model != nullptr, error);
        if (!model) continue;
        NnueAccumulator accumulator;
        model->refresh(game, accumulator, nullptr);
        CHECK_MSG(model->evaluate(game, accumulator) == model->evaluate_v3_scalar(game, accumulator),
                  "magnitude=" + std::to_string(magnitude));
    }
}

TEST_CASE(nnue_kernel_selection_follows_cpu) {
    const auto model = v3_model();
    if (!model) return;
    CHECK_EQ(std::string(model->kernel_name()),
             std::string(nnue_kernels::avx2_supported() ? "avx2" : "generic"));
}

TEST_CASE(nnue_ft_update_kernels_match) {
    // 汎用版と AVX2 版の差分更新が、桁あふれの折り返しも含めて一致するか。順伝播の一致は *_scalar_parity が確かめる。
#if defined(SHIDARE_NNUE_AVX2)
    if (!nnue_kernels::avx2_supported()) return;
    constexpr int kFeatures = 16;
    std::mt19937 rng(20270101U);
    const auto fill = [&rng](auto& buffer, std::size_t count) {
        buffer.allocate(count);
        for (std::size_t i = 0; i < count; ++i) {
            buffer.data()[i] = static_cast<std::decay_t<decltype(*buffer.data())>>(rng());
        }
    };
    const auto ft_equal = [](const auto& a, const auto& b) {
        return std::equal(a.data(), a.data() + a.size(), b.data());
    };
    for (const int l1 : {64, 512, kNnueV3MaxL1}) {
        const auto width = static_cast<std::size_t>(l1);
        AlignedBuffer<std::int16_t> ft_weights, src_ft;
        AlignedBuffer<std::int32_t> psqt_weights, src_psqt;
        fill(ft_weights, width * kFeatures);
        fill(src_ft, width);
        // PSQT は 32 bit の符号付きで足すので、あふれない大きさにする。
        fill(psqt_weights, static_cast<std::size_t>(kNnueV3Buckets) * kFeatures);
        fill(src_psqt, static_cast<std::size_t>(kNnueV3Buckets));
        for (auto* buffer : {&psqt_weights, &src_psqt}) {
            for (std::size_t i = 0; i < buffer->size(); ++i) buffer->data()[i] /= 64;
        }
        const nnue_kernels::FeatureWeights weights{ft_weights.data(), psqt_weights.data(), l1, kNnueV3Buckets};
        for (int n_add = 0; n_add <= 5; ++n_add) {
            for (int n_sub = 0; n_sub <= 5; ++n_sub) {
                int added[5];
                int removed[5];
                for (int& f : added) f = static_cast<int>(rng() % kFeatures);
                for (int& f : removed) f = static_cast<int>(rng() % kFeatures);
                const std::string detail = "l1=" + std::to_string(l1) + " add=" + std::to_string(n_add) +
                                           " sub=" + std::to_string(n_sub);
                AlignedBuffer<std::int16_t> ft_a, ft_b, copy_a, copy_b;
                AlignedBuffer<std::int32_t> psqt_a, psqt_b;
                for (auto* buffer : {&ft_a, &ft_b, &copy_a, &copy_b}) fill(*buffer, width);
                for (auto* buffer : {&psqt_a, &psqt_b}) fill(*buffer, static_cast<std::size_t>(kNnueV3Buckets));

                nnue_kernels::generic::ft_update(src_ft.data(), ft_a.data(), src_psqt.data(), psqt_a.data(),
                                                 weights, added, n_add, removed, n_sub);
                nnue_kernels::avx2::ft_update(src_ft.data(), ft_b.data(), src_psqt.data(), psqt_b.data(),
                                              weights, added, n_add, removed, n_sub);
                CHECK_MSG(ft_equal(ft_a, ft_b) && ft_equal(psqt_a, psqt_b), detail);

                nnue_kernels::generic::ft_update_inplace(ft_a.data(), psqt_a.data(), weights,
                                                         removed, n_sub, added, n_add, copy_a.data());
                nnue_kernels::avx2::ft_update_inplace(ft_b.data(), psqt_b.data(), weights,
                                                      removed, n_sub, added, n_add, copy_b.data());
                CHECK_MSG(ft_equal(ft_a, ft_b) && ft_equal(psqt_a, psqt_b), detail);
                CHECK_MSG(ft_equal(copy_a, ft_a) && ft_equal(copy_b, ft_a), detail);
                // 足した行を引き戻したので、元の値に戻る。
                CHECK_MSG(ft_equal(ft_a, src_ft) && ft_equal(psqt_a, src_psqt), detail);
            }
        }
    }
#endif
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
        CHECK_MSG(model->save(path.path(), error), error);
        const auto loaded = NnueModel::load(path.path(), error);
        CHECK_MSG(loaded != nullptr, error);
        if (!loaded) continue;
        NnueAccumulator loaded_acc;
        loaded->refresh(game, loaded_acc, nullptr);
        CHECK_EQ(model->evaluate(game, accumulator), loaded->evaluate(game, loaded_acc));
        CHECK_EQ(loaded->evaluate(game, loaded_acc), loaded->evaluate_v3_scalar(game, loaded_acc));
    }
}

TEST_CASE(nnue_stack_invalidates_root_on_model_switch) {
    const Position root = random_game(31415, 24);
    const auto moves = root.generate_legal_moves();
    CHECK(!moves.empty());
    Move mv{};
    for (const Move& candidate : moves) {
        if (candidate.piece != PieceType::King) {
            mv = candidate;
            break;
        }
    }
    CHECK(mv.is_valid());

    Position child = root;
    MoveUndo undo;
    child.make_move(mv, undo);

    std::string err;
    const auto model_a = NnueModel::create_v3(
        random_v3_parameters(128, 32, NnueV3Activation::PairwiseCReLU, 0x11112222U), err);
    const auto model_b = NnueModel::create_v3(
        random_v3_parameters(256, 32, NnueV3Activation::PairwiseCReLU, 0x33334444U), err);
    CHECK(model_a != nullptr && model_b != nullptr);

    NnueStack stack;
    stack.reset(model_a);
    stack.enter_root_child(root, child, mv, undo.captured);
    (void)stack.evaluate(child, 1);

    // 同一局面で別モデル（幅も重みも異なる）へ切り替えても、旧ルートアキュムレータが残らないこと。
    stack.reset(model_b);
    stack.enter_root_child(root, child, mv, undo.captured);
    const int eval_after_switch = stack.evaluate(child, 1);

    NnueAccumulator fresh_acc;
    model_b->refresh(child, fresh_acc, nullptr);
    const int expected_b = model_b->evaluate(child, fresh_acc);
    CHECK_EQ(eval_after_switch, expected_b);
}

TEST_CASE(nnue_load_rejects_non_regular_and_forged_header_size) {
    namespace fs = std::filesystem;
    std::string error;

    // ディレクトリ（非通常ファイル）はオープン前に拒否する。
    const TempPath dir_holder("-dir");
    std::error_code ec;
    fs::create_directories(dir_holder.path(), ec);
    CHECK(!ec);
    CHECK(NnueModel::load(dir_holder.path(), error) == nullptr);
    CHECK(error.find("not a regular file") != std::string::npos);

    // 36 バイトだけの偽装ヘッダ（巨大 L1=1024 を主張）をメモリ確保前にサイズ不一致で拒否する。
    const TempPath forged(".nnue");
    {
        std::ofstream out(forged.path(), std::ios::binary);
        const char magic[8] = {'S', 'H', 'I', 'D', 'N', 'N', '0', '1'};
        out.write(magic, 8);
        auto write_u32 = [&](std::uint32_t v) {
            const char b[4] = {
                static_cast<char>(v & 0xFFU), static_cast<char>((v >> 8) & 0xFFU),
                static_cast<char>((v >> 16) & 0xFFU), static_cast<char>((v >> 24) & 0xFFU),
            };
            out.write(b, 4);
        };
        write_u32(3U);                                                      // version
        write_u32(static_cast<std::uint32_t>(kNnueV3FeatureCount));         // feature_count
        write_u32(1024U);                                                   // l1_half (max)
        write_u32(32U | (32U << 8) | (8U << 16));                           // dims
        write_u32(127U | (64U << 8) | (16U << 16) | (128U << 24));          // scales
        write_u32(216526980U);                                              // expected payload size for L1=1024
        write_u32(0U);                                                      // crc
    }
    CHECK(NnueModel::load(forged.path(), error) == nullptr);
    CHECK(!error.empty());
}

}  // namespace

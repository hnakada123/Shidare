#include "transposition.h"
#include "position.h"
#include "test_support.h"
#include <thread>
#include <vector>

TEST_CASE(transposition_table) {
    shogi::SharedTranspositionTable table;
    CHECK(table.resize_mb(1));
    // Histories that transpose have the same board position key, but distinct transposition keys.
    shogi::Position a, b;
    for (const auto* move : {"7g7f", "3c3d", "2g2f", "8c8d"}) CHECK(a.apply_usi_move(move));
    for (const auto* move : {"2g2f", "8c8d", "7g7f", "3c3d"}) CHECK(b.apply_usi_move(move));
    CHECK_EQ(a.position_key(), b.position_key());
    CHECK(a.transposition_key() != b.transposition_key());
    const auto move = a.generate_legal_moves().front();
    shogi::TTEntry absent;
    CHECK(!table.probe(a.position_key(), absent));
    CHECK(!table.probe(b.transposition_key(), absent));
    CHECK(table.resize_mb(1));
    // Static eval round-trip (2-cp resolution) and preservation when storing kTtNoEval.
    {
        shogi::TTEntry e;
        e.key = 0x123456789ABCDEF0ULL;
        e.depth = 6;
        e.score = 420;
        e.static_eval = -1234;
        e.bound = shogi::BoundType::Lower;
        e.generation = 1;
        e.best_move = move;
        e.tt_pv = true;
        table.store(e);
        shogi::TTEntry out;
        CHECK(table.probe(e.key, out));
        CHECK(out.static_eval == -1234 && out.tt_pv);
        shogi::TTEntry update = e;
        update.depth = 7;
        update.static_eval = shogi::kTtNoEval;
        update.tt_pv = false;
        table.store(update);
        CHECK(table.probe(e.key, out));
        CHECK(out.depth == 7 && out.static_eval == -1234 && out.tt_pv);

        // 同世代の深い Exact エントリは、浅い Exact / 同深さの非 Exact で上書きされない。
        shogi::TTEntry exact_deep;
        exact_deep.key = 0x0FEDCBA987654321ULL;
        exact_deep.depth = 0;
        exact_deep.score = 29997;
        exact_deep.bound = shogi::BoundType::Exact;
        exact_deep.generation = 1;
        exact_deep.best_move = move;
        table.store(exact_deep);

        shogi::TTEntry shallow_exact = exact_deep;
        shallow_exact.depth = -1;
        shallow_exact.score = 2500;
        shallow_exact.best_move = a.generate_legal_moves().back();
        table.store(shallow_exact);
        CHECK(table.probe(exact_deep.key, out));
        CHECK_EQ(out.depth, 0);
        CHECK_EQ(out.score, 29997);
        CHECK(out.best_move == move);

        shogi::TTEntry same_depth_lower = exact_deep;
        same_depth_lower.bound = shogi::BoundType::Lower;
        same_depth_lower.score = 1000;
        table.store(same_depth_lower);
        CHECK(table.probe(exact_deep.key, out));
        CHECK_EQ(out.bound, shogi::BoundType::Exact);
        CHECK_EQ(out.score, 29997);

        // 次世代の浅い Exact でも深い Exact は劣化させず世代のみ更新する。
        shogi::TTEntry next_gen_shallow = shallow_exact;
        next_gen_shallow.generation = 2;
        table.store(next_gen_shallow);
        CHECK(table.probe(exact_deep.key, out));
        CHECK_EQ(out.depth, 0);
        CHECK_EQ(out.score, 29997);
        CHECK_EQ(out.generation, 2);
        CHECK(out.best_move == move);
    }
    std::atomic_bool start{false};
    std::atomic_int mismatches{0};
    std::atomic_int hits{0};
    std::vector<std::thread> workers;
    for (int thread = 0; thread < 4; ++thread) {
        workers.emplace_back([&, thread] {
            while (!start.load(std::memory_order_acquire)) {}
            for (int i = 0; i < 100000; ++i) {
                const int tag = (i * 5 + thread * 3) % 8 + 1;
                shogi::TTEntry entry;
                entry.key = static_cast<std::uint64_t>(tag) << 20;
                entry.score = tag * 100;
                entry.depth = tag;
                entry.generation = 1;
                entry.best_move.from = tag;
                entry.best_move.to = tag + 9;
                entry.best_move.piece = shogi::PieceType::Pawn;
                table.store(entry);
                shogi::TTEntry result;
                if (table.probe(entry.key, result)) {
                    ++hits;
                    if (result.score != entry.score || result.depth != entry.depth) ++mismatches;
                }
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (auto& worker : workers) worker.join();
    CHECK(hits.load() > 0);
    CHECK_EQ(mismatches.load(), 0);

    // Clear resets entries in-place and hashfull_permille tracks current generation.
    CHECK(table.clear());
    const std::uint8_t gen = table.next_generation();
    CHECK_EQ(table.hashfull_permille(gen), 0);
    for (std::uint64_t k = 1; k <= 2000; ++k) {
        shogi::TTEntry e;
        e.key = k * 0x9E3779B97F4A7C15ULL;
        e.depth = 3;
        e.score = 10;
        e.generation = gen;
        table.store(e);
    }
    CHECK(table.hashfull_permille(gen) >= 0);
}

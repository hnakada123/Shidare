#include "transposition.h"
#include "position.h"
#include "test_support.h"
#include <thread>
#include <vector>

int run_transposition_tests() {
    shogi::SharedTranspositionTable table;
    CHECK(table.resize_mb(1));
    // Histories that transpose share only the ordering hint, never a bound.
    shogi::Position a, b;
    for (const auto* move : {"7g7f", "3c3d", "2g2f", "8c8d"}) CHECK(a.apply_usi_move(move));
    for (const auto* move : {"2g2f", "8c8d", "7g7f", "3c3d"}) CHECK(b.apply_usi_move(move));
    CHECK(a.position_key() == b.position_key());
    CHECK(a.transposition_key() != b.transposition_key());
    const auto move = a.generate_legal_moves().front();
    table.store_move(a.position_key(), move, 4, 1);
    CHECK(b.move_to_usi(table.probe_move(b.position_key())) == a.move_to_usi(move));
    shogi::TTEntry absent;
    CHECK(!table.probe(a.position_key(), absent));
    CHECK(!table.probe(b.transposition_key(), absent));
    CHECK(!table.probe_move(b.position_key() ^ 1).is_valid());
    CHECK(table.resize_mb(1));
    CHECK(!table.probe_move(b.position_key()).is_valid());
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
                table.store_move(entry.key, entry.best_move, tag, 1);
                const auto hint = table.probe_move(entry.key);
                if (hint.is_valid() && (hint.from != tag || hint.to != tag + 9)) ++mismatches;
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
    CHECK(mismatches.load() == 0);
    return test_support::failure_count();
}

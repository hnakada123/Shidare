#include "transposition.h"
#include "test_support.h"
#include <thread>
#include <vector>

int run_transposition_tests() {
    shogi::SharedTranspositionTable table;
    CHECK(table.resize_mb(1));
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
    CHECK(mismatches.load() == 0);
    return test_support::failure_count();
}

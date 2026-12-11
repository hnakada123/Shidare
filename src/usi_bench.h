#pragma once

#include <string>
#include <vector>

#include "position.h"
#include "search.h"
#include "usi_controller.h"

namespace shogi {

class BenchRunner {
public:
    static void run(const std::vector<std::string>& tokens,
                    const Position& current_position,
                    bool position_valid,
                    const EngineConfig& config,
                    Search& search,
                    MemoryBudgetCoordinator& memory);

    static void run_tsume(const std::vector<std::string>& tokens, int threads);
};

class PerftRunner {
public:
    static constexpr int kMaxDepth = 16;

    static void run(const std::vector<std::string>& tokens,
                    const Position& position,
                    bool position_valid,
                    int threads);
};

}  // namespace shogi

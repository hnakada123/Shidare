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
                    const EngineConfig& config,
                    Search& search,
                    MemoryBudgetCoordinator& memory);

    static void run_tsume(const std::vector<std::string>& tokens, int threads);
};

class PerftRunner {
public:
    static void run(const std::vector<std::string>& tokens,
                    const Position& position,
                    int threads);
};

}  // namespace shogi

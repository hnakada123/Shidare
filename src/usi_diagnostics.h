#pragma once

#include <functional>
#include <string>
#include <vector>

#include "evaluation.h"
#include "position.h"
#include "usi_controller.h"

namespace shogi {

class DiagnosticsRunner {
public:
    // eval 系診断コマンドを処理したら true。before_run は処理開始前に探索停止等を行うフック。
    static bool handle(const std::vector<std::string>& tokens,
                       const Position& position,
                       bool position_valid,
                       const Evaluator& evaluator,
                       const EngineConfig& config,
                       const std::function<void()>& before_run);
};

}  // namespace shogi

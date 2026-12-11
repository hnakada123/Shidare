#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "book.h"
#include "evaluation.h"
#include "position.h"
#include "search.h"
#include "tsume_solver.h"
#include "usi_controller.h"
#include "usi_options.h"

namespace shogi {

class UsiEngine {
public:
    UsiEngine();
    ~UsiEngine();

    void loop();

private:
    Position position_;
    bool position_valid_ = true;
    bool mate_position_valid_ = true;

    EngineConfig config_;
    Evaluator evaluator_;
    Search search_;
    MemoryBudgetCoordinator memory_;
    Book book_;
    SearchController controller_;
    usi::OptionRegistry options_;

    void build_options();
    bool handle_line(const std::string& line);
    void set_option(const std::string& line);
    void handle_isready();
    void load_nnue_asset(const std::filesystem::path& path, bool stop_first, bool echo_path);
    void install_evaluator();
    void update_position_rules();
    bool book_enabled_for(const SearchOptions& options) const;
    bool set_position(const std::vector<std::string>& tokens);

    void start_search(const std::vector<std::string>& tokens);
    void start_mate(const std::vector<std::string>& tokens);
    void start_tsume(const std::vector<std::string>& tokens);
};

}  // namespace shogi

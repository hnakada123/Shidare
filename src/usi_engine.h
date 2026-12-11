#pragma once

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
    void handle_line(const std::string& line);
    void set_option(const std::string& line);
    void handle_isready();
    void install_evaluator();
    void update_position_rules();
    bool book_enabled_for(const SearchOptions& options) const;
    bool set_position(const std::vector<std::string>& tokens);

    void start_search(const std::vector<std::string>& tokens);
    void start_mate(const std::vector<std::string>& tokens);
    void start_tsume(const std::vector<std::string>& tokens);

    void report_bestmove(const SearchResult& result, const Position& snapshot,
                         int resign_value, bool show_ponder) const;
    void print_info(const SearchInfo& info) const;
    void print_mate_info(const TsumeProgressInfo& info, const Position& snapshot,
                         bool root_is_and) const;
};

}  // namespace shogi

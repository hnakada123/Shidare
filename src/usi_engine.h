#pragma once

#include <condition_variable>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "book.h"
#include "search.h"

namespace shogi {

class UsiEngine {
public:
    UsiEngine() = default;
    ~UsiEngine();

    void loop();

private:
    Position position_;
    bool tsume_mode_ = false;
    bool position_valid_ = true;
    bool mate_position_valid_ = true;
    void start_tsume(const std::string& line);
    void start_mate(const std::string& line);
    Search search_;
    std::unique_ptr<ParallelTeam> perft_team_;
    Book book_;
    mutable std::mutex mutex_;
    mutable std::mutex search_state_mutex_;
    std::condition_variable search_state_cv_;
    std::thread search_thread_;
    std::atomic_bool stop_requested_{false};
    std::atomic_bool usi_ponder_{false};
    std::atomic_bool debug_{false};
    std::atomic_bool show_currline_{false};
    std::atomic_bool show_refutations_{false};
    std::atomic_int multi_pv_{1};
    std::atomic_int threads_{1};
    PositionRules position_rules_{};
    bool pondering_ = false;
    bool ponderhit_ = false;
    std::shared_ptr<std::atomic<std::int64_t>> ponder_hit_time_;
    bool suppress_bestmove_ = false;
    int minimum_thinking_time_ms_ = 0;
    int network_delay_ms_ = 0;
    int network_delay2_ms_ = 0;
    int slow_mover_ = 100;
    int resign_value_ = 99999;
    bool limit_strength_ = false;
    bool use_move_hints_ = false;
    bool use_reverse_futility_ = true;
    bool use_null_move_ = true;
    bool use_qsearch_pruning_ = true;
    int strength_ = SearchOptions::kDefaultStrength;
    bool analyse_mode_ = false;
    bool usi_own_book_ = true;
    std::string book_dir_ = "book";
    std::string book_file_ = "shidare_book.db";
    bool book_loaded_ = false;
    bool eval_file_configured_ = false;

    void handle_line(const std::string& line);
    void set_option(const std::string& line);
    void apply_position_rules(Position& position) const;
    void stop_search(bool report_bestmove = false);
    void start_search(const std::string& line);
    void run_bench(const std::string& line);
    void run_tsume_bench(const std::vector<std::string>& tokens);
    void run_perft(const std::string& line);
    bool set_position(const std::string& line);
    SearchOptions parse_go_options(const std::string& line) const;
    void report_bestmove(const SearchResult& result, const Position& snapshot,
                         int resign_value, bool show_ponder) const;
    void print_info(const SearchInfo& info) const;
};

}  // namespace shogi

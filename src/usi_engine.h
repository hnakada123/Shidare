#pragma once

#include <condition_variable>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "book.h"
#include "search.h"
#include "tsume_solver.h"
#include "usi_options.h"

namespace shogi {

class TsumeParallelDfpnSearch;

class UsiEngine {
public:
    UsiEngine();
    ~UsiEngine();

    void loop();

private:
    Position position_;
    bool tsume_mode_ = false;
    bool use_learned_tsume_order_ = false;
    TsumePostSearchLevel post_search_level_ = TsumePostSearchLevel::MinLength;
    bool root_is_and_if_checked_ = true;
    std::uint64_t nodes_limit_ = 0;
    bool position_valid_ = true;
    bool mate_position_valid_ = true;
    void start_tsume(const std::string& line);
    void start_mate(const std::string& line);
    // 評価関数（EvalFile と EvalWeights）。変更したら search_ にも渡す。
    Evaluator evaluator_;
    Search search_;
    std::unique_ptr<ParallelTeam> perft_team_;
    std::unique_ptr<TsumeParallelDfpnSearch> mate_dfpn_pool_;
    std::size_t hash_size_mb_ = 16;
    std::size_t mate_dfpn_pool_hash_mb_ = 0;
    Book book_;
    mutable std::mutex mutex_;
    mutable std::mutex search_state_mutex_;
    std::condition_variable search_state_cv_;
    std::thread search_thread_;
    std::atomic_bool stop_requested_{false};
    std::atomic_bool usi_ponder_{usi::kDefaultUsiPonder};
    std::atomic_bool debug_{false};
    std::atomic_bool show_currline_{false};
    std::atomic_bool show_refutations_{false};
    std::atomic_int multi_pv_{usi::kDefaultMultiPv};
    std::atomic_int threads_{usi::kDefaultThreads};
    PositionRules position_rules_{};
    bool pondering_ = false;
    bool ponderhit_ = false;
    std::shared_ptr<std::atomic<std::int64_t>> ponder_hit_time_;
    bool suppress_bestmove_ = false;
    std::atomic_bool suppress_info_{false};
    TimeSettings time_settings_{};
    int resign_value_ = usi::kDefaultResignValue;
    bool limit_strength_ = false;
    bool use_move_hints_ = false;
    bool use_endgame_mate_probe_ = false;
    bool use_precision_correction_ = false;
    bool use_state_space_time_ = true;
    bool use_replica_tempering_ = false;
    bool use_eligibility_history_ = false;
    bool use_free_energy_root_ = false;
    bool use_rg_pruning_ = false;
    bool use_percolation_pruning_ = false;
    bool use_tempo_pruning_ = false;
    bool use_phase_gain_schedule_ = false;
    bool use_reverse_futility_ = true;
    bool use_null_move_ = true;
    bool use_qsearch_pruning_ = true;
    int strength_ = SearchOptions::kDefaultStrength;
    bool analyse_mode_ = false;
    bool usi_own_book_ = usi::kDefaultOwnBook;
    std::string book_dir_ = usi::kDefaultBookDir;
    std::string book_file_ = usi::kDefaultBookFile;
    bool book_loaded_ = false;
    bool eval_file_configured_ = false;

    void handle_line(const std::string& line);
    void set_option(const std::string& line);
    // USI オプションの表。usi の応答と setoption の両方に使う（既定値の一部は現在の設定を示す）。
    std::vector<usi::Option> options();
    void update_position_rules();
    // 評価関数を変えた後に探索へ渡し、以前の評価で得た置換表と履歴を捨てる。
    void install_evaluator();
    bool book_enabled_for(const SearchOptions& options) const;
    // eval 系の診断コマンドを処理したら true（usi_diagnostics.cpp）。
    bool handle_diagnostic_command(const std::string& line);
    void apply_position_rules(Position& position) const;
    void stop_search(bool report_bestmove = false);
    void start_search(const std::string& line);
    // bench と perft は usi_bench.cpp。
    void run_bench(const std::string& line);
    void run_tsume_bench(const std::vector<std::string>& tokens);
    void run_perft(const std::string& line);
    bool set_position(const std::string& line);
    SearchOptions parse_go_options(const std::string& line) const;
    void report_bestmove(const SearchResult& result, const Position& snapshot,
                         int resign_value, bool show_ponder) const;
    void print_info(const SearchInfo& info) const;
    void print_mate_info(const TsumeProgressInfo& info, const Position& snapshot,
                         bool root_is_and) const;
};

}  // namespace shogi

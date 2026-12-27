#pragma once

// 探索中の進捗報告・読み筋（currline）・反駁手順（refutations）・CPU 負荷計測を一元管理する。
// SearchWorker は停止判定とノード探索に専念し、USI 通知の組み立ては SearchReporter に委譲する。

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "position.h"
#include "search.h"

namespace shogi {

// 合法手順を root から順に検証しながら USI 読み筋文字列へ整形する。
std::string format_pv_moves(const Position& root, const std::vector<Move>& moves);

class SearchReporter {
public:
    void configure(const Position& root,
                   const SearchOptions& options,
                   std::size_t worker_count,
                   std::size_t legal_count,
                   std::function<void(const SearchInfo&)> callback);

    void reset_refutations(const std::vector<CompactMove>& root_moves);
    void update_line(std::size_t worker_index, const std::vector<Move>& moves, bool idle);
    void record_refutation(std::size_t index, std::string line);
    std::vector<std::string> snapshot_refutations() const;

    void emit(SearchInfo info, bool include_details = false);

    // 次の定期通知の時刻を過ぎたか（置換表の使用率など、通知用の集計を省くための事前確認）。
    bool heartbeat_due(int elapsed_ms) const {
        return elapsed_ms >= next_heartbeat_ms_.load(std::memory_order_relaxed);
    }
    void maybe_emit_heartbeat(int elapsed_ms,
                              int depth,
                              int seldepth,
                              std::uint64_t nodes,
                              int hashfull_permille,
                              const std::string& current_move,
                              int current_move_number);

private:
    std::atomic_int next_heartbeat_ms_{1000};
    mutable std::mutex mutex_;
    std::function<void(const SearchInfo&)> callback_;
    Position root_;
    int threads_ = 1;
    double cpu_start_ = 0.0;
    bool show_currline_ = false;
    bool show_refutations_ = false;
    std::vector<std::string> lines_;
    std::vector<std::string> refutations_;
};

}  // namespace shogi

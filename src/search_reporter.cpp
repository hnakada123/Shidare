#include "search_reporter.h"

#include <algorithm>
#include <utility>

#include "cpu_time.h"

namespace shogi {

std::string format_pv_moves(const Position& root, const std::vector<Move>& moves) {
    Position position = root;
    std::string pv;
    for (const Move& move : moves) {
        if (position.terminal_status().is_terminal() || !move.is_valid()) break;
        if (!position.is_legal_move(move)) break;
        if (!pv.empty()) pv += ' ';
        pv += position.move_to_usi(move);
        position.do_move(move);
    }
    return pv;
}

void SearchReporter::configure(const Position& root,
                               const SearchOptions& options,
                               std::size_t worker_count,
                               std::size_t legal_count,
                               std::function<void(const SearchInfo&)> callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    next_heartbeat_ms_.store(1000, std::memory_order_relaxed);
    callback_ = std::move(callback);
    root_ = root;
    threads_ = static_cast<int>(worker_count);
    cpu_start_ = process_cpu_seconds();
    show_currline_ = options.show_currline;
    show_refutations_ = options.show_refutations;
    lines_.assign(worker_count, std::string{});
    refutations_.assign(legal_count, std::string{});
}

void SearchReporter::reset_refutations(const std::vector<CompactMove>& root_moves) {
    if (!show_refutations_) return;
    std::lock_guard<std::mutex> lock(mutex_);
    refutations_.resize(root_moves.size());
    for (std::size_t i = 0; i < root_moves.size(); ++i) {
        refutations_[i] = root_.move_to_usi(root_moves[i]);
    }
}

void SearchReporter::update_line(std::size_t worker_index, const std::vector<Move>& moves, bool idle) {
    if (!show_currline_) return;
    std::string line = idle ? std::string{} : format_pv_moves(root_, moves);
    std::lock_guard<std::mutex> lock(mutex_);
    if (worker_index < lines_.size()) {
        lines_[worker_index] = std::move(line);
    }
}

void SearchReporter::record_refutation(std::size_t index, std::string line) {
    if (!show_refutations_) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (index < refutations_.size()) {
        refutations_[index] = std::move(line);
    }
}

std::vector<std::string> SearchReporter::snapshot_refutations() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return refutations_;
}

void SearchReporter::emit(SearchInfo info, bool include_details) {
    const double cpu_now = process_cpu_seconds();
    if (cpu_now >= 0.0 && cpu_start_ >= 0.0) {
        const double capacity = static_cast<double>(info.elapsed_ms) * threads_;
        info.cpuload_permille =
            capacity <= 0.0 ? 0
                            : static_cast<int>(std::clamp(
                                  (cpu_now - cpu_start_) * 1000000.0 / capacity, 0.0, 1000.0));
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!callback_) return;
    if (include_details) {
        if (show_currline_) info.current_lines = lines_;
        if (show_refutations_) info.refutations = refutations_;
    }
    callback_(info);
}

void SearchReporter::maybe_emit_heartbeat(int elapsed_ms,
                                          int depth,
                                          int seldepth,
                                          std::uint64_t nodes,
                                          int hashfull_permille,
                                          const std::string& current_move,
                                          int current_move_number) {
    int next_ms = next_heartbeat_ms_.load(std::memory_order_relaxed);
    if (elapsed_ms < next_ms ||
        !next_heartbeat_ms_.compare_exchange_strong(next_ms, elapsed_ms + 1000,
                                                    std::memory_order_relaxed)) {
        return;
    }
    SearchInfo info;
    info.depth = depth;
    info.seldepth = seldepth;
    info.has_score = false;
    info.nodes = nodes;
    info.elapsed_ms = elapsed_ms;
    info.hashfull_permille = hashfull_permille;
    info.current_move = current_move;
    info.current_move_number = current_move_number;
    emit(std::move(info), true);
}

}  // namespace shogi

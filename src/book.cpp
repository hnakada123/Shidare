#include "book.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string_view>

namespace shogi {

namespace {
// Book positions share a key across move orders; actual game history stays in Position.
std::string book_key(const std::string& sfen, int& ply) {
    std::istringstream in(sfen);
    std::string board, side, hand, extra;
    if (!(in >> board >> side >> hand >> ply) || ply < 1 || (in >> extra) ||
        (side != "b" && side != "w")) return {};
    return board + " " + side + " " + hand;
}
}  // namespace

bool Book::load(const std::filesystem::path& path) {
    entries_.clear();
    loaded_ = false;
    max_ply_ = 0;

    std::ifstream file(path);
    if (!file.is_open()) {
        return false;
    }

    std::string line;
    std::string current_sfen;

    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        constexpr std::string_view kMaxPlyHeader = "# SHIDARE_MAX_PLY ";
        if (line.rfind(kMaxPlyHeader, 0) == 0) {
            std::istringstream limit(line.substr(kMaxPlyHeader.size()));
            int value = 0;
            if (limit >> value && value > 0) max_ply_ = value;
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }

        if (line.rfind("sfen ", 0) == 0) {
            int ply = 0;
            current_sfen = book_key(line.substr(5), ply);
            continue;
        }

        if (current_sfen.empty()) {
            continue;
        }

        std::istringstream iss(line);
        BookEntry entry;
        if (!(iss >> entry.best_move >> entry.ponder_move >> entry.score >> entry.depth >>
              entry.count)) {
            continue;
        }

        entries_[current_sfen].push_back(entry);
    }

    loaded_ = true;
    return true;
}

const std::vector<BookEntry>* Book::lookup(const std::string& sfen) const {
    int ply = 0;
    const std::string key = book_key(sfen, ply);
    if (key.empty() || (max_ply_ > 0 && ply > max_ply_)) return nullptr;
    const auto it = entries_.find(key);
    if (it == entries_.end()) {
        return nullptr;
    }
    return &it->second;
}

std::optional<BookMove> Book::select(const Position& position, const std::vector<std::string>* allowed) const {
    const auto* entries = lookup(position.to_sfen());
    if (!entries || entries->empty() || position.terminal_status().is_terminal()) return std::nullopt;
    for (const BookEntry& entry : *entries) {
        if (allowed && std::find(allowed->begin(), allowed->end(), entry.best_move) == allowed->end()) continue;
        Position after = position;
        if (!after.apply_usi_move(entry.best_move)) continue;
        bool repeated = false;
        const TerminalStatus after_status = after.search_terminal_status(0, repeated);
        // 局面キーは手数を含まないため、定跡による千日手ループや望まない終局は避ける。
        if (repeated || (after_status.is_terminal() && after_status.outcome != TerminalOutcome::Loss)) {
            continue;
        }
        BookMove move{entry, false};
        move.ponder_playable = entry.ponder_move != "none" && !after_status.is_terminal() &&
                               after.apply_usi_move(entry.ponder_move);
        return move;
    }
    return std::nullopt;
}

}  // namespace shogi

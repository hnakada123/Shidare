#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "position.h"

namespace shogi {

struct BookEntry {
    std::string best_move;
    std::string ponder_move;
    int score = 0;
    int depth = 0;
    int count = 0;
};

// 定跡から選んだ手。予想手（ponder）は着手後の局面で指せるときだけ使える。
struct BookMove {
    BookEntry entry;
    bool ponder_playable = false;
};

class Book {
public:
    bool load(const std::filesystem::path& path);
    bool is_loaded() const { return loaded_; }
    const std::vector<BookEntry>* lookup(const std::string& sfen) const;
    // 局面の定跡手のうち、合法で、allowed を渡したときはその中に含まれる最初の手を選ぶ。
    // 定跡にない局面や終局している局面では nullopt。
    std::optional<BookMove> select(const Position& position,
                                   const std::vector<std::string>* allowed = nullptr) const;

private:
    std::unordered_map<std::string, std::vector<BookEntry>> entries_;
    bool loaded_ = false;
    int max_ply_ = 0;
};

}  // namespace shogi

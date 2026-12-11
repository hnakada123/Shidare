#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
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

struct BookLoadResult {
    bool ok = false;
    std::size_t entry_count = 0;
    std::size_t skipped_lines = 0;
    int max_ply = 0;
};

struct BookSelectionOptions {
    bool deterministic = true;  // true ならファイル先頭（最良順）の合法手、false なら頻度・評価値重み付き選択
    std::uint64_t seed = 0;     // deterministic == false 時の乱数シード（0 なら局面キーと手数から決定）
    int score_margin_cp = 40;   // 重み付き選択で最良候補から許容する評価値差
};

// 定跡から選んだ手。予想手（ponder）は着手後の局面で指せるときだけ使える。
struct BookMove {
    BookEntry entry;
    bool ponder_playable = false;
};

class Book {
public:
    BookLoadResult load_detailed(const std::filesystem::path& path);
    bool load(const std::filesystem::path& path) { return load_detailed(path).ok; }
    void clear();
    bool is_loaded() const { return loaded_; }
    int max_ply() const { return max_ply_; }

    const std::vector<BookEntry>* lookup(std::string_view sfen) const;
    const std::vector<BookEntry>* lookup_key(const std::string& position_key, int ply) const;

    // 局面の定跡手のうち、合法かつ allowed（指定時）に含まれ、千日手・望まない終局を避ける手を選ぶ。
    // 定跡にない局面や終局している局面では nullopt。
    std::optional<BookMove> select(const Position& position,
                                   const std::vector<std::string>* allowed = nullptr,
                                   const BookSelectionOptions& options = {}) const;

private:
    std::unordered_map<std::string, std::vector<BookEntry>> entries_;
    bool loaded_ = false;
    int max_ply_ = 0;
};

}  // namespace shogi

#pragma once

// USI プロトコル応答（bestmove / info / 詰み進捗 / tsume / 読み筋）の整形・出力。
// UsiEngine のコマンド制御から出力フォーマット責務を分離する。

#include <string>
#include <vector>

#include "position.h"
#include "search.h"
#include "tsume.h"
#include "tsume_solver.h"

namespace shogi::usi {

// 盤面 snapshot から指し手列を USI 文字列へ整形する。
std::string format_usi_pv(const Position& snapshot, const std::vector<Move>& line);

void write_bestmove(const SearchResult& result,
                    const Position& snapshot,
                    int resign_value,
                    bool show_ponder);

void write_search_info(const SearchInfo& info);

void write_mate_info(const TsumeProgressInfo& info,
                     const Position& snapshot,
                     bool root_is_and);

void write_tsume_result(const TsumeResult& result, const Position& snapshot);

}  // namespace shogi::usi

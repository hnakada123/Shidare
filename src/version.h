#pragma once

// Shidare のバージョン。CMakeLists.txt はこの定義を読んでプロジェクトのバージョンにする。
// 更新時は README.md の記載と合わせ、リリース時に同じ番号のタグ（例: v1.0.0）を付ける。
#define SHIDARE_VERSION "1.0.11"

namespace shogi {

constexpr const char* kEngineName = "Shidare";
constexpr const char* kEngineVersion = SHIDARE_VERSION;

}  // namespace shogi

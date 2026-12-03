#pragma once

// USI で受け取る文字列（setoption の値）とファイルパスの相互変換。
// Linux・macOS ではバイト列をそのままパスにする。Windows ではファイルを幅広文字（UTF-16）の
// パスで開き、文字列との変換を次のように揃える（std::filesystem の既定の変換はコンパイラごとに
// 異なり、MinGW の libstdc++ は UTF-8、MSVC は ANSI コードページを使うため）。

#include <filesystem>
#include <string>

namespace shogi {

// GUI が送ったパス文字列をパスにする。Windows では UTF-8 として解釈し、UTF-8 として不正なら
// ANSI コードページ（日本語版では Shift_JIS）として解釈する。
std::filesystem::path path_from_text(const std::string& text);

// info string などに出力するためのパス文字列。Windows では UTF-8 にする。
std::string path_to_text(const std::filesystem::path& path);

}  // namespace shogi

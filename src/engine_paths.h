#pragma once

// 実行ファイルの場所を基準にした、評価関数ファイルと定跡ファイルのパス解決。
// GUI はエンジンを任意の作業ディレクトリから起動するため、相対パスは実行ファイル横も探す。

#include <filesystem>
#include <string>

namespace shogi {

// 実行ファイルの実体があるディレクトリ。取得できない環境では空のパスを返し、
// 呼び出し側は作業ディレクトリ基準の解決に戻る。
std::filesystem::path executable_directory();

// 実行ファイル横（または macOS バンドル内 Resources/Shidare）の eval/shidare.nnue の相対オプション値。
// なければ空文字列。
std::string default_bundled_eval_option_value();

// 実行ファイル横（または macOS バンドル内 Resources/Shidare）の eval/shidare.nnue。なければ空のパス。
std::filesystem::path default_bundled_eval_path();

// EvalFile の値を解決する。絶対パスか作業ディレクトリにあればそのまま、
// なければ実行ファイル横を探し、どちらにもなければ元の値のパスを返す。
// 値は path_from_text でパスにする（Windows では UTF-8 か ANSI コードページとして解釈）。
std::filesystem::path resolve_eval_file_path(const std::string& raw);

// BookDir と BookFile から定跡ファイルのパスを作る。相対の BookDir は実行ファイル横を基準にする。
std::filesystem::path resolve_book_path(const std::string& book_dir, const std::string& book_file);

}  // namespace shogi

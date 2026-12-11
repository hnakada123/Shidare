#pragma once

// 実行ファイルの場所を基準にした、評価関数・重み・定跡ファイルの統一パス解決。
// GUI はエンジンを任意の作業ディレクトリから起動するため、相対パスは実行ファイル横および
// macOS バンドル内の Resources/Shidare も順に探す。

#include <filesystem>
#include <string>

namespace shogi {

enum class AssetKind {
    EvalFile,
    EvalWeights,
    Book,
};

// 実行ファイルの実体があるディレクトリ（プロセス内で 1 回だけ解決してキャッシュする）。
// 取得できない環境では空のパスを返す。
const std::filesystem::path& executable_directory();

// 資産種別に応じた相対・絶対パスの統一解決。
// 相対パスの探索順: 作業ディレクトリ -> 実行ファイル横 -> macOS Resources/Shidare。
std::filesystem::path resolve_engine_asset(AssetKind kind, const std::string& raw);

// 実行ファイル横（または macOS バンドル内 Resources/Shidare）の eval/shidare.nnue の相対オプション値。
// なければ空文字列。
std::string default_bundled_eval_option_value();

// 実行ファイル横（または macOS バンドル内 Resources/Shidare）の eval/shidare.nnue。なければ空のパス。
std::filesystem::path default_bundled_eval_path();

// EvalFile の値を解決する（resolve_engine_asset(AssetKind::EvalFile, raw) のラッパー）。
std::filesystem::path resolve_eval_file_path(const std::string& raw);

// BookDir と BookFile から定跡ファイルのパスを作る。相対の BookDir は実行ファイル横を基準にする。
std::filesystem::path resolve_book_path(const std::string& book_dir, const std::string& book_file);

}  // namespace shogi

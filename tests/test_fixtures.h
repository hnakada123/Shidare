#pragma once

// 複数のテストファイルで使う局面の変換、一時ファイル、乱数の NNUE パラメータ。

#include <cstdint>
#include <filesystem>
#include <string>

#include "nnue.h"
#include "position.h"

namespace test_fixtures {

// 盤を 180 度回して先後を入れ替えた局面。評価関数はどちらの手番からも同じ値を返すはず。
shogi::Position rotate(const shogi::Position& position);

// 一時ディレクトリ内の、他のテスト・他のプロセスと重ならないファイル。破棄時に消す。
class TempPath {
public:
    explicit TempPath(const std::string& suffix);
    ~TempPath();
    TempPath(const TempPath&) = delete;
    TempPath& operator=(const TempPath&) = delete;

    const std::filesystem::path& path() const { return path_; }
    std::string string() const { return path_.string(); }

private:
    std::filesystem::path path_;
};

// seed で決まる乱数の NNUE v3/v4 パラメータ。値は create_v3 が受け付ける範囲に収める。
shogi::NnueV3Parameters random_v3_parameters(
    int l1_half, int l2 = shogi::kNnueV3L2,
    shogi::NnueV3Activation activation = shogi::NnueV3Activation::PairwiseCReLU,
    std::uint32_t seed = 0x51a7e123U);

}  // namespace test_fixtures

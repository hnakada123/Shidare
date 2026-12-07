#pragma once

// 探索ワーカーが使う静的評価。NNUE の差分更新と手作り評価のキャッシュを持ち、
// 探索側には「局面を進める・評価する」操作だけを見せる。

#include <cstddef>
#include <cstdint>
#include <vector>

#include "evaluation.h"
#include "nnue.h"
#include "search_params.h"

namespace shogi {

class SearchEvaluator {
public:
    // 探索開始時に評価関数の設定を写す。作業領域は必要な方だけ確保し、以後の探索でも再利用する。
    void configure(const Evaluator& evaluator);

    const Evaluator& evaluator() const { return evaluator_; }
    bool uses_nnue() const { return nnue_.active(); }
    bool is_nnue_v3() const { return nnue_.is_v3(); }
    bool has_rg_head() const { return nnue_.has_rg_head(); }
    const SearchParams& params() const { return uses_nnue() ? kNnueSearchParams : kHceSearchParams; }

    // 差分更新を使わない局面単独の評価（手番側から見た値）。確定スコアの値域には入れない。
    int evaluate_position(const Position& position) const;
    // 探索木の ply にある局面の評価。push_move などで ply まで進めてあること。
    int evaluate(const Position& position, int ply, int* out_rg_beta = nullptr);
    // 手番視点を入れ替えた反対手番の評価（NNUE v3 アキュムレータ再利用）。
    int evaluate_flipped(const Position& position, int ply);

    void refresh(const Position& position, int ply);
    void enter_root_child(const Position& root, const Position& child, const Move& move, int captured);
    void push_move(const Position& child, const Move& move, int captured, int ply);
    void push_null(int ply);

private:
    struct CacheEntry {
        std::uint64_t key = 0;
        std::int32_t score = 0;
        std::uint32_t generation = 0;
    };
    static constexpr std::size_t kCacheSize = 16384;

    Evaluator evaluator_;
    NnueStack nnue_;
    // 手作り評価の結果。評価関数が変わったら世代を進めて無効にする。
    std::vector<CacheEntry> cache_;
    std::uint64_t cache_evaluator_id_ = 0;
    std::uint32_t cache_generation_ = 0;
};

}  // namespace shogi

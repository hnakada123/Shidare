#pragma once

// 詰将棋の解答: 反復深化の探索（TsumeSearch）と証明数探索（TsumeDfpnSearch）を同時に動かし、
// 先に出た結論（詰みまでの手順か、不詰）を返す。USI の go mate が使う。

#include "position.h"

#include <atomic>
#include <vector>

namespace shogi {

class TsumeParallelDfpnSearch;

struct TsumeSolution {
    enum class Status {
        Mate,       // 詰む。line が詰みまでの手順
        NoMate,     // 何手かけても詰まない
        Unknown,    // 時間内に、または探索の上限までに分からなかった
        Cancelled,  // 止められた
    };

    Status status = Status::Unknown;
    // Mate: 詰みまでの手順（攻方は最短で詰ませる手、玉方は最長抵抗の応手）
    std::vector<Move> line;
    // Mate・NoMate: 証明数探索の結論（false なら反復深化の探索の結論）
    bool by_proof_number = false;
    // Unknown: 時間を残して、どちらの探索も上限（反復深化の探索は TsumeSearch::kMaxPlies 手、
    // 証明数探索は表の大きさと TsumeDfpnSearch::kMaxPlies 手）で打ち切った。続けても結論は出ない
    bool exhausted = false;
};

// 証明数探索が詰みの手順を先に出しても、反復深化の探索の結論を、開始からこの時間（ミリ秒）までは待つ。
// 同じ手数の詰みが複数あるとき、どちらの探索が先に終わったかで手順が変わらないようにする
// （短い問題は反復深化の探索がこの時間内に解くので、いつも同じ手順になる）。
inline constexpr int kTsumeSolverGraceMs = 500;

// solve_tsume が証明数探索（df-pn）へ割り当てるスレッド数。
// threads == 1 では単スレッド、threads >= 2 では並列 df-pn（最大 8 スレッド）を使う。
int tsume_dfpn_thread_count(int threads);

// position の手番の側を攻方として、王手の連続による詰みを調べる。
// time_limit_ms == 0 は時間無制限（stop による中断は可能）。
// threads は使うスレッド数の目安。証明数探索が tsume_dfpn_thread_count(threads) 本、
// 反復深化の探索が残り（少なくとも 1 本）を使う。
// grace_ms は上の待ち時間（テストでは、処理の遅い環境でも結果が変わらないように長くする）。
// use_learned_order は証明数探索で学習済みの王手順序を使う。
// dfpn_pool を渡すと常駐ワーカープールと ProofTable バッファを再利用する。
TsumeSolution solve_tsume(const Position& position, int time_limit_ms, const std::atomic_bool& stop,
                          int threads = 1, int grace_ms = kTsumeSolverGraceMs,
                          bool use_learned_order = false,
                          TsumeParallelDfpnSearch* dfpn_pool = nullptr);

}  // namespace shogi

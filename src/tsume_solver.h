#pragma once

// 詰将棋の解答・玉方応手判定: 反復深化の探索（TsumeSearch）と証明数探索（TsumeDfpnSearch /
// TsumeParallelDfpnSearch）を同時に動かし、先に出た結論を返す。
// USI の go mate および GUI（ShogiBoardQ など）の組み込み詰将棋探索が共有する。

#include "position.h"
#include "tsume.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace shogi {

class TsumeParallelDfpnSearch;

// 攻方手番の詰将棋解答（solve_tsume）で求める結果の詳しさ
enum class TsumeDetailLevel {
    LengthOnly,  // 最短手数のみ（手順の復元と反復深化への猶予待ちを省略）
    FirstMove,   // 最短手数と初手のみ（手順全体の復元を省略）
    FullLine,    // 最短手数と詰みまでの全手順
};

// 詰み発見後の最短手数確認レベル（KomoringHeights の PostSearchLevel 互換）
enum class TsumePostSearchLevel {
    None,       // 最初に見つかった詰み手順をそのまま返す（最短化を省略）
    MinLength,  // 最短手数であることを確認してから返す（標準）
};

// 詰み未確定時の途中評価値算出方式（KomoringHeights の ScoreCalculation 互換）
enum class TsumeScoreCalculation {
    None,     // 詰み未確定時は score cp を出力しない
    Dn,       // 反証数 dn をそのままスコア化（最大 30000、玉方ルートは符号反転）
    MinusPn,  // -pn をスコア化（最小 -30000、玉方ルートは符号反転）
    Ponanza,  // 600 * ln(dn / pn) による対数スコア（[-30000, +30000]、玉方ルートは符号反転）
};

// 1 つの詰み解（MultiPV の各候補解）
struct TsumeAlternative {
    int plies = 0;
    Move best_move{};
    std::vector<Move> line;
};

// 詰み探索中の途中経過・確定解の通知（USI info 出力用）
struct TsumeProgressInfo {
    int depth = 0;
    int seldepth = 0;
    int multipv = 1;
    bool show_multipv = false;
    bool has_mate = false;
    int mate_plies = 0;
    bool upperbound = false;
    bool has_score_cp = false;
    int score_cp = 0;
    std::uint64_t nodes = 0;
    std::int64_t elapsed_ms = 0;
    int hashfull_permille = 0;
    Move currmove{};
    std::vector<Move> pv;
};

// solve_tsume_ex() の拡張設定
struct TsumeSolveOptions {
    TsumePostSearchLevel post_search_level = TsumePostSearchLevel::MinLength;
    TsumeScoreCalculation score_calculation = TsumeScoreCalculation::Ponanza;
    bool root_is_and_if_checked = false;
    std::uint64_t node_limit = 0;
    // df-pn 表の総メモリ上限（MB。0 は既定の TableLimits を使う。dfpn_pool 指定時はプール側の設定を使う）
    std::size_t hash_mb = 0;
    int multi_pv = 1;
    int grace_ms = 500;
    bool use_learned_order = false;
    TsumeDetailLevel detail_level = TsumeDetailLevel::FullLine;
    // 途中経過の定期出力間隔（ms、KomoringHeights の PvInterval 互換。0 で定期出力を無効化）
    int progress_interval_ms = 1000;
    std::function<void(const TsumeProgressInfo&)> progress_cb;
};

struct TsumeSolution {
    enum class Status {
        Mate,       // 詰む。plies が手数（MinLength 時は最短手数）、best_move が初手、FullLine 時は line が詰みまでの手順
        NoMate,     // 何手かけても詰まない
        Unknown,    // 時間内に、または探索の上限までに分からなかった
        Cancelled,  // 止められた
    };

    Status status = Status::Unknown;
    // Mate: 詰み手数（MinLength 時は最短手数）
    int plies = 0;
    // Mate: 攻方（AND ノード時は玉方）の初手（plies == 0 や無効時は !is_valid()）
    Move best_move{};
    // Mate（FullLine 時）: 詰みまでの手順（攻方は詰ませる手、玉方は最長抵抗の応手）
    std::vector<Move> line;
    // Mate: MultiPV 探索で見つかった全解（手数昇順。第 1 要素が主解）
    std::vector<TsumeAlternative> alternatives;
    // 探索した合計ノード数
    std::uint64_t nodes = 0;
    // Mate・NoMate: 証明数探索の結論（false なら反復深化の探索の結論）
    bool by_proof_number = false;
    // Unknown: 時間を残して、どちらの探索も上限（反復深化の探索は TsumeSearch::kMaxPlies 手、
    // 証明数探索は表の大きさと TsumeDfpnSearch::kMaxPlies 手）で打ち切った。続けても結論は出ない
    bool exhausted = false;
};

// プロセス全体で共有する詰将棋探索の追加スレッド予算（RAII 取得・自動返却）。
// 反復深化探索と並列 df-pn 探索が同じ予算カウンタを共有し、同時探索時の CPU 過負荷を防ぐ。
class TsumeThreadBudget {
public:
    class Grant {
    public:
        Grant() = default;
        explicit Grant(int extra) noexcept : extra_(extra) {}
        ~Grant() { release(); }

        Grant(const Grant&) = delete;
        Grant& operator=(const Grant&) = delete;

        Grant(Grant&& other) noexcept : extra_(other.extra_) { other.extra_ = 0; }
        Grant& operator=(Grant&& other) noexcept {
            if (this != &other) {
                release();
                extra_ = other.extra_;
                other.extra_ = 0;
            }
            return *this;
        }

        int total_threads() const noexcept { return 1 + extra_; }
        void release() noexcept;

    private:
        int extra_ = 0;
    };

    // 追加スレッド予算の上限（呼び出し元スレッド 1 本を除く）
    static int max_extra_threads() noexcept;

    // 最大 maximum 本（呼び出し元含む）までのスレッド予算を非ブロックで取得する
    static Grant acquire(int maximum = 4) noexcept;

    explicit TsumeThreadBudget(int maximum = 4) noexcept : grant_(acquire(maximum)) {}
    ~TsumeThreadBudget() = default;
    TsumeThreadBudget(const TsumeThreadBudget&) = delete;
    TsumeThreadBudget& operator=(const TsumeThreadBudget&) = delete;

    int threads() const noexcept { return grant_.total_threads(); }

private:
    Grant grant_;
};

// 証明数探索が詰みの手順を先に出しても、反復深化の探索の結論を、開始からこの時間（ミリ秒）までは待つ。
// 同じ手数の詰みが複数あるとき、どちらの探索が先に終わったかで手順が変わらないようにする
// （短い問題は反復深化の探索がこの時間内に解くので、いつも同じ手順になる）。
inline constexpr int kTsumeSolverGraceMs = 500;

// 証明数探索（df-pn）が扱う最大手数（TsumeDfpnSearch::kMaxPlies と一致）。
inline constexpr int kTsumeDfpnMaxPlies = 4096;

// 呼び出し側が内部 df-pn ヘッダに依存せず常駐プールを所有するための不透明デリータ。
struct TsumeDfpnPoolDeleter {
    void operator()(TsumeParallelDfpnSearch* pool) const noexcept;
};
using TsumeDfpnPoolPtr = std::unique_ptr<TsumeParallelDfpnSearch, TsumeDfpnPoolDeleter>;

// 指定スレッド数と総メモリ上限（MB）で常駐並列 df-pn プールを生成する。
TsumeDfpnPoolPtr create_tsume_dfpn_pool(int threads, std::size_t memory_mb);

// 常駐並列 df-pn プールに割り当てられたワーカー数を返す。
int tsume_dfpn_pool_threads(const TsumeParallelDfpnSearch& pool) noexcept;

// solve_tsume が証明数探索（df-pn）へ割り当てるスレッド数。
// threads == 1 では単スレッド、threads >= 2 では並列 df-pn（最大 64 スレッド）を使う。
int tsume_dfpn_thread_count(int threads);

// 組み込み用途（GUI など）向けのプロセス共有常駐並列 df-pn プールを取得する。
std::shared_ptr<TsumeParallelDfpnSearch> shared_tsume_dfpn_pool();

// 共有並列 df-pn プールを解放し、進行中の探索へ中断を要求する（アプリ終了時クリーンアップ用）。
void abort_shared_tsume_dfpn_pool();

// position の手番の側を攻方として、王手の連続による詰みを調べる。
// time_limit_ms == 0 は時間無制限（stop による中断は可能）。
// threads > 0 のときは証明数探索が tsume_dfpn_thread_count(threads) 本、反復深化が残りの本数を使う。
// threads <= 0 のときは TsumeThreadBudget でプロセス全体のスレッド予算を自動調整する。
// grace_ms は上の待ち時間（テストでは、処理の遅い環境でも結果が変わらないように長くする）。
// use_learned_order は証明数探索で学習済みの王手順序を使う。
// dfpn_pool を渡すと常駐ワーカープールと ProofTable バッファを再利用する。
TsumeSolution solve_tsume(const Position& position, int time_limit_ms, const std::atomic_bool& stop,
                          int threads = 1, int grace_ms = kTsumeSolverGraceMs,
                          bool use_learned_order = false,
                          TsumeParallelDfpnSearch* dfpn_pool = nullptr,
                          TsumeDetailLevel detail_level = TsumeDetailLevel::FullLine);

// PostSearchLevel / RootIsAndNodeIfChecked / NodesLimit / MultiPV / 途中経過通知に対応した詰将棋解答。
TsumeSolution solve_tsume_ex(const Position& position, int time_limit_ms, const std::atomic_bool& stop,
                             int threads, const TsumeSolveOptions& options,
                             TsumeParallelDfpnSearch* dfpn_pool = nullptr);

// 攻方の手後の局面から remaining_plies 手以内の詰み・不詰・手数超過と玉方の最長抵抗応手を調べる。
// 反復深化の探索と証明数探索を同時に動かし、短い問題は反復深化、長手数・不詰は証明数探索が担う。
// threads <= 0 のときは TsumeThreadBudget でプロセス全体のスレッド予算を自動調整する。
TsumeResult solve_tsume_defense(const Position& position, Color attacker, int remaining_plies,
                                int time_limit_ms, const std::atomic_bool& stop, int threads = 0,
                                int grace_ms = kTsumeSolverGraceMs, bool use_learned_order = false,
                                TsumeParallelDfpnSearch* dfpn_pool = nullptr);

}  // namespace shogi

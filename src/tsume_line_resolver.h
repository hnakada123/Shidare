#pragma once

// 証明された詰みから最短手数（攻方最短・玉方最長）と手順を非破壊に復元するリゾルバ。
// すべてのサブ探索は SolveQuery 経由で apply_root_exclusions を明示し、内層への誤伝播を防止する。

#include "tsume_dfpn_core.h"

#include <vector>

namespace shogi::tsume_internal {

enum class Settled : std::uint8_t {
    Exact,
    Unverified,
    Cancelled,
};

struct ResolvedMate {
    bool cancelled = false;
    bool exact = false;
    int plies = 0;
    CompactMove move{};
    std::vector<Move> line;
};

class ShortestLineResolver {
public:
    explicit ShortestLineResolver(DfpnCore& core) noexcept : core_(core) {}

    Settled settle(const Position& root_pos, int& plies, CompactMove& move,
                   Clock::time_point deadline, int known_no_mate_plies);

    void follow_line(const Position& root_pos, ResolvedMate& out, Clock::time_point deadline);

    // PostSearchLevel::None 用: 最短確認（settle）を行わず、証明済みの合法詰み手順を復元する
    void follow_unsettled_line(const Position& root_pos, ResolvedMate& out, Clock::time_point deadline);

private:
    bool shorten_proven_line(const Position& root_pos, int& plies, CompactMove& move,
                             Clock::time_point deadline, int known_no_mate_plies,
                             bool& cancelled);
    Settled settle_attack(const Position& pos, int& plies, CompactMove& move,
                          Clock::time_point deadline, int known_no_mate_plies);
    Settled settle_defense(const Position& pos, int& plies, CompactMove& move,
                           Clock::time_point deadline);
    bool find_mating_move(const Position& pos, int plies, CompactMove& move,
                          bool apply_root_exclusions) const;
    Settled ensure_mating_move(const Position& pos, int plies, CompactMove& move,
                               Clock::time_point deadline, bool apply_root_exclusions);

    DfpnCore& core_;
};

}  // namespace shogi::tsume_internal

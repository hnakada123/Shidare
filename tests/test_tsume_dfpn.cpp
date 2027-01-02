// 証明数探索 TsumeDfpnSearch の契約（詰み・手数内に詰まない・不詰の区別、最短の手数と手順、stop、
// 表が一杯になったときの動き）と、反復深化の探索と組み合わせた解答 solve_tsume を検証する。

#include "movegen.h"
#include "position.h"
#include "test_support.h"
#include "tsume.h"
#include "tsume_dfpn.h"
#include "tsume_dominance.h"
#include "tsume_parallel_dfpn.h"
#include "tsume_solver.h"

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace shogi;

namespace {

using Dfpn = TsumeDfpnSearch;
using Status = TsumeDfpnSearch::Status;

// 探索が終わるはずの局面に使う制限時間（負荷のかかった環境でも足りる長さ。普通は 1 秒もかからない）
constexpr int kAmpleMs = 60000;

struct Problem {
    const char* sfen;
    const char* solution;  // 詰みまでの手順（最短の手数）
};

// 5 手詰（test_tsume.cpp と同じ問題）
constexpr Problem kShortProblems[] = {
    {"9/9/6R1+R/5k3/9/7+S1/9/9/9 b 2b4g3s4n4l18p 1", "3c5c+ 4d4e 1c4c P*4d 4c4d"},
    {"9/9/9/R8/9/9/1k2+S4/9/3+N5 b RG2b3g3s3n4l18p 1", "G*9g 8g8h R*8g 8h9i 9g9h"},
    {"9/9/9/9/9/9/7+S1/5G2k/9 b RSr2b3g2s4n4l18p 1", "R*1g 1h2i S*3h 2i3i 4h4i"},
    {"5k3/9/9/3+P1B1N1/9/9/9/9/9 b RSrb4g3s3n4l17p 1", "S*3b 4a4b R*4a 4b5b 4d5c+"},
    {"1l7/k8/9/G8/3+R5/9/9/9/9 b R2b3g4s4n3l18p 1", "R*9c 9b8b 6e6b P*7b 9d8c"},
};

// 31 手詰。反復深化の探索は、どれも数秒では解けない。
// 初手 2f3e 以外の王手は、どれも詰まない
constexpr Problem kMate31 = {
    "6+L2/7g1/5G3/3G2kN+b/4L2P+P/6+N+P1/7L1/9/9 b S2rbg3s2nl15p 1",
    "2f3e 3d2c S*3d 2c1c 1e1d 1c1d B*2c 2b2c 3d2c 1d2c 3e3d 2c1d G*1c 1d1c 2d1b+ 1c1b 3d2c 1b2c 2e2d 2c3d "
    "4c3c 3d4d 6d5d 4d3c 2d2c+ 3c4b 5d5c 4b3a 2c2b 3a4a 5c5b"};
// 玉方の合駒が多い。合駒を取った後の詰みの結論を、ほかの種類の合駒にも使わないと、約 1300 万局面かかる
constexpr Problem kMate31Interposing = {
    "9/8S/4+P4/4P4/9/6P2/7gk/R4+B3/2+B1L2L1 b r3g3s4n2l15p 1",
    "7i3e 1g1h 4h3i 1h1i 9h1h 1i1h 3e1g 2g1g 3i1g 1h1g G*2h 1g2f 2h2g 2f2e 2g2f 2e2d 2f2e 2d3c 1b2c+ 3c2c "
    "2e2d 2c3b 2d2c 3b4a 5c4b 4a4b 5d5c+ 4b4a 5c5b 4a3a 2c2b"};
// 最短の手数を確かめるのに数秒かかる（誤った初手が、30 手近く王手が続いて詰まない）
constexpr const char* kMate31Hard = "8k/6+P2/8p/5P1+Pr/9/7g1/6N2/5L+BL+R/9 b Nb3g4s2n2l14p 1";

// 33・41・51・59 手詰（最終手より前の攻方の手は 1 つだけ）
constexpr Problem kLongProblems[] = {
    {"6+N1B/4L1L2/5GSk1/3GnS1N1/4L2P1/6G2/9/7L1/9 b 2rbg2sn17p 1",
     "1a2b+ 2c1d 2b1c 1d1c 2d1b+ 1c1b 3c2b+ 1b2b 4d3c+ 2b1a 3a2a 1a2a 3b3a+ 2a1b 3c2c 1b2c 2e2d 2c3d 4c4d 3d4d "
     "6d5d 4d3d N*4f 3d3c 2d2c+ 3c4b 5d5c 4b3a 2c2b 3a4a 5b5a+ 4a5a 5c5b"},
    {"6+N1B/1G2L1L2/5GSkS/4nS1N1/4L2P1/5SG2/9/7L1/9 b 2rbgn17p 1",
     "1c1b 2c1d 1b2c 1d2c 1a2b+ 2c1d 2b1c 1d1c 2d1b+ 1c1b 3c2b+ 1b2b 4d3c+ 2b1a 3a2a 1a2a 3b3a+ 2a1b 3c2c 1b2c "
     "2e2d 2c3d 4f4e 3d4c 4e5d 4c4b 3a3b 4b3b 2d2c+ 3b4a N*3c 4a3a 2c2b 3a4b 5d5c+ 4b3c 2b2c 3c4d 5c5d 4d3d 2c2d"},
    {"6+L1B/5SL1+n/5GS1S/3+Pp2Nk/2L2+B1P1/4G1G2/5R2+s/7Lg/9 b r2n15p 1",
     "4g1g 1h1g S*2c 1b2c 4e2c 1d2c 1c1b 2c1d 1b2c 1d2c 1a2b+ 2c1d 2b1c 1d1c 2d1b+ 1c1b 3c2b+ 1b2b 4b3c+ 2b1a "
     "3a2a 1a2a 3b3a+ 2a1b 3c2c 1b2c 2e2d 2c3d 5f4e 3d4c 4e5d 4c4b 3a3b 4b3b 2d2c+ 3b3a 2c2b 3a4a P*4b 4a5b "
     "6d6c 5b4b 6c5c 4b5a N*6c 5a4a 2b3b 4a3b 5d4c 3b4a 4c4b"},
    {"6G+RB/5SL1n/2L2GS1S/3+P1p1N1/7P1/4+N1S1+P/4B1rLg/8k/6G2 b nl14p 1",
     "1f1g 1h1g 5g3e 1g1f G*1g 1f1e 3e2f 1e1d 2a2c 1d2c 1c1b 2c1d 1b2c 1d2c 1a2b+ 2c1d 2b1c 1d1c 2d1b+ 1c1b "
     "3c2b+ 1b2b 2f4d 2b1b 4d2b+ 1b2b 4b3c+ 2b1a 3a2a 1a2a 3b3a+ 2a1b 3c2c 1b2c 2e2d 2c3d 5f4e 3d4c 4e5d 4c4b "
     "3a3b 4b3b 2d2c+ 3b3a 2c2b 3a4a P*4b 4a5b 6d6c 5b4b 6c5c 4b5a N*6c 5a4a 2b3b 4a3b 5d4c 3b4a 5c4b"},
};

// 実戦の局面（駒が多く、王手も応手も多い）の 11 手詰
constexpr const char* kRealGameMate11 =
    "l2K3+R1/6g1p/4G2p1/pN1+B4L/2P2+r1L1/1p2p4/PP2P1+pk1/8L/7S1 b B2G2S3N4Ps4p 175";

// 王手は続けられるが、同じ局面に戻るだけで詰まない。反復深化の探索は「詰まない」と言い切れない
constexpr const char* kPerpetualCheck = "4k4/9/9/9/9/9/9/9/4R4 b - 1";
// 1b に歩を打てば玉は動けないが、打ち歩詰めは指せない（詰まない）。香なら L*1b で詰み
constexpr const char* kPawnDrop = "7nk/7p1/7G1/9/9/9/9/9/9 b P 1";
constexpr const char* kLanceDrop = "7nk/7p1/7G1/9/9/9/9/9/9 b L 1";
// 3 手詰（9a7c、9e9f、7c9e）
constexpr const char* kMate3 = "+B8/9/2r6/9/k8/2+B6/9/9/9 b r4g4s4n4l18p 1";

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> tokens;
    std::string token;
    for (const char ch : text) {
        if (ch == ' ') {
            if (!token.empty()) tokens.push_back(token);
            token.clear();
        } else {
            token += ch;
        }
    }
    if (!token.empty()) tokens.push_back(token);
    return tokens;
}

// TsumeParallelDfpnSearch は約 0.5MB あり、スタックに置くと Windows の既定スタック（1MB）を溢れることがある。
// エンジン本体と同じくヒープに確保する。
template <typename... Args>
std::unique_ptr<TsumeParallelDfpnSearch> make_parallel(Args&&... args) {
    return std::make_unique<TsumeParallelDfpnSearch>(std::forward<Args>(args)...);
}

Position load(const std::string& sfen, const std::string& moves = "") {
    Position position;
    CHECK_MSG(position.set_sfen(sfen, true), sfen);
    for (const std::string& move : split(moves)) {
        CHECK_MSG(position.apply_usi_move(move), sfen + " " + move);
    }
    return position;
}

std::string usi(const Position& position, const Move& move) {
    return move.is_valid() ? position.move_to_usi(move) : "none";
}

std::string usi_line(Position position, const std::vector<Move>& line) {
    std::string text;
    for (const Move& move : line) {
        if (!text.empty()) text += ' ';
        text += position.move_to_usi(move);
        position.do_move(move);
    }
    return text;
}

// line が、position から合法手だけで進み、attacker の手がどれも王手で、最後に詰んでいるか
bool valid_mate_line(Position position, Color attacker, const std::vector<Move>& line) {
    for (const Move& move : line) {
        if (!move.is_valid()) return false;
        const bool attack = position.side_to_move() == attacker;
        if (!position.apply_usi_move(position.move_to_usi(move))) return false;
        if (attack && !position.is_in_check(position.side_to_move())) return false;
    }
    return position.side_to_move() != attacker && position.is_in_check(position.side_to_move()) &&
           !position.has_legal_move();
}

Dfpn::Result prove(const Position& position, Color attacker, int max_plies = Dfpn::kNoPlyLimit,
                   int millis = kAmpleMs) {
    std::atomic_bool stop{false};
    Dfpn search;
    return search.solve(position, attacker, max_plies, millis, stop);
}

Dfpn::Result prove_line(const Position& position, Color attacker, int max_plies = Dfpn::kNoPlyLimit,
                        int millis = kAmpleMs) {
    std::atomic_bool stop{false};
    Dfpn search;
    return search.solve_line(position, attacker, max_plies, millis, stop);
}

// 開始局面: 最短の手数と初手を確かめ、詰みまでの手順を返す。
// unique_first_move: 最短の詰みの初手が 1 つだけの問題（初手も手順と一致する）
void check_solves(const Problem& problem, bool unique_first_move) {
    const Position root = load(problem.sfen);
    const auto solution = split(problem.solution);
    const int plies = static_cast<int>(solution.size());
    const Dfpn::Result result = prove_line(root, root.side_to_move());
    CHECK_MSG(result.status == Status::Mate && result.exact, problem.sfen);
    CHECK_MSG(result.plies == plies, problem.sfen + std::string(" plies ") + std::to_string(result.plies));
    if (unique_first_move) {
        CHECK_MSG(usi(root, result.move) == solution[0], problem.sfen + std::string(" ") + usi(root, result.move));
    }
    CHECK_MSG(static_cast<int>(result.line.size()) == plies, problem.sfen);
    if (!result.line.empty()) {
        CHECK_MSG(usi(root, result.line.front()) == usi(root, result.move), problem.sfen);
    }
    CHECK_MSG(valid_mate_line(root, root.side_to_move(), result.line),
              problem.sfen + std::string(" ") + usi_line(root, result.line));
}

TEST_CASE(dfpn_learned_order_preserves_mate_proofs) {
    const std::atomic_bool stop{false};
    const auto root = load(kLongProblems[2].sfen);
    const auto expected = split(kLongProblems[2].solution);
    const auto perpetual = load(kPerpetualCheck);
    Dfpn solver;
    for (bool enabled : {true, false}) {
        solver.set_use_learned_order(enabled);
        const auto mate = solver.solve_line(root, root.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK(mate.status == Status::Mate && mate.exact);
        CHECK_EQ(mate.plies, static_cast<int>(expected.size()));
        CHECK_EQ(usi(root, mate.move), expected.front());
        CHECK(valid_mate_line(root, root.side_to_move(), mate.line));
        const auto disproof = solver.solve(perpetual, perpetual.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(disproof.status, Status::NoMate);
    }
}

TEST_CASE(dfpn_rules) {
    struct Case {
        const char* name;
        const char* sfen;
        int max_plies;
        Status status;
        int plies;
        const char* move;
    };
    const int unlimited = Dfpn::kNoPlyLimit;
    const Case cases[] = {
        {"perpetual check", kPerpetualCheck, unlimited, Status::NoMate, 0, "none"},
        {"perpetual check within 9", kPerpetualCheck, 9, Status::NoMate, 0, "none"},
        {"pawn drop mate", kPawnDrop, unlimited, Status::NoMate, 0, "none"},
        {"lance drop mate", kLanceDrop, unlimited, Status::Mate, 1, "L*1b"},
        {"lance drop mate within 1", kLanceDrop, 1, Status::Mate, 1, "L*1b"},
        // 手数が残っていなければ、1 手詰でも詰ませられない
        {"lance drop mate within 0", kLanceDrop, 0, Status::TooLong, 0, "none"},
        // 攻方の最後の王手は、王手の後に詰んでいるかどうかだけで決まる。手数が 1 手余っていても同じ
        {"lance drop mate within 2", kLanceDrop, 2, Status::Mate, 1, "L*1b"},
        {"three plies within 1", kMate3, 1, Status::TooLong, 0, "none"},
        {"three plies within 2", kMate3, 2, Status::TooLong, 0, "none"},
        {"three plies within 3", kMate3, 3, Status::Mate, 3, "9a7c"},
        {"three plies within 4", kMate3, 4, Status::Mate, 3, "9a7c"},
        // 王手をかけられる駒が無い
        {"no check", "4k4/9/9/9/9/9/9/9/G8 b - 1", unlimited, Status::NoMate, 0, "none"},
        // 後手が攻方
        {"white attacker", "9/9/9/9/9/9/1g7/2g6/K8 w r 1", unlimited, Status::Mate, 1, ""},
    };
    for (const Case& entry : cases) {
        const Position position = load(entry.sfen);
        const Dfpn::Result result = prove(position, position.side_to_move(), entry.max_plies);
        CHECK_MSG(result.status == entry.status, entry.name);
        CHECK_MSG(result.plies == entry.plies, entry.name);
        // 攻方手番の局面: 詰みなら詰ませる手を返す。詰まないときに返す手（玉方の応手）は無い
        CHECK_MSG(result.exact == (entry.status == Status::Mate), entry.name);
        if (entry.move[0] != '\0') {
            CHECK_MSG(usi(position, result.move) == entry.move, entry.name + std::string(" ") + usi(position, result.move));
        } else {
            CHECK_MSG(result.move.is_valid(), entry.name);
        }
    }
}

// 玉方手番で手数が残っていないとき: 詰んでいれば詰み、応手があれば手数内に詰まない
TEST_CASE(dfpn_no_plies_left) {
    const Position mated = load(kLanceDrop, "L*1b");
    Dfpn::Result result = prove(mated, Color::Black, 0);
    CHECK_EQ(result.status, Status::Mate);
    CHECK_EQ(result.plies, 0);
    CHECK(result.exact);
    CHECK(!result.move.is_valid());

    const Position escaping = load(kLanceDrop, "2c1b");  // 金で王手。玉で取れる
    result = prove(escaping, Color::Black, 0);
    CHECK_EQ(result.status, Status::TooLong);
    Position next = escaping;
    CHECK(result.move.is_valid() && next.apply_usi_move(escaping.move_to_usi(result.move)));
}

// 反復深化の探索が解ける問題では、手数が同じになる。正解手順の上の局面も、残りの手数ちょうどで詰む
TEST_CASE(dfpn_agrees_with_iterative_search) {
    std::atomic_bool stop{false};
    for (const Problem& problem : kShortProblems) {
        // 5 手で詰む初手が複数ある問題もある（2 問目は G*9g のほかに R*8h）
        check_solves(problem, false);
        const Position root = load(problem.sfen);
        CHECK_MSG(prove(root, Color::Black, 3).status == Status::TooLong, problem.sfen);

        const auto solution = split(problem.solution);
        Position position = root;
        for (std::size_t played = 0; played < solution.size(); ++played) {
            CHECK(position.apply_usi_move(solution[played]));
            const int remaining = static_cast<int>(solution.size() - played) - 1;
            const std::string where = problem.sfen + std::string(" after ") + std::to_string(played + 1);
            const Dfpn::Result result = prove_line(position, Color::Black, remaining);
            CHECK_MSG(result.status == Status::Mate && result.exact && result.plies == remaining, where);
            CHECK_MSG(static_cast<int>(result.line.size()) == remaining, where);
            if (remaining > 0) CHECK_MSG(valid_mate_line(position, Color::Black, result.line), where);
            TsumeSearch iterative;
            const TsumeResult expected = iterative.solve(position, Color::Black, remaining, kAmpleMs, stop);
            CHECK_MSG(expected.status == TsumeStatus::Mate && expected.plies == result.plies, where);
        }
    }

    // 手順を外れた手: 長い詰み（S*4b は 7 手詰）と、逃れ（R*1i には 1h1i）
    const Position longer = load(kShortProblems[3].sfen, "S*4b");
    CHECK_EQ(prove(longer, Color::Black, 4).status, Status::TooLong);
    Dfpn::Result result = prove(longer, Color::Black, 6);
    CHECK(result.status == Status::Mate && result.exact);
    CHECK_EQ(result.plies, 6);

    const Position escape = load(kShortProblems[2].sfen, "R*1i");
    result = prove(escape, Color::Black);
    CHECK_EQ(result.status, Status::NoMate);
    // 詰みを防ぐ応手を返す。その後は、攻方に詰みが無い
    Position next = escape;
    CHECK(result.move.is_valid() && next.apply_usi_move(escape.move_to_usi(result.move)));
    CHECK_EQ(prove(next, Color::Black).status, Status::NoMate);
}

// 長手数の問題: 手数を限らない探索が最初に見つける詰みは最短より長いことが多いが、最短の手数と手順を返す。
// 最短より 2 手短い手数では詰まない
TEST_CASE(dfpn_long_problems) {
    check_solves(kMate31, true);
    for (const Problem& problem : kLongProblems) check_solves(problem, true);

    for (const Problem* problem : {&kMate31, &kLongProblems[0], &kLongProblems[1]}) {
        const Position root = load(problem->sfen);
        const int plies = static_cast<int>(split(problem->solution).size());
        const Dfpn::Result result = prove_line(root, Color::Black, plies - 2);
        CHECK_MSG(result.status == Status::TooLong, problem->sfen);
        CHECK_MSG(result.line.empty(), problem->sfen);
        // 手数の上限がちょうどでも、同じ結論になる
        const Dfpn::Result bounded = prove(root, Color::Black, plies);
        CHECK_MSG(bounded.status == Status::Mate && bounded.exact && bounded.plies == plies, problem->sfen);
    }
}

// 玉方手番の局面（初手の後）: 最長抵抗の応手から始まる手順を返す。誤った初手は「詰まない」と確かめ、
// 詰みを防ぐ応手を返す
TEST_CASE(dfpn_defense_positions) {
    const Position root = load(kMate31.sfen);
    const auto solution = split(kMate31.solution);
    int wrong = 0;
    for (const Move& first : root.generate_checking_moves()) {
        const std::string first_usi = root.move_to_usi(first);
        Position after = root;
        after.do_move(first);
        if (first_usi == solution[0]) {
            const Dfpn::Result result = prove_line(after, Color::Black, 30);
            CHECK(result.status == Status::Mate && result.exact);
            CHECK_EQ(result.plies, 30);
            CHECK_EQ(usi(after, result.move), solution[1]);
            CHECK_EQ(result.line.size(), std::size_t{30});
            CHECK(valid_mate_line(after, Color::Black, result.line));
            continue;
        }
        ++wrong;
        const Dfpn::Result result = prove(after, Color::Black);
        CHECK_MSG(result.status == Status::NoMate, first_usi);
        Position next = after;
        CHECK_MSG(result.move.is_valid() && next.apply_usi_move(after.move_to_usi(result.move)), first_usi);
        CHECK_MSG(prove(next, Color::Black).status == Status::NoMate, first_usi);
    }
    CHECK(wrong >= 5);
}

// 調べる局面の数は時間に関係なく決まるので、探索の工夫が効いていることを局面の数で確かめる
TEST_CASE(dfpn_node_counts_stay_small) {
    // 証明駒: 合駒を取った後の詰みの結論を、ほかの種類の合駒にも使う（使わないと約 1300 万局面）
    const Position interposing = load(kMate31Interposing.sfen);
    Dfpn::Result result = prove_line(interposing, Color::Black);
    CHECK(result.status == Status::Mate && result.exact);
    CHECK_EQ(result.plies, 31);
    CHECK(valid_mate_line(interposing, Color::Black, result.line));
    CHECK_MSG(result.nodes < 1000000, std::to_string(result.nodes));

    // 攻方の最後の王手の後の局面を、訪ねずにその場で確かめる（1 つずつ訪ねて結論を覚えると、表が埋まって
    // 時間があっても判定できない）
    const Position real_game = load(kRealGameMate11);
    result = prove_line(real_game, Color::Black);
    CHECK(result.status == Status::Mate && result.exact);
    CHECK_EQ(result.plies, 11);
    CHECK(valid_mate_line(real_game, Color::Black, result.line));
    CHECK_MSG(result.nodes < 1000000, std::to_string(result.nodes));
}

// 局面ごとの結論（不詰）の表が一杯になっても打ち切らず、調べた局面の数の少ない結論から捨てて続ける。
// 表を最小（64 番地）にしても、結論は既定の大きさの表と同じになる
TEST_CASE(dfpn_continues_after_verdict_table_is_full) {
    struct Case {
        const char* sfen;
        int max_plies;
        Status status;
        int plies;
    };
    const Case cases[] = {
        {kLongProblems[0].sfen, Dfpn::kNoPlyLimit, Status::Mate, 33},
        {kMate31.sfen, 29, Status::TooLong, 0},
        {kPerpetualCheck, Dfpn::kNoPlyLimit, Status::NoMate, 0},
    };
    for (const Case& entry : cases) {
        std::atomic_bool stop{false};
        const Position position = load(entry.sfen);
        Dfpn ample;
        const Dfpn::Result expected = ample.solve_line(position, Color::Black, entry.max_plies, kAmpleMs, stop);
        CHECK_MSG(expected.status == entry.status, entry.sfen);
        CHECK_MSG(expected.discarded_verdicts == 0, entry.sfen);

        Dfpn::TableLimits limits;
        limits.verdict_slots = 64;
        Dfpn tight(limits);
        const Dfpn::Result result = tight.solve_line(position, Color::Black, entry.max_plies, kAmpleMs, stop);
        CHECK_MSG(result.discarded_verdicts > 0, entry.sfen);
        CHECK_MSG(result.status == entry.status, entry.sfen);
        CHECK_MSG(result.plies == entry.plies, entry.sfen);
        CHECK_MSG(result.exact == expected.exact, entry.sfen);
        if (entry.status == Status::Mate) {
            CHECK_MSG(result.exact && valid_mate_line(position, Color::Black, result.line), entry.sfen);
        }
    }
}

TEST_CASE(dfpn_stop_and_time_limit) {
    const Position hard = load(kMate31Hard);
    std::atomic_bool running{false};
    Dfpn search;
    const auto start = std::chrono::steady_clock::now();
    Dfpn::Result result = search.solve_line(hard, Color::Black, 31, 100, running);
    // 詰みを見つけても、最短の手数を確かめられなければ exact にしない（手順も返さない）
    CHECK(result.status == Status::Unknown || (result.status == Status::Mate && !result.exact));
    CHECK(result.line.empty());
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
    result = search.solve(hard, Color::Black, Dfpn::kNoPlyLimit, 50, running);
    CHECK(result.status == Status::Unknown || (result.status == Status::Mate && !result.exact));

    std::atomic_bool stop{true};
    CHECK_EQ(search.solve_line(hard, Color::Black, 31, kAmpleMs, stop).status, Status::Cancelled);
    // もう 1 つの停止の印でも止まる
    CHECK_EQ(search.solve(hard, Color::Black, 30, kAmpleMs, running, &stop).status, Status::Cancelled);

    // 別スレッドからの stop に速やかに応答する
    stop.store(false);
    std::thread stopper([&stop]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        stop.store(true);
    });
    const auto stop_start = std::chrono::steady_clock::now();
    result = search.solve(hard, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
    stopper.join();
    CHECK_EQ(result.status, Status::Cancelled);
    CHECK(std::chrono::steady_clock::now() - stop_start < std::chrono::seconds(2));

    // 中断後も同じインスタンスで正しく解ける
    const Position easy = load(kLanceDrop);
    CHECK_EQ(search.solve(easy, Color::Black, 1, kAmpleMs, running).status, Status::Mate);
    const Position root = load(kMate31.sfen);
    result = search.solve_line(root, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, running);
    CHECK(result.status == Status::Mate && result.exact && result.plies == 31);
}

// ---- 反復深化の探索と組み合わせた解答 ----

TsumeSolution solve_position(const Position& position, int millis = kAmpleMs, int threads = 1,
                             int grace_ms = kTsumeSolverGraceMs) {
    std::atomic_bool stop{false};
    return solve_tsume(position, millis, stop, threads, grace_ms);
}

// 短い問題は反復深化の探索の手順を使う（証明数探索が先に終わっても、反復深化の探索の結論を待つ）。
// 待ち時間を制限時間と同じにして、処理の遅い環境でも反復深化の探索が間に合うようにする
TEST_CASE(tsume_solver_short_problems_use_iterative_line) {
    for (const int threads : {1, 4}) {
        for (const Problem& problem : kShortProblems) {
            const Position root = load(problem.sfen);
            const TsumeSolution solution = solve_position(root, kAmpleMs, threads, kAmpleMs);
            CHECK_MSG(solution.status == TsumeSolution::Status::Mate, problem.sfen);
            CHECK_MSG(!solution.by_proof_number, problem.sfen);
            CHECK_MSG(solution.line.size() == 5, problem.sfen);
            CHECK_MSG(valid_mate_line(root, Color::Black, solution.line), problem.sfen);

            // 反復深化の探索だけで再構成した手順と同じ
            std::atomic_bool stop{false};
            TsumeSearch solver;
            Position work = root;
            std::string expected;
            TsumeResult step = solver.solve(work, Color::Black, 63, kAmpleMs, stop, threads);
            while (step.status == TsumeStatus::Mate && step.plies > 0) {
                if (!expected.empty()) expected += ' ';
                expected += work.move_to_usi(step.move);
                work.do_move(step.move);
                step = solver.solve(work, Color::Black, step.plies - 1, kAmpleMs, stop, threads);
            }
            CHECK_MSG(usi_line(root, solution.line) == expected, problem.sfen);
        }
    }
    const Position first = load(kShortProblems[0].sfen);
    CHECK_EQ(usi_line(first, solve_position(first, kAmpleMs, 1, kAmpleMs).line),
             std::string(kShortProblems[0].solution));
}

// 反復深化の探索が時間内に解けない長手数の問題と、王手が続くだけの不詰は、証明数探索の結論を使う
TEST_CASE(tsume_solver_uses_proof_number_search) {
    const Problem& longest = kLongProblems[3];
    const Position root = load(longest.sfen);
    const auto start = std::chrono::steady_clock::now();
    TsumeSolution solution = solve_position(root, 20000, 2);
    CHECK_EQ(solution.status, TsumeSolution::Status::Mate);
    CHECK(solution.by_proof_number);
    CHECK_EQ(solution.line.size(), std::size_t{59});
    CHECK(valid_mate_line(root, Color::Black, solution.line));
    const std::string first_move = split(longest.solution)[0];
    CHECK_EQ(root.move_to_usi(solution.line.front()), first_move);
    // 制限時間を待たずに答える
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(15));

    solution = solve_position(load(kPerpetualCheck));
    CHECK_EQ(solution.status, TsumeSolution::Status::NoMate);
    CHECK(solution.by_proof_number);
    CHECK(solution.line.empty());

    // どちらの探索でも分かる不詰
    solution = solve_position(load(kPawnDrop));
    CHECK_EQ(solution.status, TsumeSolution::Status::NoMate);
}

TEST_CASE(tsume_solver_stop_and_time_limit) {
    const Position hard = load(kMate31Hard);
    const auto start = std::chrono::steady_clock::now();
    TsumeSolution solution = solve_position(hard, 50, 2);
    CHECK_EQ(solution.status, TsumeSolution::Status::Unknown);
    CHECK(!solution.exhausted);  // 時間切れは、探索の上限ではない
    CHECK(solution.line.empty());

    std::atomic_bool stop{true};
    solution = solve_tsume(hard, kAmpleMs, stop, 2);
    CHECK_EQ(solution.status, TsumeSolution::Status::Cancelled);

    stop.store(false);
    std::thread stopper([&stop]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        stop.store(true);
    });
    solution = solve_tsume(hard, 0, stop, 2);
    stopper.join();
    CHECK_EQ(solution.status, TsumeSolution::Status::Cancelled);
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
}

// 反証駒優越表（store_refutation / find_refutation）の包含関係・手数上限・空表ガード・打ち歩詰め整合性
TEST_CASE(dfpn_disproof_dominance_and_uchifuzume) {
    // 1) ProofTable の反証駒優越: hand <= disproof_hand かつ remaining <= valid_up_to のみヒットする
    tsume_proof::ProofTable table;
    table.begin_search();
    tsume_proof::Hand dh;
    dh.set(0, 1);  // 歩 1
    dh.set(4, 2);  // 金 2
    const tsume_proof::Site base_site{0x123456789ABCDEFULL, dh};
    CHECK(table.find_proof(base_site, tsume_proof::kUnlimited) == nullptr);
    CHECK(table.find_refutation(base_site, tsume_proof::kUnlimited) == nullptr);
    CHECK(table.find_verdict(base_site.board) == nullptr);

    CHECK(table.store_refutation(base_site, dh, true, 7, 10));

    tsume_proof::Hand smaller = dh;
    smaller.set(4, 1);
    CHECK(table.find_refutation({base_site.board, smaller}, 7) != nullptr);
    CHECK(table.find_refutation({base_site.board, smaller}, 5) != nullptr);
    CHECK(table.find_refutation({base_site.board, smaller}, 9) == nullptr);
    CHECK(table.find_refutation({base_site.board, smaller}, tsume_proof::kUnlimited) == nullptr);

    tsume_proof::Hand larger = dh;
    larger.set(4, 3);
    CHECK(table.find_refutation({base_site.board, larger}, 5) == nullptr);

    // 無条件不詰（limited == false）で上書きされると kUnlimited でもヒットする
    CHECK(table.store_refutation(base_site, dh, false, tsume_proof::kUnlimited, 20));
    const tsume_proof::Refutation* always =
        table.find_refutation({base_site.board, smaller}, tsume_proof::kUnlimited);
    CHECK(always != nullptr);
    CHECK_EQ(always->valid_up_to, tsume_proof::kRefutedAlways);

    // 2) 打ち歩詰め局面で攻方・玉方の持駒が変わっても不詰/詰みの結論が崩れない
    std::atomic_bool stop{false};
    Dfpn search;
    const Position uchifuzume_def_hand = load("7nk/7p1/7G1/9/9/9/9/9/9 b P2s 1");
    CHECK_EQ(search.solve(uchifuzume_def_hand, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop).status,
             Status::NoMate);
    const Position mate_with_lance = load("7nk/7p1/7G1/9/9/9/9/9/9 b PL2s 1");
    const Dfpn::Result mate_res =
        search.solve_line(mate_with_lance, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
    CHECK(mate_res.status == Status::Mate && mate_res.exact);
    CHECK_EQ(mate_res.plies, 1);
    CHECK(valid_mate_line(mate_with_lance, Color::Black, mate_res.line));

    // 3) 攻方持駒を 1 枚減らした局面群（不詰・長手数化が混在）で反復深化探索と完全一致する
    constexpr const char* kReduceCandidates[] = {
        kShortProblems[0].sfen,
        kShortProblems[1].sfen,
        kShortProblems[2].sfen,
        kShortProblems[3].sfen,
        kShortProblems[4].sfen,
        "7nl/7gk/6p2/7Pp/9/9/9/9/9 b 2G 1",
        "6gnl/7k1/6p1p/7S1/9/9/9/9/9 b RG 1",
        "7kl/6p2/7G1/6B2/9/9/9/9/9 b S2P 1",
        "8k/6p2/7N1/6R2/9/9/9/9/9 b GSL 1",
        "5k3/9/4+P4/5G3/9/9/9/9/9 b RS 1",
    };
    TsumeSearch iterative;
    for (const char* sfen : kReduceCandidates) {
        Position pos = load(sfen);
        const Color attacker = pos.side_to_move();
        bool removed = false;
        for (const PieceType pt : {PieceType::Rook, PieceType::Bishop, PieceType::Gold,
                                   PieceType::Silver, PieceType::Knight, PieceType::Lance,
                                   PieceType::Pawn}) {
            const int cnt = pos.hand_count(attacker, pt);
            if (cnt > 0) {
                pos.set_hand_count(attacker, pt, cnt - 1);
                removed = true;
                break;
            }
        }
        if (!removed) continue;
        const TsumeResult iter = iterative.solve(pos, attacker, 9, kAmpleMs, stop);
        const Dfpn::Result dfpn = search.solve_line(pos, attacker, 9, kAmpleMs, stop);
        if (iter.status == TsumeStatus::Mate) {
            CHECK_MSG(dfpn.status == Status::Mate && dfpn.exact && dfpn.plies == iter.plies, sfen);
            CHECK_MSG(valid_mate_line(pos, attacker, dfpn.line), sfen);
        } else if (iter.status == TsumeStatus::NoMate) {
            CHECK_MSG(dfpn.status == Status::NoMate || dfpn.status == Status::TooLong, sfen);
        } else if (iter.status == TsumeStatus::Limit) {
            CHECK_MSG(dfpn.status == Status::NoMate || dfpn.status == Status::TooLong, sfen);
        }
    }
}

// 小型再利用テーブル・ノード上限・手数段階探索 solve_bounded_line の契約
TEST_CASE(dfpn_bounded_line_and_node_limit) {
    std::atomic_bool stop{false};
    Dfpn::TableLimits small;
    small.verdict_slots = 4096;
    small.initial_slots = 512;
    small.initial_estimate_buckets = 256;
    small.initial_path_disproof_slots = 256;
    Dfpn solver(small);

    // 厳しいノード上限で超過せずに止まる
    const Position hard = load(kMate31Hard);
    solver.set_node_limit(50);
    const Dfpn::Result capped = solver.solve_bounded_line(hard, Color::Black, 31, kAmpleMs, stop);
    CHECK(capped.nodes <= 50);
    CHECK(capped.status == Status::Unknown);

    // 同じ小型インスタンスを再利用し、known_no_mate_plies 付きで 5 手詰を最短解決できる
    solver.set_node_limit(10000);
    const Position root = load(kShortProblems[0].sfen);
    const Dfpn::Result res = solver.solve_bounded_line(root, Color::Black, 7, kAmpleMs, stop, nullptr, 3);
    CHECK(res.status == Status::Mate && res.exact);
    CHECK_EQ(res.plies, 5);
    CHECK(valid_mate_line(root, Color::Black, res.line));
}

// 優先度 1: EstimateTable の前世代参照と、無防備合駒ペナルティ＋Settle 前世代単調 pn プライアの整合性
TEST_CASE(dfpn_single_thread_enhancements_match_legacy_defaults) {
    // 1) EstimateTable::find_or_prev の世代遷移契約
    tsume_proof::EstimateTable est;
    est.prepare(64);
    est.store(0x12345ULL, tsume_proof::Numbers{7, 11});
    bool is_prev = true;
    const tsume_proof::Numbers* cur = est.find_or_prev(0x12345ULL, is_prev);
    CHECK(cur != nullptr && !is_prev && cur->pn == 7 && cur->dn == 11);

    est.clear(true);
    CHECK(est.find(0x12345ULL) == nullptr);
    const tsume_proof::Numbers* prev = est.find_or_prev(0x12345ULL, is_prev);
    CHECK(prev != nullptr && is_prev && prev->pn == 7 && prev->dn == 11);

    est.clear(false);
    CHECK(est.find_or_prev(0x12345ULL, is_prev) == nullptr);

    // 2) 新既定（無防備合駒罰則 + Settle 単調プライア）と旧既定の完全一致
    Dfpn modern;
    Dfpn legacy;
    Dfpn::SearchOptions legacy_opts;
    legacy_opts.use_settle_prev_pn_prior = false;
    legacy_opts.unguarded_drop_penalty = 0;
    legacy.set_search_options(legacy_opts);

    constexpr const char* kCases[] = {
        kMate31.sfen,
        kMate31Interposing.sfen,
        kLongProblems[0].sfen,
        kLongProblems[3].sfen,
        kRealGameMate11,
        kPawnDrop,
        kPerpetualCheck,
    };
    std::atomic_bool stop{false};
    for (const char* sfen : kCases) {
        const Position pos = load(sfen);
        const Dfpn::Result a = modern.solve_line(pos, pos.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, stop);
        const Dfpn::Result b = legacy.solve_line(pos, pos.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_MSG(a.status == b.status, sfen);
        CHECK_MSG(a.plies == b.plies, sfen);
        CHECK_MSG(a.exact == b.exact, sfen);
        if (a.status == Status::Mate) {
            CHECK_MSG(static_cast<int>(a.line.size()) == a.plies, sfen);
            CHECK_MSG(valid_mate_line(pos, pos.side_to_move(), a.line), sfen);
        }
    }
}

// 優先度 2: 主手順 ProofTable 事前注入＋探索間結論継承の正確性とノード削減
TEST_CASE(dfpn_main_line_seeding_and_conclusion_reuse) {
    std::atomic_bool stop{false};
    const auto run_cook_scan = [&stop](const Position& start_pos, const std::vector<Move>& pv,
                                       bool use_seed_and_reuse, std::uint64_t& total_nodes) -> bool {
        total_nodes = 0;
        const Color atk = start_pos.side_to_move();
        Dfpn solver;
        if (use_seed_and_reuse) {
            Dfpn::SearchOptions opts = solver.search_options();
            opts.keep_conclusions_across_solves = true;
            solver.set_search_options(opts);
            solver.reset_conclusions();
            const int seeded = solver.seed_main_line_proofs(start_pos, atk, pv);
            CHECK(seeded > 0);
        }
        Position cur = start_pos;
        const int n = static_cast<int>(pv.size());
        for (int i = 0; i < n - 1; ++i) {
            if (i % 2 == 0) {
                const auto checks = cur.generate_checking_moves();
                for (const Move& mv : checks) {
                    const Move& main_mv = pv[static_cast<std::size_t>(i)];
                    if (mv.from == main_mv.from && mv.to == main_mv.to && mv.piece == main_mv.piece &&
                        mv.promote == main_mv.promote && mv.drop == main_mv.drop) {
                        continue;
                    }
                    Position child = cur;
                    child.do_move(mv);
                    const Dfpn::Result res = solver.solve(child, atk, n - i - 1, 500, stop);
                    total_nodes += res.nodes;
                    if (res.status == Status::Mate) return true;
                }
            }
            cur.do_move(pv[static_cast<std::size_t>(i)]);
        }
        return false;
    };

    const Position strict_pos = load(kLongProblems[0].sfen);
    Dfpn line_finder;
    const Dfpn::Result strict_res =
        line_finder.solve_line(strict_pos, strict_pos.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, stop);
    CHECK(strict_res.status == Status::Mate && strict_res.exact);

    std::uint64_t base_nodes = 0;
    std::uint64_t reused_nodes = 0;
    const bool cook_base = run_cook_scan(strict_pos, strict_res.line, false, base_nodes);
    const bool cook_reused = run_cook_scan(strict_pos, strict_res.line, true, reused_nodes);
    CHECK_EQ(cook_reused, cook_base);
    CHECK_MSG(reused_nodes <= base_nodes,
              std::to_string(reused_nodes) + " vs " + std::to_string(base_nodes));

    // 攻方持駒に金を加えた余詰あり局面でも独立探索と判定完全一致
    Position cooked_pos = strict_pos;
    const Color atk = cooked_pos.side_to_move();
    const Color def = opposite(atk);
    if (cooked_pos.hand_count(def, PieceType::Gold) > 0) {
        cooked_pos.set_hand_count(atk, PieceType::Gold, cooked_pos.hand_count(atk, PieceType::Gold) + 1);
        cooked_pos.set_hand_count(def, PieceType::Gold, cooked_pos.hand_count(def, PieceType::Gold) - 1);
        const Dfpn::Result cooked_res =
            line_finder.solve_line(cooked_pos, atk, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK(cooked_res.status == Status::Mate && cooked_res.exact);
        std::uint64_t c_base = 0;
        std::uint64_t c_reused = 0;
        CHECK_EQ(run_cook_scan(cooked_pos, cooked_res.line, true, c_reused),
                 run_cook_scan(cooked_pos, cooked_res.line, false, c_base));
    }
}

// 優先度 3: 常駐並列 df-pn（空間ピグー混雑課金＋獲得免疫結論共有＋ポートフォリオ）の正確性
TEST_CASE(dfpn_parallel_matches_single_thread) {
    const auto parallel_owner = make_parallel(4);
    TsumeParallelDfpnSearch& parallel = *parallel_owner;
    CHECK_EQ(parallel.thread_count(), 4);
    const auto single_pool_owner = make_parallel(1);
    TsumeParallelDfpnSearch& single_pool = *single_pool_owner;
    CHECK_EQ(single_pool.thread_count(), 1);
    std::atomic_bool stop{false};

    struct Case {
        const char* sfen;
        int max_plies;
        Status status;
        int plies;
        bool want_line;
    };
    const Case cases[] = {
        {kMate31.sfen, Dfpn::kNoPlyLimit, Status::Mate, 31, true},
        {kMate31.sfen, 29, Status::TooLong, 0, false},
        {kMate31Interposing.sfen, Dfpn::kNoPlyLimit, Status::Mate, 31, true},
        {kLongProblems[3].sfen, Dfpn::kNoPlyLimit, Status::Mate, 59, true},
        {kRealGameMate11, Dfpn::kNoPlyLimit, Status::Mate, 11, true},
        {kPawnDrop, Dfpn::kNoPlyLimit, Status::NoMate, 0, false},
        {kPerpetualCheck, Dfpn::kNoPlyLimit, Status::NoMate, 0, false},
    };

    for (const Case& c : cases) {
        const Position pos = load(c.sfen);
        for (const bool learned : {false, true}) {
            const Dfpn::Result res =
                c.want_line
                    ? parallel.solve_line(pos, pos.side_to_move(), c.max_plies, kAmpleMs, stop, nullptr, learned)
                    : parallel.solve(pos, pos.side_to_move(), c.max_plies, kAmpleMs, stop, nullptr, learned);
            CHECK_MSG(res.status == c.status, c.sfen);
            if (c.status == Status::Mate) {
                CHECK_MSG(res.exact, c.sfen);
                CHECK_MSG(res.plies == c.plies, c.sfen);
                if (c.want_line) {
                    CHECK_MSG(static_cast<int>(res.line.size()) == c.plies, c.sfen);
                    CHECK_MSG(valid_mate_line(pos, pos.side_to_move(), res.line), c.sfen);
                }
            }
        }
    }

    // 1 スレッドプール再利用および solve_tsume のプール渡し
    const Position pos59 = load(kLongProblems[3].sfen);
    const Dfpn::Result single_res =
        single_pool.solve_line(pos59, pos59.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, stop);
    CHECK(single_res.status == Status::Mate && single_res.exact && single_res.plies == 59);
    CHECK(valid_mate_line(pos59, pos59.side_to_move(), single_res.line));

    const TsumeSolution pooled = solve_tsume(pos59, 20000, stop, 4, kTsumeSolverGraceMs, false, &parallel);
    CHECK_EQ(pooled.status, TsumeSolution::Status::Mate);
    CHECK(pooled.by_proof_number);
    CHECK_EQ(pooled.line.size(), std::size_t{59});
    CHECK(valid_mate_line(pos59, pos59.side_to_move(), pooled.line));
}

// 優先度 3: 並列 df-pn の即時キャンセル応答と、同時競合時の単スレッドフォールバック安全性
TEST_CASE(dfpn_parallel_cancel_and_contention) {
    const auto parallel_owner = make_parallel(4);
    TsumeParallelDfpnSearch& parallel = *parallel_owner;
    const Position hard = load(kMate31Hard);

    // 1) 難問実行中の stop へ即座に応答して Cancelled を返すこと
    std::atomic_bool stop{false};
    const auto start = std::chrono::steady_clock::now();
    std::thread canceller([&stop]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        stop.store(true, std::memory_order_relaxed);
    });
    const Dfpn::Result cancelled =
        parallel.solve(hard, hard.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, stop);
    canceller.join();
    CHECK_EQ(cancelled.status, Status::Cancelled);
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(2));

    // 2) also_stop へも即座に応答して Cancelled を返すこと
    std::atomic_bool no_stop{false};
    std::atomic_bool also_stop{false};
    const auto start2 = std::chrono::steady_clock::now();
    std::thread canceller2([&also_stop]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        also_stop.store(true, std::memory_order_relaxed);
    });
    const Dfpn::Result cancelled2 =
        parallel.solve(hard, hard.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, no_stop, &also_stop);
    canceller2.join();
    CHECK_EQ(cancelled2.status, Status::Cancelled);
    CHECK(std::chrono::steady_clock::now() - start2 < std::chrono::seconds(2));

    // 3) 2 スレッドから同時呼び出ししてもデッドロックせず両方正答を返すこと
    const Position pos_a = load(kMate31Interposing.sfen);
    const Position pos_b = load(kLongProblems[0].sfen);
    Dfpn::Result res_a;
    Dfpn::Result res_b;
    std::thread t_a([&]() {
        res_a = parallel.solve(pos_a, pos_a.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, no_stop);
    });
    std::thread t_b([&]() {
        res_b = parallel.solve(pos_b, pos_b.side_to_move(), Dfpn::kNoPlyLimit, kAmpleMs, no_stop);
    });
    t_a.join();
    t_b.join();
    CHECK(res_a.status == Status::Mate && res_a.exact && res_a.plies == 31);
    CHECK(res_b.status == Status::Mate && res_b.exact && res_b.plies == 33);
}

// 最大手数 4096・PathTable の動的拡張と backward-shift 削除・ProofTable の満杯退避
TEST_CASE(dfpn_max_plies_path_table_and_proof_pruning) {
    CHECK_EQ(TsumeDfpnSearch::kMaxPlies, 4096);

    // 1) PathTable: 衝突チェイン先頭とラップアラウンド位置からの削除で後続キーが失われない
    tsume_proof::PathTable path;
    path.clear();
    const std::size_t cap0 = path.capacity();
    const std::uint64_t k1 = cap0 - 1;          // slot cap0 - 1
    const std::uint64_t k2 = cap0 - 1 + cap0;   // slot cap0 - 1 -> 0
    const std::uint64_t k3 = cap0 - 1 + cap0 * 2;  // slot cap0 - 1 -> 1
    const std::uint64_t k4 = cap0;              // slot 0 -> 2
    path.push(k1, 1);
    path.push(k2, 2);
    path.push(k3, 3);
    path.push(k4, 4);
    path.pop(k1);
    CHECK(path.find(k1) == nullptr);
    CHECK(path.find(k2) != nullptr && *path.find(k2) == 2);
    CHECK(path.find(k3) != nullptr && *path.find(k3) == 3);
    CHECK(path.find(k4) != nullptr && *path.find(k4) == 4);
    path.pop(k2);
    CHECK(path.find(k2) == nullptr);
    CHECK(path.find(k3) != nullptr && *path.find(k3) == 3);
    CHECK(path.find(k4) != nullptr && *path.find(k4) == 4);

    // 1b) PathTable: ミクロコスモス（1525手）や kMaxDepth=4096 を超える経路長でも動的拡張して全件検索・削除できる
    path.clear();
    CHECK_EQ(path.size(), std::size_t{0});
    for (int d = 0; d <= tsume_proof::kMaxDepth; ++d) {
        const std::uint64_t key = static_cast<std::uint64_t>(d + 1) * 0x9E3779B97F4A7C15ULL;
        path.push(key, d);
    }
    CHECK_EQ(path.size(), static_cast<std::size_t>(tsume_proof::kMaxDepth + 1));
    CHECK(path.capacity() >= static_cast<std::size_t>(tsume_proof::kMaxDepth * 2));
    for (int d = 0; d <= tsume_proof::kMaxDepth; ++d) {
        const std::uint64_t key = static_cast<std::uint64_t>(d + 1) * 0x9E3779B97F4A7C15ULL;
        const int* found_depth = path.find(key);
        CHECK(found_depth != nullptr && *found_depth == d);
    }
    for (int d = tsume_proof::kMaxDepth; d >= 0; --d) {
        const std::uint64_t key = static_cast<std::uint64_t>(d + 1) * 0x9E3779B97F4A7C15ULL;
        path.pop(key);
    }
    CHECK_EQ(path.size(), std::size_t{0});
    path.clear();

    // 2) ProofTable: verdict_slots を小さくしても不詰優越表の満杯退避（prune_refutations）で破損しない
    tsume_proof::ProofTable table(64);
    table.begin_search();
    tsume_proof::Hand h;
    h.set(0, 1);
    for (std::uint64_t i = 1; i <= 200; ++i) {
        const tsume_proof::Site site{i * 0x9E3779B97F4A7C15ULL, h};
        CHECK(table.store_refutation(site, h, false, tsume_proof::kUnlimited, i));
    }
    CHECK(table.discarded_verdicts() > 0);
    // 退避後に新しく登録した反証・証明が正しく引けること
    const tsume_proof::Site probe_site{0xABCDEF0123456789ULL, h};
    CHECK(table.store_refutation(probe_site, h, true, 11, 500));
    const tsume_proof::Refutation* ref = table.find_refutation(probe_site, 9);
    CHECK(ref != nullptr && ref->valid_up_to == 11);
    CHECK(table.store_proof(probe_site, h, 9));
    const tsume_proof::Proof* found = table.find_proof(probe_site, 9);
    CHECK(found != nullptr && found->length == 9);
}

// TsumeThreadBudget の取得・上限・返却と共有プール取得
TEST_CASE(tsume_thread_budget_and_shared_pool) {
    const int max_extra = TsumeThreadBudget::max_extra_threads();
    CHECK(max_extra >= 0);

    {
        auto g1 = TsumeThreadBudget::acquire(4);
        CHECK_EQ(g1.total_threads(), 1 + max_extra);
        // 予算を使い切った後の同時取得は呼び出し元 1 本のみ
        auto g2 = TsumeThreadBudget::acquire(4);
        CHECK_EQ(g2.total_threads(), 1);
        g1.release();
        auto g3 = TsumeThreadBudget::acquire(4);
        CHECK_EQ(g3.total_threads(), 1 + max_extra);
    }
    // スコープ終了で全額返却される
    TsumeThreadBudget restored(4);
    CHECK_EQ(restored.threads(), 1 + max_extra);

    const auto pool = shared_tsume_dfpn_pool();
    CHECK(pool != nullptr);
    CHECK_EQ(pool.get(), shared_tsume_dfpn_pool().get());
}

// solve_tsume の TsumeDetailLevel（LengthOnly / FirstMove / FullLine）と自動スレッド予算
TEST_CASE(tsume_solver_detail_levels) {
    std::atomic_bool stop{false};
    const auto pool = shared_tsume_dfpn_pool();

    // 5 手詰: LengthOnly / FirstMove / FullLine のいずれも最短手数 5 を返す
    const Position short_pos = load(kShortProblems[0].sfen);
    const TsumeSolution s_len =
        solve_tsume(short_pos, kAmpleMs, stop, 0, kAmpleMs, false, pool.get(), TsumeDetailLevel::LengthOnly);
    CHECK_EQ(s_len.status, TsumeSolution::Status::Mate);
    CHECK_EQ(s_len.plies, 5);
    CHECK(s_len.line.empty());

    const TsumeSolution s_first =
        solve_tsume(short_pos, kAmpleMs, stop, 0, kAmpleMs, false, pool.get(), TsumeDetailLevel::FirstMove);
    CHECK_EQ(s_first.status, TsumeSolution::Status::Mate);
    CHECK_EQ(s_first.plies, 5);
    CHECK_EQ(usi(short_pos, s_first.best_move), std::string("3c5c+"));
    CHECK(s_first.line.empty());

    const TsumeSolution s_full =
        solve_tsume(short_pos, kAmpleMs, stop, 0, kAmpleMs, false, pool.get(), TsumeDetailLevel::FullLine);
    CHECK_EQ(s_full.status, TsumeSolution::Status::Mate);
    CHECK_EQ(s_full.plies, 5);
    CHECK_EQ(usi(short_pos, s_full.best_move), std::string("3c5c+"));
    CHECK_EQ(s_full.line.size(), std::size_t{5});
    CHECK(valid_mate_line(short_pos, Color::Black, s_full.line));

    // 31 手詰（df-pn 担当）: LengthOnly / FirstMove / FullLine のすべてで正確
    const Position pos31 = load(kMate31.sfen);
    const TsumeSolution l_len =
        solve_tsume(pos31, kAmpleMs, stop, 0, kTsumeSolverGraceMs, false, pool.get(), TsumeDetailLevel::LengthOnly);
    CHECK_EQ(l_len.status, TsumeSolution::Status::Mate);
    CHECK_EQ(l_len.plies, 31);
    CHECK(l_len.line.empty());

    const TsumeSolution l_first =
        solve_tsume(pos31, kAmpleMs, stop, 0, kTsumeSolverGraceMs, false, pool.get(), TsumeDetailLevel::FirstMove);
    CHECK_EQ(l_first.status, TsumeSolution::Status::Mate);
    CHECK_EQ(l_first.plies, 31);
    CHECK_EQ(usi(pos31, l_first.best_move), std::string("2f3e"));
    CHECK(l_first.line.empty());

    const TsumeSolution l_full =
        solve_tsume(pos31, kAmpleMs, stop, 0, kTsumeSolverGraceMs, false, pool.get(), TsumeDetailLevel::FullLine);
    CHECK_EQ(l_full.status, TsumeSolution::Status::Mate);
    CHECK_EQ(l_full.plies, 31);
    CHECK_EQ(usi(pos31, l_full.best_move), std::string("2f3e"));
    CHECK_EQ(l_full.line.size(), std::size_t{31});
    CHECK(valid_mate_line(pos31, Color::Black, l_full.line));
}

// solve_tsume_defense: 短い問題・31 手詰・63 手超の上限・手数超過・中断・時間切れ
TEST_CASE(tsume_solver_defense_search) {
    std::atomic_bool stop{false};
    const auto pool = shared_tsume_dfpn_pool();

    // 1) 5 手詰の正解初手後（残 4 手）: Mate 4 手 + 最長抵抗応手
    const Position after_short = load(kShortProblems[0].sfen, "3c5c+");
    TsumeResult res = solve_tsume_defense(after_short, Color::Black, 4, kAmpleMs, stop, 0,
                                          kTsumeSolverGraceMs, false, pool.get());
    CHECK_EQ(res.status, TsumeStatus::Mate);
    CHECK_EQ(res.plies, 4);
    CHECK_EQ(usi(after_short, res.move), std::string("4d4e"));

    // 2) 31 手詰の正解初手後（残 30 手）と誤った初手後（不詰）と短い上限（手数超過）
    const Position after31_ok = load(kMate31.sfen, "2f3e");
    res = solve_tsume_defense(after31_ok, Color::Black, 30, kAmpleMs, stop, 0,
                              kTsumeSolverGraceMs, false, pool.get());
    CHECK_EQ(res.status, TsumeStatus::Mate);
    CHECK_EQ(res.plies, 30);
    CHECK_EQ(usi(after31_ok, res.move), std::string("3d2c"));

    res = solve_tsume_defense(after31_ok, Color::Black, 28, kAmpleMs, stop, 0,
                              kTsumeSolverGraceMs, false, pool.get());
    CHECK_EQ(res.status, TsumeStatus::Limit);
    CHECK(res.move.is_valid());

    // 誤った初手後: 詰まないことと逃れる応手
    const Position root31 = load(kMate31.sfen);
    Move wrong_first{};
    for (const Move& mv : root31.generate_checking_moves()) {
        if (root31.move_to_usi(mv) != "2f3e") {
            wrong_first = mv;
            break;
        }
    }
    CHECK(wrong_first.is_valid());
    Position after31_wrong = root31;
    after31_wrong.do_move(wrong_first);
    res = solve_tsume_defense(after31_wrong, Color::Black, 30, kAmpleMs, stop, 0,
                              kTsumeSolverGraceMs, false, pool.get());
    CHECK_EQ(res.status, TsumeStatus::NoMate);
    Position after_escape = after31_wrong;
    CHECK(res.move.is_valid() && after_escape.apply_usi_move(after31_wrong.move_to_usi(res.move)));

    // 3) remaining_plies > TsumeSearch::kMaxPlies (63): 反復深化の Limit を無視し df-pn の NoMate を採用
    const Position perp = load(kPerpetualCheck, "5i5b");
    res = solve_tsume_defense(perp, Color::Black, 70, kAmpleMs, stop, 0,
                              kTsumeSolverGraceMs, false, pool.get());
    CHECK_EQ(res.status, TsumeStatus::NoMate);
    CHECK(res.move.is_valid());

    // 4) 中断と時間切れ
    std::atomic_bool already_stopped{true};
    res = solve_tsume_defense(after31_ok, Color::Black, 30, kAmpleMs, already_stopped, 0,
                              kTsumeSolverGraceMs, false, pool.get());
    CHECK_EQ(res.status, TsumeStatus::Cancelled);

    const Position hard = load(kMate31Hard);
    const auto hard_checks = hard.generate_checking_moves();
    CHECK(!hard_checks.empty());
    Position hard_after = hard;
    hard_after.do_move(hard_checks.front());
    // 1ms 制限でもクラッシュ・デッドロックせず、合法な終了状態（通常は Timeout）を返す
    res = solve_tsume_defense(hard_after, Color::Black, 30, 1, stop, 0,
                              kTsumeSolverGraceMs, false, pool.get());
    CHECK(res.status == TsumeStatus::Timeout || res.status == TsumeStatus::Mate ||
          res.status == TsumeStatus::NoMate || res.status == TsumeStatus::Limit);
}

// KomoringHeights 互換オプション: PostSearchLevel / RootIsAndNodeIfChecked / NodesLimit / MultiPV / 途中経過
TEST_CASE(tsume_solver_komoring_options_multipv_and_progress) {
    std::atomic_bool stop{false};
    const auto pool = shared_tsume_dfpn_pool();

    // 1) PostSearchLevel::None vs MinLength
    {
        const Position pos31 = load(kMate31.sfen);
        TsumeSolveOptions opts_none;
        opts_none.post_search_level = TsumePostSearchLevel::None;
        const TsumeSolution sol_none = solve_tsume_ex(pos31, kAmpleMs, stop, 2, opts_none, pool.get());
        CHECK_EQ(sol_none.status, TsumeSolution::Status::Mate);
        CHECK(sol_none.plies >= 31);
        CHECK_EQ(static_cast<int>(sol_none.line.size()), sol_none.plies);
        CHECK(valid_mate_line(pos31, Color::Black, sol_none.line));

        TsumeSolveOptions opts_min;
        opts_min.post_search_level = TsumePostSearchLevel::MinLength;
        const TsumeSolution sol_min = solve_tsume_ex(pos31, kAmpleMs, stop, 2, opts_min, pool.get());
        CHECK_EQ(sol_min.status, TsumeSolution::Status::Mate);
        CHECK_EQ(sol_min.plies, 31);
        CHECK(valid_mate_line(pos31, Color::Black, sol_min.line));
    }

    // 2) RootIsAndNodeIfChecked: 王手のかかった玉方手番局面（攻方玉なし）
    {
        const Position after_check = load(kShortProblems[0].sfen, "3c5c+");
        TsumeSolveOptions opts_and;
        opts_and.root_is_and_if_checked = true;
        const TsumeSolution sol_and =
            solve_tsume_ex(after_check, kAmpleMs, stop, 2, opts_and, pool.get());
        CHECK_EQ(sol_and.status, TsumeSolution::Status::Mate);
        CHECK_EQ(sol_and.plies, 4);
        CHECK_EQ(sol_and.line.size(), std::size_t{4});
        CHECK_EQ(usi(after_check, sol_and.best_move), std::string("4d4e"));
        CHECK(valid_mate_line(after_check, Color::Black, sol_and.line));

        // 逃れのある王手後局面では NoMate
        const Position after_escape = load(kShortProblems[2].sfen, "R*1i");
        const TsumeSolution sol_nomate =
            solve_tsume_ex(after_escape, kAmpleMs, stop, 2, opts_and, pool.get());
        CHECK_EQ(sol_nomate.status, TsumeSolution::Status::NoMate);

        // 既に詰んでいる局面では 0 手詰み
        const Position mated = load(kShortProblems[0].sfen, kShortProblems[0].solution);
        const TsumeSolution sol_zero =
            solve_tsume_ex(mated, kAmpleMs, stop, 1, opts_and, pool.get());
        CHECK_EQ(sol_zero.status, TsumeSolution::Status::Mate);
        CHECK_EQ(sol_zero.plies, 0);
        CHECK(sol_zero.line.empty());

        // RootIsAndNodeIfChecked = false なら OR ノード扱い（相手玉なしで王手なし → NoMate）
        TsumeSolveOptions opts_or;
        opts_or.root_is_and_if_checked = false;
        const TsumeSolution sol_or =
            solve_tsume_ex(after_check, kAmpleMs, stop, 1, opts_or, pool.get());
        CHECK_EQ(sol_or.status, TsumeSolution::Status::NoMate);
    }

    // 3) NodesLimit: 時間無制限でもノード上限で速やかに Unknown（exhausted == false）を返す
    {
        const Position hard = load(kMate31Hard);
        TsumeSolveOptions opts_limit;
        opts_limit.node_limit = 500;
        const auto t0 = std::chrono::steady_clock::now();
        const TsumeSolution sol = solve_tsume_ex(hard, 0, stop, 2, opts_limit, pool.get());
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
        CHECK_EQ(sol.status, TsumeSolution::Status::Unknown);
        CHECK(!sol.exhausted);
        CHECK(sol.nodes > 0);
    }

    // 4) MultiPV: 余詰のある局面で異なる初手の複数解を列挙、完全作では 1 解のみ
    {
        const Position cooked = load("5k3/9/9/3+P1B1N1/9/9/9/9/9 b RSrb4g3s3n4l17p 1");
        TsumeSolveOptions opts_mpv;
        opts_mpv.multi_pv = 4;
        std::vector<TsumeProgressInfo> updates;
        opts_mpv.progress_cb = [&](const TsumeProgressInfo& info) { updates.push_back(info); };
        const TsumeSolution sol = solve_tsume_ex(cooked, kAmpleMs, stop, 2, opts_mpv, pool.get());
        CHECK_EQ(sol.status, TsumeSolution::Status::Mate);
        CHECK(sol.alternatives.size() >= 2);
        std::vector<std::string> first_moves;
        int prev_plies = 0;
        for (const TsumeAlternative& alt : sol.alternatives) {
            CHECK(alt.plies >= prev_plies);
            prev_plies = alt.plies;
            CHECK_EQ(static_cast<int>(alt.line.size()), alt.plies);
            CHECK(valid_mate_line(cooked, Color::Black, alt.line));
            const std::string first = usi(cooked, alt.best_move);
            CHECK(std::find(first_moves.begin(), first_moves.end(), first) == first_moves.end());
            first_moves.push_back(first);
        }
        CHECK(std::find(first_moves.begin(), first_moves.end(), "S*3b") != first_moves.end());
        CHECK(std::find(first_moves.begin(), first_moves.end(), "S*4b") != first_moves.end());
        CHECK(std::any_of(updates.begin(), updates.end(), [](const TsumeProgressInfo& info) {
            return info.show_multipv && info.multipv == 2 && info.has_mate && !info.pv.empty();
        }));

        // 初手一意の 5 手詰では MultiPV=3 でも 1 解のみで不詰確定終了
        const Position unique5 = load(kShortProblems[0].sfen);
        TsumeSolveOptions opts_unique;
        opts_unique.multi_pv = 3;
        const TsumeSolution sol_u = solve_tsume_ex(unique5, kAmpleMs, stop, 2, opts_unique, pool.get());
        CHECK_EQ(sol_u.status, TsumeSolution::Status::Mate);
        CHECK_EQ(sol_u.alternatives.size(), std::size_t{1});
        CHECK_EQ(sol_u.plies, 5);
    }

    // 5) 進捗コールバック: 難問の探索中に定期進捗が通知されること
    {
        const Position hard = load(kMate31Hard);
        TsumeSolveOptions opts_prog;
        opts_prog.progress_interval_ms = 60;
        std::vector<TsumeProgressInfo> updates;
        opts_prog.progress_cb = [&](const TsumeProgressInfo& info) { updates.push_back(info); };
        const TsumeSolution sol = solve_tsume_ex(hard, 350, stop, 2, opts_prog, pool.get());
        CHECK(sol.status == TsumeSolution::Status::Unknown ||
              sol.status == TsumeSolution::Status::Mate);
        CHECK(!updates.empty());
        CHECK(std::any_of(updates.begin(), updates.end(), [](const TsumeProgressInfo& info) {
            return info.nodes > 0 && info.depth >= 0;
        }));
    }
}

// 1525 手詰（ミクロコスモス）級の深さ上限・Hash 連動テーブル拡張・反復スタック探索の検証
TEST_CASE(dfpn_ultra_deep_search_and_memory_scaling) {
    // 1) TableLimits::for_memory_mb: 1MB〜64GB の全スケールで予算内・単調増加・オーバーフローなし
    std::size_t prev_est = 0;
    std::size_t prev_proof = 0;
    std::size_t prev_ref = 0;
    for (std::size_t mb : {std::size_t{1}, std::size_t{16}, std::size_t{128}, std::size_t{256},
                           std::size_t{1024}, std::size_t{4096}, std::size_t{16384}, std::size_t{65536}}) {
        const Dfpn::TableLimits limits = Dfpn::TableLimits::for_memory_mb(mb);
        CHECK(limits.max_memory_bytes() <= mb * 1024ULL * 1024ULL);
        CHECK(limits.max_estimate_buckets >= prev_est);
        CHECK(limits.max_proofs >= prev_proof);
        CHECK(limits.max_refutations >= prev_ref);
        CHECK(limits.initial_slots <= limits.max_proof_slots);
        CHECK(limits.initial_slots <= limits.max_refutation_slots);
        CHECK(limits.initial_estimate_buckets <= limits.max_estimate_buckets);
        CHECK(limits.initial_path_disproof_slots <= limits.max_path_disproof_slots);
        prev_est = limits.max_estimate_buckets;
        prev_proof = limits.max_proofs;
        prev_ref = limits.max_refutations;
    }
    // 4GB 指定時は見積もり 67M 件超・証明/不詰各 16M 件超を確保できる設計であること
    const Dfpn::TableLimits lim4g = Dfpn::TableLimits::for_memory_mb(4096);
    CHECK(lim4g.max_estimate_buckets * tsume_proof::EstimateTable::kWays >= 60000000ULL);
    CHECK(lim4g.max_proofs >= 16000000ULL);
    CHECK(lim4g.max_refutations >= 16000000ULL);

    // 2) ProofTable: 1525 手・4095 手の証明と不詰を正常に格納・照合できる
    {
        tsume_proof::ProofTable table;
        table.begin_search(false);
        tsume_proof::Hand h;
        h.set(0, 1);
        const tsume_proof::Site s1525{0x1525152515251525ULL, h};
        const tsume_proof::Site s4095{0x4095409540954095ULL, h};
        CHECK(table.store_proof(s1525, h, 1525));
        CHECK(table.store_proof(s4095, h, 4095));
        const tsume_proof::Proof* p1525 = table.find_proof(s1525, 1525);
        CHECK(p1525 != nullptr && p1525->length == 1525);
        CHECK(table.find_proof(s1525, 1523) == nullptr);
        const tsume_proof::Proof* p4095 = table.find_proof(s4095, 4095);
        CHECK(p4095 != nullptr && p4095->length == 4095);
        CHECK(table.store_refutation(s1525, h, true, 1523, 100));
        const tsume_proof::Refutation* r1523 = table.find_refutation(s1525, 1523);
        CHECK(r1523 != nullptr && r1523->valid_up_to == 1523);
    }

    // 3) 拡張 TableLimits 付き単体・並列 df-pn および solve_tsume_ex(hash_mb) で既存問題が正確に解ける
    {
        std::atomic_bool stop{false};
        const Dfpn::TableLimits lim256 = Dfpn::TableLimits::for_memory_mb(256);
        Dfpn solver(lim256);
        CHECK_EQ(solver.table_limits().max_estimate_buckets, lim256.max_estimate_buckets);
        CHECK_EQ(solver.table_limits().max_proofs, lim256.max_proofs);
        CHECK_EQ(solver.table_limits().max_refutations, lim256.max_refutations);

        const Position p31 = load(kMate31.sfen);
        const auto res = solver.solve_line(p31, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(res.status, Status::Mate);
        CHECK(res.exact);
        CHECK_EQ(res.plies, 31);
        CHECK(valid_mate_line(p31, Color::Black, res.line));

        const auto parallel_owner = make_parallel(2, TsumeParallelDfpnSearch::ParallelOptions{}, lim256);
        TsumeParallelDfpnSearch& parallel = *parallel_owner;
        CHECK_EQ(parallel.table_limits().max_estimate_buckets, lim256.max_estimate_buckets);
        const auto pres = parallel.solve_line(p31, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(pres.status, Status::Mate);
        CHECK(pres.exact);
        CHECK_EQ(pres.plies, 31);

        TsumeSolveOptions solve_opts;
        solve_opts.hash_mb = 256;
        const Position p5 = load(kShortProblems[0].sfen);
        const TsumeSolution sol = solve_tsume_ex(p5, kAmpleMs, stop, 2, solve_opts, nullptr);
        CHECK_EQ(sol.status, TsumeSolution::Status::Mate);
        CHECK_EQ(sol.plies, 5);
    }

    // 4) 反復スタック版 visit_root(): 旧上限（320手）を超える深さまでスタック溢れなく探索・中断復帰できる
    {
        std::atomic_bool stop{false};
        const Position deep_pos = load("9/9/9/9/4k4/9/9/9/4R4 b r2b4g4s4n4l18p 1");
        Dfpn solver(Dfpn::TableLimits::for_memory_mb(64));
        solver.set_node_limit(20000);
        std::atomic<int> max_depth{0};
        Dfpn::SearchOptions opts;
        opts.progress_depth = &max_depth;
        solver.set_search_options(opts);
        const auto res = solver.solve(deep_pos, Color::Black, 2000, kAmpleMs, stop);
        CHECK(res.status == Status::Unknown || res.status == Status::NoMate ||
              res.status == Status::TooLong || res.status == Status::Mate);
        CHECK(res.nodes > 0);
        // 探索後に on_path 等が汚染されておらず、続けて通常問題が解けること
        solver.set_node_limit(0);
        solver.set_search_options(Dfpn::SearchOptions{});
        const Position p5 = load(kShortProblems[0].sfen);
        const auto follow = solver.solve_line(p5, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(follow.status, Status::Mate);
        CHECK(follow.exact);
        CHECK_EQ(follow.plies, 5);
    }

    // 5) MultiPV / excluded_root_moves が内層プライの最短化・手順復元に誤伝播しないこと
    {
        std::atomic_bool stop{false};
        // 3手詰みの手順中にルートで除外した手（G*5b）と同一の手が内層（3手目）で必要になる局面。
        // 4k4/9/4K4/9/9/9/9/9/9 b 2G 1:
        // 初手 G*5b (1手詰み) を除外しても、初手 G*4b -> 5a6a -> G*5b (3手詰み) 等で
        // 3手目の G*5b が除外されず正しく手順復元できること。
        const Position pos = load("4k4/9/4K4/9/9/9/9/9/9 b 2G 1");
        const auto excluded_move = pos.parse_usi_move("G*5b");
        CHECK(excluded_move.has_value());
        std::vector<Move> excluded = {*excluded_move};
        Dfpn solver;
        Dfpn::SearchOptions opts;
        opts.excluded_root_moves = &excluded;
        solver.set_search_options(opts);
        const auto res = solver.solve_line(pos, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(res.status, Status::Mate);
        CHECK(res.exact);
        CHECK(!res.line.empty());
        CHECK(res.line.front() != *excluded_move);
        CHECK(valid_mate_line(pos, Color::Black, res.line));
    }
}

// Phase 3C 契約: 全チェイン被支配除去・異攻方分離・シャード共有ストア並列整合性
TEST_CASE(dfpn_shared_store_dominance_unlink_and_attacker_isolation) {
    // 1) 全チェイン被支配除去: 複数の非比較エントリを 1 件のより強い結論で全除去しても破損しない
    {
        tsume_proof::ProofChainStore store;
        store.configure(64, 64, 64);
        store.reset();
        const std::uint64_t board = 0x1122334455667788ULL;
        tsume_proof::Hand h_gold;
        h_gold.set(4, 1);  // 金1
        tsume_proof::Hand h_silver;
        h_silver.set(3, 1);  // 銀1
        tsume_proof::Hand h_rook;
        h_rook.set(6, 1);  // 飛1
        tsume_proof::Hand h_empty;

        CHECK(store.store({board, h_gold}, h_gold, 5, 10));
        CHECK(store.store({board, h_silver}, h_silver, 5, 10));
        CHECK(store.store({board, h_rook}, h_rook, 5, 10));
        CHECK_EQ(store.live_count(), std::size_t{3});

        // 持駒不要・3 手詰みで全 3 件を支配 -> ゾンビ残留ゼロで live_count == 1
        bool stored_new = false;
        CHECK(store.store({board, h_empty}, h_empty, 3, 20, &stored_new));
        CHECK(stored_new);
        CHECK_EQ(store.live_count(), std::size_t{1});
        const tsume_proof::Proof* found = store.find({board, h_gold}, 5);
        CHECK(found != nullptr && found->length == 3 && found->hand == h_empty);
    }

    // 2) SharedProofStore の並列同時書き込み・読み出し・固定予算インライン退避
    {
        tsume_proof::SharedProofStore shared;
        shared.configure(4096, 4096, 4096, 4096);
        shared.clear();
        std::vector<std::thread> threads;
        for (int tid = 0; tid < 4; ++tid) {
            threads.emplace_back([&shared, tid]() {
                tsume_proof::Hand h;
                h.set(0, 1);
                for (std::uint64_t i = 1; i <= 2000; ++i) {
                    const std::uint64_t b = (i * 0x9E3779B97F4A7C15ULL) ^ static_cast<std::uint64_t>(tid + 1);
                    shared.store_proof({b, h}, h, static_cast<int>((i % 31) + 1), i);
                    shared.store_refutation({b ^ 0x55AAULL, h}, h, (i & 1) != 0,
                                            static_cast<int>((i % 15) + 1), i);
                    tsume_proof::Proof p;
                    tsume_proof::Refutation r;
                    (void)shared.find_conclusion({b, h}, 31, p, r);
                }
            });
        }
        for (auto& th : threads) th.join();
        CHECK(shared.proof_count() > 0);
        CHECK(shared.refutation_count() > 0);
        CHECK(shared.discarded_count() > 0);
    }

    // 3) keep_conclusions_across_solves で先手攻め／後手攻めを切り替えても結論が交差汚染しない
    {
        std::atomic_bool stop{false};
        Dfpn solver;
        Dfpn::SearchOptions opts = solver.search_options();
        opts.keep_conclusions_across_solves = true;
        solver.set_search_options(opts);
        const Position white_mate = load("9/9/9/9/9/9/1g7/2g6/K8 w r 1");
        const auto w_res = solver.solve(white_mate, Color::White, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(w_res.status, Status::Mate);
        CHECK_EQ(w_res.plies, 1);
        // 同じ盤面（後手番）を先手攻めとして評価すると、後手玉が存在せず不詰になる
        const auto b_res = solver.solve(white_mate, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(b_res.status, Status::NoMate);
    }
}

// 超長編（ミクロコスモス級）向け高速化・厳密証明駒/反証駒・df-pn+・高速手順復元の整合性検証
TEST_CASE(dfpn_microcosmos_optimizations_and_soundness) {
    // 1) tsume_keys_after / do_tsume_move / is_square_attacked が do_move / attackers_to と完全一致すること
    {
        const char* sfens[] = {
            "g1+P1k1+P+P+L/1p3P3/+R+p2pp1pl/1NNsg+p2+R/+b+nL+P1+p3/1P3ssP1/2P1+Ps2N/4+P1P1L/+B5G1g b - 1",
            "g2+P+P+P+P1+L/1p5k1/+Rn2ppp1l/2+Psg+p1p+R/+b+nL6/1PP+B1ssP1/4+Ps2N/4+P1P1L/6G1g b np 1447",
            "5k3/9/9/3+P1B1N1/9/9/9/9/9 b RSrb4g3s3n4l17p 1",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        };
        for (const char* sfen : sfens) {
            const Position root = load(sfen);
            MoveList moves;
            movegen::generate_moves<GenType::All>(root, moves);
            for (const CompactMove mv : moves) {
                std::uint64_t pk = 0;
                std::uint64_t bk = 0;
                root.tsume_keys_after(mv, pk, bk);

                Position ref = root;
                StateInfo ref_st;
                ref.do_move(mv, ref_st);

                Position fast = root;
                StateInfo fast_st;
                fast.do_tsume_move(mv, fast_st, true);
                CHECK_EQ(pk, ref.position_key());
                CHECK_EQ(bk, ref.board_key());
                CHECK_EQ(fast.position_key(), ref.position_key());
                CHECK_EQ(fast.board_key(), ref.board_key());
                CHECK(fast.state()->checkers == ref.state()->checkers);
                fast.undo_move(mv);
                CHECK_EQ(fast.position_key(), root.position_key());
                CHECK_EQ(fast.board_key(), root.board_key());
            }
            // is_square_attacked(sq, by, occ) と attackers_to(sq, by, occ).any() の全升一致
            for (int sq = 0; sq < kSquareCount; ++sq) {
                for (const Color by : {Color::Black, Color::White}) {
                    CHECK_EQ(root.is_square_attacked(sq, by, root.occupied()),
                             root.attackers_to(sq, by, root.occupied()).any());
                }
            }
        }
    }

    // 2) with_defender_limits: 近接王手・両王手では不要な持駒固定をせず、遠隔王手の合法合駒のみ固定すること
    {
        // 近接王手（5a 玉に 5b 金）: 合駒升なし -> 攻方持駒（金1・歩1）は固定されない
        const Position adj = load("4k4/4G4/9/9/9/9/9/9/9 w GP 1");
        const tsume_proof::Site s_adj = tsume_dom::site_of(adj, Color::Black);
        const tsume_proof::Hand ph_adj =
            tsume_dom::with_defender_limits(adj, Color::Black, tsume_proof::Hand{}, s_adj.hand);
        CHECK_EQ(ph_adj.counts, std::uint64_t{0});

        // 遠隔飛車王手（5a 玉に 5d 飛、合駒升 5b/5c、後手 5 筋に歩あり -> 二歩で歩合不可・金合可）
        const Position slide = load("4k4/9/9/4R4/4p4/9/9/9/9 w GP 1");
        const tsume_proof::Site s_slide = tsume_dom::site_of(slide, Color::Black);
        const tsume_proof::Hand ph_slide =
            tsume_dom::with_defender_limits(slide, Color::Black, tsume_proof::Hand{}, s_slide.hand);
        CHECK_EQ(ph_slide.count(tsume_dom::hand_kind(PieceType::Gold)), 1);
        CHECK_EQ(ph_slide.count(tsume_dom::hand_kind(PieceType::Pawn)), 0);

        // 非王手の玉方手番（根ノード安全側フォールバック）: 0 枚種はすべて固定
        const Position non_chk = load("4k4/9/9/9/9/9/9/9/9 w GP 1");
        const tsume_proof::Site s_nc = tsume_dom::site_of(non_chk, Color::Black);
        const tsume_proof::Hand ph_nc =
            tsume_dom::with_defender_limits(non_chk, Color::Black, tsume_proof::Hand{}, s_nc.hand);
        CHECK_EQ(ph_nc.counts, s_nc.hand.counts);
    }

    // 3) defense_timeout_disproof_hand: 玉移動回避がある手数切れ葉では全種 total_hand に最大化されること
    {
        const Position esc = load("4k4/9/4R4/9/9/9/9/9/9 w Gp 1");
        const tsume_proof::Site s_esc = tsume_dom::site_of(esc, Color::Black);
        const tsume_proof::Hand dh =
            tsume_dom::defense_timeout_disproof_hand(esc, Color::Black, s_esc.hand);
        CHECK_EQ(dh.counts, tsume_dom::total_hand(esc, Color::Black).counts);
    }

    // 4) ミクロコスモス由来の難解部分局面（合駒連続・遠隔王手）が単スレッドで高速かつ正確に解けること
    {
        std::atomic_bool stop{false};
        Dfpn solver(Dfpn::TableLimits::for_memory_mb(256));

        // 4a) 21 手最短詰み（MinLength 厳密解 + O(1) follow_line）
        const Position pos_6d7e =
            load("4G+P+P+P+L/1pn+R5/1n2ppppp/2S1g3+R/1+nk2+p3/1P3ssP1/2P1+Ps2N/4+P1P1L/+B5G1g b BP2lp 165");
        const auto r_6d7e = solver.solve_line(pos_6d7e, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(r_6d7e.status, Status::Mate);
        CHECK(r_6d7e.exact);
        CHECK_EQ(r_6d7e.plies, 21);
        CHECK_EQ(static_cast<int>(r_6d7e.line.size()), 21);
        CHECK(valid_mate_line(pos_6d7e, Color::Black, r_6d7e.line));

        // 4b) ミクロコスモス初手分岐の難解不詰（3a4a 後）
        const Position pos_3a4a =
            load("g1+P1k+P1+P+L/1p3P3/+R+p2pp1pl/1NNsg+p2+R/+b+nL+P1+p3/1P3ssP1/2P1+Ps2N/4+P1P1L/+B5G1g w - 2");
        const auto r_3a4a = solver.solve(pos_3a4a, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(r_3a4a.status, Status::NoMate);

        // 4c) 149 手目 6b6a 変化（旧版は単スレッド 1000 万ノード超過タイムアウト -> 改良版は高速証明）
        const Position pos_6b6a =
            load("g2k1+P+P+P+L/1p7/+Rn2ppppp/2+Psg3+R/+b+nL2+p3/1P3ssP1/2P1+Ps2N/4+P1P1L/+B5G1g b Nlp 149");
        Dfpn::SearchOptions opts_fast = solver.search_options();
        opts_fast.verify_min_length = false;
        solver.set_search_options(opts_fast);
        const auto r_6b6a = solver.solve_line(pos_6b6a, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(r_6b6a.status, Status::Mate);
        CHECK(!r_6b6a.line.empty());
        CHECK_EQ(static_cast<int>(r_6b6a.line.size()), r_6b6a.plies);
        CHECK(valid_mate_line(pos_6b6a, Color::Black, r_6b6a.line));
    }
}

TEST_CASE(dfpn_microcosmos_final_31_plies) {
    // ミクロコスモスの 1494 手目直後。遅延展開による見積もりを結論として
    // 扱わず、29 手以内の不詰と 31 手の詰み手順の両方を確認する。
    const Position pos =
        load("g2+P+P+P1+P+L/1p4k2/+Rn2ppppl/2+Psg+p+R2/+b+nL6/1PP+B1ssP1/4+Ps2N/4+P1P1L/6G1g b Np 1495");
    std::atomic_bool stop{false};
    Dfpn solver(Dfpn::TableLimits::for_memory_mb(256));
    const auto shorter = solver.solve(pos, Color::Black, 29, kAmpleMs, stop);
    CHECK_EQ(shorter.status, Status::TooLong);
    const auto mate = solver.solve_line(pos, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
    CHECK_EQ(mate.status, Status::Mate);
    CHECK(mate.exact);
    CHECK_EQ(mate.plies, 31);
    CHECK_EQ(mate.line.size(), std::size_t{31});
    CHECK(valid_mate_line(pos, Color::Black, mate.line));
}

// 統合共有置換表（UnifiedBoardTable）・盤面非更新 mate1ply・無駄合一括証明・16 スレッド並列の検証
TEST_CASE(dfpn_unified_table_mate1ply_interposition_and_parallel16) {
    // 1) UnifiedBoardTable: 優越結論・over_proof・未確定優越上下界・2バケット溢れ・O(1) クリア・並列 Seqlock
    {
        tsume_proof::UnifiedBoardTable table;
        CHECK(table.configure_buckets(32));
        const std::uint64_t b = 0xCAFEBABE12345678ULL;
        const std::uint32_t gen = table.make_estimate_gen(0);

        tsume_proof::Hand h_empty;
        tsume_proof::Hand h_p1;
        h_p1.set(0, 1);  // 歩1
        tsume_proof::Hand h_p2_g1;
        h_p2_g1.set(0, 2);
        h_p2_g1.set(4, 1);  // 歩2金1

        // 1a) 未確定見積もりの優越・劣等上下界
        table.store_estimate({b, h_p1}, 0, gen, {20, 50}, 100, 10);
        tsume_proof::UnifiedBoardTable::ProbeResult pr;
        // 優等局面 (h_p2_g1 >= h_p1): pn_ub <= 20, dn_lb >= 50
        table.probe({b, h_p2_g1}, 100, 0, gen, 0, 0, pr);
        CHECK_EQ(pr.kind, tsume_proof::UnifiedBoardTable::ProbeResult::Kind::DominatedEstimate);
        CHECK(pr.has_pn_ub && pr.pn_ub == 20);
        CHECK(pr.has_dn_lb && pr.dn_lb == 50);
        // 劣等局面 (h_empty <= h_p1): pn_lb >= 20, dn_ub <= 50
        table.probe({b, h_empty}, 100, 0, gen, 0, 0, pr);
        CHECK_EQ(pr.kind, tsume_proof::UnifiedBoardTable::ProbeResult::Kind::DominatedEstimate);
        CHECK(pr.has_pn_lb && pr.pn_lb == 20);
        CHECK(pr.has_dn_ub && pr.dn_ub == 50);

        // 1b) Proof の優越照合と残手数超過 over_proof_len 通知
        CHECK(table.store_proof({b, h_p1}, h_p1, 15, 50));
        table.probe({b, h_p2_g1}, 15, 0, gen, 0, 0, pr);
        CHECK_EQ(pr.kind, tsume_proof::UnifiedBoardTable::ProbeResult::Kind::Proof);
        CHECK_EQ(pr.aux, std::uint16_t{15});
        table.probe({b, h_p2_g1}, 13, 0, gen, 0, 0, pr);
        CHECK(pr.kind != tsume_proof::UnifiedBoardTable::ProbeResult::Kind::Proof);
        CHECK(pr.has_over_proof && pr.over_proof_len == 15);

        // 1c) 同一盤面への 8 件の非比較結論で 2 バケットオーバーフローしても全件照合できる
        table.begin_search(false);
        for (int k = 0; k < 7; ++k) {
            tsume_proof::Hand hk;
            hk.set(k, 1);
            CHECK(table.store_proof({b, hk}, hk, 5 + k, 10));
        }
        tsume_proof::Hand h_pair;
        h_pair.set(0, 2);
        CHECK(table.store_proof({b, h_pair}, h_pair, 3, 20));
        tsume_proof::Proof p_out;
        CHECK(table.find_proof({b, h_pair}, 3, p_out) && p_out.length == 3);
        for (int k = 0; k < 7; ++k) {
            tsume_proof::Hand hk;
            hk.set(k, 1);
            CHECK(table.find_proof({b, hk}, 5 + k, p_out) && p_out.length == 5 + k);
        }

        // 1d) O(1) クリアで全結論・オーバーフロー印が無効化される
        table.begin_search(false);
        CHECK(!table.find_proof({b, h_pair}, 100, p_out));

        // 1e) 8 スレッド同時読み書き Seqlock ストレステスト
        std::vector<std::thread> workers;
        const std::uint32_t stress_gen = table.make_estimate_gen(0);
        for (int tid = 0; tid < 8; ++tid) {
            workers.emplace_back([&table, tid, stress_gen]() {
                tsume_proof::Hand h;
                h.set(tid % 7, 1);
                for (std::uint64_t i = 1; i <= 3000; ++i) {
                    const std::uint64_t bk =
                        ((i & 63ULL) + 1ULL) * 0x9E3779B97F4A7C15ULL;
                    table.store_estimate({bk, h}, 0, stress_gen,
                                         {static_cast<std::uint32_t>((i % 10) + 1),
                                          static_cast<std::uint32_t>((i % 7) + 1)},
                                         i, static_cast<std::uint16_t>(i % 50));
                    if ((i & 3ULL) == 0) {
                        table.store_proof({bk, h}, h, static_cast<int>((i % 25) + 1), i);
                    } else if ((i & 3ULL) == 1) {
                        table.store_refutation({bk ^ 1ULL, h}, h, (i & 8ULL) != 0,
                                               static_cast<int>(i % 20), i);
                    }
                    tsume_proof::UnifiedBoardTable::ProbeResult r;
                    table.probe({bk, h}, 30, 0, stress_gen, 0, 0, r);
                }
            });
        }
        for (auto& th : workers) th.join();
        CHECK(table.proof_count() > 0);
        CHECK(table.refutation_count() > 0);
    }

    // 2) movegen::find_drop_mate_in_one: 全合法駒打ち 1 手詰み判定との完全一致
    {
        const char* mate1_sfens[] = {
            "4k4/9/4K4/9/9/9/9/9/9 b G 1",                  // 頭金 1 手詰み（true）
            "4k4/9/4K4/9/9/9/9/9/9 b P 1",                  // 打ち歩詰め禁止（false）
            "4k4/9/9/9/9/9/9/9/9 b G 1",                    // 紐なし頭金で玉に取られる（false）
            "3gk4/9/3P1P3/9/4R4/9/9/9/9 b G 1",             // ピンされた金が動けない頭金（true）
            "k8/9/1P7/9/9/9/9/9/9 b Rp 1",                  // 遠隔飛車打ちだが歩合で逃れ（false）
            "k8/9/1P7/9/9/9/9/9/9 b R 1",                   // 玉方持駒なしの遠隔飛車打ち（true）
            "4k4/9/4P4/9/9/9/9/4r4/4K4 b G 1",              // 攻め方玉に王手がかかっている（false）
            "4G+P+P+P+L/1pn+R5/1n2ppppp/2S1g3+R/1+nk2+p3/1P3ssP1/2P1+Ps2N/4+P1P1L/+B5G1g b BP2lp 165",
        };
        for (const char* sfen : mate1_sfens) {
            Position pos = load(sfen);
            CompactMove found{};
            const bool fast = movegen::find_drop_mate_in_one(pos, found);

            // 総当たり検証: 合法な駒打ち王手のうち 1 手詰みがあるか
            MoveList checks;
            movegen::generate_moves<GenType::Checks>(pos, checks);
            bool brute = false;
            for (const CompactMove mv : checks) {
                if (!mv.is_drop()) continue;
                StateInfo st;
                pos.do_move(mv, st);
                const bool mated = !pos.has_legal_move() && pos.is_in_check(pos.side_to_move());
                pos.undo_move(mv);
                if (mated) {
                    brute = true;
                    break;
                }
            }
            CHECK_MSG(fast == brute, sfen);
            if (fast) {
                CHECK_MSG(found.is_drop() && pos.is_legal_move(found), sfen);
                StateInfo st;
                pos.do_move(found, st);
                CHECK_MSG(!pos.has_legal_move() && pos.is_in_check(pos.side_to_move()), sfen);
                pos.undo_move(found);
            }
        }
    }

    // 3) 無駄合の一括証明（遠隔王手＋複数合駒持駒＋D[p]==1 境界＋攻め方玉あり）の健全性
    {
        std::atomic_bool stop{false};
        Dfpn solver(Dfpn::TableLimits::for_memory_mb(64));

        // 遠隔飛車王手に玉方が金・銀・桂・香・歩を持つ複数段の無駄合局面（5d/5c/5b すべてで一括証明が動作）
        const Position useless_inter = load("3lkl3/9/3G1G3/9/3R5/9/9/9/9 b gsnl2p 1");
        const auto r_ui = solver.solve_line(useless_inter, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(r_ui.status, Status::Mate);
        CHECK(r_ui.exact);
        CHECK(valid_mate_line(useless_inter, Color::Black, r_ui.line));
        // 玉方が無駄合で最大 3 回（5d, 5c, 5b）粘っても最短 7 手詰みと完全一致すること
        TsumeSearch iter_check;
        const TsumeResult iter_ui = iter_check.solve(useless_inter, Color::Black, 15, kAmpleMs, stop, 1);
        CHECK_EQ(iter_ui.status, TsumeStatus::Mate);
        CHECK_EQ(r_ui.plies, iter_ui.plies);

        // 攻め方玉が盤上にある場合の合駒反王手局面でも誤判定しないこと
        const Position counter_chk = load("4k4/9/3P1P3/9/9/4R4/9/9/4K4 b Gr 1");
        const auto r_cc = solver.solve_line(counter_chk, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        if (r_cc.status == Status::Mate) {
            CHECK(valid_mate_line(counter_chk, Color::Black, r_cc.line));
        }
    }

    // 4) 16 スレッド並列 df-pn（kMaxThreads > 8）＋並列局所短縮の整合性
    {
        CHECK(TsumeParallelDfpnSearch::kMaxThreads >= 16);
        CHECK_EQ(tsume_dfpn_thread_count(16), 16);
        std::atomic_bool stop{false};
        const auto lim = Dfpn::TableLimits::for_memory_mb(128);
        const auto pool16 = make_parallel(16, TsumeParallelDfpnSearch::ParallelOptions{}, lim);
        CHECK_EQ(pool16->thread_count(), 16);

        const Position p31 = load(kMate31.sfen);
        const auto r31 = pool16->solve_line(p31, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(r31.status, Status::Mate);
        CHECK(r31.exact);
        CHECK_EQ(r31.plies, 31);
        CHECK(valid_mate_line(p31, Color::Black, r31.line));

        const Position p21 =
            load("4G+P+P+P+L/1pn+R5/1n2ppppp/2S1g3+R/1+nk2+p3/1P3ssP1/2P1+Ps2N/4+P1P1L/+B5G1g b BP2lp 165");
        const auto r21 = pool16->solve_line(p21, Color::Black, Dfpn::kNoPlyLimit, kAmpleMs, stop);
        CHECK_EQ(r21.status, Status::Mate);
        CHECK(r21.exact);
        CHECK_EQ(r21.plies, 21);
        CHECK(valid_mate_line(p21, Color::Black, r21.line));
    }
}

// KomoringHeights 互換: PvInterval 定期途中ログ（ロックフリー PV 抽出・ScoreCalculation・PvInterval=0 抑止）
TEST_CASE(tsume_live_progress_pv_and_score_calculation) {
    std::atomic_bool stop{false};
    const auto pool = shared_tsume_dfpn_pool();
    const Position hard = load(kMate31Hard);

    // 1) Ponanza スコア＋ロックフリー途中 PV が合法手列として出力されること
    {
        TsumeSolveOptions opts;
        opts.progress_interval_ms = 80;
        opts.score_calculation = TsumeScoreCalculation::Ponanza;
        std::vector<TsumeProgressInfo> updates;
        opts.progress_cb = [&](const TsumeProgressInfo& info) { updates.push_back(info); };
        const TsumeSolution sol = solve_tsume_ex(hard, 450, stop, 2, opts, pool.get());
        CHECK(sol.status == TsumeSolution::Status::Unknown ||
              sol.status == TsumeSolution::Status::Mate);
        bool saw_live_pv = false;
        bool saw_score = false;
        for (const TsumeProgressInfo& info : updates) {
            if (!info.pv.empty()) {
                saw_live_pv = true;
                CHECK(info.currmove.is_valid());
                CHECK_EQ(usi(hard, info.currmove), usi(hard, info.pv.front()));
                // 抽出した途中 PV の全手が合法手であること
                Position replay = hard;
                std::deque<StateInfo> sts;
                for (const Move& mv : info.pv) {
                    const CompactMove cm = CompactMove::from_move(mv);
                    CHECK(replay.is_legal_move(cm));
                    replay.do_move(cm, sts.emplace_back());
                }
            }
            if (info.has_score_cp || info.has_mate) {
                saw_score = true;
                if (info.has_score_cp) {
                    CHECK(info.score_cp >= -30000 && info.score_cp <= 30000);
                }
            }
        }
        CHECK(saw_live_pv);
        CHECK(saw_score);
    }

    // 2) ScoreCalculation::None では未確定時の score cp が出力されないこと
    {
        TsumeSolveOptions opts;
        opts.progress_interval_ms = 80;
        opts.score_calculation = TsumeScoreCalculation::None;
        std::vector<TsumeProgressInfo> updates;
        opts.progress_cb = [&](const TsumeProgressInfo& info) { updates.push_back(info); };
        solve_tsume_ex(hard, 250, stop, 2, opts, pool.get());
        for (const TsumeProgressInfo& info : updates) {
            CHECK(!info.has_score_cp);
        }
    }

    // 3) progress_interval_ms == 0（PvInterval=0）では定期進捗スレッドが動かないこと
    {
        TsumeSolveOptions opts;
        opts.progress_interval_ms = 0;
        std::vector<TsumeProgressInfo> updates;
        opts.progress_cb = [&](const TsumeProgressInfo& info) { updates.push_back(info); };
        solve_tsume_ex(hard, 250, stop, 2, opts, pool.get());
        CHECK(updates.size() <= std::size_t{1});
    }
}

}  // namespace

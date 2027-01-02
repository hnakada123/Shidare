// Position の合法手生成・王手生成・make/unmake を、独立した単純な参照実装と突き合わせる。

#include "position.h"
#include "search_see.h"
#include "test_support.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <limits>
#include <string>
#include <vector>

using namespace shogi;

namespace {

// 盤面配列だけを使う遅い攻撃判定（探索本体とは独立した参照実装）
bool reference_attacks(const Position& position, int from, int target) {
    const int piece = position.piece_at(from);
    if (piece == 0) return false;
    const Color color = piece_color(piece);
    const PieceType type = piece_type(piece);
    const int sign = color == Color::Black ? 1 : -1;
    const int dr = square_row(target) - square_row(from);
    const int dc = square_col(target) - square_col(from);

    const auto step = [&](std::initializer_list<std::pair<int, int>> deltas) {
        for (const auto& delta : deltas) {
            if (dr == delta.first * sign && dc == delta.second * sign) return true;
        }
        return false;
    };
    const auto slide = [&](std::initializer_list<std::pair<int, int>> deltas) {
        for (const auto& delta : deltas) {
            int row = square_row(from) + delta.first * sign;
            int col = square_col(from) + delta.second * sign;
            while (is_on_board(row, col)) {
                const int square = make_square(row, col);
                if (square == target) return true;
                if (position.piece_at(square) != 0) break;
                row += delta.first * sign;
                col += delta.second * sign;
            }
        }
        return false;
    };
    const std::initializer_list<std::pair<int, int>> gold = {{-1, -1}, {-1, 0}, {-1, 1},
                                                             {0, -1},  {0, 1},  {1, 0}};
    switch (type) {
        case PieceType::Pawn: return step({{-1, 0}});
        case PieceType::Lance: return slide({{-1, 0}});
        case PieceType::Knight: return step({{-2, -1}, {-2, 1}});
        case PieceType::Silver: return step({{-1, -1}, {-1, 0}, {-1, 1}, {1, -1}, {1, 1}});
        case PieceType::Gold:
        case PieceType::ProPawn:
        case PieceType::ProLance:
        case PieceType::ProKnight:
        case PieceType::ProSilver: return step(gold);
        case PieceType::Bishop: return slide({{-1, -1}, {-1, 1}, {1, -1}, {1, 1}});
        case PieceType::Rook: return slide({{-1, 0}, {1, 0}, {0, -1}, {0, 1}});
        case PieceType::King: return std::max(std::abs(dr), std::abs(dc)) == 1;
        case PieceType::Horse:
            return slide({{-1, -1}, {-1, 1}, {1, -1}, {1, 1}}) ||
                   step({{-1, 0}, {1, 0}, {0, -1}, {0, 1}});
        case PieceType::Dragon:
            return slide({{-1, 0}, {1, 0}, {0, -1}, {0, 1}}) ||
                   step({{-1, -1}, {-1, 1}, {1, -1}, {1, 1}});
        default: return false;
    }
}

bool reference_square_attacked(const Position& position, int square, Color by) {
    for (int from = 0; from < kSquareCount; ++from) {
        const int piece = position.piece_at(from);
        if (piece != 0 && piece_color(piece) == by && reference_attacks(position, from, square)) {
            return true;
        }
    }
    return false;
}

bool reference_in_check(const Position& position, Color color) {
    const int king = position.find_king(color);
    return king >= 0 && reference_square_attacked(position, king, opposite(color));
}

std::string describe(const Position& position, const Move& move) {
    return position.to_sfen() + " " + position.move_to_usi(move);
}

std::string move_list(const Position& position, const std::vector<Move>& moves) {
    std::string text;
    for (const Move& move : moves) text += position.move_to_usi(move) + " ";
    return text;
}

// 1 局面について生成器の性質を検証する
void verify_position(const Position& position) {
    const Color mover = position.side_to_move();
    const Color enemy = opposite(mover);
    const std::vector<Move> legal = position.generate_legal_moves();
    CHECK_MSG(position.has_legal_move() == !legal.empty(), position.to_sfen());
    CHECK_MSG(position.is_in_check(mover) == reference_in_check(position, mover), position.to_sfen());

    std::vector<Move> buffer;
    position.generate_legal_moves(buffer);
    CHECK_MSG(buffer.size() == legal.size() &&
                  std::equal(buffer.begin(), buffer.end(), legal.begin()),
              position.to_sfen());

    // Tactical + Quiet must match an exact partition of legal moves.
    std::vector<Move> tactical;
    std::vector<Move> quiet;
    position.generate_quiescence_moves(tactical);
    position.generate_quiet_moves(quiet);
    const bool mover_in_check = position.is_in_check(mover);
    std::vector<Move> exp_tactical;
    std::vector<Move> exp_quiet;
    for (const Move& m : legal) {
        if (mover_in_check || position.piece_at(m.to) != 0 || m.promote) exp_tactical.push_back(m);
        else exp_quiet.push_back(m);
    }
    CHECK_MSG(tactical.size() == exp_tactical.size() &&
                  std::equal(tactical.begin(), tactical.end(), exp_tactical.begin()),
              position.to_sfen() + " tactical mismatch");
    CHECK_MSG(quiet.size() == exp_quiet.size() &&
                  std::equal(quiet.begin(), quiet.end(), exp_quiet.begin()),
              position.to_sfen() + " quiet mismatch");

    // Single-candidate validation must agree with the complete generated list,
    // including malformed encodings and alterations that may remain legal.
    std::uint64_t candidate_seed = position.position_key();
    const auto random_candidate = [&]() {
        candidate_seed = candidate_seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<unsigned>(candidate_seed >> 32);
    };
    for (int attempt = 0; attempt < 24; ++attempt) {
        Move candidate;
        if (attempt % 2 == 0 && !legal.empty()) {
            candidate = legal[random_candidate() % legal.size()];
            switch (random_candidate() % 5) {
                case 0: candidate.from = static_cast<int>(random_candidate() % 85) - 2; break;
                case 1: candidate.to = static_cast<int>(random_candidate() % 85) - 2; break;
                case 2: candidate.piece = static_cast<PieceType>(static_cast<int>(random_candidate() % 18) - 1); break;
                case 3: candidate.promote = !candidate.promote; break;
                default: candidate.drop = !candidate.drop; break;
            }
        } else {
            candidate = Move{static_cast<int>(random_candidate() % 85) - 2,
                             static_cast<int>(random_candidate() % 85) - 2,
                             static_cast<PieceType>(static_cast<int>(random_candidate() % 18) - 1),
                             random_candidate() % 2 != 0, random_candidate() % 2 != 0};
        }
        const bool expected = std::any_of(legal.begin(), legal.end(), [&](const Move& move) {
            return candidate == move;
        });
        CHECK_MSG(position.is_legal_move(candidate) == expected,
                  position.to_sfen() + " from=" + std::to_string(candidate.from) +
                  " to=" + std::to_string(candidate.to) + " type=" +
                  std::to_string(static_cast<int>(candidate.piece)));
    }

    // 合法手を指した後で自玉が取られないこと、make/unmake が局面を完全に戻すこと
    std::vector<Move> reference_checks;
    Position::CheckInfo fast_check_info;
    position.prepare_check_info(fast_check_info);
    const std::string before = position.to_sfen();
    for (const Move& move : legal) {
        CHECK_MSG(position.is_legal_move(move), describe(position, move));
        Position work = position;
        const std::uint64_t key = work.position_key();
        MoveUndo undo;
        work.make_move(move, undo);
        CHECK_MSG(!reference_in_check(work, mover), describe(position, move));
        CHECK_MSG(work.side_to_move() == enemy, describe(position, move));
        const bool gives_check = reference_in_check(work, enemy);
        CHECK_MSG(position.gives_check(move) == gives_check, describe(position, move));
        CHECK_MSG(position.gives_check(move, fast_check_info) == gives_check, describe(position, move));
        if (gives_check) reference_checks.push_back(move);
        // do_move と同じ局面になること
        Position copied = position;
        copied.do_move(move);
        CHECK_MSG(copied.position_key() == work.position_key(), describe(position, move));
        CHECK_MSG(copied.to_sfen() == work.to_sfen(), describe(position, move));
        work.unmake_move(move, undo);
        CHECK_MSG(work.position_key() == key, describe(position, move));
        CHECK_MSG(work.to_sfen() == before, describe(position, move));
        bool same_board = true;
        for (int square = 0; square < kSquareCount; ++square) {
            same_board = same_board && work.piece_at(square) == position.piece_at(square);
        }
        CHECK_MSG(same_board, describe(position, move));
    }

    // 王手生成は「合法手のうち王手になるもの」と一致し、順序も同じ
    std::vector<Move> checks = position.generate_checking_moves();
    CHECK_MSG(checks.size() == reference_checks.size() &&
                  std::equal(checks.begin(), checks.end(), reference_checks.begin()),
              position.to_sfen() + "\n  got: " + move_list(position, checks) +
                  "\n  ref: " + move_list(position, reference_checks));
    position.generate_checking_moves(buffer);
    CHECK_MSG(buffer.size() == checks.size() &&
                  std::equal(buffer.begin(), buffer.end(), checks.begin()),
              position.to_sfen());
}

struct RandomPositions {
    std::mt19937_64 rng{20260925};

    int random_int(int upper) {  // [0, upper)
        return static_cast<int>(rng() % static_cast<std::uint64_t>(upper));
    }

    // 詰将棋風のランダム局面（攻方玉は省略することがある）
    std::string tsume_like() {
        std::array<int, kSquareCount> board{};
        const int defender_king = random_int(kSquareCount);
        board[defender_king] = encode_piece(Color::White, PieceType::King);
        if (random_int(3) == 0) {
            int square = random_int(kSquareCount);
            while (board[square] != 0) square = random_int(kSquareCount);
            board[square] = encode_piece(Color::Black, PieceType::King);
        }
        std::array<int, 8> remaining = {0, 18, 4, 4, 4, 4, 2, 2};
        const int pieces = 1 + random_int(10);
        for (int i = 0; i < pieces; ++i) {
            const int type_index = 1 + random_int(7);
            if (remaining[type_index] == 0) continue;
            int square = random_int(kSquareCount);
            if (board[square] != 0) continue;
            const Color color = random_int(3) == 0 ? Color::White : Color::Black;
            PieceType type = static_cast<PieceType>(type_index);
            const int row = square_row(square);
            if (must_promote(type, color, row) || (can_promote(type) && random_int(3) == 0)) {
                type = promote(type);
            }
            board[square] = encode_piece(color, type);
            --remaining[type_index];
        }
        std::string sfen;
        for (int row = 0; row < kBoardSize; ++row) {
            int empty = 0;
            for (int col = 0; col < kBoardSize; ++col) {
                const int piece = board[make_square(row, col)];
                if (piece == 0) {
                    ++empty;
                    continue;
                }
                if (empty > 0) sfen += static_cast<char>('0' + empty);
                empty = 0;
                const PieceType type = piece_type(piece);
                if (is_promoted(type)) sfen += '+';
                char letter = piece_letter(type);
                if (piece_color(piece) == Color::White) {
                    letter = static_cast<char>(letter - 'A' + 'a');
                }
                sfen += letter;
            }
            if (empty > 0) sfen += static_cast<char>('0' + empty);
            if (row + 1 < kBoardSize) sfen += '/';
        }
        sfen += random_int(4) == 0 ? " w " : " b ";
        std::string hands;
        static constexpr char kLetters[] = {'\0', 'P', 'L', 'N', 'S', 'G', 'B', 'R'};
        for (int type_index = 1; type_index < 8; ++type_index) {
            const int total = remaining[type_index];
            const int black = random_int(total + 1);
            const int white = random_int(total - black + 1);
            if (black > 0) {
                if (black > 1) hands += std::to_string(black);
                hands += kLetters[type_index];
            }
            if (white > 0) {
                if (white > 1) hands += std::to_string(white);
                hands += static_cast<char>(kLetters[type_index] - 'A' + 'a');
            }
        }
        sfen += hands.empty() ? "-" : hands;
        sfen += " 1";
        return sfen;
    }
};

TEST_CASE(position_check_origins_and_contact_evasions) {
    // 王手は盤面走査、王手中の全合法手は従来の Tactical 生成と順序まで照合する。
    for (const char* sfen : {
             "4k4/9/9/3L5/9/9/9/9/9 b - 1",          // 6d6b+ は成って初めて王手
             "9/9/9/9/9/5l3/9/9/4K4 w - 1",          // 後手からの成り王手
             "4k4/9/9/9/4B4/9/9/4R4/9 b - 1",        // 角を遠くへ動かす開き王手
             "3skg2R/3gP4/9/9/9/9/9/9/9 w p 1",     // 複数の取り手とピンされた金
             "4k4/9/3N5/9/9/9/9/9/9 w g 1",         // 桂王手に合駒は不可
         }) {
        Position pos;
        CHECK(pos.set_sfen(sfen, true));
        verify_position(pos);
    }
}

TEST_CASE(position_random_positions) {
    RandomPositions generator;
    int verified = 0;
    for (int i = 0; i < 1500; ++i) {
        Position position;
        if (!position.set_sfen(generator.tsume_like(), true)) continue;
        // ランダムに数手進めながら検証し、王手・応手・成りを含む局面を幅広く通す
        for (int ply = 0; ply < 4; ++ply) {
            verify_position(position);
            ++verified;
            const auto moves = position.generate_legal_moves();
            if (moves.empty()) break;
            // 王手がかけられるときは高確率で王手を選び、詰み探索に近い局面を作る
            const auto checks = position.generate_checking_moves();
            const Move& move = (!checks.empty() && generator.random_int(4) != 0)
                                   ? checks[static_cast<std::size_t>(
                                         generator.random_int(static_cast<int>(checks.size())))]
                                   : moves[static_cast<std::size_t>(
                                         generator.random_int(static_cast<int>(moves.size())))];
            position.do_move(move);
        }
    }
    CHECK(verified > 3000);
}

TEST_CASE(position_startpos_playouts) {
    std::mt19937_64 rng{7};
    for (int game = 0; game < 40; ++game) {
        Position position;
        position.set_startpos();
        for (int ply = 0; ply < 60; ++ply) {
            verify_position(position);
            const auto moves = position.generate_legal_moves();
            if (moves.empty()) break;
            position.do_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
        }
    }
}

std::uint64_t perft(Position& position, int depth) {
    std::vector<Move> moves;
    position.generate_legal_moves(moves);
    if (depth == 1) return moves.size();
    std::uint64_t nodes = 0;
    for (const Move& move : moves) {
        MoveUndo undo;
        position.make_move(move, undo);
        nodes += perft(position, depth - 1);
        position.unmake_move(move, undo);
    }
    return nodes;
}

TEST_CASE(position_perft) {
    Position position;
    position.set_startpos();
    CHECK_EQ(perft(position, 1), 30);
    CHECK_EQ(perft(position, 2), 900);
    CHECK_EQ(perft(position, 3), 25470);
    CHECK_EQ(perft(position, 4), 719731);
    CHECK(position.set_sfen(kStartposSfen));
    CHECK(position.apply_usi_move("7g7f") && position.apply_usi_move("3c3d") &&
          position.apply_usi_move("8h2b+") && position.apply_usi_move("3a2b") &&
          position.apply_usi_move("2g2f"));
    CHECK_EQ(perft(position, 3), 277202);
    CHECK(position.set_sfen("4k4/9/9/9/4R4/9/9/9/4K4 w G2P 1"));
    CHECK_EQ(perft(position, 3), 2702);
}

TEST_CASE(position_sfen_move_number_limit) {
    // 手数は以後の着手・探索で足しても int があふれない範囲に限る（巨大な手数での符号付きオーバーフロー防止）。
    const std::string board = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - ";
    Position position;
    CHECK(position.set_sfen(board + std::to_string(kMaxSfenMoveNumber)));
    CHECK(position.apply_usi_move("7g7f"));
    CHECK_EQ(position.ply_count(), kMaxSfenMoveNumber);
    CHECK(position.to_sfen().size() > board.size());
    for (const std::string& number : {std::to_string(kMaxSfenMoveNumber + 1),
                                      std::to_string(std::numeric_limits<int>::max()),
                                      std::string("99999999999999999999")}) {
        CHECK_MSG(!position.set_sfen(board + number), number);
        CHECK_MSG(!position.set_sfen(board + number, true), number);
    }
}

TEST_CASE(position_special_rules) {
    Position position;
    // 打ち歩詰め: 1b に歩を打つと詰みなので合法手に含まれない
    CHECK(position.set_sfen("8k/6G2/7G1/9/9/9/9/9/9 b PR 1", true));
    CHECK(!position.is_legal_move(Move{-1, make_square(1, 8), PieceType::Pawn, false, true}));
    for (const Move& move : position.generate_legal_moves()) {
        CHECK_MSG(position.move_to_usi(move) != "P*1b", "pawn drop mate must be excluded");
    }
    bool rook_drop = false;
    for (const Move& move : position.generate_checking_moves()) {
        CHECK_MSG(position.move_to_usi(move) != "P*1b", "pawn drop mate must be excluded");
        if (position.move_to_usi(move) == "R*1b") rook_drop = true;
    }
    CHECK(rook_drop);
    verify_position(position);

    // 手番でない側の玉に元から王手がかかった不正局面で、その王手の線を歩で塞ぐ手は打ち歩詰めではない
    // （打った後は王手がかかっていない。以前は王手駒が無いまま has_evasion が lsb() を読み、盤の外を読んだ）
    CHECK(position.set_sfen("7gk/7s1/9/9/8R/9/9/9/9 b P 1", true));
    bool blocking_drop = false;
    for (const Move& move : position.generate_legal_moves()) {
        if (position.move_to_usi(move) == "P*1c") blocking_drop = true;
    }
    CHECK_MSG(blocking_drop, "a pawn drop that blocks an existing check is not a pawn drop mate");

    // 二歩と行き所のない駒の打ち
    CHECK(position.set_sfen("k8/9/9/9/9/9/4P4/9/K8 b PLN 1"));
    for (const Move& move : position.generate_legal_moves()) {
        if (!move.drop) continue;
        const std::string usi = position.move_to_usi(move);
        CHECK_MSG(!(move.piece == PieceType::Pawn && square_col(move.to) == 4), usi);
        CHECK_MSG(!(move.piece == PieceType::Pawn && square_row(move.to) == 0), usi);
        CHECK_MSG(!(move.piece == PieceType::Lance && square_row(move.to) == 0), usi);
        CHECK_MSG(!(move.piece == PieceType::Knight && square_row(move.to) <= 1), usi);
    }
    verify_position(position);

    // 両王手は玉を動かすしかない
    CHECK(position.set_sfen("4k4/9/9/9/4R4/9/9/1B7/4K4 w - 1"));
    CHECK(position.is_in_check(Color::White));
    verify_position(position);

    // 玉のない攻方（詰将棋）でも生成できる
    CHECK(position.set_sfen("9/9/9/9/9/9/7+S1/5G2k/9 b RSr2b3g2s4n4l18p 1", true));
    verify_position(position);
    CHECK(!position.generate_checking_moves().empty());

    // 相手玉がない局面では王手は生成されない
    CHECK(position.set_sfen("9/9/9/9/9/9/9/9/K8 b R 1", true));
    CHECK(position.generate_checking_moves().empty());
}

Move find_test_move(const Position& position, const std::string& text) {
    if (const auto move = position.parse_usi_move(text)) return *move;
    CHECK_MSG(false, "missing legal move " + text + " in " + position.to_sfen());
    return {};
}

// Independent slow SEE oracle: select legal least-valued captures using the
// complete move generator, with full make_move updates instead of attack masks.
int reference_exchange(Position position, const Move& first) {
    const auto capture_cost = [](PieceType type) {
        return piece_value(type) + piece_value(unpromote(type));
    };
    const auto gain = [&](const Move& move) {
        const int captured = position.piece_at(move.to);
        return (captured == 0 ? 0 : capture_cost(piece_type(captured))) +
               (move.promote ? piece_value(promote(move.piece)) - piece_value(move.piece) : 0);
    };
    std::array<int, 64> gains{};
    gains[0] = gain(first);
    MoveUndo undo;
    position.make_move(first, undo);
    int depth = 0;
    while (piece_type(position.piece_at(first.to)) != PieceType::King && depth < 63) {
        Move chosen;
        int cheapest = kInfinity + 1;
        for (const Move& move : position.generate_legal_moves()) {
            if (move.drop || move.to != first.to) continue;
            const int cost = move.piece == PieceType::King ? kInfinity : capture_cost(move.piece);
            if (cost < cheapest || (cost == cheapest && move.from < chosen.from) ||
                (move.from == chosen.from && move.promote)) {
                chosen = move;
                cheapest = cost;
            }
        }
        if (!chosen.is_valid()) break;
        const int value = gain(chosen);
        ++depth;
        gains[depth] = value - gains[depth - 1];
        position.make_move(chosen, undo);
    }
    while (depth > 0) {
        gains[depth - 1] = -std::max(-gains[depth - 1], gains[depth]);
        --depth;
    }
    return gains[0];
}

TEST_CASE(position_single_move_validation) {
    Position position;
    const auto legal = position.generate_legal_moves();
    const auto expected = [&](const Move& candidate) {
        return std::any_of(legal.begin(), legal.end(), [&](const Move& move) {
            return candidate == move;
        });
    };
    for (int from = 0; from < kSquareCount; ++from) {
        const int piece = position.piece_at(from);
        if (!piece) continue;
        for (int to = 0; to < kSquareCount; ++to) {
            for (bool promote : {false, true}) {
                const Move candidate{from, to, piece_type(piece), promote, false};
                CHECK_EQ(position.is_legal_move(candidate), expected(candidate));
            }
        }
    }
    const Move normal = find_test_move(position, "7g7f");
    for (int invalid : {std::numeric_limits<int>::min(), -2, 81, 82, std::numeric_limits<int>::max()}) {
        Move candidate = normal;
        candidate.from = invalid;
        CHECK(!position.is_legal_move(candidate));
        candidate = normal;
        candidate.to = invalid;
        CHECK(!position.is_legal_move(candidate));
        candidate = normal;
        candidate.piece = static_cast<PieceType>(invalid);
        CHECK(!position.is_legal_move(candidate));
    }
    CHECK(!position.is_legal_move(Move{}));
    // A correctly located pawn cannot claim to be another type or to promote
    // outside the promotion zone, and a drop must have the canonical from=-1.
    Move altered = normal;
    altered.piece = PieceType::Rook;
    CHECK(!position.is_legal_move(altered));
    altered = normal;
    altered.promote = true;
    CHECK(!position.is_legal_move(altered));
    CHECK(position.set_sfen("8k/9/9/9/9/9/9/9/K8 b P 1"));
    const Move drop{-1, make_square(4, 4), PieceType::Pawn, false, true};
    CHECK(position.is_legal_move(drop));
    altered = drop;
    altered.from = 0;
    CHECK(!position.is_legal_move(altered));
    altered = drop;
    altered.piece = PieceType::King;
    CHECK(!position.is_legal_move(altered));
    altered = drop;
    altered.promote = true;
    CHECK(!position.is_legal_move(altered));
}

TEST_CASE(position_static_exchange) {
    struct Case { const char* sfen; const char* move; int expected; };
    const Case cases[] = {
        // Promotion plus the captured piece in hand turns this apparent loss into a gain.
        {"8k/5g3/4l4/4P4/9/9/9/9/K8 b - 1", "5d5c+", 400},
        // The silver on 5c cannot recapture: it is pinned against its king by the rook.
        {"4k4/9/4s4/5p3/6B2/9/9/9/K3R4 b - 1", "3e4d", 200},
        // Capturing a promoted pawn adds a pawn, not a gold, to the hand.
        {"8k/9/9/4+p4/4S4/9/9/9/K8 b - 1", "5e5d", 650},
        // Legal king recaptures count, but capturing onto a protected square does not.
        {"9/9/4k4/4p4/4R4/9/9/9/K8 b - 1", "5e5d", -1800},
        {"9/9/4k4/4p4/4R4/9/7B1/9/K8 b - 1", "5e5d", 200},
        // Quiet moves and drops must also account for losing the landing piece.
        {"8k/9/9/9/4r4/9/9/9/K8 b G 1", "G*5f", -1100},
    };
    for (const auto& c : cases) {
        Position position;
        CHECK(position.set_sfen(c.sfen));
        const Move move = find_test_move(position, c.move);
        CHECK_MSG(static_exchange_eval(position, move) == c.expected,
                  std::string(c.sfen) + " " + c.move + " actual=" +
                      std::to_string(static_exchange_eval(position, move)));
    }
}

TEST_CASE(position_exchange_playouts) {
    std::mt19937 rng(435);
    for (int game = 0; game < 4; ++game) {
        Position position;
        for (int ply = 0; ply < 160; ++ply) {
            const auto moves = position.generate_legal_moves();
            if (moves.empty()) break;
            for (const auto& move : moves) {
                if (position.piece_at(move.to) == 0 && !move.promote) continue;
                const int see = static_exchange_eval(position, move);
                CHECK_MSG(see == reference_exchange(position, move),
                          position.to_sfen() + " " + position.move_to_usi(move));
                CHECK_MSG(see_ge(position, move, see), position.move_to_usi(move));
                CHECK_MSG(!see_ge(position, move, see + 1), position.move_to_usi(move));
                CHECK_MSG(see_ge(position, move, see - 1), position.move_to_usi(move));
            }
            position.do_move(moves[rng() % moves.size()]);
        }
    }
}

TEST_CASE(position_search_history) {
    Position game;
    const std::array<std::string, 4> cycle = {"5i5h", "5a5b", "5h5i", "5b5a"};
    for (int i = 0; i < 8; ++i) CHECK(game.apply_usi_move(cycle[i % 4]));
    Position search = game;
    const auto original = search.to_sfen();
    const auto original_key = search.transposition_key();
    std::array<MoveUndo, 4> undos;
    std::array<Move, 4> moves;
    Position saved;
    for (int i = 0; i < 4; ++i) {
        moves[i] = find_test_move(search, cycle[i]);
        search.make_search_move(moves[i], undos[i]);
        CHECK(game.apply_usi_move(cycle[i]));
        CHECK_EQ(search.to_sfen(), game.to_sfen());
        CHECK_EQ(search.transposition_key(), game.transposition_key());
        CHECK_EQ(search.terminal_status().outcome, game.terminal_status().outcome);
        // A copied position can be made independent before the stack is unwound.
        if (i == 2) { saved = search; CHECK(saved.apply_usi_move(cycle[3])); }
    }
    CHECK_EQ(search.terminal_status().reason, TerminalReason::Repetition);
    for (int i = 3; i >= 0; --i) search.unmake_search_move(moves[i], undos[i]);
    CHECK_EQ(search.to_sfen(), original);
    CHECK_EQ(search.transposition_key(), original_key);
    CHECK(!search.terminal_status().is_terminal());
    CHECK_EQ(saved.terminal_status().reason, TerminalReason::Repetition);
    CHECK_EQ(saved.transposition_key(), game.transposition_key());

    // Same board and same SFEN move count, but different repetition histories.
    Position fresh;
    CHECK(fresh.set_sfen(search.to_sfen()));
    CHECK_EQ(fresh.position_key(), search.position_key());
    CHECK(fresh.transposition_key() != search.transposition_key());
    auto rules = fresh.rules();
    const auto before_rules = fresh.transposition_key();
    rules.max_moves_to_draw += 1;
    fresh.set_rules(rules);
    CHECK(fresh.transposition_key() != before_rules);

    // Null moves do not count as actual moves and cannot reuse game repetition history.
    search.make_search_null_move();
    search.make_search_null_move();
    CHECK_EQ(search.to_sfen(), original);
    CHECK(search.transposition_key() != original_key);
    for (int i = 0; i < 4; ++i) {
        moves[i] = find_test_move(search, cycle[i]);
        search.make_search_move(moves[i], undos[i]);
    }
    CHECK(!search.terminal_status().is_terminal());
    for (int i = 3; i >= 0; --i) search.unmake_search_move(moves[i], undos[i]);
    search.unmake_search_null_move();
    search.unmake_search_null_move();
    CHECK_EQ(search.transposition_key(), original_key);
    CHECK_EQ(search.to_sfen(), original);

    std::vector<Move> buffer;
    search.generate_search_legal_moves(buffer);
    const auto legal = search.generate_search_legal_moves();
    CHECK(buffer.size() == legal.size() &&
          std::equal(buffer.begin(), buffer.end(), legal.begin()));
    search.generate_quiescence_moves(buffer);
    const auto tactical = search.generate_quiescence_moves();
    CHECK(buffer.size() == tactical.size() &&
          std::equal(buffer.begin(), buffer.end(), tactical.begin()));
}

TEST_CASE(position_repetition_filter) {
    // 過去の局面キーの要約で走査を省いても、毎回すべて遡る判定と結果が変わらないことを確かめる。
    const auto appeared_before = [](const Position& position) {
        const StateInfo* const now = position.state();
        if (!now->has_history_entry || now->plies_from_null < 4) return false;
        const StateInfo* p = now;
        while (!p->null_boundary) {
            const StateInfo* const reply = p->previous;
            if (reply == nullptr || !reply->has_history_entry || reply->null_boundary) break;
            p = reply->previous;
            if (p == nullptr || !p->has_history_entry) break;
            if (p->position_key == now->position_key) return true;
        }
        return false;
    };
    std::mt19937 rng(20261227);
    int repeated_count = 0;
    std::vector<StateInfo> states(160);
    for (int game = 0; game < 60; ++game) {
        Position position;
        CHECK(position.set_sfen(game % 2 == 0 ? "4k4/9/9/9/9/9/9/9/4K4 b - 1"
                                              : "4k4/4r4/9/9/9/9/9/4R4/4K4 b - 1"));
        const int game_plies = static_cast<int>(rng() % 120);
        std::size_t depth = 0;
        for (int ply = 0; ply < 240 && depth < states.size(); ++ply) {
            const auto moves = position.generate_legal_moves();
            if (moves.empty()) break;
            // 前半は対局の手順、後半は探索の手順として積み、ときどき null move をはさむ。
            if (ply < game_plies) {
                CHECK(position.do_move(moves[rng() % moves.size()]));
            } else if (rng() % 16 == 0 && !position.side_to_move_in_check()) {
                position.do_null_move(states[depth++]);
            } else {
                position.do_move(CompactMove::from_move(moves[rng() % moves.size()]), states[depth++]);
            }
            bool repeated = false;
            position.search_terminal_status(static_cast<int>(depth), repeated);
            const bool expected = appeared_before(position);
            CHECK_EQ(repeated, expected);
            repeated_count += expected ? 1 : 0;
            if (rng() % 32 == 0) {
                const Position copy = position;
                bool copy_repeated = false;
                copy.search_terminal_status(static_cast<int>(depth), copy_repeated);
                CHECK_EQ(copy_repeated, expected);
            }
        }
    }
    CHECK(repeated_count > 100);
}

TEST_CASE(position_perpetual_search_history) {
    struct Case {
        const char* sfen;
        std::array<const char*, 4> moves;
        TerminalOutcome outcome;
    };
    const Case cases[] = {
        {"5k3/4R4/9/9/9/9/9/9/K8 b - 1",
         {"5b4b", "4a5a", "4b5b", "5a4a"}, TerminalOutcome::Loss},
        {"5k3/5R3/9/9/9/9/9/9/K8 w - 1",
         {"4a5a", "4b5b", "5a4a", "5b4b"}, TerminalOutcome::Win},
    };
    for (const auto& c : cases) {
        Position game;
        CHECK(game.set_sfen(c.sfen));
        Position search = game;
        const auto key = search.transposition_key();
        std::array<MoveUndo, 12> undos;
        std::array<Move, 12> moves;
        for (int i = 0; i < 12; ++i) {
            moves[i] = find_test_move(search, c.moves[i % 4]);
            search.make_search_move(moves[i], undos[i]);
            CHECK(game.apply_usi_move(c.moves[i % 4]));
            CHECK_EQ(search.terminal_status().outcome, game.terminal_status().outcome);
            CHECK_EQ(search.transposition_key(), game.transposition_key());
        }
        CHECK_EQ(search.terminal_status().reason, TerminalReason::PerpetualCheck);
        CHECK_EQ(search.terminal_status().outcome, c.outcome);
        for (int i = 11; i >= 0; --i) search.unmake_search_move(moves[i], undos[i]);
        CHECK_EQ(search.transposition_key(), key);
        CHECK(!search.terminal_status().is_terminal());
    }
}

TEST_CASE(position_magic_bitboards_and_incremental_keys) {
    auto ref_ray = [](int from, int dr, int dc, const Bitboard& occ) {
        Bitboard out;
        int r = square_row(from) + dr;
        int c = square_col(from) + dc;
        while (is_on_board(r, c)) {
            const int sq = make_square(r, c);
            out.set(sq);
            if (occ.test(sq)) break;
            r += dr;
            c += dc;
        }
        return out;
    };

    Position pos;
    std::mt19937_64 rng(20261201ULL);
    for (int trial = 0; trial < 256; ++trial) {
        // Test empty, full, dense, and sparse random occupancies across all 81 squares.
        Bitboard occ;
        if (trial == 0) {
            occ = Bitboard{};
        } else if (trial == 1) {
            occ = Bitboard(~0ULL, ~0ULL);
        } else {
            std::uint64_t lo = rng();
            std::uint64_t hi = rng();
            if (trial % 3 == 0) {
                lo &= rng();
                hi &= rng();
            }
            occ = Bitboard(lo, hi);
        }
        for (int sq = 0; sq < kSquareCount; ++sq) {
            const Bitboard ref_rook = ref_ray(sq, -1, 0, occ) | ref_ray(sq, 1, 0, occ) |
                                      ref_ray(sq, 0, -1, occ) | ref_ray(sq, 0, 1, occ);
            const Bitboard ref_bishop = ref_ray(sq, -1, -1, occ) | ref_ray(sq, -1, 1, occ) |
                                        ref_ray(sq, 1, -1, occ) | ref_ray(sq, 1, 1, occ);
            const Bitboard ref_b_lance = ref_ray(sq, -1, 0, occ);
            const Bitboard ref_w_lance = ref_ray(sq, 1, 0, occ);
            CHECK_EQ(pos.attacks_from(sq, PieceType::Rook, Color::Black, occ), ref_rook);
            CHECK_EQ(pos.attacks_from(sq, PieceType::Bishop, Color::Black, occ), ref_bishop);
            CHECK_EQ(pos.attacks_from(sq, PieceType::Lance, Color::Black, occ), ref_b_lance);
            CHECK_EQ(pos.attacks_from(sq, PieceType::Lance, Color::White, occ), ref_w_lance);
        }
    }

    // Verify pawn_key() and non_pawn_key() stay identical to fresh set_sfen across make/unmake.
    Position game;
    game.set_startpos();
    std::mt19937 move_rng(9999);
    for (int ply = 0; ply < 80; ++ply) {
        const auto moves = game.generate_legal_moves();
        if (moves.empty()) break;
        const Move mv = moves[move_rng() % moves.size()];
        const auto pk_before = game.pawn_key();
        const auto nb_before = game.non_pawn_key(Color::Black);
        const auto nw_before = game.non_pawn_key(Color::White);
        MoveUndo undo;
        game.make_search_move(mv, undo);
        Position fresh;
        CHECK(fresh.set_sfen(game.to_sfen()));
        CHECK_EQ(game.pawn_key(), fresh.pawn_key());
        CHECK_EQ(game.non_pawn_key(Color::Black), fresh.non_pawn_key(Color::Black));
        CHECK_EQ(game.non_pawn_key(Color::White), fresh.non_pawn_key(Color::White));
        game.unmake_search_move(mv, undo);
        CHECK_EQ(game.pawn_key(), pk_before);
        CHECK_EQ(game.non_pawn_key(Color::Black), nb_before);
        CHECK_EQ(game.non_pawn_key(Color::White), nw_before);
        game.do_move(mv);
    }
}

TEST_CASE(position_handicap_entering_king_and_safety_guards) {
    // 二枚落ち局面（先手飛角1枚ずつ存在、後手飛角各1枚欠損 -> 駒落ちボーナス +10 点）。
    // 駒総数: 歩18(盤5+先5+後8), 香4(盤1+先3), 桂4(盤1+先3), 銀4(盤1+先1+後2), 金4(盤2+後2), 角1, 飛1。
    // 後手敵陣（7〜9段目）に後手玉 + 小駒10枚（10点）、後手持駒に金2銀2歩8（12点） -> 素点22点。
    // 平手規則（CSARule24=31点 / CSARule27=27点）では 22 で宣言不可、
    // 駒落ち規則（CSARule24H / CSARule27H）では 22 + 10 = 32 >= 31/27 で宣言勝ちが成立する。
    const std::string sfen = "BR2K4/9/9/9/9/9/4ppppp/ggl1n1s1k/9 w S3N3L5P2g2s8p 1";
    Position p;
    CHECK(p.set_sfen(sfen));
    PositionRules rules;
    rules.entering_king_rule = EnteringKingRule::CSARule24;
    p.set_rules(rules);
    CHECK(!p.can_declare_win());
    rules.entering_king_rule = EnteringKingRule::CSARule27;
    p.set_rules(rules);
    CHECK(!p.can_declare_win());
    rules.entering_king_rule = EnteringKingRule::CSARule24H;
    p.set_rules(rules);
    CHECK(p.can_declare_win());
    rules.entering_king_rule = EnteringKingRule::CSARule27H;
    p.set_rules(rules);
    CHECK(p.can_declare_win());

    // make_move 後の side_to_move_in_check() が history_.back() の古い値に引っ張られないこと。
    Position check_pos;
    CHECK(check_pos.set_sfen("4k4/9/4R4/9/9/9/9/9/4K4 b - 1"));
    CHECK(!check_pos.side_to_move_in_check());
    const Move giving_check = find_test_move(check_pos, "5c5b");
    MoveUndo undo;
    check_pos.make_move(giving_check, undo);
    CHECK(check_pos.side_to_move_in_check());
    check_pos.unmake_move(giving_check, undo);
    CHECK(!check_pos.side_to_move_in_check());

    // Move::is_valid() と hand_count() の境界防御。
    const Move bad_from_neg{-1, 40, PieceType::Pawn, false, false};
    const Move bad_from_hi{81, 40, PieceType::Pawn, false, false};
    const Move bad_drop_promo{-1, 40, PieceType::Pawn, true, true};
    const Move bad_drop_king{-1, 40, PieceType::King, false, true};
    CHECK(!bad_from_neg.is_valid());
    CHECK(!bad_from_hi.is_valid());
    CHECK(!bad_drop_promo.is_valid());
    CHECK(!bad_drop_king.is_valid());
    CHECK_EQ(check_pos.hand_count(Color::Black, PieceType::King), 0);
    CHECK_EQ(check_pos.hand_count(Color::White, PieceType::Empty), 0);

    // null move 直後の局面へループバックした場合に search_terminal_status が 2 回目反復を検知すること。
    Position null_loop;
    CHECK(null_loop.set_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1"));
    null_loop.make_search_null_move();
    const std::array<const char*, 4> loop_moves = {"5a4a", "5i4i", "4a5a", "4i5i"};
    std::array<Move, 4> ms;
    std::array<MoveUndo, 4> us;
    for (int i = 0; i < 4; ++i) {
        ms[i] = find_test_move(null_loop, loop_moves[i]);
        null_loop.make_search_move(ms[i], us[i]);
    }
    bool repeated = false;
    const TerminalStatus st = null_loop.search_terminal_status(4, repeated);
    CHECK(repeated);
    CHECK_EQ(st.outcome, TerminalOutcome::Draw);
    CHECK_EQ(st.reason, TerminalReason::Repetition);
    for (int i = 3; i >= 0; --i) null_loop.unmake_search_move(ms[i], us[i]);
    null_loop.unmake_search_null_move();

    // 失敗した set_sfen が元の局面を破壊しないこと（原子的ロード）。
    Position atomic_pos;
    CHECK(atomic_pos.set_sfen("4k4/9/4R4/9/9/9/9/9/4K4 b P 7"));
    const std::string before_fail = atomic_pos.to_sfen();
    CHECK(!atomic_pos.set_sfen("invalid sfen string here"));
    CHECK_EQ(atomic_pos.to_sfen(), before_fail);

    // SWAR Hand::dominates と Bitboard::fill_occupied_files の基本検証。
    Hand h1;
    h1.add(PieceType::Pawn);
    h1.add(PieceType::Pawn);
    h1.add(PieceType::Gold);
    Hand h2;
    h2.add(PieceType::Pawn);
    h2.add(PieceType::Gold);
    CHECK(h1.dominates(h2));
    CHECK(!h2.dominates(h1));
    h2.add(PieceType::Silver);
    CHECK(!h1.dominates(h2));
    CHECK(!h2.dominates(h1));

    Bitboard pawns;
    pawns.set(make_square(6, 0));
    pawns.set(make_square(3, 8));
    const Bitboard filled = pawns.fill_occupied_files();
    for (int r = 0; r < kBoardSize; ++r) {
        CHECK(filled.test(make_square(r, 0)));
        CHECK(filled.test(make_square(r, 8)));
        for (int c = 1; c <= 7; ++c) CHECK(!filled.test(make_square(r, c)));
    }
}

}  // namespace


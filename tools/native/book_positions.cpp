// Line protocol: "csa <moves...>" or "usi <moves...>" in; one TSV response out.
// Validate the entire game before returning any opening positions.
#include "position.h"

#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace shogi;

std::optional<PieceType> parse_csa_piece(std::string_view code) noexcept {
    if (code.size() != 2) return std::nullopt;
    const char a = code[0];
    const char b = code[1];
    if (a == 'F' && b == 'U') return PieceType::Pawn;
    if (a == 'K' && b == 'Y') return PieceType::Lance;
    if (a == 'K' && b == 'E') return PieceType::Knight;
    if (a == 'G' && b == 'I') return PieceType::Silver;
    if (a == 'K' && b == 'I') return PieceType::Gold;
    if (a == 'K' && b == 'A') return PieceType::Bishop;
    if (a == 'H' && b == 'I') return PieceType::Rook;
    if (a == 'O' && b == 'U') return PieceType::King;
    if (a == 'T' && b == 'O') return PieceType::ProPawn;
    if (a == 'N' && b == 'Y') return PieceType::ProLance;
    if (a == 'N' && b == 'K') return PieceType::ProKnight;
    if (a == 'N' && b == 'G') return PieceType::ProSilver;
    if (a == 'U' && b == 'M') return PieceType::Horse;
    if (a == 'R' && b == 'Y') return PieceType::Dragon;
    return std::nullopt;
}

// O(1) 直接 CSA パース＋is_legal_move 検証（全合法手生成・CSA 文字列化ループを撤廃）
std::optional<Move> parse_csa_move(const Position& pos, std::string_view token) {
    if (token.size() != 7) return std::nullopt;
    const char side = token[0];
    if ((side == '+' && pos.side_to_move() != Color::Black) ||
        (side == '-' && pos.side_to_move() != Color::White) ||
        (side != '+' && side != '-')) {
        return std::nullopt;
    }

    const int to_file = token[3] - '0';
    const int to_rank = token[4] - '0';
    if (to_file < 1 || to_file > 9 || to_rank < 1 || to_rank > 9) return std::nullopt;
    const int to_sq = make_square(to_rank - 1, 9 - to_file);

    const auto csa_piece = parse_csa_piece(token.substr(5, 2));
    if (!csa_piece) return std::nullopt;

    Move move{};
    move.to = to_sq;
    if (token[1] == '0' && token[2] == '0') {
        if (is_promoted(*csa_piece) || *csa_piece == PieceType::King) return std::nullopt;
        move.drop = true;
        move.from = -1;
        move.piece = *csa_piece;
        move.promote = false;
    } else {
        const int from_file = token[1] - '0';
        const int from_rank = token[2] - '0';
        if (from_file < 1 || from_file > 9 || from_rank < 1 || from_rank > 9) return std::nullopt;
        const int from_sq = make_square(from_rank - 1, 9 - from_file);
        const int board_piece = pos.piece_at(from_sq);
        if (board_piece == 0 || piece_color(board_piece) != pos.side_to_move()) return std::nullopt;
        const PieceType src_type = piece_type(board_piece);
        move.drop = false;
        move.from = from_sq;
        move.piece = src_type;
        if (*csa_piece == src_type) {
            move.promote = false;
        } else if (can_promote(src_type) && *csa_piece == promote(src_type)) {
            move.promote = true;
        } else {
            return std::nullopt;
        }
    }
    if (!pos.is_legal_move(move)) return std::nullopt;
    return move;
}

std::string convert(const std::string& line, int max_ply) {
    std::istringstream in(line);
    std::string mode, token;
    in >> mode;
    if (mode != "csa" && mode != "usi") return "error\tunknown format";
    Position pos;
    pos.set_startpos();
    PositionRules rules;
    rules.max_moves_to_draw = 0;
    rules.entering_king_rule = EnteringKingRule::NoEnteringKing;
    pos.set_rules(rules);
    std::vector<std::string> positions, moves;
    while (in >> token) {
        if (moves.size() >= 2048) return "error\tgame too long";
        if (pos.terminal_status().is_terminal()) return "error\tmove after terminal position";
        const auto move = mode == "csa" ? parse_csa_move(pos, token) : pos.parse_usi_move(token);
        if (!move) return "error\tillegal move at ply " + std::to_string(moves.size() + 1);
        if (static_cast<int>(moves.size()) < max_ply) positions.push_back(pos.to_sfen());
        moves.push_back(pos.move_to_usi(*move));
        pos.do_move(*move);
    }
    if (moves.empty()) return "error\tempty game";
    std::string result = "ok\t";
    for (std::size_t i = 0; i < moves.size(); ++i) {
        if (i) result += ' ';
        result += moves[i];
    }
    for (const auto& sfen : positions) result += '\t' + sfen;
    return result;
}
}  // namespace

int main(int argc, char** argv) {
    int max_ply = 30;
    try {
        if (argc != 2) throw std::invalid_argument("usage");
        std::size_t end = 0;
        max_ply = std::stoi(argv[1], &end);
        if (end != std::string(argv[1]).size() || max_ply < 1 || max_ply > 512) {
            throw std::invalid_argument("range");
        }
    } catch (...) {
        std::cerr << "Usage: shidare_book_positions MAX_PLY (1..512)\n";
        return 2;
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::cout << convert(line, max_ply) << std::endl;
    }
    return 0;
}

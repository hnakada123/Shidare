#include "notation.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>

#include "position.h"
#include "rules.h"

namespace shogi::notation {

namespace {

// 空白区切りの 4 トークンをヒープ確保なしで切り出す。ちょうど 4 個でなければ false。
bool split_sfen_tokens(std::string_view text, std::array<std::string_view, 4>& out) {
    std::size_t pos = 0;
    const std::size_t n = text.size();
    for (int i = 0; i < 4; ++i) {
        while (pos < n && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
        if (pos >= n) return false;
        const std::size_t start = pos;
        while (pos < n && !std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
        out[static_cast<std::size_t>(i)] = text.substr(start, pos - start);
    }
    while (pos < n && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
    return pos == n;
}

std::optional<PieceType> drop_piece_from_usi_char(char ch) {
    switch (ch) {
        case 'P': return PieceType::Pawn;
        case 'L': return PieceType::Lance;
        case 'N': return PieceType::Knight;
        case 'S': return PieceType::Silver;
        case 'G': return PieceType::Gold;
        case 'B': return PieceType::Bishop;
        case 'R': return PieceType::Rook;
        default: return std::nullopt;
    }
}

}  // namespace

std::string move_to_usi(CompactMove move) {
    if (!move.is_valid()) return "resign";
    if (move.is_drop()) {
        return std::string{piece_letter(move.piece())} + "*" + square_to_usi(move.to());
    }
    std::string text = square_to_usi(move.from()) + square_to_usi(move.to());
    if (move.is_promote()) text += '+';
    return text;
}

std::string move_to_usi(const Move& move) {
    if (!move.is_valid()) return "resign";
    if (move.drop) {
        return std::string{piece_letter(move.piece)} + "*" + square_to_usi(move.to);
    }
    std::string text = square_to_usi(move.from) + square_to_usi(move.to);
    if (move.promote) text += '+';
    return text;
}

std::string to_sfen_without_ply(const Position& position) {
    std::string sfen;
    sfen.reserve(112);
    for (int row = 0; row < kBoardSize; ++row) {
        if (row > 0) sfen += '/';
        int empty_count = 0;
        for (int col = 0; col < kBoardSize; ++col) {
            const int piece = position.piece_at(make_square(row, col));
            if (is_empty(piece)) {
                ++empty_count;
                continue;
            }
            if (empty_count > 0) {
                sfen += static_cast<char>('0' + empty_count);
                empty_count = 0;
            }
            const PieceType type = piece_type(piece);
            if (is_promoted(type)) sfen += '+';
            char letter = piece_letter(type);
            if (piece_color(piece) == Color::White) {
                letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
            }
            sfen += letter;
        }
        if (empty_count > 0) sfen += static_cast<char>('0' + empty_count);
    }

    sfen += ' ';
    sfen += (position.side_to_move() == Color::Black) ? 'b' : 'w';
    sfen += ' ';

    std::string hand_str;
    static constexpr PieceType kHandOrder[] = {
        PieceType::Rook, PieceType::Bishop, PieceType::Gold, PieceType::Silver,
        PieceType::Knight, PieceType::Lance, PieceType::Pawn,
    };
    for (const Color color : {Color::Black, Color::White}) {
        for (const PieceType type : kHandOrder) {
            const int count = position.hand_count(color, type);
            if (count <= 0) continue;
            if (count > 1) hand_str += std::to_string(count);
            char letter = piece_letter(type);
            if (color == Color::White) {
                letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
            }
            hand_str += letter;
        }
    }
    sfen += hand_str.empty() ? "-" : hand_str;
    return sfen;
}

std::string to_sfen(const Position& position) {
    std::string sfen = to_sfen_without_ply(position);
    sfen += ' ';
    sfen += std::to_string(position.ply_count() + 1);
    return sfen;
}

std::optional<Move> parse_usi_move(const Position& position, std::string_view move_text) {
    if (move_text.size() == 4 && move_text[1] == '*') {
        const auto piece = drop_piece_from_usi_char(move_text[0]);
        const auto to = square_from_usi(move_text.substr(2, 2));
        if (!piece || !to) return std::nullopt;
        const Move candidate{-1, *to, *piece, false, true};
        return position.is_legal_move(candidate) ? std::optional<Move>{candidate} : std::nullopt;
    }

    if (move_text.size() != 4 && move_text.size() != 5) return std::nullopt;
    const bool promote = (move_text.size() == 5);
    if (promote && move_text[4] != '+') return std::nullopt;

    const auto from = square_from_usi(move_text.substr(0, 2));
    const auto to = square_from_usi(move_text.substr(2, 2));
    if (!from || !to) return std::nullopt;

    const int piece = position.piece_at(*from);
    if (is_empty(piece) || piece_color(piece) != position.side_to_move()) return std::nullopt;

    const Move candidate{*from, *to, piece_type(piece), promote, false};
    return position.is_legal_move(candidate) ? std::optional<Move>{candidate} : std::nullopt;
}

bool parse_sfen(std::string_view sfen, Position& out, bool tsume) {
    std::array<std::string_view, 4> tokens{};
    if (!split_sfen_tokens(sfen, tokens)) return false;

    Position parsed(Position::UninitializedTag{});
    parsed.clear_internal();
    parsed.set_rules(out.rules());

    int row = 0;
    int col = 0;
    bool promoted = false;
    std::array<int, 9> totals{};
    constexpr std::array<int, 9> kLimits = {0, 18, 4, 4, 4, 4, 2, 2, 2};

    for (const char ch : tokens[0]) {
        if (ch == '/') {
            if (col != kBoardSize || promoted || row >= 8) return false;
            ++row;
            col = 0;
            continue;
        }
        if (ch == '+') {
            if (promoted) return false;
            promoted = true;
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(ch))) {
            if (promoted || ch == '0' || col + (ch - '0') > kBoardSize) return false;
            col += ch - '0';
            continue;
        }
        if (!is_on_board(row, col)) return false;
        const auto base = piece_from_letter(ch);
        if (!base.has_value()) return false;
        PieceType type = *base;
        if (++totals[static_cast<std::size_t>(type)] > kLimits[static_cast<std::size_t>(type)]) {
            return false;
        }
        if (promoted) {
            if (!can_promote(type)) return false;
            type = promote(type);
        }
        const Color color =
            std::isupper(static_cast<unsigned char>(ch)) ? Color::Black : Color::White;
        if (type == PieceType::King && parsed.find_king(color) != -1) return false;
        parsed.add_piece_raw(make_square(row, col), color, type);
        ++col;
        promoted = false;
    }
    if (row != 8 || col != kBoardSize || promoted) return false;

    Color stm = Color::Black;
    if (tokens[1] == "b") {
        stm = Color::Black;
    } else if (tokens[1] == "w") {
        stm = Color::White;
    } else {
        return false;
    }

    if (tokens[2] != "-") {
        int count = 0;
        for (const char ch : tokens[2]) {
            if (std::isdigit(static_cast<unsigned char>(ch))) {
                if (count > 18 || (count == 0 && ch == '0')) return false;
                count = count * 10 + (ch - '0');
                continue;
            }
            const auto piece = piece_from_letter(ch);
            if (!piece.has_value() || *piece == PieceType::King) return false;
            const int ti = static_cast<int>(*piece);
            const int n = std::max(count, 1);
            totals[static_cast<std::size_t>(ti)] += n;
            if (totals[static_cast<std::size_t>(ti)] > kLimits[static_cast<std::size_t>(ti)]) {
                return false;
            }
            const Color color =
                std::isupper(static_cast<unsigned char>(ch)) ? Color::Black : Color::White;
            for (int r = 0; r < n; ++r) {
                parsed.add_hand_raw(color, *piece);
            }
            count = 0;
        }
        if (count != 0) return false;
    }

    const bool black_missing = parsed.find_king(Color::Black) == -1;
    const bool white_missing = parsed.find_king(Color::White) == -1;
    if (tsume ? (black_missing && white_missing) : (black_missing || white_missing)) {
        return false;
    }

    int move_number = 0;
    const char* const first = tokens[3].data();
    const char* const last = first + tokens[3].size();
    const auto [ptr, ec] = std::from_chars(first, last, move_number);
    if (ec != std::errc{} || ptr != last || move_number < 1 || move_number > kMaxSfenMoveNumber) {
        return false;
    }

    parsed.finalize_sfen(stm, move_number - 1);
    out = std::move(parsed);
    return true;
}

}  // namespace shogi::notation

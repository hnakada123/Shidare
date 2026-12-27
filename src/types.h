#pragma once

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace shogi {

constexpr int kBoardSize = 9;
constexpr int kSquareCount = kBoardSize * kBoardSize;
constexpr int kHandPieceKinds = 8;
constexpr int kMaxDepth = 64;
constexpr int kMateScore = 30000;
constexpr int kInfinity = 32000;
constexpr const char* kStartposSfen =
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

// 平手初期配置における駒種ごとの両者合計枚数（PieceType 1..7、駒落ち入玉計算・SFEN 検証の単一ソース）。
inline constexpr std::array<int, kHandPieceKinds> kTotalPieceCounts = {0, 18, 4, 4, 4, 4, 2, 2};

enum class Color : int {
    Black = 0,
    White = 1,
};

constexpr Color opposite(Color color) {
    return color == Color::Black ? Color::White : Color::Black;
}

// PieceType の整数値は .sdata バイナリ形式および外部組み込み互換のため固定。
enum class PieceType : int {
    Empty = 0,
    Pawn = 1,
    Lance = 2,
    Knight = 3,
    Silver = 4,
    Gold = 5,
    Bishop = 6,
    Rook = 7,
    King = 8,
    ProPawn = 9,
    ProLance = 10,
    ProKnight = 11,
    ProSilver = 12,
    Horse = 13,
    Dragon = 14,
};

namespace piece_detail {
inline constexpr std::array<bool, 15> kIsPromoted = {
    false, false, false, false, false, false, false, false, false,
    true,  true,  true,  true,  true,  true,
};
inline constexpr std::array<bool, 15> kCanPromote = {
    false, true,  true,  true,  true,  false, true,  true,  false,
    false, false, false, false, false, false,
};
inline constexpr std::array<PieceType, 15> kPromoteTable = {
    PieceType::Empty,     PieceType::ProPawn,   PieceType::ProLance,  PieceType::ProKnight,
    PieceType::ProSilver, PieceType::Gold,      PieceType::Horse,     PieceType::Dragon,
    PieceType::King,      PieceType::ProPawn,   PieceType::ProLance,  PieceType::ProKnight,
    PieceType::ProSilver, PieceType::Horse,     PieceType::Dragon,
};
inline constexpr std::array<PieceType, 15> kUnpromoteTable = {
    PieceType::Empty,  PieceType::Pawn,   PieceType::Lance,  PieceType::Knight,
    PieceType::Silver, PieceType::Gold,   PieceType::Bishop, PieceType::Rook,
    PieceType::King,   PieceType::Pawn,   PieceType::Lance,  PieceType::Knight,
    PieceType::Silver, PieceType::Bishop, PieceType::Rook,
};
inline constexpr std::array<int, 15> kPieceValues = {
    0, 100, 300, 320, 450, 550, 800, 1000, 20000, 550, 550, 550, 550, 950, 1150,
};
inline constexpr std::array<int, 15> kImpassePoints = {
    0, 1, 1, 1, 1, 1, 5, 5, 0, 1, 1, 1, 1, 5, 5,
};
}  // namespace piece_detail

constexpr int encode_piece(Color color, PieceType type) {
    if (type == PieceType::Empty) return 0;
    return color == Color::Black ? static_cast<int>(type) : -static_cast<int>(type);
}

constexpr bool is_empty(int piece) {
    return piece == 0;
}

constexpr Color piece_color(int piece) {
    return piece > 0 ? Color::Black : Color::White;
}

constexpr PieceType piece_type(int piece) {
    return static_cast<PieceType>(piece >= 0 ? piece : -piece);
}

constexpr bool is_promoted(PieceType type) {
    const int idx = static_cast<int>(type);
    return idx >= 0 && idx < 15 ? piece_detail::kIsPromoted[static_cast<std::size_t>(idx)] : false;
}

constexpr bool can_promote(PieceType type) {
    const int idx = static_cast<int>(type);
    return idx >= 0 && idx < 15 ? piece_detail::kCanPromote[static_cast<std::size_t>(idx)] : false;
}

constexpr PieceType promote(PieceType type) {
    const int idx = static_cast<int>(type);
    return idx >= 0 && idx < 15 ? piece_detail::kPromoteTable[static_cast<std::size_t>(idx)] : type;
}

constexpr PieceType unpromote(PieceType type) {
    const int idx = static_cast<int>(type);
    return idx >= 0 && idx < 15 ? piece_detail::kUnpromoteTable[static_cast<std::size_t>(idx)] : type;
}

constexpr int square_row(int square) {
    return square / kBoardSize;
}

constexpr int square_col(int square) {
    return square % kBoardSize;
}

constexpr int make_square(int row, int col) {
    return row * kBoardSize + col;
}

constexpr bool is_on_board(int row, int col) {
    return row >= 0 && row < kBoardSize && col >= 0 && col < kBoardSize;
}

constexpr bool is_in_promotion_zone(Color color, int row) {
    return color == Color::Black ? row <= 2 : row >= 6;
}

constexpr bool is_last_rank(Color color, int row) {
    return color == Color::Black ? row == 0 : row == 8;
}

constexpr bool is_last_two_ranks(Color color, int row) {
    return color == Color::Black ? row <= 1 : row >= 7;
}

constexpr bool must_promote(PieceType type, Color color, int to_row) {
    if (type == PieceType::Pawn || type == PieceType::Lance) return is_last_rank(color, to_row);
    if (type == PieceType::Knight) return is_last_two_ranks(color, to_row);
    return false;
}

constexpr char piece_letter(PieceType type) {
    switch (unpromote(type)) {
        case PieceType::Pawn: return 'P';
        case PieceType::Lance: return 'L';
        case PieceType::Knight: return 'N';
        case PieceType::Silver: return 'S';
        case PieceType::Gold: return 'G';
        case PieceType::Bishop: return 'B';
        case PieceType::Rook: return 'R';
        case PieceType::King: return 'K';
        default: return '?';
    }
}

inline std::optional<PieceType> piece_from_letter(char letter) {
    switch (std::toupper(static_cast<unsigned char>(letter))) {
        case 'P': return PieceType::Pawn;
        case 'L': return PieceType::Lance;
        case 'N': return PieceType::Knight;
        case 'S': return PieceType::Silver;
        case 'G': return PieceType::Gold;
        case 'B': return PieceType::Bishop;
        case 'R': return PieceType::Rook;
        case 'K': return PieceType::King;
        default: return std::nullopt;
    }
}

// 32-bit ビットパック持ち駒（各駒種間に 1 bit のボロー保護ビットを持ち、O(1) 支配判定が可能）。
// 配置: P(0..4,g=5) L(6..8,g=9) N(10..12,g=13) S(14..16,g=17) G(18..20,g=21) B(22..23,g=24) R(25..26,g=27)
class Hand {
public:
    static constexpr std::array<std::uint8_t, kHandPieceKinds> kShift = {0, 0, 6, 10, 14, 18, 22, 25};
    static constexpr std::array<std::uint32_t, kHandPieceKinds> kMask = {0, 0x1FU, 0x07U, 0x07U, 0x07U, 0x07U, 0x03U, 0x03U};
    static constexpr std::array<std::uint32_t, kHandPieceKinds> kInc = {
        0U, 1U << 0, 1U << 6, 1U << 10, 1U << 14, 1U << 18, 1U << 22, 1U << 25,
    };
    static constexpr std::uint32_t kBorrowMask =
        (1U << 5) | (1U << 9) | (1U << 13) | (1U << 17) | (1U << 21) | (1U << 24) | (1U << 27);

    constexpr Hand() = default;
    constexpr explicit Hand(std::uint32_t raw) : bits_(raw) {}

    constexpr std::uint32_t raw() const { return bits_; }
    constexpr bool empty() const { return bits_ == 0; }
    constexpr bool has_non_pawn() const { return (bits_ & ~0x1FU) != 0; }

    constexpr int count(PieceType type) const {
        const int idx = static_cast<int>(unpromote(type));
        if (idx <= 0 || idx >= kHandPieceKinds) return 0;
        return static_cast<int>((bits_ >> kShift[static_cast<std::size_t>(idx)]) &
                                kMask[static_cast<std::size_t>(idx)]);
    }

    constexpr int count_index(int idx) const {
        if (idx <= 0 || idx >= kHandPieceKinds) return 0;
        return static_cast<int>((bits_ >> kShift[static_cast<std::size_t>(idx)]) &
                                kMask[static_cast<std::size_t>(idx)]);
    }

    constexpr void add_index(int idx) {
        if (idx > 0 && idx < kHandPieceKinds) bits_ += kInc[static_cast<std::size_t>(idx)];
    }

    constexpr void sub_index(int idx) {
        if (idx > 0 && idx < kHandPieceKinds) bits_ -= kInc[static_cast<std::size_t>(idx)];
    }

    constexpr void add(PieceType type) { add_index(static_cast<int>(unpromote(type))); }
    constexpr void sub(PieceType type) { sub_index(static_cast<int>(unpromote(type))); }

    // this がすべての駒種で other 以上の枚数を持つか（SWAR O(1) 判定）。
    constexpr bool dominates(Hand other) const {
        return ((bits_ - other.bits_) & kBorrowMask) == 0;
    }

    constexpr bool operator==(Hand other) const { return bits_ == other.bits_; }
    constexpr bool operator!=(Hand other) const { return bits_ != other.bits_; }

private:
    std::uint32_t bits_ = 0;
};

// 公開互換 Move 構造体（ShogiBoardQ 等の外部組み込みおよび既存テスト契約を維持）。
struct Move {
    int from = -1;
    int to = -1;
    PieceType piece = PieceType::Empty;
    bool promote = false;
    bool drop = false;

    constexpr bool is_valid() const {
        const int piece_code = static_cast<int>(piece);
        if (to < 0 || to >= kSquareCount || piece_code <= 0 || piece_code > static_cast<int>(PieceType::Dragon)) {
            return false;
        }
        if (drop) {
            return !promote && piece_code < kHandPieceKinds;
        }
        return from >= 0 && from < kSquareCount;
    }
};

constexpr bool operator==(const Move& lhs, const Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to && lhs.piece == rhs.piece &&
           lhs.promote == rhs.promote && lhs.drop == rhs.drop;
}

constexpr bool operator!=(const Move& lhs, const Move& rhs) { return !(lhs == rhs); }

// 探索・指し手生成のホットパス用 32-bit コンパクト指し手表現（== 1 命令、Move と O(1) 相互変換）。
// bits 0..6: to (0..80), bits 7..13: from (0..80 or 127=drop), bits 14..17: piece (1..14),
// bit 18: promote, bit 19: drop. raw == 0 は無効手 (none)。
class CompactMove {
public:
    static constexpr std::uint32_t kDropFrom = 127U;

    constexpr CompactMove() = default;
    constexpr explicit CompactMove(std::uint32_t raw) : raw_(raw) {}

    static constexpr CompactMove none() { return CompactMove{0U}; }

    static constexpr CompactMove make_move(int from, int to, PieceType piece, bool promote = false) {
        return CompactMove{
            (static_cast<std::uint32_t>(to) & 0x7FU) |
            ((static_cast<std::uint32_t>(from) & 0x7FU) << 7) |
            ((static_cast<std::uint32_t>(piece) & 0x0FU) << 14) |
            (promote ? (1U << 18) : 0U)};
    }

    static constexpr CompactMove make_drop(int to, PieceType piece) {
        return CompactMove{
            (static_cast<std::uint32_t>(to) & 0x7FU) |
            (kDropFrom << 7) |
            ((static_cast<std::uint32_t>(piece) & 0x0FU) << 14) |
            (1U << 19)};
    }

    static constexpr CompactMove from_move(const Move& m) {
        if (!m.is_valid()) return none();
        return m.drop ? make_drop(m.to, m.piece) : make_move(m.from, m.to, m.piece, m.promote);
    }

    constexpr Move to_move() const {
        if (raw_ == 0U) return Move{};
        return Move{is_drop() ? -1 : from(), to(), piece(), is_promote(), is_drop()};
    }

    constexpr std::uint32_t raw() const { return raw_; }
    constexpr bool is_none() const { return raw_ == 0U; }
    constexpr int to() const { return static_cast<int>(raw_ & 0x7FU); }
    constexpr int from() const { return is_drop() ? -1 : static_cast<int>((raw_ >> 7) & 0x7FU); }
    constexpr PieceType piece() const { return static_cast<PieceType>((raw_ >> 14) & 0x0FU); }
    constexpr bool is_promote() const { return (raw_ & (1U << 18)) != 0U; }
    constexpr bool is_drop() const { return (raw_ & (1U << 19)) != 0U; }

    constexpr bool is_valid() const {
        if (raw_ == 0U) return false;
        const int t = to();
        const int p = static_cast<int>(piece());
        if (t >= kSquareCount || p <= 0 || p > static_cast<int>(PieceType::Dragon)) return false;
        if (is_drop()) return !is_promote() && p < kHandPieceKinds;
        const int f = static_cast<int>((raw_ >> 7) & 0x7FU);
        return f < kSquareCount;
    }

    constexpr bool operator==(CompactMove other) const { return raw_ == other.raw_; }
    constexpr bool operator!=(CompactMove other) const { return raw_ != other.raw_; }

private:
    std::uint32_t raw_ = 0U;
};

// ヒープ確保ゼロのスタック指し手リスト（将棋の最大合法手数 593 を安全に収容）。
class MoveList {
public:
    static constexpr std::size_t kCapacity = 600;

    // 探索ノードごとに作るため、使わない要素は初期化しない。
    MoveList() noexcept {}

    void clear() noexcept { size_ = 0; }
    void push_back(CompactMove move) noexcept {
        if (size_ < kCapacity) moves_[size_++] = move;
    }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    CompactMove* begin() noexcept { return moves_.data(); }
    CompactMove* end() noexcept { return moves_.data() + size_; }
    const CompactMove* begin() const noexcept { return moves_.data(); }
    const CompactMove* end() const noexcept { return moves_.data() + size_; }
    CompactMove& operator[](std::size_t i) noexcept { return moves_[i]; }
    const CompactMove& operator[](std::size_t i) const noexcept { return moves_[i]; }

private:
    union {
        std::array<CompactMove, kCapacity> moves_;
    };
    std::size_t size_ = 0;
};

// 1 手の着手による盤上・持駒の差分記述子（Position::do_move から NNUE 差分更新へ直接渡す）。
struct DirtyPiece {
    Move move{};
    std::int8_t captured = 0;
    std::int8_t landed = 0;
    std::int8_t mover = 0;
    std::uint8_t hand_after = 0;
    std::array<int, 2> king_square{{-1, -1}};
    std::uint64_t position_key = 0;
};

enum class TerminalOutcome : int {
    None = 0,
    Win,
    Draw,
    Loss,
};

enum class TerminalReason : int {
    None = 0,
    DeclarationWin,
    Repetition,
    PerpetualCheck,
    Impasse,
    MoveLimit,
    TryRule,
};

struct TerminalStatus {
    TerminalOutcome outcome = TerminalOutcome::None;
    TerminalReason reason = TerminalReason::None;

    constexpr bool is_terminal() const {
        return outcome != TerminalOutcome::None;
    }
};

inline std::string square_to_usi(int square) {
    const int file = 9 - square_col(square);
    const char rank = static_cast<char>('a' + square_row(square));
    return std::string{static_cast<char>('0' + file), rank};
}

inline std::optional<int> square_from_usi(std::string_view text) {
    if (text.size() != 2) return std::nullopt;
    const char file = text[0];
    const char rank = text[1];
    if (file < '1' || file > '9' || rank < 'a' || rank > 'i') return std::nullopt;
    const int col = '9' - file;
    const int row = rank - 'a';
    return make_square(row, col);
}

constexpr int hand_index(PieceType type) {
    return static_cast<int>(unpromote(type));
}

constexpr int piece_value(PieceType type) {
    const int idx = static_cast<int>(type);
    return idx >= 0 && idx < 15 ? piece_detail::kPieceValues[static_cast<std::size_t>(idx)] : 0;
}

constexpr int impasse_point_value(PieceType type) {
    const int idx = static_cast<int>(type);
    return idx >= 0 && idx < 15 ? piece_detail::kImpassePoints[static_cast<std::size_t>(idx)] : 0;
}

}  // namespace shogi

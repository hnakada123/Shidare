#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "attacks.h"
#include "bitboard.h"
#include "rules.h"
#include "types.h"

namespace shogi {

class Position;

namespace notation {
bool parse_sfen(std::string_view sfen, Position& out, bool tsume);
}  // namespace notation

// 局面キーの集合の要約（Bloom filter）。「含まれない」という答えだけが確実。
class PositionKeyFilter {
public:
    void insert(std::uint64_t key) {
        word(key) |= bit(key);
        word(key >> 9) |= bit(key >> 9);
    }
    bool may_contain(std::uint64_t key) const {
        return (words_[(key >> 6) & 7U] & bit(key)) != 0 &&
               (words_[(key >> 15) & 7U] & bit(key >> 9)) != 0;
    }
    void clear() { words_.fill(0); }

private:
    static std::uint64_t bit(std::uint64_t key) { return 1ULL << (key & 63U); }
    std::uint64_t& word(std::uint64_t key) { return words_[(key >> 6) & 7U]; }

    std::array<std::uint64_t, 8> words_{};
};

// 探索・着手 1 手分の状態チェーンノード（スタック上に確保しヒープ確保ゼロで do_move / undo_move できる）。
struct StateInfo {
    std::uint64_t position_key = 0;
    std::uint64_t board_key = 0;
    std::uint64_t pawn_key = 0;
    std::array<std::uint64_t, 2> non_pawn_key{};
    std::uint64_t history_context = 0;
    Bitboard checkers{};
    std::int8_t captured = 0;
    std::uint16_t plies_from_null = 0;
    std::uint16_t null_depth = 0;
    std::uint8_t side_to_move = 0;
    bool checkers_valid = false;
    bool null_boundary = false;
    bool has_history_entry = false;
    const StateInfo* previous = nullptr;
    // 2 手前・4 手前…と遡って到達できる局面のキー。千日手の走査を省けるかの判定に使う。
    PositionKeyFilter earlier_keys{};
};

// make_move / unmake_move・make_search_move / unmake_search_move の公開互換 Undo 情報。
struct MoveUndo {
    int captured = 0;  // 取った駒（符号付き）。取っていなければ 0
    std::uint64_t saved_position_key = 0;
    std::uint64_t saved_board_key = 0;
    std::uint64_t saved_pawn_key = 0;
    std::array<std::uint64_t, 2> saved_non_pawn_key{};
    std::uint8_t saved_side_to_move = 0;
    const StateInfo* prev_st = nullptr;
    StateInfo state{};
};

class Position {
public:
    Position();
    Position(const Position& other);
    Position& operator=(const Position& other);
    Position(Position&& other);
    Position& operator=(Position&& other);

    void set_startpos();
    bool set_sfen(std::string_view sfen, bool tsume = false);
    void clear_board();
    void set_piece(int square, Color color, PieceType type);
    bool set_hand_count(Color color, PieceType type, int count);
    void set_side_to_move(Color color);

    // USI 形式の指し手に一致する合法手（O(1) 直接パース）。なければ nullopt。
    std::optional<Move> parse_usi_move(std::string_view move_text) const;
    bool apply_usi_move(std::string_view move_text);
    void set_rules(const PositionRules& rules) { rules_ = rules; }
    const PositionRules& rules() const { return rules_; }

    // 公開互換の合法手生成 API（内部はスタック MoveList ベースの movegen へ委譲）。
    std::vector<Move> generate_legal_moves() const;
    std::vector<Move> generate_legal_moves(bool include_drops, bool enforce_pawn_drop_mate) const;
    std::vector<Move> generate_search_legal_moves() const;
    std::vector<Move> generate_quiescence_moves() const;
    std::vector<Move> generate_checking_moves() const;
    void generate_legal_moves(std::vector<Move>& moves) const;
    void generate_checking_moves(std::vector<Move>& moves) const;
    void generate_search_legal_moves(std::vector<Move>& moves) const;
    void generate_quiescence_moves(std::vector<Move>& moves) const;
    void generate_quiet_moves(std::vector<Move>& moves) const;
    bool has_legal_move() const;

    bool is_legal_move(const Move& move) const;
    bool is_legal_move(CompactMove move) const;

    // 探索ホットパス用: ヒープ確保ゼロの着手・待った（Undo 時の Zobrist 再計算も不要）。
    void do_move(CompactMove move, StateInfo& next_st, DirtyPiece* dirty = nullptr);
    void undo_move(CompactMove move);
    // 詰将棋探索ホットパス用: 盤面を変更せず着手後の (position_key, board_key) のみを O(1) 算出。
    void tsume_keys_after(CompactMove move,
                          std::uint64_t& out_pos_key,
                          std::uint64_t& out_board_key) const noexcept;
    // 詰将棋探索ホットパス用: 履歴 Bloom・歩/非歩鍵更新を省いた軽量着手（undo_move で復元可能）。
    void do_tsume_move(CompactMove move, StateInfo& next_st, bool compute_checkers) noexcept;
    void do_null_move(StateInfo& next_st);
    void undo_null_move();

    // 対局を 1 手進める（千日手履歴も更新）。
    bool do_move(const Move& move);

    // 公開互換の着手・待った（Undo 内の StateInfo を使うためヒープ確保ゼロ）。
    void make_move(const Move& move, MoveUndo& undo);
    void unmake_move(const Move& move, const MoveUndo& undo);
    void make_search_move(const Move& move, MoveUndo& undo);
    void unmake_search_move(const Move& move, const MoveUndo& undo);
    void make_search_null_move();
    void unmake_search_null_move();

    std::uint64_t transposition_key() const;
    TerminalStatus terminal_status() const;
    TerminalStatus search_terminal_status(int search_ply, bool& repeated_in_history) const;
    bool has_threefold_in_history() const;
    bool can_declare_win() const;

    // 手番側の指し手が相手玉に王手をかけるかを、手ごとに O(1) で判定するための情報。
    struct CheckInfo {
        int king = -1;          // 相手玉の升（なければ -1）
        bool fallback = false;  // 相手玉に既に王手がかかった不正局面
        Bitboard discovered;    // 動くと開き王手になる自駒
        std::array<Bitboard, 15> direct{};
        Bitboard discovered_line(int square) const {
            return king >= 0 ? attacks::line_bb(king, square) : Bitboard{};
        }
    };
    void prepare_check_info(CheckInfo& info) const;
    bool gives_check(const Move& move, const CheckInfo& info) const;
    bool gives_check(CompactMove move, const CheckInfo& info) const;
    bool gives_check(const Move& move) const;
    bool gives_check(CompactMove move) const;
    Position make_null_move() const;

    std::string move_to_usi(const Move& move) const;
    std::string move_to_usi(CompactMove move) const;
    std::string to_sfen_without_ply() const;
    std::string to_sfen() const;

    Color side_to_move() const { return side_to_move_; }
    int ply_count() const { return ply_count_; }
    int piece_at(int square) const { return static_cast<int>(board_[static_cast<std::size_t>(square)]); }
    const std::array<std::int8_t, kSquareCount>& board() const { return board_; }
    std::uint64_t position_key() const { return st_->position_key; }
    std::uint64_t board_key() const { return st_->board_key; }
    std::uint64_t pawn_key() const { return st_->pawn_key; }
    std::uint64_t non_pawn_key(Color color) const {
        return st_->non_pawn_key[static_cast<std::size_t>(color)];
    }
    const StateInfo* state() const { return st_; }
    Hand hand(Color color) const { return hands_[static_cast<std::size_t>(color)]; }
    int hand_count(Color color, PieceType type) const {
        return hands_[static_cast<std::size_t>(color)].count(type);
    }
    bool is_in_check(Color color) const;
    bool side_to_move_in_check() const;
    bool has_non_pawn_material(Color color) const;
    int find_king(Color color) const {
        return static_cast<int>(king_square_[static_cast<std::size_t>(color)]);
    }
    bool is_square_attacked(int square, Color by) const;
    bool is_square_attacked(int square, Color by, const Bitboard& occupied) const;
    bool is_square_attacked_except(int square, Color by, const Bitboard& occupied,
                                   int except_sq) const;
    bool has_pawn_on_file(Color color, int col) const;
    const Bitboard& occupied() const { return occupied_; }
    const Bitboard& color_bb(Color color) const {
        return color_bb_[static_cast<std::size_t>(color)];
    }
    const Bitboard& piece_bb(Color color, PieceType type) const {
        return piece_bb_[static_cast<std::size_t>(color)][static_cast<std::size_t>(type)];
    }
    Bitboard step_attacks_from(int from, PieceType type, Color color) const;
    Bitboard attacks_from(int from, PieceType type, Color color, const Bitboard& occupied) const;
    Bitboard attackers_to(int square, Color by) const;
    Bitboard attackers_to(int square, Color by, const Bitboard& occupied) const;
    // 両者の駒をまとめて調べる。
    Bitboard attackers_to(int square, const Bitboard& occupied) const;
    Bitboard slider_attackers_to(int square, Color by, const Bitboard& occupied) const;
    Bitboard aligned_sliders(int square, Color by) const;
    Bitboard check_targets(PieceType landing_type,
                           Color color,
                           int enemy_king,
                           const Bitboard& occupied) const;
    bool piece_attacks_square(int from, int target, PieceType type, Color color) const;
    static Bitboard between_squares(int from, int to);

private:
    struct UninitializedTag {};
    explicit Position(UninitializedTag) noexcept;

    friend bool notation::parse_sfen(std::string_view sfen, Position& out, bool tsume);

    std::array<std::int8_t, kSquareCount> board_{};
    std::array<Hand, 2> hands_{};
    std::array<Bitboard, 2> color_bb_{};
    std::array<std::array<Bitboard, 15>, 2> piece_bb_{};
    Bitboard occupied_{};
    std::array<std::int8_t, 2> king_square_{-1, -1};
    Color side_to_move_ = Color::Black;
    int ply_count_ = 0;
    PositionRules rules_{};

    // 根ノード・非履歴 make_move 用スクラッチ・所有履歴（通常の 1 ノード局面ではヒープ確保ゼロ）。
    StateInfo root_state_{};
    StateInfo scratch_state_{};
    std::unique_ptr<std::deque<StateInfo>> owned_states_;
    const StateInfo* st_ = &root_state_;

    void clear_internal();
    void add_piece_raw(int square, Color color, PieceType type);
    void remove_piece_raw(int square);
    void add_hand_raw(Color color, PieceType type);
    void remove_hand_raw(Color color, PieceType type);
    void finalize_sfen(Color stm, int ply);
    void reset_root_state(std::uint64_t seed);
    void copy_state_chain_from(const Position& other);
    void ensure_owned_states();
    void drop_history_before_null();

    void apply_board_move(CompactMove move, StateInfo& next_st, DirtyPiece* dirty);
    void revert_board_move(CompactMove move, int captured);

    bool is_square_attacked_after_move(int square,
                                       Color by,
                                       CompactMove move,
                                       PieceType moved_type) const;
    TerminalStatus repetition_status(int search_ply, bool* repeated_in_history) const;
};

}  // namespace shogi

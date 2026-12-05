#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "bitboard.h"
#include "types.h"

namespace shogi {

enum class EnteringKingRule : int {
    NoEnteringKing = 0,
    CSARule24,
    CSARule24H,
    CSARule27,
    CSARule27H,
    TryRule,
};

// SFEN の手数（第 4 欄）の上限。実際の対局よりずっと大きく、以後の着手や探索で手数を足しても
// int があふれない値にしておく。
inline constexpr int kMaxSfenMoveNumber = 1000000;

struct PositionRules {
    int max_moves_to_draw = 500;
    EnteringKingRule entering_king_rule = EnteringKingRule::CSARule24;
    bool generate_all_legal_moves = true;
};

// make_move / unmake_move で局面を戻すための情報
struct MoveUndo {
    int captured = 0;  // 取った駒（符号付き）。取っていなければ 0
};

class Position {
public:
    Position();

    void set_startpos();
    bool set_sfen(const std::string& sfen, bool tsume = false);
    void clear_board();
    void set_piece(int square, Color color, PieceType type);
    bool set_hand_count(Color color, PieceType type, int count);
    void set_side_to_move(Color color);
    // USI 形式の指し手に一致する合法手。なければ nullopt。
    std::optional<Move> parse_usi_move(const std::string& move_text) const;
    bool apply_usi_move(const std::string& move_text);
    void set_rules(const PositionRules& rules) { rules_ = rules; }
    const PositionRules& rules() const { return rules_; }

    std::vector<Move> generate_legal_moves() const;
    std::vector<Move> generate_legal_moves(bool include_drops, bool enforce_pawn_drop_mate) const;
    std::vector<Move> generate_search_legal_moves() const;
    std::vector<Move> generate_quiescence_moves() const;
    std::vector<Move> generate_checking_moves() const;
    // 呼び出し側のバッファに生成する版（内容と並び順は上の関数と同じ）
    void generate_legal_moves(std::vector<Move>& moves) const;
    void generate_checking_moves(std::vector<Move>& moves) const;
    void generate_search_legal_moves(std::vector<Move>& moves) const;
    void generate_quiescence_moves(std::vector<Move>& moves) const;
    void generate_quiet_moves(std::vector<Move>& moves) const;
    // generate_legal_moves().empty() の否定を、手を列挙せずに求める
    bool has_legal_move() const;

    // Validate one candidate (e.g. a transposition-table move) without generating
    // the full move list. Malformed encodings are rejected before indexing tables.
    bool is_legal_move(const Move& move) const;
    // 対局を 1 手進める。千日手の判定に使う履歴にも記録する。
    bool do_move(const Move& move);
    // 履歴を更新しない軽量な着手と待った。千日手判定を伴わない探索用で、
    // unmake_move は対応する make_move の直後に同じ手で呼ぶこと。
    void make_move(const Move& move, MoveUndo& undo);
    void unmake_move(const Move& move, const MoveUndo& undo);
    // 履歴にも記録する探索用の着手と待った。入れ子の順に戻すこと。
    void make_search_move(const Move& move, MoveUndo& undo);
    void unmake_search_move(const Move& move, const MoveUndo& undo);
    // 探索用のパス。パスをまたいだ局面とは千日手を数えない。
    void make_search_null_move();
    void unmake_search_null_move();
    // Includes rule, move-limit and repetition history context; position_key remains a board key.
    std::uint64_t transposition_key() const;
    TerminalStatus terminal_status() const;
    // Search-tree terminal check: also detects 2-fold repetition strictly inside
    // the current search path (within search_ply moves of the root) and reports
    // whether the current position already appeared earlier in the game/search.
    TerminalStatus search_terminal_status(int search_ply, bool& repeated_in_history) const;
    bool has_threefold_in_history() const;
    bool can_declare_win() const;

    // 手番側の指し手が相手玉に王手をかけるかを、手ごとに少ない計算で判定するための情報。
    struct CheckInfo {
        int king = -1;          // 相手玉の升（なければ -1）
        bool fallback = false;  // 相手玉に既に王手がかかった不正局面。gives_check(move) で判定する
        Bitboard discovered;    // 動くと開き王手になる自駒
        int discovered_count = 0;
        std::array<int, 8> discovered_squares{};
        std::array<Bitboard, 8> discovered_lines{};  // 候補ごとに、遮っている線（玉と飛び駒の間）
        std::array<Bitboard, 15> direct{};           // 駒種ごとに、その駒が着くと直接王手になる升
        Bitboard discovered_line(int square) const;
    };
    void prepare_check_info(CheckInfo& info) const;
    bool gives_check(const Move& move, const CheckInfo& info) const;
    bool gives_check(const Move& move) const;
    int static_exchange_eval(const Move& move) const;
    Position make_null_move() const;

    std::string move_to_usi(const Move& move) const;
    std::string to_sfen_without_ply() const;
    std::string to_sfen() const;

    Color side_to_move() const { return side_to_move_; }
    int ply_count() const { return ply_count_; }
    int piece_at(int square) const { return board_[square]; }
    std::uint64_t position_key() const { return position_key_; }
    std::uint64_t board_key() const { return board_key_; }
    std::uint64_t pawn_key() const { return pawn_key_; }
    std::uint64_t non_pawn_key(Color color) const { return non_pawn_key_[static_cast<int>(color)]; }
    int hand_count(Color color, PieceType type) const;
    bool is_in_check(Color color) const;
    bool side_to_move_in_check() const;
    bool has_non_pawn_material(Color color) const;
    int find_king(Color color) const;
    bool is_square_attacked(int square, Color by) const;
    bool has_pawn_on_file(Color color, int col) const;
    const Bitboard& occupied() const { return occupied_; }
    const Bitboard& color_bb(Color color) const { return color_bb_[static_cast<int>(color)]; }
    const Bitboard& piece_bb(Color color, PieceType type) const {
        return piece_bb_[static_cast<int>(color)][static_cast<int>(type)];
    }
    Bitboard step_attacks_from(int from, PieceType type, Color color) const;
    Bitboard attacks_from(int from, PieceType type, Color color, const Bitboard& occupied) const;
    Bitboard attackers_to(int square, Color by) const;
    Bitboard attackers_to(int square, Color by, const Bitboard& occupied) const;
    Bitboard check_targets(PieceType landing_type,
                           Color color,
                           int enemy_king,
                           const Bitboard& occupied) const;
    bool piece_attacks_square(int from, int target, PieceType type, Color color) const;
    static Bitboard between_squares(int from, int to);

private:
    // 千日手・連続王手の判定と置換表の文脈に使う、1 局面分の記録。
    struct StateRecord {
        std::uint64_t key = 0;      // position_key
        std::uint64_t context = 0;  // 開始局面からの経路を混ぜた値
        Color side_to_move = Color::Black;
        bool side_in_check = false;
        bool null_boundary = false;  // パスの直後。これより前の局面とは千日手を数えない
    };

    enum class MoveSelection : int {
        All = 0,
        Tactical,
        Checking,
        Quiet,
    };

    // 手番側の合法手生成に共通する情報
    struct GenState {
        Color color = Color::Black;
        Bitboard own_occ;
        Bitboard checkers;
        Bitboard pinned;
        Bitboard move_mask;  // 王手回避時に玉以外の駒が動ける升
        bool in_check = false;
        // ピンされた駒は方向ごとに高々 1 枚なので 8 枚まで
        int pin_count = 0;
        std::array<int, 8> pin_squares{};
        std::array<Bitboard, 8> pin_lines{};
        Bitboard pin_line(int square) const;
    };

    std::array<int, kSquareCount> board_{};
    std::array<std::array<int, kHandPieceKinds>, 2> hands_{};
    std::array<Bitboard, 2> color_bb_{};
    std::array<std::array<Bitboard, 15>, 2> piece_bb_{};
    std::array<int, 2> king_square_ = {-1, -1};
    Bitboard occupied_;
    Color side_to_move_ = Color::Black;
    int ply_count_ = 0;
    std::uint64_t position_key_ = 0;
    std::uint64_t board_key_ = 0;
    std::uint64_t pawn_key_ = 0;
    std::array<std::uint64_t, 2> non_pawn_key_{};
    // 開始局面（set_sfen）から現局面までの記録。末尾が現局面。
    // 盤面を直接編集した後と make_null_move の後は空から始まる。
    std::vector<StateRecord> history_;
    // history_ が空のとき（またはパスで切り詰めた後）の文脈
    std::uint64_t history_seed_ = 0;
    // パスをまたがない記録の position_key の下位 8 bit ごとの数（千日手判定の足切り）
    std::array<std::uint16_t, 256> rep_counts_{};
    int null_depth_ = 0;
    PositionRules rules_{};

    void clear();
    void add_piece(int square, Color color, PieceType type);
    void remove_piece(int square);
    void add_hand_piece(Color color, PieceType type);
    void remove_hand_piece(Color color, PieceType type);
    void generate_moves(std::vector<Move>& moves,
                        bool include_drops,
                        bool enforce_pawn_drop_mate,
                        MoveSelection selection) const;
    void prepare_gen_state(Color color, GenState& state) const;
    // king と slider_color の飛び駒の間にちょうど 1 枚だけある blocker_color の駒ごとに
    // visit(blocker, sniper) を呼ぶ（ピン・開き王手の候補）。
    template <typename Visit>
    void for_each_line_blocker(int king, Color slider_color, Color blocker_color, Visit&& visit) const;
    void generate_king_moves(const GenState& state,
                             MoveSelection selection,
                             const CheckInfo* check_info,
                             std::vector<Move>& moves) const;
    void generate_piece_moves(const GenState& state,
                              PieceType type,
                              MoveSelection selection,
                              const CheckInfo* check_info,
                              std::vector<Move>& moves) const;
    void add_move_variants(int from,
                           int to,
                           PieceType piece,
                           MoveSelection selection,
                           bool in_check,
                           std::vector<Move>& moves) const;
    void add_checking_variants(int from,
                               int to,
                               PieceType piece,
                               bool plain_checks,
                               bool promoted_checks,
                               std::vector<Move>& moves) const;
    void add_drop_moves(const GenState& state,
                        bool enforce_pawn_drop_mate,
                        MoveSelection selection,
                        const CheckInfo* check_info,
                        std::vector<Move>& moves) const;
    bool should_keep_generated_move(const Move& move,
                                    MoveSelection selection,
                                    bool in_check) const;
    bool is_legal_move(const Move& move, bool enforce_pawn_drop_mate) const;
    bool is_pawn_drop_mate(const Move& move) const;
    bool has_evasion(int king_square, bool allow_drops) const;
    void do_move_unchecked(const Move& move);
    Bitboard rook_attacks(int from, const Bitboard& occupied) const;
    Bitboard bishop_attacks(int from, const Bitboard& occupied) const;
    Bitboard lance_attacks(int from, Color color, const Bitboard& occupied) const;
    Bitboard slider_attackers_to(int square, Color by, const Bitboard& occupied) const;
    Bitboard aligned_sliders(int square, Color by) const;
    bool is_square_attacked_after_move(int square,
                                       Color by,
                                       const Move& move,
                                       PieceType moved_type) const;
    bool is_square_attacked_after_king_move(int square, Color by, int king_from) const;
    void reset_history(std::uint64_t seed);
    void push_history(std::uint64_t context, bool null_boundary);
    void drop_history_before_null();
    std::uint64_t history_context() const;
    // 千日手・連続王手の千日手。search_ply > 0 なら、根から search_ply 手以内の探索経路で
    // 2 回目に現れた局面も千日手とする。repeated_in_history には 2 回以上現れたかを返す。
    TerminalStatus repetition_status(int search_ply, bool* repeated_in_history) const;
    // 千日手以外の規則（トライ・手数制限・入玉宣言・持将棋）による終局。
    // cached_check なら、手数制限の王手の確認に履歴に記録した王手の有無を使う。
    TerminalStatus rule_terminal_status(bool cached_check) const;
    std::vector<Move> generate_legal_moves(bool include_drops,
                                           bool enforce_pawn_drop_mate,
                                           MoveSelection selection) const;
    bool is_try_rule_win(Color color) const;
    bool is_impasse_position() const;
    int handicap_entering_king_bonus(Color color) const;
    int declaration_threshold(Color color) const;
    int impasse_threshold(Color color) const;
    int impasse_points(Color color) const;
    int declaration_points(Color color) const;
    int pieces_in_opponent_camp(Color color) const;
    bool opponent_has_mate_in_one(Color defender) const;
};

}  // namespace shogi

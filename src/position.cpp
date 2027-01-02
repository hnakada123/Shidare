#include "position.h"

#include <algorithm>
#include <array>
#include <vector>

#include "movegen.h"
#include "notation.h"

namespace shogi {

namespace {

constexpr int kMaxHandCount = 18;
constexpr std::uint64_t kNullHistorySeed = 0xD1B54A32D192ED03ULL;

constexpr std::array<PieceType, 11> kStepPieces = {
    PieceType::Pawn,      PieceType::Knight,   PieceType::Silver, PieceType::Gold,
    PieceType::King,      PieceType::ProPawn,  PieceType::ProLance,
    PieceType::ProKnight, PieceType::ProSilver, PieceType::Horse, PieceType::Dragon,
};

struct ZobristTables {
    std::array<std::array<std::array<std::uint64_t, kSquareCount>, 15>, 2> board{};
    std::array<std::array<std::array<std::uint64_t, kMaxHandCount>, kHandPieceKinds>, 2> hand{};
    std::uint64_t side_to_move = 0;
};

constexpr std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t value = (state += 0x9E3779B97F4A7C15ULL);
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

constexpr std::uint64_t mix_context(std::uint64_t previous, std::uint64_t key) {
    std::uint64_t state = previous ^ (key + 0x9E3779B97F4A7C15ULL);
    return splitmix64(state);
}

ZobristTables build_zobrist() {
    ZobristTables z{};
    std::uint64_t seed = 0x7F4A7C159E3779B9ULL;
    for (int color = 0; color < 2; ++color) {
        for (int type = 0; type < 15; ++type) {
            for (int sq = 0; sq < kSquareCount; ++sq) {
                z.board[static_cast<std::size_t>(color)][static_cast<std::size_t>(type)]
                       [static_cast<std::size_t>(sq)] = splitmix64(seed);
            }
        }
        for (int idx = 0; idx < kHandPieceKinds; ++idx) {
            for (int cnt = 0; cnt < kMaxHandCount; ++cnt) {
                z.hand[static_cast<std::size_t>(color)][static_cast<std::size_t>(idx)]
                      [static_cast<std::size_t>(cnt)] = splitmix64(seed);
            }
        }
    }
    z.side_to_move = splitmix64(seed);
    return z;
}

const ZobristTables g_zobrist = build_zobrist();

inline int color_index(Color color) { return static_cast<int>(color); }
inline int type_index(PieceType type) { return static_cast<int>(type); }

void to_move_vector(const MoveList& src, std::vector<Move>& dst) {
    dst.clear();
    dst.reserve(src.size());
    for (const CompactMove m : src) {
        dst.push_back(m.to_move());
    }
}

}  // namespace

Position::Position(UninitializedTag) noexcept : st_(&root_state_) {}

Position::Position() : st_(&root_state_) {
    set_startpos();
}

Position::Position(const Position& other)
    : board_(other.board_),
      hands_(other.hands_),
      color_bb_(other.color_bb_),
      piece_bb_(other.piece_bb_),
      occupied_(other.occupied_),
      king_square_(other.king_square_),
      side_to_move_(other.side_to_move_),
      ply_count_(other.ply_count_),
      rules_(other.rules_),
      st_(&root_state_) {
    copy_state_chain_from(other);
}

Position& Position::operator=(const Position& other) {
    if (this == &other) return *this;
    board_ = other.board_;
    hands_ = other.hands_;
    color_bb_ = other.color_bb_;
    piece_bb_ = other.piece_bb_;
    occupied_ = other.occupied_;
    king_square_ = other.king_square_;
    side_to_move_ = other.side_to_move_;
    ply_count_ = other.ply_count_;
    rules_ = other.rules_;
    copy_state_chain_from(other);
    return *this;
}

Position::Position(Position&& other)
    : board_(other.board_),
      hands_(other.hands_),
      color_bb_(other.color_bb_),
      piece_bb_(other.piece_bb_),
      occupied_(other.occupied_),
      king_square_(other.king_square_),
      side_to_move_(other.side_to_move_),
      ply_count_(other.ply_count_),
      rules_(other.rules_),
      st_(&root_state_) {
    if (other.st_ == &other.root_state_) {
        root_state_ = other.root_state_;
        root_state_.previous = nullptr;
        st_ = &root_state_;
    } else if (other.owned_states_ && !other.owned_states_->empty() &&
               other.st_ == &other.owned_states_->back() &&
               other.owned_states_->front().previous == &other.root_state_) {
        root_state_ = other.root_state_;
        root_state_.previous = nullptr;
        owned_states_ = std::move(other.owned_states_);
        owned_states_->front().previous = &root_state_;
        st_ = &owned_states_->back();
        other.st_ = &other.root_state_;
    } else {
        copy_state_chain_from(other);
    }
}

Position& Position::operator=(Position&& other) {
    if (this == &other) return *this;
    board_ = other.board_;
    hands_ = other.hands_;
    color_bb_ = other.color_bb_;
    piece_bb_ = other.piece_bb_;
    occupied_ = other.occupied_;
    king_square_ = other.king_square_;
    side_to_move_ = other.side_to_move_;
    ply_count_ = other.ply_count_;
    rules_ = other.rules_;
    if (other.st_ == &other.root_state_) {
        owned_states_.reset();
        root_state_ = other.root_state_;
        root_state_.previous = nullptr;
        st_ = &root_state_;
    } else if (other.owned_states_ && !other.owned_states_->empty() &&
               other.st_ == &other.owned_states_->back() &&
               other.owned_states_->front().previous == &other.root_state_) {
        root_state_ = other.root_state_;
        root_state_.previous = nullptr;
        owned_states_ = std::move(other.owned_states_);
        owned_states_->front().previous = &root_state_;
        st_ = &owned_states_->back();
        other.st_ = &other.root_state_;
    } else {
        copy_state_chain_from(other);
    }
    return *this;
}

void Position::copy_state_chain_from(const Position& other) {
    if (other.st_ == nullptr || other.st_->previous == nullptr) {
        owned_states_.reset();
        root_state_ = (other.st_ != nullptr) ? *other.st_ : StateInfo{};
        root_state_.previous = nullptr;
        st_ = &root_state_;
        return;
    }

    std::vector<const StateInfo*> chain;
    chain.reserve(64);
    for (const StateInfo* cur = other.st_; cur != nullptr; cur = cur->previous) {
        chain.push_back(cur);
    }
    root_state_ = *chain.back();
    root_state_.previous = nullptr;

    ensure_owned_states();
    owned_states_->clear();
    const StateInfo* prev = &root_state_;
    for (std::size_t i = chain.size() - 1; i > 0; --i) {
        StateInfo node = *chain[i - 1];
        node.previous = prev;
        owned_states_->push_back(node);
        prev = &owned_states_->back();
    }
    st_ = prev;
}

void Position::ensure_owned_states() {
    if (!owned_states_) {
        owned_states_ = std::make_unique<std::deque<StateInfo>>();
    }
}

void Position::clear_internal() {
    board_.fill(0);
    hands_ = {Hand{}, Hand{}};
    color_bb_ = {Bitboard{}, Bitboard{}};
    for (auto& color_bits : piece_bb_) {
        for (auto& bb : color_bits) bb = Bitboard{};
    }
    occupied_ = Bitboard{};
    king_square_ = {-1, -1};
    side_to_move_ = Color::Black;
    ply_count_ = 0;
    owned_states_.reset();
    root_state_ = StateInfo{};
    st_ = &root_state_;
}

void Position::reset_root_state(std::uint64_t seed) {
    const std::uint64_t pk = st_->position_key;
    const std::uint64_t bk = st_->board_key;
    const std::uint64_t pwk = st_->pawn_key;
    const auto npk = st_->non_pawn_key;
    owned_states_.reset();
    root_state_ = StateInfo{};
    root_state_.position_key = pk;
    root_state_.board_key = bk;
    root_state_.pawn_key = pwk;
    root_state_.non_pawn_key = npk;
    root_state_.history_context = seed;
    root_state_.side_to_move = static_cast<std::uint8_t>(side_to_move_);
    root_state_.checkers_valid = false;
    root_state_.has_history_entry = false;
    st_ = &root_state_;
}

void Position::add_piece_raw(int square, Color color, PieceType type) {
    const int c = color_index(color);
    const int t = type_index(type);
    const std::uint64_t key = g_zobrist.board[c][t][square];
    root_state_.position_key ^= key;
    root_state_.board_key ^= key;
    if (type == PieceType::Pawn) {
        root_state_.pawn_key ^= key;
    } else if (type != PieceType::King) {
        root_state_.non_pawn_key[c] ^= key;
    }
    board_[static_cast<std::size_t>(square)] = static_cast<std::int8_t>(encode_piece(color, type));
    occupied_.set(square);
    color_bb_[c].set(square);
    piece_bb_[c][t].set(square);
    if (type == PieceType::King) {
        king_square_[c] = static_cast<std::int8_t>(square);
    }
}

void Position::remove_piece_raw(int square) {
    const int piece = board_[static_cast<std::size_t>(square)];
    if (is_empty(piece)) return;
    const Color color = piece_color(piece);
    const int c = color_index(color);
    const PieceType type = piece_type(piece);
    const int t = type_index(type);
    const std::uint64_t key = g_zobrist.board[c][t][square];
    root_state_.position_key ^= key;
    root_state_.board_key ^= key;
    if (type == PieceType::Pawn) {
        root_state_.pawn_key ^= key;
    } else if (type != PieceType::King) {
        root_state_.non_pawn_key[c] ^= key;
    }
    occupied_.reset(square);
    color_bb_[c].reset(square);
    piece_bb_[c][t].reset(square);
    board_[static_cast<std::size_t>(square)] = 0;
    if (type == PieceType::King) {
        king_square_[c] = -1;
    }
}

void Position::add_hand_raw(Color color, PieceType type) {
    const int c = color_index(color);
    const int idx = hand_index(type);
    if (idx <= 0 || idx >= kHandPieceKinds) return;
    const int count = hands_[c].count_index(idx);
    if (count >= 0 && count < kMaxHandCount) {
        const std::uint64_t hk = g_zobrist.hand[c][idx][count];
        root_state_.position_key ^= hk;
        if (type != PieceType::Pawn) root_state_.non_pawn_key[c] ^= hk;
    }
    hands_[c].add_index(idx);
}

void Position::remove_hand_raw(Color color, PieceType type) {
    const int c = color_index(color);
    const int idx = hand_index(type);
    if (idx <= 0 || idx >= kHandPieceKinds) return;
    const int cur = hands_[c].count_index(idx);
    if (cur <= 0) return;
    hands_[c].sub_index(idx);
    const int count = cur - 1;
    if (count < kMaxHandCount) {
        const std::uint64_t hk = g_zobrist.hand[c][idx][count];
        root_state_.position_key ^= hk;
        if (type != PieceType::Pawn) root_state_.non_pawn_key[c] ^= hk;
    }
}

void Position::finalize_sfen(Color stm, int ply) {
    side_to_move_ = stm;
    if (stm == Color::White) {
        root_state_.position_key ^= g_zobrist.side_to_move;
        root_state_.board_key ^= g_zobrist.side_to_move;
    }
    ply_count_ = ply;
    root_state_.history_context = mix_context(0ULL, root_state_.position_key);
    root_state_.side_to_move = static_cast<std::uint8_t>(stm);
    const int k = find_king(stm);
    root_state_.checkers = (k >= 0) ? attackers_to(k, opposite(stm)) : Bitboard{};
    root_state_.checkers_valid = true;
    root_state_.null_boundary = false;
    root_state_.has_history_entry = true;
    root_state_.plies_from_null = 0;
    root_state_.null_depth = 0;
    root_state_.previous = nullptr;
    owned_states_.reset();
    st_ = &root_state_;
}

void Position::set_startpos() {
    set_sfen(kStartposSfen);
}

bool Position::set_sfen(std::string_view sfen, bool tsume) {
    return notation::parse_sfen(sfen, *this, tsume);
}

void Position::clear_board() {
    clear_internal();
}

void Position::set_piece(int square, Color color, PieceType type) {
    if (square < 0 || square >= kSquareCount) return;
    reset_root_state(0ULL);
    remove_piece_raw(square);
    if (type != PieceType::Empty) {
        add_piece_raw(square, color, type);
    }
    root_state_.checkers_valid = false;
    root_state_.has_history_entry = false;
}

bool Position::set_hand_count(Color color, PieceType type, int count) {
    const int idx = static_cast<int>(type);
    if (idx < 1 || idx >= kHandPieceKinds || count < 0 || count > kMaxHandCount) {
        return false;
    }
    reset_root_state(0ULL);
    while (hands_[color_index(color)].count_index(idx) < count) {
        add_hand_raw(color, type);
    }
    while (hands_[color_index(color)].count_index(idx) > count) {
        remove_hand_raw(color, type);
    }
    root_state_.checkers_valid = false;
    root_state_.has_history_entry = false;
    return true;
}

void Position::set_side_to_move(Color color) {
    if (side_to_move_ != color) {
        reset_root_state(0ULL);
        side_to_move_ = color;
        root_state_.position_key ^= g_zobrist.side_to_move;
        root_state_.board_key ^= g_zobrist.side_to_move;
        root_state_.side_to_move = static_cast<std::uint8_t>(color);
        root_state_.checkers_valid = false;
        root_state_.has_history_entry = false;
    }
}

void Position::apply_board_move(CompactMove move, StateInfo& next_st, DirtyPiece* dirty) {
    const StateInfo* prev = st_;
    std::uint64_t pk = prev->position_key ^ g_zobrist.side_to_move;
    std::uint64_t bk = prev->board_key ^ g_zobrist.side_to_move;
    std::uint64_t pwk = prev->pawn_key;
    std::array<std::uint64_t, 2> npk = prev->non_pawn_key;

    const Color mover = side_to_move_;
    const int c = color_index(mover);
    const int to = move.to();
    const bool is_drop = move.is_drop();
    int captured = 0;

    if (is_drop) {
        const PieceType pt = move.piece();
        const int ti = type_index(pt);
        const std::uint64_t add_k = g_zobrist.board[c][ti][to];
        pk ^= add_k;
        bk ^= add_k;
        if (pt == PieceType::Pawn) {
            pwk ^= add_k;
        } else {
            npk[c] ^= add_k;
        }
        board_[static_cast<std::size_t>(to)] = static_cast<std::int8_t>(encode_piece(mover, pt));
        occupied_.set(to);
        color_bb_[c].set(to);
        piece_bb_[c][ti].set(to);

        const int prev_cnt = hands_[c].count_index(ti);
        if (prev_cnt > 0) {
            hands_[c].sub_index(ti);
            const int new_cnt = prev_cnt - 1;
            if (new_cnt < kMaxHandCount) {
                const std::uint64_t hk = g_zobrist.hand[c][ti][new_cnt];
                pk ^= hk;
                if (pt != PieceType::Pawn) npk[c] ^= hk;
            }
        }
    } else {
        const int from = move.from();
        const PieceType moving_type = piece_type(board_[static_cast<std::size_t>(from)]);
        const int mti = type_index(moving_type);
        if (mti <= 0 || mti >= 15) return;
        const int cap_piece = board_[static_cast<std::size_t>(to)];

        if (!is_empty(cap_piece)) {
            captured = cap_piece;
            const Color cap_color = piece_color(cap_piece);
            const int cc = color_index(cap_color);
            const PieceType cap_type = piece_type(cap_piece);
            const int cti = type_index(cap_type);

            const std::uint64_t cap_k = g_zobrist.board[cc][cti][to];
            pk ^= cap_k;
            bk ^= cap_k;
            if (cap_type == PieceType::Pawn) {
                pwk ^= cap_k;
            } else if (cap_type != PieceType::King) {
                npk[cc] ^= cap_k;
            }
            color_bb_[cc].reset(to);
            piece_bb_[cc][cti].reset(to);
            if (cap_type == PieceType::King) king_square_[cc] = -1;

            const PieceType unprom = unpromote(cap_type);
            const int hi = type_index(unprom);
            if (hi > 0 && hi < kHandPieceKinds) {
                const int cur_cnt = hands_[c].count_index(hi);
                if (cur_cnt >= 0 && cur_cnt < kMaxHandCount) {
                    const std::uint64_t hk = g_zobrist.hand[c][hi][cur_cnt];
                    pk ^= hk;
                    if (unprom != PieceType::Pawn) npk[c] ^= hk;
                }
                hands_[c].add_index(hi);
            }
        } else {
            occupied_.set(to);
        }

        const std::uint64_t rem_k = g_zobrist.board[c][mti][from];
        pk ^= rem_k;
        bk ^= rem_k;
        if (moving_type == PieceType::Pawn) {
            pwk ^= rem_k;
        } else if (moving_type != PieceType::King) {
            npk[c] ^= rem_k;
        }
        occupied_.reset(from);
        color_bb_[c].reset(from);
        piece_bb_[c][mti].reset(from);
        board_[static_cast<std::size_t>(from)] = 0;

        const PieceType landed_type = move.is_promote() ? promote(moving_type) : moving_type;
        const int lti = type_index(landed_type);
        if (lti <= 0 || lti >= 15) return;
        const std::uint64_t add_k = g_zobrist.board[c][lti][to];
        pk ^= add_k;
        bk ^= add_k;
        if (landed_type == PieceType::Pawn) {
            pwk ^= add_k;
        } else if (landed_type != PieceType::King) {
            npk[c] ^= add_k;
        }
        board_[static_cast<std::size_t>(to)] =
            static_cast<std::int8_t>(encode_piece(mover, landed_type));
        color_bb_[c].set(to);
        piece_bb_[c][lti].set(to);
        if (landed_type == PieceType::King) {
            king_square_[c] = static_cast<std::int8_t>(to);
        }
    }

    ++ply_count_;
    side_to_move_ = opposite(mover);

    next_st.position_key = pk;
    next_st.board_key = bk;
    next_st.pawn_key = pwk;
    next_st.non_pawn_key = npk;
    next_st.captured = static_cast<std::int8_t>(captured);
    next_st.side_to_move = static_cast<std::uint8_t>(side_to_move_);
    next_st.previous = prev;

    if (dirty != nullptr) {
        dirty->move = move.to_move();
        dirty->captured = static_cast<std::int8_t>(captured);
        dirty->landed = board_[static_cast<std::size_t>(to)];
        dirty->mover = static_cast<std::int8_t>(mover);
        if (is_drop) {
            dirty->hand_after = static_cast<std::uint8_t>(hands_[c].count(move.piece()));
        } else if (captured != 0) {
            dirty->hand_after = static_cast<std::uint8_t>(
                hands_[c].count(unpromote(piece_type(captured))));
        } else {
            dirty->hand_after = 0;
        }
        dirty->king_square = {king_square_[0], king_square_[1]};
        dirty->position_key = pk;
    }
}

void Position::revert_board_move(CompactMove move, int captured) {
    side_to_move_ = opposite(side_to_move_);
    --ply_count_;
    const Color mover = side_to_move_;
    const int c = color_index(mover);
    const int to = move.to();

    if (move.is_drop()) {
        const PieceType pt = move.piece();
        const int ti = type_index(pt);
        occupied_.reset(to);
        color_bb_[c].reset(to);
        piece_bb_[c][ti].reset(to);
        board_[static_cast<std::size_t>(to)] = 0;
        hands_[c].add_index(ti);
        return;
    }

    const int from = move.from();
    const PieceType landed_type = piece_type(board_[static_cast<std::size_t>(to)]);
    const PieceType orig_type = move.is_promote() ? unpromote(landed_type) : landed_type;
    const int lti = type_index(landed_type);
    const int oti = type_index(orig_type);

    color_bb_[c].reset(to);
    piece_bb_[c][lti].reset(to);

    occupied_.set(from);
    color_bb_[c].set(from);
    piece_bb_[c][oti].set(from);
    board_[static_cast<std::size_t>(from)] =
        static_cast<std::int8_t>(encode_piece(mover, orig_type));
    if (orig_type == PieceType::King) {
        king_square_[c] = static_cast<std::int8_t>(from);
    }

    if (!is_empty(captured)) {
        const Color cap_color = piece_color(captured);
        const int cc = color_index(cap_color);
        const PieceType cap_type = piece_type(captured);
        const int cti = type_index(cap_type);
        color_bb_[cc].set(to);
        piece_bb_[cc][cti].set(to);
        board_[static_cast<std::size_t>(to)] = static_cast<std::int8_t>(captured);
        if (cap_type == PieceType::King) {
            king_square_[cc] = static_cast<std::int8_t>(to);
        }
        const int hi = hand_index(cap_type);
        if (hi > 0 && hi < kHandPieceKinds) hands_[c].sub_index(hi);
    } else {
        occupied_.reset(to);
        board_[static_cast<std::size_t>(to)] = 0;
    }
}

void Position::do_move(CompactMove move, StateInfo& next_st, DirtyPiece* dirty) {
    const StateInfo* prev = st_;
    apply_board_move(move, next_st, dirty);
    next_st.history_context = mix_context(prev->history_context, next_st.position_key);
    next_st.plies_from_null =
        prev->has_history_entry ? static_cast<std::uint16_t>(prev->plies_from_null + 1) : 0;
    next_st.null_depth = prev->null_depth;
    next_st.null_boundary = false;
    next_st.has_history_entry = true;
    const StateInfo* same_side = (prev->has_history_entry && !prev->null_boundary) ? prev->previous : nullptr;
    if (same_side != nullptr && same_side->has_history_entry) {
        next_st.earlier_keys = same_side->earlier_keys;
        next_st.earlier_keys.insert(same_side->position_key);
    } else {
        next_st.earlier_keys.clear();
    }
    const int opp_king = find_king(side_to_move_);
    next_st.checkers =
        (opp_king >= 0) ? attackers_to(opp_king, opposite(side_to_move_)) : Bitboard{};
    next_st.checkers_valid = true;
    st_ = &next_st;
}

void Position::undo_move(CompactMove move) {
    const int captured = st_->captured;
    st_ = st_->previous;
    revert_board_move(move, captured);
}

void Position::tsume_keys_after(CompactMove move,
                                std::uint64_t& out_pos_key,
                                std::uint64_t& out_board_key) const noexcept {
    const StateInfo* prev = st_;
    std::uint64_t pk = prev->position_key ^ g_zobrist.side_to_move;
    std::uint64_t bk = prev->board_key ^ g_zobrist.side_to_move;
    const int c = color_index(side_to_move_);
    const int to = move.to();

    if (move.is_drop()) {
        const PieceType pt = move.piece();
        const int ti = type_index(pt);
        const std::uint64_t add_k = g_zobrist.board[c][ti][to];
        pk ^= add_k;
        bk ^= add_k;
        const int prev_cnt = hands_[c].count_index(ti);
        if (prev_cnt > 0) {
            const int new_cnt = prev_cnt - 1;
            if (new_cnt < kMaxHandCount) {
                pk ^= g_zobrist.hand[c][ti][new_cnt];
            }
        }
    } else {
        const int from = move.from();
        const PieceType moving_type = piece_type(board_[static_cast<std::size_t>(from)]);
        const int mti = type_index(moving_type);
        if (mti > 0 && mti < 15) {
            const int cap_piece = board_[static_cast<std::size_t>(to)];
            if (!is_empty(cap_piece)) {
                const int cc = color_index(piece_color(cap_piece));
                const PieceType cap_type = piece_type(cap_piece);
                const int cti = type_index(cap_type);
                const std::uint64_t cap_k = g_zobrist.board[cc][cti][to];
                pk ^= cap_k;
                bk ^= cap_k;
                const int hi = type_index(unpromote(cap_type));
                if (hi > 0 && hi < kHandPieceKinds) {
                    const int cur_cnt = hands_[c].count_index(hi);
                    if (cur_cnt >= 0 && cur_cnt < kMaxHandCount) {
                        pk ^= g_zobrist.hand[c][hi][cur_cnt];
                    }
                }
            }
            const std::uint64_t rem_k = g_zobrist.board[c][mti][from];
            pk ^= rem_k;
            bk ^= rem_k;
            const PieceType landed_type = move.is_promote() ? promote(moving_type) : moving_type;
            const int lti = type_index(landed_type);
            if (lti > 0 && lti < 15) {
                const std::uint64_t add_k = g_zobrist.board[c][lti][to];
                pk ^= add_k;
                bk ^= add_k;
            }
        }
    }

    out_pos_key = pk;
    out_board_key = bk;
}

void Position::do_tsume_move(CompactMove move, StateInfo& next_st, bool compute_checkers) noexcept {
    const StateInfo* prev = st_;
    std::uint64_t pk = prev->position_key ^ g_zobrist.side_to_move;
    std::uint64_t bk = prev->board_key ^ g_zobrist.side_to_move;

    const Color mover = side_to_move_;
    const int c = color_index(mover);
    const int to = move.to();
    int captured = 0;

    if (move.is_drop()) {
        const PieceType pt = move.piece();
        const int ti = type_index(pt);
        const std::uint64_t add_k = g_zobrist.board[c][ti][to];
        pk ^= add_k;
        bk ^= add_k;
        board_[static_cast<std::size_t>(to)] = static_cast<std::int8_t>(encode_piece(mover, pt));
        occupied_.set(to);
        color_bb_[c].set(to);
        piece_bb_[c][ti].set(to);

        const int prev_cnt = hands_[c].count_index(ti);
        if (prev_cnt > 0) {
            hands_[c].sub_index(ti);
            const int new_cnt = prev_cnt - 1;
            if (new_cnt < kMaxHandCount) {
                pk ^= g_zobrist.hand[c][ti][new_cnt];
            }
        }
    } else {
        const int from = move.from();
        const PieceType moving_type = piece_type(board_[static_cast<std::size_t>(from)]);
        const int mti = type_index(moving_type);
        if (mti > 0 && mti < 15) {
            const int cap_piece = board_[static_cast<std::size_t>(to)];
            if (!is_empty(cap_piece)) {
                captured = cap_piece;
                const int cc = color_index(piece_color(cap_piece));
                const PieceType cap_type = piece_type(cap_piece);
                const int cti = type_index(cap_type);
                const std::uint64_t cap_k = g_zobrist.board[cc][cti][to];
                pk ^= cap_k;
                bk ^= cap_k;
                color_bb_[cc].reset(to);
                piece_bb_[cc][cti].reset(to);
                if (cap_type == PieceType::King) king_square_[cc] = -1;

                const int hi = type_index(unpromote(cap_type));
                if (hi > 0 && hi < kHandPieceKinds) {
                    const int cur_cnt = hands_[c].count_index(hi);
                    if (cur_cnt >= 0 && cur_cnt < kMaxHandCount) {
                        pk ^= g_zobrist.hand[c][hi][cur_cnt];
                    }
                    hands_[c].add_index(hi);
                }
            } else {
                occupied_.set(to);
            }

            const std::uint64_t rem_k = g_zobrist.board[c][mti][from];
            pk ^= rem_k;
            bk ^= rem_k;
            occupied_.reset(from);
            color_bb_[c].reset(from);
            piece_bb_[c][mti].reset(from);
            board_[static_cast<std::size_t>(from)] = 0;

            const PieceType landed_type = move.is_promote() ? promote(moving_type) : moving_type;
            const int lti = type_index(landed_type);
            if (lti > 0 && lti < 15) {
                const std::uint64_t add_k = g_zobrist.board[c][lti][to];
                pk ^= add_k;
                bk ^= add_k;
                board_[static_cast<std::size_t>(to)] =
                    static_cast<std::int8_t>(encode_piece(mover, landed_type));
                color_bb_[c].set(to);
                piece_bb_[c][lti].set(to);
                if (landed_type == PieceType::King) {
                    king_square_[c] = static_cast<std::int8_t>(to);
                }
            }
        }
    }

    ++ply_count_;
    side_to_move_ = opposite(mover);

    next_st.position_key = pk;
    next_st.board_key = bk;
    next_st.captured = static_cast<std::int8_t>(captured);
    next_st.plies_from_null = 0;
    next_st.null_depth = 0;
    next_st.side_to_move = static_cast<std::uint8_t>(side_to_move_);
    next_st.null_boundary = false;
    next_st.has_history_entry = false;
    next_st.previous = prev;

    const int opp_king = find_king(side_to_move_);
    if (opp_king < 0) {
        next_st.checkers = Bitboard{};
        next_st.checkers_valid = true;
    } else if (compute_checkers) {
        next_st.checkers = attackers_to(opp_king, mover);
        next_st.checkers_valid = true;
    } else {
        next_st.checkers_valid = false;
    }
    st_ = &next_st;
}

void Position::do_null_move(StateInfo& next_st) {
    const StateInfo* prev = st_;
    side_to_move_ = opposite(side_to_move_);
    next_st.position_key = prev->position_key ^ g_zobrist.side_to_move;
    next_st.board_key = prev->board_key ^ g_zobrist.side_to_move;
    next_st.pawn_key = prev->pawn_key;
    next_st.non_pawn_key = prev->non_pawn_key;
    next_st.history_context = mix_context(kNullHistorySeed, next_st.position_key);
    next_st.captured = 0;
    next_st.plies_from_null = 0;
    next_st.null_depth = static_cast<std::uint16_t>(prev->null_depth + 1);
    next_st.side_to_move = static_cast<std::uint8_t>(side_to_move_);
    const int k = find_king(side_to_move_);
    next_st.checkers = (k >= 0) ? attackers_to(k, opposite(side_to_move_)) : Bitboard{};
    next_st.checkers_valid = true;
    next_st.null_boundary = true;
    next_st.has_history_entry = true;
    next_st.earlier_keys.clear();
    next_st.previous = prev;
    st_ = &next_st;
}

void Position::undo_null_move() {
    st_ = st_->previous;
    side_to_move_ = opposite(side_to_move_);
}

void Position::drop_history_before_null() {
    if (st_->null_depth == 0) return;
    std::vector<const StateInfo*> tail;
    for (const StateInfo* cur = st_; cur != nullptr; cur = cur->previous) {
        tail.push_back(cur);
        if (cur->null_boundary) break;
    }
    root_state_ = *tail.back();
    root_state_.null_boundary = false;
    root_state_.null_depth = 0;
    root_state_.plies_from_null = 0;
    root_state_.previous = nullptr;

    if (tail.size() == 1) {
        owned_states_.reset();
        st_ = &root_state_;
        return;
    }
    ensure_owned_states();
    owned_states_->clear();
    const StateInfo* prev = &root_state_;
    std::uint16_t dist = 0;
    for (std::size_t i = tail.size() - 1; i > 0; --i) {
        StateInfo node = *tail[i - 1];
        node.null_boundary = false;
        node.null_depth = 0;
        node.plies_from_null = ++dist;
        node.previous = prev;
        owned_states_->push_back(node);
        prev = &owned_states_->back();
    }
    st_ = prev;
}

bool Position::do_move(const Move& move) {
    if (!move.is_valid()) return false;
    drop_history_before_null();
    ensure_owned_states();
    owned_states_->emplace_back();
    StateInfo& next_st = owned_states_->back();
    do_move(CompactMove::from_move(move), next_st);
    return true;
}

void Position::make_move(const Move& move, MoveUndo& undo) {
    const StateInfo* prev = st_;
    undo.prev_st = prev;
    if (prev == &scratch_state_) {
        undo.saved_position_key = scratch_state_.position_key;
        undo.saved_board_key = scratch_state_.board_key;
        undo.saved_pawn_key = scratch_state_.pawn_key;
        undo.saved_non_pawn_key = scratch_state_.non_pawn_key;
        undo.saved_side_to_move = scratch_state_.side_to_move;
    } else {
        scratch_state_.history_context = prev->history_context;
        scratch_state_.plies_from_null = prev->plies_from_null;
        scratch_state_.null_depth = prev->null_depth;
        scratch_state_.null_boundary = false;
        scratch_state_.has_history_entry = false;
        scratch_state_.checkers_valid = false;
        scratch_state_.previous = prev;
    }
    const StateInfo* base_previous = scratch_state_.previous;
    apply_board_move(CompactMove::from_move(move), scratch_state_, nullptr);
    undo.captured = scratch_state_.captured;
    scratch_state_.previous = base_previous;
    st_ = &scratch_state_;
}

void Position::unmake_move(const Move& move, const MoveUndo& undo) {
    if (undo.prev_st == &scratch_state_) {
        scratch_state_.position_key = undo.saved_position_key;
        scratch_state_.board_key = undo.saved_board_key;
        scratch_state_.pawn_key = undo.saved_pawn_key;
        scratch_state_.non_pawn_key = undo.saved_non_pawn_key;
        scratch_state_.side_to_move = undo.saved_side_to_move;
        st_ = &scratch_state_;
    } else {
        st_ = undo.prev_st;
    }
    revert_board_move(CompactMove::from_move(move), undo.captured);
}

void Position::make_search_move(const Move& move, MoveUndo& undo) {
    do_move(CompactMove::from_move(move), undo.state);
    undo.captured = undo.state.captured;
}

void Position::unmake_search_move(const Move& move, const MoveUndo& undo) {
    st_ = undo.state.previous;
    revert_board_move(CompactMove::from_move(move), undo.captured);
}

void Position::make_search_null_move() {
    ensure_owned_states();
    owned_states_->emplace_back();
    StateInfo& next_st = owned_states_->back();
    do_null_move(next_st);
}

void Position::unmake_search_null_move() {
    undo_null_move();
    owned_states_->pop_back();
}

Position Position::make_null_move() const {
    Position next = *this;
    next.reset_root_state(kNullHistorySeed);
    next.side_to_move_ = opposite(next.side_to_move_);
    next.root_state_.position_key ^= g_zobrist.side_to_move;
    next.root_state_.board_key ^= g_zobrist.side_to_move;
    next.root_state_.side_to_move = static_cast<std::uint8_t>(next.side_to_move_);
    return next;
}

std::uint64_t Position::transposition_key() const {
    std::uint64_t context = mix_context(st_->history_context, st_->position_key);
    context = mix_context(context, static_cast<std::uint64_t>(ply_count_));
    context = mix_context(context, static_cast<std::uint64_t>(rules_.max_moves_to_draw));
    return mix_context(context,
                       static_cast<std::uint64_t>(rules_.entering_king_rule) * 2U +
                           static_cast<unsigned>(rules_.generate_all_legal_moves));
}

TerminalStatus Position::repetition_status(int search_ply, bool* repeated_in_history) const {
    if (repeated_in_history) *repeated_in_history = false;
    if (!st_->has_history_entry || st_->plies_from_null < 4) return {};

    const std::uint64_t cur_key = st_->position_key;
    if (!st_->earlier_keys.may_contain(cur_key)) return {};
    int occurrences = 1;
    bool search_loop = false;
    const StateInfo* match_node = nullptr;

    // 同一局面は必ず同手番（偶数手前）にしか現れないため、2 手刻みで高速走査する。
    int dist = 0;
    const StateInfo* p = st_;
    while (true) {
        if (p->null_boundary) break;
        const StateInfo* s1 = p->previous;
        if (s1 == nullptr || !s1->has_history_entry || s1->null_boundary) break;
        const StateInfo* s2 = s1->previous;
        if (s2 == nullptr || !s2->has_history_entry) break;
        p = s2;
        dist += 2;
        if (p->position_key == cur_key) {
            ++occurrences;
            match_node = p;
            if (occurrences >= 4) break;
            if (search_ply > 0 && dist <= search_ply && occurrences >= 2) {
                search_loop = true;
                break;
            }
        }
    }

    if (repeated_in_history) *repeated_in_history = occurrences >= 2;
    if (occurrences < 4 && !search_loop) return {};

    // 千日手が実際に成立した場合だけ 1 手ずつ連続王手を判定する。
    std::array<bool, 2> continuous_check = {true, true};
    std::array<bool, 2> seen_move = {false, false};
    for (const StateInfo* cur = st_; cur != nullptr && cur != match_node; cur = cur->previous) {
        const Color stm = static_cast<Color>(cur->side_to_move);
        const int mover = color_index(opposite(stm));
        seen_move[mover] = true;
        continuous_check[mover] = continuous_check[mover] && cur->checkers.any();
    }

    const int opponent = color_index(opposite(side_to_move_));
    const int own = color_index(side_to_move_);
    if (seen_move[opponent] && continuous_check[opponent]) {
        return {TerminalOutcome::Win, TerminalReason::PerpetualCheck};
    }
    if (seen_move[own] && continuous_check[own]) {
        return {TerminalOutcome::Loss, TerminalReason::PerpetualCheck};
    }
    return {TerminalOutcome::Draw, TerminalReason::Repetition};
}

TerminalStatus Position::search_terminal_status(int search_ply, bool& repeated_in_history) const {
    const TerminalStatus rep = repetition_status(search_ply, &repeated_in_history);
    if (rep.is_terminal()) return rep;
    return rules::rule_terminal_status(*this, true);
}

TerminalStatus Position::terminal_status() const {
    const TerminalStatus rep = repetition_status(0, nullptr);
    if (rep.is_terminal()) return rep;
    return rules::rule_terminal_status(*this, false);
}

bool Position::has_threefold_in_history() const {
    if (st_->null_depth != 0) return true;
    std::vector<std::uint64_t> keys;
    keys.reserve(static_cast<std::size_t>(st_->plies_from_null) + 1);
    for (const StateInfo* cur = st_; cur != nullptr; cur = cur->previous) {
        if (cur->has_history_entry) keys.push_back(cur->position_key);
        if (cur->null_boundary) break;
    }
    std::sort(keys.begin(), keys.end());
    for (std::size_t i = 2; i < keys.size(); ++i) {
        if (keys[i] == keys[i - 2]) return true;
    }
    return false;
}

bool Position::can_declare_win() const {
    return rules::can_declare_win(*this);
}

void Position::prepare_check_info(CheckInfo& info) const {
    const Color color = side_to_move_;
    const Color enemy = opposite(color);
    const int c = color_index(color);
    const int ek = find_king(enemy);
    info.king = ek;
    info.fallback = false;
    info.discovered = Bitboard{};
    if (ek < 0) return;

    const Bitboard pawn_att = attacks::step_attackers_mask(ek, PieceType::Pawn, color);
    const Bitboard knight_att = attacks::step_attackers_mask(ek, PieceType::Knight, color);
    const Bitboard silver_att = attacks::step_attackers_mask(ek, PieceType::Silver, color);
    const Bitboard gold_att = attacks::step_attackers_mask(ek, PieceType::Gold, color);
    const Bitboard king_att = attacks::step_attackers_mask(ek, PieceType::King, color);
    const Bitboard lance_att = attacks::lance_attacks(ek, enemy, occupied_);
    const Bitboard bishop_att = attacks::bishop_attacks(ek, occupied_);
    const Bitboard rook_att = attacks::rook_attacks(ek, occupied_);

    const auto& pb = piece_bb_[c];
    const Bitboard existing =
        (pb[type_index(PieceType::Pawn)] & pawn_att) |
        (pb[type_index(PieceType::Knight)] & knight_att) |
        (pb[type_index(PieceType::Silver)] & silver_att) |
        ((pb[type_index(PieceType::Gold)] | pb[type_index(PieceType::ProPawn)] |
          pb[type_index(PieceType::ProLance)] | pb[type_index(PieceType::ProKnight)] |
          pb[type_index(PieceType::ProSilver)]) &
         gold_att) |
        (pb[type_index(PieceType::Lance)] & lance_att) |
        ((pb[type_index(PieceType::Bishop)] | pb[type_index(PieceType::Horse)]) & bishop_att) |
        ((pb[type_index(PieceType::Rook)] | pb[type_index(PieceType::Dragon)]) & rook_att) |
        ((pb[type_index(PieceType::King)] | pb[type_index(PieceType::Horse)] |
          pb[type_index(PieceType::Dragon)]) &
         king_att);
    if (existing.any()) {
        info.fallback = true;
        return;
    }

    info.direct[type_index(PieceType::Empty)] = Bitboard{};
    info.direct[type_index(PieceType::Pawn)] = pawn_att;
    info.direct[type_index(PieceType::Lance)] = lance_att;
    info.direct[type_index(PieceType::Knight)] = knight_att;
    info.direct[type_index(PieceType::Silver)] = silver_att;
    info.direct[type_index(PieceType::Gold)] = gold_att;
    info.direct[type_index(PieceType::Bishop)] = bishop_att;
    info.direct[type_index(PieceType::Rook)] = rook_att;
    info.direct[type_index(PieceType::King)] = Bitboard{};
    info.direct[type_index(PieceType::ProPawn)] = gold_att;
    info.direct[type_index(PieceType::ProLance)] = gold_att;
    info.direct[type_index(PieceType::ProKnight)] = gold_att;
    info.direct[type_index(PieceType::ProSilver)] = gold_att;
    info.direct[type_index(PieceType::Horse)] = king_att | bishop_att;
    info.direct[type_index(PieceType::Dragon)] = king_att | rook_att;

    Bitboard snipers = aligned_sliders(ek, color);
    while (snipers.any()) {
        const int sniper = snipers.pop_lsb();
        const Bitboard blockers = attacks::between_bb(ek, sniper) & occupied_;
        if (blockers.any() && !blockers.more_than_one()) {
            const int blocker = blockers.lsb();
            if (color_bb_[c].test(blocker)) info.discovered.set(blocker);
        }
    }
}

bool Position::gives_check(CompactMove move, const CheckInfo& info) const {
    if (!move.is_valid()) return false;
    if (info.fallback) return gives_check(move);
    if (info.king < 0) return false;
    const PieceType landed =
        move.is_drop() ? move.piece() : (move.is_promote() ? promote(move.piece()) : move.piece());
    if (info.direct[type_index(landed)].test(move.to())) return true;
    if (!move.is_drop() && info.discovered.test(move.from())) {
        return !attacks::line_bb(info.king, move.from()).test(move.to());
    }
    return false;
}

bool Position::gives_check(const Move& move, const CheckInfo& info) const {
    if (!move.is_valid()) return false;
    return gives_check(CompactMove::from_move(move), info);
}

bool Position::is_square_attacked_after_move(int square,
                                             Color by,
                                             CompactMove move,
                                             PieceType moved_type) const {
    const int c = color_index(by);
    const Bitboard to_bb = square_bb(move.to());
    Bitboard occ = occupied_ | to_bb;
    Bitboard removed;
    if (!move.is_drop()) {
        removed = square_bb(move.from());
        occ &= ~removed;
    }
    const auto pieces_after = [&](PieceType type) {
        Bitboard bb = piece_bb_[c][type_index(type)] & ~removed;
        if (type == moved_type) bb |= to_bb;
        return bb;
    };

    for (const PieceType type : kStepPieces) {
        if ((pieces_after(type) & attacks::step_attackers_mask(square, type, by)).any()) {
            return true;
        }
    }
    const Bitboard rooks = pieces_after(PieceType::Rook) | pieces_after(PieceType::Dragon);
    if (rooks.any() && (rooks & attacks::rook_attacks(square, occ)).any()) return true;
    const Bitboard bishops = pieces_after(PieceType::Bishop) | pieces_after(PieceType::Horse);
    if (bishops.any() && (bishops & attacks::bishop_attacks(square, occ)).any()) return true;
    const Bitboard lances = pieces_after(PieceType::Lance);
    return lances.any() && (lances & attacks::lance_attacks(square, opposite(by), occ)).any();
}

bool Position::gives_check(CompactMove move) const {
    if (!move.is_valid()) return false;
    const Color attacker = side_to_move_;
    const int king_sq = find_king(opposite(attacker));
    if (king_sq == -1) return false;

    PieceType moved_type = move.piece();
    if (!move.is_drop()) {
        const int moving_piece = piece_at(move.from());
        if (is_empty(moving_piece) || piece_color(moving_piece) != attacker) return false;
        moved_type =
            move.is_promote() ? promote(piece_type(moving_piece)) : piece_type(moving_piece);
    }
    return is_square_attacked_after_move(king_sq, attacker, move, moved_type);
}

bool Position::gives_check(const Move& move) const {
    if (!move.is_valid()) return false;
    return gives_check(CompactMove::from_move(move));
}

std::string Position::move_to_usi(const Move& move) const {
    return notation::move_to_usi(move);
}

std::string Position::move_to_usi(CompactMove move) const {
    return notation::move_to_usi(move);
}

std::string Position::to_sfen_without_ply() const {
    return notation::to_sfen_without_ply(*this);
}

std::string Position::to_sfen() const {
    return notation::to_sfen(*this);
}

std::optional<Move> Position::parse_usi_move(std::string_view move_text) const {
    return notation::parse_usi_move(*this, move_text);
}

bool Position::apply_usi_move(std::string_view move_text) {
    const auto move = parse_usi_move(move_text);
    if (!move) return false;
    return do_move(*move);
}

std::vector<Move> Position::generate_legal_moves() const {
    std::vector<Move> moves;
    generate_legal_moves(moves);
    return moves;
}

std::vector<Move> Position::generate_legal_moves(bool include_drops,
                                                 bool enforce_pawn_drop_mate) const {
    MoveList list;
    movegen::generate_moves<GenType::All>(*this, list, include_drops, enforce_pawn_drop_mate);
    std::vector<Move> moves;
    to_move_vector(list, moves);
    return moves;
}

std::vector<Move> Position::generate_search_legal_moves() const {
    return generate_legal_moves();
}

std::vector<Move> Position::generate_quiescence_moves() const {
    std::vector<Move> moves;
    generate_quiescence_moves(moves);
    return moves;
}

std::vector<Move> Position::generate_checking_moves() const {
    std::vector<Move> moves;
    generate_checking_moves(moves);
    return moves;
}

void Position::generate_legal_moves(std::vector<Move>& moves) const {
    MoveList list;
    movegen::generate_moves<GenType::All>(*this, list);
    to_move_vector(list, moves);
}

void Position::generate_search_legal_moves(std::vector<Move>& moves) const {
    generate_legal_moves(moves);
}

void Position::generate_quiescence_moves(std::vector<Move>& moves) const {
    MoveList list;
    movegen::generate_moves<GenType::Tactical>(*this, list);
    to_move_vector(list, moves);
}

void Position::generate_quiet_moves(std::vector<Move>& moves) const {
    MoveList list;
    movegen::generate_moves<GenType::Quiets>(*this, list);
    to_move_vector(list, moves);
}

void Position::generate_checking_moves(std::vector<Move>& moves) const {
    MoveList list;
    movegen::generate_moves<GenType::Checks>(*this, list);
    to_move_vector(list, moves);
}

bool Position::has_legal_move() const {
    return movegen::has_legal_move(*this);
}

bool Position::is_legal_move(const Move& move) const {
    return movegen::is_legal_move(*this, move, true);
}

bool Position::is_legal_move(CompactMove move) const {
    return movegen::is_legal_move(*this, move, true);
}

Bitboard Position::step_attacks_from(int from, PieceType type, Color color) const {
    return attacks::step_attacks(from, type, color);
}

Bitboard Position::attacks_from(int from, PieceType type, Color color,
                                const Bitboard& occupied) const {
    return attacks::attacks_from(from, type, color, occupied);
}

Bitboard Position::aligned_sliders(int square, Color by) const {
    const auto& bb = piece_bb_[color_index(by)];
    return ((bb[type_index(PieceType::Rook)] | bb[type_index(PieceType::Dragon)]) &
            attacks::rook_line(square)) |
           ((bb[type_index(PieceType::Bishop)] | bb[type_index(PieceType::Horse)]) &
            attacks::bishop_line(square)) |
           (bb[type_index(PieceType::Lance)] & attacks::lance_line(square, opposite(by)));
}

Bitboard Position::slider_attackers_to(int square, Color by, const Bitboard& occupied) const {
    const auto& bb = piece_bb_[color_index(by)];
    Bitboard attackers{};
    const Bitboard rooks = bb[type_index(PieceType::Rook)] | bb[type_index(PieceType::Dragon)];
    if ((rooks & attacks::rook_line(square)).any()) {
        attackers |= rooks & attacks::rook_attacks(square, occupied);
    }
    const Bitboard bishops = bb[type_index(PieceType::Bishop)] | bb[type_index(PieceType::Horse)];
    if ((bishops & attacks::bishop_line(square)).any()) {
        attackers |= bishops & attacks::bishop_attacks(square, occupied);
    }
    const Bitboard lances = bb[type_index(PieceType::Lance)];
    if ((lances & attacks::lance_line(square, opposite(by))).any()) {
        attackers |= lances & attacks::lance_attacks(square, opposite(by), occupied);
    }
    return attackers;
}

Bitboard Position::attackers_to(int square, Color by, const Bitboard& occupied) const {
    const int c = color_index(by);
    const auto& bb = piece_bb_[c];
    const Bitboard golds =
        bb[type_index(PieceType::Gold)] | bb[type_index(PieceType::ProPawn)] |
        bb[type_index(PieceType::ProLance)] | bb[type_index(PieceType::ProKnight)] |
        bb[type_index(PieceType::ProSilver)];
    const Bitboard king = bb[type_index(PieceType::King)];
    const Bitboard steps =
        (bb[type_index(PieceType::Pawn)] & attacks::step_attackers_mask(square, PieceType::Pawn, by)) |
        (bb[type_index(PieceType::Knight)] & attacks::step_attackers_mask(square, PieceType::Knight, by)) |
        (bb[type_index(PieceType::Silver)] & attacks::step_attackers_mask(square, PieceType::Silver, by)) |
        (golds & attacks::step_attackers_mask(square, PieceType::Gold, by)) |
        ((bb[type_index(PieceType::Horse)] | king) &
         attacks::step_attackers_mask(square, PieceType::Horse, by)) |
        ((bb[type_index(PieceType::Dragon)] | king) &
         attacks::step_attackers_mask(square, PieceType::Dragon, by));
    return steps | slider_attackers_to(square, by, occupied);
}

Bitboard Position::attackers_to(int square, const Bitboard& occupied) const {
    const auto& black = piece_bb_[0];
    const auto& white = piece_bb_[1];
    const auto both = [&](PieceType type) { return black[type_index(type)] | white[type_index(type)]; };
    Bitboard steps =
        ((both(PieceType::Horse) | both(PieceType::King)) &
         attacks::step_attackers_mask(square, PieceType::Horse, Color::Black)) |
        ((both(PieceType::Dragon) | both(PieceType::King)) &
         attacks::step_attackers_mask(square, PieceType::Dragon, Color::Black));
    for (const Color by : {Color::Black, Color::White}) {
        const auto& bb = piece_bb_[color_index(by)];
        const Bitboard golds =
            bb[type_index(PieceType::Gold)] | bb[type_index(PieceType::ProPawn)] |
            bb[type_index(PieceType::ProLance)] | bb[type_index(PieceType::ProKnight)] |
            bb[type_index(PieceType::ProSilver)];
        steps |= (bb[type_index(PieceType::Pawn)] & attacks::step_attackers_mask(square, PieceType::Pawn, by)) |
                 (bb[type_index(PieceType::Knight)] & attacks::step_attackers_mask(square, PieceType::Knight, by)) |
                 (bb[type_index(PieceType::Silver)] & attacks::step_attackers_mask(square, PieceType::Silver, by)) |
                 (golds & attacks::step_attackers_mask(square, PieceType::Gold, by));
    }
    Bitboard candidates = aligned_sliders(square, Color::Black) | aligned_sliders(square, Color::White);
    while (candidates.any()) {
        const int from = candidates.pop_lsb();
        if ((attacks::between_bb(square, from) & occupied).none()) steps.set(from);
    }
    return steps;
}

Bitboard Position::attackers_to(int square, Color by) const {
    return attackers_to(square, by, occupied_);
}

Bitboard Position::check_targets(PieceType landing_type,
                                 Color color,
                                 int enemy_king,
                                 const Bitboard& occupied) const {
    return attacks::check_targets(landing_type, color, enemy_king, occupied);
}

bool Position::piece_attacks_square(int from, int target, PieceType type, Color color) const {
    return attacks::attacks_from(from, type, color, occupied_).test(target);
}

Bitboard Position::between_squares(int from, int to) {
    if (from < 0 || from >= kSquareCount || to < 0 || to >= kSquareCount) return Bitboard{};
    return attacks::between_bb(from, to);
}

bool Position::is_in_check(Color color) const {
    const int king_sq = find_king(color);
    if (king_sq == -1) return false;
    return attackers_to(king_sq, opposite(color)).any();
}

bool Position::side_to_move_in_check() const {
    if (st_->checkers_valid) return st_->checkers.any();
    return is_in_check(side_to_move_);
}

bool Position::has_non_pawn_material(Color color) const {
    const int c = color_index(color);
    const Bitboard non_pawn =
        color_bb_[c] & ~(piece_bb_[c][type_index(PieceType::King)] |
                         piece_bb_[c][type_index(PieceType::Pawn)]);
    if (non_pawn.any()) return true;
    return hands_[c].has_non_pawn();
}

bool Position::is_square_attacked(int square, Color by, const Bitboard& occupied) const {
    const int c = color_index(by);
    const auto& bb = piece_bb_[c];
    const Bitboard golds =
        bb[type_index(PieceType::Gold)] | bb[type_index(PieceType::ProPawn)] |
        bb[type_index(PieceType::ProLance)] | bb[type_index(PieceType::ProKnight)] |
        bb[type_index(PieceType::ProSilver)];
    const Bitboard king = bb[type_index(PieceType::King)];
    const Bitboard steps =
        (bb[type_index(PieceType::Pawn)] & attacks::step_attackers_mask(square, PieceType::Pawn, by)) |
        (bb[type_index(PieceType::Knight)] & attacks::step_attackers_mask(square, PieceType::Knight, by)) |
        (bb[type_index(PieceType::Silver)] & attacks::step_attackers_mask(square, PieceType::Silver, by)) |
        (golds & attacks::step_attackers_mask(square, PieceType::Gold, by)) |
        ((bb[type_index(PieceType::Horse)] | king) &
         attacks::step_attackers_mask(square, PieceType::Horse, by)) |
        ((bb[type_index(PieceType::Dragon)] | king) &
         attacks::step_attackers_mask(square, PieceType::Dragon, by));
    if (steps.any()) return true;
    const Bitboard rooks = bb[type_index(PieceType::Rook)] | bb[type_index(PieceType::Dragon)];
    if ((rooks & attacks::rook_line(square)).any() &&
        (rooks & attacks::rook_attacks(square, occupied)).any()) {
        return true;
    }
    const Bitboard bishops = bb[type_index(PieceType::Bishop)] | bb[type_index(PieceType::Horse)];
    if ((bishops & attacks::bishop_line(square)).any() &&
        (bishops & attacks::bishop_attacks(square, occupied)).any()) {
        return true;
    }
    const Bitboard lances = bb[type_index(PieceType::Lance)];
    if ((lances & attacks::lance_line(square, opposite(by))).any() &&
        (lances & attacks::lance_attacks(square, opposite(by), occupied)).any()) {
        return true;
    }
    return false;
}

bool Position::is_square_attacked(int square, Color by) const {
    return is_square_attacked(square, by, occupied_);
}

bool Position::is_square_attacked_except(int square, Color by, const Bitboard& occupied,
                                         int except_sq) const {
    const Bitboard mask = (except_sq >= 0) ? ~square_bb(except_sq) : Bitboard::all();
    const int c = color_index(by);
    const auto& bb = piece_bb_[c];
    const Bitboard golds =
        bb[type_index(PieceType::Gold)] | bb[type_index(PieceType::ProPawn)] |
        bb[type_index(PieceType::ProLance)] | bb[type_index(PieceType::ProKnight)] |
        bb[type_index(PieceType::ProSilver)];
    const Bitboard king = bb[type_index(PieceType::King)];
    const Bitboard steps =
        ((bb[type_index(PieceType::Pawn)] & attacks::step_attackers_mask(square, PieceType::Pawn, by)) |
         (bb[type_index(PieceType::Knight)] & attacks::step_attackers_mask(square, PieceType::Knight, by)) |
         (bb[type_index(PieceType::Silver)] & attacks::step_attackers_mask(square, PieceType::Silver, by)) |
         (golds & attacks::step_attackers_mask(square, PieceType::Gold, by)) |
         ((bb[type_index(PieceType::Horse)] | king) &
          attacks::step_attackers_mask(square, PieceType::Horse, by)) |
         ((bb[type_index(PieceType::Dragon)] | king) &
          attacks::step_attackers_mask(square, PieceType::Dragon, by))) &
        mask;
    if (steps.any()) return true;
    const Bitboard rooks =
        (bb[type_index(PieceType::Rook)] | bb[type_index(PieceType::Dragon)]) & mask;
    if ((rooks & attacks::rook_line(square)).any() &&
        (rooks & attacks::rook_attacks(square, occupied)).any()) {
        return true;
    }
    const Bitboard bishops =
        (bb[type_index(PieceType::Bishop)] | bb[type_index(PieceType::Horse)]) & mask;
    if ((bishops & attacks::bishop_line(square)).any() &&
        (bishops & attacks::bishop_attacks(square, occupied)).any()) {
        return true;
    }
    const Bitboard lances = bb[type_index(PieceType::Lance)] & mask;
    if ((lances & attacks::lance_line(square, opposite(by))).any() &&
        (lances & attacks::lance_attacks(square, opposite(by), occupied)).any()) {
        return true;
    }
    return false;
}

bool Position::has_pawn_on_file(Color color, int col) const {
    return (piece_bb_[color_index(color)][type_index(PieceType::Pawn)] & attacks::file_bb(col)).any();
}

}  // namespace shogi

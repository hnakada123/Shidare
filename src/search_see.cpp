#include "search_see.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "attacks.h"
#include "position.h"

namespace shogi {

namespace {

constexpr int capture_value(PieceType type) {
    return piece_value(type) + piece_value(unpromote(type));
}

// 駒種ごとの capture_value はすべて互いに異なるため、この厳密な昇順で最小価値攻撃駒を選べる。
constexpr std::array<PieceType, 14> kSeePieceOrder = {
    PieceType::Pawn,      // 200
    PieceType::Lance,     // 600
    PieceType::Knight,    // 640
    PieceType::ProPawn,   // 650
    PieceType::ProLance,  // 850
    PieceType::ProKnight, // 870
    PieceType::Silver,    // 900
    PieceType::ProSilver, // 1000
    PieceType::Gold,      // 1100
    PieceType::Bishop,    // 1600
    PieceType::Horse,     // 1750
    PieceType::Rook,      // 2000
    PieceType::Dragon,    // 2150
    PieceType::King,      // kInfinity
};

// 歩成りの最大成り価値上昇（550 - 100 = 450）。see_ge の厳密早期確定に用いる。
constexpr int kMaxPromotionGain = piece_value(PieceType::ProPawn) - piece_value(PieceType::Pawn);

struct SelectedAttacker {
    int from = -1;
    PieceType base_type = PieceType::Empty;
    PieceType landing_type = PieceType::Empty;

    int promotion_gain() const { return piece_value(landing_type) - piece_value(base_type); }
};

// 1 つの升をめぐる取り合いの状態。取り返せる駒を価値の低い順に取り出す。
class ExchangeState {
public:
    ExchangeState(const Position& position, int from, int to, bool is_drop)
        : position_(position), to_(to), occupied_(position.occupied()), remaining_(occupied_) {
        remaining_.reset(to);
        occupied_.set(to);
        if (!is_drop) {
            remaining_.reset(from);
            occupied_.reset(from);
        }
        attackers_ = position.attackers_to(to, occupied_) & remaining_;
    }

    // side が次に取り返す駒を盤上から取り除いて返す。合法に取り返せなければ from < 0。
    // 王手放置・玉の自殺手を除いた最小価値（同価値なら最小 from 升）の駒を選ぶ。
    SelectedAttacker take_next(Color side) {
        const Bitboard side_attackers = attackers_ & position_.color_bb(side);
        if (side_attackers.none()) return {};
        for (const PieceType type : kSeePieceOrder) {
            Bitboard bb = side_attackers & position_.piece_bb(side, type);
            if (bb.none()) continue;
            int best_from = -1;
            while (bb.any()) {
                const int from = bb.pop_lsb();
                if (best_from >= 0 && from >= best_from) continue;
                if (leaves_king_attacked(side, type, from)) continue;
                best_from = from;
            }
            if (best_from < 0) continue;
            remove(best_from);
            const bool promo = can_promote(type) &&
                               (is_in_promotion_zone(side, square_row(best_from)) ||
                                is_in_promotion_zone(side, square_row(to_)));
            return SelectedAttacker{best_from, type, promo ? promote(type) : type};
        }
        return {};
    }

private:
    bool leaves_king_attacked(Color side, PieceType type, int from) {
        const Color enemy = opposite(side);
        int king = to_;
        if (type != PieceType::King) {
            king = position_.find_king(side);
            if (king < 0) return false;
            // 遮る駒が 1 枚もないとしても玉へ利く敵駒がなければ、どう動いても王手放置にならない。
            std::int8_t& exposed = king_exposed_[static_cast<std::size_t>(side)];
            if (exposed < 0) exposed = position_.attackers_to(king, enemy, Bitboard{}).any() ? 1 : 0;
            if (exposed == 0) return false;
        }
        Bitboard next_occupied = occupied_;
        next_occupied.reset(from);
        return (position_.attackers_to(king, enemy, next_occupied) & remaining_).any();
    }

    // 取り返した駒を除き、その背後から現れる飛び駒の利きだけを追加する。
    void remove(int from) {
        occupied_.reset(from);
        remaining_.reset(from);
        attackers_.reset(from);
        if (attacks::rook_line(to_).test(from)) {
            const Bitboard rooks = sliders(PieceType::Rook, PieceType::Dragon);
            if (rooks.any()) attackers_ |= (attacks::rook_attacks(to_, occupied_) & rooks) & remaining_;
            if (square_col(from) == square_col(to_)) {
                const Bitboard& black = position_.piece_bb(Color::Black, PieceType::Lance);
                const Bitboard& white = position_.piece_bb(Color::White, PieceType::Lance);
                if (black.any()) {
                    attackers_ |= (attacks::lance_attacks(to_, Color::White, occupied_) & black) & remaining_;
                }
                if (white.any()) {
                    attackers_ |= (attacks::lance_attacks(to_, Color::Black, occupied_) & white) & remaining_;
                }
            }
        } else if (attacks::bishop_line(to_).test(from)) {
            const Bitboard bishops = sliders(PieceType::Bishop, PieceType::Horse);
            if (bishops.any()) {
                attackers_ |= (attacks::bishop_attacks(to_, occupied_) & bishops) & remaining_;
            }
        }
    }

    Bitboard sliders(PieceType raw, PieceType promoted) const {
        return position_.piece_bb(Color::Black, raw) | position_.piece_bb(Color::Black, promoted) |
               position_.piece_bb(Color::White, raw) | position_.piece_bb(Color::White, promoted);
    }

    const Position& position_;
    const int to_;
    Bitboard occupied_;
    Bitboard remaining_;
    Bitboard attackers_;
    std::array<std::int8_t, 2> king_exposed_{-1, -1};
};

int compute_see(const Position& position,
                int from,
                int to,
                bool is_drop,
                PieceType landing_type,
                int initial_gain) {
    ExchangeState exchange(position, from, to, is_drop);
    std::array<int, 64> gains;
    gains[0] = initial_gain;
    Color side = opposite(position.side_to_move());
    PieceType occupant_type = landing_type;
    int depth = 0;

    while (occupant_type != PieceType::King && depth + 1 < static_cast<int>(gains.size())) {
        const SelectedAttacker attacker = exchange.take_next(side);
        if (attacker.from < 0) break;
        ++depth;
        gains[static_cast<std::size_t>(depth)] = capture_value(occupant_type) + attacker.promotion_gain() -
                                                 gains[static_cast<std::size_t>(depth - 1)];
        occupant_type = attacker.landing_type;
        side = opposite(side);
    }

    while (depth > 0) {
        gains[static_cast<std::size_t>(depth - 1)] =
            -std::max(-gains[static_cast<std::size_t>(depth - 1)],
                      gains[static_cast<std::size_t>(depth)]);
        --depth;
    }
    return gains[0];
}

// 取り合いの値が閾値以上かだけを、結論が出た時点で打ち切りながら調べる。
// 相手が取り返して得られる値 V が surplus 以下に収まるかを、2 手ずつ進めて判定する。
bool recapture_gains_at_most(const Position& position, int from, int to, bool is_drop,
                             PieceType landing_type, int surplus) {
    ExchangeState exchange(position, from, to, is_drop);
    const Color us = position.side_to_move();
    const Color them = opposite(us);
    PieceType occupant_type = landing_type;
    for (;;) {
        if (surplus >= capture_value(occupant_type) + kMaxPromotionGain) return true;
        const SelectedAttacker reply = exchange.take_next(them);
        if (reply.from < 0) return true;
        // V = 取り返しの得 - (こちらの次の得) <= surplus となるには、こちらが required 以上を取り戻せばよい。
        const int required = capture_value(occupant_type) + reply.promotion_gain() - surplus;
        if (required <= 0) return true;
        if (reply.landing_type == PieceType::King ||
            capture_value(reply.landing_type) + kMaxPromotionGain < required) {
            return false;
        }
        const SelectedAttacker recapture = exchange.take_next(us);
        if (recapture.from < 0) return false;
        surplus = capture_value(reply.landing_type) + recapture.promotion_gain() - required;
        if (surplus < 0) return false;
        if (recapture.landing_type == PieceType::King) return true;
        occupant_type = recapture.landing_type;
    }
}

}  // namespace

int static_exchange_eval(const Position& position, CompactMove move) {
    if (!move.is_valid()) return 0;
    const int to = move.to();
    const bool is_drop = move.is_drop();
    const int from = move.from();
    const PieceType moving_type = is_drop ? move.piece() : piece_type(position.piece_at(from));
    if (moving_type == PieceType::Empty) return 0;
    const PieceType landing_type = move.is_promote() ? promote(moving_type) : moving_type;
    const int captured = position.piece_at(to);
    const int initial_gain = (captured == 0 ? 0 : capture_value(piece_type(captured))) +
                             piece_value(landing_type) - piece_value(moving_type);
    return compute_see(position, from, to, is_drop, landing_type, initial_gain);
}

int static_exchange_eval(const Position& position, const Move& move) {
    if (!move.is_valid()) return 0;
    return static_exchange_eval(position, CompactMove::from_move(move));
}

bool see_ge(const Position& position, CompactMove move, int threshold) {
    if (!move.is_valid()) return 0 >= threshold;
    const int to = move.to();
    const bool is_drop = move.is_drop();
    const int from = move.from();
    const PieceType moving_type = is_drop ? move.piece() : piece_type(position.piece_at(from));
    if (moving_type == PieceType::Empty) return 0 >= threshold;
    const PieceType landing_type = move.is_promote() ? promote(moving_type) : moving_type;
    const int captured = position.piece_at(to);
    const int initial_gain = (captured == 0 ? 0 : capture_value(piece_type(captured))) +
                             piece_value(landing_type) - piece_value(moving_type);

    // 相手が取り返さなくても閾値に届かないなら即座に false。
    if (initial_gain < threshold) return false;
    // 玉で取った、または相手が最大成り付きで取り返しても閾値以上なら即座に true。
    if (landing_type == PieceType::King ||
        initial_gain - capture_value(landing_type) - kMaxPromotionGain >= threshold) {
        return true;
    }
    return recapture_gains_at_most(position, from, to, is_drop, landing_type, initial_gain - threshold);
}

bool see_ge(const Position& position, const Move& move, int threshold) {
    if (!move.is_valid()) return 0 >= threshold;
    return see_ge(position, CompactMove::from_move(move), threshold);
}

}  // namespace shogi

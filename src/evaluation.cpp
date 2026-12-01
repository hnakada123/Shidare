#include "evaluation.h"
#include "position.h"
#include "nnue.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>

namespace shogi {

namespace {

constexpr int kTempoBonus = 12;
std::shared_ptr<const NnueModel> nnue_model;
std::atomic<std::uint64_t> evaluation_generation{0};
std::shared_ptr<const EvaluationWeights> evaluation_weights =
    std::make_shared<const EvaluationWeights>(kDefaultEvaluationWeights);

enum EvaluationFeature : std::size_t {
    Material, PieceSquare, Mobility, Camp, Hanging, RookConfinement,
    HandBonus, KingSafety, Check, Tempo,
};

struct AttackMaps {
    std::array<Bitboard, 2> all{};
    std::array<Bitboard, 2> multiple{};
    explicit AttackMaps(const Position& position) {
        auto occupied = position.occupied();
        while (occupied.any()) {
            const int square = occupied.pop_lsb();
            const int piece = position.piece_at(square);
            const auto color = piece_color(piece);
            const int side = static_cast<int>(color);
            const auto attacks = position.attacks_from(square, piece_type(piece), color, position.occupied());
            multiple[side] |= all[side] & attacks;
            all[side] |= attacks;
        }
    }
};

constexpr int kKingDirections[][2] = {
    {-1, -1}, {-1, 0}, {-1, 1}, {0, -1},
    {0, 1},   {1, -1}, {1, 0},  {1, 1},
};
constexpr int kPawnDirections[][2] = {{-1, 0}};
constexpr int kKnightDirections[][2] = {{-2, -1}, {-2, 1}};
constexpr int kSilverDirections[][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {1, -1}, {1, 1}};
constexpr int kGoldDirections[][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, 0}};
constexpr int kBishopDirections[][2] = {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
constexpr int kRookDirections[][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
constexpr int kLanceDirections[][2] = {{-1, 0}};

int orientation(Color color) {
    return color == Color::Black ? 1 : -1;
}

int forward_progress(Color color, int row) {
    return color == Color::Black ? 8 - row : row;
}

int center_distance(int row, int col) {
    return std::abs(row - 4) + std::abs(col - 4);
}

int center_bonus(int row, int col) {
    return 8 - center_distance(row, col);
}

int hand_bonus(PieceType type) {
    switch (type) {
        case PieceType::Pawn:
            return 18;
        case PieceType::Lance:
        case PieceType::Knight:
            return 24;
        case PieceType::Silver:
            return 28;
        case PieceType::Gold:
            return 24;
        case PieceType::Bishop:
            return 36;
        case PieceType::Rook:
            return 42;
        default:
            return 0;
    }
}

int camp_bonus(PieceType type) {
    switch (type) {
        case PieceType::Pawn:
            return 10;
        case PieceType::Lance:
        case PieceType::Knight:
            return 8;
        case PieceType::Silver:
        case PieceType::Gold:
            return 10;
        case PieceType::Bishop:
        case PieceType::Rook:
            return 12;
        case PieceType::ProPawn:
        case PieceType::ProLance:
        case PieceType::ProKnight:
        case PieceType::ProSilver:
            return 14;
        case PieceType::Horse:
        case PieceType::Dragon:
            return 18;
        default:
            return 0;
    }
}

int piece_square_bonus(PieceType type, Color color, int row, int col) {
    const int progress = forward_progress(color, row);
    const int center = center_bonus(row, col);

    switch (type) {
        case PieceType::Pawn:
            return progress * 10 - std::abs(col - 4) * 2;
        case PieceType::Lance:
            return progress * 6 - std::abs(col - 4) * 2;
        case PieceType::Knight:
            return progress * 7 + center * 4;
        case PieceType::Silver:
            return progress * 5 + center * 5;
        case PieceType::Gold:
            return progress * 4 + center * 3;
        case PieceType::Bishop:
            return center * 8 + progress * 2;
        case PieceType::Rook:
            return center * 5 + progress * 2;
        case PieceType::ProPawn:
        case PieceType::ProLance:
        case PieceType::ProKnight:
        case PieceType::ProSilver:
            return progress * 4 + center * 5;
        case PieceType::Horse:
            return center * 12 + progress * 3;
        case PieceType::Dragon:
            return center * 10 + progress * 3;
        case PieceType::King:
        case PieceType::Empty:
        default:
            return 0;
    }
}

template <std::size_t N>
int count_step_mobility(const Position& position,
                        int square,
                        const int (&directions)[N][2],
                        Color color) {
    const int sign = orientation(color);
    const int row = square_row(square);
    const int col = square_col(square);
    int mobility = 0;

    for (const auto& direction : directions) {
        const int to_row = row + direction[0] * sign;
        const int to_col = col + direction[1] * sign;
        if (!is_on_board(to_row, to_col)) {
            continue;
        }
        const int target = position.piece_at(make_square(to_row, to_col));
        if (target == 0 || piece_color(target) != color) {
            ++mobility;
        }
    }
    return mobility;
}

template <std::size_t N>
int count_slider_mobility(const Position& position,
                          int square,
                          const int (&directions)[N][2],
                          Color color) {
    const int sign = orientation(color);
    const int row = square_row(square);
    const int col = square_col(square);
    int mobility = 0;

    for (const auto& direction : directions) {
        int to_row = row + direction[0] * sign;
        int to_col = col + direction[1] * sign;
        while (is_on_board(to_row, to_col)) {
            const int target = position.piece_at(make_square(to_row, to_col));
            if (target != 0 && piece_color(target) == color) {
                break;
            }
            ++mobility;
            if (target != 0) {
                break;
            }
            to_row += direction[0] * sign;
            to_col += direction[1] * sign;
        }
    }

    return mobility;
}

int mobility_bonus(const Position& position, int square, PieceType type, Color color) {
    switch (type) {
        case PieceType::Pawn:
            return count_step_mobility(position, square, kPawnDirections, color) * 2;
        case PieceType::Lance:
            return count_slider_mobility(position, square, kLanceDirections, color) * 2;
        case PieceType::Knight:
            return count_step_mobility(position, square, kKnightDirections, color) * 3;
        case PieceType::Silver:
            return count_step_mobility(position, square, kSilverDirections, color) * 3;
        case PieceType::Gold:
            return count_step_mobility(position, square, kGoldDirections, color) * 2;
        case PieceType::Bishop:
            return count_slider_mobility(position, square, kBishopDirections, color) * 5;
        case PieceType::Rook:
            return count_slider_mobility(position, square, kRookDirections, color) * 4;
        case PieceType::King:
            return 0;
        case PieceType::ProPawn:
        case PieceType::ProLance:
        case PieceType::ProKnight:
        case PieceType::ProSilver:
            return count_step_mobility(position, square, kGoldDirections, color) * 3;
        case PieceType::Horse:
            return count_slider_mobility(position, square, kBishopDirections, color) * 5 +
                   count_step_mobility(position, square, kRookDirections, color) * 2;
        case PieceType::Dragon:
            return count_slider_mobility(position, square, kRookDirections, color) * 4 +
                   count_step_mobility(position, square, kBishopDirections, color) * 3;
        case PieceType::Empty:
        default:
            return 0;
    }
}

int rook_confinement_penalty(const Position& position, int square, Color color, const AttackMaps& attacks) {
    int safe = 0;
    for (const auto& direction : kRookDirections) {
        int row = square_row(square) + direction[0];
        int col = square_col(square) + direction[1];
        while (is_on_board(row, col)) {
            const int target = make_square(row, col);
            const int piece = position.piece_at(target);
            if (piece != 0 && piece_color(piece) == color) break;
            if (!attacks.all[static_cast<int>(opposite(color))].test(target) && ++safe >= 2) return 0;
            if (piece != 0) break;
            row += direction[0];
            col += direction[1];
        }
    }
    return safe == 0 ? 160 : 80;
}

int guard_weight(PieceType type) {
    switch (type) {
        case PieceType::Gold: return 14;
        case PieceType::Silver: return 12;
        case PieceType::ProPawn:
        case PieceType::ProLance:
        case PieceType::ProKnight:
        case PieceType::ProSilver: return 10;
        case PieceType::Pawn: return 4;
        default: return 3;
    }
}

int drop_pressure(const Position& position, Color defender, int king, const AttackMaps& attacks) {
    const Color attacker = opposite(defender);
    const int us = static_cast<int>(defender);
    const int them = static_cast<int>(attacker);
    const auto empty = ~position.occupied();
    int pressure = 0;
    for (int kind = 1; kind <= 7; ++kind) {
        const auto type = static_cast<PieceType>(kind);
        const int count = position.hand_count(attacker, type);
        if (count == 0) continue;
        auto checks = position.check_targets(type, attacker, king, position.occupied()) & empty;
        int threats = 0;
        while (checks.any()) {
            const int square = checks.pop_lsb();
            const int row = square_row(square);
            if (must_promote(type, attacker, row)) continue;
            if (type == PieceType::Pawn && position.has_pawn_on_file(attacker, square_col(square))) continue;
            // This is potential pressure, not a claim that the drop is legal
            // under check or that a pawn-drop mate is allowed.
            threats += !attacks.all[us].test(square) ? 3 : (attacks.all[them].test(square) ? 2 : 1);
        }
        pressure += std::min(threats, 12) * (type == PieceType::Gold || type == PieceType::Silver ? 3 : 2);
    }
    return pressure;
}

int king_safety_score(const Position& position, Color color, int progress, const AttackMaps& attacks) {
    const int king_square = position.find_king(color);
    if (king_square == -1) {
        return 0;
    }

    const int row = square_row(king_square);
    const int col = square_col(king_square);
    const int opening_weight = 256 - progress;
    const Color enemy = opposite(color);
    const int us = static_cast<int>(color);
    const int them = static_cast<int>(enemy);
    int defenders = 0;
    int enemy_attacks = 0;
    int safe_squares = 0;
    auto without_king = position.occupied();
    without_king.reset(king_square);

    for (const auto& direction : kKingDirections) {
        const int to_row = row + direction[0];
        const int to_col = col + direction[1];
        if (!is_on_board(to_row, to_col)) {
            continue;
        }
        const int square = make_square(to_row, to_col);
        const int piece = position.piece_at(square);
        if (piece != 0 && piece_color(piece) == color) {
            defenders += guard_weight(piece_type(piece));
        }
        if (attacks.all[them].test(square)) {
            enemy_attacks += 1 + static_cast<int>(attacks.multiple[them].test(square));
        }
        if ((piece == 0 || piece_color(piece) != color) &&
            !position.attackers_to(square, enemy, without_king).any()) {
            ++safe_squares;
        }
    }

    int score = defenders;
    score -= enemy_attacks * (10 + progress / 32);
    // Flight squares matter most under pressure; a compact quiet castle is
    // not penalized merely for having friendly pieces adjacent to its king.
    if (enemy_attacks > 0 || position.is_in_check(color)) {
        score += safe_squares * 6;
        if (safe_squares == 0) score -= 35;
    }
    score -= drop_pressure(position, color, king_square, attacks);

    auto guards = position.piece_bb(color, PieceType::Gold) | position.piece_bb(color, PieceType::Silver);
    while (guards.any()) {
        const int square = guards.pop_lsb();
        const int distance = std::max(std::abs(square_row(square) - row), std::abs(square_col(square) - col));
        if (distance <= 2) {
            score += (3 - distance) * 4;
            if (attacks.multiple[us].test(square)) score += 4;
        }
    }

    const int distance = center_distance(row, col);
    score += distance * opening_weight / 24;

    const int front_row_delta = -orientation(color);
    for (int step = 1; step <= 2; ++step) {
        const int front_row = row + front_row_delta * step;
        if (!is_on_board(front_row, col)) {
            continue;
        }
        const int square = make_square(front_row, col);
        const int piece = position.piece_at(square);
        if (piece == 0) {
            score -= 4 + opening_weight / 64;
        } else if (piece_color(piece) != color) {
            score -= 8 + progress / 48;
        }
        if (attacks.all[them].test(square)) {
            score -= 8;
        }
    }

    return score;
}

}  // namespace

int evaluation_progress(const Position& position) {
    int progress = 0;
    auto occupied = position.occupied();
    while (occupied.any()) {
        const int square = occupied.pop_lsb();
        const int piece = position.piece_at(square);
        const auto type = piece_type(piece);
        const auto base = unpromote(type);
        const int advance = forward_progress(piece_color(piece), square_row(square));
        const int initial = base == PieceType::Pawn ? 2 :
                            (base == PieceType::Bishop || base == PieceType::Rook ? 1 : 0);
        const int weight = base == PieceType::King ? 4 :
                           (base == PieceType::Bishop || base == PieceType::Rook ? 3 : 1);
        progress += std::max(0, advance - initial) * weight;
        if (is_promoted(type)) progress += 6;
    }
    for (int kind = 1; kind <= 7; ++kind) {
        const auto type = static_cast<PieceType>(kind);
        const int count = position.hand_count(Color::Black, type) + position.hand_count(Color::White, type);
        progress += count * (2 + piece_value(type) / 200);
    }
    return std::min(256, progress * 2);
}

EvaluationFeatures extract_evaluation_features(const Position& position) {
    EvaluationFeatures features{};
    const int progress = evaluation_progress(position);
    const AttackMaps attacks(position);
    auto occupied = position.occupied();
    while (occupied.any()) {
        const int square = occupied.pop_lsb();
        const int piece = position.piece_at(square);
        const Color color = piece_color(piece);
        const PieceType type = piece_type(piece);
        const int row = square_row(square);
        const int sign = color == Color::Black ? 1 : -1;
        features[Material] += sign * piece_value(type);
        if (type == PieceType::King) continue;
        features[PieceSquare] += sign * piece_square_bonus(type, color, row, square_col(square));
        features[Mobility] += sign * mobility_bonus(position, square, type, color);
        if (is_in_promotion_zone(color, row)) features[Camp] += sign * camp_bonus(type);
        if (type != PieceType::Pawn &&
            attacks.all[static_cast<int>(opposite(color))].test(square) &&
            !attacks.all[static_cast<int>(color)].test(square))
            features[Hanging] -= sign * (piece_value(type) / 2);
        if (type == PieceType::Rook)
            features[RookConfinement] -= sign * rook_confinement_penalty(position, square, color, attacks);
    }
    for (int index = 1; index <= static_cast<int>(PieceType::Rook); ++index) {
        const PieceType piece = static_cast<PieceType>(index);
        const int count = position.hand_count(Color::Black, piece) - position.hand_count(Color::White, piece);
        features[Material] += count * piece_value(piece);
        features[HandBonus] += count * hand_bonus(piece);
    }
    features[KingSafety] = king_safety_score(position, Color::Black, progress, attacks) -
                           king_safety_score(position, Color::White, progress, attacks);
    features[Check] = (position.is_in_check(Color::White) ? 40 : 0) -
                      (position.is_in_check(Color::Black) ? 40 : 0);
    features[Tempo] = position.side_to_move() == Color::Black ? kTempoBonus : -kTempoBonus;
    return features;
}

int evaluate_handcrafted_position(const Position& position) {
    const auto features = extract_evaluation_features(position);
    const auto weights = std::atomic_load(&evaluation_weights);
    double score = 0;
    for (std::size_t i = 0; i < features.size(); ++i) score += features[i] * (*weights)[i];
    const int rounded = static_cast<int>(std::lround(score));
    return position.side_to_move() == Color::Black ? rounded : -rounded;
}

EvaluationWeights get_evaluation_weights() { return *std::atomic_load(&evaluation_weights); }

bool set_evaluation_weights(const EvaluationWeights& weights, std::string* error) {
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (!std::isfinite(weights[i]) || weights[i] < 0 || weights[i] > 4) {
            if (error) *error = std::string("Invalid evaluation weight: ") + kEvaluationFeatureNames[i];
            return false;
        }
    }
    std::atomic_store(&evaluation_weights, std::make_shared<const EvaluationWeights>(weights));
    evaluation_generation.fetch_add(1, std::memory_order_relaxed);
    if (error) error->clear();
    return true;
}

bool load_evaluation_weights(const std::string& path, std::string& error) {
    std::ifstream input(path);
    if (!input) { error = "Cannot open evaluation weights: " + path; return false; }
    std::string magic;
    int version = 0;
    if (!(input >> magic >> version) || magic != "SHIDARE_HCE" || version != 1) {
        error = "Invalid evaluation weights header (expected SHIDARE_HCE 1)";
        return false;
    }
    EvaluationWeights weights{};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        std::string name;
        if (!(input >> name >> weights[i]) || name != kEvaluationFeatureNames[i]) {
            error = std::string("Missing, invalid or out-of-order evaluation weight: ") + kEvaluationFeatureNames[i];
            return false;
        }
    }
    std::string extra;
    if (input >> extra) { error = "Unexpected data after evaluation weights"; return false; }
    return set_evaluation_weights(weights, &error);
}

void reset_evaluation_weights() { set_evaluation_weights(kDefaultEvaluationWeights); }

void set_nnue_model(std::shared_ptr<const NnueModel> model) {
    std::atomic_store(&nnue_model, std::move(model));
    evaluation_generation.fetch_add(1, std::memory_order_relaxed);
}

std::shared_ptr<const NnueModel> get_nnue_model() {
    return std::atomic_load(&nnue_model);
}

std::uint64_t get_evaluation_generation() {
    return evaluation_generation.load(std::memory_order_relaxed);
}

int evaluate_position(const Position& position) {
    if (const auto model = get_nnue_model()) {
        NnueAccumulator accumulator;
        model->refresh(position, accumulator);
        return model->evaluate(position, accumulator);
    }
    return evaluate_handcrafted_position(position);
}

}  // namespace shogi

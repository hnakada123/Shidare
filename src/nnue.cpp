#include "nnue.h"
#include "position.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <utility>

namespace shogi {
namespace {
constexpr char kMagic[] = "SHIDNN01";
constexpr int kHandOffsets[] = {0, 0, 18, 22, 26, 30, 34, 36};
constexpr int kHandLimits[] = {0, 18, 4, 4, 4, 4, 2, 2};
std::uint32_t payload_size(int hidden) {
    return static_cast<std::uint32_t>(hidden * 4 + kNnueFeatureCount * hidden * 2 + hidden * 2 + 4);
}
bool valid_hidden(int hidden) {
    return hidden >= kNnueHidden && hidden <= kNnueMaxHidden && hidden % 32 == 0;
}

int oriented_square(int square, Color perspective) {
    return square < 0 ? 81 : (perspective == Color::Black ? square : 80 - square);
}
int feature_base(int king, Color perspective) {
    return oriented_square(king, perspective) * kNnueFeaturesPerKing;
}
int board_feature(int king, Color perspective, int piece, int square) {
    const int type = static_cast<int>(piece_type(piece));
    if (type == 0 || type == static_cast<int>(PieceType::King)) return -1;
    const int kind = type <= 7 ? type - 1 : type - 2;
    const int side = piece_color(piece) == perspective ? 0 : 1;
    return feature_base(king, perspective) + (side * 13 + kind) * 81 + oriented_square(square, perspective);
}
int hand_feature(int king, Color perspective, Color owner, PieceType piece, int slot) {
    const int type = static_cast<int>(unpromote(piece));
    if (type < 1 || type > 7 || slot < 0 || slot >= kHandLimits[type]) return -1;
    return feature_base(king, perspective) + 26 * 81 +
           (owner == perspective ? 0 : 38) + kHandOffsets[type] + slot;
}
std::uint32_t crc32(const std::vector<std::uint8_t>& data) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> result{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            auto v = i;
            for (int b = 0; b < 8; ++b) v = (v >> 1) ^ (0xedb88320U & (0U - (v & 1U)));
            result[i] = v;
        }
        return result;
    }();
    std::uint32_t result = 0xffffffffU;
    for (const auto b : data) result = table[(result ^ b) & 255U] ^ (result >> 8);
    return result ^ 0xffffffffU;
}
void append32(std::vector<std::uint8_t>& data, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) data.push_back(static_cast<std::uint8_t>(value >> (i * 8)));
}
void append16(std::vector<std::uint8_t>& data, std::int16_t value) {
    const auto v = static_cast<std::uint16_t>(value);
    data.push_back(static_cast<std::uint8_t>(v));
    data.push_back(static_cast<std::uint8_t>(v >> 8));
}
std::uint32_t read32(const std::uint8_t* p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}
std::int32_t signed32(std::uint32_t v) {
    return v <= 0x7fffffffU ? static_cast<std::int32_t>(v) : -1 - static_cast<std::int32_t>(~v);
}
std::int16_t read16(const std::uint8_t* p) {
    const int value = int(p[0]) | (int(p[1]) << 8);
    return static_cast<std::int16_t>(value < 32768 ? value : value - 65536);
}
}  // namespace

NnueModel::NnueModel(NnueParameters parameters) : parameters_(std::move(parameters)) {}

std::shared_ptr<const NnueModel> NnueModel::create(NnueParameters parameters, std::string& error) {
    error.clear();
    if (!valid_hidden(parameters.hidden) ||
        parameters.input_weights.size() != static_cast<std::size_t>(kNnueFeatureCount * parameters.hidden)) {
        error = "NNUE input dimension mismatch";
        return {};
    }
    if (std::abs(static_cast<long long>(parameters.tempo)) > 1000 ||
        std::any_of(parameters.bias.begin(), parameters.bias.end(), [](std::int32_t x) { return std::abs(static_cast<long long>(x)) > 1000000; }) ||
        std::any_of(parameters.input_weights.begin(), parameters.input_weights.end(), [](std::int16_t x) { return std::abs(int(x)) > 4096; }) ||
        std::any_of(parameters.output_weights.begin(), parameters.output_weights.end(), [](std::int16_t x) { return std::abs(int(x)) > 16384; })) {
        error = "NNUE parameter outside supported range";
        return {};
    }
    return std::shared_ptr<const NnueModel>(new NnueModel(std::move(parameters)));
}

std::shared_ptr<const NnueModel> NnueModel::load(const std::string& path, std::string& error) {
    error.clear();
    std::ifstream file(path, std::ios::binary);
    std::array<std::uint8_t, 36> header{};
    if (!file.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()))) {
        error = "Cannot read NNUE header: " + path;
        return {};
    }
    const auto version = read32(header.data() + 8);
    const auto width = read32(header.data() + 16);
    if (!std::equal(header.begin(), header.begin() + 8, kMagic) ||
        (version != 1 && version != 2) || width > kNnueMaxHidden || !valid_hidden(static_cast<int>(width)) ||
        (version == 1 && width != kNnueHidden) || read32(header.data() + 12) != kNnueFeatureCount ||
        read32(header.data() + 20) != kNnueOutputScale || read32(header.data() + 24) != kNnueActivationMax ||
        read32(header.data() + 28) != payload_size(static_cast<int>(width))) {
        error = "Unsupported NNUE format, dimensions or quantization";
        return {};
    }
    std::vector<std::uint8_t> payload(payload_size(static_cast<int>(width)));
    if (!file.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size())) || file.peek() != std::char_traits<char>::eof()) {
        error = "NNUE payload size mismatch";
        return {};
    }
    if (crc32(payload) != read32(header.data() + 32)) {
        error = "NNUE checksum mismatch";
        return {};
    }
    NnueParameters p;
    p.hidden = static_cast<int>(width);
    p.input_weights.resize(kNnueFeatureCount * p.hidden);
    std::size_t offset = 0;
    for (int i = 0; i < p.hidden; ++i) { p.bias[i] = signed32(read32(payload.data() + offset)); offset += 4; }
    for (auto& w : p.input_weights) { w = read16(payload.data() + offset); offset += 2; }
    for (int i = 0; i < p.hidden; ++i) { p.output_weights[i] = read16(payload.data() + offset); offset += 2; }
    p.tempo = signed32(read32(payload.data() + offset));
    return create(std::move(p), error);
}

bool NnueModel::save(const std::string& path, std::string& error) const {
    error.clear();
    std::vector<std::uint8_t> payload;
    const int hidden = hidden_size();
    payload.reserve(payload_size(hidden));
    for (int i = 0; i < hidden; ++i) append32(payload, static_cast<std::uint32_t>(parameters_.bias[i]));
    for (auto w : parameters_.input_weights) append16(payload, w);
    for (int i = 0; i < hidden; ++i) append16(payload, parameters_.output_weights[i]);
    append32(payload, static_cast<std::uint32_t>(parameters_.tempo));
    std::vector<std::uint8_t> header(kMagic, kMagic + 8);
    for (const auto value : {hidden == kNnueHidden ? 1U : 2U, static_cast<unsigned>(kNnueFeatureCount), static_cast<unsigned>(hidden),
                            static_cast<unsigned>(kNnueOutputScale), static_cast<unsigned>(kNnueActivationMax),
                            payload_size(hidden), crc32(payload)}) append32(header, value);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    file.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    file.close();
    if (!file) { error = "Cannot write NNUE model: " + path; return false; }
    return true;
}

std::vector<int> NnueModel::active_features(const Position& position, Color perspective) {
    std::vector<int> features;
    features.reserve(40);
    const int king = position.find_king(perspective);
    auto occupied = position.occupied();
    while (occupied.any()) {
        const int square = occupied.pop_lsb();
        const int feature = board_feature(king, perspective, position.piece_at(square), square);
        if (feature >= 0) features.push_back(feature);
    }
    for (const auto color : {Color::Black, Color::White}) {
        for (int type = 1; type <= 7; ++type) {
            const auto piece = static_cast<PieceType>(type);
            const int count = std::min(position.hand_count(color, piece), kHandLimits[type]);
            for (int slot = 0; slot < count; ++slot) features.push_back(hand_feature(king, perspective, color, piece, slot));
        }
    }
    return features;
}

void NnueModel::add_feature(std::array<std::int32_t, kNnueMaxHidden>& values, int feature, int sign) const {
    if (feature < 0) return;
    const int hidden = hidden_size();
    const std::int16_t* w = parameters_.input_weights.data() + static_cast<std::size_t>(feature) * hidden;
    std::int32_t* dst = values.data();
    if (sign > 0) {
        for (int j = 0; j < hidden; ++j) dst[j] += w[j];
    } else {
        for (int j = 0; j < hidden; ++j) dst[j] -= w[j];
    }
}

void NnueModel::refresh_side(const Position& position, Color perspective, NnueAccumulator& accumulator) const {
    const int side = static_cast<int>(perspective);
    std::copy_n(parameters_.bias.begin(), hidden_size(), accumulator.values[side].begin());
    accumulator.king_square[side] = position.find_king(perspective);
    for (const int feature : active_features(position, perspective)) add_feature(accumulator.values[side], feature, 1);
}

void NnueModel::refresh(const Position& position, NnueAccumulator& accumulator) const {
    refresh_side(position, Color::Black, accumulator);
    refresh_side(position, Color::White, accumulator);
    accumulator.position_key = position.position_key();
}

void NnueModel::update(const Position& before, const Move& move, const Position& after,
                     const NnueAccumulator& parent, NnueAccumulator& child) const {
    update(after, move, move.drop ? 0 : before.piece_at(move.to), parent, child);
}

void NnueModel::update(const Position& after, const Move& move, int captured_piece,
                     const NnueAccumulator& parent, NnueAccumulator& child) const {
    const int hidden = hidden_size();
    const std::int16_t* weights = parameters_.input_weights.data();
    const Color mover = opposite(after.side_to_move());
    const int landed = after.piece_at(move.to);
    const PieceType old_type = move.drop ? move.piece
                                         : (move.promote ? unpromote(piece_type(landed)) : piece_type(landed));
    for (const Color perspective : {Color::Black, Color::White}) {
        const int side = static_cast<int>(perspective);
        const int king = after.find_king(perspective);
        const int parent_king = parent.king_square[side];
        if (parent_king != king) {
            refresh_side(after, perspective, child);
            continue;
        }
        child.king_square[side] = king;
        std::array<int, 2> added{};
        std::array<int, 2> removed{};
        int n_add = 0;
        int n_sub = 0;
        if (const int f = board_feature(king, perspective, landed, move.to); f >= 0) added[n_add++] = f;
        if (move.drop) {
            if (const int f = hand_feature(king, perspective, mover, move.piece,
                                           after.hand_count(mover, move.piece)); f >= 0) {
                removed[n_sub++] = f;
            }
        } else {
            if (const int f = board_feature(king, perspective, encode_piece(mover, old_type), move.from); f >= 0) {
                removed[n_sub++] = f;
            }
            if (captured_piece != 0) {
                if (const int f = board_feature(king, perspective, captured_piece, move.to); f >= 0) {
                    removed[n_sub++] = f;
                }
                const PieceType hand_type = unpromote(piece_type(captured_piece));
                if (const int f = hand_feature(king, perspective, mover, hand_type,
                                               after.hand_count(mover, hand_type) - 1); f >= 0) {
                    added[n_add++] = f;
                }
            }
        }
        const std::int32_t* src = parent.values[side].data();
        std::int32_t* dst = child.values[side].data();
        if (n_add == 1 && n_sub == 1) {
            const std::int16_t* a0 = weights + static_cast<std::size_t>(added[0]) * hidden;
            const std::int16_t* s0 = weights + static_cast<std::size_t>(removed[0]) * hidden;
            for (int j = 0; j < hidden; ++j) dst[j] = src[j] + a0[j] - s0[j];
        } else if (n_add == 2 && n_sub == 2) {
            const std::int16_t* a0 = weights + static_cast<std::size_t>(added[0]) * hidden;
            const std::int16_t* a1 = weights + static_cast<std::size_t>(added[1]) * hidden;
            const std::int16_t* s0 = weights + static_cast<std::size_t>(removed[0]) * hidden;
            const std::int16_t* s1 = weights + static_cast<std::size_t>(removed[1]) * hidden;
            for (int j = 0; j < hidden; ++j) dst[j] = src[j] + a0[j] + a1[j] - s0[j] - s1[j];
        } else {
            if (dst != src) std::copy_n(src, hidden, dst);
            for (int i = 0; i < n_add; ++i) add_feature(child.values[side], added[i], 1);
            for (int i = 0; i < n_sub; ++i) add_feature(child.values[side], removed[i], -1);
        }
    }
    child.position_key = after.position_key();
}

void NnueModel::copy_accumulator(const NnueAccumulator& parent, NnueAccumulator& child) const {
    if (&parent == &child) return;
    for (int side = 0; side < 2; ++side)
        std::copy_n(parent.values[side].begin(), hidden_size(), child.values[side].begin());
    child.king_square = parent.king_square;
    child.position_key = parent.position_key;
}

int NnueModel::evaluate(const Position& position, const NnueAccumulator& accumulator) const {
    std::int64_t score = 0;
    for (int j = 0; j < hidden_size(); ++j) {
        const int black = std::clamp(accumulator.values[0][j], 0, kNnueActivationMax);
        const int white = std::clamp(accumulator.values[1][j], 0, kNnueActivationMax);
        score += static_cast<std::int64_t>(black - white) * parameters_.output_weights[j];
    }
    const int black_score = static_cast<int>(score / kNnueOutputScale);
    return (position.side_to_move() == Color::Black ? black_score : -black_score) + parameters_.tempo;
}
}  // namespace shogi

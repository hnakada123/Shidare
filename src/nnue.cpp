// NNUE v3/v4 ネットワーク推論・重みパッキング・差分更新コア。
// ファイル I/O は nnue_io.cpp、探索スタック状態は nnue_state.cpp に分離している。

#include "nnue.h"
#include "nnue_simd.h"
#include "position.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace shogi {
namespace {

using nnue_features::kHandLimits;
using nnue_features::kHandOffsets;

// 盤上のマス sq を (perspective, mirror) 変換した正規化マスへ写像する（Finny 46-bucket 共用用）。
inline int transform_square(int sq, Color perspective, bool mirror) {
    const int oriented = (perspective == Color::Black) ? sq : (kSquareCount - 1 - sq);
    if (!mirror) return oriented;
    const int row = square_row(oriented);
    const int col = square_col(oriented);
    return make_square(row, 8 - col);
}

// 盤上駒の絶対エンコードを視点相対の符号（自駒=0..12 / 敵駒=13..25 / 敵玉=26 / 自玉=-1）へ変換。
inline int piece_plane_for_perspective(int piece, Color perspective) {
    const int type = static_cast<int>(piece_type(piece));
    if (type == 0) return -1;
    const bool own = (piece_color(piece) == perspective);
    if (type == static_cast<int>(PieceType::King)) {
        return own ? -1 : 26;
    }
    const int kind = type <= 7 ? type - 1 : type - 2;
    return (own ? 0 : 13) + kind;
}

// 視点相対の盤上駒タグ（Finny 比較用: 0=空または自玉, 1..27 = plane + 1）。
inline std::int8_t finny_board_tag(int piece, Color perspective) {
    const int plane = piece_plane_for_perspective(piece, perspective);
    return plane < 0 ? static_cast<std::int8_t>(0) : static_cast<std::int8_t>(plane + 1);
}

}  // namespace

NnueModel::NnueModel(std::unique_ptr<NnueV3Parameters> v3,
                     AlignedBuffer<std::int16_t> ft_bias,
                     AlignedBuffer<std::int16_t> ft_weights,
                     AlignedBuffer<std::int32_t> psqt_weights,
                     std::uint32_t content_crc32)
    : v3_(std::move(v3)),
      content_crc32_(content_crc32),
      v3_ft_bias_(std::move(ft_bias)),
      v3_ft_weights_(std::move(ft_weights)),
      v3_psqt_weights_(std::move(psqt_weights)) {
    const int l1 = v3_->l1_half;
    const int l2 = v3_->l2;
    const int fc1_in = nnue_detail::v3_fc1_input_dim(l1, v3_->activation);
    const int fc1_chunks = fc1_in / 4;
    const int fc2_chunks = l2 / 4;
    for (int b = 0; b < kNnueV3Buckets; ++b) {
        const auto& bk = v3_->buckets[b];
        const std::size_t fc1_bytes = static_cast<std::size_t>(l2) * fc1_in;
        v3_fc1_packed_[b].allocate(fc1_bytes);
        std::int8_t* fc1_dst = v3_fc1_packed_[b].data();
        for (int k = 0; k < fc1_chunks; ++k) {
            for (int o = 0; o < l2; ++o) {
                for (int c = 0; c < 4; ++c) {
                    fc1_dst[static_cast<std::size_t>((k * l2 + o) * 4 + c)] =
                        bk.fc1_weights[static_cast<std::size_t>(o * fc1_in + k * 4 + c)];
                }
            }
        }
#if defined(__AVX2__)
        const int chunk_bound = nnue_simd::max_abs_i16_chunk_sum(fc1_dst, fc1_chunks, l2);
        v3_fc1_group_[b] = chunk_bound * 6 <= 32767 ? 6 : (chunk_bound * 4 <= 32767 ? 4 : 1);
#endif
        const std::size_t fc2_bytes = static_cast<std::size_t>(kNnueV3L3) * l2;
        v3_fc2_packed_[b].allocate(fc2_bytes);
        std::int8_t* fc2_dst = v3_fc2_packed_[b].data();
        for (int k = 0; k < fc2_chunks; ++k) {
            for (int o = 0; o < kNnueV3L3; ++o) {
                for (int c = 0; c < 4; ++c) {
                    fc2_dst[static_cast<std::size_t>((k * kNnueV3L3 + o) * 4 + c)] =
                        bk.fc2_weights[static_cast<std::size_t>(o * l2 + k * 4 + c)];
                }
            }
        }
    }
}

std::uint64_t NnueModel::identity_hash() const {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&](std::uint64_t v) {
        h ^= v;
        h *= 0x100000001b3ULL;
    };
    mix(static_cast<std::uint64_t>(content_crc32_));
    mix(static_cast<std::uint64_t>(v3_->l1_half));
    mix(static_cast<std::uint64_t>(v3_->l2));
    mix(static_cast<std::uint64_t>(v3_->activation));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(v3_->tempo)));
    // 上位 2 ビットを NNUE ドメインタグ (01) に固定し、既定 HCE (0) とカスタム HCE (10) と衝突させない。
    return (h & ((1ULL << 62) - 1ULL)) | (1ULL << 62);
}

int NnueModel::v3_king_bucket(int king_square, Color perspective, bool& mirror) {
    return nnue_features::v3_king_bucket(king_square, perspective, mirror);
}

int NnueModel::v3_board_feature(int king_square, Color perspective, int piece, int square) {
    return nnue_features::v3_board_feature(king_square, perspective, piece, square);
}

int NnueModel::v3_hand_feature(int king_square, Color perspective, Color owner, PieceType piece, int slot) {
    return nnue_features::v3_hand_feature(king_square, perspective, owner, piece, slot);
}

int NnueModel::v3_bucket(const Position& position) {
    return nnue_features::v3_bucket_of(position);
}

DirtyPiece NnueModel::make_dirty_piece(const Position& child, const Move& move, int captured_piece) {
    DirtyPiece dirty;
    dirty.move = move;
    dirty.captured = static_cast<std::int8_t>(captured_piece);
    dirty.landed = static_cast<std::int8_t>(child.piece_at(move.to));
    const Color mover = opposite(child.side_to_move());
    dirty.mover = static_cast<std::int8_t>(mover);
    if (move.drop) {
        dirty.hand_after = static_cast<std::uint8_t>(child.hand_count(mover, move.piece));
    } else if (captured_piece != 0) {
        dirty.hand_after =
            static_cast<std::uint8_t>(child.hand_count(mover, unpromote(piece_type(captured_piece))));
    } else {
        dirty.hand_after = 0;
    }
    dirty.king_square = {child.find_king(Color::Black), child.find_king(Color::White)};
    dirty.position_key = child.position_key();
    return dirty;
}

std::vector<int> NnueModel::active_features_v3(const Position& position, Color perspective) {
    std::vector<int> features;
    features.reserve(40);
    const int king = position.find_king(perspective);
    auto occupied = position.occupied();
    while (occupied.any()) {
        const int square = occupied.pop_lsb();
        const int feature = v3_board_feature(king, perspective, position.piece_at(square), square);
        if (feature >= 0) features.push_back(feature);
    }
    for (const auto color : {Color::Black, Color::White}) {
        for (int type = 1; type <= 7; ++type) {
            const auto piece = static_cast<PieceType>(type);
            const int count = std::min(position.hand_count(color, piece), kHandLimits[type]);
            for (int slot = 0; slot < count; ++slot) {
                features.push_back(v3_hand_feature(king, perspective, color, piece, slot));
            }
        }
    }
    return features;
}

void NnueModel::prefetch_feature(int feature) const noexcept {
    if (feature < 0) return;
    nnue_simd::prefetch_ft_row(v3_ft_weights_.data(), v3_psqt_weights_.data(),
                               v3_->l1_half, kNnueV3Buckets, feature);
}

void NnueModel::refresh_side_raw(const Position& position, Color perspective,
                                 std::int16_t* dst_ft, std::int32_t* dst_psqt) const {
    const int l1 = v3_->l1_half;
    const int king = position.find_king(perspective);
    int added[256];
    int n_add = 0;
    auto occupied = position.occupied();
    while (occupied.any()) {
        const int sq = occupied.pop_lsb();
        const int f = v3_board_feature(king, perspective, position.piece_at(sq), sq);
        if (f >= 0) added[n_add++] = f;
    }
    for (const Color owner : {Color::Black, Color::White}) {
        for (int t = 1; t <= 7; ++t) {
            const auto pt = static_cast<PieceType>(t);
            const int count = std::min(position.hand_count(owner, pt), kHandLimits[t]);
            for (int s = 0; s < count; ++s) {
                const int f = v3_hand_feature(king, perspective, owner, pt, s);
                if (f >= 0) added[n_add++] = f;
            }
        }
    }
    std::copy_n(v3_ft_bias_.data(), l1, dst_ft);
    std::fill_n(dst_psqt, kNnueV3Buckets, 0);
    nnue_simd::ft_update_inplace(dst_ft, dst_psqt, l1, kNnueV3Buckets,
                                 v3_ft_weights_.data(), v3_psqt_weights_.data(),
                                 added, n_add, nullptr, 0);
}

void NnueModel::refresh_side_finny(const Position& position, Color perspective,
                                   std::int16_t* dst_ft, std::int32_t* dst_psqt,
                                   std::int16_t* entry_ft, std::int32_t* entry_psqt,
                                   NnueRefreshBoard& entry) const {
    const int l1 = v3_->l1_half;
    const int king = position.find_king(perspective);
    bool mirror = false;
    const int bucket = v3_king_bucket(king, perspective, mirror);
    const int base = bucket * kNnueV3FeaturesPerKing;

    if (!entry.initialized) {
        std::copy_n(v3_ft_bias_.data(), l1, entry_ft);
        std::fill_n(entry_psqt, kNnueV3Buckets, 0);
        entry.board.fill(0);
        entry.hands[0].fill(0);
        entry.hands[1].fill(0);
        entry.raw_mirror = -1;
        entry.initialized = true;
    }

    int added[256];
    int removed[256];
    int n_add = 0;
    int n_sub = 0;

    // 変換後マス（oriented + mirrored）で正規化するため、左右対称の玉位置でも 46 バケットを共有できる。
    const std::array<std::int8_t, kSquareCount>& board = position.board();
    const auto update_square = [&](int sq) {
        const int tsq = transform_square(sq, perspective, mirror);
        const std::int8_t old_tag = entry.board[static_cast<std::size_t>(tsq)];
        const std::int8_t new_tag = finny_board_tag(board[static_cast<std::size_t>(sq)], perspective);
        if (old_tag == new_tag) return;
        if (old_tag != 0) removed[n_sub++] = base + (int(old_tag) - 1) * kSquareCount + tsq;
        if (new_tag != 0) added[n_add++] = base + (int(new_tag) - 1) * kSquareCount + tsq;
        entry.board[static_cast<std::size_t>(tsq)] = new_tag;
    };
    if (entry.raw_mirror == static_cast<std::int8_t>(mirror)) {
        // 向きが前回と同じなら、盤面を 8 升ずつ比べて変化のあった所だけ処理する。
        constexpr int kWord = static_cast<int>(sizeof(std::uint64_t));
        int start = 0;
        for (; start + kWord <= kSquareCount; start += kWord) {
            std::uint64_t now = 0;
            std::uint64_t before = 0;
            std::memcpy(&now, board.data() + start, sizeof(now));
            std::memcpy(&before, entry.raw_board.data() + start, sizeof(before));
            if (now == before) continue;
            for (int sq = start; sq < start + kWord; ++sq) update_square(sq);
        }
        for (; start < kSquareCount; ++start) update_square(start);
    } else {
        for (int sq = 0; sq < kSquareCount; ++sq) update_square(sq);
    }
    entry.raw_board = board;
    entry.raw_mirror = static_cast<std::int8_t>(mirror);

    const int hand_base = base + 27 * kSquareCount;
    for (int rel = 0; rel < 2; ++rel) {
        const Color owner = (rel == 0) ? perspective : opposite(perspective);
        const int owner_off = (rel == 0) ? 0 : 38;
        for (int t = 1; t <= 7; ++t) {
            const auto pt = static_cast<PieceType>(t);
            const int old_cnt = entry.hands[rel][t];
            const int new_cnt = std::min(position.hand_count(owner, pt), kHandLimits[t]);
            if (old_cnt != new_cnt) {
                const int slot_base = hand_base + owner_off + kHandOffsets[t];
                for (int s = old_cnt; s < new_cnt; ++s) added[n_add++] = slot_base + s;
                for (int s = new_cnt; s < old_cnt; ++s) removed[n_sub++] = slot_base + s;
                entry.hands[rel][t] = static_cast<std::uint8_t>(new_cnt);
            }
        }
    }

    // キャッシュの更新と書き出しを 1 回の走査で済ませる。
    nnue_simd::ft_update_inplace(entry_ft, entry_psqt, l1, kNnueV3Buckets,
                                 v3_ft_weights_.data(), v3_psqt_weights_.data(),
                                 added, n_add, removed, n_sub, dst_ft);
    std::copy_n(entry_psqt, kNnueV3Buckets, dst_psqt);
}

void NnueModel::apply_delta_raw(const std::int16_t* src_ft, const std::int32_t* src_psqt,
                                std::int16_t* dst_ft, std::int32_t* dst_psqt,
                                const int* added, int n_add, const int* removed, int n_sub) const {
    nnue_simd::ft_update(src_ft, dst_ft, src_psqt, dst_psqt,
                         v3_->l1_half, kNnueV3Buckets,
                         v3_ft_weights_.data(), v3_psqt_weights_.data(),
                         added, n_add, removed, n_sub);
}

void NnueModel::collect_dirty_delta(const DirtyPiece& dirty, Color perspective,
                                    int* added, int& n_add, int* removed, int& n_sub) {
    n_add = 0;
    n_sub = 0;
    const int side = static_cast<int>(perspective);
    const int king = dirty.king_square[side];
    const Move& move = dirty.move;
    const Color mover = static_cast<Color>(dirty.mover);
    const int landed = dirty.landed;
    const int captured = dirty.captured;
    const int hand_after = dirty.hand_after;
    const PieceType old_type = move.drop ? move.piece
                                         : (move.promote ? unpromote(piece_type(landed)) : piece_type(landed));

    if (const int f = v3_board_feature(king, perspective, landed, move.to); f >= 0) added[n_add++] = f;
    if (move.drop) {
        if (const int f = v3_hand_feature(king, perspective, mover, move.piece, hand_after); f >= 0) {
            removed[n_sub++] = f;
        }
    } else {
        if (const int f = v3_board_feature(king, perspective, encode_piece(mover, old_type), move.from); f >= 0) {
            removed[n_sub++] = f;
        }
        if (captured != 0) {
            if (const int f = v3_board_feature(king, perspective, captured, move.to); f >= 0) {
                removed[n_sub++] = f;
            }
            const PieceType hand_type = unpromote(piece_type(captured));
            if (const int f = v3_hand_feature(king, perspective, mover, hand_type, hand_after - 1); f >= 0) {
                added[n_add++] = f;
            }
        }
    }
}

void NnueModel::refresh(const Position& position, NnueAccumulator& accumulator, NnueFinnyCache* finny) const {
    for (const Color perspective : {Color::Black, Color::White}) {
        const int side = static_cast<int>(perspective);
        const int king = position.find_king(perspective);
        if (finny != nullptr) {
            if (finny->model_ptr != this) finny->reset(this);
            bool mirror = false;
            const int bucket = v3_king_bucket(king, perspective, mirror);
            NnueFinnyEntry& entry = finny->entries[side][bucket];
            refresh_side_finny(position, perspective,
                               accumulator.v3_ft[side].data(), accumulator.v3_psqt[side].data(),
                               entry.ft.data(), entry.psqt.data(),
                               entry);
        } else {
            refresh_side_raw(position, perspective,
                             accumulator.v3_ft[side].data(), accumulator.v3_psqt[side].data());
        }
        accumulator.king_square[side] = king;
        accumulator.v3_computed[side] = true;
    }
    accumulator.v3_null_move = false;
    accumulator.position_key = position.position_key();
}

void NnueModel::update(const Position& before, const Move& move, const Position& after,
                       const NnueAccumulator& parent, NnueAccumulator& child,
                       NnueFinnyCache* finny) const {
    update(after, move, move.drop ? 0 : before.piece_at(move.to), parent, child, finny);
}

void NnueModel::update(const Position& after, const Move& move, int captured_piece,
                       const NnueAccumulator& parent, NnueAccumulator& child,
                       NnueFinnyCache* finny) const {
    const std::array<int, 2> parent_kings = parent.king_square;
    child.dirty = make_dirty_piece(after, move, captured_piece);
    child.king_square = child.dirty.king_square;
    child.position_key = child.dirty.position_key;
    child.v3_null_move = false;

    for (const Color perspective : {Color::Black, Color::White}) {
        const int side = static_cast<int>(perspective);
        if (parent_kings[side] != child.king_square[side]) {
            if (finny != nullptr) {
                if (finny->model_ptr != this) finny->reset(this);
                bool mirror = false;
                const int bucket = v3_king_bucket(child.king_square[side], perspective, mirror);
                NnueFinnyEntry& entry = finny->entries[side][bucket];
                refresh_side_finny(after, perspective,
                                   child.v3_ft[side].data(), child.v3_psqt[side].data(),
                                   entry.ft.data(), entry.psqt.data(),
                                   entry);
            } else {
                refresh_side_raw(after, perspective,
                                 child.v3_ft[side].data(), child.v3_psqt[side].data());
            }
            child.v3_computed[side] = true;
            continue;
        }
        int added[4];
        int removed[4];
        int n_add = 0;
        int n_sub = 0;
        collect_dirty_delta(child.dirty, perspective, added, n_add, removed, n_sub);
        apply_delta_raw(parent.v3_ft[side].data(), parent.v3_psqt[side].data(),
                        child.v3_ft[side].data(), child.v3_psqt[side].data(),
                        added, n_add, removed, n_sub);
        child.v3_computed[side] = true;
    }
}

void NnueModel::copy_accumulator(const NnueAccumulator& parent, NnueAccumulator& child) const {
    if (&parent == &child) return;
    const int l1 = v3_->l1_half;
    for (int side = 0; side < 2; ++side) {
        std::copy_n(parent.v3_ft[side].data(), l1, child.v3_ft[side].data());
        std::copy_n(parent.v3_psqt[side].data(), kNnueV3Buckets, child.v3_psqt[side].data());
    }
    child.king_square = parent.king_square;
    child.v3_computed = parent.v3_computed;
    child.v3_null_move = parent.v3_null_move;
    child.dirty = parent.dirty;
    child.position_key = parent.position_key;
}

int NnueModel::evaluate_scalar_raw(const Position& position,
                                   const std::int16_t* black_ft, const std::int32_t* black_psqt,
                                   const std::int16_t* white_ft, const std::int32_t* white_psqt) const {
    const int l1 = v3_->l1_half;
    const int l2 = v3_->l2;
    const bool use_screlu = (v3_->activation == NnueV3Activation::SCReLU);
    const int fc1_in = use_screlu ? (l1 * 2) : l1;
    const bool black_stm = (position.side_to_move() == Color::Black);
    const std::int16_t* stm_ft = black_stm ? black_ft : white_ft;
    const std::int16_t* nstm_ft = black_stm ? white_ft : black_ft;
    const std::int32_t* stm_psqt = black_stm ? black_psqt : white_psqt;
    const std::int32_t* nstm_psqt = black_stm ? white_psqt : black_psqt;
    const int bucket = v3_bucket(position);
    const auto& bk = v3_->buckets[bucket];

    std::array<std::uint8_t, kNnueV3MaxL1 * 2> l1_out{};
    const std::int16_t* sides[2] = {stm_ft, nstm_ft};
    if (use_screlu) {
        for (int p = 0; p < 2; ++p) {
            const std::int16_t* acc = sides[p];
            std::uint8_t* dst = l1_out.data() + p * l1;
            for (int i = 0; i < l1; ++i) {
                const int a = std::clamp(int(acc[i]), 0, 127);
                dst[i] = static_cast<std::uint8_t>((a * a) >> 7);
            }
        }
    } else {
        const int half = l1 / 2;
        for (int p = 0; p < 2; ++p) {
            const std::int16_t* acc = sides[p];
            std::uint8_t* dst = l1_out.data() + p * half;
            for (int i = 0; i < half; ++i) {
                const int a = std::clamp(int(acc[i]), 0, 127);
                const int b = std::clamp(int(acc[i + half]), 0, 127);
                dst[i] = static_cast<std::uint8_t>((a * b) >> 7);
            }
        }
    }

    std::array<std::uint8_t, kNnueV3MaxL2> fc1_out{};
    for (int o = 0; o < l2; ++o) {
        std::int32_t sum = bk.fc1_bias[o];
        const std::int8_t* w = bk.fc1_weights.data() + static_cast<std::size_t>(o) * fc1_in;
        for (int i = 0; i < fc1_in; ++i) {
            sum += static_cast<std::int32_t>(l1_out[i]) * static_cast<std::int32_t>(w[i]);
        }
        fc1_out[o] = static_cast<std::uint8_t>(sum <= 0 ? 0 : std::min(sum >> 6, 127));
    }

    std::array<std::uint8_t, kNnueV3L3> fc2_out{};
    for (int o = 0; o < kNnueV3L3; ++o) {
        std::int32_t sum = bk.fc2_bias[o];
        const std::int8_t* w = bk.fc2_weights.data() + static_cast<std::size_t>(o) * l2;
        for (int i = 0; i < l2; ++i) {
            sum += static_cast<std::int32_t>(fc1_out[i]) * static_cast<std::int32_t>(w[i]);
        }
        fc2_out[o] = static_cast<std::uint8_t>(sum <= 0 ? 0 : std::min(sum >> 6, 127));
    }

    std::int32_t nn_sum = bk.fc3_bias;
    for (int i = 0; i < kNnueV3L3; ++i) {
        nn_sum += static_cast<std::int32_t>(fc2_out[i]) * static_cast<std::int32_t>(bk.fc3_weights[i]);
    }
    const int nn_cp = nn_sum / kNnueV3Fc3Divisor;
    const int psqt_cp = (stm_psqt[bucket] - nstm_psqt[bucket]) / kNnueV3PsqtScale;
    return psqt_cp + nn_cp + v3_->tempo;
}

int NnueModel::evaluate_raw(const Position& position,
                            const std::int16_t* black_ft, const std::int32_t* black_psqt,
                            const std::int16_t* white_ft, const std::int32_t* white_psqt) const {
#if defined(__AVX2__)
    const int l1 = v3_->l1_half;
    const int l2 = v3_->l2;
    const bool use_screlu = (v3_->activation == NnueV3Activation::SCReLU);
    const bool black_stm = (position.side_to_move() == Color::Black);
    const std::int16_t* stm_ft = black_stm ? black_ft : white_ft;
    const std::int16_t* nstm_ft = black_stm ? white_ft : black_ft;
    const std::int32_t* stm_psqt = black_stm ? black_psqt : white_psqt;
    const std::int32_t* nstm_psqt = black_stm ? white_psqt : black_psqt;
    const int bucket = v3_bucket(position);
    const auto& bk = v3_->buckets[bucket];

    alignas(32) std::uint32_t l1_u32[(kNnueV3MaxL1 * 2) / 4];
    alignas(32) std::uint16_t nnz_idx[(kNnueV3MaxL1 * 2) / 4 + 8];
    const int nnz_count = use_screlu
        ? nnue_simd::activate_and_extract_nnz<true>(stm_ft, nstm_ft, l1, l1_u32, nnz_idx)
        : nnue_simd::activate_and_extract_nnz<false>(stm_ft, nstm_ft, l1, l1_u32, nnz_idx);

    alignas(32) std::uint32_t fc1_u32[kNnueV3MaxL2 / 4];
    const int fc1_group = v3_fc1_group_[bucket];
    const unsigned fc1_mask =
        (l2 == 32) ? nnue_simd::sparse_affine_crelu<32>(l1_u32, nnz_idx, nnz_count, bk.fc1_bias.data(),
                                                        v3_fc1_packed_[bucket].data(), fc1_u32, fc1_group)
                   : nnue_simd::sparse_affine_crelu<64>(l1_u32, nnz_idx, nnz_count, bk.fc1_bias.data(),
                                                        v3_fc1_packed_[bucket].data(), fc1_u32, fc1_group);

    const std::int32_t nn_sum = nnue_simd::sparse_fc2_and_fc3(
        fc1_u32, fc1_mask, bk.fc2_bias.data(), v3_fc2_packed_[bucket].data(),
        bk.fc3_bias, bk.fc3_weights.data());
    const int nn_cp = nn_sum / kNnueV3Fc3Divisor;
    const int psqt_cp = (stm_psqt[bucket] - nstm_psqt[bucket]) / kNnueV3PsqtScale;
    return psqt_cp + nn_cp + v3_->tempo;
#else
    return evaluate_scalar_raw(position, black_ft, black_psqt, white_ft, white_psqt);
#endif
}

int NnueModel::evaluate_v3_scalar(const Position& position, const NnueAccumulator& accumulator) const {
    return evaluate_scalar_raw(position,
                               accumulator.v3_ft[0].data(), accumulator.v3_psqt[0].data(),
                               accumulator.v3_ft[1].data(), accumulator.v3_psqt[1].data());
}

int NnueModel::evaluate(const Position& position, const NnueAccumulator& accumulator) const {
    return evaluate_raw(position,
                        accumulator.v3_ft[0].data(), accumulator.v3_psqt[0].data(),
                        accumulator.v3_ft[1].data(), accumulator.v3_psqt[1].data());
}

int NnueModel::evaluate_single(const Position& position) const {
    struct ThreadScratch {
        AlignedBuffer<std::int16_t> ft;
        alignas(32) std::array<std::array<std::int32_t, kNnueV3Buckets>, 2> psqt{};
    };
    thread_local ThreadScratch scratch;
    const std::size_t need = static_cast<std::size_t>(v3_->l1_half) * 2;
    if (scratch.ft.size() < need) {
        scratch.ft.allocate(need);
    }
    std::int16_t* black_ft = scratch.ft.data();
    std::int16_t* white_ft = scratch.ft.data() + v3_->l1_half;
    refresh_side_raw(position, Color::Black, black_ft, scratch.psqt[0].data());
    refresh_side_raw(position, Color::White, white_ft, scratch.psqt[1].data());
    return evaluate_raw(position, black_ft, scratch.psqt[0].data(), white_ft, scratch.psqt[1].data());
}

}  // namespace shogi

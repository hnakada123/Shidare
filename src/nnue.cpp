#include "nnue.h"
#include "nnue_simd.h"
#include "path_text.h"
#include "position.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

namespace shogi {
namespace {

constexpr char kMagic[] = "SHIDNN01";
using nnue_features::kHandLimits;
using nnue_features::kHandOffsets;

bool valid_v3_l1(int l1_half) {
    return l1_half >= kNnueV3MinL1 && l1_half <= kNnueV3MaxL1 && l1_half % 64 == 0;
}

bool valid_v3_l2(int l2) {
    return l2 == 32 || l2 == 64;
}

int v3_fc1_input_dim(int l1_half, NnueV3Activation activation) {
    return activation == NnueV3Activation::SCReLU ? (l1_half * 2) : l1_half;
}

std::uint32_t v3_payload_size(int l1_half, int l2 = kNnueV3L2,
                              NnueV3Activation activation = NnueV3Activation::PairwiseCReLU) {
    const std::uint64_t fc1_in = static_cast<std::uint64_t>(v3_fc1_input_dim(l1_half, activation));
    const std::uint64_t l2_u = static_cast<std::uint64_t>(l2);
    const std::uint64_t ft_bias_bytes = static_cast<std::uint64_t>(l1_half) * 2ULL;
    const std::uint64_t ft_weight_bytes =
        static_cast<std::uint64_t>(kNnueV3FeatureCount) * static_cast<std::uint64_t>(l1_half) * 2ULL;
    const std::uint64_t psqt_bytes =
        static_cast<std::uint64_t>(kNnueV3FeatureCount) * static_cast<std::uint64_t>(kNnueV3Buckets) * 4ULL;
    const std::uint64_t per_bucket_bytes =
        l2_u * 4ULL +
        l2_u * fc1_in +
        static_cast<std::uint64_t>(kNnueV3L3) * 4ULL +
        static_cast<std::uint64_t>(kNnueV3L3) * l2_u +
        4ULL +
        static_cast<std::uint64_t>(kNnueV3L3) * 2ULL;
    const std::uint64_t total =
        ft_bias_bytes + ft_weight_bytes + psqt_bytes + per_bucket_bytes * kNnueV3Buckets + 4ULL;
    return static_cast<std::uint32_t>(total);
}

constexpr std::uint32_t kV3HeaderDims =
    static_cast<std::uint32_t>(kNnueV3L2) |
    (static_cast<std::uint32_t>(kNnueV3L3) << 8) |
    (static_cast<std::uint32_t>(kNnueV3Buckets) << 16);
constexpr std::uint32_t kV3HeaderScales =
    static_cast<std::uint32_t>(kNnueV3FtScale) |
    (static_cast<std::uint32_t>(kNnueV3WeightScale) << 16);

// 逐次 CRC32 計算器（ファイル全体の二重確保を避け、ストリーミング読込・書出と併用する）。
class StreamingCrc32 {
public:
    void update(const std::uint8_t* data, std::size_t len) {
        const auto& tbl = table();
        std::uint32_t c = state_;
        for (std::size_t i = 0; i < len; ++i) {
            c = tbl[(c ^ data[i]) & 255U] ^ (c >> 8);
        }
        state_ = c;
    }

    void update_u8(std::uint8_t v) { update(&v, 1); }
    void update_i16(std::int16_t v) {
        const auto u = static_cast<std::uint16_t>(v);
        const std::uint8_t b[2] = {static_cast<std::uint8_t>(u & 0xFFU),
                                   static_cast<std::uint8_t>(u >> 8)};
        update(b, 2);
    }
    void update_u32(std::uint32_t u) {
        const std::uint8_t b[4] = {static_cast<std::uint8_t>(u & 0xFFU),
                                   static_cast<std::uint8_t>((u >> 8) & 0xFFU),
                                   static_cast<std::uint8_t>((u >> 16) & 0xFFU),
                                   static_cast<std::uint8_t>((u >> 24) & 0xFFU)};
        update(b, 4);
    }

    std::uint32_t finish() const { return state_ ^ 0xffffffffU; }

private:
    static const std::array<std::uint32_t, 256>& table() {
        static const auto t = [] {
            std::array<std::uint32_t, 256> result{};
            for (std::uint32_t i = 0; i < 256; ++i) {
                auto v = i;
                for (int b = 0; b < 8; ++b) v = (v >> 1) ^ (0xedb88320U & (0U - (v & 1U)));
                result[i] = v;
            }
            return result;
        }();
        return t;
    }

    std::uint32_t state_ = 0xffffffffU;
};

std::uint32_t decode_u32_le(const std::uint8_t* p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
           (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}

std::int32_t to_signed32(std::uint32_t v) {
    return v <= 0x7fffffffU ? static_cast<std::int32_t>(v) : -1 - static_cast<std::int32_t>(~v);
}

std::int16_t decode_i16_le(const std::uint8_t* p) {
    const int value = int(p[0]) | (int(p[1]) << 8);
    return static_cast<std::int16_t>(value < 32768 ? value : value - 65536);
}

std::int8_t decode_i8(std::uint8_t b) {
    const int value = int(b);
    return static_cast<std::int8_t>(value < 128 ? value : value - 256);
}

// 境界検証＋逐次 CRC32 付きのストリーミングリーダー（100+ MiB モデルのピークメモリを半減する）。
class CheckedBinaryReader {
public:
    CheckedBinaryReader(std::ifstream& file, std::size_t expected_bytes)
        : file_(file), remaining_(expected_bytes) {}

    bool read_i8_array(std::int8_t* dst, std::size_t count) {
        std::size_t done = 0;
        while (done < count) {
            const std::size_t chunk = std::min<std::size_t>(count - done, buf_.size());
            if (!read_chunk(chunk)) return false;
            for (std::size_t i = 0; i < chunk; ++i) dst[done + i] = decode_i8(buf_[i]);
            done += chunk;
        }
        return true;
    }

    bool read_i16_array(std::int16_t* dst, std::size_t count) {
        std::size_t done = 0;
        const std::size_t max_elems = buf_.size() / 2;
        while (done < count) {
            const std::size_t n = std::min<std::size_t>(count - done, max_elems);
            if (!read_chunk(n * 2)) return false;
            for (std::size_t i = 0; i < n; ++i) dst[done + i] = decode_i16_le(buf_.data() + i * 2);
            done += n;
        }
        return true;
    }

    bool read_i32_array(std::int32_t* dst, std::size_t count) {
        std::size_t done = 0;
        const std::size_t max_elems = buf_.size() / 4;
        while (done < count) {
            const std::size_t n = std::min<std::size_t>(count - done, max_elems);
            if (!read_chunk(n * 4)) return false;
            for (std::size_t i = 0; i < n; ++i) dst[done + i] = to_signed32(decode_u32_le(buf_.data() + i * 4));
            done += n;
        }
        return true;
    }

    bool read_i32(std::int32_t& out) { return read_i32_array(&out, 1); }

    bool at_exact_end() {
        return remaining_ == 0 && file_.peek() == std::char_traits<char>::eof();
    }

    std::uint32_t crc32() const { return crc_.finish(); }

private:
    bool read_chunk(std::size_t bytes) {
        if (bytes > remaining_) return false;
        if (!file_.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(bytes))) {
            return false;
        }
        crc_.update(buf_.data(), bytes);
        remaining_ -= bytes;
        return true;
    }

    std::ifstream& file_;
    std::size_t remaining_ = 0;
    StreamingCrc32 crc_;
    std::array<std::uint8_t, 65536> buf_{};
};

// 巨大ペイロードの丸ごと確保を避けるチャンクバッファ書き出し器。
class CheckedBinaryWriter {
public:
    explicit CheckedBinaryWriter(std::ofstream& file) : file_(file) {}

    void write_raw(const void* data, std::size_t bytes) {
        const auto* src = static_cast<const std::uint8_t*>(data);
        while (bytes > 0) {
            if (pos_ == buf_.size()) flush();
            const std::size_t take = std::min<std::size_t>(bytes, buf_.size() - pos_);
            std::memcpy(buf_.data() + pos_, src, take);
            pos_ += take;
            src += take;
            bytes -= take;
        }
    }

    void write_u32(std::uint32_t u) {
        const std::uint8_t b[4] = {static_cast<std::uint8_t>(u & 0xFFU),
                                   static_cast<std::uint8_t>((u >> 8) & 0xFFU),
                                   static_cast<std::uint8_t>((u >> 16) & 0xFFU),
                                   static_cast<std::uint8_t>((u >> 24) & 0xFFU)};
        write_raw(b, 4);
    }

    void write_i16(std::int16_t v) {
        const auto u = static_cast<std::uint16_t>(v);
        const std::uint8_t b[2] = {static_cast<std::uint8_t>(u & 0xFFU),
                                   static_cast<std::uint8_t>(u >> 8)};
        write_raw(b, 2);
    }

    void write_i8(std::int8_t v) {
        const auto b = static_cast<std::uint8_t>(v);
        write_raw(&b, 1);
    }

    void flush() {
        if (pos_ > 0) {
            file_.write(reinterpret_cast<const char*>(buf_.data()), static_cast<std::streamsize>(pos_));
            pos_ = 0;
        }
    }

private:
    std::ofstream& file_;
    std::array<std::uint8_t, 65536> buf_{};
    std::size_t pos_ = 0;
};

std::uint32_t compute_payload_crc32(const NnueV3Parameters& p) {
    StreamingCrc32 crc;
    for (const auto v : p.ft_bias) crc.update_i16(v);
    for (const auto v : p.ft_weights) crc.update_i16(v);
    for (const auto v : p.psqt_weights) crc.update_u32(static_cast<std::uint32_t>(v));
    for (int b = 0; b < kNnueV3Buckets; ++b) {
        const auto& bk = p.buckets[b];
        for (const auto v : bk.fc1_bias) crc.update_u32(static_cast<std::uint32_t>(v));
        for (const auto v : bk.fc1_weights) crc.update_u8(static_cast<std::uint8_t>(v));
        for (const auto v : bk.fc2_bias) crc.update_u32(static_cast<std::uint32_t>(v));
        for (const auto v : bk.fc2_weights) crc.update_u8(static_cast<std::uint8_t>(v));
        crc.update_u32(static_cast<std::uint32_t>(bk.fc3_bias));
        for (const auto v : bk.fc3_weights) crc.update_i16(v);
    }
    crc.update_u32(static_cast<std::uint32_t>(p.tempo));
    return crc.finish();
}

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

void NnueFinnyCache::reset(const NnueModel* model) {
    model_ptr = model;
    for (auto& side_entries : entries) {
        for (auto& entry : side_entries) entry.initialized = false;
    }
}

NnueModel::NnueModel(std::unique_ptr<NnueV3Parameters> v3, std::uint32_t content_crc32)
    : v3_(std::move(v3)), content_crc32_(content_crc32) {
    const int l1 = v3_->l1_half;
    const int l2 = v3_->l2;
    const int fc1_in = v3_fc1_input_dim(l1, v3_->activation);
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

std::shared_ptr<const NnueModel> NnueModel::create_v3_with_crc(NnueV3Parameters parameters,
                                                               std::uint32_t crc,
                                                               bool use_provided_crc,
                                                               std::string& error) {
    error.clear();
    if (!valid_v3_l1(parameters.l1_half) || !valid_v3_l2(parameters.l2) ||
        (parameters.activation != NnueV3Activation::PairwiseCReLU &&
         parameters.activation != NnueV3Activation::SCReLU)) {
        error = "NNUE v3/v4 dimension or activation mismatch";
        return {};
    }
    const std::size_t l1 = static_cast<std::size_t>(parameters.l1_half);
    const std::size_t l2 = static_cast<std::size_t>(parameters.l2);
    const std::size_t fc1_in = static_cast<std::size_t>(v3_fc1_input_dim(parameters.l1_half, parameters.activation));
    if (parameters.ft_bias.size() != l1 ||
        parameters.ft_weights.size() != static_cast<std::size_t>(kNnueV3FeatureCount) * l1 ||
        parameters.psqt_weights.size() != static_cast<std::size_t>(kNnueV3FeatureCount) * kNnueV3Buckets) {
        error = "NNUE v3 feature transformer dimension mismatch";
        return {};
    }
    if (std::abs(static_cast<long long>(parameters.tempo)) > 1000 ||
        std::any_of(parameters.ft_bias.begin(), parameters.ft_bias.end(), [](std::int16_t x) { return std::abs(int(x)) > 2047; }) ||
        std::any_of(parameters.ft_weights.begin(), parameters.ft_weights.end(), [](std::int16_t x) { return std::abs(int(x)) > 767; }) ||
        std::any_of(parameters.psqt_weights.begin(), parameters.psqt_weights.end(), [](std::int32_t x) { return std::abs(static_cast<long long>(x)) > 2097152; })) {
        error = "NNUE v3 parameter outside supported range";
        return {};
    }
    for (int b = 0; b < kNnueV3Buckets; ++b) {
        const auto& bk = parameters.buckets[b];
        if (bk.fc1_bias.size() != l2 ||
            bk.fc1_weights.size() != l2 * fc1_in ||
            bk.fc2_weights.size() != static_cast<std::size_t>(kNnueV3L3) * l2) {
            error = "NNUE v3/v4 FC1/FC2 dimension mismatch";
            return {};
        }
        if (std::any_of(bk.fc1_bias.begin(), bk.fc1_bias.end(), [](std::int32_t x) { return std::abs(static_cast<long long>(x)) > 2000000; }) ||
            std::any_of(bk.fc1_weights.begin(), bk.fc1_weights.end(), [](std::int8_t x) { return std::abs(int(x)) > 127; }) ||
            std::any_of(bk.fc2_bias.begin(), bk.fc2_bias.end(), [](std::int32_t x) { return std::abs(static_cast<long long>(x)) > 2000000; }) ||
            std::any_of(bk.fc2_weights.begin(), bk.fc2_weights.end(), [](std::int8_t x) { return std::abs(int(x)) > 127; }) ||
            std::abs(static_cast<long long>(bk.fc3_bias)) > 100000000 ||
            std::any_of(bk.fc3_weights.begin(), bk.fc3_weights.end(), [](std::int16_t x) { return std::abs(int(x)) > 16384; })) {
            error = "NNUE v3 bucket parameter outside supported range";
            return {};
        }
    }
    const std::uint32_t final_crc = use_provided_crc ? crc : compute_payload_crc32(parameters);
    return std::shared_ptr<const NnueModel>(
        new NnueModel(std::make_unique<NnueV3Parameters>(std::move(parameters)), final_crc));
}

std::shared_ptr<const NnueModel> NnueModel::create_v3(NnueV3Parameters parameters, std::string& error) {
    return create_v3_with_crc(std::move(parameters), 0, false, error);
}

std::shared_ptr<const NnueModel> NnueModel::load(const std::filesystem::path& path, std::string& error) {
    error.clear();
    std::ifstream file(path, std::ios::binary);
    std::array<std::uint8_t, 36> header{};
    if (!file.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()))) {
        error = "Cannot read NNUE header: " + path_to_text(path);
        return {};
    }
    if (!std::equal(header.begin(), header.begin() + 8, kMagic)) {
        error = "Unsupported NNUE format, dimensions or quantization";
        return {};
    }
    const auto version = decode_u32_le(header.data() + 8);
    if (version != 3 && version != 4) {
        error = "Unsupported NNUE format, dimensions or quantization";
        return {};
    }
    const auto feature_count = decode_u32_le(header.data() + 12);
    const auto l1_half = decode_u32_le(header.data() + 16);
    const auto dims = decode_u32_le(header.data() + 20);
    const auto scales = decode_u32_le(header.data() + 24);
    const auto expected_size = decode_u32_le(header.data() + 28);
    const auto expected_crc = decode_u32_le(header.data() + 32);

    const int l2 = static_cast<int>(dims & 0xFFU);
    const int l3 = static_cast<int>((dims >> 8) & 0xFFU);
    const int buckets = static_cast<int>((dims >> 16) & 0xFFU);
    const int act_code = static_cast<int>((dims >> 24) & 0xFFU);
    const bool dims_ok = (version == 3)
        ? (dims == kV3HeaderDims)
        : (valid_v3_l2(l2) && l3 == kNnueV3L3 && buckets == kNnueV3Buckets &&
           (act_code == 0 || act_code == 1));
    const NnueV3Activation act = ((version >= 4) && act_code == 1)
        ? NnueV3Activation::SCReLU : NnueV3Activation::PairwiseCReLU;
    const int use_l2 = (version == 3) ? kNnueV3L2 : l2;
    if (feature_count != static_cast<std::uint32_t>(kNnueV3FeatureCount) ||
        l1_half > static_cast<std::uint32_t>(kNnueV3MaxL1) ||
        !valid_v3_l1(static_cast<int>(l1_half)) ||
        !dims_ok || scales != kV3HeaderScales ||
        expected_size != v3_payload_size(static_cast<int>(l1_half), use_l2, act)) {
        error = "Unsupported NNUE format, dimensions or quantization";
        return {};
    }

    NnueV3Parameters p;
    p.l1_half = static_cast<int>(l1_half);
    p.l2 = use_l2;
    p.activation = act;
    const std::size_t l1 = static_cast<std::size_t>(p.l1_half);
    const std::size_t l2_sz = static_cast<std::size_t>(p.l2);
    const std::size_t fc1_in = static_cast<std::size_t>(v3_fc1_input_dim(p.l1_half, p.activation));
    p.ft_bias.resize(l1);
    p.ft_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * l1);
    p.psqt_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * kNnueV3Buckets);

    CheckedBinaryReader reader(file, expected_size);
    bool ok = reader.read_i16_array(p.ft_bias.data(), p.ft_bias.size()) &&
              reader.read_i16_array(p.ft_weights.data(), p.ft_weights.size()) &&
              reader.read_i32_array(p.psqt_weights.data(), p.psqt_weights.size());
    for (int b = 0; ok && b < kNnueV3Buckets; ++b) {
        auto& bk = p.buckets[b];
        bk.fc1_bias.resize(l2_sz);
        bk.fc1_weights.resize(l2_sz * fc1_in);
        bk.fc2_weights.resize(static_cast<std::size_t>(kNnueV3L3) * l2_sz);
        ok = reader.read_i32_array(bk.fc1_bias.data(), bk.fc1_bias.size()) &&
             reader.read_i8_array(bk.fc1_weights.data(), bk.fc1_weights.size()) &&
             reader.read_i32_array(bk.fc2_bias.data(), bk.fc2_bias.size()) &&
             reader.read_i8_array(bk.fc2_weights.data(), bk.fc2_weights.size()) &&
             reader.read_i32(bk.fc3_bias) &&
             reader.read_i16_array(bk.fc3_weights.data(), bk.fc3_weights.size());
    }
    std::int32_t tempo = 0;
    ok = ok && reader.read_i32(tempo);
    p.tempo = tempo;
    if (!ok || !reader.at_exact_end()) {
        error = "NNUE payload size mismatch";
        return {};
    }
    const std::uint32_t actual_crc = reader.crc32();
    if (actual_crc != expected_crc) {
        error = "NNUE checksum mismatch";
        return {};
    }
    return create_v3_with_crc(std::move(p), actual_crc, true, error);
}

bool NnueModel::save(const std::filesystem::path& path, std::string& error) const {
    error.clear();
    const auto expected = v3_payload_size(v3_->l1_half, v3_->l2, v3_->activation);
    const bool is_v4 = (v3_->activation != NnueV3Activation::PairwiseCReLU) || (v3_->l2 != kNnueV3L2);
    const std::uint32_t ver = is_v4 ? 4U : 3U;
    const std::uint32_t dims =
        static_cast<std::uint32_t>(v3_->l2) |
        (static_cast<std::uint32_t>(kNnueV3L3) << 8) |
        (static_cast<std::uint32_t>(kNnueV3Buckets) << 16) |
        (static_cast<std::uint32_t>(v3_->activation) << 24);

    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        error = "Cannot write NNUE model: " + path_to_text(path);
        return false;
    }

    CheckedBinaryWriter writer(file);
    writer.write_raw(kMagic, 8);
    for (const auto value : {ver, static_cast<std::uint32_t>(kNnueV3FeatureCount),
                             static_cast<std::uint32_t>(v3_->l1_half),
                             dims, kV3HeaderScales, expected, content_crc32_}) {
        writer.write_u32(value);
    }
    for (const auto v : v3_->ft_bias) writer.write_i16(v);
    for (const auto v : v3_->ft_weights) writer.write_i16(v);
    for (const auto v : v3_->psqt_weights) writer.write_u32(static_cast<std::uint32_t>(v));
    for (int b = 0; b < kNnueV3Buckets; ++b) {
        const auto& bk = v3_->buckets[b];
        for (const auto v : bk.fc1_bias) writer.write_u32(static_cast<std::uint32_t>(v));
        for (const auto v : bk.fc1_weights) writer.write_i8(v);
        for (const auto v : bk.fc2_bias) writer.write_u32(static_cast<std::uint32_t>(v));
        for (const auto v : bk.fc2_weights) writer.write_i8(v);
        writer.write_u32(static_cast<std::uint32_t>(bk.fc3_bias));
        for (const auto v : bk.fc3_weights) writer.write_i16(v);
    }
    writer.write_u32(static_cast<std::uint32_t>(v3_->tempo));
    writer.flush();
    file.close();
    if (!file) {
        error = "Cannot write NNUE model: " + path_to_text(path);
        return false;
    }
    return true;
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
    std::copy_n(v3_->ft_bias.data(), l1, dst_ft);
    std::fill_n(dst_psqt, kNnueV3Buckets, 0);
    nnue_simd::ft_update_inplace(dst_ft, dst_psqt, l1, kNnueV3Buckets,
                                 v3_->ft_weights.data(), v3_->psqt_weights.data(),
                                 added, n_add, nullptr, 0);
}

void NnueModel::refresh_side_finny(const Position& position, Color perspective,
                                   std::int16_t* dst_ft, std::int32_t* dst_psqt,
                                   std::int16_t* entry_ft, std::int32_t* entry_psqt,
                                   std::array<std::int8_t, kSquareCount>& entry_board,
                                   std::array<std::array<std::uint8_t, 8>, 2>& entry_hands,
                                   bool& entry_initialized) const {
    const int l1 = v3_->l1_half;
    const int king = position.find_king(perspective);
    bool mirror = false;
    const int bucket = v3_king_bucket(king, perspective, mirror);
    const int base = bucket * kNnueV3FeaturesPerKing;

    if (!entry_initialized) {
        std::copy_n(v3_->ft_bias.data(), l1, entry_ft);
        std::fill_n(entry_psqt, kNnueV3Buckets, 0);
        entry_board.fill(0);
        entry_hands[0].fill(0);
        entry_hands[1].fill(0);
        entry_initialized = true;
    }

    int added[256];
    int removed[256];
    int n_add = 0;
    int n_sub = 0;

    // 変換後マス（oriented + mirrored）で正規化するため、左右対称の玉位置でも 46 バケットを共有できる。
    for (int sq = 0; sq < kSquareCount; ++sq) {
        const int tsq = transform_square(sq, perspective, mirror);
        const std::int8_t old_tag = entry_board[tsq];
        const std::int8_t new_tag = finny_board_tag(position.piece_at(sq), perspective);
        if (old_tag != new_tag) {
            if (old_tag != 0) {
                removed[n_sub++] = base + (int(old_tag) - 1) * kSquareCount + tsq;
            }
            if (new_tag != 0) {
                added[n_add++] = base + (int(new_tag) - 1) * kSquareCount + tsq;
            }
            entry_board[tsq] = new_tag;
        }
    }

    const int hand_base = base + 27 * kSquareCount;
    for (int rel = 0; rel < 2; ++rel) {
        const Color owner = (rel == 0) ? perspective : opposite(perspective);
        const int owner_off = (rel == 0) ? 0 : 38;
        for (int t = 1; t <= 7; ++t) {
            const auto pt = static_cast<PieceType>(t);
            const int old_cnt = entry_hands[rel][t];
            const int new_cnt = std::min(position.hand_count(owner, pt), kHandLimits[t]);
            if (old_cnt != new_cnt) {
                const int slot_base = hand_base + owner_off + kHandOffsets[t];
                for (int s = old_cnt; s < new_cnt; ++s) added[n_add++] = slot_base + s;
                for (int s = new_cnt; s < old_cnt; ++s) removed[n_sub++] = slot_base + s;
                entry_hands[rel][t] = static_cast<std::uint8_t>(new_cnt);
            }
        }
    }

    if (n_add > 0 || n_sub > 0) {
        nnue_simd::ft_update_inplace(entry_ft, entry_psqt, l1, kNnueV3Buckets,
                                     v3_->ft_weights.data(), v3_->psqt_weights.data(),
                                     added, n_add, removed, n_sub);
    }
    std::copy_n(entry_ft, l1, dst_ft);
    std::copy_n(entry_psqt, kNnueV3Buckets, dst_psqt);
}

void NnueModel::apply_delta_raw(const std::int16_t* src_ft, const std::int32_t* src_psqt,
                                std::int16_t* dst_ft, std::int32_t* dst_psqt,
                                const int* added, int n_add, const int* removed, int n_sub) const {
    nnue_simd::ft_update(src_ft, dst_ft, src_psqt, dst_psqt,
                         v3_->l1_half, kNnueV3Buckets,
                         v3_->ft_weights.data(), v3_->psqt_weights.data(),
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
                               entry.board, entry.hands, entry.initialized);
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
                                   entry.board, entry.hands, entry.initialized);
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
    const unsigned fc1_mask = (l2 == 32)
        ? nnue_simd::sparse_affine_crelu_idx<32>(l1_u32, nnz_idx, nnz_count,
                                                 bk.fc1_bias.data(), v3_fc1_packed_[bucket].data(), fc1_u32)
        : nnue_simd::sparse_affine_crelu_idx<64>(l1_u32, nnz_idx, nnz_count,
                                                 bk.fc1_bias.data(), v3_fc1_packed_[bucket].data(), fc1_u32);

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

// ---------------------------------------------------------------------------
// NnueEvalState (コンパクト 64B アライン動的スタック + 46-bucket Finny + null-move エイリアシング)

void NnueEvalState::allocate_for_l1(int l1_half) {
    const std::size_t max_slots = static_cast<std::size_t>(kMaxDepth) + 1;
    if (l1_half_ == l1_half && slots_.size() == max_slots && !stack_ft_.empty()) {
        return;
    }
    l1_half_ = l1_half;
    slots_.assign(max_slots, SlotMeta{});
    stack_ft_.allocate(max_slots * 2 * static_cast<std::size_t>(l1_half));
    stack_psqt_.allocate(max_slots * 2 * static_cast<std::size_t>(kNnueV3Buckets));
    finny_meta_.assign(2 * static_cast<std::size_t>(kNnueV3KingBuckets), FinnyMeta{});
    finny_ft_.allocate(2 * static_cast<std::size_t>(kNnueV3KingBuckets) * static_cast<std::size_t>(l1_half));
    finny_psqt_.allocate(2 * static_cast<std::size_t>(kNnueV3KingBuckets) * static_cast<std::size_t>(kNnueV3Buckets));
}

void NnueEvalState::invalidate_all() {
    for (auto& slot : slots_) {
        slot.computed = {false, false};
        slot.is_null = false;
        slot.alias_ply = -1;
        slot.position_key = 0;
    }
    for (auto& fm : finny_meta_) {
        fm.initialized = false;
    }
}

void NnueEvalState::reset(std::shared_ptr<const NnueModel> model) {
    const std::uint32_t new_crc = model ? model->content_crc32() : 0U;
    const bool model_changed = (model_.get() != model.get()) || (model_crc32_ != new_crc);
    model_ = std::move(model);
    model_crc32_ = new_crc;
    if (!model_) {
        if (!slots_.empty()) invalidate_all();
        return;
    }
    const int new_l1 = model_->hidden_size();
    const bool resized = (l1_half_ != new_l1) || slots_.empty();
    allocate_for_l1(new_l1);
    if (model_changed || resized) {
        invalidate_all();
    }
}

void NnueEvalState::refresh(const Position& position, int ply) {
    SlotMeta& slot = slots_[static_cast<std::size_t>(ply)];
    for (const Color perspective : {Color::Black, Color::White}) {
        const int side = static_cast<int>(perspective);
        const int king = position.find_king(perspective);
        bool mirror = false;
        const int bucket = NnueModel::v3_king_bucket(king, perspective, mirror);
        FinnyMeta& fm = finny_meta(side, bucket);
        model_->refresh_side_finny(position, perspective,
                                   slot_ft(ply, side), slot_psqt(ply, side),
                                   finny_ft(side, bucket), finny_psqt(side, bucket),
                                   fm.board, fm.hands, fm.initialized);
        slot.king_square[side] = king;
        slot.computed[side] = true;
    }
    slot.is_null = false;
    slot.alias_ply = -1;
    slot.position_key = position.position_key();
}

void NnueEvalState::enter_root_child(const Position& root, const Position& child, const Move& move, int captured) {
    const SlotMeta& root_slot = slots_[0];
    if (!root_slot.computed[0] || !root_slot.computed[1] || root_slot.position_key != root.position_key()) {
        refresh(root, 0);
    }
    push_move(child, move, captured, 0);
}

void NnueEvalState::push_dirty(const DirtyPiece& dirty, int ply) {
    SlotMeta& dst = slots_[static_cast<std::size_t>(ply + 1)];
    dst.computed = {false, false};
    dst.is_null = false;
    dst.alias_ply = -1;
    dst.king_square = dirty.king_square;
    dst.position_key = dirty.position_key;
    dst.dirty = dirty;
}

void NnueEvalState::push_move(const Position& child, const Move& move, int captured, int ply) {
    push_dirty(NnueModel::make_dirty_piece(child, move, captured), ply);
}

void NnueEvalState::push_null(int ply) {
    const int src_ply = resolve_alias_ply(ply);
    const SlotMeta& src = slots_[static_cast<std::size_t>(src_ply)];
    SlotMeta& dst = slots_[static_cast<std::size_t>(ply + 1)];
    // 2 KiB コピーを省き、親の実スロットを直接エイリアス参照する。
    dst.computed = {false, false};
    dst.is_null = true;
    dst.alias_ply = src_ply;
    dst.king_square = src.king_square;
    dst.position_key = src.position_key;
}

int NnueEvalState::resolve_alias_ply(int ply) const {
    while (ply > 0 && slots_[static_cast<std::size_t>(ply)].is_null) {
        const int next = slots_[static_cast<std::size_t>(ply)].alias_ply;
        ply = (next >= 0 && next < ply) ? next : (ply - 1);
    }
    return ply;
}

void NnueEvalState::ensure_computed(const Position& position, int ply) {
    const int target = resolve_alias_ply(ply);
    for (int side = 0; side < 2; ++side) {
        if (slots_[static_cast<std::size_t>(target)].computed[side]) continue;
        const Color perspective = static_cast<Color>(side);

        // 計算済みの最も近い祖先まで遡る（null move は alias_ply でスキップ）。
        int chain[kMaxDepth + 1];
        int chain_len = 0;
        int cur = target;
        bool need_refresh = false;
        while (cur > 0 && !slots_[static_cast<std::size_t>(cur)].computed[side]) {
            const int prev = resolve_alias_ply(cur - 1);
            if (slots_[static_cast<std::size_t>(cur)].king_square[side] !=
                slots_[static_cast<std::size_t>(prev)].king_square[side]) {
                need_refresh = true;
                break;
            }
            chain[chain_len++] = cur;
            cur = prev;
        }
        if (need_refresh || !slots_[static_cast<std::size_t>(cur)].computed[side]) {
            const int king = position.find_king(perspective);
            bool mirror = false;
            const int bucket = NnueModel::v3_king_bucket(king, perspective, mirror);
            FinnyMeta& fm = finny_meta(side, bucket);
            model_->refresh_side_finny(position, perspective,
                                       slot_ft(target, side), slot_psqt(target, side),
                                       finny_ft(side, bucket), finny_psqt(side, bucket),
                                       fm.board, fm.hands, fm.initialized);
            slots_[static_cast<std::size_t>(target)].king_square[side] = king;
            slots_[static_cast<std::size_t>(target)].computed[side] = true;
            continue;
        }

        int src_idx = cur;
        for (int i = chain_len - 1; i >= 0; --i) {
            const int dst_idx = chain[i];
            int added[4];
            int removed[4];
            int n_add = 0;
            int n_sub = 0;
            NnueModel::collect_dirty_delta(slots_[static_cast<std::size_t>(dst_idx)].dirty,
                                           perspective, added, n_add, removed, n_sub);
            model_->apply_delta_raw(slot_ft(src_idx, side), slot_psqt(src_idx, side),
                                    slot_ft(dst_idx, side), slot_psqt(dst_idx, side),
                                    added, n_add, removed, n_sub);
            slots_[static_cast<std::size_t>(dst_idx)].computed[side] = true;
            src_idx = dst_idx;
        }
    }
}

int NnueEvalState::evaluate(const Position& position, int ply) {
    const int target = resolve_alias_ply(ply);
    ensure_computed(position, target);
    return model_->evaluate_raw(position,
                                slot_ft(target, 0), slot_psqt(target, 0),
                                slot_ft(target, 1), slot_psqt(target, 1));
}

int NnueEvalState::evaluate_scalar(const Position& position, int ply) {
    const int target = resolve_alias_ply(ply);
    ensure_computed(position, target);
    return model_->evaluate_scalar_raw(position,
                                       slot_ft(target, 0), slot_psqt(target, 0),
                                       slot_ft(target, 1), slot_psqt(target, 1));
}

}  // namespace shogi

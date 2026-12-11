// SHIDNN01 v3/v4 バイナリ形式の読み書き・逐次 CRC32 検証・パラメータ値域検証。
// 推論コア（nnue.cpp）や探索スタック（nnue_state.cpp）からファイル I/O を分離する。

#include "nnue.h"
#include "path_text.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <new>
#include <system_error>
#include <utility>

namespace shogi {
namespace {

constexpr char kMagic[] = "SHIDNN01";

std::uint32_t v3_payload_size(int l1_half, int l2 = kNnueV3L2,
                              NnueV3Activation activation = NnueV3Activation::PairwiseCReLU) {
    const std::uint64_t fc1_in =
        static_cast<std::uint64_t>(nnue_detail::v3_fc1_input_dim(l1_half, activation));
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
            for (std::size_t i = 0; i < n; ++i) {
                dst[done + i] = to_signed32(decode_u32_le(buf_.data() + i * 4));
            }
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

}  // namespace

std::shared_ptr<const NnueModel> NnueModel::create_v3_with_crc(NnueV3Parameters parameters,
                                                               std::uint32_t crc,
                                                               bool use_provided_crc,
                                                               std::string& error) {
    error.clear();
    if (!nnue_detail::valid_v3_l1(parameters.l1_half) || !nnue_detail::valid_v3_l2(parameters.l2) ||
        (parameters.activation != NnueV3Activation::PairwiseCReLU &&
         parameters.activation != NnueV3Activation::SCReLU)) {
        error = "NNUE v3/v4 dimension or activation mismatch";
        return {};
    }
    const std::size_t l1 = static_cast<std::size_t>(parameters.l1_half);
    const std::size_t l2 = static_cast<std::size_t>(parameters.l2);
    const std::size_t fc1_in = static_cast<std::size_t>(
        nnue_detail::v3_fc1_input_dim(parameters.l1_half, parameters.activation));
    if (parameters.ft_bias.size() != l1 ||
        parameters.ft_weights.size() != static_cast<std::size_t>(kNnueV3FeatureCount) * l1 ||
        parameters.psqt_weights.size() != static_cast<std::size_t>(kNnueV3FeatureCount) * kNnueV3Buckets) {
        error = "NNUE v3 feature transformer dimension mismatch";
        return {};
    }
    if (std::abs(static_cast<long long>(parameters.tempo)) > 1000 ||
        std::any_of(parameters.ft_bias.begin(), parameters.ft_bias.end(),
                    [](std::int16_t x) { return std::abs(int(x)) > 2047; }) ||
        std::any_of(parameters.ft_weights.begin(), parameters.ft_weights.end(),
                    [](std::int16_t x) { return std::abs(int(x)) > 767; }) ||
        std::any_of(parameters.psqt_weights.begin(), parameters.psqt_weights.end(),
                    [](std::int32_t x) { return std::abs(static_cast<long long>(x)) > 2097152; })) {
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
        if (std::any_of(bk.fc1_bias.begin(), bk.fc1_bias.end(),
                        [](std::int32_t x) { return std::abs(static_cast<long long>(x)) > 2000000; }) ||
            std::any_of(bk.fc1_weights.begin(), bk.fc1_weights.end(),
                        [](std::int8_t x) { return std::abs(int(x)) > 127; }) ||
            std::any_of(bk.fc2_bias.begin(), bk.fc2_bias.end(),
                        [](std::int32_t x) { return std::abs(static_cast<long long>(x)) > 2000000; }) ||
            std::any_of(bk.fc2_weights.begin(), bk.fc2_weights.end(),
                        [](std::int8_t x) { return std::abs(int(x)) > 127; }) ||
            std::abs(static_cast<long long>(bk.fc3_bias)) > 100000000 ||
            std::any_of(bk.fc3_weights.begin(), bk.fc3_weights.end(),
                        [](std::int16_t x) { return std::abs(int(x)) > 16384; })) {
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
    constexpr std::uint64_t kMaxNnueFileBytes = 256ULL * 1024ULL * 1024ULL;
    std::error_code ec;
    const auto status = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::exists(status)) {
        error = "Cannot read NNUE header: " + path_to_text(path);
        return {};
    }
    if (!std::filesystem::is_regular_file(status)) {
        error = "NNUE path is not a regular file: " + path_to_text(path);
        return {};
    }
    const auto file_bytes = std::filesystem::file_size(path, ec);
    if (ec) {
        error = "Cannot read NNUE header: " + path_to_text(path);
        return {};
    }
    if (file_bytes > kMaxNnueFileBytes) {
        error = "NNUE file size outside supported range: " + path_to_text(path);
        return {};
    }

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
        : (nnue_detail::valid_v3_l2(l2) && l3 == kNnueV3L3 && buckets == kNnueV3Buckets &&
           (act_code == 0 || act_code == 1));
    const NnueV3Activation act = ((version >= 4) && act_code == 1)
        ? NnueV3Activation::SCReLU : NnueV3Activation::PairwiseCReLU;
    const int use_l2 = (version == 3) ? kNnueV3L2 : l2;
    if (feature_count != static_cast<std::uint32_t>(kNnueV3FeatureCount) ||
        l1_half > static_cast<std::uint32_t>(kNnueV3MaxL1) ||
        !nnue_detail::valid_v3_l1(static_cast<int>(l1_half)) ||
        !dims_ok || scales != kV3HeaderScales ||
        expected_size != v3_payload_size(static_cast<int>(l1_half), use_l2, act)) {
        error = "Unsupported NNUE format, dimensions or quantization";
        return {};
    }
    if (file_bytes != 36ULL + static_cast<std::uint64_t>(expected_size)) {
        error = "NNUE payload size mismatch";
        return {};
    }

    try {
        NnueV3Parameters p;
        p.l1_half = static_cast<int>(l1_half);
        p.l2 = use_l2;
        p.activation = act;
        const std::size_t l1 = static_cast<std::size_t>(p.l1_half);
        const std::size_t l2_sz = static_cast<std::size_t>(p.l2);
        const std::size_t fc1_in =
            static_cast<std::size_t>(nnue_detail::v3_fc1_input_dim(p.l1_half, p.activation));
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
    } catch (const std::bad_alloc&) {
        error = "Out of memory loading NNUE: " + path_to_text(path);
        return {};
    } catch (const std::exception& ex) {
        error = std::string("Failed to load NNUE: ") + ex.what();
        return {};
    }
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

}  // namespace shogi

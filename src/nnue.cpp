#include "nnue.h"
#include "path_text.h"
#include "position.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <utility>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace shogi {
namespace {
constexpr char kMagic[] = "SHIDNN01";
using nnue_features::kHandLimits;
using nnue_features::kHandOffsets;

std::uint32_t payload_size(int hidden) {
    return static_cast<std::uint32_t>(hidden * 4 + kNnueFeatureCount * hidden * 2 + hidden * 2 + 4);
}
bool valid_hidden(int hidden) {
    return hidden >= kNnueHidden && hidden <= kNnueMaxHidden && hidden % 32 == 0;
}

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
                              NnueV3Activation activation = NnueV3Activation::PairwiseCReLU,
                              bool has_rg_head = false) {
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
    const std::uint64_t rg_bytes = has_rg_head
        ? static_cast<std::uint64_t>(kNnueV3Buckets) * (4ULL + static_cast<std::uint64_t>(kNnueV3L3) * 2ULL)
        : 0ULL;
    const std::uint64_t total =
        ft_bias_bytes + ft_weight_bytes + psqt_bytes + per_bucket_bytes * kNnueV3Buckets + 4ULL + rg_bytes;
    return static_cast<std::uint32_t>(total);
}

constexpr std::uint32_t kV3HeaderDims =
    static_cast<std::uint32_t>(kNnueV3L2) |
    (static_cast<std::uint32_t>(kNnueV3L3) << 8) |
    (static_cast<std::uint32_t>(kNnueV3Buckets) << 16);
constexpr std::uint32_t kV3HeaderScales =
    static_cast<std::uint32_t>(kNnueV3FtScale) |
    (static_cast<std::uint32_t>(kNnueV3WeightScale) << 16);

int board_feature(int king, Color perspective, int piece, int square) {
    return nnue_features::legacy_board_feature(king, perspective, piece, square);
}
int hand_feature(int king, Color perspective, Color owner, PieceType piece, int slot) {
    return nnue_features::legacy_hand_feature(king, perspective, owner, piece, slot);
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
void append8(std::vector<std::uint8_t>& data, std::int8_t value) {
    data.push_back(static_cast<std::uint8_t>(value));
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
std::int8_t read8(const std::uint8_t* p) {
    const int value = int(p[0]);
    return static_cast<std::int8_t>(value < 128 ? value : value - 256);
}

void apply_v3_batch_inplace(std::int16_t* ft, std::int32_t* psqt, int l1,
                            const std::int16_t* ft_w, const std::int32_t* psqt_w,
                            const int* added, int n_add, const int* removed, int n_sub) {
#if defined(__AVX2__)
    for (int j = 0; j < l1; j += 64) {
        __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ft + j));
        __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ft + j + 16));
        __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ft + j + 32));
        __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ft + j + 48));
        for (int i = 0; i < n_add; ++i) {
            const std::int16_t* w = ft_w + static_cast<std::size_t>(added[i]) * l1 + j;
            r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)));
            r1 = _mm256_add_epi16(r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_add_epi16(r2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_add_epi16(r3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48)));
        }
        for (int i = 0; i < n_sub; ++i) {
            const std::int16_t* w = ft_w + static_cast<std::size_t>(removed[i]) * l1 + j;
            r0 = _mm256_sub_epi16(r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)));
            r1 = _mm256_sub_epi16(r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_sub_epi16(r2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_sub_epi16(r3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ft + j), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ft + j + 16), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ft + j + 32), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ft + j + 48), r3);
    }
    __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(psqt));
    for (int i = 0; i < n_add; ++i) {
        const std::int32_t* pw = psqt_w + static_cast<std::size_t>(added[i]) * kNnueV3Buckets;
        p = _mm256_add_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pw)));
    }
    for (int i = 0; i < n_sub; ++i) {
        const std::int32_t* pw = psqt_w + static_cast<std::size_t>(removed[i]) * kNnueV3Buckets;
        p = _mm256_sub_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pw)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(psqt), p);
#else
    for (int i = 0; i < n_add; ++i) {
        const std::int16_t* w = ft_w + static_cast<std::size_t>(added[i]) * l1;
        for (int j = 0; j < l1; ++j) ft[j] = static_cast<std::int16_t>(int(ft[j]) + int(w[j]));
        const std::int32_t* pw = psqt_w + static_cast<std::size_t>(added[i]) * kNnueV3Buckets;
        for (int b = 0; b < kNnueV3Buckets; ++b) psqt[b] += pw[b];
    }
    for (int i = 0; i < n_sub; ++i) {
        const std::int16_t* w = ft_w + static_cast<std::size_t>(removed[i]) * l1;
        for (int j = 0; j < l1; ++j) ft[j] = static_cast<std::int16_t>(int(ft[j]) - int(w[j]));
        const std::int32_t* pw = psqt_w + static_cast<std::size_t>(removed[i]) * kNnueV3Buckets;
        for (int b = 0; b < kNnueV3Buckets; ++b) psqt[b] -= pw[b];
    }
#endif
}

#if defined(__AVX2__)
struct alignas(64) NnzLookupTable {
    alignas(16) std::uint16_t entries[256][8]{};
    constexpr NnzLookupTable() {
        for (int m = 0; m < 256; ++m) {
            int cnt = 0;
            for (int b = 0; b < 8; ++b) {
                if ((m >> b) & 1) entries[m][cnt++] = static_cast<std::uint16_t>(b);
            }
        }
    }
};
constexpr NnzLookupTable kNnzTable{};
#endif

}  // namespace

void NnueFinnyCache::reset(const NnueModel* model) {
    model_ptr = model;
    for (auto& side_entries : entries) {
        for (auto& entry : side_entries) entry.initialized = false;
    }
}

NnueModel::NnueModel(NnueParameters parameters) : parameters_(std::move(parameters)) {}
NnueModel::NnueModel(std::unique_ptr<NnueV3Parameters> v3) : v3_(std::move(v3)) {
    const int l1 = v3_->l1_half;
    const int l2 = v3_->l2;
    const int fc1_in = v3_fc1_input_dim(l1, v3_->activation);
    const int fc1_chunks = fc1_in / 4;
    const int fc2_chunks = l2 / 4;
    for (int b = 0; b < kNnueV3Buckets; ++b) {
        const auto& bk = v3_->buckets[b];
        const std::size_t fc1_bytes = static_cast<std::size_t>(l2) * fc1_in;
        v3_fc1_packed_[b].resize(fc1_bytes + 64);
        const auto fc1_base = reinterpret_cast<std::uintptr_t>(v3_fc1_packed_[b].data());
        auto* fc1_dst = reinterpret_cast<std::int8_t*>((fc1_base + 63U) & ~std::uintptr_t(63U));
        v3_fc1_ptr_[b] = fc1_dst;
        for (int k = 0; k < fc1_chunks; ++k) {
            for (int o = 0; o < l2; ++o) {
                for (int c = 0; c < 4; ++c) {
                    fc1_dst[static_cast<std::size_t>((k * l2 + o) * 4 + c)] =
                        bk.fc1_weights[static_cast<std::size_t>(o * fc1_in + k * 4 + c)];
                }
            }
        }
        const std::size_t fc2_bytes = static_cast<std::size_t>(kNnueV3L3) * l2;
        v3_fc2_packed_[b].resize(fc2_bytes + 64);
        const auto fc2_base = reinterpret_cast<std::uintptr_t>(v3_fc2_packed_[b].data());
        auto* fc2_dst = reinterpret_cast<std::int8_t*>((fc2_base + 63U) & ~std::uintptr_t(63U));
        v3_fc2_ptr_[b] = fc2_dst;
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

std::shared_ptr<const NnueModel> NnueModel::create_v3(NnueV3Parameters parameters, std::string& error) {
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
            std::any_of(bk.fc3_weights.begin(), bk.fc3_weights.end(), [](std::int16_t x) { return std::abs(int(x)) > 16384; }) ||
            (parameters.has_rg_head &&
             (std::abs(static_cast<long long>(bk.rg_bias)) > 100000000 ||
              std::any_of(bk.rg_weights.begin(), bk.rg_weights.end(), [](std::int16_t x) { return std::abs(int(x)) > 16384; })))) {
            error = "NNUE v3 bucket parameter outside supported range";
            return {};
        }
    }
    return std::shared_ptr<const NnueModel>(new NnueModel(std::make_unique<NnueV3Parameters>(std::move(parameters))));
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
    const auto version = read32(header.data() + 8);
    if (version == 3 || version == 4 || version == 5 || version == 6) {
        const auto feature_count = read32(header.data() + 12);
        const auto l1_half = read32(header.data() + 16);
        const auto dims = read32(header.data() + 20);
        const auto scales = read32(header.data() + 24);
        const auto expected_size = read32(header.data() + 28);
        const int l2 = static_cast<int>(dims & 0xFFU);
        const int l3 = static_cast<int>((dims >> 8) & 0xFFU);
        const int buckets = static_cast<int>((dims >> 16) & 0xFFU);
        const int act_code = static_cast<int>((dims >> 24) & 0xFFU);
        const bool has_rg = (version == 5);
        const bool contact_buckets = (version == 6);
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
            expected_size != v3_payload_size(static_cast<int>(l1_half), use_l2, act, has_rg)) {
            error = "Unsupported NNUE format, dimensions or quantization";
            return {};
        }
        std::vector<std::uint8_t> payload(expected_size);
        if (!file.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size())) ||
            file.peek() != std::char_traits<char>::eof()) {
            error = "NNUE payload size mismatch";
            return {};
        }
        if (crc32(payload) != read32(header.data() + 32)) {
            error = "NNUE checksum mismatch";
            return {};
        }
        NnueV3Parameters p;
        p.l1_half = static_cast<int>(l1_half);
        p.l2 = use_l2;
        p.activation = act;
        p.has_rg_head = has_rg;
        p.contact_buckets = contact_buckets;
        const std::size_t l1 = static_cast<std::size_t>(p.l1_half);
        const std::size_t l2_sz = static_cast<std::size_t>(p.l2);
        const std::size_t fc1_in = static_cast<std::size_t>(v3_fc1_input_dim(p.l1_half, p.activation));
        p.ft_bias.resize(l1);
        p.ft_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * l1);
        p.psqt_weights.resize(static_cast<std::size_t>(kNnueV3FeatureCount) * kNnueV3Buckets);
        std::size_t offset = 0;
        for (auto& v : p.ft_bias) { v = read16(payload.data() + offset); offset += 2; }
        for (auto& v : p.ft_weights) { v = read16(payload.data() + offset); offset += 2; }
        for (auto& v : p.psqt_weights) { v = signed32(read32(payload.data() + offset)); offset += 4; }
        for (int b = 0; b < kNnueV3Buckets; ++b) {
            auto& bk = p.buckets[b];
            bk.fc1_bias.resize(l2_sz);
            bk.fc1_weights.resize(l2_sz * fc1_in);
            bk.fc2_weights.resize(static_cast<std::size_t>(kNnueV3L3) * l2_sz);
            for (auto& v : bk.fc1_bias) { v = signed32(read32(payload.data() + offset)); offset += 4; }
            for (auto& v : bk.fc1_weights) { v = read8(payload.data() + offset); offset += 1; }
            for (auto& v : bk.fc2_bias) { v = signed32(read32(payload.data() + offset)); offset += 4; }
            for (auto& v : bk.fc2_weights) { v = read8(payload.data() + offset); offset += 1; }
            bk.fc3_bias = signed32(read32(payload.data() + offset)); offset += 4;
            for (auto& v : bk.fc3_weights) { v = read16(payload.data() + offset); offset += 2; }
        }
        p.tempo = signed32(read32(payload.data() + offset)); offset += 4;
        if (has_rg) {
            for (int b = 0; b < kNnueV3Buckets; ++b) {
                auto& bk = p.buckets[b];
                bk.rg_bias = signed32(read32(payload.data() + offset)); offset += 4;
                for (auto& v : bk.rg_weights) { v = read16(payload.data() + offset); offset += 2; }
            }
        }
        return create_v3(std::move(p), error);
    }

    const auto width = read32(header.data() + 16);
    if ((version != 1 && version != 2) || width > kNnueMaxHidden || !valid_hidden(static_cast<int>(width)) ||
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
    if (v3_) {
        const auto expected = v3_payload_size(v3_->l1_half, v3_->l2, v3_->activation, v3_->has_rg_head);
        std::vector<std::uint8_t> payload;
        payload.reserve(expected);
        for (const auto v : v3_->ft_bias) append16(payload, v);
        for (const auto v : v3_->ft_weights) append16(payload, v);
        for (const auto v : v3_->psqt_weights) append32(payload, static_cast<std::uint32_t>(v));
        for (int b = 0; b < kNnueV3Buckets; ++b) {
            const auto& bk = v3_->buckets[b];
            for (const auto v : bk.fc1_bias) append32(payload, static_cast<std::uint32_t>(v));
            for (const auto v : bk.fc1_weights) append8(payload, v);
            for (const auto v : bk.fc2_bias) append32(payload, static_cast<std::uint32_t>(v));
            for (const auto v : bk.fc2_weights) append8(payload, v);
            append32(payload, static_cast<std::uint32_t>(bk.fc3_bias));
            for (const auto v : bk.fc3_weights) append16(payload, v);
        }
        append32(payload, static_cast<std::uint32_t>(v3_->tempo));
        if (v3_->has_rg_head) {
            for (int b = 0; b < kNnueV3Buckets; ++b) {
                const auto& bk = v3_->buckets[b];
                append32(payload, static_cast<std::uint32_t>(bk.rg_bias));
                for (const auto v : bk.rg_weights) append16(payload, v);
            }
        }
        const bool is_v4 = (v3_->activation != NnueV3Activation::PairwiseCReLU) || (v3_->l2 != kNnueV3L2);
        const std::uint32_t ver = v3_->contact_buckets ? 6U : (v3_->has_rg_head ? 5U : (is_v4 ? 4U : 3U));
        const std::uint32_t dims =
            static_cast<std::uint32_t>(v3_->l2) |
            (static_cast<std::uint32_t>(kNnueV3L3) << 8) |
            (static_cast<std::uint32_t>(kNnueV3Buckets) << 16) |
            (static_cast<std::uint32_t>(v3_->activation) << 24);
        std::vector<std::uint8_t> header(kMagic, kMagic + 8);
        for (const auto value : {ver, static_cast<std::uint32_t>(kNnueV3FeatureCount),
                                static_cast<std::uint32_t>(v3_->l1_half),
                                dims, kV3HeaderScales, expected, crc32(payload)}) {
            append32(header, value);
        }
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        file.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        file.close();
        if (!file) { error = "Cannot write NNUE model: " + path; return false; }
        return true;
    }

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

int NnueModel::v3_model_bucket(const Position& position) const {
    return (v3_ && v3_->contact_buckets)
        ? nnue_features::v3_contact_bucket_of(position)
        : nnue_features::v3_bucket_of(position);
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
            for (int slot = 0; slot < count; ++slot) features.push_back(v3_hand_feature(king, perspective, color, piece, slot));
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

void NnueModel::refresh_side_v3(const Position& position, Color perspective,
                                NnueAccumulator& accumulator, NnueFinnyCache* finny) const {
    const int side = static_cast<int>(perspective);
    const int l1 = v3_->l1_half;
    const int king = position.find_king(perspective);
    const std::int16_t* ft_w = v3_->ft_weights.data();
    const std::int32_t* psqt_w = v3_->psqt_weights.data();

    if (finny != nullptr) {
        if (finny->model_ptr != this) finny->reset(this);
        const int slot = (king >= 0 && king < kSquareCount) ? (king + 1) : 0;
        NnueFinnyEntry& entry = finny->entries[side][slot];
        if (!entry.initialized) {
            std::copy_n(v3_->ft_bias.data(), l1, entry.ft.data());
            entry.psqt.fill(0);
            entry.board.fill(0);
            entry.hands[0].fill(0);
            entry.hands[1].fill(0);
            entry.initialized = true;
        }
        int added[256];
        int removed[256];
        int n_add = 0;
        int n_sub = 0;
        for (int sq = 0; sq < kSquareCount; ++sq) {
            const int old_p = entry.board[sq];
            const int new_p = position.piece_at(sq);
            if (old_p != new_p) {
                if (old_p != 0) {
                    const int f = v3_board_feature(king, perspective, old_p, sq);
                    if (f >= 0) removed[n_sub++] = f;
                }
                if (new_p != 0) {
                    const int f = v3_board_feature(king, perspective, new_p, sq);
                    if (f >= 0) added[n_add++] = f;
                }
                entry.board[sq] = static_cast<std::int8_t>(new_p);
            }
        }
        for (int c = 0; c < 2; ++c) {
            const Color owner = static_cast<Color>(c);
            for (int t = 1; t <= 7; ++t) {
                const auto pt = static_cast<PieceType>(t);
                const int old_cnt = entry.hands[c][t];
                const int new_cnt = std::min(position.hand_count(owner, pt), kHandLimits[t]);
                if (old_cnt != new_cnt) {
                    for (int s = old_cnt; s < new_cnt; ++s) {
                        const int f = v3_hand_feature(king, perspective, owner, pt, s);
                        if (f >= 0) added[n_add++] = f;
                    }
                    for (int s = new_cnt; s < old_cnt; ++s) {
                        const int f = v3_hand_feature(king, perspective, owner, pt, s);
                        if (f >= 0) removed[n_sub++] = f;
                    }
                    entry.hands[c][t] = static_cast<std::uint8_t>(new_cnt);
                }
            }
        }
        if (n_add > 0 || n_sub > 0) {
            apply_v3_batch_inplace(entry.ft.data(), entry.psqt.data(), l1, ft_w, psqt_w,
                                   added, n_add, removed, n_sub);
        }
        std::copy_n(entry.ft.data(), l1, accumulator.v3_ft[side].data());
        std::copy_n(entry.psqt.data(), kNnueV3Buckets, accumulator.v3_psqt[side].data());
        accumulator.king_square[side] = king;
        accumulator.v3_computed[side] = true;
        return;
    }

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
    std::copy_n(v3_->ft_bias.data(), l1, accumulator.v3_ft[side].data());
    accumulator.v3_psqt[side].fill(0);
    apply_v3_batch_inplace(accumulator.v3_ft[side].data(), accumulator.v3_psqt[side].data(),
                           l1, ft_w, psqt_w, added, n_add, nullptr, 0);
    accumulator.king_square[side] = king;
    accumulator.v3_computed[side] = true;
}

void NnueModel::apply_v3_delta_side(const NnueAccumulator& src, NnueAccumulator& dst, int side,
                                    const int* added, int n_add, const int* removed, int n_sub) const {
    const int l1 = v3_->l1_half;
    const std::int16_t* ft_w = v3_->ft_weights.data();
    const std::int32_t* psqt_w = v3_->psqt_weights.data();
    const std::int16_t* s_ft = src.v3_ft[side].data();
    std::int16_t* d_ft = dst.v3_ft[side].data();
    const std::int32_t* s_psqt = src.v3_psqt[side].data();
    std::int32_t* d_psqt = dst.v3_psqt[side].data();

    if (n_add == 1 && n_sub == 1) {
        const std::int16_t* a0 = ft_w + static_cast<std::size_t>(added[0]) * l1;
        const std::int16_t* r0 = ft_w + static_cast<std::size_t>(removed[0]) * l1;
        const std::int32_t* pa0 = psqt_w + static_cast<std::size_t>(added[0]) * kNnueV3Buckets;
        const std::int32_t* pr0 = psqt_w + static_cast<std::size_t>(removed[0]) * kNnueV3Buckets;
#if defined(__AVX2__)
        for (int j = 0; j < l1; j += 64) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ft + j));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ft + j + 16));
            __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ft + j + 32));
            __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ft + j + 48));
            v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + j)));
            v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + j + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + j + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + j + 48)));
            v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + j)));
            v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + j + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + j + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + j + 48)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_ft + j), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_ft + j + 16), v1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_ft + j + 32), v2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_ft + j + 48), v3);
        }
        __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_psqt));
        p = _mm256_add_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa0)));
        p = _mm256_sub_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr0)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_psqt), p);
#else
        for (int j = 0; j < l1; ++j)
            d_ft[j] = static_cast<std::int16_t>(int(s_ft[j]) + int(a0[j]) - int(r0[j]));
        for (int b = 0; b < kNnueV3Buckets; ++b) d_psqt[b] = s_psqt[b] + pa0[b] - pr0[b];
#endif
    } else if (n_add == 2 && n_sub == 2) {
        const std::int16_t* a0 = ft_w + static_cast<std::size_t>(added[0]) * l1;
        const std::int16_t* a1 = ft_w + static_cast<std::size_t>(added[1]) * l1;
        const std::int16_t* r0 = ft_w + static_cast<std::size_t>(removed[0]) * l1;
        const std::int16_t* r1 = ft_w + static_cast<std::size_t>(removed[1]) * l1;
        const std::int32_t* pa0 = psqt_w + static_cast<std::size_t>(added[0]) * kNnueV3Buckets;
        const std::int32_t* pa1 = psqt_w + static_cast<std::size_t>(added[1]) * kNnueV3Buckets;
        const std::int32_t* pr0 = psqt_w + static_cast<std::size_t>(removed[0]) * kNnueV3Buckets;
        const std::int32_t* pr1 = psqt_w + static_cast<std::size_t>(removed[1]) * kNnueV3Buckets;
#if defined(__AVX2__)
        for (int j = 0; j < l1; j += 64) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ft + j));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ft + j + 16));
            __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ft + j + 32));
            __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_ft + j + 48));
            v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + j)));
            v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + j + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + j + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + j + 48)));
            v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + j)));
            v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + j + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + j + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + j + 48)));
            v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + j)));
            v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + j + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + j + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + j + 48)));
            v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + j)));
            v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + j + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + j + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + j + 48)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_ft + j), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_ft + j + 16), v1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_ft + j + 32), v2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_ft + j + 48), v3);
        }
        __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s_psqt));
        p = _mm256_add_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa0)));
        p = _mm256_add_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa1)));
        p = _mm256_sub_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr0)));
        p = _mm256_sub_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d_psqt), p);
#else
        for (int j = 0; j < l1; ++j)
            d_ft[j] = static_cast<std::int16_t>(int(s_ft[j]) + int(a0[j]) + int(a1[j]) - int(r0[j]) - int(r1[j]));
        for (int b = 0; b < kNnueV3Buckets; ++b)
            d_psqt[b] = s_psqt[b] + pa0[b] + pa1[b] - pr0[b] - pr1[b];
#endif
    } else {
        if (d_ft != s_ft) {
            std::copy_n(s_ft, l1, d_ft);
            std::copy_n(s_psqt, kNnueV3Buckets, d_psqt);
        }
        if (n_add > 0 || n_sub > 0) {
            apply_v3_batch_inplace(d_ft, d_psqt, l1, ft_w, psqt_w, added, n_add, removed, n_sub);
        }
    }
}

void NnueModel::collect_v3_dirty_delta(const NnueAccumulator& acc, Color perspective,
                                       int* added, int& n_add, int* removed, int& n_sub) const {
    n_add = 0;
    n_sub = 0;
    const int side = static_cast<int>(perspective);
    const int king = acc.king_square[side];
    const Move& move = acc.v3_dirty_move;
    const Color mover = static_cast<Color>(acc.v3_dirty_mover);
    const int landed = acc.v3_dirty_landed;
    const int captured = acc.v3_dirty_captured;
    const int hand_after = acc.v3_dirty_hand_after;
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
    if (v3_) {
        refresh_side_v3(position, Color::Black, accumulator, finny);
        refresh_side_v3(position, Color::White, accumulator, finny);
        accumulator.v3_null_move = false;
        accumulator.position_key = position.position_key();
        return;
    }
    refresh_side(position, Color::Black, accumulator);
    refresh_side(position, Color::White, accumulator);
    accumulator.position_key = position.position_key();
}

void NnueModel::mark_dirty(const Position& child, const Move& move, int captured_piece,
                           NnueAccumulator& child_acc) const {
    child_acc.v3_computed = {false, false};
    child_acc.v3_null_move = false;
    child_acc.king_square = {child.find_king(Color::Black), child.find_king(Color::White)};
    child_acc.v3_dirty_move = move;
    child_acc.v3_dirty_captured = static_cast<std::int8_t>(captured_piece);
    child_acc.v3_dirty_landed = static_cast<std::int8_t>(child.piece_at(move.to));
    const Color mover = opposite(child.side_to_move());
    child_acc.v3_dirty_mover = static_cast<std::int8_t>(mover);
    if (move.drop) {
        child_acc.v3_dirty_hand_after = static_cast<std::uint8_t>(child.hand_count(mover, move.piece));
    } else if (captured_piece != 0) {
        child_acc.v3_dirty_hand_after =
            static_cast<std::uint8_t>(child.hand_count(mover, unpromote(piece_type(captured_piece))));
    } else {
        child_acc.v3_dirty_hand_after = 0;
    }
    child_acc.position_key = child.position_key();
}

void NnueModel::mark_null(const NnueAccumulator& parent_acc, NnueAccumulator& child_acc) const {
    child_acc.v3_computed = {false, false};
    child_acc.v3_null_move = true;
    child_acc.king_square = parent_acc.king_square;
    child_acc.position_key = parent_acc.position_key;
}

void NnueModel::ensure_v3(const Position& position, NnueAccumulator* stack, int ply,
                          NnueFinnyCache* finny) const {
    if (!v3_) return;
    const int l1 = v3_->l1_half;
    for (int side = 0; side < 2; ++side) {
        if (stack[ply].v3_computed[side]) continue;
        const Color perspective = static_cast<Color>(side);
        int p = ply;
        bool need_refresh = false;
        while (p > 0 && !stack[p].v3_computed[side]) {
            if (stack[p].king_square[side] != stack[p - 1].king_square[side]) {
                need_refresh = true;
                break;
            }
            --p;
        }
        if (need_refresh || !stack[p].v3_computed[side]) {
            refresh_side_v3(position, perspective, stack[ply], finny);
            continue;
        }
        for (int k = p + 1; k <= ply; ++k) {
            if (stack[k].v3_null_move) {
                std::copy_n(stack[k - 1].v3_ft[side].data(), l1, stack[k].v3_ft[side].data());
                std::copy_n(stack[k - 1].v3_psqt[side].data(), kNnueV3Buckets, stack[k].v3_psqt[side].data());
            } else {
                int added[4];
                int removed[4];
                int n_add = 0;
                int n_sub = 0;
                collect_v3_dirty_delta(stack[k], perspective, added, n_add, removed, n_sub);
                apply_v3_delta_side(stack[k - 1], stack[k], side, added, n_add, removed, n_sub);
            }
            stack[k].v3_computed[side] = true;
        }
    }
}

void NnueModel::update(const Position& before, const Move& move, const Position& after,
                       const NnueAccumulator& parent, NnueAccumulator& child,
                       NnueFinnyCache* finny) const {
    update(after, move, move.drop ? 0 : before.piece_at(move.to), parent, child, finny);
}

void NnueModel::update(const Position& after, const Move& move, int captured_piece,
                       const NnueAccumulator& parent, NnueAccumulator& child,
                       NnueFinnyCache* finny) const {
    if (v3_) {
        const std::array<int, 2> parent_kings = parent.king_square;
        mark_dirty(after, move, captured_piece, child);
        for (const Color perspective : {Color::Black, Color::White}) {
            const int side = static_cast<int>(perspective);
            if (parent_kings[side] != child.king_square[side]) {
                refresh_side_v3(after, perspective, child, finny);
                continue;
            }
            int added[4];
            int removed[4];
            int n_add = 0;
            int n_sub = 0;
            collect_v3_dirty_delta(child, perspective, added, n_add, removed, n_sub);
            apply_v3_delta_side(parent, child, side, added, n_add, removed, n_sub);
            child.v3_computed[side] = true;
        }
        return;
    }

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
    if (v3_) {
        const int l1 = v3_->l1_half;
        for (int side = 0; side < 2; ++side) {
            std::copy_n(parent.v3_ft[side].data(), l1, child.v3_ft[side].data());
            std::copy_n(parent.v3_psqt[side].data(), kNnueV3Buckets, child.v3_psqt[side].data());
        }
        child.king_square = parent.king_square;
        child.v3_computed = parent.v3_computed;
        child.v3_null_move = false;
        child.position_key = parent.position_key;
        return;
    }
    for (int side = 0; side < 2; ++side)
        std::copy_n(parent.values[side].begin(), hidden_size(), child.values[side].begin());
    child.king_square = parent.king_square;
    child.position_key = parent.position_key;
}

int NnueModel::evaluate_v3_scalar(const Position& position, const NnueAccumulator& accumulator,
                                  int* out_rg_beta, bool flip_stm) const {
    const int l1 = v3_->l1_half;
    const int l2 = v3_->l2;
    const bool use_screlu = (v3_->activation == NnueV3Activation::SCReLU);
    const int fc1_in = use_screlu ? (l1 * 2) : l1;
    const int stm = static_cast<int>(position.side_to_move()) ^ (flip_stm ? 1 : 0);
    const int nstm = 1 - stm;
    const int bucket = v3_model_bucket(position);
    const auto& bk = v3_->buckets[bucket];

    std::array<std::uint8_t, kNnueV3MaxL1 * 2> l1_out{};
    if (use_screlu) {
        for (int p = 0; p < 2; ++p) {
            const std::int16_t* acc = accumulator.v3_ft[p == 0 ? stm : nstm].data();
            std::uint8_t* dst = l1_out.data() + p * l1;
            for (int i = 0; i < l1; ++i) {
                const int a = std::clamp(int(acc[i]), 0, 127);
                dst[i] = static_cast<std::uint8_t>((a * a) >> 7);
            }
        }
    } else {
        const int half = l1 / 2;
        for (int p = 0; p < 2; ++p) {
            const std::int16_t* acc = accumulator.v3_ft[p == 0 ? stm : nstm].data();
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
        for (int i = 0; i < fc1_in; ++i) sum += static_cast<std::int32_t>(l1_out[i]) * static_cast<std::int32_t>(w[i]);
        fc1_out[o] = static_cast<std::uint8_t>(sum <= 0 ? 0 : std::min(sum >> 6, 127));
    }

    std::array<std::uint8_t, kNnueV3L3> fc2_out{};
    for (int o = 0; o < kNnueV3L3; ++o) {
        std::int32_t sum = bk.fc2_bias[o];
        const std::int8_t* w = bk.fc2_weights.data() + static_cast<std::size_t>(o) * l2;
        for (int i = 0; i < l2; ++i) sum += static_cast<std::int32_t>(fc1_out[i]) * static_cast<std::int32_t>(w[i]);
        fc2_out[o] = static_cast<std::uint8_t>(sum <= 0 ? 0 : std::min(sum >> 6, 127));
    }

    std::int32_t nn_sum = bk.fc3_bias;
    for (int i = 0; i < kNnueV3L3; ++i) {
        nn_sum += static_cast<std::int32_t>(fc2_out[i]) * static_cast<std::int32_t>(bk.fc3_weights[i]);
    }
    if (out_rg_beta != nullptr) {
        if (v3_->has_rg_head) {
            std::int32_t rg_sum = bk.rg_bias;
            for (int i = 0; i < kNnueV3L3; ++i) {
                rg_sum += static_cast<std::int32_t>(fc2_out[i]) * static_cast<std::int32_t>(bk.rg_weights[i]);
            }
            *out_rg_beta = rg_sum / kNnueV3Fc3Divisor;
        } else {
            *out_rg_beta = 0;
        }
    }
    const int nn_cp = nn_sum / kNnueV3Fc3Divisor;
    const int psqt_cp = (accumulator.v3_psqt[stm][bucket] - accumulator.v3_psqt[nstm][bucket]) / kNnueV3PsqtScale;
    return psqt_cp + nn_cp + v3_->tempo;
}

int NnueModel::evaluate_v3_impl(const Position& position, const NnueAccumulator& accumulator,
                                int* out_rg_beta, bool flip_stm) const {
#if defined(__AVX2__)
    const int l1 = v3_->l1_half;
    const int l2 = v3_->l2;
    const bool use_screlu = (v3_->activation == NnueV3Activation::SCReLU);
    const int stm = static_cast<int>(position.side_to_move()) ^ (flip_stm ? 1 : 0);
    const int nstm = 1 - stm;
    const int bucket = v3_model_bucket(position);
        const auto& bk = v3_->buckets[bucket];

        alignas(32) std::uint32_t l1_u32[(kNnueV3MaxL1 * 2) / 4];
        std::uint8_t* l1_out = reinterpret_cast<std::uint8_t*>(l1_u32);
        alignas(32) std::uint16_t nnz_idx[(kNnueV3MaxL1 * 2) / 4 + 8];
        int nnz_count = 0;
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vmax16 = _mm256_set1_epi16(127);
        if (use_screlu) {
            for (int p = 0; p < 2; ++p) {
                const std::int16_t* acc = accumulator.v3_ft[p == 0 ? stm : nstm].data();
                const int base_off = p * l1;
                std::uint8_t* dst = l1_out + base_off;
                for (int i = 0; i < l1; i += 32) {
                    __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i)), zero), vmax16);
                    __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(v0, v0), 7);
                    __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16)), zero), vmax16);
                    __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(v1, v1), 7);
                    __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);
                    const __m256i eq0 = _mm256_cmpeq_epi32(packed, zero);
                    const unsigned mask = static_cast<unsigned>(~_mm256_movemask_ps(_mm256_castsi256_ps(eq0))) & 0xFFU;
                    const __m128i offs = _mm_load_si128(reinterpret_cast<const __m128i*>(kNnzTable.entries[mask]));
                    const __m128i base_v = _mm_set1_epi16(static_cast<std::int16_t>((base_off + i) >> 2));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz_idx + nnz_count), _mm_add_epi16(base_v, offs));
                    nnz_count += static_cast<int>(_mm_popcnt_u32(mask));
                }
            }
        } else {
            const int half = l1 / 2;
            for (int p = 0; p < 2; ++p) {
                const std::int16_t* acc = accumulator.v3_ft[p == 0 ? stm : nstm].data();
                const int base_off = p * half;
                std::uint8_t* dst = l1_out + base_off;
                for (int i = 0; i < half; i += 32) {
                    __m256i a0 = _mm256_min_epi16(_mm256_max_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i)), zero), vmax16);
                    __m256i b0 = _mm256_min_epi16(_mm256_max_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + half)), zero), vmax16);
                    __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 7);

                    __m256i a1 = _mm256_min_epi16(_mm256_max_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16)), zero), vmax16);
                    __m256i b1 = _mm256_min_epi16(_mm256_max_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + half + 16)), zero), vmax16);
                    __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, b1), 7);

                    __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);
                    const __m256i eq0 = _mm256_cmpeq_epi32(packed, zero);
                    const unsigned mask = static_cast<unsigned>(~_mm256_movemask_ps(_mm256_castsi256_ps(eq0))) & 0xFFU;
                    const __m128i offs = _mm_load_si128(reinterpret_cast<const __m128i*>(kNnzTable.entries[mask]));
                    const __m128i base_v = _mm_set1_epi16(static_cast<std::int16_t>((base_off + i) >> 2));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz_idx + nnz_count), _mm_add_epi16(base_v, offs));
                    nnz_count += static_cast<int>(_mm_popcnt_u32(mask));
                }
            }
        }

        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i vmax32 = _mm256_set1_epi32(127);

        alignas(32) std::uint32_t fc1_u32[kNnueV3MaxL2 / 4];
        unsigned fc1_mask = 0;
        const std::int8_t* fc1_p = v3_fc1_ptr_[bucket];
        if (l2 == 32) {
            __m256i acc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data()));
            __m256i acc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 8));
            __m256i acc2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 16));
            __m256i acc3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 24));
            int i = 0;
            for (; i + 1 < nnz_count; i += 2) {
                const int k0 = nnz_idx[i];
                const int k1 = nnz_idx[i + 1];
                const __m256i in0 = _mm256_set1_epi32(static_cast<int>(l1_u32[k0]));
                const __m256i in1 = _mm256_set1_epi32(static_cast<int>(l1_u32[k1]));
                const std::int8_t* w0 = fc1_p + static_cast<std::size_t>(k0) * 128;
                const std::int8_t* w1 = fc1_p + static_cast<std::size_t>(k1) * 128;
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0))), ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 32))), ones16));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 64))), ones16));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 96))), ones16));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1))), ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 32))), ones16));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 64))), ones16));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 96))), ones16));
            }
            if (i < nnz_count) {
                const int k = nnz_idx[i];
                const __m256i in = _mm256_set1_epi32(static_cast<int>(l1_u32[k]));
                const std::int8_t* w = fc1_p + static_cast<std::size_t>(k) * 128;
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w))), ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32))), ones16));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64))), ones16));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96))), ones16));
            }
            acc0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc0, 6), zero), vmax32);
            acc1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc1, 6), zero), vmax32);
            acc2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc2, 6), zero), vmax32);
            acc3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc3, 6), zero), vmax32);
            const __m256i f1_01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc0, acc1), 0xD8);
            const __m256i f1_23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc2, acc3), 0xD8);
            const __m256i fc1_vec = _mm256_permute4x64_epi64(_mm256_packus_epi16(f1_01, f1_23), 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(fc1_u32), fc1_vec);
            fc1_mask = static_cast<unsigned>(
                ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(fc1_vec, zero)))) & 0xFFU;
        } else {
            __m256i acc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data()));
            __m256i acc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 8));
            __m256i acc2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 16));
            __m256i acc3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 24));
            __m256i acc4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 32));
            __m256i acc5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 40));
            __m256i acc6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 48));
            __m256i acc7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc1_bias.data() + 56));
            for (int i = 0; i < nnz_count; ++i) {
                const int k = nnz_idx[i];
                const __m256i in = _mm256_set1_epi32(static_cast<int>(l1_u32[k]));
                const std::int8_t* w = fc1_p + static_cast<std::size_t>(k) * 256;
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w))), ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32))), ones16));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64))), ones16));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96))), ones16));
                acc4 = _mm256_add_epi32(acc4, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 128))), ones16));
                acc5 = _mm256_add_epi32(acc5, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 160))), ones16));
                acc6 = _mm256_add_epi32(acc6, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 192))), ones16));
                acc7 = _mm256_add_epi32(acc7, _mm256_madd_epi16(_mm256_maddubs_epi16(
                    in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 224))), ones16));
            }
            acc0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc0, 6), zero), vmax32);
            acc1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc1, 6), zero), vmax32);
            acc2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc2, 6), zero), vmax32);
            acc3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc3, 6), zero), vmax32);
            acc4 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc4, 6), zero), vmax32);
            acc5 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc5, 6), zero), vmax32);
            acc6 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc6, 6), zero), vmax32);
            acc7 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc7, 6), zero), vmax32);
            const __m256i f1_01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc0, acc1), 0xD8);
            const __m256i f1_23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc2, acc3), 0xD8);
            const __m256i f1_45 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc4, acc5), 0xD8);
            const __m256i f1_67 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc6, acc7), 0xD8);
            const __m256i fc1_lo = _mm256_permute4x64_epi64(_mm256_packus_epi16(f1_01, f1_23), 0xD8);
            const __m256i fc1_hi = _mm256_permute4x64_epi64(_mm256_packus_epi16(f1_45, f1_67), 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(fc1_u32), fc1_lo);
            _mm256_store_si256(reinterpret_cast<__m256i*>(fc1_u32 + 8), fc1_hi);
            const unsigned m0 = static_cast<unsigned>(
                ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(fc1_lo, zero)))) & 0xFFU;
            const unsigned m1 = static_cast<unsigned>(
                ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(fc1_hi, zero)))) & 0xFFU;
            fc1_mask = m0 | (m1 << 8);
        }

        // Sparse-NNZ AVX2 FC2 (l2 -> 32) keeping all 32 outputs in 4 YMM registers.
        __m256i acc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc2_bias.data()));
        __m256i acc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc2_bias.data() + 8));
        __m256i acc2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc2_bias.data() + 16));
        __m256i acc3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc2_bias.data() + 24));
        const std::int8_t* fc2_p = v3_fc2_ptr_[bucket];
        while (fc1_mask) {
            const int k = static_cast<int>(_tzcnt_u32(fc1_mask));
            fc1_mask &= fc1_mask - 1;
            const __m256i in = _mm256_set1_epi32(static_cast<int>(fc1_u32[k]));
            const std::int8_t* w = fc2_p + static_cast<std::size_t>(k) * 128;
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(
                in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w))), ones16));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(
                in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32))), ones16));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(
                in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64))), ones16));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(
                in, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96))), ones16));
        }
        acc0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc0, 6), zero), vmax32);
        acc1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc1, 6), zero), vmax32);
        acc2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc2, 6), zero), vmax32);
        acc3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc3, 6), zero), vmax32);
        const __m256i x0 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc0, acc1), 0xD8);
        const __m256i x1 = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc2, acc3), 0xD8);
        const __m256i fw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc3_weights.data()));
        const __m256i fw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.fc3_weights.data() + 16));
        __m256i sum32 = _mm256_add_epi32(_mm256_madd_epi16(x0, fw0), _mm256_madd_epi16(x1, fw1));
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xB1));
        const std::int32_t nn_sum = bk.fc3_bias + _mm_cvtsi128_si32(s128);
        if (out_rg_beta != nullptr && v3_->has_rg_head) {
            const __m256i rw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.rg_weights.data()));
            const __m256i rw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bk.rg_weights.data() + 16));
            __m256i rsum32 = _mm256_add_epi32(_mm256_madd_epi16(x0, rw0), _mm256_madd_epi16(x1, rw1));
            __m128i r128 = _mm_add_epi32(_mm256_castsi256_si128(rsum32), _mm256_extracti128_si256(rsum32, 1));
            r128 = _mm_add_epi32(r128, _mm_shuffle_epi32(r128, 0x4E));
            r128 = _mm_add_epi32(r128, _mm_shuffle_epi32(r128, 0xB1));
            *out_rg_beta = (bk.rg_bias + _mm_cvtsi128_si32(r128)) / kNnueV3Fc3Divisor;
        }
        const int nn_cp = nn_sum / kNnueV3Fc3Divisor;
        const int psqt_cp = (accumulator.v3_psqt[stm][bucket] - accumulator.v3_psqt[nstm][bucket]) / kNnueV3PsqtScale;
        return psqt_cp + nn_cp + v3_->tempo;
#else
        return evaluate_v3_scalar(position, accumulator, out_rg_beta, flip_stm);
#endif
}

int NnueModel::evaluate(const Position& position, const NnueAccumulator& accumulator, int* out_rg_beta) const {
    if (out_rg_beta != nullptr) *out_rg_beta = 0;
    if (v3_) {
        return evaluate_v3_impl(position, accumulator, out_rg_beta, false);
    }

    std::int64_t score = 0;
    for (int j = 0; j < hidden_size(); ++j) {
        const int black = std::clamp(accumulator.values[0][j], 0, kNnueActivationMax);
        const int white = std::clamp(accumulator.values[1][j], 0, kNnueActivationMax);
        score += static_cast<std::int64_t>(black - white) * parameters_.output_weights[j];
    }
    const int black_score = static_cast<int>(score / kNnueOutputScale);
    return (position.side_to_move() == Color::Black ? black_score : -black_score) + parameters_.tempo;
}

int NnueModel::evaluate_flipped(const Position& position, const NnueAccumulator& accumulator) const {
    if (v3_) {
        return evaluate_v3_impl(position, accumulator, nullptr, true);
    }
    std::int64_t score = 0;
    for (int j = 0; j < hidden_size(); ++j) {
        const int black = std::clamp(accumulator.values[0][j], 0, kNnueActivationMax);
        const int white = std::clamp(accumulator.values[1][j], 0, kNnueActivationMax);
        score += static_cast<std::int64_t>(black - white) * parameters_.output_weights[j];
    }
    const int black_score = static_cast<int>(score / kNnueOutputScale);
    return (position.side_to_move() == Color::Black ? -black_score : black_score) + parameters_.tempo;
}
void NnueStack::reset(std::shared_ptr<const NnueModel> model) {
    model_ = std::move(model);
    if (!model_) return;
    if (stack_.empty()) stack_.resize(kMaxDepth + 1);
    if (model_->is_v3() && !finny_) finny_ = std::make_unique<NnueFinnyCache>();
}

void NnueStack::refresh(const Position& position, int ply) {
    model_->refresh(position, stack_[ply], finny_.get());
}

void NnueStack::enter_root_child(const Position& root, const Position& child, const Move& move, int captured) {
    if (!model_->is_v3()) {
        model_->refresh(child, stack_[1]);
        return;
    }
    NnueAccumulator& root_acc = stack_[0];
    if (!root_acc.v3_computed[0] || !root_acc.v3_computed[1] || root_acc.position_key != root.position_key()) {
        model_->refresh(root, root_acc, finny_.get());
    }
    model_->mark_dirty(child, move, captured, stack_[1]);
}

void NnueStack::push_move(const Position& child, const Move& move, int captured, int ply) {
    if (model_->is_v3()) {
        model_->mark_dirty(child, move, captured, stack_[ply + 1]);
    } else {
        model_->update(child, move, captured, stack_[ply], stack_[ply + 1]);
    }
}

void NnueStack::push_null(int ply) {
    if (model_->is_v3()) {
        model_->mark_null(stack_[ply], stack_[ply + 1]);
    } else {
        model_->copy_accumulator(stack_[ply], stack_[ply + 1]);
    }
}

int NnueStack::evaluate(const Position& position, int ply, int* out_rg_beta) {
    if (model_->is_v3()) model_->ensure_v3(position, stack_.data(), ply, finny_.get());
    return model_->evaluate(position, stack_[ply], out_rg_beta);
}

int NnueStack::evaluate_flipped(const Position& position, int ply) {
    if (model_->is_v3()) model_->ensure_v3(position, stack_.data(), ply, finny_.get());
    return model_->evaluate_flipped(position, stack_[ply]);
}

}  // namespace shogi

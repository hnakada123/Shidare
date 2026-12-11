#pragma once

// 63+18 筋優先（1 筋先頭: file = 8 - col）ビットボード。
// lo (bits 0..62): 1..7 筋（col 8..2）× 9 段（63 bit、bit 63 は常に 0）
// hi (bits 0..17): 8..9 筋（col 1..0）× 9 段（18 bit、bits 18..63 は常に 0）
// 外部升番号は従来の row*9 + col (0..80) を維持し、ビット位置 (8-col)*9 + row と O(1) で対応付ける。

#include <array>
#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace shogi {

namespace bitboard_detail {

inline int popcount(std::uint64_t bits) {
#if defined(_MSC_VER) && (defined(__AVX2__) || defined(__POPCNT__))
    return static_cast<int>(__popcnt64(bits));
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__POPCNT__) || defined(__AVX__) || defined(__SSE4_2__) || defined(__aarch64__))
    return __builtin_popcountll(bits);
#else
    bits -= (bits >> 1) & 0x5555555555555555ULL;
    bits = (bits & 0x3333333333333333ULL) + ((bits >> 2) & 0x3333333333333333ULL);
    bits = (bits + (bits >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
    return static_cast<int>((bits * 0x0101010101010101ULL) >> 56);
#endif
}

inline int trailing_zeros(std::uint64_t bits) {
#if defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanForward64(&index, bits);
    return static_cast<int>(index);
#else
    return __builtin_ctzll(bits);
#endif
}

inline int highest_bit(std::uint64_t bits) {
#if defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanReverse64(&index, bits);
    return static_cast<int>(index);
#else
    return 63 - __builtin_clzll(bits);
#endif
}

// 升番号 (row*9 + col) <-> 1 筋先頭の筋優先ビット位置 ((8-col)*9 + row) の constexpr 変換表。
inline constexpr std::array<std::uint8_t, 81> kSqToBit = [] {
    std::array<std::uint8_t, 81> t{};
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            t[static_cast<std::size_t>(r * 9 + c)] = static_cast<std::uint8_t>((8 - c) * 9 + r);
        }
    }
    return t;
}();

inline constexpr std::array<std::uint8_t, 81> kBitToSq = [] {
    std::array<std::uint8_t, 81> t{};
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            t[static_cast<std::size_t>((8 - c) * 9 + r)] = static_cast<std::uint8_t>(r * 9 + c);
        }
    }
    return t;
}();

// 9 bit レーン並列二歩判定用定数（lo: 7 筋、hi: 2 筋）
inline constexpr std::uint64_t kLow8PerFileLo =
    0xFFULL | (0xFFULL << 9) | (0xFFULL << 18) | (0xFFULL << 27) |
    (0xFFULL << 36) | (0xFFULL << 45) | (0xFFULL << 54);
inline constexpr std::uint64_t kBit8PerFileLo =
    (1ULL << 8) | (1ULL << 17) | (1ULL << 26) | (1ULL << 35) |
    (1ULL << 44) | (1ULL << 53) | (1ULL << 62);
inline constexpr std::uint64_t kLow8PerFileHi = 0xFFULL | (0xFFULL << 9);
inline constexpr std::uint64_t kBit8PerFileHi = (1ULL << 8) | (1ULL << 17);

}  // namespace bitboard_detail

struct Bitboard {
    static constexpr std::uint64_t kLoMask = (1ULL << 63) - 1;
    static constexpr std::uint64_t kHiMask = (1ULL << 18) - 1;

    std::uint64_t lo = 0;
    std::uint64_t hi = 0;

    constexpr Bitboard() = default;
    constexpr Bitboard(std::uint64_t lo_bits, std::uint64_t hi_bits)
        : lo(lo_bits & kLoMask), hi(hi_bits & kHiMask) {}

    // 既にマスク済みの上位ビット不変条件を満たす生ビットから直接構築する内部高速パス。
    static constexpr Bitboard from_raw(std::uint64_t lo_bits, std::uint64_t hi_bits) {
        Bitboard b;
        b.lo = lo_bits;
        b.hi = hi_bits;
        return b;
    }

    static constexpr Bitboard all() { return from_raw(kLoMask, kHiMask); }

    constexpr bool any() const { return (lo | hi) != 0; }
    constexpr bool none() const { return (lo | hi) == 0; }
    constexpr explicit operator bool() const { return any(); }

    int count() const {
        return bitboard_detail::popcount(lo) + bitboard_detail::popcount(hi);
    }

    constexpr bool test(int square) const {
        const int bit = bitboard_detail::kSqToBit[static_cast<std::size_t>(square)];
        return bit < 63 ? (((lo >> bit) & 1ULL) != 0) : (((hi >> (bit - 63)) & 1ULL) != 0);
    }

    constexpr void set(int square) {
        const int bit = bitboard_detail::kSqToBit[static_cast<std::size_t>(square)];
        if (bit < 63) lo |= 1ULL << bit;
        else hi |= 1ULL << (bit - 63);
    }

    constexpr void reset(int square) {
        const int bit = bitboard_detail::kSqToBit[static_cast<std::size_t>(square)];
        if (bit < 63) lo &= ~(1ULL << bit);
        else hi &= ~(1ULL << (bit - 63));
    }

    // 最下位ビットの升番号（row*9 + col、空でないこと）
    int lsb() const {
        const int bit = lo != 0 ? bitboard_detail::trailing_zeros(lo)
                                : 63 + bitboard_detail::trailing_zeros(hi);
        return bitboard_detail::kBitToSq[static_cast<std::size_t>(bit)];
    }

    // 最上位ビットの升番号（row*9 + col、空でないこと）
    int msb() const {
        const int bit = hi != 0 ? 63 + bitboard_detail::highest_bit(hi)
                                : bitboard_detail::highest_bit(lo);
        return bitboard_detail::kBitToSq[static_cast<std::size_t>(bit)];
    }

    // 2 つ以上のビットが立っているか
    constexpr bool more_than_one() const {
        return (lo & (lo - 1)) != 0 || (hi & (hi - 1)) != 0 || (lo != 0 && hi != 0);
    }

    int pop_lsb() {
        if (lo != 0) {
            const int bit = bitboard_detail::trailing_zeros(lo);
            lo &= lo - 1;
            return bitboard_detail::kBitToSq[static_cast<std::size_t>(bit)];
        }
        const int bit = bitboard_detail::trailing_zeros(hi);
        hi &= hi - 1;
        return bitboard_detail::kBitToSq[static_cast<std::size_t>(63 + bit)];
    }

    // 1 つ以上ビットが立っている筋（col 0..8）の全 9 段を埋めたマスクを O(1) 並列演算で返す（二歩判定用）。
    constexpr Bitboard fill_occupied_files() const {
        const std::uint64_t b8_lo =
            (((lo & bitboard_detail::kLow8PerFileLo) + bitboard_detail::kLow8PerFileLo) | lo) &
            bitboard_detail::kBit8PerFileLo;
        const std::uint64_t b8_hi =
            (((hi & bitboard_detail::kLow8PerFileHi) + bitboard_detail::kLow8PerFileHi) | hi) &
            bitboard_detail::kBit8PerFileHi;
        return from_raw(b8_lo | (b8_lo - (b8_lo >> 8)), b8_hi | (b8_hi - (b8_hi >> 8)));
    }

    constexpr Bitboard& operator|=(const Bitboard& other) {
        lo |= other.lo;
        hi |= other.hi;
        return *this;
    }

    constexpr Bitboard& operator&=(const Bitboard& other) {
        lo &= other.lo;
        hi &= other.hi;
        return *this;
    }

    constexpr Bitboard& operator^=(const Bitboard& other) {
        lo ^= other.lo;
        hi ^= other.hi;
        return *this;
    }
};

inline constexpr std::array<Bitboard, 81> kSquareBitboards = [] {
    std::array<Bitboard, 81> t{};
    for (int sq = 0; sq < 81; ++sq) {
        t[static_cast<std::size_t>(sq)].set(sq);
    }
    return t;
}();

constexpr const Bitboard& square_bb(int square) {
    return kSquareBitboards[static_cast<std::size_t>(square)];
}

constexpr Bitboard operator|(Bitboard lhs, const Bitboard& rhs) {
    lhs |= rhs;
    return lhs;
}

constexpr Bitboard operator&(Bitboard lhs, const Bitboard& rhs) {
    lhs &= rhs;
    return lhs;
}

constexpr Bitboard operator^(Bitboard lhs, const Bitboard& rhs) {
    lhs ^= rhs;
    return lhs;
}

constexpr Bitboard operator~(const Bitboard& value) {
    return Bitboard::from_raw((~value.lo) & Bitboard::kLoMask, (~value.hi) & Bitboard::kHiMask);
}

constexpr bool operator==(const Bitboard& lhs, const Bitboard& rhs) {
    return lhs.lo == rhs.lo && lhs.hi == rhs.hi;
}

constexpr bool operator!=(const Bitboard& lhs, const Bitboard& rhs) {
    return !(lhs == rhs);
}

}  // namespace shogi

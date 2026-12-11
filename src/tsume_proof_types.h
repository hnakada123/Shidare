#pragma once

// 証明数探索（df-pn）のドメイン値型・定数（コンテナ実装を含まない軽量ヘッダ）。
// tsume_dominance.h やテーブル定義から共通して参照する。

#include <array>
#include <cstddef>
#include <cstdint>

namespace shogi::tsume_proof {

inline constexpr std::uint32_t kInfinite = 1000000000U;  // 証明数・反証数の無限大
// 1525 手詰（ミクロコスモス）級の超長編や Phase 1 の非最短迂回にも余裕を持たせた最大探索深さ
inline constexpr int kMaxDepth = 4096;
inline constexpr int kUnlimited = 1 << 20;  // 手数を限らないときの残りの手数
inline constexpr int kNoDepth = 1 << 30;
inline constexpr int kMaxDependencies = 4;
inline constexpr std::uint16_t kNoLength = 0xFFFF;       // 詰みを証明していない
inline constexpr std::uint16_t kAssumedLength = 0xFFFE;  // 深さの上限で詰みと仮定した（手数は分からない）
inline constexpr std::uint16_t kRefutedAlways = 0xFFFF;  // 何手かけても詰まない
inline constexpr std::size_t kInitialSlots = std::size_t{1} << 16;
inline constexpr std::size_t kMinSlots = 64;
inline constexpr std::size_t kMinShardSlots = 16;
inline constexpr std::size_t kMaxProofSlots = std::size_t{1} << 20;
inline constexpr std::size_t kMaxProofs = std::size_t{1} << 20;
inline constexpr std::size_t kInitialEstimateBuckets = std::size_t{1} << 14;
inline constexpr std::size_t kMaxEstimateBuckets = std::size_t{1} << 18;
inline constexpr std::size_t kInitialPathDisproofSlots = std::size_t{1} << 12;
inline constexpr std::size_t kMaxPathDisproofSlots = std::size_t{1} << 19;
// 仮定詰み表（深さ 4096 超過時のみオンデマンド確保）の最大上限
inline constexpr std::size_t kMaxVerdictSlotsCap = std::size_t{1} << 16;

// 証明数・反証数の飽和演算（infinite 以上を infinite へ丸める）
inline constexpr std::uint32_t saturated(std::uint64_t value,
                                         std::uint32_t infinite = kInfinite) noexcept {
    return value >= infinite ? infinite : static_cast<std::uint32_t>(value);
}

// 証明数（詰みを示すのに要る局面の数の見積もり。0 は詰み）と反証数（不詰を示すのに要る数。0 は不詰）
struct Numbers {
    std::uint32_t pn = 1;
    std::uint32_t dn = 1;
};

// 攻方の持駒（歩・香・桂・銀・金・角・飛の枚数）。詰みの証明に要る持駒（証明駒）・反証駒で共有する
struct Hand {
    static constexpr int kKinds = 7;
    std::uint64_t counts = 0;  // 駒の種類ごとに 1 バイト（歩が下位）

    constexpr int count(int kind) const noexcept {
        return static_cast<int>((counts >> (8 * kind)) & 0x7F);
    }
    constexpr void set(int kind, int value) noexcept {
        counts = (counts & ~(std::uint64_t{0xFF} << (8 * kind))) |
                 (static_cast<std::uint64_t>(value & 0x7F) << (8 * kind));
    }
    constexpr void add(int kind) noexcept { counts += std::uint64_t{1} << (8 * kind); }
    // 1 枚減らす（持っていなければそのまま）
    constexpr void remove(int kind) noexcept {
        if (count(kind) > 0) counts -= std::uint64_t{1} << (8 * kind);
    }
    // どの種類も other 以上持っている（SWAR 3 命令判定）
    constexpr bool covers(Hand other) const noexcept {
        // 種類ごとに最上位ビットを立ててから引くと、足りない種類のビットだけが落ちる（隣の種類から借りない）
        constexpr std::uint64_t guard = 0x0080808080808080ULL;
        return (((counts | guard) - other.counts) & guard) == guard;
    }
    // 種類ごとに、other の枚数に足りなければ増やす
    constexpr void raise(Hand other) noexcept {
        for (int kind = 0; kind < kKinds; ++kind) {
            const int other_count = other.count(kind);
            if (other_count > count(kind)) set(kind, other_count);
        }
    }

    constexpr bool operator==(const Hand& other) const noexcept { return counts == other.counts; }
    constexpr bool operator!=(const Hand& other) const noexcept { return counts != other.counts; }
};

// 詰みの結論を引くための局面の見方: 盤（と手番・攻方）の鍵と、攻方の持駒
struct Site {
    std::uint64_t board = 0;
    Hand hand;
};

// 詰みの結論。盤が同じ局面のうち、攻方の持駒が hand 以上のものは length 手以内に詰む
struct Proof {
    Hand hand;  // 証明に要る攻方の持駒（証明駒）
    std::uint16_t length = 0;
    std::uint32_t next = 0;  // 同じ盤の次の結論（entries_ の番号 + 1。0 は終わり）
};

// 不詰の結論（ホット部・16 バイト）。盤が同じ局面のうち、攻方の持駒が hand 以下のものは
// valid_up_to 手以内には詰まない
struct Refutation {
    Hand hand;                      // 反証駒（これ以下の持駒なら不詰）
    std::uint16_t valid_up_to = 0;  // kRefutedAlways: 何手でも詰まない。それ以外: valid_up_to 手以内不詰
    std::uint32_t next = 0;         // 同じ盤の次の結論（entries_ の番号 + 1。0 は終わり）
};

// 局面の結論のうち、局面ごとに覚えるもの（深さの上限の仮定詰み）
struct Verdict {
    bool assumed_mate = false;
    std::uint32_t work = 0;
};

// 不詰の結論が頼っている、手順の途中の局面（そこへ戻る手を、局面の繰り返しとして不詰に数えた）
struct Dependencies {
    std::array<std::uint64_t, kMaxDependencies> keys{};
    int count = 0;
    bool incomplete = false;    // 覚えきれない数の局面に頼っている（keys は一部だけ）
    int shallowest = kNoDepth;  // 頼っている局面のうち、いちばん浅い深さ

    bool none() const noexcept { return count == 0 && !incomplete; }
    void add(std::uint64_t key, int depth);
    void merge(const Dependencies& other);
};

// 不詰の結論が頼っているもの
struct Disproof {
    bool limited = false;       // 手数の上限に頼っている（残りの手数がそのとき以下の間だけ成り立つ）
    Dependencies dependencies;  // 手順の途中の局面に頼っている。空なら、どの手順から来ても成り立つ
};

// 手順の途中の局面に頼る不詰の覚え
struct PathDisproof {
    Dependencies dependencies;
    int valid_up_to = kUnlimited;  // 残りの手数がこれ以下なら成り立つ
};

}  // namespace shogi::tsume_proof

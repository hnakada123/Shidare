#pragma once

// 証明数探索（df-pn。tsume_dfpn.h）が使う表: 詰みの結論（証明駒つき）、局面ごとの不詰の結論、
// 見積もり（証明数・反証数）、今の手順の上の局面、手順に頼る不詰の覚え。

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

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
inline constexpr std::size_t kMaxProofSlots = std::size_t{1} << 20;  // 既定の詰み結論の盤鍵表上限（約17MB）
inline constexpr std::size_t kMaxProofs = std::size_t{1} << 20;      // 既定の詰み結論の本体上限（約24MB）
inline constexpr std::size_t kInitialEstimateBuckets = std::size_t{1} << 14;
inline constexpr std::size_t kMaxEstimateBuckets = std::size_t{1} << 18;  // 既定の見積もり表上限（約105万件・20MB）
inline constexpr std::size_t kInitialPathDisproofSlots = std::size_t{1} << 12;
inline constexpr std::size_t kMaxPathDisproofSlots = std::size_t{1} << 19;
inline constexpr std::size_t kMaxVerdictSlotsCap = std::size_t{1} << 20;  // 仮定詰み表の最大上限（約17MB）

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

// 攻方の持駒（歩・香・桂・銀・金・角・飛の枚数）。詰みの証明に要る持駒（証明駒）・反証駒・免疫フィルタで共有する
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

// 詰みの結論を引くための局面の見方: 盤（と手番）の鍵と、攻方の持駒
struct Site {
    std::uint64_t board = 0;
    Hand hand;
};

// 詰みの結論。盤が同じ局面のうち、攻方の持駒が hand 以上のものは length 手以内に詰む
struct Proof {
    Hand hand;  // 証明に要る攻方の持駒（証明駒）
    std::uint16_t length = 0;
    std::uint32_t next = 0;  // 同じ盤の次の結論（proofs_ の番号 + 1。0 は終わり）
};

// 不詰の結論（ホット部・16 バイト）。盤が同じ局面のうち、攻方の持駒が hand 以下のものは
// valid_up_to 手以内には詰まない
struct Refutation {
    Hand hand;                      // 反証駒（これ以下の持駒なら不詰）
    std::uint16_t valid_up_to = 0;  // kRefutedAlways: 何手でも詰まない。それ以外: valid_up_to 手以内不詰
    std::uint32_t next = 0;         // 同じ盤の次の結論（refutations_ の番号 + 1。0 は終わり）
};

// 不詰の結論のコールド部（登録・満杯退避時のみ参照し、find_refutation のキャッシュ効率を保つ）
struct RefutationMeta {
    std::uint64_t board = 0;  // 盤（と手番）の鍵（満杯時の退避再構築用）
    std::uint32_t work = 0;   // 結論を得るのに調べた局面の数（満杯時の退避判定用）
};

// 局面の結論のうち、局面ごとに覚えるもの（深さの上限の仮定詰み）
struct Verdict {
    // 深さの上限で詰みと仮定した局面に頼った詰み（手数は分からない。手数を限らない探索の間だけ使う）
    bool assumed_mate = false;
    // 結論を得るのに調べた局面の数（上限で止める）。表が一杯になったら、少ないもの（調べ直しやすい）から捨てる
    std::uint32_t work = 0;
};

// 不詰の結論が頼っている、手順の途中の局面（そこへ戻る手を、局面の繰り返しとして不詰に数えた）
struct Dependencies {
    std::array<std::uint64_t, kMaxDependencies> keys{};
    int count = 0;
    bool incomplete = false;    // 覚えきれない数の局面に頼っている（keys は一部だけ）
    int shallowest = kNoDepth;  // 頼っている局面のうち、いちばん浅い深さ

    bool none() const { return count == 0 && !incomplete; }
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

// 開番地法の表（Verdict と詰み/不詰の結論の先頭の番号に使う）。鍵 0 は空きを表すので、呼び出し側は 0 を渡さない。
// 無い鍵をすぐ弾けるように、鍵ごとの印（1 番地あたり 8 ビット）を別に持つ。
template <typename Value>
class HashTable {
public:
    void reset(std::size_t slot_count) {
        slots_.assign(slot_count, Slot{});
        marks_.assign(slot_count * kMarkBitsPerSlot / 64, 0);
        used_ = 0;
    }
    void clear() { reset(slots_.size()); }
    std::size_t size() const { return used_; }

    template <typename Visitor>
    void for_each(Visitor visitor) const {
        for (const Slot& slot : slots_) {
            if (slot.key != 0) visitor(slot.value);
        }
    }

    template <typename Keep>
    void retain(Keep keep) {
        std::vector<Slot> old = std::move(slots_);
        reset(old.size());
        for (const Slot& slot : old) {
            if (slot.key != 0 && keep(slot.value)) *place(slot.key) = slot.value;
        }
    }

    const Value* find(std::uint64_t key) const {
        if (slots_.empty()) return nullptr;
        const std::size_t bit = mark_of(key);
        if (((marks_[bit >> 6] >> (bit & 63)) & 1) == 0) return nullptr;
        const std::size_t mask = slots_.size() - 1;
        for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
            if (slots_[i].key == key) return &slots_[i].value;
            if (slots_[i].key == 0) return nullptr;
        }
    }

    // 鍵の番地を返す（無ければ作る）。max_slots まで広げても空きが無ければ（またはメモリ確保失敗時は）nullptr
    Value* obtain(std::uint64_t key, std::size_t max_slots) {
        if (slots_.empty()) return nullptr;
        if (const Value* found = find(key)) return const_cast<Value*>(found);
        if ((used_ + 1) * 10 > slots_.size() * 7) {
            if (slots_.size() >= max_slots) return nullptr;
            std::vector<Slot> next_slots;
            std::vector<std::uint64_t> next_marks;
            try {
                next_slots.assign(slots_.size() * 2, Slot{});
                next_marks.assign(next_slots.size() * kMarkBitsPerSlot / 64, 0);
            } catch (const std::bad_alloc&) {
                return nullptr;
            }
            std::vector<Slot> old = std::move(slots_);
            slots_ = std::move(next_slots);
            marks_ = std::move(next_marks);
            used_ = 0;
            for (const Slot& slot : old) {
                if (slot.key != 0) *place(slot.key) = slot.value;
            }
        }
        return place(key);
    }

private:
    struct Slot {
        std::uint64_t key = 0;
        Value value{};
    };

    Value* place(std::uint64_t key) {
        const std::size_t mask = slots_.size() - 1;
        for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
            if (slots_[i].key == 0) {
                slots_[i].key = key;
                ++used_;
                const std::size_t bit = mark_of(key);
                marks_[bit >> 6] |= std::uint64_t{1} << (bit & 63);
                return &slots_[i].value;
            }
        }
    }

    std::size_t mark_of(std::uint64_t key) const {
        return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >> 20) &
               (slots_.size() * kMarkBitsPerSlot - 1);
    }

    static constexpr std::size_t kMarkBitsPerSlot = 8;
    std::vector<Slot> slots_;
    std::vector<std::uint64_t> marks_;
    std::size_t used_ = 0;
};

// 今の手順の上にある局面と、その深さ（動的拡張。kMaxDepth 以上の深さでも衝突飽和せず、空時は O(1) クリア）
class PathTable {
public:
    PathTable() : slots_(kInitialSlots) {}

    void clear() {
        if (used_ == 0) return;
        std::fill(slots_.begin(), slots_.end(), Slot{});
        used_ = 0;
    }
    void push(std::uint64_t key, int depth) {
        if ((used_ + 1) * 2 > slots_.size()) {
            grow();
        }
        const std::size_t mask = slots_.size() - 1;
        std::size_t i = static_cast<std::size_t>(key) & mask;
        while (slots_[i].key != 0) i = (i + 1) & mask;
        slots_[i] = {key, depth};
        ++used_;
    }
    void pop(std::uint64_t key) {
        if (used_ == 0) return;
        const std::size_t mask = slots_.size() - 1;
        std::size_t hole = static_cast<std::size_t>(key) & mask;
        while (slots_[hole].key != key) {
            if (slots_[hole].key == 0) return;
            hole = (hole + 1) & mask;
        }
        // Backward-shift deletion: 後続プローブ連鎖の距離不変条件を保ち、ハッシュ衝突時の探索漏れを防ぐ
        std::size_t cur = (hole + 1) & mask;
        while (slots_[cur].key != 0) {
            const std::size_t ideal = static_cast<std::size_t>(slots_[cur].key) & mask;
            const std::size_t dist_to_hole = (hole - ideal) & mask;
            const std::size_t dist_to_cur = (cur - ideal) & mask;
            if (dist_to_hole < dist_to_cur) {
                slots_[hole] = slots_[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        slots_[hole] = Slot{};
        --used_;
    }
    const int* find(std::uint64_t key) const {
        if (used_ == 0) return nullptr;
        const std::size_t mask = slots_.size() - 1;
        for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
            if (slots_[i].key == key) return &slots_[i].depth;
            if (slots_[i].key == 0) return nullptr;
        }
    }
    std::size_t size() const { return used_; }
    std::size_t capacity() const { return slots_.size(); }

private:
    struct Slot {
        std::uint64_t key = 0;
        int depth = 0;
    };

    void grow() {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(old.size() * 2, Slot{});
        const std::size_t mask = slots_.size() - 1;
        for (const Slot& slot : old) {
            if (slot.key == 0) continue;
            std::size_t i = static_cast<std::size_t>(slot.key) & mask;
            while (slots_[i].key != 0) i = (i + 1) & mask;
            slots_[i] = slot;
        }
    }

    static constexpr std::size_t kInitialSlots = 512;
    std::vector<Slot> slots_;
    std::size_t used_ = 0;
};

// 見積もり（証明数・反証数）の表。1 つの番地に 4 件。世代を進めるだけで空にでき、
// 番地が埋まったら、その番地の中でいちばん手間の小さい見積もりを置き換える。
class EstimateTable {
public:
    static constexpr std::size_t kWays = 4;

    void set_max_buckets(std::size_t max_buckets);
    void prepare(std::size_t initial_buckets = kInitialEstimateBuckets);
    void clear(bool keep_prev_valid = false);
    const Numbers* find(std::uint64_t key) const;
    // 同一バケット内で現在世代を探し、無ければ直前ラン世代（Settle 単調プライア用）も参照する
    const Numbers* find_or_prev(std::uint64_t key, bool& is_prev) const;
    void store(std::uint64_t key, Numbers numbers);
    std::size_t used() const { return used_; }
    std::size_t max_buckets() const { return max_buckets_; }
    std::size_t max_capacity() const { return max_buckets_ * kWays; }

private:
    struct Bucket {
        std::array<std::uint64_t, kWays> keys{};
        std::array<Numbers, kWays> values{};
        std::array<std::uint32_t, kWays> gens{};
    };

    void grow();

    std::vector<Bucket> buckets_;
    std::size_t max_buckets_ = kMaxEstimateBuckets;
    std::uint32_t generation_ = 1;
    std::uint32_t prev_gen_ = 0;
    std::size_t used_ = 0;
    std::uint32_t evict_cursor_ = 0;
};

// 手順の途中の局面に頼る不詰の覚えの表（開番地法。世代を進めるだけで空にできる）
class PathDisproofTable {
public:
    void set_max_slots(std::size_t max_slots);
    void prepare(std::size_t initial_slots = kInitialPathDisproofSlots);
    void clear();
    const PathDisproof* find(std::uint64_t key) const;
    void store(std::uint64_t key, const PathDisproof& entry);
    std::size_t max_slots() const { return max_slots_; }

private:
    struct Slot {
        std::uint64_t key = 0;
        PathDisproof value;
        std::uint32_t gen = 0;
    };

    void grow();
    void insert_in_current(std::uint64_t key, const PathDisproof& entry);

    std::vector<Slot> slots_;
    std::size_t max_slots_ = kMaxPathDisproofSlots;
    std::uint32_t generation_ = 1;
    std::size_t used_ = 0;
};

// 証明数探索が使う表をまとめたもの。同じ探索のインスタンスで続けて調べるとき、確保した領域を使い回す
class ProofTable {
public:
    explicit ProofTable(std::size_t verdict_slots = std::size_t{1} << 20,
                        std::size_t initial_slots = kInitialSlots,
                        std::size_t initial_estimate_buckets = kInitialEstimateBuckets,
                        std::size_t initial_path_disproof_slots = kInitialPathDisproofSlots);

    void set_verdict_slots(std::size_t verdict_slots);
    void set_proof_limits(std::size_t max_proof_slots, std::size_t max_proofs);
    void set_refutation_limits(std::size_t max_refutation_slots, std::size_t max_refutations);
    void set_estimate_max_buckets(std::size_t max_buckets);
    void set_path_disproof_max_slots(std::size_t max_slots);
    void set_initial_sizes(std::size_t initial_slots, std::size_t initial_estimate_buckets,
                           std::size_t initial_path_disproof_slots);
    // 1 回の solve() の初めに、結論の表と作業用の表を空にする（確保した見積もり・覚えの表は使い回す）。
    // keep_conclusions == true なら確定済みの Proof / Refutation を継承する。
    void begin_search(bool keep_conclusions = false);
    // 1 回の run()（手数の上限の切り替え・最短の手数の確かめ）の初めに、見積もり・手順・覚えの表を空にする
    void begin_run(bool keep_prev_estimates_valid = false);

    // 盤が同じで、攻方の持駒が足り、remaining 手以内の詰みの結論のうち、いちばん短いもの
    const Proof* find_proof(const Site& site, int remaining) const;
    bool store_proof(const Site& site, Hand proof_hand, int length, bool* stored_new = nullptr);

    // 盤が同じで、攻方の持駒が反証駒以下かつ remaining 手以内の不詰の結論
    const Refutation* find_refutation(const Site& site, int remaining) const;
    bool store_refutation(const Site& site, Hand disproof_hand, bool limited, int remaining,
                          std::uint64_t work, bool* stored_new = nullptr);

    const Verdict* find_verdict(std::uint64_t key) const {
        return verdicts_.size() == 0 ? nullptr : verdicts_.find(key);
    }
    Verdict* obtain_verdict(std::uint64_t key);
    bool store_assumed_mate(std::uint64_t key, std::uint64_t work);

    const Numbers* find_estimate(std::uint64_t key, int depth) const;
    const Numbers* find_estimate_or_prev(std::uint64_t key, int depth, bool& is_prev) const;
    void store_estimate(std::uint64_t key, int depth, Numbers numbers);

    PathTable& on_path() { return on_path_; }
    const PathTable& on_path() const { return on_path_; }

    bool recall_path_disproof(std::uint64_t key, int remaining, Disproof& disproof) const;
    void remember_path_disproof(std::uint64_t key, const Dependencies& dependencies, int valid_up_to);

    std::uint64_t discarded_verdicts() const { return discarded_verdicts_; }
    int hashfull_permille() const;
    bool is_initialized() const { return initialized_; }

    std::size_t verdict_slots() const { return verdict_slots_; }
    std::size_t max_proof_slots() const { return max_proof_slots_; }
    std::size_t max_proofs() const { return max_proofs_; }
    std::size_t max_refutation_slots() const { return max_refutation_slots_; }
    std::size_t max_refutations() const { return max_refutations_; }
    std::size_t max_estimate_buckets() const { return estimates_.max_buckets(); }
    std::size_t max_path_disproof_slots() const { return path_disproofs_.max_slots(); }

private:
    static std::uint64_t estimate_key(std::uint64_t key, int depth);
    void prune_proofs();
    void prune_refutations();

    HashTable<Verdict> verdicts_;
    HashTable<std::uint32_t> proof_heads_;
    std::vector<Proof> proofs_;
    std::vector<std::uint64_t> proof_boards_;
    HashTable<std::uint32_t> refutation_heads_;
    std::vector<Refutation> refutations_;
    std::vector<RefutationMeta> refutation_meta_;
    EstimateTable estimates_;
    PathTable on_path_;
    PathDisproofTable path_disproofs_;
    std::size_t verdict_slots_ = std::size_t{1} << 20;
    std::size_t max_proof_slots_ = kMaxProofSlots;
    std::size_t max_proofs_ = kMaxProofs;
    std::size_t max_refutation_slots_ = std::size_t{1} << 20;
    std::size_t max_refutations_ = std::size_t{1} << 20;
    bool refutation_limits_explicit_ = false;
    std::size_t initial_slots_ = kInitialSlots;
    std::size_t initial_estimate_buckets_ = kInitialEstimateBuckets;
    std::size_t initial_path_disproof_slots_ = kInitialPathDisproofSlots;
    std::uint64_t discarded_verdicts_ = 0;
    bool initialized_ = false;
};

}  // namespace shogi::tsume_proof

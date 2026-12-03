// 証明数探索（df-pn）が使う表の実装。

#include "tsume_proof_table.h"

#include <algorithm>
#include <limits>

namespace shogi::tsume_proof {

namespace {

std::uint32_t saturated(std::uint64_t value, std::uint32_t infinite) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(value, infinite));
}

}  // namespace

void Hand::raise(Hand other) {
    for (int kind = 0; kind < kKinds; ++kind) {
        if (other.count(kind) > count(kind)) set(kind, other.count(kind));
    }
}

void Dependencies::add(std::uint64_t key, int depth) {
    shallowest = std::min(shallowest, depth);
    for (int i = 0; i < count; ++i) {
        if (keys[static_cast<std::size_t>(i)] == key) return;
    }
    if (count >= kMaxDependencies) {
        incomplete = true;
        return;
    }
    keys[static_cast<std::size_t>(count++)] = key;
}

void Dependencies::merge(const Dependencies& other) {
    incomplete |= other.incomplete;
    const int other_shallowest = other.shallowest;
    for (int i = 0; i < other.count; ++i) {
        add(other.keys[static_cast<std::size_t>(i)], other_shallowest);
    }
    shallowest = std::min(shallowest, other_shallowest);
}

// ---- EstimateTable ----

void EstimateTable::prepare() {
    if (buckets_.empty()) {
        buckets_.assign(kInitialEstimateBuckets, Bucket{});
        generation_ = 1;
        used_ = 0;
        evict_cursor_ = 0;
        return;
    }
    clear();
}

void EstimateTable::clear() {
    if (buckets_.empty()) {
        prepare();
        return;
    }
    used_ = 0;
    if (generation_ == std::numeric_limits<std::uint32_t>::max()) {
        for (Bucket& bucket : buckets_) bucket.gens.fill(0);
        generation_ = 1;
    } else {
        ++generation_;
    }
}

const Numbers* EstimateTable::find(std::uint64_t key) const {
    if (buckets_.empty() || used_ == 0) return nullptr;
    const Bucket& bucket = buckets_[static_cast<std::size_t>(key) & (buckets_.size() - 1)];
    for (std::size_t w = 0; w < kWays; ++w) {
        if (bucket.gens[w] == generation_ && bucket.keys[w] == key) return &bucket.values[w];
    }
    return nullptr;
}

void EstimateTable::grow() {
    std::vector<Bucket> old = std::move(buckets_);
    buckets_.assign(old.size() * 2, Bucket{});
    const std::size_t mask = buckets_.size() - 1;
    const std::uint32_t gen = generation_;
    used_ = 0;
    for (const Bucket& src : old) {
        for (std::size_t w = 0; w < kWays; ++w) {
            if (src.gens[w] != gen) continue;
            Bucket& dst = buckets_[static_cast<std::size_t>(src.keys[w]) & mask];
            for (std::size_t dw = 0; dw < kWays; ++dw) {
                if (dst.gens[dw] != gen) {
                    dst.keys[dw] = src.keys[w];
                    dst.values[dw] = src.values[w];
                    dst.gens[dw] = gen;
                    ++used_;
                    break;
                }
            }
        }
    }
}

void EstimateTable::store(std::uint64_t key, Numbers numbers) {
    if (buckets_.empty()) prepare();
    const std::size_t capacity = buckets_.size() * kWays;
    if (buckets_.size() < kMaxEstimateBuckets && (used_ + 1) * 10 > capacity * 7) {
        grow();
    }
    Bucket& bucket = buckets_[static_cast<std::size_t>(key) & (buckets_.size() - 1)];
    std::size_t empty_way = kWays;
    for (std::size_t w = 0; w < kWays; ++w) {
        if (bucket.gens[w] == generation_) {
            if (bucket.keys[w] == key) {
                bucket.values[w] = numbers;
                return;
            }
        } else if (empty_way == kWays) {
            empty_way = w;
        }
    }
    if (empty_way < kWays) {
        bucket.keys[empty_way] = key;
        bucket.values[empty_way] = numbers;
        bucket.gens[empty_way] = generation_;
        ++used_;
        return;
    }
    // 番地の 4 件がどれも今の世代: 詰みと仮定した見積もり（pn == 0）を避けて、手間の小さいものを置き換える
    std::size_t victim = (evict_cursor_++) & (kWays - 1);
    std::uint64_t min_effort = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < kWays; ++i) {
        const std::size_t w = (victim + i) & (kWays - 1);
        const Numbers& v = bucket.values[w];
        if (v.pn == 0) continue;
        const std::uint64_t effort = static_cast<std::uint64_t>(v.pn) + static_cast<std::uint64_t>(v.dn);
        if (effort < min_effort) {
            min_effort = effort;
            victim = w;
        }
    }
    bucket.keys[victim] = key;
    bucket.values[victim] = numbers;
    bucket.gens[victim] = generation_;
}

// ---- PathDisproofTable ----

void PathDisproofTable::prepare() {
    if (slots_.empty()) {
        slots_.assign(kInitialPathDisproofSlots, Slot{});
        generation_ = 1;
        used_ = 0;
        return;
    }
    clear();
}

void PathDisproofTable::clear() {
    if (slots_.empty()) {
        prepare();
        return;
    }
    if (used_ == 0) return;
    used_ = 0;
    if (generation_ == std::numeric_limits<std::uint32_t>::max()) {
        for (Slot& slot : slots_) slot.gen = 0;
        generation_ = 1;
    } else {
        ++generation_;
    }
}

const PathDisproof* PathDisproofTable::find(std::uint64_t key) const {
    if (used_ == 0 || slots_.empty()) return nullptr;
    const std::size_t mask = slots_.size() - 1;
    for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
        const Slot& slot = slots_[i];
        if (slot.gen != generation_) return nullptr;
        if (slot.key == key) return &slot.value;
    }
}

void PathDisproofTable::grow() {
    std::vector<Slot> old = std::move(slots_);
    slots_.assign(old.size() * 2, Slot{});
    const std::uint32_t gen = generation_;
    used_ = 0;
    for (const Slot& slot : old) {
        if (slot.gen == gen) insert_in_current(slot.key, slot.value);
    }
}

void PathDisproofTable::insert_in_current(std::uint64_t key, const PathDisproof& entry) {
    const std::size_t mask = slots_.size() - 1;
    for (std::size_t i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
        Slot& slot = slots_[i];
        if (slot.gen != generation_) {
            slot.key = key;
            slot.value = entry;
            slot.gen = generation_;
            ++used_;
            return;
        }
        if (slot.key == key) {
            slot.value = entry;
            return;
        }
    }
}

void PathDisproofTable::store(std::uint64_t key, const PathDisproof& entry) {
    if (slots_.empty()) prepare();
    if ((used_ + 1) * 10 > slots_.size() * 7) {
        if (slots_.size() < kMaxPathDisproofSlots) {
            grow();
        } else {
            // 覚えは探索を速くするだけなので、上限に達したら世代を進めて空にする
            clear();
        }
    }
    insert_in_current(key, entry);
}

// ---- ProofTable ----

ProofTable::ProofTable(std::size_t verdict_slots) {
    set_verdict_slots(verdict_slots);
}

void ProofTable::set_verdict_slots(std::size_t verdict_slots) {
    std::size_t slots = kMinSlots;
    while (slots * 2 <= verdict_slots) slots *= 2;
    verdict_slots_ = slots;
}

void ProofTable::begin_search() {
    verdicts_.reset(std::min(kInitialSlots, verdict_slots_));
    discarded_verdicts_ = 0;
    proof_heads_.reset(kInitialSlots);
    proofs_.clear();
    estimates_.prepare();
    path_disproofs_.prepare();
}

void ProofTable::begin_run() {
    estimates_.clear();
    on_path_.clear();
    path_disproofs_.clear();
}

std::uint64_t ProofTable::estimate_key(std::uint64_t key, int depth) {
    const std::uint64_t mixed = key ^ ((static_cast<std::uint64_t>(depth) + 1) * 0x9E3779B97F4A7C15ULL);
    return mixed == 0 ? 1 : mixed;
}

const Proof* ProofTable::find_proof(const Site& site, int remaining) const {
    const std::uint32_t* head = proof_heads_.find(site.board);
    if (!head) return nullptr;
    const Proof* best = nullptr;
    for (std::uint32_t index = *head; index != 0;) {
        const Proof& proof = proofs_[index - 1];
        if (static_cast<int>(proof.length) <= remaining && site.hand.covers(proof.hand) &&
            (!best || proof.length < best->length)) {
            best = &proof;
        }
        index = proof.next;
    }
    return best;
}

bool ProofTable::store_proof(const Site& site, Hand proof_hand, int length) {
    std::uint32_t* head = proof_heads_.obtain(site.board, kMaxProofSlots);
    if (!head) return false;
    const auto value = static_cast<std::uint16_t>(length);
    for (std::uint32_t index = *head; index != 0;) {
        Proof& proof = proofs_[index - 1];
        // もっと少ない持駒で、同じか短い手数の結論がもうある
        if (proof_hand.covers(proof.hand) && proof.length <= value) return true;
        // 今度の結論のほうが強い（少ない持駒で、同じか短い手数）: 置き換える
        if (proof.hand.covers(proof_hand) && value <= proof.length) {
            proof.hand = proof_hand;
            proof.length = value;
            return true;
        }
        index = proof.next;
    }
    if (proofs_.size() >= kMaxProofs) return false;
    proofs_.push_back(Proof{proof_hand, value, *head});
    *head = static_cast<std::uint32_t>(proofs_.size());
    return true;
}

Verdict* ProofTable::obtain_verdict(std::uint64_t key) {
    if (Verdict* verdict = verdicts_.obtain(key, verdict_slots_)) return verdict;
    // 一杯: 調べた局面の数の少ない（調べ直しやすい）結論から半分ほど捨てる
    std::vector<std::uint32_t> works;
    works.reserve(verdicts_.size());
    verdicts_.for_each([&works](const Verdict& verdict) { works.push_back(verdict.work); });
    const auto middle = works.begin() + static_cast<std::ptrdiff_t>(works.size() / 2);
    std::nth_element(works.begin(), middle, works.end());
    const std::uint32_t threshold = works.empty() ? 0 : *middle;
    const std::size_t before = verdicts_.size();
    verdicts_.retain([threshold](const Verdict& verdict) { return verdict.work > threshold; });
    discarded_verdicts_ += before - verdicts_.size();
    return verdicts_.obtain(key, verdict_slots_);
}

bool ProofTable::store_assumed_mate(std::uint64_t key, std::uint64_t work) {
    Verdict* verdict = obtain_verdict(key);
    if (!verdict) return false;
    verdict->assumed_mate = true;
    verdict->work = std::max(verdict->work, saturated(work, kInfinite));
    return true;
}

bool ProofTable::store_refutation(std::uint64_t key, bool limited, int remaining, std::uint64_t work) {
    Verdict* verdict = obtain_verdict(key);
    if (!verdict) return false;
    verdict->work = std::max(verdict->work, saturated(work, kInfinite));
    if (!limited) {
        verdict->refuted = kRefutedAlways;
    } else if (verdict->refuted != kRefutedAlways) {
        verdict->refuted =
            std::max(verdict->refuted, static_cast<std::uint16_t>(std::max(remaining, 0) + 1));
    }
    return true;
}

const Numbers* ProofTable::find_estimate(std::uint64_t key, int depth) const {
    return estimates_.find(estimate_key(key, depth));
}

void ProofTable::store_estimate(std::uint64_t key, int depth, Numbers numbers) {
    estimates_.store(estimate_key(key, depth), numbers);
}

bool ProofTable::recall_path_disproof(std::uint64_t key, int remaining, Disproof& disproof) const {
    const PathDisproof* found = path_disproofs_.find(key);
    if (!found || found->valid_up_to < remaining) return false;
    Dependencies current;
    for (int i = 0; i < found->dependencies.count; ++i) {
        const std::uint64_t dependency = found->dependencies.keys[static_cast<std::size_t>(i)];
        const int* on_path = on_path_.find(dependency);
        if (!on_path) return false;  // 頼っている局面が今の手順に無い: この覚えは使えない
        current.add(dependency, *on_path);
    }
    disproof.dependencies = current;
    disproof.limited = found->valid_up_to != kUnlimited;
    return true;
}

void ProofTable::remember_path_disproof(std::uint64_t key, const Dependencies& dependencies,
                                        int valid_up_to) {
    path_disproofs_.store(key, PathDisproof{dependencies, valid_up_to});
}

}  // namespace shogi::tsume_proof

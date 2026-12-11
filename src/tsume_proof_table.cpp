// 証明数探索（df-pn）が使う表の実装。

#include "tsume_proof_table.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace shogi::tsume_proof {

namespace {

std::size_t floor_power_of_two(std::size_t value, std::size_t min_slots) {
    std::size_t slots = min_slots;
    while (slots * 2 <= value) slots *= 2;
    return slots;
}

// 盤鍵チェイン付き結論配列（Proof / Refutation）の共通退避テンプレート
template <typename Entry, typename Meta, typename ScoreFn, typename KeepFn, typename BoardFn>
std::size_t prune_chained_entries(HashTable<std::uint32_t>& heads,
                                  std::vector<Entry>& entries,
                                  std::vector<Meta>& metas,
                                  std::size_t max_entries,
                                  std::size_t max_head_slots,
                                  ScoreFn score_of,
                                  KeepFn should_keep,
                                  BoardFn board_of) {
    if (entries.empty()) {
        heads.clear();
        metas.clear();
        return 0;
    }
    using Score = decltype(score_of(entries[0], metas[0]));
    std::vector<Score> scores;
    scores.reserve(entries.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        scores.push_back(score_of(entries[i], metas[i]));
    }
    const auto middle = scores.begin() + static_cast<std::ptrdiff_t>(scores.size() / 2);
    std::nth_element(scores.begin(), middle, scores.end());
    const Score threshold = *middle;

    const std::size_t before = entries.size();
    std::vector<Entry> kept;
    std::vector<Meta> kept_metas;
    kept.reserve(before / 2 + 1);
    kept_metas.reserve(before / 2 + 1);
    for (std::size_t i = 0; i < before; ++i) {
        if (should_keep(entries[i], metas[i], threshold)) {
            kept.push_back(entries[i]);
            kept_metas.push_back(metas[i]);
        }
    }
    if (kept.empty() && before > 1) {
        // すべて同一スコアだった場合は新しい側を一部だけ残して確実に空きを作る
        const std::size_t keep_count = std::max<std::size_t>(1, before / 4);
        const std::size_t start = before - keep_count;
        kept.insert(kept.end(), entries.begin() + static_cast<std::ptrdiff_t>(start), entries.end());
        kept_metas.insert(kept_metas.end(), metas.begin() + static_cast<std::ptrdiff_t>(start), metas.end());
    }

    heads.clear();
    entries.clear();
    metas.clear();
    for (std::size_t i = 0; i < kept.size(); ++i) {
        if (entries.size() >= max_entries) break;
        std::uint32_t* head = heads.obtain(board_of(kept_metas[i]), max_head_slots);
        if (!head) break;
        kept[i].next = *head;
        entries.push_back(kept[i]);
        metas.push_back(kept_metas[i]);
        *head = static_cast<std::uint32_t>(entries.size());
    }
    return before - entries.size();
}

}  // namespace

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

void EstimateTable::set_max_buckets(std::size_t max_buckets) {
    max_buckets_ = floor_power_of_two(max_buckets, kMinSlots);
}

void EstimateTable::prepare(std::size_t initial_buckets) {
    const std::size_t init_size =
        std::min(floor_power_of_two(initial_buckets, kMinSlots), max_buckets_);
    if (buckets_.empty() || buckets_.size() > max_buckets_) {
        std::vector<Bucket>().swap(buckets_);
        buckets_.assign(init_size, Bucket{});
        generation_ = 1;
        prev_gen_ = 0;
        used_ = 0;
        evict_cursor_ = 0;
        return;
    }
    clear(false);
}

void EstimateTable::clear(bool keep_prev_valid) {
    if (buckets_.empty()) {
        prepare();
        return;
    }
    const std::uint32_t old_gen = generation_;
    used_ = 0;
    if (generation_ == std::numeric_limits<std::uint32_t>::max()) {
        for (Bucket& bucket : buckets_) bucket.gens.fill(0);
        generation_ = 1;
        prev_gen_ = 0;
    } else {
        ++generation_;
        prev_gen_ = keep_prev_valid ? old_gen : 0;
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

const Numbers* EstimateTable::find_or_prev(std::uint64_t key, bool& is_prev) const {
    is_prev = false;
    if (buckets_.empty() || (used_ == 0 && prev_gen_ == 0)) return nullptr;
    const Bucket& bucket = buckets_[static_cast<std::size_t>(key) & (buckets_.size() - 1)];
    const Numbers* prev_hit = nullptr;
    for (std::size_t w = 0; w < kWays; ++w) {
        if (bucket.keys[w] == key) {
            if (bucket.gens[w] == generation_) return &bucket.values[w];
            if (prev_gen_ != 0 && bucket.gens[w] == prev_gen_) prev_hit = &bucket.values[w];
        }
    }
    if (prev_hit) is_prev = true;
    return prev_hit;
}

void EstimateTable::grow() {
    std::vector<Bucket> next;
    try {
        next.assign(buckets_.size() * 2, Bucket{});
    } catch (const std::bad_alloc&) {
        max_buckets_ = buckets_.size();
        return;
    }
    std::vector<Bucket> old = std::move(buckets_);
    buckets_ = std::move(next);
    const std::size_t mask = buckets_.size() - 1;
    const std::uint32_t gen = generation_;
    used_ = 0;
    prev_gen_ = 0;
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
    if (buckets_.size() < max_buckets_ && (used_ + 1) * 10 > capacity * 7) {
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

void PathDisproofTable::set_max_slots(std::size_t max_slots) {
    max_slots_ = floor_power_of_two(max_slots, kMinSlots);
}

void PathDisproofTable::prepare(std::size_t initial_slots) {
    const std::size_t init_size =
        std::min(floor_power_of_two(initial_slots, kMinSlots), max_slots_);
    if (slots_.empty() || slots_.size() > max_slots_) {
        std::vector<Slot>().swap(slots_);
        slots_.assign(init_size, Slot{});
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
    std::vector<Slot> next;
    try {
        next.assign(slots_.size() * 2, Slot{});
    } catch (const std::bad_alloc&) {
        max_slots_ = slots_.size();
        clear();
        return;
    }
    std::vector<Slot> old = std::move(slots_);
    slots_ = std::move(next);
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
        if (slots_.size() < max_slots_) {
            grow();
        } else {
            // 覚えは探索を速くするだけなので、上限に達したら世代を進めて空にする
            clear();
        }
    }
    insert_in_current(key, entry);
}

// ---- ProofTable ----

ProofTable::ProofTable(std::size_t verdict_slots, std::size_t initial_slots,
                       std::size_t initial_estimate_buckets,
                       std::size_t initial_path_disproof_slots) {
    set_verdict_slots(verdict_slots);
    set_initial_sizes(initial_slots, initial_estimate_buckets, initial_path_disproof_slots);
}

void ProofTable::set_verdict_slots(std::size_t verdict_slots) {
    verdict_slots_ = floor_power_of_two(verdict_slots, kMinSlots);
    if (!refutation_limits_explicit_) {
        max_refutation_slots_ = verdict_slots_;
        max_refutations_ = verdict_slots_;
    }
    initialized_ = false;
}

void ProofTable::set_proof_limits(std::size_t max_proof_slots, std::size_t max_proofs) {
    max_proof_slots_ = floor_power_of_two(max_proof_slots, kMinSlots);
    max_proofs_ = std::max<std::size_t>(kMinSlots, max_proofs);
    initialized_ = false;
}

void ProofTable::set_refutation_limits(std::size_t max_refutation_slots, std::size_t max_refutations) {
    max_refutation_slots_ = floor_power_of_two(max_refutation_slots, kMinSlots);
    max_refutations_ = std::max<std::size_t>(kMinSlots, max_refutations);
    refutation_limits_explicit_ = true;
    initialized_ = false;
}

void ProofTable::set_estimate_max_buckets(std::size_t max_buckets) {
    estimates_.set_max_buckets(max_buckets);
    initialized_ = false;
}

void ProofTable::set_path_disproof_max_slots(std::size_t max_slots) {
    path_disproofs_.set_max_slots(max_slots);
    initialized_ = false;
}

void ProofTable::set_initial_sizes(std::size_t initial_slots, std::size_t initial_estimate_buckets,
                                   std::size_t initial_path_disproof_slots) {
    initial_slots_ = floor_power_of_two(initial_slots, kMinSlots);
    initial_estimate_buckets_ = floor_power_of_two(initial_estimate_buckets, kMinSlots);
    initial_path_disproof_slots_ = floor_power_of_two(initial_path_disproof_slots, kMinSlots);
    initialized_ = false;
}

void ProofTable::begin_search(bool keep_conclusions) {
    const std::size_t init_verdicts = std::min(initial_slots_, verdict_slots_);
    const std::size_t init_proofs = std::min(initial_slots_, max_proof_slots_);
    const std::size_t init_refs = std::min(initial_slots_, max_refutation_slots_);
    if (!initialized_ || !keep_conclusions) {
        verdicts_.reset(init_verdicts);
        discarded_verdicts_ = 0;
        proof_heads_.reset(init_proofs);
        proofs_.clear();
        proof_boards_.clear();
        refutation_heads_.reset(init_refs);
        refutations_.clear();
        refutation_meta_.clear();
        initialized_ = true;
    } else {
        // 仮定詰み（assumed_mate）は手数不定のため毎回消去し、確定済みの Proof / Refutation のみ継承する
        verdicts_.reset(init_verdicts);
    }
    estimates_.prepare(initial_estimate_buckets_);
    path_disproofs_.prepare(initial_path_disproof_slots_);
}

void ProofTable::begin_run(bool keep_prev_estimates_valid) {
    estimates_.clear(keep_prev_estimates_valid);
    on_path_.clear();
    path_disproofs_.clear();
}

std::uint64_t ProofTable::estimate_key(std::uint64_t key, int depth) {
    const std::uint64_t mixed = key ^ ((static_cast<std::uint64_t>(depth) + 1) * 0x9E3779B97F4A7C15ULL);
    return mixed == 0 ? 1 : mixed;
}

const Proof* ProofTable::find_proof(const Site& site, int remaining) const {
    if (proofs_.empty()) return nullptr;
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

void ProofTable::prune_proofs() {
    // 手数の短い証明は高頻度で再利用されるため優先的に残し、長い証明の半分を退避する
    discarded_verdicts_ += prune_chained_entries(
        proof_heads_, proofs_, proof_boards_, max_proofs_, max_proof_slots_,
        [](const Proof& proof, std::uint64_t) { return proof.length; },
        [](const Proof& proof, std::uint64_t, std::uint16_t threshold) { return proof.length < threshold; },
        [](std::uint64_t board) { return board; });
}

bool ProofTable::store_proof(const Site& site, Hand proof_hand, int length, bool* stored_new) {
    if (stored_new) *stored_new = false;
    std::uint32_t* head = proof_heads_.obtain(site.board, max_proof_slots_);
    if (!head) {
        prune_proofs();
        head = proof_heads_.obtain(site.board, max_proof_slots_);
        if (!head) return false;
    }
    const auto value = static_cast<std::uint16_t>(length);
    for (std::uint32_t index = *head; index != 0;) {
        Proof& proof = proofs_[index - 1];
        // もっと少ない持駒で、同じか短い手数の結論がもうある
        if (proof_hand.covers(proof.hand) && proof.length <= value) return true;
        // 今度の結論のほうが強い（少ない持駒で、同じか短い手数）: 置き換える
        if (proof.hand.covers(proof_hand) && value <= proof.length) {
            proof.hand = proof_hand;
            proof.length = value;
            if (stored_new) *stored_new = true;
            return true;
        }
        index = proof.next;
    }
    if (proofs_.size() >= max_proofs_) {
        prune_proofs();
        head = proof_heads_.obtain(site.board, max_proof_slots_);
        if (!head || proofs_.size() >= max_proofs_) return false;
    }
    try {
        proofs_.push_back(Proof{proof_hand, value, *head});
        proof_boards_.push_back(site.board);
    } catch (const std::bad_alloc&) {
        if (proofs_.size() > proof_boards_.size()) proofs_.pop_back();
        return false;
    }
    *head = static_cast<std::uint32_t>(proofs_.size());
    if (stored_new) *stored_new = true;
    return true;
}

const Refutation* ProofTable::find_refutation(const Site& site, int remaining) const {
    if (refutations_.empty()) return nullptr;
    const std::uint32_t* head = refutation_heads_.find(site.board);
    if (!head) return nullptr;
    const Refutation* best = nullptr;
    for (std::uint32_t index = *head; index != 0;) {
        const Refutation& entry = refutations_[index - 1];
        const bool always = entry.valid_up_to == kRefutedAlways;
        if ((always || static_cast<int>(entry.valid_up_to) >= remaining) &&
            entry.hand.covers(site.hand)) {
            if (always) return &entry;
            best = &entry;
        }
        index = entry.next;
    }
    return best;
}

void ProofTable::prune_refutations() {
    discarded_verdicts_ += prune_chained_entries(
        refutation_heads_, refutations_, refutation_meta_, max_refutations_, max_refutation_slots_,
        [](const Refutation&, const RefutationMeta& meta) { return meta.work; },
        [](const Refutation&, const RefutationMeta& meta, std::uint32_t threshold) { return meta.work > threshold; },
        [](const RefutationMeta& meta) { return meta.board; });
}

bool ProofTable::store_refutation(const Site& site, Hand disproof_hand, bool limited, int remaining,
                                  std::uint64_t work, bool* stored_new) {
    if (stored_new) *stored_new = false;
    const std::uint16_t valid =
        limited ? static_cast<std::uint16_t>(
                      std::clamp(remaining, 0, static_cast<int>(kRefutedAlways) - 1))
                : kRefutedAlways;
    const std::uint32_t work_sat = saturated(work, kInfinite);

    std::uint32_t* head = refutation_heads_.obtain(site.board, max_refutation_slots_);
    if (!head) {
        prune_refutations();
        head = refutation_heads_.obtain(site.board, max_refutation_slots_);
        if (!head) return false;
    }
    for (std::uint32_t index = *head; index != 0;) {
        Refutation& entry = refutations_[index - 1];
        RefutationMeta& meta = refutation_meta_[index - 1];
        if (entry.hand.covers(disproof_hand) && entry.valid_up_to >= valid) {
            meta.work = std::max(meta.work, work_sat);
            return true;
        }
        if (disproof_hand.covers(entry.hand) && valid >= entry.valid_up_to) {
            entry.hand = disproof_hand;
            entry.valid_up_to = valid;
            meta.work = std::max(meta.work, work_sat);
            if (stored_new) *stored_new = true;
            return true;
        }
        index = entry.next;
    }
    if (refutations_.size() >= max_refutations_) {
        prune_refutations();
        head = refutation_heads_.obtain(site.board, max_refutation_slots_);
        if (!head || refutations_.size() >= max_refutations_) return false;
    }
    try {
        refutations_.push_back(Refutation{disproof_hand, valid, *head});
        refutation_meta_.push_back(RefutationMeta{site.board, work_sat});
    } catch (const std::bad_alloc&) {
        if (refutations_.size() > refutation_meta_.size()) refutations_.pop_back();
        return false;
    }
    *head = static_cast<std::uint32_t>(refutations_.size());
    if (stored_new) *stored_new = true;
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

const Numbers* ProofTable::find_estimate(std::uint64_t key, int depth) const {
    return estimates_.find(estimate_key(key, depth));
}

const Numbers* ProofTable::find_estimate_or_prev(std::uint64_t key, int depth, bool& is_prev) const {
    return estimates_.find_or_prev(estimate_key(key, depth), is_prev);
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

int ProofTable::hashfull_permille() const {
    auto ratio = [](std::size_t used, std::size_t cap) -> int {
        if (cap == 0) return 0;
        const std::size_t permille = (used * 1000ULL) / cap;
        return static_cast<int>(std::min<std::size_t>(permille, 1000));
    };
    const int proof_load = ratio(proofs_.size(), max_proofs_);
    const int ref_load = ratio(refutations_.size(), max_refutations_);
    const int est_load = ratio(estimates_.used(), estimates_.max_capacity());
    return std::max({proof_load, ref_load, est_load});
}

}  // namespace shogi::tsume_proof

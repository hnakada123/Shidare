#include "tsume.h"

#include "movegen.h"

#include <algorithm>
#include <chrono>
#include <deque>
#include <utility>

namespace shogi {

namespace {

struct CompactResult {
    TsumeStatus status = TsumeStatus::Limit;
    CompactMove move{};
    int plies = 0;
};

inline bool is_abort(TsumeStatus status) noexcept {
    return status == TsumeStatus::Timeout || status == TsumeStatus::Cancelled;
}

inline bool is_decisive_reply(bool attack, TsumeStatus status) noexcept {
    return status == (attack ? TsumeStatus::Mate : TsumeStatus::NoMate);
}

// 候補順に集約し、結論または中断が確定したら true を返す。
// 逐次探索と並列探索で、打ち切り・逃れ・最長抵抗の選択規則を共有する。
inline bool accumulate_reply(bool attack, CompactMove move, const CompactResult& reply,
                             CompactResult& result) noexcept {
    if (is_abort(reply.status)) {
        result = reply;
        return true;
    }
    if (is_decisive_reply(attack, reply.status)) {
        result = CompactResult{reply.status, move, reply.plies + 1};
        return true;
    }
    if (reply.status == TsumeStatus::Limit) {
        result = CompactResult{TsumeStatus::Limit, move, 0};
    } else if (!attack && result.status == TsumeStatus::Mate && reply.plies + 1 > result.plies) {
        result = CompactResult{TsumeStatus::Mate, move, reply.plies + 1};
    }
    return false;
}

}  // namespace

// 軽量ワーカー: 探索用スクラッチ（スタック MoveList・StateInfo）と共有置換表への非所有参照のみを保持
struct TsumeSearch::Worker {
    TsumeSearch* owner = nullptr;
    Position position;
    Color attacker = Color::Black;
    const std::atomic_bool* stop = nullptr;
    const std::atomic_bool* also_stop = nullptr;
    std::chrono::steady_clock::time_point deadline{};
    std::uint64_t nodes = 0;
    std::uint64_t reported_nodes = 0;
    std::uint64_t node_limit = 0;
    std::atomic<std::uint64_t>* shared_nodes = nullptr;
    std::uint64_t shared_node_limit = 0;
    std::atomic<std::uint32_t>* current_move_raw = nullptr;
    const std::vector<CompactMove>* excluded_root_moves = nullptr;
    Bucket* table = nullptr;
    std::size_t bucket_count = 0;
    std::uint16_t generation = 1;
    bool parallel_mode = false;
    std::size_t added_entries = 0;
    int threads = 1;
    const std::atomic_size_t* root_cutoff = nullptr;
    std::size_t root_index = 0;

    std::vector<MoveList> move_stack;
    std::array<StateInfo, kMaxPlies + 2> state_stack{};

    Worker() : move_stack(static_cast<std::size_t>(kMaxPlies + 1)) {}

    bool stop_requested() const noexcept {
        return stop->load(std::memory_order_relaxed) ||
               (also_stop != nullptr && also_stop->load(std::memory_order_relaxed));
    }

    void flush_live_nodes() noexcept {
        if (shared_nodes == nullptr) return;
        if (nodes > reported_nodes) {
            shared_nodes->fetch_add(nodes - reported_nodes, std::memory_order_relaxed);
            reported_nodes = nodes;
        }
    }

    bool node_limit_reached() const noexcept {
        if (node_limit > 0 && nodes >= node_limit) return true;
        if (shared_nodes != nullptr && shared_node_limit > 0 &&
            shared_nodes->load(std::memory_order_relaxed) >= shared_node_limit) {
            return true;
        }
        return false;
    }

    bool is_excluded_root_move(CompactMove move) const noexcept {
        if (excluded_root_moves == nullptr || excluded_root_moves->empty()) return false;
        for (const CompactMove ex : *excluded_root_moves) {
            if (ex == move) return true;
        }
        return false;
    }

    // 4-way バケット全体を走査し、並列書き込みによる重複スロット shadowing を完全に防ぐ
    bool probe(std::uint64_t key, int remaining, CompactResult& result) const noexcept {
        const Bucket& bucket = table[key & (bucket_count - 1)];
        CompactMove hint{};
        for (std::size_t i = 0; i < kBucketSize; ++i) {
            const std::uint64_t data = bucket.entries[i].data.load(std::memory_order_relaxed);
            const std::uint64_t key_xor =
                bucket.entries[i].key_xor_data.load(std::memory_order_relaxed);
            if ((key_xor ^ data) != key) continue;
            const Entry entry = unpack_entry(key, data);
            if (entry.generation != generation) continue;
            if ((entry.flags & kFlagNoMate) != 0) {
                result = CompactResult{TsumeStatus::NoMate, entry.move, 0};
                return true;
            }
            if (entry.mate_plies != kUnknown && entry.mate_plies <= remaining) {
                result = CompactResult{TsumeStatus::Mate, entry.move, entry.mate_plies};
                return true;
            }
            if (entry.limit_depth != kUnknown && entry.limit_depth >= remaining) {
                result = CompactResult{TsumeStatus::Limit, entry.move, 0};
                return true;
            }
            if (hint.is_none() && !entry.move.is_none()) {
                hint = entry.move;
            }
        }
        if (!hint.is_none()) result.move = hint;
        return false;
    }

    void store(std::uint64_t key, int remaining, const CompactResult& result) {
        Bucket& bucket = table[key & (bucket_count - 1)];
        std::size_t target_idx = 0;
        std::size_t duplicate_idx = kBucketSize;
        Entry entry;
        bool found = false;
        bool replaced_empty = false;
        int victim_value = 0x7FFFFFFF;

        // 全 4 スロットを走査して一致スロット（および並列レース由来の重複スロット）を確実に統合する
        for (std::size_t i = 0; i < kBucketSize; ++i) {
            const std::uint64_t cur_data = bucket.entries[i].data.load(std::memory_order_relaxed);
            const std::uint64_t cur_key_xor =
                bucket.entries[i].key_xor_data.load(std::memory_order_relaxed);
            const std::uint64_t cur_key = cur_key_xor ^ cur_data;
            const Entry cur = unpack_entry(cur_key, cur_data);
            if (cur.generation == generation && cur_key == key) {
                if (!found) {
                    target_idx = i;
                    entry = cur;
                    found = true;
                    replaced_empty = false;
                } else {
                    // 並列探索で重複した副スロットの情報を統合し、副スロットを無効化する
                    if (cur.mate_plies != kUnknown &&
                        (entry.mate_plies == kUnknown || cur.mate_plies < entry.mate_plies)) {
                        entry.mate_plies = cur.mate_plies;
                        entry.move = cur.move;
                    }
                    if ((cur.flags & kFlagNoMate) != 0) {
                        entry.flags |= kFlagNoMate;
                        if (entry.move.is_none()) entry.move = cur.move;
                    }
                    if (cur.limit_depth != kUnknown &&
                        (entry.limit_depth == kUnknown || cur.limit_depth > entry.limit_depth)) {
                        entry.limit_depth = cur.limit_depth;
                    }
                    duplicate_idx = i;
                }
                continue;
            }
            if (!found) {
                int value = -1;
                if (cur.generation == generation) {
                    value = (cur.mate_plies != kUnknown || (cur.flags & kFlagNoMate) != 0)
                                ? 1000
                                : (cur.limit_depth == kUnknown ? 0 : cur.limit_depth + 1);
                }
                if (value < victim_value) {
                    victim_value = value;
                    target_idx = i;
                    replaced_empty = (value < 0);
                }
            }
        }

        if (!found) {
            entry = Entry{};
            entry.key = key;
            entry.generation = generation;
            entry.mate_plies = kUnknown;
            entry.limit_depth = kUnknown;
        }

        bool changed = !found || duplicate_idx < kBucketSize;
        switch (result.status) {
            case TsumeStatus::Mate:
                if (entry.mate_plies == kUnknown || result.plies < entry.mate_plies) {
                    entry.mate_plies = static_cast<std::uint8_t>(result.plies);
                    entry.move = result.move;
                    changed = true;
                }
                break;
            case TsumeStatus::NoMate:
                if ((entry.flags & kFlagNoMate) == 0 || entry.move.is_none()) {
                    entry.flags = static_cast<std::uint8_t>(entry.flags | kFlagNoMate);
                    entry.move = result.move;
                    changed = true;
                }
                break;
            case TsumeStatus::Limit:
                if (entry.limit_depth == kUnknown || remaining > entry.limit_depth) {
                    entry.limit_depth = static_cast<std::uint8_t>(remaining);
                    if (entry.mate_plies == kUnknown && (entry.flags & kFlagNoMate) == 0) {
                        entry.move = result.move;
                    }
                    changed = true;
                }
                break;
            default:
                return;
        }
        if (!changed) return;

        const std::uint64_t packed = pack_entry(entry);
        bucket.entries[target_idx].data.store(packed, std::memory_order_relaxed);
        bucket.entries[target_idx].key_xor_data.store(key ^ packed, std::memory_order_relaxed);
        if (duplicate_idx < kBucketSize) {
            bucket.entries[duplicate_idx].data.store(0, std::memory_order_relaxed);
            bucket.entries[duplicate_idx].key_xor_data.store(0, std::memory_order_relaxed);
        }

        if (replaced_empty) {
            if (parallel_mode) {
                ++added_entries;
            } else {
                ++owner->live_entries_;
                const std::size_t total_slots = bucket_count * kBucketSize;
                if (owner->live_entries_ * 2 > total_slots && bucket_count < kMaxBuckets) {
                    owner->grow_table(bucket_count * 2);
                    table = owner->table_.get();
                    bucket_count = owner->bucket_count_;
                }
            }
        }
    }

    CompactResult visit_parallel(int remaining, int ply, const MoveList& moves) {
        const bool attack = position.side_to_move() == attacker;
        std::array<CompactResult, MoveList::kCapacity> replies{};
        std::array<std::size_t, MoveList::kCapacity> pending{};
        std::size_t pending_count = 0;
        std::size_t limit_index = moves.size();

        for (std::size_t i = 0; i < moves.size(); ++i) {
            StateInfo st;
            position.do_move(moves[i], st);
            CompactResult cached;
            const bool hit = probe(position.position_key(), remaining - 1, cached);
            position.undo_move(moves[i]);
            if (hit) {
                replies[i] = cached;
                if (is_decisive_reply(attack, cached.status)) {
                    limit_index = i + 1;
                    break;
                }
            } else {
                pending[pending_count++] = i;
            }
        }

        if (pending_count == 1) {
            const std::size_t idx = pending[0];
            position.do_move(moves[idx], state_stack[static_cast<std::size_t>(ply)]);
            replies[idx] = visit(remaining - 1, ply + 1);
            position.undo_move(moves[idx]);
        } else if (pending_count >= 2) {
            const std::size_t num_workers = static_cast<std::size_t>(threads);
            if (!owner->team_ || owner->team_->size() != num_workers) {
                owner->team_ = std::make_unique<ParallelTeam>(num_workers);
            }
            if (owner->workers_.size() < num_workers + 1) {
                const std::size_t old_size = owner->workers_.size();
                owner->workers_.resize(num_workers + 1);
                for (std::size_t w = old_size; w < owner->workers_.size(); ++w) {
                    owner->workers_[w] = std::make_unique<Worker>();
                }
            }
            std::atomic_size_t cutoff{pending_count};
            const std::size_t active = std::min(num_workers, pending_count);
            for (std::size_t w = 0; w < active; ++w) {
                Worker& helper = *owner->workers_[w + 1];
                helper.owner = owner;
                helper.attacker = attacker;
                helper.stop = stop;
                helper.also_stop = also_stop;
                helper.deadline = deadline;
                helper.nodes = 0;
                helper.reported_nodes = 0;
                helper.node_limit = node_limit;
                helper.shared_nodes = shared_nodes;
                helper.shared_node_limit = shared_node_limit;
                helper.current_move_raw = nullptr;
                helper.excluded_root_moves = nullptr;
                helper.table = table;
                helper.bucket_count = bucket_count;
                helper.generation = generation;
                helper.parallel_mode = true;
                helper.added_entries = 0;
                helper.threads = 1;
                helper.root_cutoff = &cutoff;
                helper.root_index = 0;
            }

            owner->team_->run(pending_count, active, [&](std::size_t p_idx, std::size_t worker_idx) {
                if (p_idx > cutoff.load(std::memory_order_relaxed)) return;
                const std::size_t move_idx = pending[p_idx];
                Worker& helper = *owner->workers_[worker_idx + 1];
                helper.position = position;
                helper.root_index = p_idx;
                helper.position.do_move(moves[move_idx], helper.state_stack[static_cast<std::size_t>(ply)]);
                replies[move_idx] = helper.visit(remaining - 1, ply + 1);
                helper.position.undo_move(moves[move_idx]);
                helper.flush_live_nodes();
                if (is_decisive_reply(attack, replies[move_idx].status)) {
                    std::size_t previous = cutoff.load(std::memory_order_relaxed);
                    while (p_idx < previous && !cutoff.compare_exchange_weak(
                               previous, p_idx, std::memory_order_relaxed)) {}
                }
            });

            for (std::size_t w = 0; w < active; ++w) {
                Worker& helper = *owner->workers_[w + 1];
                nodes += helper.nodes;
                reported_nodes += helper.reported_nodes;
                owner->live_entries_ += helper.added_entries;
                helper.root_cutoff = nullptr;
                helper.table = nullptr;
                helper.bucket_count = 0;
            }
            const std::size_t total_slots = bucket_count * kBucketSize;
            if (owner->live_entries_ * 2 > total_slots && bucket_count < kMaxBuckets) {
                owner->grow_table(bucket_count * 2);
                table = owner->table_.get();
                bucket_count = owner->bucket_count_;
            }
        }

        if (stop_requested()) {
            return CompactResult{TsumeStatus::Cancelled, {}, 0};
        }

        CompactResult result{attack ? TsumeStatus::NoMate : TsumeStatus::Mate, {}, 0};
        bool had_abort = false;
        CompactResult first_abort{};
        for (std::size_t i = 0; i < limit_index; ++i) {
            const CompactResult& reply = replies[i];
            if (is_decisive_reply(attack, reply.status)) {
                return CompactResult{reply.status, moves[i], reply.plies + 1};
            }
            if (is_abort(reply.status)) {
                if (!had_abort) {
                    had_abort = true;
                    first_abort = reply;
                }
                continue;
            }
            if (!had_abort) {
                if (reply.status == TsumeStatus::Limit) {
                    result = CompactResult{TsumeStatus::Limit, moves[i], 0};
                } else if (!attack && result.status == TsumeStatus::Mate &&
                           reply.plies + 1 > result.plies) {
                    result = CompactResult{TsumeStatus::Mate, moves[i], reply.plies + 1};
                }
            }
        }
        return had_abort ? first_abort : result;
    }

    CompactResult visit(int remaining, int ply) {
        ++nodes;
        if (stop_requested()) {
            return CompactResult{TsumeStatus::Cancelled, {}, 0};
        }
        if (root_cutoff != nullptr && root_index > root_cutoff->load(std::memory_order_relaxed)) {
            return CompactResult{TsumeStatus::Cancelled, {}, 0};
        }
        if ((nodes & 127) == 0) {
            flush_live_nodes();
            if (node_limit_reached() || std::chrono::steady_clock::now() >= deadline) {
                return CompactResult{TsumeStatus::Timeout, {}, 0};
            }
        } else if (node_limit > 0 && nodes >= node_limit) {
            flush_live_nodes();
            return CompactResult{TsumeStatus::Timeout, {}, 0};
        }

        const bool attack = position.side_to_move() == attacker;
        if (!attack) {
            if (ply == 0 && !position.is_in_check(position.side_to_move())) {
                return CompactResult{TsumeStatus::NoMate, {}, 0};
            }
            if (remaining == 0) {
                return position.has_legal_move() ? CompactResult{TsumeStatus::Limit, {}, 0}
                                                 : CompactResult{TsumeStatus::Mate, {}, 0};
            }
        }

        const bool has_root_exclusions =
            ply == 0 && excluded_root_moves != nullptr && !excluded_root_moves->empty();
        const std::uint64_t key = position.position_key();
        CompactResult cached;
        if (!has_root_exclusions && probe(key, remaining, cached)) {
            return cached;
        }

        MoveList& moves = move_stack[static_cast<std::size_t>(ply)];
        if (attack) {
            movegen::generate_moves<GenType::Checks>(position, moves);
        } else {
            movegen::generate_moves<GenType::All>(position, moves);
        }
        if (has_root_exclusions) {
            MoveList filtered;
            for (const CompactMove mv : moves) {
                if (!is_excluded_root_move(mv)) filtered.push_back(mv);
            }
            moves = filtered;
        }
        if (moves.empty()) {
            const CompactResult result{attack ? TsumeStatus::NoMate : TsumeStatus::Mate, {}, 0};
            if (!has_root_exclusions) store(key, remaining, result);
            return result;
        }
        if (remaining == 0) {
            return CompactResult{TsumeStatus::Limit, {}, 0};
        }

        // 内層（ply > 0）の玉方応手順序付け: ルート決定性（ply == 0）には一切影響しない
        if (!attack && ply > 0) {
            if (!cached.move.is_none()) {
                for (std::size_t i = 1; i < moves.size(); ++i) {
                    if (moves[i] == cached.move) {
                        std::rotate(moves.begin(), moves.begin() + static_cast<std::ptrdiff_t>(i),
                                    moves.begin() + static_cast<std::ptrdiff_t>(i + 1));
                        break;
                    }
                }
            } else {
                // TT ヒントが無い場合は王手駒の非玉捕獲を先頭へ寄せ、高速に逃れ・深さ打ち切りを発見する
                const Bitboard checkers = position.state()->checkers;
                if (position.state()->checkers_valid && checkers.any() && !checkers.more_than_one()) {
                    const int checker_sq = checkers.lsb();
                    for (std::size_t i = 1; i < moves.size(); ++i) {
                        const CompactMove mv = moves[i];
                        if (!mv.is_drop() && mv.to() == checker_sq && mv.piece() != PieceType::King) {
                            std::rotate(moves.begin(), moves.begin() + static_cast<std::ptrdiff_t>(i),
                                        moves.begin() + static_cast<std::ptrdiff_t>(i + 1));
                            break;
                        }
                    }
                }
            }
        }

        if (threads > 1 && (ply == 0 || (ply == 1 && attack)) && remaining >= 3 &&
            moves.size() >= (attack ? 2U : 4U) && (nodes >= 512 || moves.size() >= 24)) {
            const CompactResult result = visit_parallel(remaining, ply, moves);
            if (!has_root_exclusions && !is_abort(result.status)) store(key, remaining, result);
            return result;
        }

        CompactResult result{attack ? TsumeStatus::NoMate : TsumeStatus::Mate, {}, 0};
        for (const CompactMove move : moves) {
            if (ply == 0 && current_move_raw != nullptr) {
                current_move_raw->store(move.raw(), std::memory_order_relaxed);
            }
            position.do_move(move, state_stack[static_cast<std::size_t>(ply)]);
            const CompactResult reply = visit(remaining - 1, ply + 1);
            position.undo_move(move);
            if (accumulate_reply(attack, move, reply, result)) break;
        }
        if (!has_root_exclusions && !is_abort(result.status)) store(key, remaining, result);
        return result;
    }
};

TsumeSearch::TsumeSearch() = default;
TsumeSearch::~TsumeSearch() = default;
TsumeSearch::TsumeSearch(TsumeSearch&&) noexcept = default;
TsumeSearch& TsumeSearch::operator=(TsumeSearch&&) noexcept = default;

std::uint64_t TsumeSearch::pack_entry(const Entry& entry) noexcept {
    return static_cast<std::uint64_t>(entry.move.raw() & 0xFFFFFU) |
           (static_cast<std::uint64_t>(entry.generation) << 20) |
           (static_cast<std::uint64_t>(entry.mate_plies) << 36) |
           (static_cast<std::uint64_t>(entry.limit_depth) << 44) |
           (static_cast<std::uint64_t>(entry.flags) << 52);
}

TsumeSearch::Entry TsumeSearch::unpack_entry(std::uint64_t key, std::uint64_t data) noexcept {
    Entry entry;
    entry.key = key;
    entry.move = CompactMove(static_cast<std::uint32_t>(data & 0xFFFFFULL));
    entry.generation = static_cast<std::uint16_t>((data >> 20) & 0xFFFFULL);
    entry.mate_plies = static_cast<std::uint8_t>((data >> 36) & 0xFFULL);
    entry.limit_depth = static_cast<std::uint8_t>((data >> 44) & 0xFFULL);
    entry.flags = static_cast<std::uint8_t>((data >> 52) & 0xFFULL);
    return entry;
}

void TsumeSearch::new_generation() {
    live_entries_ = 0;
    if (++generation_ == 0) {
        for (std::size_t b = 0; b < bucket_count_; ++b) {
            for (std::size_t i = 0; i < kBucketSize; ++i) {
                table_[b].entries[i].key_xor_data.store(0, std::memory_order_relaxed);
                table_[b].entries[i].data.store(0, std::memory_order_relaxed);
            }
        }
        generation_ = 1;
    }
}

void TsumeSearch::insert_entry(const Entry& entry) {
    Bucket& bucket = table_[entry.key & (bucket_count_ - 1)];
    std::size_t victim = 0;
    int victim_value = 0x7FFFFFFF;
    for (std::size_t i = 0; i < kBucketSize; ++i) {
        const std::uint64_t cur_data = bucket.entries[i].data.load(std::memory_order_relaxed);
        const std::uint64_t cur_key_xor =
            bucket.entries[i].key_xor_data.load(std::memory_order_relaxed);
        const std::uint64_t cur_key = cur_key_xor ^ cur_data;
        const Entry cur = unpack_entry(cur_key, cur_data);
        if (cur.generation == generation_ && cur_key == entry.key) {
            victim = i;
            victim_value = 0;
            break;
        }
        int value = -1;
        if (cur.generation == generation_) {
            value = (cur.mate_plies != kUnknown || (cur.flags & kFlagNoMate) != 0)
                        ? 1000
                        : (cur.limit_depth == kUnknown ? 0 : cur.limit_depth + 1);
        }
        if (value < victim_value) {
            victim_value = value;
            victim = i;
        }
    }
    if (victim_value < 0) ++live_entries_;
    const std::uint64_t packed = pack_entry(entry);
    bucket.entries[victim].data.store(packed, std::memory_order_relaxed);
    bucket.entries[victim].key_xor_data.store(entry.key ^ packed, std::memory_order_relaxed);
}

void TsumeSearch::grow_table(std::size_t new_buckets) {
    new_buckets = std::min(new_buckets, kMaxBuckets);
    if (new_buckets <= bucket_count_) return;
    // OOM 時に既存表を破壊しないよう先に新バッファを確保してから置換する（強い例外保証・M7）
    std::unique_ptr<Bucket[]> next_table;
    try {
        next_table = std::make_unique<Bucket[]>(new_buckets);
    } catch (const std::bad_alloc&) {
        return;
    }
    std::unique_ptr<Bucket[]> old = std::move(table_);
    const std::size_t old_buckets = bucket_count_;
    table_ = std::move(next_table);
    bucket_count_ = new_buckets;
    live_entries_ = 0;
    for (std::size_t b = 0; b < old_buckets; ++b) {
        for (std::size_t i = 0; i < kBucketSize; ++i) {
            const std::uint64_t cur_data = old[b].entries[i].data.load(std::memory_order_relaxed);
            const std::uint64_t cur_key_xor =
                old[b].entries[i].key_xor_data.load(std::memory_order_relaxed);
            const std::uint64_t cur_key = cur_key_xor ^ cur_data;
            const Entry cur = unpack_entry(cur_key, cur_data);
            if (cur.generation == generation_) {
                insert_entry(cur);
            }
        }
    }
}

void TsumeSearch::prepare_table(Color attacker) {
    if (!table_) {
        table_ = std::make_unique<Bucket[]>(kInitialBuckets);
        bucket_count_ = kInitialBuckets;
        table_attacker_ = attacker;
        live_entries_ = 0;
    } else if (table_attacker_ != attacker) {
        table_attacker_ = attacker;
        new_generation();
    }
}

const char* tsume_status_text(TsumeStatus status) noexcept {
    switch (status) {
        case TsumeStatus::Mate: return "mate";
        case TsumeStatus::NoMate: return "nomate";
        case TsumeStatus::Limit: return "depthlimit";
        case TsumeStatus::Timeout: return "timeout";
        case TsumeStatus::Cancelled: return "cancelled";
    }
    return "unknown";
}

TsumeResult TsumeSearch::solve(const Position& position, Color attacker, int max_plies,
                               int time_limit_ms, const std::atomic_bool& stop, int threads,
                               const std::atomic_bool* also_stop,
                               const TsumeRunOptions& options) {
    prepare_table(attacker);
    max_plies = std::clamp(max_plies, 0, kMaxPlies);
    const int use_threads = std::clamp(threads, 1, 128);
    const auto deadline = time_limit_ms == 0
                              ? std::chrono::steady_clock::time_point::max()
                              : std::chrono::steady_clock::now() +
                                    std::chrono::milliseconds(std::max(1, time_limit_ms));

    std::vector<CompactMove> excluded_compact;
    if (options.excluded_root_moves != nullptr && !options.excluded_root_moves->empty()) {
        excluded_compact.reserve(options.excluded_root_moves->size());
        for (const Move& mv : *options.excluded_root_moves) {
            const CompactMove cm = CompactMove::from_move(mv);
            if (!cm.is_none()) excluded_compact.push_back(cm);
        }
    }

    if (workers_.empty()) {
        workers_.push_back(std::make_unique<Worker>());
    }
    Worker& main = *workers_[0];
    main.owner = this;
    main.position = position;
    main.attacker = attacker;
    main.stop = &stop;
    main.also_stop = also_stop;
    main.deadline = deadline;
    main.nodes = 0;
    main.reported_nodes = 0;
    main.node_limit = options.node_limit;
    main.shared_nodes = options.shared_nodes;
    main.shared_node_limit = options.shared_node_limit;
    main.current_move_raw = options.current_move_raw;
    main.excluded_root_moves = excluded_compact.empty() ? nullptr : &excluded_compact;
    main.table = table_.get();
    main.bucket_count = bucket_count_;
    main.generation = generation_;
    main.parallel_mode = false;
    main.added_entries = 0;
    main.threads = use_threads;
    main.root_cutoff = nullptr;
    main.root_index = 0;

    CompactResult best;
    const int first = position.side_to_move() == attacker ? 1 : 0;
    for (int depth = first; depth <= max_plies; depth += 2) {
        if (options.progress_depth != nullptr) {
            options.progress_depth->store(depth, std::memory_order_relaxed);
        }
        best = main.visit(depth, 0);
        if (best.status != TsumeStatus::Limit) break;
    }
    main.flush_live_nodes();
    return TsumeResult{best.status, best.move.to_move(), best.plies, main.nodes};
}

bool TsumeSearch::reconstruct_line(const Position& position, Color attacker,
                                   const TsumeResult& first_result,
                                   bool timed, std::chrono::steady_clock::time_point deadline,
                                   const std::atomic_bool& stop, int threads,
                                   const std::atomic_bool* also_stop,
                                   const TsumeRunOptions& options,
                                   std::vector<Move>& line_out,
                                   std::uint64_t& extra_nodes_out) {
    line_out.clear();
    Position work = position;
    std::deque<StateInfo> line_states;
    TsumeRunOptions step_opts = options;
    step_opts.excluded_root_moves = nullptr;

    TsumeResult res = first_result;
    while (res.status == TsumeStatus::Mate && res.plies > 0) {
        if (!res.move.is_valid()) return false;
        const CompactMove cm = CompactMove::from_move(res.move);
        if (!work.is_legal_move(cm)) return false;
        work.do_move(cm, line_states.emplace_back());
        line_out.push_back(res.move);

        int millis = 0;
        if (timed) {
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 deadline - std::chrono::steady_clock::now())
                                 .count();
            if (rem <= 0) return false;
            millis = static_cast<int>(rem);
        }
        res = solve(work, attacker, res.plies - 1, millis, stop, threads, also_stop, step_opts);
        extra_nodes_out += res.nodes;
    }
    return res.status == TsumeStatus::Mate && res.plies == 0;
}

}  // namespace shogi

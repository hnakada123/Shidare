#include "tsume.h"

#include <algorithm>

namespace shogi {

namespace {

constexpr std::uint16_t kMoveValid = 1U << 15;
constexpr std::uint16_t kMovePromote = 1U << 14;
constexpr int kDropFromBase = kSquareCount;  // 打つ手は from 欄に 81 + 駒種を入れる

bool is_abort(TsumeStatus status) {
    return status == TsumeStatus::Timeout || status == TsumeStatus::Cancelled;
}

bool is_decisive_reply(bool attack, TsumeStatus status) {
    return status == (attack ? TsumeStatus::Mate : TsumeStatus::NoMate);
}

// 候補順に集約し、結論または中断が確定したら true を返す。
// 逐次探索と並列探索で、打ち切り・逃れ・最長抵抗の選択規則を共有する。
bool accumulate_reply(bool attack, const Move& move, const TsumeResult& reply,
                      TsumeResult& result) {
    if (is_abort(reply.status)) {
        result = reply;
        return true;
    }
    if (is_decisive_reply(attack, reply.status)) {
        result = TsumeResult{reply.status, move, reply.plies + 1, 0};
        return true;
    }
    if (reply.status == TsumeStatus::Limit) {
        result = TsumeResult{TsumeStatus::Limit, move, 0, 0};
    } else if (!attack && result.status == TsumeStatus::Mate && reply.plies + 1 > result.plies) {
        // 玉方は詰みまでの手数が最も長い応手を選ぶ。
        result = TsumeResult{TsumeStatus::Mate, move, reply.plies + 1, 0};
    }
    return false;
}

}  // namespace

TsumeSearch::TsumeSearch() = default;

std::uint64_t TsumeSearch::pack_entry(const Entry& entry) {
    return static_cast<std::uint64_t>(entry.move) |
           (static_cast<std::uint64_t>(entry.generation) << 16) |
           (static_cast<std::uint64_t>(entry.mate_plies) << 32) |
           (static_cast<std::uint64_t>(entry.limit_depth) << 40) |
           (static_cast<std::uint64_t>(entry.flags) << 48);
}

TsumeSearch::Entry TsumeSearch::unpack_entry(std::uint64_t key, std::uint64_t data) {
    Entry entry;
    entry.key = key;
    entry.move = static_cast<std::uint16_t>(data & 0xFFFFULL);
    entry.generation = static_cast<std::uint16_t>((data >> 16) & 0xFFFFULL);
    entry.mate_plies = static_cast<std::uint8_t>((data >> 32) & 0xFFULL);
    entry.limit_depth = static_cast<std::uint8_t>((data >> 40) & 0xFFULL);
    entry.flags = static_cast<std::uint8_t>((data >> 48) & 0xFFULL);
    return entry;
}

std::uint16_t TsumeSearch::pack_move(const Move& move) {
    if (!move.is_valid()) {
        return 0;
    }
    const int from = move.drop ? kDropFromBase + static_cast<int>(move.piece) : move.from;
    return static_cast<std::uint16_t>(kMoveValid | (move.promote ? kMovePromote : 0U) |
                                      static_cast<unsigned>(from << 7) |
                                      static_cast<unsigned>(move.to));
}

Move TsumeSearch::unpack_move(std::uint16_t packed, const Position& position) {
    if ((packed & kMoveValid) == 0) {
        return Move{};
    }
    Move move;
    move.to = packed & 0x7F;
    const int from = (packed >> 7) & 0x7F;
    move.promote = (packed & kMovePromote) != 0;
    if (move.to >= kSquareCount) {
        return Move{};
    }
    if (from >= kDropFromBase) {
        const int piece = from - kDropFromBase;
        if (piece <= 0 || piece >= kHandPieceKinds) {
            return Move{};
        }
        move.drop = true;
        move.from = -1;
        move.piece = static_cast<PieceType>(piece);
    } else if (from < kSquareCount) {
        move.from = from;
        move.piece = piece_type(position.piece_at(from));
    } else {
        return Move{};
    }
    return move;
}

void TsumeSearch::new_generation() {
    live_entries_ = 0;
    if (++generation_ == 0) {
        // 世代番号が一周したら全消去してやり直す
        for (std::size_t i = 0; i < table_size_; ++i) {
            table_[i].key_xor_data.store(0, std::memory_order_relaxed);
            table_[i].data.store(0, std::memory_order_relaxed);
        }
        generation_ = 1;
    }
}

void TsumeSearch::insert_entry(const Entry& entry) {
    const std::size_t buckets = table_size_ / kBucketSize;
    AtomicEntry* bucket = &table_[(entry.key & (buckets - 1)) * kBucketSize];
    AtomicEntry* victim = &bucket[0];
    int victim_value = 0x7FFFFFFF;
    for (std::size_t i = 0; i < kBucketSize; ++i) {
        const std::uint64_t cur_data = bucket[i].data.load(std::memory_order_relaxed);
        const std::uint64_t cur_key_xor = bucket[i].key_xor_data.load(std::memory_order_relaxed);
        const std::uint64_t cur_key = cur_key_xor ^ cur_data;
        const Entry cur = unpack_entry(cur_key, cur_data);
        if (cur.generation == generation_ && cur_key == entry.key) {
            victim = &bucket[i];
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
            victim = &bucket[i];
        }
    }
    if (victim_value < 0) {
        ++live_entries_;
    }
    const std::uint64_t packed = pack_entry(entry);
    victim->data.store(packed, std::memory_order_relaxed);
    victim->key_xor_data.store(entry.key ^ packed, std::memory_order_relaxed);
}

void TsumeSearch::grow_table(std::size_t new_size) {
    new_size = std::min(new_size, kMaxTableSize);
    if (new_size <= table_size_) {
        return;
    }
    std::unique_ptr<AtomicEntry[]> old = std::move(owned_table_);
    const std::size_t old_size = table_size_;
    owned_table_ = std::make_unique<AtomicEntry[]>(new_size);
    table_ = owned_table_.get();
    table_size_ = new_size;
    live_entries_ = 0;
    for (std::size_t i = 0; i < old_size; ++i) {
        const std::uint64_t cur_data = old[i].data.load(std::memory_order_relaxed);
        const std::uint64_t cur_key_xor = old[i].key_xor_data.load(std::memory_order_relaxed);
        const std::uint64_t cur_key = cur_key_xor ^ cur_data;
        const Entry cur = unpack_entry(cur_key, cur_data);
        if (cur.generation == generation_) {
            insert_entry(cur);
        }
    }
}

bool TsumeSearch::probe(std::uint64_t key, int remaining, TsumeResult& result) const {
    const std::size_t buckets = table_size_ / kBucketSize;
    const AtomicEntry* bucket = &table_[(key & (buckets - 1)) * kBucketSize];
    for (std::size_t i = 0; i < kBucketSize; ++i) {
        const std::uint64_t data = bucket[i].data.load(std::memory_order_relaxed);
        const std::uint64_t key_xor = bucket[i].key_xor_data.load(std::memory_order_relaxed);
        if ((key_xor ^ data) != key) {
            continue;
        }
        const Entry entry = unpack_entry(key, data);
        if (entry.generation != generation_) {
            continue;
        }
        if ((entry.flags & kFlagNoMate) != 0) {
            result = TsumeResult{TsumeStatus::NoMate, unpack_move(entry.move, position_), 0, 0};
            return true;
        }
        if (entry.mate_plies != kUnknown && entry.mate_plies <= remaining) {
            result = TsumeResult{TsumeStatus::Mate, unpack_move(entry.move, position_),
                                 entry.mate_plies, 0};
            return true;
        }
        if (entry.limit_depth != kUnknown && entry.limit_depth >= remaining) {
            result = TsumeResult{TsumeStatus::Limit, unpack_move(entry.move, position_), 0, 0};
            return true;
        }
        // The shallow result cannot settle this node, but its move is still useful
        // for finding a forcing continuation or a defense before other candidates.
        result.move = unpack_move(entry.move, position_);
        return false;
    }
    return false;
}

void TsumeSearch::store(std::uint64_t key, int remaining, const TsumeResult& result) {
    const std::size_t buckets = table_size_ / kBucketSize;
    AtomicEntry* bucket = &table_[(key & (buckets - 1)) * kBucketSize];
    AtomicEntry* target = &bucket[0];
    Entry entry;
    bool found = false;
    bool replaced_empty = false;
    int victim_value = 0x7FFFFFFF;

    for (std::size_t i = 0; i < kBucketSize; ++i) {
        const std::uint64_t cur_data = bucket[i].data.load(std::memory_order_relaxed);
        const std::uint64_t cur_key_xor = bucket[i].key_xor_data.load(std::memory_order_relaxed);
        const std::uint64_t cur_key = cur_key_xor ^ cur_data;
        const Entry cur = unpack_entry(cur_key, cur_data);
        if (cur.generation == generation_ && cur_key == key) {
            target = &bucket[i];
            entry = cur;
            found = true;
            replaced_empty = false;
            break;
        }
        // 空きは最優先、次に証明を持たない浅い深さ打ち切りのエントリから置き換える
        int value = -1;
        if (cur.generation == generation_) {
            value = (cur.mate_plies != kUnknown || (cur.flags & kFlagNoMate) != 0)
                        ? 1000
                        : (cur.limit_depth == kUnknown ? 0 : cur.limit_depth + 1);
        }
        if (value < victim_value) {
            victim_value = value;
            target = &bucket[i];
            replaced_empty = (value < 0);
        }
    }

    if (!found) {
        entry = Entry{};
        entry.key = key;
        entry.generation = generation_;
        entry.mate_plies = kUnknown;
        entry.limit_depth = kUnknown;
    }

    bool changed = !found;
    switch (result.status) {
        case TsumeStatus::Mate:
            if (entry.mate_plies == kUnknown || result.plies < entry.mate_plies) {
                entry.mate_plies = static_cast<std::uint8_t>(result.plies);
                entry.move = pack_move(result.move);
                changed = true;
            }
            break;
        case TsumeStatus::NoMate:
            if ((entry.flags & kFlagNoMate) == 0 || entry.move == 0) {
                entry.flags = static_cast<std::uint8_t>(entry.flags | kFlagNoMate);
                entry.move = pack_move(result.move);
                changed = true;
            }
            break;
        case TsumeStatus::Limit:
            if (entry.limit_depth == kUnknown || remaining > entry.limit_depth) {
                entry.limit_depth = static_cast<std::uint8_t>(remaining);
                if (entry.mate_plies == kUnknown && (entry.flags & kFlagNoMate) == 0) {
                    entry.move = pack_move(result.move);
                }
                changed = true;
            }
            break;
        default:
            return;
    }
    if (!changed) {
        return;
    }

    const std::uint64_t packed = pack_entry(entry);
    target->data.store(packed, std::memory_order_relaxed);
    target->key_xor_data.store(key ^ packed, std::memory_order_relaxed);

    if (replaced_empty) {
        if (shared_table_) {
            ++added_entries_;
        } else {
            ++live_entries_;
            if (live_entries_ * 2 > table_size_ && table_size_ < kMaxTableSize) {
                grow_table(table_size_ * 2);
            }
        }
    }
}

void TsumeSearch::prepare(Color attacker, const std::atomic_bool& stop,
                          const std::atomic_bool* also_stop,
                          std::chrono::steady_clock::time_point deadline) {
    attacker_ = attacker;
    stop_ = &stop;
    also_stop_ = also_stop;
    nodes_ = 0;
    reported_nodes_ = 0;
    added_entries_ = 0;
    deadline_ = deadline;
    root_cutoff_ = nullptr;
    shared_table_ = false;
    if (!owned_table_) {
        owned_table_ = std::make_unique<AtomicEntry[]>(kInitialTableSize);
        table_ = owned_table_.get();
        table_size_ = kInitialTableSize;
        table_attacker_ = attacker;
        live_entries_ = 0;
    } else {
        table_ = owned_table_.get();
        if (table_attacker_ != attacker) {
            // 証明は攻方が同じ間だけ有効なので、攻方が変わったら世代を進めて捨てる
            table_attacker_ = attacker;
            new_generation();
        }
    }
}

void TsumeSearch::prepare_worker(Color attacker, const std::atomic_bool& stop,
                                 const std::atomic_bool* also_stop,
                                 std::chrono::steady_clock::time_point deadline,
                                 AtomicEntry* shared_table, std::size_t table_size,
                                 std::uint16_t generation, std::uint64_t node_limit,
                                 std::atomic<std::uint64_t>* shared_nodes,
                                 std::uint64_t shared_node_limit) {
    attacker_ = attacker;
    stop_ = &stop;
    also_stop_ = also_stop;
    nodes_ = 0;
    reported_nodes_ = 0;
    node_limit_ = node_limit;
    shared_nodes_ = shared_nodes;
    shared_node_limit_ = shared_node_limit;
    progress_depth_ = nullptr;
    current_move_packed_ = nullptr;
    excluded_root_moves_ = nullptr;
    added_entries_ = 0;
    deadline_ = deadline;
    root_cutoff_ = nullptr;
    table_ = shared_table;
    table_size_ = table_size;
    generation_ = generation;
    shared_table_ = true;
    threads_ = 1;
}

void TsumeSearch::flush_live_nodes() {
    if (!shared_nodes_) return;
    if (nodes_ > reported_nodes_) {
        shared_nodes_->fetch_add(nodes_ - reported_nodes_, std::memory_order_relaxed);
        reported_nodes_ = nodes_;
    }
}

bool TsumeSearch::node_limit_reached() const {
    if (node_limit_ > 0 && nodes_ >= node_limit_) return true;
    if (shared_nodes_ != nullptr && shared_node_limit_ > 0 &&
        shared_nodes_->load(std::memory_order_relaxed) >= shared_node_limit_) {
        return true;
    }
    return false;
}

bool TsumeSearch::is_excluded_root_move(const Move& move) const {
    if (!excluded_root_moves_ || excluded_root_moves_->empty()) return false;
    const std::uint16_t packed = pack_move(move);
    for (const Move& ex : *excluded_root_moves_) {
        if (pack_move(ex) == packed) return true;
    }
    return false;
}

TsumeResult TsumeSearch::solve(const Position& position, Color attacker, int max_plies,
                              int time_limit_ms, const std::atomic_bool& stop, int threads,
                              const std::atomic_bool* also_stop) {
    prepare(attacker, stop, also_stop,
            time_limit_ms == 0 ? std::chrono::steady_clock::time_point::max()
                               : std::chrono::steady_clock::now() +
                                     std::chrono::milliseconds(std::max(1, time_limit_ms)));
    max_plies = std::clamp(max_plies, 0, kMaxPlies);
    threads_ = std::clamp(threads, 1, 128);
    position_ = position;

    TsumeResult result;
    const int first = position_.side_to_move() == attacker ? 1 : 0;
    for (int depth = first; depth <= max_plies; depth += 2) {
        if (progress_depth_) progress_depth_->store(depth, std::memory_order_relaxed);
        result = visit(depth, 0);
        if (result.status != TsumeStatus::Limit) break;
    }
    flush_live_nodes();
    result.nodes = nodes_;
    return result;
}

TsumeResult TsumeSearch::visit_parallel(int remaining, int ply, const std::vector<Move>& moves) {
    const bool attack = position_.side_to_move() == attacker_;
    std::vector<TsumeResult> replies(moves.size());
    std::vector<std::size_t> pending;
    pending.reserve(moves.size());
    std::size_t limit_index = moves.size();

    // 既に置換表で確定した候補を除外し、未確定の手だけを探索対象にする。
    // 玉方の合駒などが浅い反復で確定した後に深い反復で再探索されるのを防ぐ。
    for (std::size_t i = 0; i < moves.size(); ++i) {
        MoveUndo undo;
        position_.make_move(moves[i], undo);
        TsumeResult cached;
        const bool hit = probe(position_.position_key(), remaining - 1, cached);
        position_.unmake_move(moves[i], undo);
        if (hit) {
            replies[i] = cached;
            if (is_decisive_reply(attack, cached.status)) {
                limit_index = i + 1;
                break;
            }
        } else {
            pending.push_back(i);
        }
    }

    if (pending.size() == 1) {
        // 未確定が 1 手だけなら親がそのまま降り、次の手番（ply == 1 の攻方王手など）で並列化する。
        const std::size_t idx = pending[0];
        MoveUndo undo;
        position_.make_move(moves[idx], undo);
        replies[idx] = visit(remaining - 1, ply + 1);
        position_.unmake_move(moves[idx], undo);
    } else if (pending.size() >= 2) {
        // 並列探索中はテーブルを拡張しないため、事前に十分な容量を確保する。
        if (table_size_ < kParallelMinTableSize) {
            grow_table(kParallelMinTableSize);
        }
        if (!team_ || team_->size() != static_cast<std::size_t>(threads_)) {
            team_ = std::make_unique<ParallelTeam>(threads_);
            workers_.resize(static_cast<std::size_t>(threads_));
        }
        std::atomic_size_t cutoff{pending.size()};
        for (TsumeSearch& worker : workers_) {
            worker.prepare_worker(attacker_, *stop_, also_stop_, deadline_, table_, table_size_,
                                  generation_, node_limit_, shared_nodes_, shared_node_limit_);
        }
        team_->run(pending.size(), [&](std::size_t p_idx, std::size_t worker_index) {
            if (p_idx > cutoff.load(std::memory_order_relaxed)) return;
            const std::size_t move_idx = pending[p_idx];
            TsumeSearch& worker = workers_[worker_index];
            worker.position_ = position_;
            worker.root_cutoff_ = &cutoff;
            worker.root_index_ = p_idx;
            MoveUndo undo;
            worker.position_.make_move(moves[move_idx], undo);
            replies[move_idx] = worker.visit(remaining - 1, ply + 1);
            worker.flush_live_nodes();
            if (is_decisive_reply(attack, replies[move_idx].status)) {
                std::size_t previous = cutoff.load(std::memory_order_relaxed);
                while (p_idx < previous && !cutoff.compare_exchange_weak(
                           previous, p_idx, std::memory_order_relaxed)) {}
            }
        });
        for (TsumeSearch& worker : workers_) {
            nodes_ += worker.nodes_;
            reported_nodes_ += worker.reported_nodes_;
            live_entries_ += worker.added_entries_;
            worker.root_cutoff_ = nullptr;
            worker.table_ = nullptr;
            worker.table_size_ = 0;
        }
        if (live_entries_ * 2 > table_size_ && table_size_ < kMaxTableSize) {
            grow_table(table_size_ * 2);
        }
    }

    if (stop_requested()) {
        return TsumeResult{TsumeStatus::Cancelled, {}, 0, 0};
    }

    // 元の候補順で集約する。先着順にすると最善手の選択が不安定になる。
    // ただし時間切れの前に後続の候補で確定結果（詰み／逃れ）が見つかっていればそれを優先する。
    TsumeResult result{attack ? TsumeStatus::NoMate : TsumeStatus::Mate, {}, 0, 0};
    bool had_abort = false;
    TsumeResult first_abort{};
    for (std::size_t i = 0; i < limit_index; ++i) {
        const TsumeResult& reply = replies[i];
        if (is_decisive_reply(attack, reply.status)) {
            return TsumeResult{reply.status, moves[i], reply.plies + 1, 0};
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
                result = TsumeResult{TsumeStatus::Limit, moves[i], 0, 0};
            } else if (!attack && result.status == TsumeStatus::Mate &&
                       reply.plies + 1 > result.plies) {
                result = TsumeResult{TsumeStatus::Mate, moves[i], reply.plies + 1, 0};
            }
        }
    }
    return had_abort ? first_abort : result;
}

TsumeResult TsumeSearch::visit(int remaining, int ply) {
    ++nodes_;
    if (stop_requested()) {
        return TsumeResult{TsumeStatus::Cancelled, {}, 0, 0};
    }
    if (root_cutoff_ != nullptr && root_index_ > root_cutoff_->load(std::memory_order_relaxed)) {
        return TsumeResult{TsumeStatus::Cancelled, {}, 0, 0};
    }
    if ((nodes_ & 127) == 0) {
        flush_live_nodes();
        if (node_limit_reached() || std::chrono::steady_clock::now() >= deadline_) {
            return TsumeResult{TsumeStatus::Timeout, {}, 0, 0};
        }
    } else if (node_limit_ > 0 && nodes_ >= node_limit_) {
        flush_live_nodes();
        return TsumeResult{TsumeStatus::Timeout, {}, 0, 0};
    }

    const bool attack = position_.side_to_move() == attacker_;
    if (!attack) {
        // 根以外の玉方局面は直前の王手で必ず王手がかかっている
        if (ply == 0 && !position_.is_in_check(position_.side_to_move())) {
            return TsumeResult{TsumeStatus::NoMate, {}, 0, 0};
        }
        if (remaining == 0) {
            return position_.has_legal_move() ? TsumeResult{TsumeStatus::Limit, {}, 0, 0}
                                              : TsumeResult{TsumeStatus::Mate, {}, 0, 0};
        }
    }

    const bool has_root_exclusions =
        ply == 0 && excluded_root_moves_ != nullptr && !excluded_root_moves_->empty();
    const std::uint64_t key = position_.position_key();
    TsumeResult cached;
    if (!has_root_exclusions && probe(key, remaining, cached)) {
        return cached;
    }

    std::vector<Move>& moves = move_stack_[static_cast<std::size_t>(ply)];
    if (attack) {
        position_.generate_checking_moves(moves);
    } else {
        position_.generate_legal_moves(moves);
    }
    if (has_root_exclusions) {
        moves.erase(std::remove_if(moves.begin(), moves.end(),
                                   [this](const Move& move) { return is_excluded_root_move(move); }),
                    moves.end());
    }
    if (moves.empty()) {
        const TsumeResult result{attack ? TsumeStatus::NoMate : TsumeStatus::Mate, {}, 0, 0};
        if (!has_root_exclusions) store(key, remaining, result);
        return result;
    }
    if (remaining == 0) {
        return TsumeResult{TsumeStatus::Limit, {}, 0, 0};
    }
    if (!attack && ply > 0 && cached.move.is_valid()) {
        const auto preferred = std::find_if(moves.begin(), moves.end(), [&](const Move& move) {
            return pack_move(move) == pack_move(cached.move);
        });
        if (preferred != moves.end()) std::rotate(moves.begin(), preferred, preferred + 1);
    }

    // 小さい木は逐次処理。玉方の応手が少ない場合は次の攻方の王手で分割する。
    if (threads_ > 1 && (ply == 0 || (ply == 1 && attack)) && remaining >= 3 &&
        moves.size() >= (attack ? 2U : 4U) && (nodes_ >= 512 || moves.size() >= 24)) {
        const TsumeResult result = visit_parallel(remaining, ply, moves);
        if (!has_root_exclusions && !is_abort(result.status)) store(key, remaining, result);
        return result;
    }

    TsumeResult result{attack ? TsumeStatus::NoMate : TsumeStatus::Mate, {}, 0, 0};
    for (const Move& move : moves) {
        if (ply == 0 && current_move_packed_) {
            current_move_packed_->store(pack_move(move), std::memory_order_relaxed);
        }
        MoveUndo undo;
        position_.make_move(move, undo);
        const TsumeResult reply = visit(remaining - 1, ply + 1);
        position_.unmake_move(move, undo);
        if (accumulate_reply(attack, move, reply, result)) break;
    }
    if (!has_root_exclusions && !is_abort(result.status)) store(key, remaining, result);
    return result;
}

}  // namespace shogi

// df-pn 探索コア（フラット単一アリーナ・RAII フレームスタック・シャード共有ストア対応）の実装。

#include "tsume_dfpn_core.h"

#include "attacks.h"
#include "movegen.h"
#include "tsume_dominance.h"
#include "tsume_ordering.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <utility>

namespace shogi::tsume_internal {

namespace {

using tsume_proof::Dependencies;
using tsume_proof::Disproof;
using tsume_proof::Hand;
using tsume_proof::kAssumedLength;
using tsume_proof::kInfinite;
using tsume_proof::kMaxDepth;
using tsume_proof::kNoLength;
using tsume_proof::kRefutedAlways;
using tsume_proof::kUnlimited;
using tsume_proof::Numbers;
using tsume_proof::Proof;
using tsume_proof::Refutation;
using tsume_proof::saturated;
using tsume_proof::Site;
using tsume_proof::Verdict;

constexpr std::uint32_t kDropWeight = 4;
constexpr std::uint32_t kMaxFinite = kInfinite - 1;  // 有限 pn/dn 飽和上限（kInfinite との混同を防止）
constexpr std::size_t kEagerLastChecks = 8;

const Dependencies kEmptyDeps{};

inline int sacrifice_penalty(PieceType pt) noexcept {
    switch (pt) {
        case PieceType::Rook:
        case PieceType::Dragon:
        case PieceType::Bishop:
        case PieceType::Horse:
            return 3;
        case PieceType::Gold:
        case PieceType::Silver:
        case PieceType::ProPawn:
        case PieceType::ProLance:
        case PieceType::ProKnight:
        case PieceType::ProSilver:
            return 2;
        default:
            return 1;
    }
}

std::uint64_t tie_hash(std::uint64_t key, std::uint64_t seed) noexcept {
    std::uint64_t x = key ^ seed;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

std::uint64_t child_selection_cost(const ChildNode& child, bool attack, Numbers limit,
                                   const DfpnConfig& config,
                                   const tsume_proof::CongestionTable* congestion,
                                   bool use_pigou) noexcept {
    const std::uint32_t value = attack ? child.numbers.pn : child.numbers.dn;
    if (!use_pigou) return value;
    const std::uint32_t limit_val = attack ? limit.pn : limit.dn;
    if (value >= limit_val) {
        return (std::uint64_t{1} << 62) + value;
    }
    if (value > 0 && value < kInfinite) {
        if (const std::uint32_t active = congestion->load(child.key); active > 0) {
            return std::uint64_t{value} * (1ULL + std::uint64_t{active} * config.pigou_mult) +
                   std::uint64_t{active} * config.pigou_add;
        }
    }
    return value;
}

// 任意の早期 return / 例外時に pos_・on_path・congestion・アリーナを確実に巻き戻す RAII フレームスタック
class SearchFrameStack {
public:
    SearchFrameStack(Position& pos, tsume_proof::PathTable& on_path,
                     tsume_proof::CongestionTable* congestion, DfpnWorkspace& ws) noexcept
        : pos_(pos), on_path_(on_path), congestion_(congestion), ws_(ws) {
        ws_.reset_for_run();
    }

    ~SearchFrameStack() { unwind_all(); }

    SearchFrameStack(const SearchFrameStack&) = delete;
    SearchFrameStack& operator=(const SearchFrameStack&) = delete;

    bool empty() const noexcept { return ws_.frames.empty(); }
    VisitFrame& top() noexcept { return ws_.frames.back(); }

    void push_frame(const VisitFrame& frame) {
        // frames と on_path_ の同期が例外時に壊れないよう予約・登録順を保護する（M7）
        ws_.frames.reserve(ws_.frames.size() + 1);
        on_path_.push(frame.key, frame.depth);
        ws_.frames.push_back(frame);
    }

    void descend(VisitFrame& parent, std::uint32_t best_offset, CompactMove move,
                 std::uint64_t child_key) {
        parent.best_offset = best_offset;
        parent.active_move = move;
        parent.active_child_key = child_key;
        if (parent.use_pigou && congestion_ != nullptr) {
            congestion_->enter(child_key);
        }
        pos_.do_tsume_move(move, ws_.state_stack.emplace_back(), parent.attack);
    }

    void ascend_child(VisitFrame& parent) noexcept {
        if (!parent.active_move.is_none()) {
            pos_.undo_move(parent.active_move);
            ws_.state_stack.pop_back();
            if (parent.use_pigou && congestion_ != nullptr) {
                congestion_->leave(parent.active_child_key);
            }
            parent.active_move = CompactMove::none();
        }
    }

    void pop_frame() noexcept {
        const VisitFrame frame = ws_.frames.back();
        on_path_.pop(frame.key);
        ws_.child_arena.resize(frame.children_begin);
        ws_.dep_pool.resize(frame.dep_pool_mark);
        ws_.frames.pop_back();
    }

    void unwind_all() noexcept {
        while (!ws_.frames.empty()) {
            VisitFrame& frame = ws_.frames.back();
            ascend_child(frame);
            pop_frame();
        }
    }

private:
    Position& pos_;
    tsume_proof::PathTable& on_path_;
    tsume_proof::CongestionTable* congestion_;
    DfpnWorkspace& ws_;
};

}  // namespace

DfpnCore::DfpnCore(tsume_proof::ProofTable& table, DfpnWorkspace& workspace,
                   const DfpnConfig& config, const SolveRequest& request,
                   const SolveObserver& observer, const Position& root_pos, Color attacker)
    : table_(table),
      ws_(workspace),
      config_(config),
      observer_(observer),
      pos_(root_pos),
      attacker_(attacker),
      node_limit_(request.node_limit) {
    if (request.excluded_root_moves != nullptr && !request.excluded_root_moves->empty()) {
        excluded_root_moves_.reserve(request.excluded_root_moves->size());
        for (const Move& mv : *request.excluded_root_moves) {
            const CompactMove cm = CompactMove::from_move(mv);
            if (!cm.is_none()) excluded_root_moves_.push_back(cm);
        }
    }
    table_.begin_search(config_.keep_conclusions_across_solves);
    ws_.reset_for_run();
}

bool DfpnCore::is_excluded_root_move(CompactMove move) const noexcept {
    for (const CompactMove ex : excluded_root_moves_) {
        if (ex == move) return true;
    }
    return false;
}

bool DfpnCore::find_proof_copy(const Site& site, int remaining, Proof& out) const {
    if (observer_.shared_store != nullptr) {
        return observer_.shared_store->find_proof(site, remaining, out);
    }
    const Proof* found = table_.find_proof(site, remaining);
    if (!found) return false;
    out = *found;
    return true;
}

bool DfpnCore::find_refutation_copy(const Site& site, int remaining, Refutation& out) const {
    if (observer_.shared_store != nullptr) {
        return observer_.shared_store->find_refutation(site, remaining, out);
    }
    const Refutation* found = table_.find_refutation(site, remaining);
    if (!found) return false;
    out = *found;
    return true;
}

int DfpnCore::proven_length(const Position& position) const {
    // 0 手詰み葉はメインの証明表へ格納しないためここで直接 O(1) 判定する
    if (position.side_to_move() != attacker_ &&
        position.is_in_check(position.side_to_move()) &&
        !position.has_legal_move()) {
        return 0;
    }
    Proof proof;
    if (find_proof_copy(tsume_dom::site_of(position, attacker_), kUnlimited, proof)) {
        return proof.length;
    }
    return kNoLength;
}

bool DfpnCore::is_refuted_at(const Position& position, int remaining) const {
    if (remaining < 0) return true;
    Refutation ref;
    return find_refutation_copy(tsume_dom::site_of(position, attacker_), remaining, ref);
}

void DfpnCore::publish_best_plies(int plies) const {
    if (observer_.shared_best_plies != nullptr) {
        int prev = observer_.shared_best_plies->load(std::memory_order_relaxed);
        while (plies < prev &&
               !observer_.shared_best_plies->compare_exchange_weak(prev, plies,
                                                                   std::memory_order_release)) {
        }
    }
    if (observer_.progress_best_plies != nullptr) {
        int prev = observer_.progress_best_plies->load(std::memory_order_relaxed);
        while ((prev <= 0 || plies < prev) &&
               !observer_.progress_best_plies->compare_exchange_weak(prev, plies,
                                                                     std::memory_order_relaxed)) {
        }
    }
}

void DfpnCore::flush_live_nodes() {
    if (observer_.shared_nodes == nullptr) return;
    if (nodes_ > reported_nodes_) {
        observer_.shared_nodes->fetch_add(nodes_ - reported_nodes_, std::memory_order_relaxed);
        reported_nodes_ = nodes_;
    }
}

int DfpnCore::hashfull_permille() const noexcept {
    if (observer_.shared_store != nullptr) {
        return std::max(table_.local_estimate_hashfull_permille(),
                        observer_.shared_store->hashfull_permille());
    }
    return table_.hashfull_permille();
}

bool DfpnCore::node_limit_reached() const noexcept {
    if (node_limit_ > 0 && nodes_ >= node_limit_) return true;
    if (observer_.shared_nodes != nullptr && observer_.shared_node_limit > 0 &&
        observer_.shared_nodes->load(std::memory_order_relaxed) >= observer_.shared_node_limit) {
        return true;
    }
    return false;
}

void DfpnCore::check_limits() {
    flush_live_nodes();
    if (observer_.progress_hashfull != nullptr) {
        const int hf = hashfull_permille();
        int prev = observer_.progress_hashfull->load(std::memory_order_relaxed);
        while (hf > prev &&
               !observer_.progress_hashfull->compare_exchange_weak(prev, hf,
                                                                   std::memory_order_relaxed)) {
        }
    }
    if (observer_.stops.is_stopped()) {
        aborted_ = true;
        cancelled_ = true;
        termination_ = DfpnTermination::Cancelled;
    } else if (node_limit_reached()) {
        aborted_ = true;
        termination_ = DfpnTermination::NodeLimit;
    } else if (Clock::now() >= deadline_) {
        aborted_ = true;
        termination_ = DfpnTermination::Timeout;
    } else if (observer_.shared_best_plies != nullptr && max_plies_ == kUnlimited) {
        const int best = observer_.shared_best_plies->load(std::memory_order_relaxed);
        if (best > 0 && best < kUnlimited) {
            aborted_ = true;
            root_bound_tightened_ = true;
        }
    }
}

std::uint32_t DfpnCore::attack_initial_pn(CompactMove move, int king_row, int king_col,
                                          CompactMove prev_move,
                                          bool prev_was_non_king) const noexcept {
    if (config_.attack_pn_variant == 3) return 1;
    const int cheb = std::max(std::abs(square_row(move.to()) - king_row),
                              std::abs(square_col(move.to()) - king_col));
    int score = 0;
    if (cheb <= 1) score -= (config_.attack_pn_variant == 1 ? 6 : 4);
    else if (move.is_drop() && cheb >= 2) score += 4 + (cheb - 2);
    else score += cheb;

    if (prev_was_non_king) {
        if (move.to() == prev_move.to()) {
            score -= 4;
        } else if (!prev_move.is_drop() &&
                   (move.to() == prev_move.from() ||
                    (!move.is_drop() && move.from() == prev_move.from()))) {
            score -= 2;
        }
    }
    if (!move.is_drop()) {
        const int tactical_bonus = (config_.attack_pn_variant == 2 ? 3 : 2);
        if (move.is_promote()) score -= tactical_bonus;
        if (pos_.piece_at(move.to()) != 0) score -= tactical_bonus;
    }
    if (score >= 5) return 3;
    if (score >= 1) return 2;
    return 1;
}

std::uint32_t DfpnCore::intern_deps(const Dependencies& deps) {
    if (deps.none()) return ChildNode::kNoDep;
    ws_.dep_pool.push_back(deps);
    return static_cast<std::uint32_t>(ws_.dep_pool.size());
}

const Dependencies& DfpnCore::deps_of(const ChildNode& child) const noexcept {
    if (child.dep_index == ChildNode::kNoDep) return kEmptyDeps;
    return ws_.dep_pool[child.dep_index - 1];
}

CoreRunResult DfpnCore::run_at(const SolveQuery& query) {
    const bool prev_bounded = prev_run_max_plies_ >= 0 && prev_run_max_plies_ < kUnlimited;
    const bool now_bounded = query.max_plies >= 0 && query.max_plies < kUnlimited;
    const bool keep_prev =
        config_.use_settle_prev_pn_prior && query.from_settle && prev_bounded && now_bounded;

    pos_ = *query.start_pos;
    max_plies_ = query.max_plies;
    deadline_ = query.deadline;
    use_prev_est_ = keep_prev;
    apply_root_exclusions_ = query.apply_root_exclusions;
    table_.begin_run(keep_prev);
    aborted_ = false;
    cancelled_ = false;
    root_bound_tightened_ = false;
    termination_ = DfpnTermination::None;
    root_reply_ = CompactMove::none();

    CoreRunResult result;
    check_limits();
    const VisitResult root =
        aborted_ ? VisitResult{} : visit_root({kInfinite, kInfinite}, tsume_dom::site_of(pos_, attacker_));
    prev_run_max_plies_ = query.max_plies;

    if (cancelled_) {
        result.status = CoreRunResult::Status::Cancelled;
        termination_ = DfpnTermination::Cancelled;
    } else if (aborted_) {
        result.status = CoreRunResult::Status::Unknown;
    } else if (root.numbers.dn == 0 && root.disproof.dependencies.none()) {
        result.status =
            root.disproof.limited ? CoreRunResult::Status::TooLong : CoreRunResult::Status::NoMate;
        result.move = root_reply_;
        if (result.move.is_none() && pos_.side_to_move() != attacker_) {
            movegen::generate_moves<GenType::All>(pos_, ws_.move_scratch);
            if (!ws_.move_scratch.empty()) result.move = ws_.move_scratch[0];
        }
        termination_ = DfpnTermination::Solved;
    } else if (root.numbers.pn == 0 && root.length < kAssumedLength) {
        result.status = CoreRunResult::Status::Mate;
        result.plies = root.length;
        result.move = root_reply_;
        termination_ = DfpnTermination::Solved;
    } else {
        // 時間・ノード・中断以外で結論未確定（深さ上限 kMaxDepth の仮定詰みに依存など）
        result.status = CoreRunResult::Status::Unknown;
        termination_ = DfpnTermination::TableOrDepthLimit;
    }
    return result;
}

VisitResult DfpnCore::visit_root(Numbers root_limit, const Site& root_site) {
    SearchFrameStack stack(pos_, table_.on_path(), observer_.congestion, ws_);
    Numbers cur_limit = root_limit;
    int cur_depth = 0;
    Site cur_site = root_site;
    CompactMove cur_prev_move{};

    while (true) {
        // フェーズ A: 新規ノード (cur_limit, cur_depth, cur_site, cur_prev_move) に入る
        VisitResult result;
        bool has_result = false;
        const std::uint64_t start_nodes = nodes_;
        ++nodes_;
        if (observer_.progress_depth != nullptr &&
            cur_depth > observer_.progress_depth->load(std::memory_order_relaxed)) {
            int prev = observer_.progress_depth->load(std::memory_order_relaxed);
            while (cur_depth > prev &&
                   !observer_.progress_depth->compare_exchange_weak(
                       prev, cur_depth, std::memory_order_relaxed)) {
            }
        }
        if (node_limit_ > 0 && nodes_ >= node_limit_) {
            flush_live_nodes();
            aborted_ = true;
            termination_ = DfpnTermination::NodeLimit;
        }
        if (!aborted_ && (nodes_ & 1023) == 0) check_limits();
        if (aborted_) return {};

        const bool attack = pos_.side_to_move() == attacker_;
        const int remaining = remaining_at(cur_depth);
        if (attack && remaining <= 0) {
            result.numbers = {kInfinite, 0};
            result.disproof.limited = true;
            result.disproof_hand = tsume_dom::total_hand(pos_, attacker_);
            has_result = true;
        }

        const std::uint64_t key = tsume_dom::key_of(pos_);
        if (!has_result && cur_depth > 0 && concluded(key, cur_site, remaining, result)) {
            has_result = true;
        }

        // 玉方手番で残り手数 <= 1: 合法手が 1 つでもあれば次手残り 0 で即不詰、無ければ 0 手詰み
        if (!has_result && !attack && cur_depth > 0 && remaining <= 1) {
            if (!pos_.has_legal_move()) {
                result = make_leaf_verdict(cur_site, false, remaining, cur_depth);
            } else {
                const Hand dh = tsume_dom::defense_timeout_disproof_hand(pos_, attacker_, cur_site.hand);
                store_refutation(cur_site, dh, true, remaining, 1);
                result.numbers = {kInfinite, 0};
                result.disproof.limited = true;
                result.disproof_hand = dh;
            }
            has_result = true;
        }

        if (!has_result) {
            if (attack) {
                movegen::generate_moves<GenType::Checks>(pos_, ws_.move_scratch);
            } else {
                movegen::generate_moves<GenType::All>(pos_, ws_.move_scratch);
            }
            if (cur_depth == 0 && active_root_exclusions()) {
                std::size_t write = 0;
                for (std::size_t i = 0; i < ws_.move_scratch.size(); ++i) {
                    if (!is_excluded_root_move(ws_.move_scratch[i])) {
                        ws_.move_scratch[write++] = ws_.move_scratch[i];
                    }
                }
                if (write < ws_.move_scratch.size()) {
                    MoveList filtered;
                    for (std::size_t i = 0; i < write; ++i) filtered.push_back(ws_.move_scratch[i]);
                    ws_.move_scratch = filtered;
                }
            }

            if (ws_.move_scratch.empty()) {
                result = make_leaf_verdict(cur_site, attack, remaining, cur_depth);
                has_result = true;
            } else if (remaining <= 0) {
                const Hand dh = attack
                                    ? tsume_dom::total_hand(pos_, attacker_)
                                    : tsume_dom::defense_timeout_disproof_hand(pos_, attacker_,
                                                                               cur_site.hand);
                if (!(cur_depth == 0 && active_root_exclusions())) {
                    store_refutation(cur_site, dh, true, 0, 1);
                }
                result.numbers = {kInfinite, 0};
                result.disproof.limited = true;
                result.disproof_hand = dh;
                has_result = true;
            } else if (cur_depth >= kMaxDepth) {
                table_.store_estimate(key, estimate_depth(cur_depth), {0, kInfinite});
                result.numbers = {0, kInfinite};
                result.length = kAssumedLength;
                has_result = true;
            } else {
                const bool last_check = attack && remaining <= 2;
                if (last_check && ws_.move_scratch.size() < kEagerLastChecks &&
                    ws_.move_scratch.size() >= cur_limit.dn) {
                    const Numbers estimate{1, static_cast<std::uint32_t>(ws_.move_scratch.size())};
                    table_.store_estimate(key, estimate_depth(cur_depth), estimate);
                    result.numbers = estimate;
                    has_result = true;
                } else {
                    const std::uint32_t dep_mark = static_cast<std::uint32_t>(ws_.dep_pool.size());
                    std::uint32_t children_begin = 0;
                    std::uint32_t children_end = 0;
                    prepare_children(cur_site, cur_depth, attack, last_check, cur_prev_move,
                                     children_begin, children_end);
                    VisitFrame frame;
                    frame.limit = cur_limit;
                    frame.depth = cur_depth;
                    frame.site = cur_site;
                    frame.key = key;
                    frame.start_nodes = start_nodes;
                    frame.children_begin = children_begin;
                    frame.children_end = children_end;
                    frame.dep_pool_mark = dep_mark;
                    frame.attack = attack;
                    frame.use_pigou =
                        (observer_.congestion != nullptr && cur_depth <= config_.pigou_depth_limit);
                    stack.push_frame(frame);
                }
            }
        }

        if (aborted_) return {};

        // フェーズ B: 子の結果を親へ反映し、確定したフレームを畳みながら次に展開する子を選ぶ
        while (true) {
            if (has_result) {
                if (stack.empty()) return result;
                VisitFrame& parent = stack.top();
                stack.ascend_child(parent);
                ChildNode& visited = ws_.child_arena[parent.children_begin + parent.best_offset];
                visited.numbers = result.numbers;
                visited.length = static_cast<std::uint16_t>(result.length);
                visited.conclusion_hand =
                    (result.numbers.pn == 0) ? result.proof_hand : result.disproof_hand;
                visited.set_limited(result.disproof.limited);
                visited.dep_index = intern_deps(result.disproof.dependencies);
                has_result = false;
            }

            VisitFrame& frame = stack.top();
            const std::uint32_t count = frame.children_end - frame.children_begin;
            const ChildNode* children = ws_.child_arena.data() + frame.children_begin;
            const Tally current = tally(children, count, frame.attack, frame.depth, frame.limit);
            const Numbers numbers = current.numbers;
            if (numbers.pn == 0 || numbers.dn == 0 ||
                numbers.pn >= frame.limit.pn || numbers.dn >= frame.limit.dn) {
                // conclude は on_path 参照に自身を含めないため、pop_frame 前に自身の on_path を外すのではなく
                // conclude 内で dependency == frame.key をスキップし、完了後 pop_frame する
                result = conclude(frame.key, frame.site, frame.depth, frame.attack,
                                  frame.children_begin, count, current, nodes_ - frame.start_nodes);
                stack.pop_frame();
                if (aborted_) return {};
                has_result = true;
                continue;
            }

            std::uint32_t until_second = kInfinite;
            if (current.second < kInfinite) {
                const std::uint64_t bonus =
                    config_.margin_div > 0
                        ? static_cast<std::uint64_t>(current.second) /
                              static_cast<std::uint64_t>(config_.margin_div)
                        : 0;
                until_second = saturated(std::uint64_t{current.second} + 1 + bonus, kInfinite);
            }
            Numbers child_limit;
            if (frame.attack) {
                const std::uint32_t min_prog = saturated(
                    std::uint64_t{current.best_numbers.pn} + 1 + current.best_numbers.pn / 2,
                    kInfinite);
                child_limit.pn = std::min(frame.limit.pn,
                                          frame.use_pigou ? std::max(until_second, min_prog) : until_second);
                child_limit.dn =
                    frame.limit.dn >= kInfinite
                        ? kInfinite
                        : saturated(std::uint64_t{frame.limit.dn} - numbers.dn + current.best_numbers.dn,
                                    kInfinite);
            } else {
                const std::uint32_t min_prog = saturated(
                    std::uint64_t{current.best_numbers.dn} + 1 + current.best_numbers.dn / 2,
                    kInfinite);
                const std::uint64_t s_other =
                    numbers.pn > current.best_group_pn ? numbers.pn - current.best_group_pn : 0;
                child_limit.pn =
                    frame.limit.pn >= kInfinite
                        ? kInfinite
                        : saturated(std::uint64_t{frame.limit.pn} - s_other, kInfinite);
                child_limit.dn = std::min(frame.limit.dn,
                                          frame.use_pigou ? std::max(until_second, min_prog) : until_second);
            }
            const ChildNode& chosen = children[current.best];
            const CompactMove move = chosen.move;
            const std::uint64_t child_key = chosen.key;
            const Site child_site = chosen.site;
            const int next_depth = frame.depth + 1;
            stack.descend(frame, current.best, move, child_key);

            cur_limit = child_limit;
            cur_depth = next_depth;
            cur_site = child_site;
            cur_prev_move = move;
            break;
        }
    }
}

VisitResult DfpnCore::make_leaf_verdict(const Site& site, bool attack, int remaining, int depth) {
    const bool skip_store = (depth == 0 && active_root_exclusions());
    VisitResult leaf;
    if (!attack && pos_.is_in_check(pos_.side_to_move())) {
        // 自明な 0 手詰み葉はメインの証明表へ格納しない
        leaf.numbers = {0, kInfinite};
        leaf.length = 0;
        leaf.proof_hand = tsume_dom::with_defender_limits(pos_, attacker_, Hand{}, site.hand);
    } else {
        leaf.disproof_hand =
            attack ? tsume_dom::compute_attack_leaf_disproof_hand(pos_, attacker_, site) : site.hand;
        if (!skip_store) store_refutation(site, leaf.disproof_hand, false, remaining, 1);
        leaf.numbers = {kInfinite, 0};
    }
    return leaf;
}

void DfpnCore::prepare_children(const Site& site, int depth, bool attack, bool last_check,
                                CompactMove prev_move, std::uint32_t& out_begin,
                                std::uint32_t& out_end) {
    const std::size_t move_count = ws_.move_scratch.size();
    const std::size_t begin = ws_.child_arena.size();
    ws_.child_arena.resize(begin + move_count);

    const Color defender = opposite(attacker_);
    const int def_king_sq = pos_.find_king(defender);
    const int king_row = def_king_sq >= 0 ? square_row(def_king_sq) : 0;
    const int king_col = def_king_sq >= 0 ? square_col(def_king_sq) : 0;
    const bool prev_was_non_king =
        !prev_move.is_none() && (prev_move.is_drop() || prev_move.to() != def_king_sq);
    const bool rank_checks = config_.use_learned_order && config_.attack_pn_variant == 0 &&
                             attack && !last_check && move_count > 1 && def_king_sq >= 0;
    int highest_priority = std::numeric_limits<int>::min();

    Bitboard drop_tested{};
    Bitboard drop_guarded{};
    std::size_t actual_count = move_count;
    for (std::size_t i = 0; i < move_count; ++i) {
        const CompactMove move = ws_.move_scratch[i];
        const int captured = pos_.piece_at(move.to());
        ChildNode& child = ws_.child_arena[begin + i];
        child = ChildNode{};
        child.move = move;

        std::uint64_t child_pk = 0;
        std::uint64_t child_bk = 0;
        pos_.tsume_keys_after(move, child_pk, child_bk);
        child.key = tsume_dom::key_from_pos_key(child_pk);
        child.site = tsume_dom::site_after_key(child_bk, attacker_, site, move, captured, attack);
        if (last_check) {
            StateInfo probe_st;
            pos_.do_tsume_move(move, probe_st, true);
            const bool mated = judge_after_last_check(child);
            pos_.undo_move(move);
            if (mated) {
                actual_count = i + 1;
                break;
            }
            continue;
        }
        if (rank_checks) {
            const int priority = tsume_ordering::score(move, captured, def_king_sq, attacker_);
            child.check_priority = static_cast<std::int16_t>(std::clamp(priority, -32767, 32767));
        }
        bool prev_est_used = false;
        if (look_up(child, !attack, depth + 1, prev_est_used)) {
            if ((attack && child.numbers.pn == 0 && child.length == 0) ||
                (!attack && child.numbers.dn == 0 &&
                 child.dep_index == ChildNode::kNoDep && !child.limited())) {
                actual_count = i + 1;
                break;
            }
            continue;
        }

        if (!prev_est_used) {
            if (attack && def_king_sq >= 0) {
                // 未訪問の王手子ノードに対して df-pn+ 初期 (pn, dn) と 1 手詰み即時判定を行う
                StateInfo probe_st;
                pos_.do_tsume_move(move, probe_st, true);
                const Bitboard checkers = pos_.state()->checkers;
                Bitboard king_targets = attacks::step_attacks(def_king_sq, PieceType::King, defender) &
                                        ~pos_.color_bb(defender) &
                                        ~pos_.piece_bb(attacker_, PieceType::King);
                const Bitboard occ_no_king = pos_.occupied() ^ square_bb(def_king_sq);
                int king_escapes = 0;
                while (king_targets.any()) {
                    const int to_sq = king_targets.pop_lsb();
                    if (!pos_.is_square_attacked(to_sq, attacker_, occ_no_king)) ++king_escapes;
                }
                if (king_escapes == 0 &&
                    !movegen::has_non_king_evasion(pos_, def_king_sq, checkers, true)) {
                    child.numbers = {0, kInfinite};
                    child.length = 0;
                    child.conclusion_hand =
                        tsume_dom::with_defender_limits(pos_, attacker_, Hand{}, child.site.hand);
                    pos_.undo_move(move);
                    actual_count = i + 1;
                    break;
                }
                int non_king_ev = 0;
                bool can_drop_interpose = false;
                if (!checkers.more_than_one() && checkers.any()) {
                    const int chk = checkers.lsb();
                    const Bitboard caps = pos_.attackers_to(chk, defender) & ~square_bb(def_king_sq);
                    non_king_ev = static_cast<int>(caps.count());
                    const Bitboard between = attacks::between_bb(def_king_sq, chk);
                    if (between.any() && !pos_.hand(defender).empty()) {
                        can_drop_interpose = true;
                    }
                }
                int pn = std::max(1, king_escapes + non_king_ev + (can_drop_interpose ? 1 : 0));
                if ((king_escapes > 0 || non_king_ev > 0) &&
                    !pos_.is_square_attacked(move.to(), attacker_)) {
                    const PieceType landed = move.is_promote() ? promote(move.piece()) : move.piece();
                    pn += sacrifice_penalty(landed);
                    if (config_.attack_pn_variant == 2) ++pn;
                }
                if (config_.attack_pn_variant == 1 && king_escapes >= 2) {
                    ++pn;
                }
                if (move.is_drop()) {
                    const int cheb = std::max(std::abs(square_row(move.to()) - king_row),
                                              std::abs(square_col(move.to()) - king_col));
                    if (cheb >= 2) pn += (config_.attack_pn_variant == 3 ? 1 : 2);
                }
                child.numbers.pn = static_cast<std::uint32_t>(std::max(1, pn));
                child.numbers.dn =
                    (config_.attack_pn_variant != 3 && king_escapes == 0 && non_king_ev <= 1 &&
                     !can_drop_interpose)
                        ? 2
                        : 1;
                pos_.undo_move(move);
                continue;
            }
            if (!attack) {
                if (move.is_drop()) {
                    const int to_sq = move.to();
                    std::uint32_t dn =
                        2 + kDropWeight * static_cast<std::uint32_t>(tsume_dom::hand_kind(move.piece()));
                    if (config_.unguarded_drop_penalty > 0) {
                        if (!drop_tested.test(to_sq)) {
                            drop_tested.set(to_sq);
                            if (pos_.is_square_attacked(to_sq, defender)) {
                                drop_guarded.set(to_sq);
                            }
                        }
                        if (!drop_guarded.test(to_sq)) {
                            dn += config_.unguarded_drop_penalty * 2;
                        }
                    }
                    child.numbers.dn = dn;
                } else if (captured == 0 && def_king_sq >= 0 && move.from() != def_king_sq) {
                    child.numbers.dn = 2;
                }
            } else if (rank_checks) {
                child.set_unvisited_check(true);
                highest_priority = std::max<int>(highest_priority, child.check_priority);
            } else if (def_king_sq >= 0) {
                child.numbers.pn =
                    attack_initial_pn(move, king_row, king_col, prev_move, prev_was_non_king);
            }
        }
    }

    ws_.child_arena.resize(begin + actual_count);
    if (rank_checks) {
        for (std::size_t i = 0; i < actual_count; ++i) {
            ChildNode& child = ws_.child_arena[begin + i];
            if (child.unvisited_check()) {
                const int gap = (highest_priority - child.check_priority) / 64;
                child.numbers.pn = static_cast<std::uint32_t>(1 + std::min(3, gap));
            }
        }
    }
    out_begin = static_cast<std::uint32_t>(begin);
    out_end = static_cast<std::uint32_t>(begin + actual_count);
}

bool DfpnCore::judge_after_last_check(ChildNode& child) {
    const bool no_legal = !pos_.has_legal_move();
    if (no_legal && pos_.is_in_check(pos_.side_to_move())) {
        // 自明な 0 手詰み葉はメインの証明表へ格納しない
        child.numbers = {0, kInfinite};
        child.length = 0;
        child.conclusion_hand = tsume_dom::with_defender_limits(pos_, attacker_, Hand{}, child.site.hand);
        return true;
    }
    child.numbers = {kInfinite, 0};
    child.set_limited(!no_legal);
    child.conclusion_hand =
        no_legal ? child.site.hand
                 : tsume_dom::defense_timeout_disproof_hand(pos_, attacker_, child.site.hand);
    return false;
}

bool DfpnCore::concluded(std::uint64_t key, const Site& site, int remaining,
                         VisitResult& result) const {
    if (observer_.shared_store != nullptr) {
        Proof proof;
        Refutation ref;
        const auto kind = observer_.shared_store->find_conclusion(site, remaining, proof, ref);
        if (kind == tsume_proof::SharedProofStore::ConclusionKind::Proof) {
            result.numbers = {0, kInfinite};
            result.length = proof.length;
            result.proof_hand = proof.hand;
            return true;
        }
        if (kind == tsume_proof::SharedProofStore::ConclusionKind::Refutation) {
            result.numbers = {kInfinite, 0};
            result.disproof.limited = (ref.valid_up_to != kRefutedAlways);
            result.disproof_hand = ref.hand;
            return true;
        }
    } else {
        Proof proof;
        if (find_proof_copy(site, remaining, proof)) {
            result.numbers = {0, kInfinite};
            result.length = proof.length;
            result.proof_hand = proof.hand;
            return true;
        }
        Refutation ref;
        if (find_refutation_copy(site, remaining, ref)) {
            result.numbers = {kInfinite, 0};
            result.disproof.limited = (ref.valid_up_to != kRefutedAlways);
            result.disproof_hand = ref.hand;
            return true;
        }
    }
    if (max_plies_ == kUnlimited) {
        if (const Verdict* verdict = table_.find_verdict(key); verdict && verdict->assumed_mate) {
            result.numbers = {0, kInfinite};
            result.length = kAssumedLength;
            result.proof_hand = site.hand;
            return true;
        }
    }
    return false;
}

bool DfpnCore::look_up(ChildNode& child, bool child_attacks, int child_depth, bool& prev_est_used) {
    prev_est_used = false;
    const int remaining = remaining_at(child_depth);
    VisitResult known;
    if (concluded(child.key, child.site, remaining, known)) {
        child.numbers = known.numbers;
        child.length = static_cast<std::uint16_t>(known.length);
        child.conclusion_hand =
            (known.numbers.pn == 0) ? known.proof_hand : known.disproof_hand;
        child.set_limited(known.disproof.limited);
        child.dep_index = intern_deps(known.disproof.dependencies);
        return true;
    }
    child.numbers = {kInfinite, 0};
    child.conclusion_hand = child.site.hand;
    if (child_attacks && remaining <= 0) {
        child.set_limited(true);
        Hand th = tsume_dom::total_hand(pos_, attacker_);
        if (child.move.is_drop()) {
            th.remove(tsume_dom::hand_kind(child.move.piece()));
        } else if (const int cap = pos_.piece_at(child.move.to()); cap != 0) {
            const PieceType up = unpromote(piece_type(cap));
            if (static_cast<int>(up) >= 1 && static_cast<int>(up) < kHandPieceKinds) {
                th.add(tsume_dom::hand_kind(up));
            }
        }
        child.conclusion_hand = th;
        return true;
    }
    if (const int* on_path = table_.on_path().find(child.key)) {
        Dependencies deps;
        deps.add(child.key, *on_path);
        child.dep_index = intern_deps(deps);
        return true;
    }
    Disproof recalled;
    if (table_.recall_path_disproof(child.key, remaining, recalled)) {
        child.set_limited(recalled.limited);
        child.dep_index = intern_deps(recalled.dependencies);
        return true;
    }
    child.numbers = {};
    const int ed = estimate_depth(child_depth);
    if (use_prev_est_) {
        bool is_prev = false;
        if (const Numbers* est = table_.find_estimate_or_prev(child.key, ed, is_prev)) {
            if (!is_prev) {
                child.numbers = *est;
                if (est->pn == 0) child.length = kAssumedLength;
                return true;
            }
            if (est->pn > 0 && est->pn < kInfinite) {
                child.numbers = Numbers{std::max<std::uint32_t>(1, (est->pn + 1) / 2), 1};
                prev_est_used = true;
                return false;
            }
        }
        return false;
    }
    if (const Numbers* estimate = table_.find_estimate(child.key, ed)) {
        child.numbers = *estimate;
        if (estimate->pn == 0) child.length = kAssumedLength;
        return true;
    }
    return false;
}

Tally DfpnCore::tally(const ChildNode* children, std::uint32_t count, bool attack, int depth,
                      Numbers limit) const {
    Tally result;
    std::uint64_t sum_pn = 0;
    std::uint64_t sum_dn = 0;
    std::uint32_t min_pn = kInfinite;
    std::uint32_t min_dn = kInfinite;
    std::uint64_t best_cost = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t second_cost = best_cost;
    std::uint64_t best_tie = 0;
    bool any_proven = false;
    bool any_disproven = false;
    int shortest = 0;
    int longest = 0;
    const bool use_tie = (config_.tie_break_seed != 0);
    const bool rank_checks = config_.use_learned_order && config_.attack_pn_variant == 0 && attack;
    const bool use_pigou = (observer_.congestion != nullptr && depth <= config_.pigou_depth_limit);

    // 玉方 AND ノードの同一升への複数合駒打ち（歩合・香合・桂合など）の pn 二重計上を抑えるため、
    // 同一升への打ち合いはグループ最大 pn のみを加算し、通常手（玉移動・駒取り・移動合）は従来通り総和する。
    std::uint8_t drop_sq[8];
    std::uint32_t drop_max[8];
    std::uint32_t drop_groups = 0;
    std::uint64_t nondrop_sum_pn = 0;

    for (std::uint32_t i = 0; i < count; ++i) {
        const ChildNode& child = children[i];
        const Numbers numbers = child.numbers;
        const int length = child.length;
        sum_pn += numbers.pn;
        sum_dn += numbers.dn;
        min_pn = std::min(min_pn, numbers.pn);
        min_dn = std::min(min_dn, numbers.dn);
        if (!attack && numbers.pn > 0) {
            if (child.move.is_drop()) {
                const std::uint8_t to = static_cast<std::uint8_t>(child.move.to());
                std::uint32_t g = 0;
                for (; g < drop_groups; ++g) {
                    if (drop_sq[g] == to) {
                        if (numbers.pn > drop_max[g]) drop_max[g] = numbers.pn;
                        break;
                    }
                }
                if (g == drop_groups) {
                    if (drop_groups < 8) {
                        drop_sq[drop_groups] = to;
                        drop_max[drop_groups] = numbers.pn;
                        ++drop_groups;
                    } else {
                        nondrop_sum_pn += numbers.pn;
                    }
                }
            } else {
                nondrop_sum_pn += numbers.pn;
            }
        }
        if (numbers.pn == 0) {
            if (!any_proven || length < shortest) {
                shortest = length;
                result.shortest = i;
            }
            if (!any_proven || length > longest) {
                longest = length;
                result.longest = i;
            }
            any_proven = true;
        }
        if (numbers.dn == 0) {
            const Dependencies& child_deps = deps_of(child);
            const bool child_limited = child.limited();
            if (attack) {
                if (!child_deps.none()) result.disproof.dependencies.merge(child_deps);
                result.disproof.limited |= child_limited;
            } else {
                const Disproof& chosen = result.disproof;
                const bool independent = child_deps.none();
                const bool chosen_independent = chosen.dependencies.none();
                bool better = !any_disproven;
                if (!better && independent != chosen_independent) better = independent;
                else if (!better && child_limited != chosen.limited) better = !child_limited;
                else if (!better && !independent) {
                    better = child_deps.shallowest > chosen.dependencies.shallowest;
                }
                if (better) {
                    result.disproof.limited = child_limited;
                    result.disproof.dependencies = child_deps;
                    result.refuter = i;
                    result.disproof_hand = child.conclusion_hand;
                }
            }
            any_disproven = true;
        }

        const std::uint64_t cost =
            child_selection_cost(child, attack, limit, config_, observer_.congestion, use_pigou);
        if (cost < best_cost) {
            second_cost = best_cost;
            best_cost = cost;
            result.best = i;
            result.best_numbers = numbers;
            if (use_tie) best_tie = tie_hash(child.key, config_.tie_break_seed);
        } else if (cost == best_cost && use_tie) {
            second_cost = best_cost;
            if (const std::uint64_t h = tie_hash(child.key, config_.tie_break_seed); h < best_tie) {
                best_tie = h;
                result.best = i;
                result.best_numbers = numbers;
            }
        } else if (cost == best_cost && rank_checks) {
            second_cost = best_cost;
            if (child.check_priority > children[result.best].check_priority) {
                result.best = i;
                result.best_numbers = numbers;
            }
        } else if (cost < second_cost) {
            second_cost = cost;
        }
    }
    result.second = static_cast<std::uint32_t>(std::min<std::uint64_t>(second_cost, kInfinite));
    const std::uint32_t agg_dn = any_proven ? kInfinite : saturated(sum_dn, kMaxFinite);
    std::uint32_t agg_pn = any_disproven ? kInfinite : saturated(sum_pn, kMaxFinite);
    result.best_group_pn = result.best_numbers.pn;
    if (!attack) {
        if (any_disproven) {
            agg_pn = kInfinite;
        } else {
            std::uint64_t gsum = nondrop_sum_pn;
            for (std::uint32_t g = 0; g < drop_groups; ++g) gsum += drop_max[g];
            agg_pn = saturated(gsum, kMaxFinite);
            if (count > 0 && children[result.best].move.is_drop()) {
                const std::uint8_t bto = static_cast<std::uint8_t>(children[result.best].move.to());
                for (std::uint32_t g = 0; g < drop_groups; ++g) {
                    if (drop_sq[g] == bto) {
                        result.best_group_pn = drop_max[g];
                        break;
                    }
                }
            }
        }
    }
    result.numbers = attack ? Numbers{min_pn, agg_dn} : Numbers{agg_pn, min_dn};
    result.length = std::min<int>(kAssumedLength, 1 + (attack ? shortest : longest));
    return result;
}

VisitResult DfpnCore::conclude(std::uint64_t key, const Site& site, int depth, bool attack,
                               std::uint32_t children_begin, std::uint32_t children_count,
                               const Tally& totals, std::uint64_t work) {
    const bool skip_root_store = (depth == 0 && active_root_exclusions());
    const ChildNode* children = ws_.child_arena.data() + children_begin;
    VisitResult result;
    result.numbers = totals.numbers;
    if (totals.numbers.pn == 0) {
        if (depth == 0) {
            root_reply_ = children[attack ? totals.shortest : totals.longest].move;
        }
        result.length = totals.length;
        if (totals.length >= kAssumedLength) {
            result.proof_hand = site.hand;
            if (!skip_root_store) store_assumed_mate(key, work);
            return result;
        }
        if (attack) {
            const ChildNode& best_child = children[totals.shortest];
            result.proof_hand = tsume_dom::compute_attack_proof_hand(
                pos_, best_child.move, best_child.conclusion_hand);
        } else {
            result.proof_hand = tsume_dom::compute_defense_proof_hand(
                pos_, attacker_, site, children, children_count);
        }
        if (!skip_root_store) store_proof(site, result.proof_hand, totals.length, work);
        return result;
    }
    if (totals.numbers.dn != 0) {
        if (!skip_root_store) table_.store_estimate(key, estimate_depth(depth), totals.numbers);
        return result;
    }
    if (depth == 0 && !attack) root_reply_ = children[totals.refuter].move;

    // 不詰: 頼っている局面のうち、この局面より上（今の手順の上）にあるものを親に伝える
    const Dependencies& all = totals.disproof.dependencies;
    Dependencies above;
    bool lost = false;
    for (int i = 0; i < all.count; ++i) {
        const std::uint64_t dependency = all.keys[static_cast<std::size_t>(i)];
        if (dependency == key) continue;
        const int* on_path = table_.on_path().find(dependency);
        if (!on_path) lost = true;
        else above.add(dependency, *on_path);
    }
    if (lost) {
        above.incomplete = true;
        above.shallowest = 0;
    } else if (all.incomplete && all.shallowest < depth) {
        above.incomplete = true;
        above.shallowest = std::min(above.shallowest, all.shallowest);
    }
    const bool limited = totals.disproof.limited;
    const int remaining = remaining_at(depth);
    result.disproof.limited = limited;
    result.disproof_hand = site.hand;
    if (above.none()) {
        result.disproof_hand =
            attack ? tsume_dom::compute_attack_node_disproof_hand(pos_, attacker_, site, children,
                                                                  children_count)
                   : tsume_dom::compute_defense_disproof_hand(pos_, attacker_, site,
                                                              children[totals.refuter].move,
                                                              totals.disproof_hand);
        if (!skip_root_store) store_refutation(site, result.disproof_hand, limited, remaining, work);
        return result;
    }
    if (!above.incomplete && !skip_root_store) {
        table_.remember_path_disproof(key, above, limited ? remaining : kUnlimited);
    }
    result.disproof.dependencies = above;
    return result;
}

void DfpnCore::store_proof(const Site& site, Hand proof_hand, int length, std::uint64_t work) {
    if (length <= 0) return;  // 自明な 0 手詰み葉は格納しない
    const bool ok = observer_.shared_store != nullptr
                        ? observer_.shared_store->store_proof(site, proof_hand, length, work)
                        : table_.store_proof(site, proof_hand, length, nullptr, work);
    if (!ok) {
        aborted_ = true;
        termination_ = DfpnTermination::TableOrDepthLimit;
    }
}

void DfpnCore::store_assumed_mate(std::uint64_t key, std::uint64_t work) {
    if (!table_.store_assumed_mate(key, work)) {
        aborted_ = true;
        termination_ = DfpnTermination::TableOrDepthLimit;
    }
}

void DfpnCore::store_refutation(const Site& site, Hand disproof_hand, bool limited, int remaining,
                                std::uint64_t work) {
    const bool ok =
        observer_.shared_store != nullptr
            ? observer_.shared_store->store_refutation(site, disproof_hand, limited, remaining, work)
            : table_.store_refutation(site, disproof_hand, limited, remaining, work);
    if (!ok) {
        aborted_ = true;
        termination_ = DfpnTermination::TableOrDepthLimit;
    }
}

}  // namespace shogi::tsume_internal

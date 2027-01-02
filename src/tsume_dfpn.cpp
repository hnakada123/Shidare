// 証明数探索（TsumeDfpnSearch）公開ファサードおよび TableLimits メモリ予算算出の実装。

#include "tsume_dfpn.h"

#include "tsume_dominance.h"
#include "tsume_line_resolver.h"

#include <algorithm>
#include <chrono>
#include <deque>
#include <limits>
#include <utility>

namespace shogi {

namespace {

using Clock = std::chrono::steady_clock;
using tsume_internal::CoreRunResult;
using tsume_internal::DfpnConfig;
using tsume_internal::DfpnCore;
using tsume_internal::DfpnTermination;
using tsume_internal::ResolvedMate;
using tsume_internal::Settled;
using tsume_internal::ShortestLineResolver;
using tsume_internal::SolveObserver;
using tsume_internal::SolveQuery;
using tsume_internal::SolveRequest;

constexpr int kUnlimitedShare = 4;
constexpr int kUnlimitedMinMs = 100;

std::size_t floor_pow2_slots(std::size_t value, std::size_t min_slots) noexcept {
    std::size_t slots = min_slots;
    while (slots <= std::numeric_limits<std::size_t>::max() / 2 && slots * 2 <= value) {
        slots *= 2;
    }
    return slots;
}

TsumeDfpnSearch::Status map_status(CoreRunResult::Status st) noexcept {
    switch (st) {
        case CoreRunResult::Status::NoMate: return TsumeDfpnSearch::Status::NoMate;
        case CoreRunResult::Status::Mate: return TsumeDfpnSearch::Status::Mate;
        case CoreRunResult::Status::TooLong: return TsumeDfpnSearch::Status::TooLong;
        case CoreRunResult::Status::Unknown: return TsumeDfpnSearch::Status::Unknown;
        case CoreRunResult::Status::Cancelled: return TsumeDfpnSearch::Status::Cancelled;
    }
    return TsumeDfpnSearch::Status::Unknown;
}

DfpnConfig make_config_from_options(const TsumeDfpnSearch::SearchOptions& opts,
                                    bool use_learned_order) noexcept {
    DfpnConfig cfg;
    cfg.keep_conclusions_across_solves = opts.keep_conclusions_across_solves;
    cfg.use_settle_prev_pn_prior = opts.use_settle_prev_pn_prior;
    cfg.unguarded_drop_penalty = opts.unguarded_drop_penalty;
    cfg.use_learned_order = use_learned_order;
    cfg.margin_div = opts.margin_div;
    cfg.tie_break_seed = opts.tie_break_seed;
    cfg.attack_pn_variant = opts.attack_pn_variant;
    cfg.pigou_depth_limit = opts.pigou_depth_limit;
    cfg.pigou_mult = opts.pigou_mult;
    cfg.pigou_add = opts.pigou_add;
    return cfg;
}

}  // namespace

TsumeDfpnSearch::TableLimits TsumeDfpnSearch::TableLimits::for_memory_mb(std::size_t memory_mb) {
    const std::size_t clamped_mb = std::clamp<std::size_t>(memory_mb, 1, 65536);
    const std::uint64_t max_budget = static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    const std::uint64_t budget =
        std::min<std::uint64_t>(static_cast<std::uint64_t>(clamped_mb) * 1024ULL * 1024ULL, max_budget);
    const auto share_slots = [budget](std::uint64_t pct, std::size_t unit_bytes) -> std::size_t {
        const std::uint64_t bytes = (budget / 100ULL) * pct + ((budget % 100ULL) * pct) / 100ULL;
        const std::uint64_t count = bytes / static_cast<std::uint64_t>(unit_bytes);
        const std::size_t capped = static_cast<std::size_t>(
            std::min<std::uint64_t>(count, static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())));
        return floor_pow2_slots(capped, tsume_proof::kMinSlots);
    };

    using PT = tsume_proof::ProofTable;
    TableLimits limits;
    // 配分合計 100%: 見積もり 35%、不詰結論 28%、詰み結論 26%、経路依存不詰 10%、仮定詰み 1%
    // すべての単価を ProofTable の sizeof(...) 定数から直接導出する。
    limits.max_estimate_buckets = share_slots(35, PT::kEstimateBucketBytes);
    limits.max_refutation_slots = share_slots(28, PT::kRefutationHeadSlotBytes + PT::kRefutationEntryBytes);
    limits.max_refutations = limits.max_refutation_slots;
    limits.max_proof_slots = share_slots(26, PT::kProofHeadSlotBytes + PT::kProofEntryBytes);
    limits.max_proofs = limits.max_proof_slots;
    limits.max_path_disproof_slots = share_slots(10, PT::kPathDisproofSlotBytes);
    limits.verdict_slots = std::min(
        tsume_proof::kMaxVerdictSlotsCap,
        share_slots(1, PT::kVerdictSlotBytes));

    limits.initial_slots = std::min({tsume_proof::kInitialSlots, limits.max_proof_slots,
                                     limits.max_refutation_slots, limits.verdict_slots});
    limits.initial_estimate_buckets =
        std::min(tsume_proof::kInitialEstimateBuckets, limits.max_estimate_buckets);
    limits.initial_path_disproof_slots =
        std::min(tsume_proof::kInitialPathDisproofSlots, limits.max_path_disproof_slots);
    limits.memory_budget_bytes = static_cast<std::size_t>(budget);
    return limits;
}

std::size_t TsumeDfpnSearch::TableLimits::recommended_board_buckets() const {
    using UBT = tsume_proof::UnifiedBoardTable;
    if (verdict_slots <= 1024 && max_refutation_slots == 0) {
        return std::max<std::size_t>(UBT::kMinBuckets, verdict_slots / 4);
    }
    const std::size_t budget =
        memory_budget_bytes > 0 ? memory_budget_bytes : max_memory_bytes();
    const std::size_t table_bytes = (budget / 100ULL) * 88ULL + ((budget % 100ULL) * 88ULL) / 100ULL;
    return std::max<std::size_t>(UBT::kMinBuckets, table_bytes / UBT::kBucketBytes);
}

std::size_t TsumeDfpnSearch::TableLimits::max_memory_bytes() const {
    using PT = tsume_proof::ProofTable;
    const std::size_t ref_slots = max_refutation_slots > 0 ? max_refutation_slots : verdict_slots;
    const std::size_t ref_entries = max_refutations > 0 ? max_refutations : ref_slots;
    return verdict_slots * PT::kVerdictSlotBytes +
           max_proof_slots * PT::kProofHeadSlotBytes +
           max_proofs * PT::kProofEntryBytes +
           ref_slots * PT::kRefutationHeadSlotBytes +
           ref_entries * PT::kRefutationEntryBytes +
           max_estimate_buckets * PT::kEstimateBucketBytes +
           max_path_disproof_slots * PT::kPathDisproofSlotBytes;
}

TsumeDfpnSearch::TsumeDfpnSearch(TableLimits limits, bool local_conclusions_enabled)
    : limits_(limits),
      local_conclusions_enabled_(local_conclusions_enabled),
      table_(limits.verdict_slots, limits.initial_slots,
             tsume_proof::kMinSlots,
             limits.initial_path_disproof_slots) {
    table_.set_local_conclusions_enabled(false);
    table_.set_proof_limits(limits.max_proof_slots, limits.max_proofs);
    if (limits.max_refutation_slots > 0 || limits.max_refutations > 0) {
        const std::size_t ref_slots =
            limits.max_refutation_slots > 0 ? limits.max_refutation_slots : limits.verdict_slots;
        const std::size_t ref_entries = limits.max_refutations > 0 ? limits.max_refutations : ref_slots;
        table_.set_refutation_limits(ref_slots, ref_entries);
    }
    table_.set_estimate_max_buckets(limits.max_estimate_buckets);
    table_.set_path_disproof_max_slots(limits.max_path_disproof_slots);
}

void TsumeDfpnSearch::ensure_local_board_table() {
    if (!local_conclusions_enabled_) return;
    if (board_table_ && board_table_->is_configured()) return;
    table_.set_local_conclusions_enabled(false);
    if (!board_table_) board_table_ = std::make_unique<tsume_proof::UnifiedBoardTable>();
    board_table_->configure_buckets(limits_.recommended_board_buckets());
}

TsumeDfpnSearch::TableLimits TsumeDfpnSearch::table_limits() const {
    TableLimits limits;
    limits.verdict_slots = table_.verdict_slots();
    limits.max_proof_slots = table_.max_proof_slots();
    limits.max_proofs = table_.max_proofs();
    limits.max_refutation_slots = table_.max_refutation_slots();
    limits.max_refutations = table_.max_refutations();
    limits.max_estimate_buckets = table_.max_estimate_buckets();
    limits.max_path_disproof_slots = table_.max_path_disproof_slots();
    return limits;
}

void TsumeDfpnSearch::reset_conclusions() {
    table_.begin_search(false);
    if (board_table_ && board_table_->is_configured()) board_table_->begin_search(false);
}

int TsumeDfpnSearch::seed_main_line_proofs(const Position& start_pos, Color attacker,
                                           const std::vector<Move>& pv) {
    if (!table_.is_initialized()) table_.begin_search(false);
    ensure_local_board_table();
    Position cur = start_pos;
    std::deque<StateInfo> states;
    const int total_plies = static_cast<int>(pv.size());
    int seeded = 0;
    for (int t = 0; t <= total_plies; ++t) {
        const tsume_proof::Site site = tsume_dom::site_of(cur, attacker);
        const int rem = total_plies - t;
        if (rem > 0) {
            bool stored_new = false;
            const bool ok = (board_table_ && board_table_->is_configured())
                                ? board_table_->store_proof(site, site.hand, rem,
                                                            static_cast<std::uint64_t>(rem) + 1,
                                                            &stored_new)
                                : table_.store_proof(site, site.hand, rem, &stored_new,
                                                     static_cast<std::uint64_t>(rem) + 1);
            if (ok && stored_new) {
                ++seeded;
            }
        }
        if (t < total_plies) {
            const Move& step = pv[static_cast<std::size_t>(t)];
            if (!step.is_valid()) break;
            cur.do_move(CompactMove::from_move(step), states.emplace_back());
        }
    }
    return seeded;
}

TsumeDfpnSearch::Result TsumeDfpnSearch::solve(const Position& position, Color attacker, int max_plies,
                                               int time_limit_ms, const std::atomic_bool& stop,
                                               const std::atomic_bool* also_stop) {
    return solve_with_stops(position, attacker, max_plies, time_limit_ms,
                            tsume_proof::StopGroup{{{&stop, also_stop, nullptr}}}, false);
}

TsumeDfpnSearch::Result TsumeDfpnSearch::solve_line(const Position& position, Color attacker,
                                                    int max_plies, int time_limit_ms,
                                                    const std::atomic_bool& stop,
                                                    const std::atomic_bool* also_stop) {
    return solve_with_stops(position, attacker, max_plies, time_limit_ms,
                            tsume_proof::StopGroup{{{&stop, also_stop, nullptr}}}, true);
}

TsumeDfpnSearch::Result TsumeDfpnSearch::solve_bounded_line(const Position& position, Color attacker,
                                                            int max_plies, int time_limit_ms,
                                                            const std::atomic_bool& stop,
                                                            const std::atomic_bool* also_stop,
                                                            int known_no_mate_plies) {
    return solve_with_stops(position, attacker, max_plies, time_limit_ms,
                            tsume_proof::StopGroup{{{&stop, also_stop, nullptr}}}, true, true,
                            known_no_mate_plies);
}

TsumeDfpnSearch::Result TsumeDfpnSearch::solve_with_stops(const Position& position, Color attacker,
                                                          int max_plies, int time_limit_ms,
                                                          const tsume_proof::StopGroup& stops,
                                                          bool want_line, bool direct_bounded,
                                                          int known_no_mate_plies) {
    const DfpnConfig cfg = make_config_from_options(options_, use_learned_order_);
    SolveRequest req;
    req.max_plies = max_plies;
    req.time_limit_ms = time_limit_ms;
    req.node_limit = node_limit_;
    req.want_line = want_line;
    req.direct_bounded = direct_bounded;
    req.known_no_mate_plies = known_no_mate_plies;
    req.verify_min_length = options_.verify_min_length;
    req.excluded_root_moves = options_.excluded_root_moves;

    SolveObserver obs;
    obs.stops = stops;
    obs.shared_nodes = options_.shared_nodes;
    obs.shared_node_limit = options_.shared_node_limit;
    obs.progress_depth = options_.progress_depth;
    obs.progress_hashfull = options_.progress_hashfull;
    obs.progress_best_plies = options_.progress_best_plies;
    obs.shared_best_plies = options_.shared_best_plies;
    obs.congestion = options_.congestion;
    obs.shared_store = options_.shared_store;
    obs.board_table = options_.board_table;

    return solve_request(position, attacker, cfg, req, obs);
}

TsumeDfpnSearch::Result TsumeDfpnSearch::solve_request(const Position& position, Color attacker,
                                                       const DfpnConfig& config,
                                                       const SolveRequest& request,
                                                       const SolveObserver& observer) {
    if (observer.stops.is_stopped()) {
        Result cancelled;
        cancelled.status = Status::Cancelled;
        cancelled.termination = TerminationReason::Cancelled;
        return cancelled;
    }

    SolveObserver effective_observer = observer;
    bool owns_board_table = false;
    if (effective_observer.board_table == nullptr && effective_observer.shared_store == nullptr &&
        local_conclusions_enabled_) {
        ensure_local_board_table();
        if (board_table_ && board_table_->is_configured()) {
            board_table_->begin_search(config.keep_conclusions_across_solves);
            effective_observer.board_table = board_table_.get();
            owns_board_table = true;
        }
    }

    const tsume_proof::LiveBoardTableGuard live_board_guard(effective_observer.live_board_table,
                                                            effective_observer.board_table);

    DfpnCore core(table_, workspace_, config, request, effective_observer, position, attacker);

    const Clock::time_point start = Clock::now();
    const Clock::time_point deadline =
        request.time_limit_ms > 0 ? start + std::chrono::milliseconds(request.time_limit_ms)
                                  : Clock::time_point::max();
    const bool bounded = request.max_plies >= 0 && request.max_plies <= tsume_proof::kMaxDepth;
    int known_no_mate_plies = request.known_no_mate_plies;

    CoreRunResult run_res;
    if (bounded && request.max_plies == 0) {
        run_res = core.run_at(SolveQuery{&position, 0, deadline, false, true});
    } else if (bounded && request.direct_bounded) {
        const bool attack_root = position.side_to_move() == attacker;
        int start_plies = known_no_mate_plies > 0 ? known_no_mate_plies + 2 : (attack_root ? 1 : 0);
        if ((start_plies % 2) != (attack_root ? 1 : 0)) ++start_plies;
        int proven_no_mate = known_no_mate_plies;
        for (int bound = start_plies; bound <= request.max_plies; bound += 2) {
            run_res = core.run_at(SolveQuery{&position, bound, deadline, false, true});
            if (run_res.status != CoreRunResult::Status::TooLong) break;
            proven_no_mate = bound;
        }
        known_no_mate_plies = proven_no_mate;
    } else {
        Clock::time_point first_deadline = deadline;
        if (bounded && request.time_limit_ms > 0) {
            const int half_budget = std::max(1, request.time_limit_ms / 2);
            const int share =
                std::min(half_budget, std::max(request.time_limit_ms / kUnlimitedShare, kUnlimitedMinMs));
            first_deadline = std::min(deadline, start + std::chrono::milliseconds(share));
        }
        run_res = core.run_at(SolveQuery{&position, tsume_proof::kUnlimited, first_deadline, false, true});
        if (core.root_bound_tightened() && observer.shared_best_plies != nullptr) {
            const int best = observer.shared_best_plies->load(std::memory_order_acquire);
            if (best > 0 && best < tsume_proof::kUnlimited) {
                const int target = bounded ? std::min(request.max_plies, best) : best;
                run_res = core.run_at(SolveQuery{&position, target, deadline, false, true});
            }
        }
        const bool too_long_proof =
            run_res.status == CoreRunResult::Status::Mate && request.max_plies >= 0 &&
            run_res.plies > request.max_plies;
        if (bounded && (too_long_proof || run_res.status == CoreRunResult::Status::Unknown)) {
            run_res = core.run_at(SolveQuery{&position, request.max_plies, deadline, false, true});
        } else if (too_long_proof) {
            run_res = CoreRunResult{};
        } else if (run_res.status == CoreRunResult::Status::Unknown && !core.aborted()) {
            run_res = core.run_at(SolveQuery{&position, tsume_proof::kMaxDepth, deadline, false, true});
            if (run_res.status == CoreRunResult::Status::TooLong) run_res = CoreRunResult{};
        }
    }

    Result result;
    result.status = map_status(run_res.status);
    result.plies = run_res.plies;
    result.move = run_res.move.to_move();
    result.termination = core.termination();

    if (result.status == Status::Mate) {
        core.publish_best_plies(result.plies);
        ShortestLineResolver resolver(core);
        ResolvedMate resolved;
        resolved.plies = result.plies;
        resolved.move = run_res.move;

        if (request.verify_min_length) {
            const Settled settled =
                resolver.settle(position, resolved.plies, resolved.move, deadline, known_no_mate_plies);
            if (settled == Settled::Cancelled) {
                result.status = Status::Cancelled;
                result.termination = TerminationReason::Cancelled;
            }
            resolved.exact = (settled == Settled::Exact);
            if (request.want_line && resolved.exact) {
                resolver.follow_line(position, resolved, deadline);
                if (resolved.cancelled) {
                    result.status = Status::Cancelled;
                    result.termination = TerminationReason::Cancelled;
                }
            }
            result.plies = resolved.plies;
            result.move = resolved.move.to_move();
            result.exact = resolved.exact;
            result.line = std::move(resolved.line);
            if (result.status == Status::Mate && !result.exact) {
                result.termination = core.termination();
            }
        } else {
            resolved.exact = false;
            if (request.want_line) {
                resolver.follow_unsettled_line(position, resolved, deadline);
                if (resolved.cancelled) {
                    result.status = Status::Cancelled;
                    result.termination = TerminationReason::Cancelled;
                }
                result.plies = resolved.plies;
                result.move = resolved.move.to_move();
                result.line = std::move(resolved.line);
            } else if (resolved.move.is_none() && position.side_to_move() == attacker &&
                       resolved.plies > 0) {
                ResolvedMate probe = resolved;
                resolver.follow_unsettled_line(position, probe, deadline);
                if (!probe.line.empty()) result.move = probe.line.front();
            }
            result.exact = false;
        }
    }

    core.flush_live_nodes();
    if (observer.progress_hashfull != nullptr) {
        const int hf = core.hashfull_permille();
        int prev = observer.progress_hashfull->load(std::memory_order_relaxed);
        while (hf > prev &&
               !observer.progress_hashfull->compare_exchange_weak(prev, hf,
                                                                  std::memory_order_relaxed)) {
        }
    }
    result.nodes = core.nodes();
    result.discarded_verdicts =
        core.discarded_verdicts() +
        ((owns_board_table && board_table_) ? board_table_->discarded_count() : 0);
    return result;
}

}  // namespace shogi

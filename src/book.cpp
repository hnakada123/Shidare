#include "book.h"
#include "safe_file_io.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <new>
#include <string_view>

namespace shogi {

namespace {

constexpr bool is_ascii_space(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

std::string_view next_token(std::string_view& rest) {
    while (!rest.empty() && is_ascii_space(rest.front())) {
        rest.remove_prefix(1);
    }
    std::size_t len = 0;
    while (len < rest.size() && !is_ascii_space(rest[len])) {
        ++len;
    }
    const std::string_view token = rest.substr(0, len);
    rest.remove_prefix(len);
    return token;
}

bool parse_int_sv(std::string_view token, int& out) {
    if (token.empty()) return false;
    int value = 0;
    const char* begin = token.data();
    const char* end = begin + token.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) return false;
    out = value;
    return true;
}

// 定跡のキーは手数を除いた "board side hand"（同一局面の合流を共有する）。
// 第 4 欄の手数は省略を許容する（省略時は ply = 1 扱い）。
std::string parse_book_key(std::string_view sfen, int& ply) {
    const std::string_view board = next_token(sfen);
    const std::string_view side = next_token(sfen);
    const std::string_view hand = next_token(sfen);
    if (board.empty() || hand.empty() || (side != "b" && side != "w")) {
        return {};
    }
    const std::string_view ply_tok = next_token(sfen);
    if (ply_tok.empty()) {
        ply = 1;
    } else {
        int parsed_ply = 0;
        if (!parse_int_sv(ply_tok, parsed_ply) || parsed_ply < 1) {
            return {};
        }
        if (!next_token(sfen).empty()) {
            return {};
        }
        ply = parsed_ply;
    }
    std::string key;
    key.reserve(board.size() + side.size() + hand.size() + 2);
    key.append(board);
    key.push_back(' ');
    key.append(side);
    key.push_back(' ');
    key.append(hand);
    return key;
}

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace

void Book::clear() {
    entries_.clear();
    loaded_ = false;
    max_ply_ = 0;
}

BookLoadResult Book::load_detailed(const std::filesystem::path& path) {
    clear();
    BookLoadResult result;

    constexpr std::uint64_t kMaxBookFileBytes = 256ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kMaxBookEntries = 10000000;
    constexpr std::size_t kMaxBookLineBytes = 4096;
    constexpr std::size_t kMaxSfenKeyBytes = 256;

    BoundedRegularFile file;
    if (!file.open(path, kMaxBookFileBytes, /*reject_symlink=*/true)) {
        return result;
    }

    try {
        std::string line;
        std::string current_key;

        for (;;) {
            const LineReadStatus st = file.read_line(line, kMaxBookLineBytes);
            if (st == LineReadStatus::Eof) break;
            if (st == LineReadStatus::LineTooLong) {
                ++result.skipped_lines;
                clear();
                return BookLoadResult{};
            }
            if (st != LineReadStatus::Ok) {
                clear();
                return BookLoadResult{};
            }
            std::string_view sv(line);
            constexpr std::string_view kMaxPlyHeader = "# SHIDARE_MAX_PLY ";
            if (sv.size() >= kMaxPlyHeader.size() && sv.substr(0, kMaxPlyHeader.size()) == kMaxPlyHeader) {
                std::string_view rest = sv.substr(kMaxPlyHeader.size());
                int value = 0;
                if (parse_int_sv(next_token(rest), value) && value > 0) {
                    max_ply_ = value;
                }
                continue;
            }
            if (sv.empty() || sv.front() == '#') {
                continue;
            }

            constexpr std::string_view kSfenPrefix = "sfen ";
            if (sv.size() >= kSfenPrefix.size() && sv.substr(0, kSfenPrefix.size()) == kSfenPrefix) {
                int ply = 0;
                current_key = parse_book_key(sv.substr(kSfenPrefix.size()), ply);
                if (current_key.empty() || current_key.size() > kMaxSfenKeyBytes) {
                    current_key.clear();
                    ++result.skipped_lines;
                }
                continue;
            }

            if (current_key.empty()) {
                ++result.skipped_lines;
                continue;
            }

            const std::string_view best_tok = next_token(sv);
            const std::string_view ponder_tok = next_token(sv);
            const std::string_view score_tok = next_token(sv);
            const std::string_view depth_tok = next_token(sv);
            const std::string_view count_tok = next_token(sv);
            int score = 0;
            int depth = 0;
            int count = 0;
            if (best_tok.empty() || ponder_tok.empty() ||
                !parse_int_sv(score_tok, score) || !parse_int_sv(depth_tok, depth) ||
                !parse_int_sv(count_tok, count)) {
                ++result.skipped_lines;
                continue;
            }

            if (result.entry_count >= kMaxBookEntries) {
                clear();
                return BookLoadResult{};
            }
            BookEntry entry;
            entry.best_move.assign(best_tok);
            entry.ponder_move.assign(ponder_tok);
            entry.score = score;
            entry.depth = depth;
            entry.count = count;
            entries_[current_key].push_back(std::move(entry));
            ++result.entry_count;
        }
    } catch (const std::bad_alloc&) {
        clear();
        return BookLoadResult{};
    }

    loaded_ = true;
    result.ok = true;
    result.max_ply = max_ply_;
    return result;
}

const std::vector<BookEntry>* Book::lookup_key(const std::string& position_key, int ply) const {
    if (position_key.empty() || (max_ply_ > 0 && ply > max_ply_)) {
        return nullptr;
    }
    const auto it = entries_.find(position_key);
    if (it == entries_.end()) {
        return nullptr;
    }
    return &it->second;
}

const std::vector<BookEntry>* Book::lookup(std::string_view sfen) const {
    int ply = 0;
    const std::string key = parse_book_key(sfen, ply);
    return lookup_key(key, ply);
}

std::optional<BookMove> Book::select(const Position& position,
                                     const std::vector<std::string>* allowed,
                                     const BookSelectionOptions& options) const {
    const auto* entries = lookup_key(position.to_sfen_without_ply(), position.ply_count() + 1);
    if (!entries || entries->empty() || position.terminal_status().is_terminal()) {
        return std::nullopt;
    }

    // 候補を検証するために 1 回だけ作業局面をコピーし、make_move / unmake_move で再利用する。
    Position work = position;
    std::vector<BookMove> candidates;
    if (!options.deterministic) {
        candidates.reserve(entries->size());
    }

    for (const BookEntry& entry : *entries) {
        if (allowed && std::find(allowed->begin(), allowed->end(), entry.best_move) == allowed->end()) {
            continue;
        }
        const auto parsed = work.parse_usi_move(entry.best_move);
        if (!parsed.has_value() || !work.is_legal_move(*parsed)) {
            continue;
        }

        MoveUndo undo;
        work.make_search_move(*parsed, undo);
        bool repeated = false;
        const TerminalStatus after_status = work.search_terminal_status(0, repeated);
        // 局面キーは手数を含まないため、定跡による千日手ループや望まない終局は避ける。
        const bool unacceptable =
            repeated || (after_status.is_terminal() && after_status.outcome != TerminalOutcome::Loss);
        bool ponder_ok = false;
        if (!unacceptable && entry.ponder_move != "none" && !after_status.is_terminal()) {
            const auto ponder = work.parse_usi_move(entry.ponder_move);
            ponder_ok = ponder.has_value() && work.is_legal_move(*ponder);
        }
        work.unmake_search_move(*parsed, undo);

        if (unacceptable) {
            continue;
        }
        BookMove candidate{entry, ponder_ok};
        if (options.deterministic) {
            return candidate;
        }
        candidates.push_back(std::move(candidate));
    }

    if (candidates.empty()) {
        return std::nullopt;
    }
    if (candidates.size() == 1) {
        return candidates.front();
    }

    int best_score = candidates.front().entry.score;
    for (const auto& c : candidates) {
        best_score = std::max(best_score, c.entry.score);
    }
    const std::int64_t best_score64 = best_score;
    const std::int64_t floor_score =
        best_score64 - static_cast<std::int64_t>(std::max(0, options.score_margin_cp));
    double total_weight = 0.0;
    std::vector<double> weights;
    weights.reserve(candidates.size());
    for (const auto& c : candidates) {
        const std::int64_t entry_score64 = c.entry.score;
        if (entry_score64 < floor_score) {
            weights.push_back(0.0);
            continue;
        }
        const double freq = static_cast<double>(std::max(1, c.entry.count));
        const double score_factor = std::exp(static_cast<double>(entry_score64 - best_score64) / 25.0);
        const double w = freq * score_factor;
        weights.push_back(w);
        total_weight += w;
    }
    if (total_weight <= 0.0) {
        return candidates.front();
    }
    const std::uint64_t rng = splitmix64(
        options.seed != 0 ? options.seed : (position.position_key() ^ static_cast<std::uint64_t>(position.ply_count())));
    const double unit = static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0);
    double pick = unit * total_weight;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        pick -= weights[i];
        if (pick <= 0.0) {
            return candidates[i];
        }
    }
    return candidates.back();
}

}  // namespace shogi

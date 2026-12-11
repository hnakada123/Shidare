// Read "SFEN moves USI..." records on stdin. The Python training/benchmark driver
// handles grouped splits. All legal move generation and feature extraction is native.
#include "movegen.h"
#include "tsume_dfpn.h"
#include "tsume_ordering.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <deque>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace shogi;

bool parse_strict_positive_int(std::string_view text, int& out) noexcept {
    if (text.empty()) return false;
    int value = 0;
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || ptr != text.data() + text.size() || value <= 0) return false;
    out = value;
    return true;
}

void extract(Position position, const std::vector<std::string>& pv) {
    const Color attacker = position.side_to_move();
    const bool ambiguous_final = pv.size() <= 13;
    std::deque<StateInfo> states;
    MoveList moves;
    for (std::size_t ply = 0; ply < pv.size(); ++ply) {
        const bool attack = position.side_to_move() == attacker;
        if (attack) movegen::generate_moves<GenType::Checks>(position, moves);
        else movegen::generate_moves<GenType::All>(position, moves);
        std::size_t correct_idx = moves.size();
        for (std::size_t i = 0; i < moves.size(); ++i) {
            if (position.move_to_usi(moves[i]) == pv[ply]) {
                correct_idx = i;
                break;
            }
        }
        if (correct_idx == moves.size()) throw std::runtime_error("illegal PV move " + pv[ply]);
        if (attack && moves.size() > 1 && !(ambiguous_final && ply + 1 == pv.size())) {
            std::cout << position.position_key() << ' ' << correct_idx;
            const int king = position.find_king(opposite(attacker));
            if (king < 0) throw std::runtime_error("missing defender king");
            for (const CompactMove move : moves) {
                const auto features =
                    tsume_ordering::features(move, position.piece_at(move.to()), king, attacker);
                std::uint32_t encoded = 0;
                for (const int f : features) {
                    if (f < 0 || f >= tsume_ordering::kFeatureCount || f > 255) {
                        throw std::runtime_error("feature index out of range");
                    }
                    encoded = (encoded << 8) + static_cast<std::uint32_t>(f);
                }
                std::cout << ' ' << encoded;
            }
            std::cout << '\n';
        } else if (attack) {
            std::cout << position.position_key() << " -1\n";
        }
        position.do_move(moves[correct_idx], states.emplace_back());
    }
    if (position.has_legal_move() || !position.is_in_check(position.side_to_move())) {
        throw std::runtime_error("PV does not end in checkmate");
    }
}

void benchmark(TsumeDfpnSearch& solver, Position position, const std::vector<std::string>& pv, int ms) {
    using Clock = std::chrono::steady_clock;
    const std::atomic_bool stop{false};
    const Color defender = opposite(position.side_to_move());
    const auto begin = Clock::now();
    const auto result = solver.solve_line(position, position.side_to_move(),
                                          TsumeDfpnSearch::kNoPlyLimit, ms, stop);
    const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    std::string status = "unknown";
    if (result.status == TsumeDfpnSearch::Status::NoMate ||
        result.status == TsumeDfpnSearch::Status::TooLong) {
        status = "wrong";
    }
    if (result.status == TsumeDfpnSearch::Status::Mate) {
        status = "proof";
        const int length = static_cast<int>(pv.size());
        if (result.plies < length ||
            (result.exact && (result.plies != length || position.move_to_usi(result.move) != pv.front()))) {
            status = "wrong";
        } else if (result.exact && !result.line.empty()) {
            bool valid = result.line.size() == pv.size();
            std::deque<StateInfo> states;
            for (const auto& move : result.line) {
                const CompactMove cm = CompactMove::from_move(move);
                if (!position.is_legal_move(cm)) {
                    valid = false;
                    break;
                }
                position.do_move(cm, states.emplace_back());
                if (position.side_to_move() == defender && !position.is_in_check(defender)) {
                    valid = false;
                    break;
                }
            }
            status = valid && !position.has_legal_move() && position.is_in_check(position.side_to_move())
                         ? "solved" : "wrong";
        }
    }
    std::cout << status << ' ' << result.nodes << ' ' << seconds << '\n';
}

}  // namespace

int main(int argc, char** argv) try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    const bool extract_mode = argc == 2 && std::string_view(argv[1]) == "extract";
    const bool learned = argc == 4 && std::string_view(argv[3]) == "--learned-order";
    if (!extract_mode && !((argc == 3 || learned) && std::string_view(argv[1]) == "bench")) {
        throw std::runtime_error("expected extract or bench <milliseconds> [--learned-order]");
    }
    int ms = 0;
    if (!extract_mode && !parse_strict_positive_int(argv[2], ms)) {
        throw std::runtime_error("positive integer time limit required");
    }
    shogi::TsumeDfpnSearch solver;
    solver.set_use_learned_order(learned);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto split = line.find(" moves ");
        shogi::Position pos;
        if (split == std::string::npos || !pos.set_sfen(line.substr(0, split), true)) {
            throw std::runtime_error("bad SFEN: " + line);
        }
        std::istringstream in(line.substr(split + 7));
        std::vector<std::string> pv;
        for (std::string move; in >> move;) pv.push_back(move);
        if (pv.empty() || pv.size() % 2 == 0) throw std::runtime_error("expected odd length attack PV");
        if (extract_mode) extract(pos, pv);
        else benchmark(solver, pos, pv, ms);
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

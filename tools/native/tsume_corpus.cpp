// Read "SFEN moves USI..." records on stdin. The Python training/benchmark driver
// handles grouped splits. All legal move generation and feature extraction is native.
#include "tsume_dfpn.h"
#include "tsume_ordering.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace shogi;

void extract(Position position, const std::vector<std::string>& pv) {
    const Color attacker = position.side_to_move();
    const bool ambiguous_final = pv.size() <= 13;
    std::vector<Move> moves;
    for (std::size_t ply = 0; ply < pv.size(); ++ply) {
        const bool attack = position.side_to_move() == attacker;
        if (attack) position.generate_checking_moves(moves);
        else position.generate_legal_moves(moves);
        const auto correct = std::find_if(moves.begin(), moves.end(), [&](const Move& move) {
            return position.move_to_usi(move) == pv[ply];
        });
        if (correct == moves.end()) throw std::runtime_error("illegal PV move " + pv[ply]);
        if (attack && moves.size() > 1 && !(ambiguous_final && ply + 1 == pv.size())) {
            std::cout << position.position_key() << ' ' << (correct - moves.begin());
            const int king = position.find_king(opposite(attacker));
            for (const Move& move : moves) {
                const auto features = tsume_ordering::features(move, position.piece_at(move.to), king, attacker);
                // Encode the four feature indices into one decimal number for transport.
                std::uint32_t encoded = 0;
                for (const int f : features) encoded = (encoded << 8) + static_cast<std::uint32_t>(f);
                std::cout << ' ' << encoded;
            }
            std::cout << '\n';
        } else if (attack) {
            // Reserve even forced moves and ambiguous finals for their split.
            std::cout << position.position_key() << " -1\n";
        }
        MoveUndo undo;
        position.make_move(*correct, undo);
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
        result.status == TsumeDfpnSearch::Status::TooLong) status = "wrong";
    if (result.status == TsumeDfpnSearch::Status::Mate) {
        status = "proof";
        const int length = static_cast<int>(pv.size());
        if (result.plies < length ||
            (result.exact && (result.plies != length || position.move_to_usi(result.move) != pv.front()))) {
            status = "wrong";
        } else if (result.exact && !result.line.empty()) {
            bool valid = result.line.size() == pv.size();
            for (const auto& move : result.line) {
                if (!position.is_legal_move(move)) {
                    valid = false;
                    break;
                }
                MoveUndo undo;
                position.make_move(move, undo);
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
    const bool extract_mode = argc == 2 && std::string(argv[1]) == "extract";
    const bool learned = argc == 4 && std::string(argv[3]) == "--learned-order";
    if (!extract_mode && !((argc == 3 || learned) && std::string(argv[1]) == "bench")) {
        throw std::runtime_error("expected extract or bench <milliseconds> [--learned-order]");
    }
    const int ms = extract_mode ? 0 : std::stoi(argv[2]);
    if (!extract_mode && ms <= 0) throw std::runtime_error("positive time limit required");
    shogi::TsumeDfpnSearch solver;
    solver.set_use_learned_order(learned);
    std::string line;
    while (std::getline(std::cin, line)) {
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

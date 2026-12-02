// Stateful match referee using the engine's rules, independently of USI bestmove/score.
// Input: position startpos [moves ...], position sfen <sfen> [moves ...], move <usi>.
// Output TSV: state, side, outcome, reason, SFEN, space-separated legal moves.
#include "position.h"
#include "usi_protocol.h"

#include <iostream>
#include <sstream>
#include <string>

namespace {
using namespace shogi;

void state(const Position& pos) {
    const auto terminal = pos.terminal_status();
    const auto moves = pos.generate_legal_moves();
    const char* outcome = usi::terminal_outcome_text(terminal);
    const char* reason = usi::terminal_reason_text(terminal);
    if (!terminal.is_terminal() && moves.empty()) {
        outcome = "loss";
        reason = pos.is_in_check(pos.side_to_move()) ? "checkmate" : "no_legal_moves";
    }
    std::cout << "state\t" << (pos.side_to_move() == Color::Black ? "b" : "w")
              << '\t' << outcome << '\t' << reason << '\t' << pos.to_sfen() << '\t';
    for (std::size_t i = 0; i < moves.size(); ++i) {
        if (i) std::cout << ' ';
        std::cout << pos.move_to_usi(moves[i]);
    }
    std::cout << std::endl;
}

bool set_position(Position& pos, const std::string& line) {
    Position next;
    PositionRules rules;
    rules.max_moves_to_draw = 0;  // The runner records its explicit ply-cap draws.
    rules.entering_king_rule = EnteringKingRule::CSARule24;
    next.set_rules(rules);
    usi::PositionLoadOptions options;
    options.reject_after_terminal = true;
    if (!usi::load_position_from_tokens(usi::split_tokens(line), 1, next, options)) return false;
    pos = next;
    return true;
}
}  // namespace

int main() {
    shogi::Position pos;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string command, move, extra;
        in >> command;
        bool valid = false;
        if (command == "quit") break;
        if (command == "position") valid = set_position(pos, line);
        if (command == "move" && (in >> move) && !(in >> extra) &&
            !pos.terminal_status().is_terminal()) valid = pos.apply_usi_move(move);
        if (valid) state(pos);
        else std::cout << "error\tinvalid command or illegal move" << std::endl;
    }
}

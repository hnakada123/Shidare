#include "usi_format.h"

#include <deque>
#include <ostream>
#include <sstream>

#include "usi_protocol.h"

namespace shogi::usi {

namespace {

std::string extract_ponder_move(const std::string& pv) {
    std::istringstream iss(pv);
    std::string first;
    std::string second;
    if (iss >> first >> second) {
        return second;
    }
    return {};
}

}  // namespace

std::string format_usi_pv(const Position& snapshot, const std::vector<Move>& line) {
    Position work = snapshot;
    std::deque<StateInfo> states;
    std::string pv;
    for (const Move& move : line) {
        if (!pv.empty()) pv += ' ';
        pv += work.move_to_usi(move);
        work.do_move(CompactMove::from_move(move), states.emplace_back());
    }
    return pv;
}

void write_bestmove(const SearchResult& result,
                    const Position& snapshot,
                    int resign_value,
                    bool show_ponder) {
    if (result.terminal.outcome == TerminalOutcome::Win &&
        result.terminal.reason == TerminalReason::DeclarationWin) {
        ProtocolOutput{} << "bestmove win" << std::endl;
        return;
    }
    if (result.terminal.is_terminal()) {
        ProtocolOutput{} << "info string terminal " << terminal_reason_text(result.terminal) << " "
                         << terminal_outcome_text(result.terminal) << std::endl;
        ProtocolOutput{} << "bestmove resign" << std::endl;
        return;
    }
    if (!result.has_best_move || result.score_cp <= -resign_value) {
        ProtocolOutput{} << "bestmove resign" << std::endl;
        return;
    }

    ProtocolOutput out;
    out << "bestmove " << snapshot.move_to_usi(result.best_move);
    if (show_ponder) {
        const std::string ponder = extract_ponder_move(result.pv);
        if (!ponder.empty()) {
            out << " ponder " << ponder;
        }
    }
    out << std::endl;
}

void write_search_info(const SearchInfo& info) {
    ProtocolOutput out;
    out << "info depth " << info.depth << " seldepth " << info.seldepth;
    if (info.show_multipv) {
        out << " multipv " << info.multipv;
    }
    if (info.has_score) {
        if (const auto mate = Search::mate_distance(info.score_cp)) {
            out << " score mate " << *mate;
        } else {
            out << " score cp " << info.score_cp;
        }
        if (info.score_bound == ScoreBound::Lower) out << " lowerbound";
        if (info.score_bound == ScoreBound::Upper) out << " upperbound";
    }
    out << " nodes " << info.nodes << " time " << info.elapsed_ms
        << " nps " << compute_nps(info.nodes, info.elapsed_ms)
        << " hashfull " << info.hashfull_permille;
    if (info.cpuload_permille >= 0) out << " cpuload " << info.cpuload_permille;
    if (!info.current_move.empty()) out << " currmove " << info.current_move;
    if (info.current_move_number > 0) out << " currmovenumber " << info.current_move_number;
    if (!info.pv.empty()) out << " pv " << info.pv;
    out << std::endl;
    for (std::size_t i = 0; i < info.current_lines.size(); ++i) {
        out << "info currline " << (i + 1);
        if (!info.current_lines[i].empty()) out << " " << info.current_lines[i];
        out << '\n';
    }
    for (const auto& line : info.refutations) {
        if (!line.empty()) out << "info refutation " << line << '\n';
    }
}

void write_mate_info(const TsumeProgressInfo& info,
                     const Position& snapshot,
                     bool root_is_and) {
    ProtocolOutput out;
    out << "info depth " << info.depth << " seldepth " << info.seldepth;
    if (info.show_multipv) {
        out << " multipv " << info.multipv;
    }
    if (info.has_mate) {
        if (root_is_and) {
            if (info.mate_plies == 0) out << " score mate -0";
            else out << " score mate -" << info.mate_plies;
        } else {
            out << " score mate " << info.mate_plies;
        }
        // KomoringHeights / 対応 GUI 互換のため、最短未確定の N 手詰み通知には upperbound を付与する。
        if (info.upperbound) out << " upperbound";
    } else if (info.has_score_cp) {
        out << " score cp " << info.score_cp;
    }
    out << " nodes " << info.nodes << " time " << info.elapsed_ms
        << " nps " << compute_nps(info.nodes, info.elapsed_ms)
        << " hashfull " << info.hashfull_permille;
    if (info.currmove.is_valid()) {
        out << " currmove " << snapshot.move_to_usi(info.currmove);
    }
    if (!info.pv.empty()) {
        out << " pv " << format_usi_pv(snapshot, info.pv);
    }
    out << std::endl;
}

void write_tsume_result(const TsumeResult& result, const Position& snapshot) {
    ProtocolOutput{} << "tsume " << tsume_status_text(result.status) << " move "
                     << (result.move.is_valid() ? snapshot.move_to_usi(result.move) : "none")
                     << " plies " << result.plies << " nodes " << result.nodes << std::endl;
}

}  // namespace shogi::usi

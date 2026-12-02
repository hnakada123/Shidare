"""先後を入れ替えた対局の共通部分: 対局ループ、保存棋譜の再生、対の集計、開始局面の検査。

各ランナー（match_book / match_search / compare_books）は探索・時計・記録項目だけを持ち、
終局判定、手数上限、反則負け、勝ち点、対の作り方はここで共有する。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import re
import statistics

from .stats import book_score, paired_interval, pentanomial, sprt
from .usi import MOVE, position_command

SIDES = ('b', 'w')
OPENING_ID = re.compile(r'[a-z0-9_]+')
PLY_CAP = 'runner_ply_cap'


@dataclass
class GameRecord:
    """対局結果。outcome は final['side']（最後の手番側）から見た win / loss / draw。"""
    moves: list
    events: list
    final: dict
    outcome: str
    reason: str
    forfeit_side: str | None = None

    def score(self, side):
        return book_score(self.outcome, self.final['side'], side)


def play_game(referee, opening_moves, max_plies, search, accept=None, forfeit=None, forfeits=()):
    """opening_moves から審判が終局とするか max_plies に達する（引き分け runner_ply_cap）まで指す。

    search(state, moves) -> (event, failure): 手番側の探索。event['move'] が応手、failure は
    探索側で決まった反則（時間切れなど）か None。応手が 'resign' なら 'resignation'、
    それ以外の非合法手なら 'illegal_move'。failure が forfeits にあれば手番側の負け
    （forfeit(event, failure) が記録を直す）、なければ対局ごと RuntimeError。
    合法手は accept(event) の後に盤に反映する。
    """
    moves, events = list(opening_moves), []
    state = referee.state(position_command(moves))
    while state['outcome'] == 'none' and len(moves) < max_plies:
        event, failure = search(state, moves)
        if not failure and event['move'] == 'resign':
            failure = 'resignation'
        elif not failure and event['move'] not in state['legal']:
            failure = 'illegal_move'
        if failure:
            if failure not in forfeits:
                raise RuntimeError(f'{failure}: {event}, state={state}')
            if forfeit:
                forfeit(event, failure)
            events.append(event)
            return GameRecord(moves, events, state, 'loss', failure, state['side'])
        if accept:
            accept(event)
        events.append(event)
        moves.append(event['move'])
        state = referee.state('move ' + event['move'])
    if state['outcome'] == 'none':
        return GameRecord(moves, events, state, 'draw', PLY_CAP)
    return GameRecord(moves, events, state, state['outcome'], state['reason'])


class Replay:
    """保存棋譜の再生。check(event) で手番・手数、apply(move) で合法性、result() で終局を確かめる。

    play_game と同じ規則（終局後・手数上限後の手はなし、反則は手番側の負け、上限で引き分け）。
    """
    def __init__(self, referee, opening_moves, max_plies, label):
        self.referee, self.max_plies, self.label = referee, max_plies, label
        self.moves = list(opening_moves)
        self.state = referee.state(position_command(self.moves))

    def fail(self, message):
        raise ValueError(f'{self.label}: {message}')

    def check(self, event):
        if self.state['outcome'] != 'none' or len(self.moves) >= self.max_plies:
            self.fail(f'event after terminal state or ply cap at {len(self.moves) + 1}')
        if event['ply'] != len(self.moves) + 1 or event['side'] != self.state['side']:
            self.fail(f'event mismatch at {len(self.moves) + 1}')

    def apply(self, move):
        if move not in self.state['legal']:
            self.fail(f'illegal move at {len(self.moves) + 1}')
        self.moves.append(move)
        self.state = self.referee.state('move ' + move)

    def result(self, failure=None):
        """(outcome, reason)。failure は記録された反則負け。"""
        if failure:
            return 'loss', failure
        if self.state['outcome'] == 'none':
            if len(self.moves) != self.max_plies:
                self.fail('unfinished game')
            return 'draw', PLY_CAP
        return self.state['outcome'], self.state['reason']


def pair_means(games, side_key, score_key, complete_only=False):
    """開始局面（opening_id）ごとの先後の組の平均点。入力順を保つ。

    complete_only=False なら欠けた組は ValueError、True なら欠けた組を除く。
    """
    pairs = defaultdict(list)
    for game in games:
        pairs[game['opening_id']].append(game)
    complete = [p for p in pairs.values() if len(p) == 2 and {g[side_key] for g in p} == set(SIDES)]
    if not complete_only and len(complete) != len(pairs):
        raise ValueError('Incomplete color-swapped pair')
    return [statistics.fmean(g[score_key] for g in pair) for pair in complete]


def pair_summary(means):
    """対の平均の要約: 組数、平均、五項度数、対のブートストラップ 95% 区間（2組以上）。"""
    return {'pairs': len(means), 'score_rate': statistics.fmean(means) if means else None,
            'pentanomial': pentanomial(means),
            'paired_bootstrap_95_percent_interval': paired_interval(means) if len(means) > 1 else None}


def check_openings(openings, referee=None):
    """ID（ファイル名になる英小文字・数字・_）の一意性、手の書式、（審判があれば）非終局を確かめる。"""
    identifiers = [o['id'] for o in openings]
    if not openings or len(set(identifiers)) != len(identifiers):
        raise ValueError('Opening suite is empty or contains duplicate IDs')
    for opening in openings:
        if not isinstance(opening['id'], str) or not OPENING_ID.fullmatch(opening['id']):
            raise ValueError(f'Invalid opening ID: {opening["id"]!r}')
        moves = opening.get('moves')
        if not isinstance(moves, list) or any(not isinstance(m, str) or not MOVE.fullmatch(m) for m in moves):
            raise ValueError(f'Invalid opening move list: {opening["id"]}')
        if referee is not None and referee.state(position_command(moves))['outcome'] != 'none':
            raise ValueError(f'Terminal opening: {opening["id"]}')


# エンジン同士の対局（match_search）の手番ごとの指示と集計。検証器（validate_matches）と共有する。
FORFEITS = ('timeout', 'engine_exit', 'illegal_move', 'resignation')


def game_id(condition, opening, side):
    return f'{condition["id"]}-{opening["id"]}-{side}'


def command_and_deadline(condition, clocks, side, clock_tolerance_ms, response_timeout_ms):
    """(go コマンド, 応答期限 ms, 持ち時間 ms または None)。clock は秒読み込みの残り時間。"""
    mode = condition['mode']
    if mode == 'nodes':
        return f'go nodes {condition["nodes"]}', response_timeout_ms, None
    if mode == 'movetime':
        available = condition['movetime_ms']
        command = f'go movetime {available}'
    else:
        increment, byoyomi = condition['increment_ms'], condition['byoyomi_ms']
        available = clocks[side] + byoyomi
        command = (f'go btime {max(0, int(clocks["b"]))} wtime {max(0, int(clocks["w"]))}'
                   f' binc {increment} winc {increment} byoyomi {byoyomi}')
    return command, max(1, available + clock_tolerance_ms), available


def candidate_summary(games):
    """候補エンジン側から見た集計。欠けた先後の組があれば ValueError。"""
    counts = Counter(g['candidate_score'] for g in games)
    summary = pair_summary(pair_means(games, 'candidate_side', 'candidate_score'))
    return {'games': len(games), 'pairs': summary['pairs'], 'wins': counts[1], 'losses': counts[0],
            'draws': counts[0.5], 'score_rate': summary['score_rate'], 'pentanomial': summary['pentanomial'],
            'paired_bootstrap_95_percent_interval': summary['paired_bootstrap_95_percent_interval'],
            'terminal_reasons': dict(Counter(g['terminal_reason'] for g in games))}


def sprt_status(games, group, elo0, elo1, alpha, beta, min_pairs):
    """group の開始局面だけで、候補側の対の平均に五項 SPRT をかける。"""
    means = pair_means([g for g in games if g['group'] == group], 'candidate_side', 'candidate_score')
    result = sprt(means, elo0, elo1, alpha, beta, min_pairs)
    return {'model': result.pop('model'), 'group': group, **result}

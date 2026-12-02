"""対局・解析に使うプロセス: 審判（match_referee）と USI エンジン。

Engine が USI の初期化（オプション仕様の読取り、基本プロファイル＋上書き、isready の検査）と
探索（go）を受け持つ。Player / Teacher / SearchPlayer は用途ごとのオプションプロファイルと結果の形。
"""
from pathlib import Path
import re
import time

from .usi import (LineProcess, MOVE, ResponseFailure, completed_iteration, exact_infos, is_book_hit,
                  parse_info, position_command, principal, search_record, teacher_record)

READY_FAILURE = re.compile(r'\b(error|failed|failure|invalid)\b', re.I)

# 教師・解析用。広告されているものだけ送る。
TEACHER_PROFILE = {'Threads': '1', 'Hash': '32', 'USI_Hash': '32', 'MultiPV': '1',
                   'USI_OwnBook': 'false', 'OwnBook': 'false', 'USI_LimitStrength': 'false',
                   'USI_Ponder': 'false', 'ResignValue': '99999', 'BookFile': 'no_book',
                   'PvInterval': '0', 'MaxMovesToDraw': '0', 'EnteringKingRule': 'CSARule24'}
# 定跡比較・定跡解析の対局者（Shidare 自身）。
PLAYER_PROFILE = {'Threads': 1, 'Hash': 16, 'MultiPV': 1, 'USI_Ponder': 'false',
                  'USI_LimitStrength': 'false', 'ResignValue': 99999, 'MaxMovesToDraw': 0,
                  'EnteringKingRule': 'CSARule24'}


class Referee(LineProcess):
    def state(self, command):
        self.send(command)
        fields = self.receive().split('\t')
        if len(fields) != 6 or fields[0] != 'state':
            raise RuntimeError(f'Referee rejected {command!r}: {fields}')
        return {'side': fields[1], 'outcome': fields[2], 'reason': fields[3],
                'sfen': fields[4], 'legal': set(fields[5].split())}


def replay(referee, command, moves, label='Move list'):
    """command の局面、続いて moves を1手ずつ指した後の局面を順に返す。

    書式違い・非合法・終局後の手は ValueError。終局で止めてよい呼び出し側はそこで反復をやめる。
    state() だけを持つ審判（テスト用の代役を含む）で動く。
    """
    state = referee.state(command)
    yield state
    for move in moves:
        if (not isinstance(move, str) or not MOVE.fullmatch(move) or state['outcome'] != 'none'
                or move not in state['legal']):
            raise ValueError(f'{label} contains an illegal move: {move!r}')
        state = referee.state('move ' + move)
        yield state


def parse_options(lines):
    """`option name X type ...` 行から {X: 'type 以降'}。"""
    return {m[1]: m[2] for line in lines if (m := re.match(r'^option name (.+?) type (.+)$', line))}


class Engine(LineProcess):
    """USI エンジン 1 プロセス。

    profile の項目は広告されたものだけ送る（キーが名前の tuple なら最初に広告された名前）。
    overrides はすべて広告されていなければ ValueError。spin の範囲外も ValueError。
    isready の応答に error/failed/failure/invalid があれば RuntimeError（評価関数の黙った差し替えを防ぐ）。
    """
    label = 'Engine'

    def __init__(self, executable, profile=None, overrides=None, ready_timeout=120):
        super().__init__([str(Path(executable).resolve())])
        try:
            self.send('usi')
            lines = self.until('usiok')
            self.identity = [line for line in lines if line.startswith('id ')]
            self.specifications = parse_options(lines)
            overrides = dict(overrides or {})
            missing = sorted(overrides.keys() - self.specifications.keys())
            if missing:
                raise ValueError(f'{self.label} does not expose requested options: {missing}')
            self.options = {}
            for names, value in (profile or {}).items():
                name = next((n for n in (names if isinstance(names, tuple) else (names,))
                             if n in self.specifications), None)
                if name:
                    self.options[name] = value
            self.options.update(overrides)
            for name, value in self.options.items():
                if any(c in f'{name}{value}' for c in '\r\n'):
                    raise ValueError('Newline in USI option')
                limits = re.search(r'^spin .*\bmin (-?\d+) max (-?\d+)\b', self.specifications[name])
                if limits and (not re.fullmatch(r'-?\d+', str(value)) or
                               not int(limits[1]) <= int(value) <= int(limits[2])):
                    raise ValueError(f'Option outside advertised range: {name}={value}')
                self.send(f'setoption name {name} value {value}')
            self.send('isready')
            self.ready_output = self.until('readyok', timeout=ready_timeout)
            if any(READY_FAILURE.search(line) for line in self.ready_output):
                raise RuntimeError(f'{self.label} initialization failed: {self.ready_output}')
            self.send('usinewgame')
        except BaseException:
            # 初期化中は with / ExitStack の終了処理がまだ登録されていない。
            self.close()
            raise

    def go(self, position, command, timeout):
        """position と go を送り bestmove まで待つ（timeout 秒）。

        {'lines', 'move', 'elapsed_ms', 'failure'} を返す。failure は None、'timeout'（プロセスは kill）
        または 'engine_exit'。lines は途中までの出力も含む。
        """
        self.send(position)
        started = time.monotonic()
        self.send(command)
        try:
            lines, failure = self.until('bestmove ', timeout=timeout), None
        except ResponseFailure as error:
            lines, failure = error.lines, error.failure
        elapsed_ms = (time.monotonic() - started) * 1000
        if failure == 'timeout' and self.process.poll() is None:
            self.process.kill()
        fields = lines[-1].split() if lines and not failure else []
        return {'lines': lines, 'move': fields[1] if len(fields) > 1 else None,
                'elapsed_ms': elapsed_ms, 'failure': failure}

    def analyze(self, command, go, timeout):
        """教師の1探索 -> (bestmove, {depth, score_type: 'cp', score_cp} または None)。

        MultiPV 1 番の最も深い正確な評価値を使う。詰みや上下界だけなら None。定跡は RuntimeError。
        """
        result = self.go(command, go, timeout)
        self.last_lines = result['lines']
        if result['failure']:
            raise ResponseFailure(result['failure'], result['lines'])
        if is_book_hit(result['lines']):
            raise RuntimeError('Teacher used an opening book')
        info = principal(result['lines'])
        if info is None or info.score.kind != 'cp':
            return result['move'], None
        return result['move'], dict(depth=info.depth or 0, score_type='cp', score_cp=info.score.value)


def move_score(lines, move):
    """最も深い完了反復での move の評価値（なければその深さの最善）の search record。"""
    _, infos = completed_iteration(lines)
    info = infos.get(move) or max(infos.values(), key=lambda i: i.score.ordinal, default=None)
    return search_record(info) if info else None


class Player(Engine):
    """定跡比較・定跡解析の対局者。book_path があれば定跡を読み込めたことを確認する。"""
    label = 'Player'

    def __init__(self, executable, book_path=None, analysis=False, overrides=None):
        overrides = dict(overrides or {}, USI_AnalyseMode=str(analysis).lower(),
                         USI_OwnBook=str(book_path is not None).lower())
        if book_path:
            overrides.update(BookDir=str(book_path.resolve().parent), BookFile=book_path.name)
        super().__init__(executable, PLAYER_PROFILE, overrides)
        if book_path and not any('book loaded ' in line for line in self.ready_output):
            self.close()
            raise RuntimeError(f'Book not loaded: {self.ready_output}')

    def search(self, history, nodes):
        return self.search_command(history, f'go nodes {nodes}')

    def search_command(self, history, command, timeout=120, watchdog=False):
        """watchdog=True なら応答期限切れを例外にせず move=None の記録にする（時計対局の時間切れ判定用）。"""
        result = self.go(position_command(history), command, timeout)
        if watchdog and result['failure'] == 'timeout':
            return {'move': None, 'book_hit': False, 'score': None, 'elapsed_ms': result['elapsed_ms'],
                    'watchdog': True}
        if result['failure']:
            raise ResponseFailure(result['failure'], result['lines'])
        return {'move': result['move'], 'book_hit': is_book_hit(result['lines']),
                'score': move_score(result['lines'], result['move']), 'elapsed_ms': result['elapsed_ms']}


class Teacher(Engine):
    """外部教師・解析用エンジン。options は 'Name=Value' の列。"""
    label = 'Teacher'

    def __init__(self, executable, options):
        overrides = {}
        for setting in options:
            if '=' not in setting:
                raise ValueError('--option must be Name=Value')
            name, value = setting.split('=', 1)
            overrides[name] = value
        super().__init__(executable, TEACHER_PROFILE, overrides)


class SearchPlayer(Engine):
    """エンジン同士の対局者。応答期限切れ・異常終了は例外でなく結果の failure に記録する。"""
    label = 'Engine'

    def __init__(self, executable, threads, hash_mb, options):
        profile = {'Threads': threads, ('Hash', 'USI_Hash'): hash_mb, 'MultiPV': 1, 'USI_Ponder': 'false',
                   'USI_OwnBook': 'false', 'BookFile': 'no_book', 'USI_LimitStrength': 'false',
                   'USI_AnalyseMode': 'false', 'ResignValue': 99999, 'MaxMovesToDraw': 0,
                   'EnteringKingRule': 'CSARule24'}
        # 複数スレッドを要求したのに Threads がなければ比較にならない。
        overrides = dict(options, **({'Threads': threads} if threads > 1 else {}))
        super().__init__(executable, profile, overrides)

    def search(self, history, command, timeout_ms):
        result = self.go(position_command(history), command, timeout_ms / 1000)
        lines = result['lines']
        score = move_score(lines, result['move'])
        metrics = {}
        for info in filter(None, map(parse_info, lines)):
            if info.string is None:
                metrics.update((name, getattr(info, name)) for name in
                               ('depth', 'seldepth', 'nodes', 'time', 'nps', 'hashfull')
                               if getattr(info, name) is not None)
        return {'move': result['move'], 'book_hit': is_book_hit(lines),
                'score': score, 'completed_depth': score['depth'] if score else 0,
                'nodes': metrics.get('nodes', 0), 'engine_time_ms': metrics.get('time'),
                'metrics': metrics, 'elapsed_ms': result['elapsed_ms'], 'failure': result['failure'],
                'command': command, 'response_timeout_ms': timeout_ms}


def parent_score(score, root_move):
    value = -score['value']
    if score['type'] == 'mate' and score.get('distance_known', True):
        value += 1 if value > 0 else -1
    return dict(score, value=value, pv=[root_move] + score.get('pv', []))


def teacher_move_comparison(teacher, referee, command, moves, nodes=100000, depth=10, timeout=120):
    """Compare legal children at one completed fixed depth, in parent perspective.

Some installed USI engines fail to restrict DROP searchmoves. Applying the root
move first is portable. A node cap may interrupt an iteration; in that case both
nonterminal children are rerun at a lower common completed depth. `depth` in the
result counts the root move, while `child_depth` is the requested teacher depth.
"""
    if depth < 1 or nodes < 1 or not moves or len(set(moves)) != len(moves):
        raise ValueError('Invalid child-comparison settings')
    root = referee.state(command)
    if any(move not in root['legal'] for move in moves):
        raise ValueError('Comparison includes an illegal root move')
    children, terminals = {}, {}
    for move in moves:
        referee.state(command)
        state = referee.state('move ' + move)
        child_command = command + (' ' if ' moves ' in command else ' moves ') + move
        if state['outcome'] == 'none':
            children[move] = child_command
        elif state['outcome'] == 'draw':
            terminals[move] = dict(type='cp', value=0, pv=[move], terminal_reason=state.get('reason'))
        else:
            sign = 1 if state['outcome'] == 'loss' else -1
            kind = 'mate' if state.get('reason') == 'checkmate' else 'terminal'
            terminals[move] = dict(type=kind, value=sign, pv=[move], distance_known=True,
                                   terminal_reason=state.get('reason'))
    attempts = {move: [] for move in children}
    target = depth
    while target >= 1:
        snapshots = {}
        for move, child_command in children.items():
            teacher.send('setoption name MultiPV value 1')
            teacher.send(child_command)
            teacher.send(f'go depth {target} nodes {nodes}')
            lines = teacher.until('bestmove ', timeout=timeout)
            if is_book_hit(lines):
                raise RuntimeError('Teacher used a book during child comparison')
            # MultiPV=1: use the latest exact PV score at each depth.
            snapshots[move] = {info.depth: teacher_record(info)
                               for info in exact_infos(lines, decisive_cp=False) if info.depth <= target}
            attempts[move].append(dict(requested_depth=target, exact_completed_depths=sorted(snapshots[move]),
                                       final_output=lines[-5:]))
        if all(target in values for values in snapshots.values()):
            scores = dict(terminals)
            scores.update({move: parent_score(values[target], move) for move, values in snapshots.items()})
            return dict(depth=target + 1, child_depth=target, scores=scores,
                        method='fixed-depth-child-search', nodes_per_child=nodes, child_searches=attempts)
        common = set.intersection(*(set(values) for values in snapshots.values())) if snapshots else set()
        lower = [d for d in common if d < target]
        if not lower:
            return None
        target = max(lower)
    return None

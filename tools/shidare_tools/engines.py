"""対局・解析に使うプロセス: 審判（match_referee）、USI エンジン、自己修復プール、診断プロトコル。

Engine が USI の初期化（オプション仕様の読取り、基本プロファイル＋上書き、isready の検査）と
探索（go / analyze_result）を受け持つ。Player / Teacher / SearchPlayer は用途ごとの薄い設定層、
EnginePool は並列探索向けの自己修復プロセスプール、ShidareDiagnostics は eval 系診断ラッパ。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import queue
import re
import threading
import time

from .cli import parse_usi_options
from .usi import (LineProcess, MOVE, ResponseFailure, completed_iteration, exact_by_depth,
                  exact_infos, is_book_hit, parse_info, position_command, principal,
                  search_record, searchmoves, teacher_record)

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
# 自己探索定跡生成などの常駐解析プロセス用。
SEARCH_ENGINE_PROFILE = {
    'USI_OwnBook': 'false', 'OwnBook': 'false', 'USI_AnalyseMode': 'true',
    'USI_LimitStrength': 'false', 'USI_Ponder': 'false', 'BookFile': 'no_book',
    'ResignValue': '99999', 'PvInterval': '0', 'MaxMovesToDraw': '0',
    'EnteringKingRule': 'CSARule24',
}


@dataclass(frozen=True)
class SearchResult:
    """1 探索の型付き結果。"""
    move: str | None
    score: dict | None
    lines: tuple[str, ...]
    elapsed_ms: float
    failure: str | None = None
    book_hit: bool = False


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

    def analyze_result(self, command, go, timeout) -> SearchResult:
        """教師・解析の 1 探索を型付き SearchResult として返す（副作用属性を持たない）。"""
        result = self.go(command, go, timeout)
        lines = result['lines']
        if result['failure']:
            raise ResponseFailure(result['failure'], lines)
        if is_book_hit(lines):
            raise RuntimeError('Teacher used an opening book')
        info = principal(lines)
        score = (dict(depth=info.depth or 0, score_type='cp', score_cp=info.score.value)
                 if info is not None and info.score.kind == 'cp' else None)
        return SearchResult(move=result['move'], score=score, lines=tuple(lines),
                            elapsed_ms=result['elapsed_ms'], failure=None, book_hit=False)

    def analyze(self, command, go, timeout):
        """教師の1探索 -> (bestmove, {depth, score_type: 'cp', score_cp} または None)。

        MultiPV 1 番の最も深い正確な評価値を使う。詰みや上下界だけなら None。定跡は RuntimeError。
        """
        result = Engine.analyze_result(self, command, go, timeout)
        return result.move, result.score


def move_score(lines, move):
    """最も深い完了反復での move の評価値（なければその深さの最善）の search record。"""
    _, infos = completed_iteration(lines)
    info = infos.get(move) or max(infos.values(), key=lambda i: i.score.ordinal, default=None)
    return search_record(info) if info else None


def extract_multipv(lines, requested_k):
    """Return (depth, entries) from the deepest exact completed MultiPV iteration."""
    depths = exact_by_depth(lines)
    if depths:
        full = [d for d, infos in depths.items() if len(infos) >= requested_k]
        if full:
            chosen_depth = max(full)
        else:
            max_count = max(len(infos) for infos in depths.values())
            chosen_depth = max(d for d, infos in depths.items() if len(infos) == max_count)
        chosen_infos = depths[chosen_depth]
    else:
        info = principal(lines)
        if info is None or not info.pv:
            return None, []
        chosen_depth = info.depth or 1
        chosen_infos = {info.pv[0]: info}

    entries = []
    for move, info in chosen_infos.items():
        rec = search_record(info)
        rec['move'] = move
        entries.append(rec)
    entries.sort(key=lambda e: (-e['score'], e['move']))
    return chosen_depth, entries


def start_search_engine(executable, eval_file=None, threads=None, hash_mb=None,
                        extra_options=None, multipv=1):
    """常駐解析用の USI エンジンを起動し、指定された EvalFile の NNUE 読み込みを確認する。"""
    profile = dict(SEARCH_ENGINE_PROFILE, MultiPV=str(multipv))
    if threads is not None:
        profile['Threads'] = str(threads)
    if hash_mb is not None:
        profile[('Hash', 'USI_Hash')] = str(hash_mb)
    overrides = dict(extra_options or {})
    if eval_file is not None:
        path = Path(eval_file).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'EvalFile not found: {path}')
        overrides['EvalFile'] = str(path)
    engine = Engine(executable, profile, overrides)
    if eval_file is not None:
        is_shidare = any(line.startswith('id name Shidare') for line in engine.identity)
        if is_shidare and not any('evaluation NNUE' in line for line in engine.ready_output):
            engine.close()
            raise RuntimeError(f'Shidare did not confirm NNUE load: {engine.ready_output}')
    return engine


class EnginePool:
    """異常終了・タイムアウト時に自動で再起動するスレッド安全な常駐 USI エンジンプール。"""

    def __init__(self, count, executable, eval_file=None, threads=None, hash_mb=None,
                 extra_options=None):
        self._config = (executable, eval_file, threads, hash_mb, dict(extra_options or {}))
        self._lock = threading.Lock()
        self._closed = False
        self._queue: queue.Queue[tuple[Engine, int]] = queue.Queue()
        self._engines: list[Engine] = []
        self.identity: list[str] = []
        try:
            for _ in range(count):
                eng = self._spawn()
                self._engines.append(eng)
                self._queue.put((eng, 1))
                if not self.identity:
                    self.identity = list(eng.identity)
        except BaseException:
            self.close()
            raise

    def _spawn(self):
        executable, eval_file, threads, hash_mb, extra_options = self._config
        return start_search_engine(executable, eval_file, threads, hash_mb, extra_options, multipv=1)

    def _replace_broken(self, broken: Engine):
        try:
            broken.close()
        except Exception:
            pass
        with self._lock:
            if broken in self._engines:
                self._engines.remove(broken)
            if self._closed:
                return None
        replacement = self._spawn()
        with self._lock:
            if self._closed:
                replacement.close()
                return None
            self._engines.append(replacement)
        return replacement

    def search(self, history, nodes, multipv, restricted_moves=None, depth=None,
               clear_hash=False, timeout=600):
        eng, current_mpv = self._queue.get()
        broken = False
        try:
            if clear_hash:
                eng.send('usinewgame')
            if multipv != current_mpv:
                eng.send(f'setoption name MultiPV value {multipv}')
                eng.send('isready')
                eng.until('readyok', timeout=60)
                current_mpv = multipv
            cmd = f'go nodes {nodes}'
            if depth:
                cmd += f' depth {depth}'
            if restricted_moves:
                cmd += searchmoves(restricted_moves)
            result = eng.go(position_command(history), cmd, timeout=timeout)
            if result['failure']:
                broken = True
                raise ResponseFailure(result['failure'], result['lines'])
            if is_book_hit(result['lines']):
                raise RuntimeError('Search engine used an opening book while generating book')
            done_depth, entries = extract_multipv(result['lines'], multipv)
            return {'depth': done_depth or 0, 'entries': entries, 'bestmove': result['move'],
                    'elapsed_ms': result['elapsed_ms']}
        except BaseException:
            broken = True
            raise
        finally:
            if broken:
                try:
                    replacement = self._replace_broken(eng)
                except Exception:
                    replacement = None
                if replacement is not None:
                    self._queue.put((replacement, 1))
            else:
                self._queue.put((eng, current_mpv))

    def close(self):
        with self._lock:
            self._closed = True
            engines = list(self._engines)
            self._engines.clear()
        for eng in engines:
            try:
                eng.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ShidareDiagnostics:
    """Shidare 独自の診断コマンド（eval / eval qsearch / eval sample / eval features）の単一ラッパ。"""

    @staticmethod
    def eval_static(engine, command, timeout=30) -> int:
        engine.send(command)
        engine.send('eval')
        prefix = 'info string eval '
        line = engine.until(prefix, timeout=timeout)[-1]
        return int(line[len(prefix):].split()[0])

    @staticmethod
    def eval_qsearch(engine, command, nodes, maxply, timeout=120) -> dict:
        engine.send('usinewgame')
        engine.send(command)
        engine.send(f'eval qsearch nodes {nodes} maxply {maxply}')
        prefix = 'info string qsearch '
        line = engine.until(prefix, timeout=timeout)[-1]
        return json.loads(line[len(prefix):])

    @staticmethod
    def eval_sample(engine, command, nodes, limit, seed, timeout=120) -> dict:
        engine.send('usinewgame')
        engine.send(command)
        engine.send(f'eval sample nodes {nodes} limit {limit} seed {seed}')
        prefix = 'info string samples '
        line = engine.until(prefix, timeout=timeout)[-1]
        return json.loads(line[len(prefix):])

    @staticmethod
    def eval_features(engine, sfen, feature_names, timeout=30) -> list[float]:
        engine.send('position sfen ' + sfen)
        engine.send('eval features')
        prefix = 'info string eval_features '
        lines = engine.until(prefix, timeout=timeout)
        result = json.loads(lines[-1][len(prefix):])
        if result.get('perspective') != 'black' or tuple(result.get('names', ())) != tuple(feature_names):
            raise ValueError('Engine evaluation feature schema differs from tuner')
        if result.get('sfen', '').split() != sfen.split():
            raise ValueError('Engine rejected or changed the input SFEN: ' + sfen)
        values = result.get('values', ())
        if not isinstance(values, list) or len(values) != len(feature_names):
            raise ValueError('Invalid feature vector returned by engine')
        return values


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
        overrides = parse_usi_options(options)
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

"""USI エンジンとの行単位の通信と、USI 出力・SFEN の解析。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import total_ordering
import queue
import re
import subprocess
import threading
import time

START_KEY = 'lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b -'


def key(sfen):
    return ' '.join(sfen.split()[:3])


class ResponseFailure(RuntimeError):
    """子プロセスが期限内に応答しない（failure='timeout'）か終了した（'engine_exit'）。lines は途中までの出力。"""
    def __init__(self, failure, lines=()):
        super().__init__('Engine response timed out' if failure == 'timeout' else 'Worker exited unexpectedly')
        self.failure, self.lines = failure, list(lines)


class LineProcess:
    def __init__(self, command):
        # 他のエンジンは UTF-8 以外（Shift_JIS の info string など）も出しうる。1 バイトで読み取りを
        # 止めないよう、読めないバイトは置換文字にする（指し手・評価値の行は ASCII なので影響しない）。
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=None, text=True, encoding='utf-8', errors='replace', bufsize=1)
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        try:
            self.reader.start()
        except BaseException:
            # __enter__ より前の失敗でも子プロセスとパイプを残さない。communicate() は Windows では
            # 読み取りスレッドを起動するので、スレッドを起動できないこの場面では使わない。
            self.process.kill()
            for pipe in (self.process.stdin, self.process.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass
            self.process.wait()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                self.lines.put(line.rstrip('\r\n'))
        finally:
            # 読み取りが例外で止まっても、待っている側には終了として伝える（時間切れと誤認させない）。
            self.lines.put(None)

    def send(self, line):
        # 1 回の送信は 1 行。入力データ由来の改行で別の USI コマンドを差し込ませない。
        if any(char in line for char in '\r\n\0'):
            raise ValueError(f'USI command must be a single line: {line!r}')
        self.process.stdin.write(line + '\n')
        self.process.stdin.flush()

    def receive(self, timeout=60):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise ResponseFailure('timeout') from None
        if line is None:
            raise ResponseFailure('engine_exit')
        return line

    def until(self, prefix, timeout=60):
        """prefix で始まる行までの全行。時間切れ・終了は途中までの行を持つ ResponseFailure。"""
        deadline = time.monotonic() + timeout
        lines = []
        while True:
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0:
                    raise ResponseFailure('timeout')
                line = self.receive(remaining)
            except ResponseFailure as error:
                error.lines = lines
                raise
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def close(self):
        try:
            try:
                # 既に終了した子プロセスの stdin も明示的に閉じる。
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            self.reader.join(timeout=5)
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


MATE_SCORE = 30000
DECISIVE_CP = 29000
MOVE = re.compile(r'(?:[1-9][a-i][1-9][a-i]\+?|[PLNSGBR]\*[1-9][a-i])')


def usi_moves(moves):
    """USI 形式の指し手の列を空白区切りにする。書式違い（空白や改行を含む値など）は ValueError。"""
    moves = list(moves or ())
    for move in moves:
        if not isinstance(move, str) or not MOVE.fullmatch(move):
            raise ValueError(f'Invalid USI move: {move!r}')
    return ' '.join(moves)


def position_command(moves):
    text = usi_moves(moves)
    return 'position startpos' + (' moves ' + text if text else '')


def searchmoves(moves):
    """go コマンドに付ける ' searchmoves ...'。moves が空なら空文字列。"""
    text = usi_moves(moves)
    return ' searchmoves ' + text if text else ''


@total_ordering
@dataclass(frozen=True)
class Score:
    """手番側から見た評価値。kind は 'cp'、'mate'、または審判が決めた終局の 'terminal'。

    mate の value は符号付きの手数。`mate +` / `mate -` は距離不明として ±1、distance_known=False。
    比較は ordinal 順: 勝ちの詰みはどの cp より上、短い勝ち・長い負けほど良い。
    """
    kind: str
    value: int
    distance_known: bool = True

    @property
    def cp(self):
        return self.value if self.kind == 'cp' else None

    @property
    def ordinal(self):
        """旧来の数値スコア（search record の 'score'）。詰み n 手は ±(30000 - |n|)。"""
        if self.kind == 'cp':
            return self.value
        return (MATE_SCORE - abs(self.value)) * (1 if self.value > 0 else -1)

    @property
    def losing_mate(self):
        return self.kind == 'mate' and self.value < 0

    @property
    def winning_mate(self):
        return self.kind == 'mate' and self.value > 0

    def __lt__(self, other):
        return self.ordinal < other.ordinal

    @classmethod
    def from_record(cls, record):
        """保存済みの2形式を読む: search record {score_type, score_value} と teacher score {type, value}。"""
        if record is None:
            return None
        if 'score_type' in record:
            return cls(record['score_type'], record['score_value'], record.get('distance_known', True))
        return cls(record['type'], record['value'], record.get('distance_known', True))


@dataclass(frozen=True)
class Info:
    """USI の info 1行。score が None なら評価値なし、bound は 'lowerbound' / 'upperbound' / None。"""
    depth: int | None = None
    seldepth: int | None = None
    multipv: int = 1
    score: Score | None = None
    bound: str | None = None
    nodes: int | None = None
    time: int | None = None
    nps: int | None = None
    hashfull: int | None = None
    pv: tuple = ()
    string: str | None = None

    @property
    def exact(self):
        return self.score is not None and self.bound is None


_INFO_INTEGERS = {'depth', 'seldepth', 'multipv', 'nodes', 'time', 'nps', 'hashfull'}


def parse_info(line):
    """USI の info 行を Info に。info 行でないもの、壊れた行は None。

    `info string ...` は string だけを持つ（定跡ヒット行の score/depth 語を評価値と誤読しない）。
    """
    fields = line.split()
    if not fields or fields[0] != 'info':
        return None
    values, i = {}, 1
    try:
        while i < len(fields):
            name = fields[i]
            if name == 'string':
                values['string'] = line.split(None, i + 1)[i + 1] if len(fields) > i + 1 else ''
                break
            if name == 'pv':
                values['pv'] = tuple(fields[i + 1:])
                break
            if name in _INFO_INTEGERS:
                values[name] = int(fields[i + 1])
                i += 2
            elif name == 'score':
                kind, token = fields[i + 1], fields[i + 2]
                if kind == 'cp':
                    values['score'] = Score('cp', int(token))
                elif kind == 'mate' and token in ('+', '-'):
                    values['score'] = Score('mate', 1 if token == '+' else -1, False)
                elif kind == 'mate':
                    values['score'] = Score('mate', int(token))
                else:
                    return None
                i += 3
            elif name in ('lowerbound', 'upperbound'):
                values['bound'] = name
                i += 1
            elif name in ('currmove', 'cpuload', 'currmovenumber'):
                i += 2
            elif name in ('refutation', 'currline'):
                break
            else:
                i += 1
    except (IndexError, ValueError):
        return None
    return Info(**values)


def is_book_hit(lines):
    """定跡を使った応答か。外部エンジンも含め、どの行でも大文字小文字を問わず 'book hit' を探す。"""
    return any('book hit' in line.lower() for line in lines)


def exact_infos(lines, decisive_cp=True):
    """深さ・PV・上下界でない評価値を持つ info 行。

    decisive_cp=False は |cp| >= 29000 の行を捨てる（外部エンジンが詰みを cp で表すため）。
    """
    for info in filter(None, map(parse_info, lines)):
        if (info.exact and info.depth is not None and info.pv and
                (decisive_cp or info.score.kind != 'cp' or abs(info.score.value) < DECISIVE_CP)):
            yield info


def exact_by_depth(lines, decisive_cp=True):
    """{深さ: {PV 初手: Info}}。同じ深さ・同じ初手は後の行が勝つ（初手の並びは初出順）。"""
    depths = {}
    for info in exact_infos(lines, decisive_cp):
        depths.setdefault(info.depth, {})[info.pv[0]] = info
    return depths


def completed_iteration(lines, moves=(), decisive_cp=True):
    """moves の全初手が揃った最も深い反復 -> (深さ, {初手: Info})。揃わなければ (None, {})。"""
    depths = exact_by_depth(lines, decisive_cp)
    complete = [depth for depth, infos in depths.items() if set(moves) <= infos.keys()]
    if not complete:
        return None, {}
    depth = max(complete)
    return depth, depths[depth]


def principal(lines):
    """MultiPV 1 番の最も深い正確な評価値の行（同じ深さなら後の行）。PV は要求しない。"""
    chosen = None
    for info in filter(None, map(parse_info, lines)):
        if info.exact and info.multipv == 1 and (chosen is None or (info.depth or 0) >= (chosen.depth or 0)):
            chosen = info
    return chosen


def search_record(info):
    """対局・定跡解析で保存してきた形式 {score, score_type, score_value, depth, pv, nodes}。"""
    score = info.score
    record = {'score': score.ordinal, 'score_type': score.kind, 'score_value': score.value,
              'depth': info.depth, 'pv': list(info.pv), 'nodes': info.nodes or 0}
    if not score.distance_known:
        record['distance_known'] = False
    return record


def teacher_record(info):
    """教師比較で保存してきた形式 {type, value, distance_known, pv}。"""
    return dict(type=info.score.kind, value=info.score.value,
                distance_known=info.score.distance_known, pv=list(info.pv))


def parse_search(lines):
    """{深さ: {PV 初手: search record}}。"""
    return {depth: {move: search_record(info) for move, info in infos.items()}
            for depth, infos in exact_by_depth(lines).items()}


def exact_scores(lines):
    """{深さ: {PV 初手: teacher record}}。|cp| >= 29000 は詰みの代用とみなして捨てる。"""
    return {depth: {move: teacher_record(info) for move, info in infos.items()}
            for depth, infos in exact_by_depth(lines, decisive_cp=False).items()}


def multipv_candidates(lines, count):
    """MultiPV 1..count が cp で揃った最も深い反復の [(初手, cp)]。深さを混ぜない。"""
    depths = {}
    for info in exact_infos(lines):
        if info.score.kind == 'cp':
            depths.setdefault(info.depth, {})[info.multipv] = (info.pv[0], info.score.value)
    complete = [depth for depth, moves in depths.items() if all(i in moves for i in range(1, count + 1))]
    return [depths[max(complete)][i] for i in range(1, count + 1)] if complete else []


def compare_scores(best, played):
    """手番側から見た best と played の差。詰み・終局は cp 差にしない。"""
    return dict(cp_loss=best.cp - played.cp if best.cp is not None and played.cp is not None else None,
                avoids_losing_mate=played.losing_mate and not best.losing_mate,
                misses_winning_mate=best.winning_mate and not played.winning_mate,
                avoids_terminal_loss=(played.kind == 'terminal' and played.value < 0
                                      and not (best.kind in ('terminal', 'mate') and best.value < 0)))


def significant(comparison, threshold):
    """compare_scores の結果が閾値以上の cp 損失、または詰み・終局の取り違えか。"""
    return bool(comparison.get('avoids_losing_mate') or comparison.get('misses_winning_mate')
                or comparison.get('avoids_terminal_loss')
                or (comparison.get('cp_loss') is not None and comparison['cp_loss'] >= threshold))

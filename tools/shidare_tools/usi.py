"""USI エンジンとの行単位の通信と、USI 出力・SFEN の解析。"""
from collections import defaultdict
import queue
import subprocess
import threading
import time

START_KEY = 'lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b -'


def key(sfen):
    return ' '.join(sfen.split()[:3])


class LineProcess:
    def __init__(self, command):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=None, text=True, encoding='utf-8', bufsize=1)
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        try:
            self.reader.start()
        except BaseException:
            # __enter__ より前の失敗でも子プロセスとパイプを残さない。
            self.process.kill()
            self.process.communicate()
            raise

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line.rstrip('\r\n'))
        self.lines.put(None)

    def send(self, line):
        self.process.stdin.write(line + '\n')
        self.process.stdin.flush()

    def receive(self, timeout=60):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError('Worker response timed out') from None
        if line is None:
            raise RuntimeError('Worker exited unexpectedly')
        return line

    def until(self, prefix, timeout=60):
        deadline = time.monotonic() + timeout
        lines = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError('Engine response timed out')
            line = self.receive(remaining)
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


def position_command(moves):
    return 'position startpos' + (' moves ' + ' '.join(moves) if moves else '')


def parse_search(lines):
    """Keep exact scores by completed depth, preserving mate/centipawn distinction."""
    depths = defaultdict(dict)
    for line in lines:
        fields = line.split()
        if not line.startswith('info depth ') or 'score' not in fields or 'pv' not in fields:
            continue
        if 'lowerbound' in fields or 'upperbound' in fields:
            continue
        depth = int(fields[2])
        i = fields.index('score')
        kind, value = fields[i + 1:i + 3]
        if kind not in ('cp', 'mate') or value in ('+', '-'):
            continue
        pv = fields[fields.index('pv') + 1:]
        if not pv:
            continue
        number = int(value)
        score = number if kind == 'cp' else (30000 - abs(number)) * (1 if number > 0 else -1)
        depths[depth][pv[0]] = {'score': score, 'score_type': kind, 'score_value': number,
                              'depth': depth, 'pv': pv,
                              'nodes': int(fields[fields.index('nodes') + 1]) if 'nodes' in fields else 0}
    return depths


def multipv_candidates(lines, count):
    """Use one complete exact-score iteration, never mix search depths."""
    depths = {}
    for line in lines:
        fields = line.split()
        if (not fields or fields[0] != 'info' or 'pv' not in fields or 'depth' not in fields
                or 'score' not in fields or 'lowerbound' in fields or 'upperbound' in fields):
            continue
        index = fields.index('score')
        if index + 2 >= len(fields) or fields[index + 1] != 'cp':
            continue
        depth = int(fields[fields.index('depth') + 1])
        slot = int(fields[fields.index('multipv') + 1]) if 'multipv' in fields else 1
        pv = fields.index('pv') + 1
        if pv < len(fields):
            depths.setdefault(depth, {})[slot] = (fields[pv], int(fields[index + 2]))
    complete = [depth for depth, moves in depths.items() if all(i in moves for i in range(1, count + 1))]
    return [depths[max(complete)][i] for i in range(1, count + 1)] if complete else []


def exact_scores(lines):
    """Retain exact CP/mate scores keyed by completed depth and PV root move."""
    depths = {}
    for line in lines:
        fields = line.split()
        if (not fields or fields[0] != 'info' or 'score' not in fields or 'depth' not in fields
                or 'pv' not in fields or 'lowerbound' in fields or 'upperbound' in fields):
            continue
        try:
            i, p = fields.index('score'), fields.index('pv') + 1
            kind, token = fields[i + 1:i + 3]
            if kind not in ('cp', 'mate') or p >= len(fields):
                continue
            # USI also permits mate + / -. Preserve the sign without inventing a distance.
            value = int(token) if token not in ('+', '-') else (1 if token == '+' else -1)
            if kind == 'cp' and abs(value) >= 29000:
                continue
            depth = int(fields[fields.index('depth') + 1])
        except (ValueError, IndexError):
            continue
        score = dict(type=kind, value=value, distance_known=token not in ('+', '-'), pv=fields[p:])
        depths.setdefault(depth, {})[fields[p]] = score
    return depths

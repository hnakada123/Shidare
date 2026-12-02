"""対局・解析に使うプロセス: 審判（match_referee）、対局用エンジン、教師エンジン。"""
import re
import time

from .usi import LineProcess, exact_scores, parse_search, position_command


class Referee(LineProcess):
    def state(self, command):
        self.send(command)
        fields = self.receive().split('\t')
        if len(fields) != 6 or fields[0] != 'state':
            raise RuntimeError(f'Referee rejected {command!r}: {fields}')
        return {'side': fields[1], 'outcome': fields[2], 'reason': fields[3],
                'sfen': fields[4], 'legal': set(fields[5].split())}


class Player(LineProcess):
    def __init__(self, executable, book_path=None, analysis=False):
        super().__init__([str(executable.resolve())])
        try:
            self.send('usi')
            self.identity = [line for line in self.until('usiok') if line.startswith('id name ')]
            self.send('setoption name Threads value 1\nsetoption name Hash value 16\n'
                      'setoption name MultiPV value 1\nsetoption name USI_Ponder value false\n'
                      'setoption name USI_LimitStrength value false\n'
                      'setoption name ResignValue value 99999\n'
                      'setoption name MaxMovesToDraw value 0\n'
                      'setoption name EnteringKingRule value CSARule24\n'
                      f'setoption name USI_AnalyseMode value {str(analysis).lower()}\n'
                      f'setoption name USI_OwnBook value {str(book_path is not None).lower()}')
            if book_path:
                self.send(f'setoption name BookDir value {book_path.resolve().parent}\n'
                          f'setoption name BookFile value {book_path.name}')
            self.send('isready')
            lines = self.until('readyok')
            if book_path and not any('book loaded ' in line for line in lines):
                raise RuntimeError(f'Book not loaded: {lines}')
            self.send('usinewgame')
        except BaseException:
            # 初期化中は with / ExitStack の終了処理がまだ登録されていない。
            self.close()
            raise

    def search(self, history, nodes):
        return self.search_command(history, f'go nodes {nodes}')

    def search_command(self, history, command, timeout=120):
        self.send(position_command(history))
        started = time.monotonic()
        self.send(command)
        lines = self.until('bestmove ', timeout=timeout)
        elapsed_ms = (time.monotonic() - started) * 1000
        scores = parse_search(lines)
        score = max(scores[max(scores)].values(), key=lambda x: x['score']) if scores else None
        return {'move': lines[-1].split()[1],
                'book_hit': any(line.startswith('info string book hit ') for line in lines),
                'score': score, 'elapsed_ms': elapsed_ms}


class Teacher(LineProcess):
    def __init__(self, executable, options):
        super().__init__([str(executable.resolve())])
        try:
            self.send('usi')
            lines = self.until('usiok')
            self.identity = [line for line in lines if line.startswith('id ')]
            advertised = {line.split('option name ', 1)[1].split(' type ', 1)[0]
                          for line in lines if line.startswith('option name ') and ' type ' in line}
            settings = {'Threads': '1', 'Hash': '32', 'USI_Hash': '32', 'MultiPV': '1',
                        'USI_OwnBook': 'false', 'OwnBook': 'false', 'USI_LimitStrength': 'false',
                        'USI_Ponder': 'false', 'ResignValue': '99999', 'BookFile': 'no_book',
                        'PvInterval': '0', 'MaxMovesToDraw': '0', 'EnteringKingRule': 'CSARule24'}
            for setting in options:
                if '=' not in setting:
                    raise ValueError('--option must be Name=Value')
                name, value = setting.split('=', 1)
                if name not in advertised:
                    raise ValueError(f'Teacher does not advertise option {name}')
                settings[name] = value
            for name, value in settings.items():
                if name in advertised:
                    if '\n' in name or '\n' in value or '\r' in name or '\r' in value:
                        raise ValueError('Newline in USI option')
                    self.send(f'setoption name {name} value {value}')
            self.send('isready')
            ready = self.until('readyok', timeout=120)
            if any(re.search(r'\b(error|failed|failure|invalid)\b', line, re.I) for line in ready):
                raise RuntimeError(f'Teacher initialization failed: {ready}')
        except BaseException:
            self.close()
            raise

    def analyze(self, command, go, timeout):
        self.send(command)
        self.send(go)
        lines = self.until('bestmove ', timeout=timeout)
        self.last_lines = lines
        if any('book hit' in line.lower() for line in lines):
            raise RuntimeError('Teacher used an opening book')
        chosen = None
        for line in lines:
            fields = line.split()
            if not fields or fields[0] != 'info' or 'score' not in fields:
                continue
            if 'lowerbound' in fields or 'upperbound' in fields:
                continue
            if 'multipv' in fields and fields[fields.index('multipv') + 1] != '1':
                continue
            index = fields.index('score')
            if index + 2 >= len(fields) or fields[index + 1] not in ('cp', 'mate'):
                continue
            depth = int(fields[fields.index('depth') + 1]) if 'depth' in fields else 0
            record = dict(depth=depth, score_type=fields[index + 1])
            if fields[index + 1] == 'cp':
                record['score_cp'] = int(fields[index + 2])
            if chosen is None or depth >= chosen['depth']:
                chosen = record
        return lines[-1].split()[1], chosen if chosen and chosen['score_type'] == 'cp' else None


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
            if any('book hit' in line.lower() for line in lines):
                raise RuntimeError('Teacher used a book during child comparison')
            by_depth = exact_scores(lines)
            # MultiPV=1: use the latest exact PV score at each depth.
            snapshots[move] = {d: list(scores.values())[-1] for d, scores in by_depth.items() if d <= target}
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

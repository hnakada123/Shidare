"""詰将棋コーパス（ShogiBoardQ 形式）の系統分類・学習/評価分割・手数別抽出。"""
from collections import defaultdict
import hashlib

from .sfen import parse_sfen, square_to_usi
from .usi import key as sfen_key


def lineage(line):
    """Last eight plies before mate, relative to the final king, modulo reflection.

    This is the family definition used by ShogiBoardQ's retrograde generator.
    Moving a composition or extending its opening keeps the family together.
    """
    sfen, pv = line.split(' moves ')
    position = parse_sfen(sfen)
    turn = position.side
    defender = 'w' if turn == 'b' else 'b'
    king_sq = position.king_square(defender)
    if king_sq is None:
        raise ValueError(f'Missing defending king: {sfen}')
    king = square_to_usi(king_sq)
    moves = pv.split()
    for move in moves:
        if move[:2] == king:
            king = move[2:4]
    origin_x, origin_y = int(king[0]), ord(king[1])

    def relative(sq, sign):
        return (sign * (int(sq[0]) - origin_x),
                (ord(sq[1]) - origin_y) * (1 if turn == 'b' else -1))

    return min(tuple(
        ('drop', move[0], *relative(move[2:4], sign)) if move[1] == '*' else
        ('move', *relative(move[:2], sign), *relative(move[2:4], sign), move.endswith('+'))
        for move in moves[-9:-1]) for sign in (1, -1))


def corpus(directory):
    train, test = [], []
    families = {}
    positions = set()
    for path in sorted(directory.glob('tsume_*ply_*.txt')):
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            sfen, pv = line.split(' moves ')
            root_key = sfen_key(sfen)
            if root_key in positions:
                raise ValueError(f'duplicate root: {sfen}')
            positions.add(root_key)
            if len(pv.split()) != int(path.name.split('_')[1][:-3]):
                raise ValueError(f'PV length does not match {path.name}: {sfen}')
            family = lineage(line)
            if family not in families:
                digest = hashlib.sha256(repr(family).encode('ascii')).digest()
                families[family] = digest[0] < 51  # ~20% of families
            (test if families[family] else train).append(line)
    if not train or not test:
        raise ValueError('expected both training and held-out problems')
    print(f'problems train={len(train)} heldout={len(test)} '
          f'families train={len(families)-sum(families.values())} heldout={sum(families.values())}',
          flush=True)
    return train, test


def sample_by_length(lines, per_ply):
    """Return a stable sample shared by the native and USI benchmarks."""
    by_length = defaultdict(list)
    for line in lines:
        by_length[len(line.split(' moves ')[1].split())].append(line)
    sample = []
    for length in sorted(by_length):
        ordered = sorted(by_length[length], key=lambda s: hashlib.sha256(s.encode()).digest())
        sample.extend(ordered[:per_ply])
    return sample

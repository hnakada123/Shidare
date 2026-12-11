"""教師データ（JSONL の {sfen, score_cp, source_game, perspective}）の検証・読込・対局分割。NumPy 不要。"""
import json
import math

from .sfen import (  # noqa: F401
    HAND_LIMITS,
    MAX_SFEN_MOVE_NUMBER,
    PIECES,
    PROMOTED,
    Position,
    parse_sfen,
    position_key,
    square_to_usi,
)

DECISIVE_CP = 29000


def check_row(row, where):
    """1行の検査。score_cp を float にした row を返す。SFEN の検査は解析する側に任せる。"""
    if not isinstance(row, dict) or not isinstance(row.get('sfen'), str):
        raise ValueError(f'{where}: expected an object with an SFEN string')
    if row.get('perspective', 'black') != 'black':
        raise ValueError(f'{where}: expected Black-perspective scores')
    if not isinstance(row.get('source_game'), str) or not row['source_game'].strip():
        raise ValueError(f'{where}: source_game must be a nonempty string')
    score = float(row['score_cp'])
    if not math.isfinite(score) or abs(score) >= DECISIVE_CP:
        raise ValueError(f'{where}: expected a finite nondecisive CP score')
    return dict(row, score_cp=score)


def read_rows(paths):
    """JSONL を順に読み、検査済みの行を返す。エラーは '<path>:<line>: ...'。"""
    for path in paths:
        with open(path) as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    yield check_row(json.loads(line), f'{path}:{number}')


def split_by_game(rows, fraction, rng):
    """元の対局（source_game）ごとに検証側へ回す -> (行ごとの検証フラグ, 検証対局の集合)。

    整列した対局名を rng（numpy.random.Generator）で混ぜ、先頭の round(対局数 * fraction) 個
    （1 以上、対局数 - 1 以下）を検証に使う。
    """
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('validation-fraction must be between 0 and 1')
    groups = sorted({row['source_game'] for row in rows})
    if len(groups) < 2:
        raise ValueError('At least two source games are required for disjoint validation')
    rng.shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * fraction)))
    validation = set(groups[:count])
    return [row['source_game'] in validation for row in rows], validation

"""開局スイートの読み込み・検証および work DB からのホールドアウト開局サンプリング。"""
from __future__ import annotations

from collections import Counter
import json
import random

from .engines import Referee
from .files import connect_database, read_json
from .match import check_openings
from .usi import key

STANDARD_FIRST_MOVES = frozenset(('2g2f', '7g7f', '5g5f'))


def load_openings(path, referee_path):
    """開局 JSON を読み込み、group 文字列と審判による全手順合法・非終局を確認する。"""
    suite = read_json(path)
    openings = suite.get('openings', [])
    if any(not isinstance(opening.get('group'), str) for opening in openings):
        raise ValueError('Invalid opening group')
    with Referee([str(referee_path.resolve())]) as referee:
        check_openings(openings, referee)
    return suite


def collect_exclusions(paths):
    """既存開局スイート群から (除外局面キー集合, 除外元棋譜ID集合) を集める。"""
    positions, games = set(), set()
    for path in paths or ():
        for opening in read_json(path)['openings']:
            if 'sfen' in opening:
                positions.add(key(opening['sfen']))
            if 'source_game' in opening:
                games.add(opening['source_game'])
    return positions, games


def sample_holdout_openings(
    work_db,
    pairs,
    seed,
    *,
    prefix_lengths=(2, 4, 6, 8),
    excluded_positions=(),
    excluded_games=(),
    unique_source_games=False,
    first_moves=STANDARD_FIRST_MOVES,
):
    """holdout=1 対局から prefix_lengths のラウンドロビンで重複なしの開局局面を抽出する。

    (openings, corpus_sha256, available_by_prefix_length, selected_by_prefix_length) を返す。
    """
    excluded_pos = set(excluded_positions)
    excluded_game = set(excluded_games)
    pools = {n: {} for n in prefix_lengths}
    with connect_database(f'file:{work_db.resolve()}?mode=ro', uri=True) as db:
        corpus = json.loads(db.execute("SELECT value FROM metadata WHERE key='corpus_sha256'").fetchone()[0])
        for game_id, moves_text, sfens_text in db.execute(
            'SELECT id,moves,sfens FROM games WHERE holdout=1 ORDER BY id'
        ):
            if game_id in excluded_game:
                continue
            moves, sfens = moves_text.split(), json.loads(sfens_text)
            if not moves or moves[0] not in first_moves:
                continue
            for n, pool in pools.items():
                if n < len(sfens) and key(sfens[n]) not in excluded_pos:
                    pool.setdefault(key(sfens[n]), {'moves': moves[:n], 'sfen': sfens[n],
                                                    'source_game': game_id})

    rng = random.Random(seed)
    shuffled = {}
    for n, pool in pools.items():
        shuffled[n] = [pool[k] for k in sorted(pool)]
        rng.shuffle(shuffled[n])

    openings = [{'id': 'startpos', 'group': 'startpos', 'moves': []}]
    used_positions, used_games = set(), set()
    while len(openings) <= pairs:
        added = False
        for pool in shuffled.values():
            while pool and (
                key(pool[-1]['sfen']) in used_positions
                or (unique_source_games and pool[-1]['source_game'] in used_games)
            ):
                pool.pop()
            if pool and len(openings) <= pairs:
                opening = pool.pop()
                used_positions.add(key(opening['sfen']))
                used_games.add(opening['source_game'])
                opening.update(id=f'holdout_{len(openings):03d}', group='holdout')
                openings.append(opening)
                added = True
        if not added:
            raise ValueError('Not enough unused holdout positions/source games'
                             if unique_source_games else 'Not enough distinct held-out opening positions')

    available = {str(n): len(p) for n, p in pools.items()}
    selected = dict(Counter(str(len(o['moves'])) for o in openings[1:]))
    return openings, corpus, available, selected

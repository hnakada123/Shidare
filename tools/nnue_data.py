"""Shared NNUE features and disk-backed, game-disjoint training datasets."""
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
from shidare_tools.files import digest_file

HIDDEN = 32
PER_KING = 26 * 81 + 76
FEATURES = 82 * PER_KING
HAND_LIMITS = (18, 4, 4, 4, 4, 2, 2)
HAND_OFFSETS = (0, 18, 22, 26, 30, 34, 36)
PIECES = 'PLNSGBRK'
PROMOTED = {'P': 7, 'L': 8, 'N': 9, 'S': 10, 'B': 11, 'R': 12}
SCALE = 64
CP_SCALE = 600.0


def features(sfen, *, with_key=False, mirror_key=False):
    if '\n' in sfen or '\r' in sfen:
        raise ValueError('SFEN must be a single line')
    fields = sfen.split()
    if len(fields) != 4 or fields[1] not in ('b', 'w'):
        raise ValueError('Invalid SFEN fields')
    if not fields[3].isdigit() or int(fields[3]) < 1:
        raise ValueError('Invalid SFEN move number')
    rows = fields[0].split('/')
    if len(rows) != 9:
        raise ValueError('Invalid SFEN rank count')
    board, kings = [], [None, None]
    for row, text in enumerate(rows):
        col, promoted = 0, False
        for char in text:
            if char == '+':
                if promoted:
                    raise ValueError('Repeated promotion marker')
                promoted = True
                continue
            if char.isdigit():
                if promoted or char == '0':
                    raise ValueError('Invalid SFEN empty squares')
                col += int(char)
                continue
            kind = char.upper()
            if kind not in PIECES or col >= 9:
                raise ValueError('Invalid SFEN board piece')
            side, square = int(char.islower()), row * 9 + col
            if kind == 'K':
                if promoted or kings[side] is not None:
                    raise ValueError('Invalid SFEN king')
                kings[side] = square
            else:
                if promoted and kind not in PROMOTED:
                    raise ValueError('Invalid promotion')
                board.append((side, PROMOTED[kind] if promoted else PIECES.index(kind), square))
            col += 1
            promoted = False
        if col != 9 or promoted:
            raise ValueError('Invalid SFEN rank width')
    hands = [[0] * 7 for _ in range(2)]
    count = ''
    if fields[2] != '-':
        for char in fields[2]:
            if char.isdigit():
                count += char
                continue
            if char.upper() not in PIECES[:7]:
                raise ValueError('Invalid SFEN hand piece')
            side, kind = int(char.islower()), PIECES.index(char.upper())
            if hands[side][kind]:
                raise ValueError('Repeated hand piece')
            hands[side][kind] = int(count) if count else 1
            if not 1 <= hands[side][kind] <= HAND_LIMITS[kind]:
                raise ValueError('Invalid hand count')
            count = ''
        if count:
            raise ValueError('Trailing hand count')
    result = []
    for perspective in (0, 1):
        king = kings[perspective]
        anchor = 81 if king is None else (king if perspective == 0 else 80 - king)
        base = anchor * PER_KING
        active = [base + ((int(side != perspective) * 13 + kind) * 81) +
                  (square if perspective == 0 else 80 - square)
                  for side, kind, square in board]
        for side in (0, 1):
            for kind, n in enumerate(hands[side]):
                active.extend(base + 26 * 81 + int(side != perspective) * 38 + HAND_OFFSETS[kind] + slot
                              for slot in range(n))
        result.append(active)
    if with_key:
        # Ignore move numbers and equivalent hand ordering/empty-square spelling.
        canonical = json.dumps((board, kings, hands, fields[1]), separators=(',', ':'))
        if mirror_key:
            reflect = lambda square: square // 9 * 9 + 8 - square % 9
            mirrored_board = sorted(((s, k, reflect(q)) for s, k, q in board), key=lambda p: p[2])
            mirrored_kings = [None if q is None else reflect(q) for q in kings]
            canonical = min(canonical, json.dumps((mirrored_board, mirrored_kings, hands, fields[1]),
                                                 separators=(',', ':')))
        return result, hashlib.sha256(canonical.encode()).digest()
    return result


def mirror_indices(indices):
    """Reflect files (not colors/ranks); padding, absent kings and hands survive."""
    anchor, local = np.divmod(indices, PER_KING)
    anchor = np.where(anchor < 81, anchor // 9 * 9 + 8 - anchor % 9, anchor)
    piece, square = np.divmod(local, 81)
    local = np.where(local < 26 * 81, piece * 81 + square // 9 * 9 + 8 - square % 9, local)
    return np.where(indices == FEATURES, FEATURES, anchor * PER_KING + local).astype(np.int32)


# Standard shogi has 38 non-king pieces. Padding is a zero embedding.
RECORD = np.dtype([('features', '<i4', (2, 38)), ('target', '<f4'), ('game', '<u8')])
DATA_VERSION = 1


def game_partition(game, seed, fraction):
    digest = hashlib.sha256(f'{seed}\0{game}'.encode()).digest()
    value = int.from_bytes(digest[:8], 'little')
    return int(value < fraction * (1 << 64)), value


def prepare(paths, output, seed=2026, validation_fraction=.2, score_clip_cp=3000):
    """Stream JSONL into fixed-size records; SQLite bounds deduplication memory."""
    paths, output = [Path(p).resolve() for p in paths], Path(output)
    if output.exists():
        raise ValueError('Dataset output exists; choose a new directory')
    if not paths or len(set(paths)) != len(paths) or not 0 < validation_fraction < 1:
        raise ValueError('Invalid data paths or validation fraction')
    if not np.isfinite(score_clip_cp) or not 300 <= score_clip_cp <= 20000:
        raise ValueError('score_clip_cp must be between 300 and 20000')
    sources = {str(p): digest_file(p) for p in paths}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='nnue-prepare-', dir=output.parent) as scratch:
        work = Path(scratch)
        destination = work / 'data'
        destination.mkdir()
        counts, duplicates, clipped = [0, 0], 0, 0
        with sqlite3.connect(work / 'dedup.sqlite') as db:
            db.execute('PRAGMA cache_size=-8192')
            db.execute('CREATE TABLE seen (position BLOB PRIMARY KEY) WITHOUT ROWID')
            db.execute('CREATE TABLE games (name TEXT PRIMARY KEY, split INTEGER) WITHOUT ROWID')
            with (destination / 'train.bin').open('wb') as train, (destination / 'validation.bin').open('wb') as val:
                streams = [train, val]
                for path in paths:
                    with path.open() as source:
                        for number, line in enumerate(source, 1):
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            game, score = row.get('source_game'), float(row['score_cp'])
                            if row.get('perspective', 'black') != 'black':
                                raise ValueError(f'{path}:{number}: expected Black-perspective scores')
                            if not isinstance(game, str) or not game.strip():
                                raise ValueError(f'{path}:{number}: source_game must be a nonempty string')
                            if not np.isfinite(score) or abs(score) >= 29000:
                                raise ValueError(f'{path}:{number}: invalid or decisive CP target')
                            active, key = features(row['sfen'], with_key=True, mirror_key=True)
                            if any(len(f) > 38 for f in active):
                                raise ValueError(f'{path}:{number}: too many non-king pieces')
                            if not db.execute('INSERT OR IGNORE INTO seen VALUES (?)', (key,)).rowcount:
                                duplicates += 1
                                continue
                            split, game_id = game_partition(game, seed, validation_fraction)
                            db.execute('INSERT OR IGNORE INTO games VALUES (?, ?)', (game, split))
                            record = np.zeros(1, dtype=RECORD)
                            record['features'].fill(FEATURES)
                            for side in (0, 1):
                                record['features'][0, side, :len(active[side])] = active[side]
                            tempo = 12 if row['sfen'].split()[1] == 'b' else -12
                            record['target'] = (np.clip(score, -score_clip_cp, score_clip_cp) - tempo) / CP_SCALE
                            clipped += abs(score) > score_clip_cp
                            record['game'] = game_id
                            streams[split].write(record.tobytes())
                            counts[split] += 1
                            if sum(counts) % 10000 == 0:
                                db.commit()
            groups = dict(db.execute('SELECT split, COUNT(*) FROM games GROUP BY split'))
        if not all(counts):
            raise ValueError('Empty training or validation split; use more source games or another seed')
        if any(digest_file(Path(p)) != digest for p, digest in sources.items()):
            raise RuntimeError('Input data changed during preparation')
        manifest = dict(schema_version=DATA_VERSION, feature_count=FEATURES, record_bytes=RECORD.itemsize,
                        seed=seed, validation_fraction=validation_fraction, split='sha256(source_game, seed)',
                        sources=sources, duplicates_removed=duplicates,
                        horizontal_mirror_deduplicated=True,
                        score_clip_cp=score_clip_cp, clipped_positions=int(clipped),
                        training_positions=counts[0], validation_positions=counts[1],
                        training_game_count=groups.get(0, 0), validation_game_count=groups.get(1, 0),
                        files={name: digest_file(destination / name) for name in ('train.bin', 'validation.bin')})
        (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        destination.rename(output)
    return manifest


def open_prepared(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    if (manifest.get('schema_version') != DATA_VERSION or manifest.get('feature_count') != FEATURES
            or manifest.get('record_bytes') != RECORD.itemsize):
        raise ValueError('Unsupported prepared dataset format')
    arrays = []
    for name, count in (('train.bin', manifest['training_positions']),
                        ('validation.bin', manifest['validation_positions'])):
        file = path / name
        if count <= 0 or file.stat().st_size != count * RECORD.itemsize:
            raise ValueError(f'Invalid dataset size: {name}')
        if digest_file(file) != manifest['files'][name]:
            raise ValueError(f'Dataset checksum mismatch: {name}')
        records = np.memmap(file, mode='r', dtype=RECORD, shape=(count,))
        arrays.extend((records['features'], records['target']))
    return (*arrays, manifest)


def shuffled_batches(size, batch_size, rng, block_size=65536):
    """Shuffle blocks and their contents with bounded index memory."""
    if size < 1 or batch_size < 1 or block_size < batch_size:
        raise ValueError('Invalid shuffle/batch size')
    for block in rng.permutation((size + block_size - 1) // block_size):
        start = int(block) * block_size
        order = rng.permutation(min(block_size, size - start)) + start
        for offset in range(0, len(order), batch_size):
            yield order[offset:offset + batch_size]

"""Shared NNUE features and disk-backed, game-disjoint training datasets."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from shidare_tools.files import changed_sources, connect_database, digest_file
from shidare_tools.teacher_data import check_row, parse_sfen, position_key

HIDDEN = 32
PER_KING = 26 * 81 + 76
FEATURES = 82 * PER_KING
HAND_OFFSETS = (0, 18, 22, 26, 30, 34, 36)
SCALE = 64
CP_SCALE = 600.0


def features(sfen, *, with_key=False, mirror_key=False):
    """両視点の有効特徴量の添字。with_key なら teacher_data.position_key も返す。"""
    position = parse_sfen(sfen)
    result = []
    for perspective in (0, 1):
        king = position.kings[perspective]
        anchor = 81 if king is None else (king if perspective == 0 else 80 - king)
        base = anchor * PER_KING
        active = [base + ((int(side != perspective) * 13 + kind) * 81) +
                  (square if perspective == 0 else 80 - square)
                  for side, kind, square in position.board]
        for side in (0, 1):
            for kind, n in enumerate(position.hands[side]):
                active.extend(base + 26 * 81 + int(side != perspective) * 38 + HAND_OFFSETS[kind] + slot
                              for slot in range(n))
        result.append(active)
    if with_key:
        return result, position_key(position, mirror=mirror_key)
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
        with connect_database(work / 'dedup.sqlite') as db:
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
                            row = check_row(json.loads(line), f'{path}:{number}')
                            game, score = row['source_game'], row['score_cp']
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
        if changed_sources(sources):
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

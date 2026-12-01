#!/usr/bin/env python3
"""Measure Shidare's static evaluation on separate teacher games, using the engine.

--exclude removes entire overlapping source games and exact/reflected positions
from fitting data. No search is performed, and these errors are not Elo ratings.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sqlite3
import tempfile

from build_book import digest_file
from generate_teacher import Teacher
from match_book import Referee
from nnue_data import features


def records(paths):
    for path in paths:
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if (row.get('perspective', 'black') != 'black' or not isinstance(row.get('source_game'), str)
                        or not row['source_game'].strip()):
                    raise ValueError('Expected Black-perspective labels and source_game')
                row['score_cp'] = float(row['score_cp'])
                if not math.isfinite(row['score_cp']) or abs(row['score_cp']) >= 29000:
                    raise ValueError('Expected a nondecisive CP label')
                _, key = features(row['sfen'], with_key=True, mirror_key=True)
                yield row, key


def run(args):
    if args.output.exists():
        raise ValueError('Score report exists; choose a new output')
    paths = (*args.data, *args.exclude, args.engine, args.referee, Path(__file__),
             Path(__file__).with_name('nnue_data.py'), Path(__file__).with_name('generate_teacher.py'),
             Path(__file__).with_name('match_book.py'), Path(__file__).with_name('build_book.py'))
    if args.eval_file:
        paths += (args.eval_file,)
    sources = {str(path.resolve()): digest_file(path) for path in paths}
    options = ['EvalFile=' + str(args.eval_file.resolve())] if args.eval_file else []
    totals = defaultdict(lambda: [0, 0., 0., 0., 0, 0, 0., 0.])
    skipped = defaultdict(int)
    with tempfile.TemporaryDirectory(prefix='shidare-score-') as scratch, \
            Teacher(args.engine, options) as engine, Referee([str(args.referee.resolve())]) as referee:
        with sqlite3.connect(Path(scratch) / 'positions.sqlite') as db:
            db.execute('CREATE TABLE excluded (position BLOB PRIMARY KEY) WITHOUT ROWID')
            db.execute('CREATE TABLE games (name TEXT PRIMARY KEY) WITHOUT ROWID')
            db.execute('CREATE TABLE seen (position BLOB PRIMARY KEY) WITHOUT ROWID')
            for row, key in records(args.exclude):
                db.execute('INSERT OR IGNORE INTO excluded VALUES (?)', (key,))
                db.execute('INSERT OR IGNORE INTO games VALUES (?)', (row['source_game'],))
            for row, key in records(args.data):
                if db.execute('SELECT 1 FROM games WHERE name=?', (row['source_game'],)).fetchone():
                    skipped['overlapping_game'] += 1
                    continue
                if db.execute('SELECT 1 FROM excluded WHERE position=?', (key,)).fetchone():
                    skipped['overlapping_position_or_mirror'] += 1
                    continue
                if not db.execute('INSERT OR IGNORE INTO seen VALUES (?)', (key,)).rowcount:
                    skipped['duplicate_position_or_mirror'] += 1
                    continue
                state = referee.state('position sfen ' + row['sfen'])
                if state['outcome'] != 'none':
                    skipped['terminal'] += 1
                    continue
                engine.send('position sfen ' + state['sfen'])
                engine.send('eval')
                prefix = 'info string eval '
                value = int(engine.until(prefix, timeout=30)[-1][len(prefix):].split()[0])
                value *= 1 if state['side'] == 'b' else -1
                target = row['score_cp']
                error = value - target
                sigmoid = lambda x: 1 / (1 + math.exp(-max(-40, min(40, x / 600))))
                bounded_error = (sigmoid(value) - sigmoid(target)) ** 2
                bucket = 'abs_cp_' + ('0_299' if abs(target) < 300 else '300_999' if abs(target) < 1000 else '1000_plus')
                for label in ('all', bucket):
                    total = totals[label]
                    for index, amount in enumerate((1, error * error, abs(error), bounded_error,
                                                    int(abs(target) >= 100), int(abs(target) >= 100 and value * target > 0),
                                                    error, error * (1 if state['side'] == 'b' else -1))):
                        total[index] += amount
    if 'all' not in totals:
        raise ValueError('No independent nonterminal positions to score')
    metrics = {name: dict(positions=t[0], mse_cp=t[1] / t[0], mae_cp=t[2] / t[0],
                          sigmoid_mse=t[3] / t[0], sign_accuracy=t[5] / t[4] if t[4] else None,
                          mean_error_cp=t[6] / t[0], mean_side_to_move_error_cp=t[7] / t[0])
               for name, t in totals.items()}
    if any(digest_file(Path(path)) != digest for path, digest in sources.items()):
        raise RuntimeError('Scoring inputs changed')
    report = dict(schema_version=1, engine=engine.identity, options=options, sources=sources,
                  excluded_files=[str(p.resolve()) for p in args.exclude], skipped=dict(skipped), metrics=metrics,
                  limitation='Static teacher fit on these positions; sigmoid is not calibrated and scores are not Elo')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(metrics['all']))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--eval-file', type=Path)
    parser.add_argument('--data', type=Path, nargs='+', required=True)
    parser.add_argument('--exclude', type=Path, nargs='*', default=[])
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())

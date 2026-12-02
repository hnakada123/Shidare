#!/usr/bin/env python3
"""Relabel Shidare qsearch leaves with an external teacher, preserving game lineage.

Input roots are JSONL {sfen, source_game[, position_command]}, or completed
match roots/PVs. Output is DIR/data.jsonl with a resumable SQLite work cache.
The teacher analyzes the resulting leaf again; root labels are never copied.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import threading

from shidare_tools.files import digest_file, frozen_manifest, option_files, write_json
from shidare_tools.cli import positive
from shidare_tools.usi import position_command
from shidare_tools.engines import Referee, Teacher
from nnue_data import features

MOVE = re.compile(r'(?:[1-9][a-i][1-9][a-i]\+?|[PLNSGBR]\*[1-9][a-i])')
VERSION = 1


def position_key(sfen):
    return features(sfen, with_key=True, mirror_key=True)[1]


def append_moves(command, moves):
    if not moves:
        return command
    return command + (' ' if 'moves' in command.split() else ' moves ') + ' '.join(moves)


def normalized_input(row):
    if not isinstance(row.get('source_game'), str) or not row['source_game'].strip():
        raise ValueError('Every root needs a nonempty source_game')
    position_key(row['sfen'])
    command = row.get('position_command', row.get('command', 'position sfen ' + row['sfen']))
    if not isinstance(command, str) or '\n' in command or '\r' in command or not command.startswith('position '):
        raise ValueError('Invalid root position command')
    return dict(row, position_command=command)


def jsonl_roots(paths):
    for path in paths:
        with path.open() as source:
            for number, line in enumerate(source, 1):
                if line.strip():
                    row = normalized_input(json.loads(line))
                    row['root_source'] = dict(path=str(path.resolve()), line=number, mode='jsonl')
                    yield row


def match_files(directories):
    for directory in directories:
        yield directory / 'manifest.json'
        yield from sorted((directory / 'games').glob('*.json'))


def match_roots(directories, referee, selection='pv', side='candidate'):
    for directory in directories:
        manifest = json.loads((directory / 'manifest.json').read_text())
        opening_hash = manifest['openings_sha256']
        for path in sorted((directory / 'games').glob('*.json')):
            game = json.loads(path.read_text())
            if not isinstance(game.get('moves'), list):
                raise ValueError('Match game is missing moves')
            for event in game['events']:
                if not event.get('applied') or (side != 'both' and event['engine'] != side):
                    continue
                ply = event['ply']
                if not isinstance(ply, int) or not 1 <= ply <= len(game['moves']):
                    raise ValueError('Invalid match event ply')
                if event['move'] != game['moves'][ply - 1]:
                    raise ValueError('Match event disagrees with played move')
                history = game['moves'][:ply - 1]
                root = referee.state(position_command(history))
                if root['outcome'] != 'none':
                    continue
                common = dict(source_game=f'match-opening:{opening_hash}:{game["opening_id"]}',
                              source_match_game=game['id'], opening_id=game['opening_id'],
                              origin_sfen=root['sfen'])
                if selection in ('roots', 'both'):
                    yield dict(common, sfen=root['sfen'], position_command=position_command(history),
                               root_source=dict(path=str(path.resolve()), ply=ply, mode='match-root'))
                if selection in ('pv', 'both'):
                    score = event.get('score') or {}
                    pv = score.get('pv', [])
                    if not pv or not isinstance(pv, list):
                        continue
                    # A consumer can run its own replay after the root yield.
                    state = referee.state(position_command(history))
                    for move in pv:
                        if not isinstance(move, str) or not MOVE.fullmatch(move) or move not in state['legal']:
                            raise ValueError(f'Illegal stored search PV in {path}: {pv}')
                        state = referee.state('move ' + move)
                        if state['outcome'] != 'none':
                            break
                    if state['outcome'] == 'none':
                        yield dict(common, sfen=state['sfen'], position_command=position_command(history + pv),
                                   search_pv=pv, root_source=dict(path=str(path.resolve()), ply=ply, mode='match-pv'))


def own_search_roots(rows, args, engine, referee, db):
    """Expand roots into a bounded reservoir of positions actually evaluated."""
    db.execute('CREATE TABLE IF NOT EXISTS samples (id TEXT PRIMARY KEY, payload TEXT, checksum TEXT) WITHOUT ROWID')
    for index, row in enumerate(rows):
        row = normalized_input(row)
        seed = (args.seed + index) % (1 << 32)
        key = hashlib.sha256(json.dumps([row, seed], sort_keys=True).encode()).hexdigest()
        cached = db.execute('SELECT payload,checksum FROM samples WHERE id=?', (key,)).fetchone()
        if cached:
            if hashlib.sha256(cached[0].encode()).hexdigest() != cached[1]:
                raise ValueError('Cached search sample checksum mismatch')
            result = json.loads(cached[0])
        else:
            state = referee.state(row['position_command'])
            if state['sfen'].split() != row['sfen'].split():
                raise ValueError('Sample root command and SFEN disagree')
            if state['outcome'] != 'none':
                continue
            engine.send('usinewgame')
            engine.send(row['position_command'])
            engine.send(f'eval sample nodes {args.sample_nodes} limit {args.sample_leaves} seed {seed}')
            prefix = 'info string samples '
            result = json.loads(engine.until(prefix, timeout=args.timeout)[-1][len(prefix):])
            if not isinstance(result.get('positions'), list) or len(result['positions']) > args.sample_leaves:
                raise ValueError('Invalid search sample response')
            payload = json.dumps(result, sort_keys=True)
            db.execute('INSERT INTO samples VALUES (?,?,?)', (key, payload, hashlib.sha256(payload.encode()).hexdigest()))
            db.commit()
        for sample in result['positions']:
            position_key(sample['sfen'])
            moves = sample.get('moves')
            if not isinstance(moves, list) or len(moves) > 256:
                raise ValueError('Search sample is missing a bounded root-to-sample path')
            state = referee.state(row['position_command'])
            for move in moves:
                if not isinstance(move, str) or not MOVE.fullmatch(move) or move not in state['legal']:
                    raise ValueError('Search sample contains an illegal root-to-sample move')
                state = referee.state('move ' + move)
                if state['outcome'] != 'none':
                    raise ValueError('Search sample path reached a terminal position')
            if state['sfen'].split() != sample['sfen'].split():
                raise ValueError('Search sample SFEN disagrees with its replayed path')
            yield dict(row, sfen=sample['sfen'], origin_sfen=row.get('origin_sfen', row['sfen']),
                       position_command=append_moves(row['position_command'], moves),
                       root_source=dict(mode='own-search-reservoir', parent=row.get('root_source', {}),
                                        search_root_sfen=row['sfen'], search_ply=sample['ply'],
                                        search_nodes=result['nodes'], seed=seed, search_path=moves,
                                        history_preserved=True))


class LeafWorker:
    def __init__(self, args):
        self.args = args
        self.stack = ExitStack()
        options = list(args.engine_option)
        if args.eval_file:
            options.append('EvalFile=' + str(args.eval_file.resolve()))
        try:
            self.engine = self.stack.enter_context(Teacher(args.engine, options))
            self.teacher = self.stack.enter_context(Teacher(args.teacher, args.teacher_option))
            self.referee = self.stack.enter_context(Referee([str(args.referee.resolve())]))
        except BaseException:
            self.stack.close()
            raise

    def close(self):
        self.stack.close()

    def transform(self, row):
        row = normalized_input(row)
        command = row['position_command']
        state = self.referee.state(command)
        if state['sfen'].split() != row['sfen'].split():
            raise ValueError('Root command and SFEN disagree')
        if state['outcome'] != 'none':
            return dict(skip='root_terminal')
        self.engine.send('usinewgame')
        self.engine.send(command)
        self.engine.send(f'eval qsearch nodes {self.args.qnodes} maxply {self.args.qmaxply}')
        prefix = 'info string qsearch '
        line = self.engine.until(prefix, timeout=self.args.timeout)[-1]
        diagnostic = json.loads(line[len(prefix):])
        if diagnostic.get('complete') is not True:
            return dict(skip='incomplete_qsearch', reason=diagnostic.get('reason'))
        if diagnostic.get('terminal') is not False:
            return dict(skip='terminal_qsearch')
        if diagnostic.get('leaf_in_check') is not False:
            return dict(skip='leaf_in_check')
        pv = diagnostic.get('pv')
        if not isinstance(pv, list) or len(pv) > self.args.qmaxply:
            raise ValueError('Invalid qsearch PV')
        for move in pv:
            if not isinstance(move, str) or not MOVE.fullmatch(move) or move not in state['legal']:
                raise ValueError('Diagnostic qsearch PV contains an illegal move')
            state = self.referee.state('move ' + move)
            if state['outcome'] != 'none':
                return dict(skip='replayed_leaf_terminal')
        if state['sfen'].split() != diagnostic.get('leaf_sfen', '').split():
            raise ValueError('Diagnostic leaf does not match replayed PV')
        for name in ('score_cp', 'leaf_score_cp'):
            if not isinstance(diagnostic.get(name), int):
                raise ValueError('Diagnostic CP score is not an integer')
            if abs(diagnostic[name]) >= 29000:
                return dict(skip='decisive_qsearch')
        if diagnostic['score_cp'] != diagnostic['leaf_score_cp'] * (-1 if len(pv) % 2 else 1):
            raise ValueError('Qsearch leaf score/perspective mismatch')
        # Preserve the full history whenever it was available at the root.
        leaf_command = append_moves(command, pv)
        self.teacher.send('usinewgame')
        move, score = self.teacher.analyze(leaf_command, f'go nodes {self.args.nodes}', self.args.timeout)
        if not score:
            return dict(skip='missing_exact_teacher_cp')
        if move not in state['legal']:
            return dict(skip='teacher_nonordinary_move')
        if score['depth'] < self.args.min_depth:
            return dict(skip='teacher_below_min_depth')
        cp = score['score_cp'] * self.args.score_scale
        if not math.isfinite(cp) or abs(cp) > self.args.max_score or abs(cp) >= 29000:
            return dict(skip='teacher_outside_score_range')
        result = dict(sfen=state['sfen'], source_game=row['source_game'], perspective='black',
                      score_cp=cp * (1 if state['side'] == 'b' else -1), teacher_depth=score['depth'],
                      root_sfen=row.get('origin_sfen', row['sfen']), qsearch_root_sfen=row['sfen'],
                      qsearch_pv=pv, qsearch_nodes=diagnostic['nodes'],
                      qsearch_score_stm=diagnostic['score_cp'], qsearch_leaf_score_stm=diagnostic['leaf_score_cp'],
                      position_command=leaf_command, root_source=row.get('root_source', {}))
        for name in ('source_match_game', 'opening_id', 'search_pv'):
            if name in row:
                result[name] = row[name]
        return dict(row=result)


@contextmanager
def output_lock(path):
    with path.open('a') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                if lock.tell() == 0:
                    lock.write('0'); lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError('Another leaf generator is using the output') from None
        yield


def run(args):
    if not args.data and not args.matches:
        raise ValueError('Supply --data and/or --matches')
    if (not math.isfinite(args.score_scale) or args.score_scale <= 0 or not 0 < args.max_score < 29000
            or not 0 <= args.sample_leaves <= 1024
            or args.qmaxply > 64):
        raise ValueError('Invalid score scale/range or qsearch horizon')
    inputs = [*args.data, *args.exclude, *match_files(args.matches)]
    if len(set(p.resolve() for p in args.data)) != len(args.data):
        raise ValueError('Duplicate --data path')
    dependencies = [Path(__file__), *(Path(__file__).with_name(name) for name in
                    ('build_book.py', 'generate_teacher.py', 'match_book.py', 'match_search.py', 'nnue_data.py'))]
    sources = {str(p.resolve()): digest_file(p) for p in (*inputs, *dependencies, args.engine, args.teacher, args.referee)}
    engine_options = list(args.engine_option)
    if args.eval_file:
        engine_options.append('EvalFile=' + str(args.eval_file.resolve()))
    for options in (engine_options, args.teacher_option):
        if any('=' not in o or '\n' in o or '\r' in o for o in options):
            raise ValueError('Options must be single-line Name=Value')
        sources.update(option_files(dict(o.split('=', 1) for o in options)))
    args.output.mkdir(parents=True, exist_ok=True)
    protected = {p.resolve() for p in inputs}
    if any((args.output / name).resolve() in protected for name in ('manifest.json', 'data.jsonl', 'data.jsonl.tmp', 'summary.json', 'work.sqlite', '.lock')):
        raise ValueError('Output would overlap an input')
    settings = {key: value for key, value in vars(args).items() if key not in ('output', 'workers')}
    settings = {key: str(value.resolve()) if isinstance(value, Path) else
                [str(v.resolve()) if isinstance(v, Path) else v for v in value] if isinstance(value, list) else value
                for key, value in settings.items()}
    manifest = dict(schema_version=VERSION, settings=settings, sources=sources)
    with output_lock(args.output / '.lock'):
        frozen_manifest(args.output / 'manifest.json', manifest)
        summary_path, data_path = args.output / 'summary.json', args.output / 'data.jsonl'
        if summary_path.exists() and data_path.exists():
            summary = json.loads(summary_path.read_text())
            if summary['data_sha256'] != digest_file(data_path):
                raise ValueError('Completed leaf data checksum mismatch')
            return summary
        registry, local, registry_lock = [], threading.local(), threading.Lock()
        def process(row):
            if not hasattr(local, 'worker'):
                local.worker = LeafWorker(args)
                with registry_lock:
                    registry.append(local.worker)
            return local.worker.transform(row)
        statistics = Counter()
        with sqlite3.connect(args.output / 'work.sqlite') as db, ExitStack() as input_stack:
            source_referee = input_stack.enter_context(Referee([str(args.referee.resolve())]))
            db.execute('PRAGMA cache_size=-8192')
            db.execute('CREATE TABLE IF NOT EXISTS work (id TEXT PRIMARY KEY, payload TEXT, checksum TEXT) WITHOUT ROWID')
            db.execute('CREATE TEMP TABLE excluded (position BLOB PRIMARY KEY) WITHOUT ROWID')
            db.execute('CREATE TEMP TABLE excluded_games (name TEXT PRIMARY KEY) WITHOUT ROWID')
            db.execute('CREATE TEMP TABLE output_seen (position BLOB PRIMARY KEY) WITHOUT ROWID')
            for row in jsonl_roots(args.exclude):
                db.execute('INSERT OR IGNORE INTO excluded VALUES (?)', (position_key(row['sfen']),))
                db.execute('INSERT OR IGNORE INTO excluded_games VALUES (?)', (row['source_game'],))
            def excluded(row):
                if db.execute('SELECT 1 FROM excluded_games WHERE name=?', (row['source_game'],)).fetchone():
                    return 'excluded_game'
                if db.execute('SELECT 1 FROM excluded WHERE position=?', (position_key(row['sfen']),)).fetchone():
                    return 'excluded_position_or_mirror'
                return None
            roots = itertools.chain(jsonl_roots(args.data), match_roots(args.matches, source_referee, args.match_positions, args.match_side))
            roots = (row for i, row in enumerate(roots) if i % args.sample_every == 0)
            if args.limit:
                roots = itertools.islice(roots, args.limit)
            def eligible_roots(rows):
                for row in rows:
                    statistics['source_roots'] += 1
                    if reason := excluded(row):
                        statistics['root_' + reason] += 1
                    else:
                        yield row
            roots = eligible_roots(roots)
            if args.sample_leaves:
                sampler = input_stack.enter_context(Teacher(args.engine, engine_options))
                roots = own_search_roots(roots, args, sampler, source_referee, db)
            try:
                with ThreadPoolExecutor(max_workers=args.workers) as pool, (args.output / 'data.jsonl.tmp').open('w') as output:
                    while batch := list(itertools.islice(roots, max(1, args.workers * 4))):
                        records, pending = [], []
                        for row in batch:
                            statistics['input_roots'] += 1
                            if reason := excluded(row):
                                records.append((None, dict(skip=reason)))
                                continue
                            key = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
                            cached = db.execute('SELECT payload, checksum FROM work WHERE id=?', (key,)).fetchone()
                            if cached:
                                if hashlib.sha256(cached[0].encode()).hexdigest() != cached[1]:
                                    raise ValueError('Cached leaf result checksum mismatch')
                                records.append((key, json.loads(cached[0])))
                            else:
                                records.append((key, None)); pending.append(row)
                        results = iter(pool.map(process, pending))
                        for key, result in records:
                            if result is None:
                                result = next(results)
                                payload = json.dumps(result, sort_keys=True)
                                db.execute('INSERT OR REPLACE INTO work VALUES (?,?,?)',
                                           (key, payload, hashlib.sha256(payload.encode()).hexdigest()))
                            if 'skip' in result:
                                statistics[result['skip']] += 1
                                continue
                            row = result['row']
                            if reason := excluded(row):
                                statistics['leaf_' + reason] += 1
                                continue
                            if not db.execute('INSERT OR IGNORE INTO output_seen VALUES (?)', (position_key(row['sfen']),)).rowcount:
                                statistics['duplicate_leaf_or_mirror'] += 1
                                continue
                            output.write(json.dumps(row, separators=(',', ':')) + '\n')
                            statistics['accepted'] += 1
                            statistics['changed_by_qsearch'] += bool(row['qsearch_pv'])
                            statistics[f'teacher_depth_{row["teacher_depth"]}'] += 1
                        db.commit()
                        print(json.dumps(dict(roots=statistics['input_roots'], accepted=statistics['accepted'])), flush=True)
            finally:
                for worker in registry:
                    worker.close()
        if not statistics['accepted']:
            raise ValueError('No safe nonterminal qsearch leaves were labeled')
        if any(digest_file(Path(path)) != digest for path, digest in sources.items()):
            raise RuntimeError('Leaf-generation sources changed')
        (args.output / 'data.jsonl.tmp').replace(data_path)
        summary = dict(schema_version=VERSION, complete=True, positions=statistics['accepted'],
                       data_sha256=digest_file(data_path), statistics=dict(statistics),
                       manifest_sha256=digest_file(args.output / 'manifest.json'),
                       identities=[dict(engine=w.engine.identity, teacher=w.teacher.identity) for w in registry[:1]],
                       limitations=['Qsearch follows the selected evaluator and bounded tactical move set.',
                                    'The external teacher relabels each resulting leaf; labels remain approximate.',
                                    'Repetition history is preserved when supplied by the input; standalone SFEN roots lack earlier history.',
                                    'Keep source games and all their descendants in the same split.'])
        write_json(summary_path, summary)
        return summary


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    parser.add_argument('--eval-file', type=Path)
    parser.add_argument('--engine-option', action='append', default=[])
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--teacher-option', action='append', default=[])
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--data', type=Path, nargs='*', default=[])
    parser.add_argument('--matches', type=Path, nargs='*', default=[])
    parser.add_argument('--match-positions', choices=('roots', 'pv', 'both'), default='pv')
    parser.add_argument('--match-side', choices=('candidate', 'baseline', 'both'), default='candidate')
    parser.add_argument('--exclude', type=Path, nargs='*', default=[])
    parser.add_argument('--nodes', type=positive, default=20000)
    parser.add_argument('--qnodes', type=positive, default=100000)
    parser.add_argument('--qmaxply', type=positive, default=12)
    parser.add_argument('--min-depth', type=positive, default=4)
    parser.add_argument('--max-score', type=positive, default=6000)
    parser.add_argument('--score-scale', type=float, default=1.)
    parser.add_argument('--timeout', type=positive, default=120)
    parser.add_argument('--sample-every', type=positive, default=1)
    parser.add_argument('--sample-leaves', type=int, default=0,
                        help='Expand each selected root into actual full-search evaluation samples (0 disables)')
    parser.add_argument('--sample-nodes', type=positive, default=3000)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--limit', type=positive)
    parser.add_argument('--workers', type=positive, default=4)
    parser.add_argument('--output', type=Path, required=True)
    return parser


if __name__ == '__main__':
    print(json.dumps(run(argument_parser().parse_args()), indent=2))

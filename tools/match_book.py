#!/usr/bin/env python3
"""Paired book/no-book matches and separate post-book position analysis.

All searches use a fixed node budget and one thread. Games use fresh engine
processes, preserve full move history, and are adjudicated by match_referee.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from shidare_tools.cli import positive
from shidare_tools.engines import Player, Referee
from shidare_tools.files import digest_file, fingerprint, frozen_manifest, read_json, write_json
from shidare_tools.match import SIDES, check_openings, pair_means
from shidare_tools.match_runner import play_book_pair_game
from shidare_tools.openings import collect_exclusions, sample_holdout_openings
from shidare_tools.parallel import parallel_jobs
from shidare_tools.stats import paired_interval
from shidare_tools.usi import key

VERSION = 1


def prepare(args):
    exclude_path = getattr(args, 'exclude_openings', None)
    excluded_positions, _ = collect_exclusions([exclude_path] if exclude_path else ())
    openings, corpus, available, selected = sample_holdout_openings(
        args.work_db,
        args.pairs,
        args.seed,
        prefix_lengths=(2, 4, 6, 8),
        excluded_positions=excluded_positions,
        unique_source_games=False,
    )
    output = {'schema_version': VERSION, 'seed': args.seed, 'pairs': args.pairs,
              'source_corpus_sha256': corpus,
              'source': 'held-out games only, first move 2g2f/7g7f/5g5f, SFEN-deduplicated',
              'sampling': 'round-robin prefix lengths 2/4/6/8, shuffled unique positions per length; no book-hit or score filter',
              'available_by_prefix_length': available,
              'selected_by_prefix_length': selected,
              'openings': openings}
    if exclude_path:
        output['excluded_openings_sha256'] = digest_file(exclude_path)
        output['excluded_position_count'] = len(excluded_positions)
    if args.output.exists() and read_json(args.output) != output:
        raise ValueError('Refusing to replace a different frozen opening suite')
    write_json(args.output, output)
    print(f'Frozen {args.pairs} opening pairs plus startpos: {args.output}', flush=True)


def play_game(args, opening, nodes, book_side):
    return play_book_pair_game(
        opening=opening,
        nodes=nodes,
        book_side=book_side,
        engine_path=args.engine,
        book_path=args.book,
        referee_path=args.referee,
        max_plies=args.max_plies,
        schema_version=VERSION,
    )


def run_matches(args):
    suite = read_json(args.openings)
    check_openings(suite['openings'])
    config = {'schema_version': VERSION, 'engine_sha256': digest_file(args.engine),
              'book_sha256': digest_file(args.book), 'referee_sha256': digest_file(args.referee),
              'openings_sha256': digest_file(args.openings), 'nodes_per_move': args.nodes,
              'max_plies': args.max_plies, 'threads': 1, 'hash_mb': 16,
              'entering_king_rule': 'CSARule24', 'resign_value': 99999,
              'fresh_processes_per_game': True, 'paired_color_swap': True,
              'primary_measure': 'mean book score; win=1, draw=0.5, loss=0',
              'exit_offsets_plies': [0, 4, 8], 'substantial_drop_cp': 200,
              'expected_games': len(suite['openings']) * 2 * len(args.nodes)}
    frozen_manifest(args.output / 'manifest.json', config)
    frozen_manifest(args.output / 'openings.json', suite)
    jobs = [(o, n, side) for n in args.nodes for o in suite['openings'] for side in SIDES]
    pending = [j for j in jobs if not (args.output / 'games' / f'{j[1]}-{j[0]["id"]}-{j[2]}.json').exists()]
    print(f'matches: {len(jobs)-len(pending)} cached, {len(pending)} pending', flush=True)
    for number, (_, result) in enumerate(parallel_jobs(
            pending, lambda j: play_game(args, *j), args.workers), 1):
        write_json(args.output / 'games' / (result['id'] + '.json'), result)
        print(f'match {number}/{len(pending)} {result["id"]} '
              f'book={result["book_score"]} plies={result["plies"]} '
              f'{result["terminal_reason"]}', flush=True)
    if digest_file(args.engine) != config['engine_sha256'] or digest_file(args.book) != config['book_sha256']:
        raise RuntimeError('Engine or book changed during matches')
    summarize(args.output)


def match_statistics(games):
    scores = pair_means(games, 'book_side', 'book_score', complete_only=True)
    counts = Counter(g['book_score'] for g in games)
    exits = [g['permanent_exit_ply'] for g in games if g['permanent_exit_ply'] is not None]
    return {'games': len(games), 'complete_pairs': len(scores),
            'book_wins': counts[1.0], 'book_losses': counts[0.0], 'draws': counts[0.5],
            'score_rate': statistics.fmean(g['book_score'] for g in games) if games else None,
            'paired_bootstrap_95_percent_interval': paired_interval(scores) if len(scores) >= 2 else None,
            'by_book_color': {side: dict(Counter(str(g['book_score']) for g in games if g['book_side'] == side))
                              for side in SIDES},
            'terminal_reasons': dict(Counter(g['terminal_reason'] for g in games)),
            'games_with_book_hit': sum(bool(g['book_hit_plies']) for g in games),
            'median_book_hits': statistics.median(len(g['book_hit_plies']) for g in games) if games else None,
            'median_exit_ply': statistics.median(exits) if exits else None,
            'unique_full_game_sequences': len({tuple(g['moves']) for g in games})}


def audit_position(args, job):
    with Player(args.engine, analysis=True) as engine:
        result = engine.search(job['history'], args.nodes)
    if result['book_hit']:
        raise RuntimeError('Auditor used a book')
    return {'history': job['history'], 'analysis': result['score'],
            'bestmove': result['move'], 'elapsed_ms': result['elapsed_ms']}


def audit_key(history, engine_hash, nodes):
    return fingerprint([VERSION, engine_hash, nodes, history], compact=False)


def audit(args):
    manifest = read_json(args.output / 'manifest.json')
    if digest_file(args.engine) != manifest['engine_sha256']:
        raise ValueError('Auditor must use the frozen engine binary')
    config = {'engine_sha256': manifest['engine_sha256'], 'nodes': args.nodes,
              'offsets': [0, 4, 8], 'score_perspective': 'player who has the book in the anchor game',
              'auditor': 'fresh Shidare process, own book disabled; not an independent stronger engine'}
    frozen_manifest(args.output / 'audit_manifest.json', config)
    games = [read_json(p) for p in sorted((args.output / 'games').glob('*.json'))]
    if len(games) != manifest['expected_games']:
        raise ValueError('Complete the matches before auditing')
    by_id = {g['id']: g for g in games}
    jobs, windows = {}, []
    for g in games:
        exit_ply = g['permanent_exit_ply']
        if exit_ply is None:
            continue
        other_side = 'w' if g['book_side'] == 'b' else 'b'
        control = by_id[f'{g["nodes_per_move"]}-{g["opening_id"]}-{other_side}']
        window = {'game_id': g['id'], 'group': g['group'], 'nodes_per_move': g['nodes_per_move'],
                  'exit_ply': exit_ply, 'book_side': g['book_side'], 'points': {}}
        for role, game in [('book', g), ('control_same_color', control)]:
            window['points'][role] = {}
            for offset in config['offsets']:
                length = exit_ply - 1 + offset
                if length >= len(game['moves']):
                    window['points'][role][str(offset)] = None
                    continue
                history = game['moves'][:length]
                aid = audit_key(history, manifest['engine_sha256'], args.nodes)
                jobs[aid] = {'id': aid, 'history': history}
                window['points'][role][str(offset)] = aid
        windows.append(window)
    pending = [j for aid, j in jobs.items() if not (args.output / 'audit' / (aid + '.json')).exists()]
    print(f'audit: {len(jobs)-len(pending)} cached, {len(pending)} pending', flush=True)
    for n, (job, result) in enumerate(parallel_jobs(pending, lambda j: audit_position(args, j), args.workers), 1):
        write_json(args.output / 'audit' / (job['id'] + '.json'), result)
        if n % 100 == 0 or n == len(pending):
            print(f'audit {n}/{len(pending)}', flush=True)
    for window in windows:
        for role, points in window['points'].items():
            for offset, aid in points.items():
                if aid is None:
                    continue
                record = read_json(args.output / 'audit' / (aid + '.json'))
                score = record['analysis']
                if score is None or score['score_type'] != 'cp':
                    points[offset] = {'cp': None, 'analysis': score}
                else:
                    side = 'b' if len(record['history']) % 2 == 0 else 'w'
                    value = score['score'] * (1 if side == window['book_side'] else -1)
                    points[offset] = {'cp': value, 'depth': score['depth']}
    write_json(args.output / 'exit_windows.json', windows)
    summarize(args.output)


def exit_statistics(windows):
    result = {'eligible_games': len(windows), 'drop_threshold_cp': 200, 'offsets_are_total_plies': True}
    for role in ('book', 'control_same_color'):
        points = [w['points'][role] for w in windows]
        entry = [p['0']['cp'] for p in points if p.get('0') is not None and p['0'].get('cp') is not None]
        result[role] = {'entry_cp_count': len(entry), 'entry_cp_mean': statistics.fmean(entry) if entry else None,
                        'entry_cp_median': statistics.median(entry) if entry else None,
                        'entry_below_minus_200_cp': sum(v <= -200 for v in entry)}
        for offset in ('4', '8'):
            deltas = [p[offset]['cp'] - p['0']['cp'] for p in points
                      if p.get('0') is not None and p.get(offset) is not None
                      and p['0'].get('cp') is not None and p[offset].get('cp') is not None]
            result[role][f'delta_after_{offset}_plies'] = {
                'count': len(deltas), 'mean': statistics.fmean(deltas) if deltas else None,
                'median': statistics.median(deltas) if deltas else None,
                'ended_before_sample': sum(p.get(offset) is None for p in points),
                'non_cp_or_missing_score': sum(p.get(offset) is not None and p[offset].get('cp') is None for p in points),
                'drops_at_least_200_cp': sum(d <= -200 for d in deltas),
                'drop_rate': sum(d <= -200 for d in deltas) / len(deltas) if deltas else None}
    paired_changes = defaultdict(list)
    for w in windows:
        b, c = w['points']['book'], w['points']['control_same_color']
        if all(p.get(o) is not None and p[o].get('cp') is not None
               for p in (b, c) for o in ('0', '8')):
            delta = (b['8']['cp'] - b['0']['cp']) - (c['8']['cp'] - c['0']['cp'])
            paired_changes[w['game_id'].rsplit('-', 1)[0]].append(delta)
    opening_means = [statistics.fmean(values) for values in paired_changes.values()]
    result['matched_delta_difference_after_8_plies'] = {
        'openings': len(opening_means), 'positive_means_book_deteriorates_less': True,
        'mean_cp_per_opening': statistics.fmean(opening_means) if opening_means else None,
        'paired_bootstrap_95_percent_interval': paired_interval(opening_means) if len(opening_means) > 1 else None}
    worst = []
    for w in windows:
        points = w['points']['book']
        if all(points.get(o) is not None and points[o].get('cp') is not None for o in ('0', '8')):
            worst.append({'game_id': w['game_id'], 'exit_ply': w['exit_ply'],
                          'entry_cp': points['0']['cp'], 'after_8_plies_cp': points['8']['cp'],
                          'delta_cp': points['8']['cp'] - points['0']['cp']})
    result['worst_book_drops'] = sorted(worst, key=lambda x: (x['delta_cp'], x['game_id']))[:10]
    return result


def summarize(output):
    manifest = read_json(output / 'manifest.json')
    games = [read_json(p) for p in sorted((output / 'games').glob('*.json'))]
    windows = read_json(output / 'exit_windows.json') if (output / 'exit_windows.json').exists() else None
    result = {'schema_version': VERSION, 'manifest': manifest, 'completed_games': len(games),
              'complete': len(games) == manifest['expected_games'], 'conditions': {},
              'interval_method': {'method': 'percentile bootstrap over color-swapped opening pairs',
                                  'confidence': 0.95, 'resamples': 10000, 'seed': 20260930},
              'limitations': [
                  'Conditional on this fixed held-out opening suite and same-engine opposition',
                  'Prefix lengths are balanced and distinct positions sampled uniformly; this is not natural opening-frequency weighting',
                  'Two color-swapped games are resampled together; related opening families may still correlate',
                  'Startpos is deterministic and reported separately, not counted as repeated independent samples',
                  'Fixed nodes measure move choice; saved book time is not transferred to later moves',
                  'Ply-cap draws are artificial and listed separately',
                  'Post-exit evaluation uses Shidare itself and excludes mate/missing scores from CP averages',
                  'Bootstrap intervals are per condition, without multiplicity correction']}
    for nodes in manifest['nodes_per_move']:
        group = [g for g in games if g['nodes_per_move'] == nodes]
        condition = {name: match_statistics([g for g in group if g['group'] == name])
                     for name in ('holdout', 'startpos')}
        if windows is not None:
            condition['post_exit'] = exit_statistics(
                [w for w in windows if w['nodes_per_move'] == nodes and w['group'] == 'holdout'])
        result['conditions'][str(nodes)] = condition
    write_json(output / 'summary.json', result)
    print(json.dumps({n: r['holdout'] for n, r in result['conditions'].items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--work-db', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--pairs', type=positive, default=100)
    prep.add_argument('--seed', type=int, default=20260930)
    prep.add_argument('--exclude-openings', type=Path,
                      help='Exclude SFENs from a previous suite before sampling')
    run = commands.add_parser('run')
    run.add_argument('--engine', type=Path, default=Path('build/shidare'))
    run.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    run.add_argument('--book', type=Path, default=Path('book/shidare_book.db'))
    run.add_argument('--openings', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--nodes', type=positive, nargs='+', default=[10000, 50000])
    run.add_argument('--max-plies', type=positive, default=320)
    run.add_argument('--workers', type=positive, default=8)
    check = commands.add_parser('audit')
    check.add_argument('--engine', type=Path, default=Path('build/shidare'))
    check.add_argument('--output', type=Path, required=True)
    check.add_argument('--nodes', type=positive, default=200000)
    check.add_argument('--workers', type=positive, default=8)
    summary = commands.add_parser('summarize')
    summary.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'run':
        if len(set(args.nodes)) != len(args.nodes):
            parser.error('Duplicate node budgets')
        run_matches(args)
    elif args.command == 'audit':
        audit(args)
    else:
        summarize(args.output)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""現行定跡・候補定跡・定跡なしをノード制／持ち時間制で先後交換比較する。"""
import argparse
from pathlib import Path
import platform
import random

from shidare_tools.cli import positive
from shidare_tools.engines import Player
from shidare_tools.files import (atomic_write, changed_sources, code_fingerprint, digest_file, frozen_manifest,
                                 read_json, write_json)
from shidare_tools.match_runner import (
    COMPARISON_PAIRS as PAIRS,
    COMPARISON_VARIANTS as VARIANTS,
    available_physical_cores as available_cores,
    charge_byoyomi_clock as charge_clock,
    comparison_jobs_for as jobs_for,
    comparison_statistics as statistics_for,
    play_book_comparison_game,
    run_with_cpu_affinity,
)


def play(args, job, cpu):
    return play_book_comparison_game(
        job=job,
        cpu=cpu,
        engine_path=args.engine,
        referee_path=args.referee,
        current_book=args.current,
        candidate_book=args.candidate,
        nodes=args.nodes,
        main_ms=args.main_ms,
        byoyomi_ms=args.byoyomi_ms,
        margin_ms=args.margin_ms,
        max_plies=args.max_plies,
    )


def summarize(output):
    manifest = read_json(output / 'manifest.json')
    games = [read_json(p) for p in sorted((output / 'games').glob('*.json'))]
    result = {'manifest': manifest, 'completed_games': len(games),
              'complete': len(games) == manifest['expected_games'], 'comparisons': {},
              'limitations': ['Same engine and evaluator; no external rating calibration',
                              'Intervals resample color-swapped opening pairs; related opening families may correlate',
                              'Clock games are not deterministic; OS scheduling and other system load remain',
                              'Clock consumption includes IPC latency, rounded up to milliseconds',
                              'Ply-cap draws and time forfeits are listed separately',
                              'Remaining clock comparisons follow different trajectories; not a causal estimate of saved time',
                              'Per-comparison intervals are not multiplicity-adjusted']}
    for mode in ('nodes', 'clock'):
        for a, b in PAIRS:
            result['comparisons'][f'{mode}:{a}:{b}'] = {
                group: statistics_for([g for g in games if (g['mode'], g['a'], g['b'], g['group']) == (mode, a, b, group)])
                for group in ('holdout', 'startpos')}
    write_json(output / 'summary.json', result)
    return result


def run(args):
    suite = read_json(args.openings)
    jobs = jobs_for(suite, args.nodes, args.clock_pairs)
    if len({j['id'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate opening IDs')
    cores = available_cores()
    if args.clock_workers > len(cores) and cores:
        raise ValueError('Clock workers exceed available physical cores')
    hashes = {name + '_sha256': digest_file(getattr(args, name))
              for name in ('engine', 'referee', 'current', 'candidate', 'openings')}
    manifest = dict(hashes, schema_version=1, nodes=args.nodes, main_ms=args.main_ms,
                    byoyomi_ms=args.byoyomi_ms, margin_ms=args.margin_ms, clock_pairs=args.clock_pairs,
                    max_plies=args.max_plies, threads=1, hash_mb=16, expected_games=len(jobs),
                    entering_king_rule='CSARule24', node_workers=args.node_workers,
                    clock_workers=args.clock_workers, cpu_affinity_cores=cores,
                    platform=platform.system(), machine=platform.machine(), job_order_seed=20261001,
                    code_sha256=code_fingerprint(__file__))
    frozen_manifest(args.output / 'manifest.json', manifest)
    frozen_openings = args.output / 'openings.json'
    if frozen_openings.exists() and frozen_openings.read_bytes() != args.openings.read_bytes():
        raise ValueError('Frozen opening file differs')
    if not frozen_openings.exists():
        atomic_write(frozen_openings, args.openings.read_bytes())
    for mode in args.modes:
        pending = [j for j in jobs if j['mode'] == mode and not (args.output / 'games' / (j['id'] + '.json')).exists()]
        random.Random(20261001).shuffle(pending)
        workers = args.node_workers if mode == 'nodes' else args.clock_workers
        print(f'{mode}: {len(pending)} pending', flush=True)
        for number, (_, result) in enumerate(
            run_with_cpu_affinity(pending, workers, cores, lambda job, cpu: play(args, job, cpu)), 1
        ):
            write_json(args.output / 'games' / (result['id'] + '.json'), result)
            print(f'{mode} {number}/{len(pending)} {result["id"]} a_score={result["a_score"]} {result["terminal_reason"]}', flush=True)
    for name in ('engine', 'referee', 'current', 'candidate', 'openings'):
        if hashes[name + '_sha256'] != digest_file(getattr(args, name)):
            raise RuntimeError(f'{name} changed during comparison')
    if changed_sources(manifest['code_sha256']):
        raise RuntimeError('Runner code changed during comparison')
    result = summarize(args.output)
    print('completed games:', result['completed_games'], 'complete:', result['complete'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--current', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--openings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--nodes', type=positive, default=50000)
    parser.add_argument('--main-ms', type=positive, default=5000)
    parser.add_argument('--byoyomi-ms', type=positive, default=100)
    parser.add_argument('--margin-ms', type=positive, default=10)
    parser.add_argument('--clock-pairs', type=positive, default=40)
    parser.add_argument('--max-plies', type=positive, default=320)
    parser.add_argument('--node-workers', type=positive, default=8)
    parser.add_argument('--clock-workers', type=positive, default=4)
    parser.add_argument('--modes', nargs='+', choices=('nodes', 'clock'), default=['nodes', 'clock'])
    args = parser.parse_args()
    if args.margin_ms >= args.byoyomi_ms:
        parser.error('Clock margin must be smaller than byoyomi')
    run(args)


if __name__ == '__main__':
    main()

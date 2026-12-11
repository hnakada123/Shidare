#!/usr/bin/env python3
"""Compare engines with paired openings, nodes/real clocks, and optional paired SPRT.

Examples (all times in milliseconds):
  --nodes 10000 50000 --threads 1 4
  --movetime 100 1000 --threads 1 4
  --time-control 10000+100 --threads 4 --sprt 0 5
  --engine-option 'EvalFile=/absolute/path/model.nnue'

SPRT uses the five color-pair outcomes as observations, never independent games.
Use a sufficiently large, independently sampled held-out opening suite; the small
bundled development suite is for functional checks and exploratory comparisons.
"""
import argparse
import math
from pathlib import Path
import re

from shidare_tools.cli import parse_usi_options, positive
from shidare_tools.files import (changed_sources, code_fingerprint, digest_file, frozen_manifest, option_files,
                                 read_json, write_json)
from shidare_tools.match import (SIDES, candidate_summary as summarize, command_and_deadline, game_id, sprt_status)
from shidare_tools.match_runner import (Participant, TimeControl, play_search_game, run_paired_sprt_batches)
from shidare_tools.match_validate import verify_match_game
from shidare_tools.openings import load_openings

VERSION = 2
CONTROL_OPTIONS = {'Threads', 'Hash', 'USI_Hash', 'MultiPV', 'USI_MultiPV',
                   'USI_Ponder', 'USI_OwnBook', 'BookFile', 'MaxMovesToDraw',
                   'EnteringKingRule', 'ResignValue', 'USI_LimitStrength', 'USI_AnalyseMode'}


def custom_options(values):
    return parse_usi_options(
        values,
        forbidden=CONTROL_OPTIONS,
        strip=True,
        reject_duplicates=True,
        resolve_files=True,
        allow_empty_value=False,
    )


def conditions(args):
    controls = []
    if args.movetime:
        for n in args.movetime:
            for threads in args.threads:
                controls.append(TimeControl(mode='movetime', movetime_ms=n, threads=threads).to_manifest_dict())
    elif args.time_control:
        base, increment = args.time_control
        for threads in args.threads:
            controls.append(TimeControl(
                mode='clock', base_ms=base, increment_ms=increment,
                byoyomi_ms=args.byoyomi, threads=threads,
            ).to_manifest_dict())
    else:
        for n in args.nodes:
            for threads in args.threads:
                controls.append(TimeControl(mode='nodes', nodes=n, threads=threads).to_manifest_dict())
    return controls


def play(args, opening, condition, side):
    candidate = Participant('candidate', args.engine, condition['threads'], args.hash_mb,
                            options=args.engine_options)
    baseline = Participant('baseline', args.baseline, condition['threads'], args.hash_mb,
                           options=args.baseline_options)
    return play_search_game(
        opening=opening,
        condition=condition,
        candidate_side=side,
        candidate=candidate,
        baseline=baseline,
        referee_path=args.referee,
        max_plies=args.max_plies,
        clock_tolerance_ms=args.clock_tolerance_ms,
        response_timeout_ms=args.response_timeout_ms,
        schema_version=VERSION,
    )


def run(args):
    suite = load_openings(args.openings, args.referee)
    if args.sprt and args.sprt_group not in {o['group'] for o in suite['openings']}:
        raise ValueError('No openings in the selected SPRT group')
    if any(len(o['moves']) >= args.max_plies for o in suite['openings']):
        raise ValueError('Ply cap must leave room to play after every opening')
    configs = conditions(args)
    hashes = {name + '_sha256': digest_file(getattr(args, name))
              for name in ('engine', 'baseline', 'referee', 'openings')}
    files = option_files(args.engine_options) | option_files(args.baseline_options)
    manifest = dict(hashes, schema_version=VERSION, conditions=configs,
                    nodes_per_move=args.nodes or [], threads=args.threads[0] if len(args.threads) == 1 else args.threads,
                    hash_mb=args.hash_mb, books=False, max_plies=args.max_plies,
                    entering_king_rule='CSARule24', resign_value=99999,
                    expected_games=len(suite['openings']) * 2 * len(configs), paired_color_swap=True,
                    clock_tolerance_ms=args.clock_tolerance_ms, response_timeout_ms=args.response_timeout_ms,
                    engine_options=args.engine_options, baseline_options=args.baseline_options,
                    option_file_sha256=files, pairs_per_batch=args.workers,
                    code_sha256=code_fingerprint(__file__),
                    sprt=None if not args.sprt else {
                        'elo0': args.sprt[0], 'elo1': args.sprt[1], 'alpha': args.sprt_alpha,
                        'beta': args.sprt_beta, 'minimum_pairs': args.sprt_min_pairs,
                        'group': args.sprt_group})
    frozen_manifest(args.output / 'manifest.json', manifest)
    frozen_manifest(args.output / 'openings.json', suite)
    expected = {game_id(c, o, s) for c in configs for o in suite['openings'] for s in SIDES}
    actual = {p.stem for p in (args.output / 'games').glob('*.json')}
    if actual - expected:
        raise ValueError('Unexpected cached games in output directory')
    print(f'engine matches: {len(actual)} cached, {len(expected)-len(actual)} pending', flush=True)

    def play_pair(job):
        opening, config = job
        games = []
        for side in SIDES:
            gid = game_id(config, opening, side)
            path = args.output / 'games' / (gid + '.json')
            if path.exists():
                game = read_json(path)
                if (game.get('id') != gid or game.get('condition') != config or
                        game.get('opening_id') != opening['id'] or game.get('candidate_side') != side):
                    raise ValueError(f'Cached game metadata mismatch: {gid}')
                verify_match_game(args.referee, game, opening, manifest)
            else:
                game = play(args, opening, config, side)
                write_json(path, game)
                print(f'{gid} candidate={game["candidate_score"]} {game["terminal_reason"]}', flush=True)
            games.append(game)
        return games

    all_games, statuses = run_paired_sprt_batches(
        configs=configs,
        openings=suite['openings'],
        workers=args.workers,
        play_pair=play_pair,
        sprt_args=tuple(args.sprt) if args.sprt else None,
        sprt_group=args.sprt_group,
        sprt_alpha=args.sprt_alpha,
        sprt_beta=args.sprt_beta,
        sprt_min_pairs=args.sprt_min_pairs,
        sprt_path=args.output / 'sprt.json',
    )
    for name in ('engine', 'baseline', 'referee', 'openings'):
        if digest_file(getattr(args, name)) != hashes[name + '_sha256']:
            raise RuntimeError(f'{name} changed during matches')
    for path in changed_sources(files | manifest['code_sha256']):
        raise RuntimeError(f'Evaluation/options or runner code file changed during matches: {path}')
    groups = sorted({'holdout', 'startpos'} | {o['group'] for o in suite['openings']})
    result = {'manifest': manifest, 'complete': True, 'completed_games': len(all_games),
              'all_openings_played': len(all_games) == len(expected), 'conditions': {},
              'sprt': statuses, 'limitations': [
                  'Scores compare these binaries and options only; no external rating calibration',
                  'Opening pairs are sampling units; related opening families can correlate',
                  'The bundled development suite is small and is not a held-out strength benchmark',
                  'Ply-cap draws are artificial; wall clocks include command/response overhead',
                  'Bootstrap intervals are descriptive, not valid sequential confidence intervals',
                  'SPRT is a regularized generalized likelihood test with asymptotic error targets',
                  'SPRT checks complete fixed-order batches; thresholds are per condition']}
    for config in configs:
        result['conditions'][config['id']] = {
            group: summarize([g for g in all_games if g['condition'] == config and g['group'] == group])
            for group in groups}
    write_json(args.output / 'summary.json', result)
    if args.sprt:
        write_json(args.output / 'sprt.json', statuses)
    print(result['conditions'], flush=True)
    return result


def parse_time_control(value):
    if not re.fullmatch(r'[1-9][0-9]*\+[0-9]+', value):
        raise argparse.ArgumentTypeError('Expected BASE_MS+INCREMENT_MS, e.g. 10000+100')
    return tuple(map(int, value.split('+')))


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument('--engine', type=Path, required=True)
    result.add_argument('--baseline', type=Path, required=True)
    result.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    result.add_argument('--openings', type=Path, required=True)
    result.add_argument('--output', type=Path, required=True)
    budget = result.add_mutually_exclusive_group()
    budget.add_argument('--nodes', type=positive, nargs='+')
    budget.add_argument('--movetime', type=positive, nargs='+', metavar='MS')
    budget.add_argument('--time-control', type=parse_time_control, metavar='BASE_MS+INC_MS')
    result.add_argument('--byoyomi', type=int, default=0, metavar='MS')
    result.add_argument('--threads', type=positive, nargs='+', default=[1])
    result.add_argument('--hash-mb', type=positive, default=16)
    result.add_argument('--engine-option', action='append', default=[], metavar='NAME=VALUE')
    result.add_argument('--baseline-option', action='append', default=[], metavar='NAME=VALUE')
    result.add_argument('--max-plies', type=positive, default=320)
    result.add_argument('--workers', type=positive, default=8, help='Concurrent opening pairs')
    result.add_argument('--clock-tolerance-ms', type=int, default=100,
                        help='Allowed command/response overhead; recorded in manifest')
    result.add_argument('--response-timeout-ms', type=positive, default=120000,
                        help='Emergency response timeout for fixed-node searches')
    result.add_argument('--sprt', type=float, nargs=2, metavar=('ELO0', 'ELO1'))
    result.add_argument('--sprt-group', default='holdout')
    result.add_argument('--sprt-alpha', type=float, default=0.05)
    result.add_argument('--sprt-beta', type=float, default=0.05)
    result.add_argument('--sprt-min-pairs', type=positive, default=20)
    return result


def parse_args(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if not args.nodes and not args.movetime and not args.time_control:
        args.nodes = [10000, 50000]
    for values in (args.nodes or [], args.movetime or [], args.threads):
        if len(values) != len(set(values)):
            argument_parser.error('Duplicate budgets or thread counts')
    if args.clock_tolerance_ms < 0 or args.byoyomi < 0 or (args.byoyomi and not args.time_control):
        argument_parser.error('Tolerances must be nonnegative; byoyomi requires a clock control')
    if args.sprt and (not all(math.isfinite(e) and abs(e) <= 1000 for e in args.sprt) or
                      not args.sprt[0] < args.sprt[1]):
        argument_parser.error('SPRT requires finite -1000 <= ELO0 < ELO1 <= 1000')
    if not 0 < args.sprt_alpha < 0.5 or not 0 < args.sprt_beta < 0.5:
        argument_parser.error('SPRT alpha and beta must be between 0 and 0.5')
    try:
        args.engine_options = custom_options(args.engine_option)
        args.baseline_options = custom_options(args.baseline_option)
    except ValueError as error:
        argument_parser.error(str(error))
    return args


if __name__ == '__main__':
    run(parse_args())

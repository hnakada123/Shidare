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
from collections import Counter, defaultdict
from contextlib import ExitStack
import math
from pathlib import Path
import queue
import re
import statistics
import time

from build_book import LineProcess, digest_file, parse_search, positive
from match_book import (Referee, book_score, frozen_manifest, paired_interval,
                        parallel_jobs, position_command, read_json, write_json)

VERSION = 2
SIDES = ('b', 'w')
CONTROL_OPTIONS = {'Threads', 'Hash', 'USI_Hash', 'MultiPV', 'USI_MultiPV',
                   'USI_Ponder', 'USI_OwnBook', 'BookFile', 'MaxMovesToDraw',
                   'EnteringKingRule', 'ResignValue', 'USI_LimitStrength', 'USI_AnalyseMode'}


def custom_options(values):
    result = {}
    for value in values:
        if '=' not in value or '\n' in value or '\r' in value:
            raise ValueError('Engine options must be NAME=VALUE without newlines')
        name, setting = (part.strip() for part in value.split('=', 1))
        if not name or not setting or name in result or name in CONTROL_OPTIONS:
            raise ValueError(f'Duplicate, empty or runner-controlled engine option: {name}')
        path = Path(setting).expanduser()
        result[name] = str(path.resolve()) if path.is_file() else setting
    return result


def option_files(options):
    paths = {Path(value).resolve() for value in options.values() if Path(value).is_file()}
    directory = Path(options.get('EvalDir', '.')).expanduser().resolve()
    if 'EvalDir' in options and directory.is_dir():
        paths.update(p.resolve() for p in directory.rglob('*') if p.is_file()
                     and (p.suffix in ('.bin', '.nnue', '.onnx') or p.name == 'eval'))
    if options.get('EvalFile'):
        file = Path(options['EvalFile'])
        file = file if file.is_absolute() else directory / file
        if file.is_file():
            paths.add(file.resolve())
    return {str(path): digest_file(path) for path in sorted(paths)}


class SearchPlayer(LineProcess):
    """Dedicated match player; the book comparison tools keep their old behavior."""
    def __init__(self, executable, threads, hash_mb, options):
        super().__init__([str(executable.resolve())])
        try:
            self.send('usi')
            lines = self.until('usiok')
            self.identity = [line for line in lines if line.startswith('id ')]
            specifications = {m[1]: m[2] for line in lines
                              if (m := re.match(r'^option name (.+?) type (.+)$', line))}
            names = specifications.keys()
            defaults = {'Threads': threads, 'Hash' if 'Hash' in names else 'USI_Hash': hash_mb,
                        'MultiPV': 1, 'USI_Ponder': 'false', 'USI_OwnBook': 'false', 'BookFile': 'no_book',
                        'USI_LimitStrength': 'false', 'USI_AnalyseMode': 'false',
                        'ResignValue': 99999, 'MaxMovesToDraw': 0, 'EnteringKingRule': 'CSARule24'}
            if threads > 1 and 'Threads' not in names:
                raise ValueError(f'Engine does not expose Threads: {executable}')
            missing = options.keys() - names
            if missing:
                raise ValueError(f'Engine does not expose requested options: {sorted(missing)}')
            self.options = {name: value for name, value in defaults.items() if name in names}
            self.options.update(options)
            for name, value in self.options.items():
                limits = re.search(r'^spin .*\bmin (-?\d+) max (-?\d+)\b', specifications[name])
                if limits and (not re.fullmatch(r'-?\d+', str(value)) or
                               not int(limits[1]) <= int(value) <= int(limits[2])):
                    raise ValueError(f'Option outside advertised range: {name}={value}')
                self.send(f'setoption name {name} value {value}')
            self.send('isready')
            self.ready_output = self.until('readyok')
            # An engine must not silently substitute a different evaluator in an A/B test.
            if any(re.search(r'\b(error|failed|failure|invalid)\b', line, re.I)
                   for line in self.ready_output):
                raise RuntimeError(f'Engine initialization failed: {self.ready_output}')
            self.send('usinewgame')
        except BaseException:
            self.close()
            raise

    def search(self, history, command, timeout_ms):
        self.send(position_command(history))
        started = time.monotonic()
        self.send(command)
        lines, failure = [], None
        deadline = started + timeout_ms / 1000
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                failure = 'timeout'
                break
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty:
                failure = 'timeout'
                break
            if line is None:
                failure = 'engine_exit'
                break
            lines.append(line)
            if line.startswith('bestmove '):
                break
        elapsed_ms = (time.monotonic() - started) * 1000
        if failure == 'timeout' and self.process.poll() is None:
            self.process.kill()
        parsed = parse_search(lines)
        scores = parsed[max(parsed)] if parsed else {}
        move = lines[-1].split()[1] if not failure and len(lines[-1].split()) > 1 else None
        score = scores.get(move) or (max(scores.values(), key=lambda s: s['score']) if scores else None)
        metrics = {}
        for line in lines:
            if line.startswith('info ') and not line.startswith('info string '):
                for name in ('depth', 'seldepth', 'nodes', 'time', 'nps', 'hashfull'):
                    m = re.search(rf'\b{name} (\d+)\b', line)
                    if m:
                        metrics[name] = int(m[1])
        return {'move': move, 'book_hit': any('book hit' in line for line in lines),
                'score': score, 'completed_depth': score['depth'] if score else 0,
                'nodes': metrics.get('nodes', 0), 'engine_time_ms': metrics.get('time'),
                'metrics': metrics, 'elapsed_ms': elapsed_ms, 'failure': failure,
                'command': command, 'response_timeout_ms': timeout_ms}


def conditions(args):
    budgets = []
    if args.movetime:
        budgets = [{'mode': 'movetime', 'movetime_ms': n, 'key': f'movetime{n}'} for n in args.movetime]
    elif args.time_control:
        base, increment = args.time_control
        budgets = [{'mode': 'clock', 'base_ms': base, 'increment_ms': increment,
                    'byoyomi_ms': args.byoyomi, 'key': f'clock{base}+{increment}+{args.byoyomi}'}]
    else:
        budgets = [{'mode': 'nodes', 'nodes': n, 'key': str(n)} for n in args.nodes]
    return [dict(budget, threads=threads,
                 id=budget['key'] if threads == 1 else f'{budget["key"]}-t{threads}')
            for budget in budgets for threads in args.threads]


def command_and_deadline(condition, clocks, side, args):
    mode = condition['mode']
    if mode == 'nodes':
        return f'go nodes {condition["nodes"]}', args.response_timeout_ms, None
    if mode == 'movetime':
        available = condition['movetime_ms']
        command = f'go movetime {available}'
    else:
        increment, byoyomi = condition['increment_ms'], condition['byoyomi_ms']
        available = clocks[side] + byoyomi
        command = (f'go btime {max(0, int(clocks["b"]))} wtime {max(0, int(clocks["w"]))}'
                   f' binc {increment} winc {increment} byoyomi {byoyomi}')
    return command, max(1, available + args.clock_tolerance_ms), available


def game_id(condition, opening, side):
    return f'{condition["id"]}-{opening["id"]}-{side}'


def play(args, opening, condition, side):
    history, events = list(opening['moves']), []
    clocks = {color: condition.get('base_ms', 0) for color in SIDES}
    identities, settings = {}, {}
    with ExitStack() as stack:
        referee = stack.enter_context(Referee([str(args.referee.resolve())]))
        state = referee.state(position_command(history))
        players = {}
        for color in SIDES:
            candidate = color == side
            role = 'candidate' if candidate else 'baseline'
            players[color] = stack.enter_context(SearchPlayer(
                args.engine if candidate else args.baseline, condition['threads'], args.hash_mb,
                args.engine_options if candidate else args.baseline_options))
            identities[role], settings[role] = players[color].identity, players[color].options
        outcome, reason = state['outcome'], state['reason']
        forfeit = None
        while outcome == 'none' and len(history) < args.max_plies:
            color = state['side']
            command, deadline, available = command_and_deadline(condition, clocks, color, args)
            result = players[color].search(history, command, deadline)
            result.update(ply=len(history) + 1, side=color,
                          engine='candidate' if color == side else 'baseline',
                          clock_before_ms=clocks[color] if condition['mode'] == 'clock' else None,
                          available_ms=available, applied=False)
            failure = result['failure']
            if available is not None and result['elapsed_ms'] > available + args.clock_tolerance_ms:
                failure = 'timeout'
            if result['book_hit']:
                # Books invalidate a comparison rather than constitute a playing mistake.
                raise RuntimeError(f'Unintended book use: {result}')
            if not failure and result['move'] == 'resign':
                failure = 'resignation'
            if not failure and result['move'] not in state['legal']:
                failure = 'illegal_move'
            if failure:
                result['failure'] = failure
                events.append(result)
                outcome, reason, forfeit = 'loss', failure, color
                break
            result['applied'] = True
            if condition['mode'] == 'clock':
                clocks[color] = max(0, clocks[color] - result['elapsed_ms']) + condition['increment_ms']
                result['clock_after_ms'] = clocks[color]
            events.append(result)
            history.append(result['move'])
            state = referee.state('move ' + result['move'])
            outcome, reason = state['outcome'], state['reason']
        if outcome == 'none':
            outcome, reason = 'draw', 'runner_ply_cap'
        score = book_score(outcome, state['side'], side)
    return {'schema_version': VERSION, 'id': game_id(condition, opening, side),
            'opening_id': opening['id'], 'group': opening['group'], 'opening_moves': opening['moves'],
            'candidate_side': side, 'candidate_score': score,
            'condition': condition, 'nodes_per_move': condition.get('nodes'),
            'plies': len(history), 'moves': history, 'events': events,
            'terminal_reason': reason, 'terminal_outcome': outcome, 'forfeit_side': forfeit,
            'final_sfen': state['sfen'], 'identities': identities, 'engine_options': settings}


def pair_scores(games):
    pairs = defaultdict(list)
    for game in games:
        pairs[game['opening_id']].append(game)
    if any(len(p) != 2 or {g['candidate_side'] for g in p} != set(SIDES) for p in pairs.values()):
        raise ValueError('Incomplete color-swapped pair')
    return [statistics.fmean(g['candidate_score'] for g in p) for p in pairs.values()]


def summarize(games):
    counts = Counter(g['candidate_score'] for g in games)
    values = pair_scores(games)
    return {'games': len(games), 'pairs': len(values), 'wins': counts[1], 'losses': counts[0],
            'draws': counts[0.5], 'score_rate': statistics.fmean(values) if values else None,
            'pentanomial': [sum(value == i / 4 for value in values) for i in range(5)],
            'paired_bootstrap_95_percent_interval': paired_interval(values) if len(values) > 1 else None,
            'terminal_reasons': dict(Counter(g['terminal_reason'] for g in games))}


def constrained_distribution(counts, expectation):
    """Multinomial MLE with a fixed mean, solved with a one-dimensional dual.

    Lagrange multipliers give p_i = f_i / (1 + t * (x_i - mean)).
    The dual derivative is strictly decreasing, so bisection is sufficient.
    Zero cells receive 0.001 regularization to keep the five-point support.
    Mathematical reference: https://www.cantate.be/Fishtest/support_MLE_multinomial.pdf
    This implementation needs only the Python standard library.
    """
    weights = [max(float(c), 0.001) for c in counts]
    total = sum(weights)
    frequencies = [w / total for w in weights]
    offsets = [i / 4 - expectation for i in range(5)]
    lower = math.nextafter(-1 / max(offsets), math.inf)
    upper = math.nextafter(-1 / min(offsets), -math.inf)
    for _ in range(100):
        midpoint = (lower + upper) / 2
        derivative = sum(f * x / (1 + midpoint * x) for f, x in zip(frequencies, offsets))
        if derivative > 0:
            lower = midpoint
        else:
            upper = midpoint
    multiplier = (lower + upper) / 2
    return [f / (1 + multiplier * x) for f, x in zip(frequencies, offsets)]


def pentanomial_llr(counts, elo0, elo1):
    if len(counts) != 5 or any(c < 0 for c in counts) or not elo0 < elo1:
        raise ValueError('SPRT requires five nonnegative counts and elo0 < elo1')
    if not sum(counts):
        return 0.0
    means = [1 / (1 + 10 ** (-elo / 400)) for elo in (elo0, elo1)]
    distributions = [constrained_distribution(counts, mean) for mean in means]
    return sum(max(float(count), 0.001) * math.log(p1 / p0)
               for count, p0, p1 in zip(counts, *distributions))


def sprt_status(games, args):
    selected = [g for g in games if g['group'] == args.sprt_group]
    values = pair_scores(selected)
    counts = [sum(value == i / 4 for value in values) for i in range(5)]
    llr = pentanomial_llr(counts, *args.sprt)
    lower = math.log(args.sprt_beta / (1 - args.sprt_alpha))
    upper = math.log((1 - args.sprt_beta) / args.sprt_alpha)
    status = 'running'
    if len(values) >= args.sprt_min_pairs:
        if llr >= upper:
            status = 'accepted_h1'
        elif llr <= lower:
            status = 'accepted_h0'
    return {'model': 'pentanomial_generalized_logistic', 'group': args.sprt_group,
            'elo0': args.sprt[0], 'elo1': args.sprt[1], 'alpha': args.sprt_alpha,
            'beta': args.sprt_beta, 'llr': llr, 'lower_bound': lower, 'upper_bound': upper,
            'pairs': len(values), 'pentanomial': counts, 'status': status}


def load_openings(path, referee_path):
    suite = read_json(path)
    openings = suite.get('openings', [])
    if not openings or len({o['id'] for o in openings}) != len(openings):
        raise ValueError('Opening suite is empty or contains duplicate IDs')
    with Referee([str(referee_path.resolve())]) as referee:
        for opening in openings:
            if not re.fullmatch(r'[a-z0-9_]+', opening['id']) or not isinstance(opening['group'], str):
                raise ValueError('Invalid opening ID or group')
            if not isinstance(opening['moves'], list) or any(
                    not isinstance(move, str) or not re.fullmatch(r'(?:[1-9][a-i][1-9][a-i]\+?|[PLNSGBR]\*[1-9][a-i])', move)
                    for move in opening['moves']):
                raise ValueError('Invalid opening move list')
            state = referee.state(position_command(opening['moves']))
            if state['outcome'] != 'none':
                raise ValueError(f'Terminal opening: {opening["id"]}')
    return suite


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
                    runner_sha256=digest_file(Path(__file__)),
                    dependency_sha256={name: digest_file(Path(__file__).with_name(name))
                                       for name in ('build_book.py', 'match_book.py', 'validate_matches.py')},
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
    all_games, statuses = [], {}
    # Completed pairs are the scheduling, stopping, and bootstrap units. Batches
    # have a fixed order, including after resume, so optional stopping is not
    # biased toward whichever color/game happened to finish first.
    from validate_matches import verify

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
                verify(args, game, opening, manifest)
            else:
                game = play(args, opening, config, side)
                write_json(path, game)
                print(f'{gid} candidate={game["candidate_score"]} {game["terminal_reason"]}', flush=True)
            games.append(game)
        return games

    for config in configs:
        games = []
        for start in range(0, len(suite['openings']), args.workers):
            batch = [(o, config) for o in suite['openings'][start:start + args.workers]]
            completed = {job[0]['id']: result for job, result in parallel_jobs(batch, play_pair, args.workers)}
            for opening, _ in batch:
                games.extend(completed[opening['id']])
            if args.sprt:
                statuses[config['id']] = sprt_status(games, args)
                write_json(args.output / 'sprt.json', statuses)
                if statuses[config['id']]['status'] != 'running':
                    break
        if args.sprt and statuses[config['id']]['status'] == 'running':
            statuses[config['id']]['status'] = 'inconclusive'
        all_games.extend(games)
    for name in ('engine', 'baseline', 'referee', 'openings'):
        if digest_file(getattr(args, name)) != hashes[name + '_sha256']:
            raise RuntimeError(f'{name} changed during matches')
    for path, digest in files.items():
        if digest_file(Path(path)) != digest:
            raise RuntimeError(f'Evaluation/options file changed during matches: {path}')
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

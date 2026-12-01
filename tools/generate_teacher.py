#!/usr/bin/env python3
"""Generate black-perspective NNUE targets from any configured USI engine.

Use --engine to choose an external teacher; the local engine also works for
pipeline checks. --positions accepts JSONL {sfen, source_game}; otherwise play
games with random opening moves and record teacher searches. An external
engine's model location can be supplied with repeated --option Name=Value.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
from collections import Counter

from build_book import LineProcess, positive, digest_file
from match_book import Referee, position_command


def sampling_offset(seed, game, interval):
    """Cover every phase in each block of games, independently of move RNG.

    A seeded rotation of the phases makes even intervals sample both sides
    across games. Acceptance filters and early endings can still skew counts.
    """
    if interval < 1 or game < 0:
        raise ValueError('Invalid sampling interval or game index')
    block, index = divmod(game, interval)
    digest = hashlib.sha256(f'shidare-sampling-v1\0{seed}\0{block}'.encode()).digest()
    return (int.from_bytes(digest[:8], 'little') + index) % interval


def multipv_candidates(lines, count):
    """Use one complete exact-score iteration, never mix search depths."""
    depths = {}
    for line in lines:
        fields = line.split()
        if (not fields or fields[0] != 'info' or 'pv' not in fields or 'depth' not in fields
                or 'score' not in fields or 'lowerbound' in fields or 'upperbound' in fields):
            continue
        index = fields.index('score')
        if index + 2 >= len(fields) or fields[index + 1] != 'cp':
            continue
        depth = int(fields[fields.index('depth') + 1])
        slot = int(fields[fields.index('multipv') + 1]) if 'multipv' in fields else 1
        pv = fields.index('pv') + 1
        if pv < len(fields):
            depths.setdefault(depth, {})[slot] = (fields[pv], int(fields[index + 2]))
    complete = [depth for depth, moves in depths.items() if all(i in moves for i in range(1, count + 1))]
    return [depths[max(complete)][i] for i in range(1, count + 1)] if complete else []


def capture_or_promotion(sfen, move):
    if move.endswith('+'):
        return True
    if '*' in move:
        return False
    rank, column = ord(move[3]) - ord('a'), 9 - int(move[2])
    index = 0
    for char in sfen.split()[0].split('/')[rank]:
        if char == '+':
            continue
        if char.isdigit():
            index += int(char)
        else:
            if index == column:
                return True
            index += 1
    return False


class Teacher(LineProcess):
    def __init__(self, executable, options):
        super().__init__([str(executable.resolve())])
        try:
            self.send('usi')
            lines = self.until('usiok')
            self.identity = [line for line in lines if line.startswith('id ')]
            advertised = {line.split('option name ', 1)[1].split(' type ', 1)[0]
                          for line in lines if line.startswith('option name ') and ' type ' in line}
            settings = {'Threads': '1', 'Hash': '32', 'USI_Hash': '32', 'MultiPV': '1',
                        'USI_OwnBook': 'false', 'OwnBook': 'false', 'USI_LimitStrength': 'false',
                        'USI_Ponder': 'false', 'ResignValue': '99999', 'BookFile': 'no_book',
                        'PvInterval': '0', 'MaxMovesToDraw': '0', 'EnteringKingRule': 'CSARule24'}
            for setting in options:
                if '=' not in setting:
                    raise ValueError('--option must be Name=Value')
                name, value = setting.split('=', 1)
                if name not in advertised:
                    raise ValueError(f'Teacher does not advertise option {name}')
                settings[name] = value
            for name, value in settings.items():
                if name in advertised:
                    if '\n' in name or '\n' in value or '\r' in name or '\r' in value:
                        raise ValueError('Newline in USI option')
                    self.send(f'setoption name {name} value {value}')
            self.send('isready')
            ready = self.until('readyok', timeout=120)
            if any(re.search(r'\b(error|failed|failure|invalid)\b', line, re.I) for line in ready):
                raise RuntimeError(f'Teacher initialization failed: {ready}')
        except BaseException:
            self.close()
            raise

    def analyze(self, command, go, timeout):
        self.send(command)
        self.send(go)
        lines = self.until('bestmove ', timeout=timeout)
        self.last_lines = lines
        if any('book hit' in line.lower() for line in lines):
            raise RuntimeError('Teacher used an opening book')
        chosen = None
        for line in lines:
            fields = line.split()
            if not fields or fields[0] != 'info' or 'score' not in fields:
                continue
            if 'lowerbound' in fields or 'upperbound' in fields:
                continue
            if 'multipv' in fields and fields[fields.index('multipv') + 1] != '1':
                continue
            index = fields.index('score')
            if index + 2 >= len(fields) or fields[index + 1] not in ('cp', 'mate'):
                continue
            depth = int(fields[fields.index('depth') + 1]) if 'depth' in fields else 0
            record = dict(depth=depth, score_type=fields[index + 1])
            if fields[index + 1] == 'cp':
                record['score_cp'] = int(fields[index + 2])
            if chosen is None or depth >= chosen['depth']:
                chosen = record
        return lines[-1].split()[1], chosen if chosen and chosen['score_type'] == 'cp' else None


def generate(args):
    if args.output.exists() and not args.force:
        raise ValueError('Output exists; choose a new path or use --force')
    if (not math.isfinite(args.score_scale) or args.score_scale <= 0 or args.random_plies < 0
            or not 0 <= args.exploration_rate <= 1 or not 0 <= args.random_move_rate <= 1 or args.exploration_margin < 0
            or args.max_score <= 0 or args.max_score >= 29000):
        raise ValueError('Invalid score scale or random opening length')
    if any(option.split('=', 1)[0] == 'MultiPV' for option in args.option):
        raise ValueError('Use --multipv instead of --option MultiPV')
    if args.exploration_rate and args.multipv < 2:
        raise ValueError('Exploration requires --multipv >= 2')
    rng, rows = random.Random(args.seed), []
    statistics = Counter()
    sample_offsets = []
    options = args.option + [f'MultiPV={args.multipv}']
    go = f'go depth {args.depth}' if args.depth else f'go nodes {args.nodes}'
    sources = {'engine': args.engine, 'referee': args.referee}
    if args.positions:
        sources['positions'] = args.positions
    configured = dict(option.split('=', 1) for option in args.option if '=' in option)
    directory = Path(configured.get('EvalDir', '.'))
    if 'EvalDir' in configured and directory.is_dir():
        for path in sorted(directory.iterdir()):
            if path.is_file() and (path.suffix in ('.bin', '.nnue') or path.name == 'eval'):
                sources['teacher_model:' + str(path.resolve())] = path
    if configured.get('EvalFile'):
        path = Path(configured['EvalFile'])
        if not path.is_absolute():
            path = directory / path
        if path.is_file():
            sources['teacher_model:' + str(path.resolve())] = path
    frozen = {name: digest_file(path) for name, path in sources.items()}
    def record(state, score, game, move):
        statistics['sampled'] += 1
        side = state['side']
        statistics[f'sampled_{side}'] += 1
        def reject(reason):
            statistics[reason] += 1
            statistics[f'{reason}_{side}'] += 1
        if not score:
            reject('missing_exact_cp')
            return
        if score['depth'] < args.min_depth:
            reject('below_min_depth')
            return
        cp = score['score_cp'] * args.score_scale
        if abs(cp) > args.max_score:
            reject('outside_score_range')
            return
        if args.skip_capture_targets and capture_or_promotion(state['sfen'], move):
            reject('capture_or_promotion')
            return
        rows.append(dict(sfen=state['sfen'], source_game=game,
                         score_cp=cp * (1 if state['side'] == 'b' else -1),
                         teacher_depth=score['depth'], perspective='black'))
        statistics['accepted'] += 1
        statistics[f'accepted_{side}'] += 1
        statistics[f'abs_cp_{int(abs(cp) // 500) * 500}_{int(abs(cp) // 500) * 500 + 499}'] += 1
        statistics[f'depth_{score["depth"]}'] += 1

    with Teacher(args.engine, options) as teacher, Referee([str(args.referee.resolve())]) as referee:
        if args.positions:
            for line in args.positions.read_text().splitlines():
                if not line.strip():
                    continue
                source = json.loads(line)
                if not source.get('source_game'):
                    raise ValueError('Every source position needs source_game')
                command = 'position sfen ' + source['sfen']
                state = referee.state(command)
                if state['outcome'] != 'none':
                    continue
                teacher.send('usinewgame')
                move, score = teacher.analyze(command, go, args.timeout)
                if move in state['legal']:
                    record(state, score, str(source['source_game']), move)
        else:
            for game in range(args.games):
                offset = sampling_offset(args.seed, game, args.sample_every)
                sample_offsets.append(offset)
                statistics[f'sample_offset_{offset}_games'] += 1
                history = []
                state = referee.state(position_command(history))
                teacher.send('usinewgame')
                for ply in range(args.plies):
                    if state['outcome'] != 'none':
                        break
                    if ply < args.random_plies:
                        move = rng.choice(sorted(state['legal']))
                    else:
                        move, score = teacher.analyze(position_command(history), go, args.timeout)
                        if move in ('resign', 'win'):
                            break
                        if move not in state['legal']:
                            raise RuntimeError(f'Teacher returned illegal move {move}')
                        if (ply - args.random_plies) % args.sample_every == offset:
                            record(state, score, f'seed{args.seed}-game{game:06d}', move)
                        if args.random_move_rate and rng.random() < args.random_move_rate:
                            move = rng.choice(sorted(state['legal']))
                            statistics['random_midgame_moves'] += 1
                        elif score and args.exploration_rate and rng.random() < args.exploration_rate:
                            candidates = multipv_candidates(teacher.last_lines, min(args.multipv, len(state['legal'])))
                            choices = [m for m, cp in candidates if cp >= candidates[0][1] - args.exploration_margin
                                       and m in state['legal']]
                            if choices:
                                selected = rng.choice(choices)
                                statistics['exploratory_moves'] += selected != move
                                move = selected
                    history.append(move)
                    state = referee.state('move ' + move)
                print(f'game={game + 1} positions={len(rows)}', flush=True)
        identity = teacher.identity
    if not rows:
        raise ValueError('No nonterminal centipawn targets generated')
    for name, path in sources.items():
        if digest_file(path) != frozen[name]:
            raise RuntimeError(f'{name} changed while generating targets')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + '.tmp')
    temporary.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    temporary.replace(args.output)
    manifest = dict(schema_version=1, perspective='black', seed=args.seed, positions=len(rows),
                    teacher=identity, engine_sha256=frozen['engine'], frozen_sources_sha256=frozen,
                    options=options, search=go, score_scale=args.score_scale,
                    sampling=dict(multipv=args.multipv, exploration_rate=args.exploration_rate,
                                  random_move_rate=args.random_move_rate,
                                  sample_every=args.sample_every, random_plies=args.random_plies,
                                  phase_policy='input_positions' if args.positions else 'seeded_phase_cycle_v1',
                                  game_offsets=sample_offsets,
                                  exploration_margin=args.exploration_margin, min_depth=args.min_depth,
                                  max_score=args.max_score, skip_capture_targets=args.skip_capture_targets),
                    statistics=dict(statistics),
                    referee_sha256=frozen['referee'],
                    data_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                    limitations=['Scores inherit the teacher and its search budget',
                                 'Self-generated samples do not establish a strength gain'])
    args.output.with_suffix(args.output.suffix + '.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=Path('build/shidare'))
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--positions', type=Path)
    parser.add_argument('--option', action='append', default=[])
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--nodes', type=positive, default=10000)
    budget.add_argument('--depth', type=positive)
    parser.add_argument('--games', type=positive, default=20)
    parser.add_argument('--plies', type=positive, default=120)
    parser.add_argument('--random-plies', type=int, default=8)
    parser.add_argument('--sample-every', type=positive, default=2,
                        help='Sampling interval; seeded per-game phases cover both sides for even intervals')
    parser.add_argument('--multipv', type=positive, default=1)
    parser.add_argument('--exploration-rate', type=float, default=0,
                        help='Probability of choosing a near-best MultiPV move after the random opening')
    parser.add_argument('--exploration-margin', type=int, default=100, help='Teacher CP margin for exploration')
    parser.add_argument('--random-move-rate', type=float, default=0,
                        help='Probability of a uniformly random legal move after the random opening')
    parser.add_argument('--min-depth', type=positive, default=1)
    parser.add_argument('--max-score', type=positive, default=28999, help='Maximum absolute scaled CP label')
    parser.add_argument('--skip-capture-targets', action='store_true',
                        help='Skip labels whose best move captures or promotes; still play those moves')
    parser.add_argument('--timeout', type=positive, default=120)
    parser.add_argument('--score-scale', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--force', action='store_true')
    return parser


if __name__ == '__main__':
    generate(argument_parser().parse_args())

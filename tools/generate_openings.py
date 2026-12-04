#!/usr/bin/env python3
"""Sample balanced opening variations from an external teacher's MultiPV.

Use a seed and output reserved before tuning. The resulting suite is sampled
from this teacher, not a universal or independently calibrated rating set.
"""
import argparse
import json
from pathlib import Path
import random

from shidare_tools.files import changed_sources, code_fingerprint, digest_files, option_files
from shidare_tools.cli import positive
from shidare_tools.usi import multipv_candidates as candidates, position_command
from shidare_tools.engines import Referee, Teacher
from shidare_tools.match import check_openings
from shidare_tools.teacher_data import position_key


def generate(args):
    if args.output.exists() or not 0 <= args.min_plies <= args.max_plies or args.margin < 0 or args.max_score < 0:
        raise ValueError('Invalid opening settings or output already exists')
    if any(option.split('=', 1)[0] == 'MultiPV' for option in args.option):
        raise ValueError('Use --multipv instead of --option MultiPV')
    options = args.option + [f'MultiPV={args.multipv}']
    files = option_files(dict(option.split('=', 1) for option in options))
    inputs = [args.engine, args.referee, *args.exclude_openings]
    if args.prefixes:
        inputs.append(args.prefixes)
    sources = digest_files(inputs) | code_fingerprint(__file__) | files
    rng, openings, seen = random.Random(args.seed), [], set()
    sfens = []
    with Teacher(args.engine, options) as teacher, Referee([str(args.referee.resolve())]) as referee:
        prefixes = [[]]
        if args.prefixes:
            entries = json.loads(args.prefixes.read_text(encoding='utf-8'))['openings']
            check_openings(entries, referee)
            prefixes = [entry['moves'] for entry in entries]
        excluded = set()
        for path in args.exclude_openings:
            reserved = json.loads(path.read_text(encoding='utf-8'))['openings']
            check_openings(reserved)
            for opening in reserved:
                sfen = referee.state(position_command(opening['moves']))['sfen']
                excluded.add(position_key(sfen, mirror=True))
        for attempt in range(args.count * 30):
            prefix = prefixes[len(openings) % len(prefixes)]
            history = prefix.copy()
            state = referee.state(position_command(history))
            teacher.send('usinewgame')
            for _ in range(rng.randint(args.min_plies, args.max_plies)):
                teacher.send(position_command(history)); teacher.send(f'go nodes {args.nodes}')
                moves = candidates(teacher.until('bestmove ', timeout=120), min(args.multipv, len(state['legal'])))
                if not moves:
                    break
                best = moves[0][1]
                choices = [move for move, score in moves if score >= best - args.margin and move in state['legal']]
                if not choices:
                    break
                move = rng.choice(choices)
                history.append(move)
                state = referee.state('move ' + move)
                if state['outcome'] != 'none':
                    break
            if len(history) < len(prefix) + args.min_plies or state['outcome'] != 'none':
                continue
            _, score = teacher.analyze(position_command(history), f'go nodes {args.nodes}', 120)
            key = ' '.join(state['sfen'].split()[:3])
            if not score or abs(score['score_cp']) > args.max_score or key in seen:
                continue
            if excluded and position_key(state['sfen'], mirror=True) in excluded:
                continue
            seen.add(key)
            openings.append(dict(id=f'opening_{len(openings):06d}', group=args.group, moves=history))
            if args.format == 'sfen':
                sfens.append(state['sfen'])
            print(f'openings={len(openings)} attempts={attempt + 1}', flush=True)
            if len(openings) == args.count:
                break
    if len(openings) != args.count:
        raise RuntimeError('Not enough distinct balanced openings; increase nodes or adjust sampling settings')
    if changed_sources(sources):
        raise RuntimeError('Opening generator or teacher inputs changed')
    suite = dict(schema_version=1, openings=openings, provenance=dict(
        seed=args.seed, nodes=args.nodes, multipv=args.multipv, margin_cp=args.margin,
        max_score_cp=args.max_score, min_plies=args.min_plies, max_plies=args.max_plies,
        teacher=teacher.identity, options=options, sources=sources,
        limitation='Teacher-sampled variations can share opening families; reserve before tuning'))
    if args.prefixes:
        suite['provenance']['prefixes'] = str(args.prefixes)
    if args.exclude_openings:
        suite['provenance']['excluded_opening_suites'] = list(map(str, args.exclude_openings))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + '.tmp')
    if args.format == 'sfen':
        provenance = json.dumps(suite['provenance'], ensure_ascii=True)
        temp.write_text('# ' + provenance + '\n' + '\n'.join(sfens) + '\n')
    else:
        temp.write_text(json.dumps(suite, indent=2) + '\n')
    temp.replace(args.output)
    return suite


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--option', action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--format', choices=('json', 'sfen'), default='json',
                        help='Match suite (json) or datagen --opening-sfens input (sfen)')
    parser.add_argument('--prefixes', type=Path,
                        help='Start equally often from each move list in this JSON suite; min/max-plies are additional')
    parser.add_argument('--exclude-openings', nargs='+', type=Path, default=[],
                        help='Reserve the final positions of these JSON opening suites, including mirror images')
    parser.add_argument('--count', type=positive, default=100)
    parser.add_argument('--nodes', type=positive, default=10000)
    parser.add_argument('--multipv', type=positive, default=4)
    parser.add_argument('--margin', type=int, default=100)
    parser.add_argument('--max-score', type=int, default=150)
    parser.add_argument('--min-plies', type=positive, default=12)
    parser.add_argument('--max-plies', type=positive, default=24)
    parser.add_argument('--seed', type=int, default=91000)
    parser.add_argument('--group', default='holdout')
    generate(parser.parse_args())

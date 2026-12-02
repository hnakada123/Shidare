#!/usr/bin/env python3
"""Sample balanced opening variations from an external teacher's MultiPV.

Use a seed and output reserved before tuning. The resulting suite is sampled
from this teacher, not a universal or independently calibrated rating set.
"""
import argparse
import json
from pathlib import Path
import random

from shidare_tools.files import digest_file, option_files
from shidare_tools.cli import positive
from shidare_tools.usi import multipv_candidates as candidates, position_command
from shidare_tools.engines import Referee, Teacher


def generate(args):
    if args.output.exists() or not 0 <= args.min_plies <= args.max_plies or args.margin < 0 or args.max_score < 0:
        raise ValueError('Invalid opening settings or output already exists')
    if any(option.split('=', 1)[0] == 'MultiPV' for option in args.option):
        raise ValueError('Use --multipv instead of --option MultiPV')
    options = args.option + [f'MultiPV={args.multipv}']
    files = option_files(dict(option.split('=', 1) for option in options))
    sources = {str(p.resolve()): digest_file(p) for p in (args.engine, args.referee, Path(__file__))}
    sources.update(files)
    rng, openings, seen = random.Random(args.seed), [], set()
    with Teacher(args.engine, options) as teacher, Referee([str(args.referee.resolve())]) as referee:
        for attempt in range(args.count * 30):
            history = []
            state = referee.state('position startpos')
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
            if len(history) < args.min_plies or state['outcome'] != 'none':
                continue
            _, score = teacher.analyze(position_command(history), f'go nodes {args.nodes}', 120)
            key = ' '.join(state['sfen'].split()[:3])
            if not score or abs(score['score_cp']) > args.max_score or key in seen:
                continue
            seen.add(key)
            openings.append(dict(id=f'opening_{len(openings):06d}', group=args.group, moves=history))
            print(f'openings={len(openings)} attempts={attempt + 1}', flush=True)
            if len(openings) == args.count:
                break
    if len(openings) != args.count:
        raise RuntimeError('Not enough distinct balanced openings; increase nodes or adjust sampling settings')
    if any(digest_file(Path(path)) != digest for path, digest in sources.items()):
        raise RuntimeError('Opening generator or teacher inputs changed')
    suite = dict(schema_version=1, openings=openings, provenance=dict(
        seed=args.seed, nodes=args.nodes, multipv=args.multipv, margin_cp=args.margin,
        max_score_cp=args.max_score, min_plies=args.min_plies, max_plies=args.max_plies,
        teacher=teacher.identity, options=options, sources=sources,
        limitation='Teacher-sampled variations can share opening families; reserve before tuning'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + '.tmp')
    temp.write_text(json.dumps(suite, indent=2) + '\n')
    temp.replace(args.output)
    return suite


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--option', action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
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

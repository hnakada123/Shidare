#!/usr/bin/env python3
"""Compare Shidare's legal moves with a YaneuraOu-compatible moves command.

Input is teacher JSONL (sfen). This checks move generation, not repetition,
entering-king adjudication, playing strength or an entire independent referee.
"""
import argparse
import json
from pathlib import Path
import re

from build_book import digest_file, positive
from generate_teacher import Teacher
from match_book import Referee
from match_search import option_files

MOVE = re.compile(r'(?:[1-9][a-i][1-9][a-i]\+?|[PLNSGBR]\*[1-9][a-i])')


def reference_moves(engine, sfen):
    engine.send('position sfen ' + sfen)
    # Repeated isready can reload the network; usi is a cheap ordered barrier.
    engine.send('moves'); engine.send('usi')
    result = set()
    for line in engine.until('usiok', timeout=30)[:-1]:
        if line.startswith(('info string ', 'id ', 'option ')):
            continue
        tokens = line.split()
        if any(not MOVE.fullmatch(token) for token in tokens):
            raise ValueError(f'Reference does not provide the moves protocol: {line}')
        result.update(tokens)
    return result


def run(args):
    if args.output.exists():
        raise ValueError('Audit output already exists')
    options = args.option + ['GenerateAllLegalMoves=true']
    sources = {str(p.resolve()): digest_file(p) for p in (*args.data, args.engine, args.referee, Path(__file__))}
    sources.update(option_files(dict(option.split('=', 1) for option in options)))
    checked, mismatches = 0, []
    with Teacher(args.engine, options) as engine, Referee([str(args.referee.resolve())]) as referee:
        initial = referee.state('position startpos')
        if set(initial['legal']) != reference_moves(engine, initial['sfen']):
            raise ValueError('Reference start-position legal moves disagree or moves command is unsupported')
        for path in args.data:
            with path.open() as file:
                for number, line in enumerate(file, 1):
                    if not line.strip():
                        continue
                    sfen = json.loads(line)['sfen']
                    if '\n' in sfen or '\r' in sfen:
                        raise ValueError('SFEN must be a single line')
                    # Normalize/validate before passing the position to another process.
                    state = referee.state('position sfen ' + sfen)
                    actual, reference = set(state['legal']), reference_moves(engine, state['sfen'])
                    checked += 1
                    if actual != reference:
                        mismatches.append(dict(source=str(path), line=number, sfen=state['sfen'],
                                               only_shidare=sorted(actual - reference),
                                               only_reference=sorted(reference - actual)))
                    if len(mismatches) >= 20 or (args.limit and checked >= args.limit):
                        break
            if len(mismatches) >= 20 or (args.limit and checked >= args.limit):
                break
    if not checked:
        raise ValueError('No positions to audit')
    if any(digest_file(Path(path)) != digest for path, digest in sources.items()):
        raise RuntimeError('Audit inputs changed')
    result = dict(success=not mismatches, positions=checked, mismatches=mismatches,
                  reference=engine.identity, sources=sources, options=options,
                  limitation='Legal move generation only; terminal rules and strength are not verified')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(success=result['success'], positions=checked, mismatches=len(mismatches))))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--option', action='append', default=[])
    parser.add_argument('--data', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=positive)
    raise SystemExit(0 if run(parser.parse_args())['success'] else 1)

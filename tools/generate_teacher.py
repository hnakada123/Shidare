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

from build_book import LineProcess, positive, digest_file
from match_book import Referee, position_command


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
                        'USI_Ponder': 'false', 'ResignValue': '99999'}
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
            self.until('readyok', timeout=120)
        except BaseException:
            self.close()
            raise

    def analyze(self, command, go, timeout):
        self.send(command)
        self.send(go)
        lines = self.until('bestmove ', timeout=timeout)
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
    if not math.isfinite(args.score_scale) or args.score_scale <= 0 or args.random_plies < 0:
        raise ValueError('Invalid score scale or random opening length')
    rng, rows = random.Random(args.seed), []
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
    with Teacher(args.engine, args.option) as teacher, Referee([str(args.referee.resolve())]) as referee:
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
                _, score = teacher.analyze(command, go, args.timeout)
                if score and abs(score['score_cp']) < 29000:
                    rows.append(dict(sfen=state['sfen'], source_game=str(source['source_game']),
                                     score_cp=score['score_cp'] * args.score_scale * (1 if state['side'] == 'b' else -1),
                                     teacher_depth=score['depth']))
        else:
            for game in range(args.games):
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
                        if (ply - args.random_plies) % args.sample_every == 0 and score and abs(score['score_cp']) < 29000:
                            rows.append(dict(sfen=state['sfen'], source_game=f'seed{args.seed}-game{game:06d}',
                                             score_cp=score['score_cp'] * args.score_scale * (1 if state['side'] == 'b' else -1),
                                             teacher_depth=score['depth']))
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
                    options=args.option, search=go, score_scale=args.score_scale,
                    referee_sha256=frozen['referee'],
                    data_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                    limitations=['Scores inherit the teacher and its search budget',
                                 'Self-generated samples do not establish a strength gain'])
    args.output.with_suffix(args.output.suffix + '.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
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
    parser.add_argument('--sample-every', type=positive, default=2)
    parser.add_argument('--timeout', type=positive, default=120)
    parser.add_argument('--score-scale', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--force', action='store_true')
    generate(parser.parse_args())

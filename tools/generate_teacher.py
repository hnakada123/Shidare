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
from collections import Counter

from shidare_tools.files import code_fingerprint, digest_file, option_files
from shidare_tools.cli import positive
from shidare_tools.usi import multipv_candidates, position_command
from shidare_tools.engines import Referee, Teacher
from shidare_tools.teacher_data import parse_sfen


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


def generate(*, engine, referee, output, positions=None, option=(), nodes=10000, depth=None, games=20, plies=120,
             random_plies=8, sample_every=2, multipv=1, exploration_rate=0, exploration_margin=100,
             random_move_rate=0, min_depth=1, max_score=28999, skip_capture_targets=False, timeout=120,
             score_scale=1.0, seed=2026, force=False):
    """教師局面を生成して output（JSONL）と output.json（報告）を書く。既定値は CLI と同じ。"""
    engine, referee, output = Path(engine), Path(referee), Path(output)
    if output.exists() and not force:
        raise ValueError('Output exists; choose a new path or use --force')
    if (not math.isfinite(score_scale) or score_scale <= 0 or random_plies < 0
            or not 0 <= exploration_rate <= 1 or not 0 <= random_move_rate <= 1 or exploration_margin < 0
            or max_score <= 0 or max_score >= 29000):
        raise ValueError('Invalid score scale or random opening length')
    if any(setting.split('=', 1)[0] == 'MultiPV' for setting in option):
        raise ValueError('Use --multipv instead of --option MultiPV')
    if exploration_rate and multipv < 2:
        raise ValueError('Exploration requires --multipv >= 2')
    rng, rows = random.Random(seed), []
    statistics = Counter()
    sample_offsets = []
    options = list(option) + [f'MultiPV={multipv}']
    go = f'go depth {depth}' if depth else f'go nodes {nodes}'
    sources = {'engine': engine, 'referee': referee}
    if positions:
        sources['positions'] = Path(positions)
    configured = dict(setting.split('=', 1) for setting in option if '=' in setting)
    sources.update(('teacher_model:' + path, Path(path)) for path in option_files(configured))
    sources.update(('code:' + path, Path(path)) for path in code_fingerprint(__file__))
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
        if score['depth'] < min_depth:
            reject('below_min_depth')
            return
        cp = score['score_cp'] * score_scale
        if abs(cp) > max_score:
            reject('outside_score_range')
            return
        if skip_capture_targets and capture_or_promotion(state['sfen'], move):
            reject('capture_or_promotion')
            return
        rows.append(dict(sfen=state['sfen'], source_game=game,
                         score_cp=cp * (1 if state['side'] == 'b' else -1),
                         teacher_depth=score['depth'], perspective='black'))
        statistics['accepted'] += 1
        statistics[f'accepted_{side}'] += 1
        statistics[f'abs_cp_{int(abs(cp) // 500) * 500}_{int(abs(cp) // 500) * 500 + 499}'] += 1
        statistics[f'depth_{score["depth"]}'] += 1

    with Teacher(engine, options) as teacher, Referee([str(referee.resolve())]) as judge:
        if positions:
            for number, line in enumerate(Path(positions).read_text().splitlines(), 1):
                if not line.strip():
                    continue
                source = json.loads(line)
                if not source.get('source_game'):
                    raise ValueError('Every source position needs source_game')
                # 入力の SFEN は 1 行の正しい SFEN に限る。改行入りの値で審判・教師へ別の USI コマンドを
                # 差し込ませない（送信側の LineProcess.send でも改行を拒否する）。
                sfen = source.get('sfen')
                try:
                    if not isinstance(sfen, str):
                        raise ValueError('sfen must be a string')
                    parse_sfen(sfen)
                except ValueError as error:
                    raise ValueError(f'Invalid sfen on line {number} of {positions}: {error}') from None
                command = 'position sfen ' + ' '.join(sfen.split())
                state = judge.state(command)
                if state['outcome'] != 'none':
                    continue
                teacher.send('usinewgame')
                move, score = teacher.analyze(command, go, timeout)
                if move in state['legal']:
                    record(state, score, str(source['source_game']), move)
        else:
            for game in range(games):
                offset = sampling_offset(seed, game, sample_every)
                sample_offsets.append(offset)
                statistics[f'sample_offset_{offset}_games'] += 1
                history = []
                state = judge.state(position_command(history))
                teacher.send('usinewgame')
                for ply in range(plies):
                    if state['outcome'] != 'none':
                        break
                    if ply < random_plies:
                        move = rng.choice(sorted(state['legal']))
                    else:
                        move, score = teacher.analyze(position_command(history), go, timeout)
                        if move in ('resign', 'win'):
                            break
                        if move not in state['legal']:
                            raise RuntimeError(f'Teacher returned illegal move {move}')
                        if (ply - random_plies) % sample_every == offset:
                            record(state, score, f'seed{seed}-game{game:06d}', move)
                        if random_move_rate and rng.random() < random_move_rate:
                            move = rng.choice(sorted(state['legal']))
                            statistics['random_midgame_moves'] += 1
                        elif score and exploration_rate and rng.random() < exploration_rate:
                            candidates = multipv_candidates(teacher.last_lines, min(multipv, len(state['legal'])))
                            choices = [m for m, cp in candidates if cp >= candidates[0][1] - exploration_margin
                                       and m in state['legal']]
                            if choices:
                                selected = rng.choice(choices)
                                statistics['exploratory_moves'] += selected != move
                                move = selected
                    history.append(move)
                    state = judge.state('move ' + move)
                print(f'game={game + 1} positions={len(rows)}', flush=True)
        identity = teacher.identity
    if not rows:
        raise ValueError('No nonterminal centipawn targets generated')
    for name, path in sources.items():
        if digest_file(path) != frozen[name]:
            raise RuntimeError(f'{name} changed while generating targets')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp')
    temporary.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    temporary.replace(output)
    manifest = dict(schema_version=1, perspective='black', seed=seed, positions=len(rows),
                    teacher=identity, engine_sha256=frozen['engine'], frozen_sources_sha256=frozen,
                    options=options, search=go, score_scale=score_scale,
                    sampling=dict(multipv=multipv, exploration_rate=exploration_rate,
                                  random_move_rate=random_move_rate,
                                  sample_every=sample_every, random_plies=random_plies,
                                  phase_policy='input_positions' if positions else 'seeded_phase_cycle_v1',
                                  game_offsets=sample_offsets,
                                  exploration_margin=exploration_margin, min_depth=min_depth,
                                  max_score=max_score, skip_capture_targets=skip_capture_targets),
                    statistics=dict(statistics),
                    referee_sha256=frozen['referee'],
                    data_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    limitations=['Scores inherit the teacher and its search budget',
                                 'Self-generated samples do not establish a strength gain'])
    output.with_suffix(output.suffix + '.json').write_text(json.dumps(manifest, indent=2) + '\n')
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
    generate(**vars(argument_parser().parse_args()))

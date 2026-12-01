#!/usr/bin/env python3
"""Compare evaluation/pruning variants on frozen, teacher-labeled loss positions.

Every Shidare search starts in a fresh process. Teacher re-evaluation applies
each root move and compares the child positions at a common completed depth;
regret is a finite-search estimate, not a proof of an objectively best move.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics

from build_book import digest_file, positive
from generate_teacher import Teacher
from match_book import Referee, frozen_manifest
from match_search import option_files
from analyze_losses import teacher_move_comparison


VARIANTS = {
    'nnue': {},
    'no_rfp': {'UseReverseFutility': 'false'},
    'no_null': {'UseNullMove': 'false'},
    'no_qpruning': {'UseQsearchPruning': 'false'},
    'no_pruning': {'UseReverseFutility': 'false', 'UseNullMove': 'false', 'UseQsearchPruning': 'false'},
    'hce': {},
}


def exact_score(lines):
    selected = None
    for line in lines:
        fields = line.split()
        if (not fields or fields[0] != 'info' or 'score' not in fields or
                'upperbound' in fields or 'lowerbound' in fields):
            continue
        if 'multipv' in fields and fields[fields.index('multipv') + 1] != '1':
            continue
        i = fields.index('score')
        if i + 2 >= len(fields) or fields[i + 1] not in ('cp', 'mate'):
            continue
        depth = int(fields[fields.index('depth') + 1]) if 'depth' in fields else 0
        record = dict(kind=fields[i + 1], value=fields[i + 2], depth=depth)
        if record['kind'] == 'cp':
            record['value'] = int(record['value'])
        if selected is None or depth >= selected['depth']:
            selected = record
    return selected


def score_gap(best, chosen):
    if best and chosen and best['kind'] == chosen['kind'] == 'cp':
        return best['value'] - chosen['value']
    return None  # Mate scores are not CP labels.


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def run(args):
    suite = json.loads(args.positions.read_text())
    positions = suite['positions']
    if not positions or len({row['id'] for row in positions}) != len(positions):
        raise ValueError('Expected nonempty positions with unique ids')
    variants = args.variants
    if len(set(variants)) != len(variants):
        raise ValueError('Duplicate variants')
    sources = {str(p.resolve()): digest_file(p) for p in (
        args.positions, args.engine, args.eval_file, args.teacher, args.referee, Path(__file__),
        Path(__file__).with_name('generate_teacher.py'), Path(__file__).with_name('match_book.py'),
        Path(__file__).with_name('build_book.py'), Path(__file__).with_name('match_search.py'))}
    sources[str(Path(__file__).with_name('analyze_losses.py').resolve())] = digest_file(Path(__file__).with_name('analyze_losses.py'))
    sources.update(option_files(dict(option.split('=', 1) for option in args.teacher_option)))
    manifest = dict(schema_version=1, sources=sources, nodes=args.nodes, teacher_nodes=args.teacher_nodes,
                    variants={name: VARIANTS[name] for name in variants}, teacher_options=args.teacher_option,
                    comparison_method='fixed-depth-child-search', maximum_child_depth=10,
                    evaluation_file=str(args.eval_file.resolve()), cold_start_per_search=True)
    args.output.mkdir(parents=True, exist_ok=True)
    frozen_manifest(args.output / 'manifest.json', manifest)
    (args.output / 'cases').mkdir(exist_ok=True)

    def case(item):
        index, row = item
        destination = args.output / 'cases' / f'{index:06d}.json'
        checksum = destination.with_suffix('.sha256')
        if destination.exists() and checksum.exists():
            result = json.loads(destination.read_text())
            if digest_file(destination) != checksum.read_text().strip() or result['source'] != row:
                raise ValueError(f'Cached ablation case mismatch: {destination}')
            return result
        command = row.get('position_command', 'position sfen ' + row['sfen'])
        if '\n' in command or '\r' in command or not command.startswith('position '):
            raise ValueError('Invalid position command')
        with Referee([str(args.referee.resolve())]) as referee, Teacher(args.teacher, args.teacher_option) as teacher:
            state = referee.state(command)
            if state['outcome'] != 'none' or state['sfen'].split() != row['sfen'].split():
                raise ValueError('Regression position/history mismatch or terminal position')
            teacher.send('usinewgame')
            best, _ = teacher.analyze(command, f'go nodes {args.teacher_nodes}', 120)
            best_score = exact_score(teacher.last_lines)
            if best not in state['legal']:
                raise ValueError('Teacher returned a non-move at a regression position')
            values = {best: (best_score, best_score)}
            trials = {}
            for name in variants:
                options = [f'{k}={v}' for k, v in VARIANTS[name].items()]
                if name != 'hce':
                    options.append('EvalFile=' + str(args.eval_file.resolve()))
                with Teacher(args.engine, options) as engine:
                    engine.send(command); engine.send('eval')
                    static = int(engine.until('info string eval ')[-1].split()[3])
                    move, _ = engine.analyze(command, f'go nodes {args.nodes}', 120)
                    search = exact_score(engine.last_lines)
                    if move not in state['legal']:
                        raise ValueError(f'{name} returned an illegal regression move: {move}')
                if move not in values:
                    # Some teachers ignore searchmoves restrictions for drops.
                    # Compare legal child positions at one completed depth.
                    comparison = teacher_move_comparison(teacher, referee, command, (best, move),
                                                         nodes=args.teacher_nodes, depth=10)
                    def convert(m):
                        score = comparison['scores'][m]
                        return dict(kind=score['type'], value=score['value'], depth=comparison['depth'])
                    values[move] = (convert(best), convert(move)) if comparison else (None, None)
                reference_score, chosen_score = values[move]
                gap = score_gap(reference_score, chosen_score)
                trials[name] = dict(move=move, static_score_cp=static, search=search,
                                    teacher_reference_score=reference_score, teacher_move_score=chosen_score, teacher_gap_cp=gap,
                                    matches_teacher_best=move == best)
        result = dict(source=row, teacher_best_move=best, teacher_best_score=best_score, trials=trials)
        atomic_json(destination, result)
        checksum.write_text(digest_file(destination) + '\n')
        print(f'position={index + 1}/{len(positions)}', flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        cases = list(pool.map(case, enumerate(positions)))
    aggregates = {}
    for name in variants:
        trials = [row['trials'][name] for row in cases]
        gaps = [t['teacher_gap_cp'] for t in trials if t['teacher_gap_cp'] is not None]
        aggregates[name] = dict(positions=len(trials), exact_best_moves=sum(t['matches_teacher_best'] for t in trials),
                                cp_comparisons=len(gaps), median_gap_cp=statistics.median(gaps) if gaps else None,
                                mean_gap_cp=statistics.mean(gaps) if gaps else None,
                                mistakes_over_300_cp=sum(g >= 300 for g in gaps))
    if any(digest_file(Path(path)) != value for path, value in sources.items()):
        raise RuntimeError('Ablation inputs changed')
    result = dict(manifest=manifest, complete=True, variants=aggregates,
                  limitation='Finite-budget child-position teacher gaps are approximate; selected loss positions are not an independent strength test.')
    atomic_json(args.output / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--positions', type=Path, required=True)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--eval-file', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--teacher-option', action='append', default=[])
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--nodes', type=positive, default=3000)
    parser.add_argument('--teacher-nodes', type=positive, default=100000)
    parser.add_argument('--variants', nargs='+', choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument('--workers', type=positive, default=4)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())

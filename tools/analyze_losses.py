#!/usr/bin/env python3
"""Replay every candidate move in frozen losses and compare it with an external teacher.

An unrestricted search nominates an alternative. When it differs from the played
move, both child positions are searched at the same completed fixed depth. This
is a budgeted teacher diagnosis, not a proof of optimal play or of a causal bug.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

from build_book import digest_file, positive
from generate_teacher import Teacher
from match_book import Referee, frozen_manifest, position_command, write_json
from match_search import option_files

VERSION = 2


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def exact_scores(lines):
    """Retain exact CP/mate scores keyed by completed depth and PV root move."""
    depths = {}
    for line in lines:
        fields = line.split()
        if (not fields or fields[0] != 'info' or 'score' not in fields or 'depth' not in fields
                or 'pv' not in fields or 'lowerbound' in fields or 'upperbound' in fields):
            continue
        try:
            i, p = fields.index('score'), fields.index('pv') + 1
            kind, token = fields[i + 1:i + 3]
            if kind not in ('cp', 'mate') or p >= len(fields):
                continue
            # USI also permits mate + / -. Preserve the sign without inventing a distance.
            value = int(token) if token not in ('+', '-') else (1 if token == '+' else -1)
            if kind == 'cp' and abs(value) >= 29000:
                continue
            depth = int(fields[fields.index('depth') + 1])
        except (ValueError, IndexError):
            continue
        score = dict(type=kind, value=value, distance_known=token not in ('+', '-'), pv=fields[p:])
        depths.setdefault(depth, {})[fields[p]] = score
    return depths


def completed_comparison(lines, moves):
    scores = exact_scores(lines)
    complete = [depth for depth, values in scores.items() if set(moves) <= values.keys()]
    if not complete:
        return None
    depth = max(complete)
    return dict(depth=depth, scores={m: scores[depth][m] for m in moves})


def cp(score):
    return score['value'] if score and score['type'] == 'cp' else None


def black_cp(score, side):
    value = cp(score)
    return value * (1 if side == 'b' else -1) if value is not None else None


def gap(best, played):
    avoids_mate = (played['type'] == 'mate' and played['value'] < 0
                   and not (best['type'] == 'mate' and best['value'] < 0))
    misses_mate = (best['type'] == 'mate' and best['value'] > 0
                   and not (played['type'] == 'mate' and played['value'] > 0))
    return dict(cp_loss=cp(best) - cp(played) if cp(best) is not None and cp(played) is not None else None,
                avoids_losing_mate=avoids_mate, misses_winning_mate=misses_mate,
                avoids_terminal_loss=played['type'] == 'terminal' and played['value'] < 0
                                     and not (best['type'] in ('terminal', 'mate') and best['value'] < 0))


def significant(record, threshold):
    return (record.get('avoids_losing_mate', False) or record.get('misses_winning_mate', False)
            or record.get('avoids_terminal_loss', False)
            or (record.get('cp_loss') is not None and record['cp_loss'] >= threshold))


def select_error(records, threshold):
    valid = [r for r in records if r['status'] == 'compared']
    for record in valid:
        if significant(record, threshold):
            return record, 'first_threshold_crossing'
    cp_records = [r for r in valid if r.get('cp_loss') is not None]
    if cp_records:
        return max(cp_records, key=lambda r: r['cp_loss']), 'no_threshold_crossing_maximum_gap'
    return None, 'no_comparable_exact_scores'


def position_features(sfen, side):
    values = {'P': 100, 'L': 300, 'N': 320, 'S': 450, 'G': 550, 'B': 800, 'R': 1000,
              '+P': 550, '+L': 550, '+N': 550, '+S': 550, '+B': 950, '+R': 1150, 'K': 0}
    board = []
    for rank, row in enumerate(sfen.split()[0].split('/')):
        col, promotion = 0, ''
        for token in row:
            if token == '+':
                promotion = '+'
            elif token.isdigit():
                col += int(token)
            else:
                owner = 'b' if token.isupper() else 'w'
                board.append((owner, promotion + token.upper(), rank, col))
                col += 1
                promotion = ''
    material = sum(values[kind] * (1 if owner == side else -1) for owner, kind, _, _ in board)
    hand_count = 0
    for count, token in re.findall(r'(\d*)([PLNSGBRplnsgbr])', sfen.split()[2]):
        n = int(count) if count else 1
        material += n * values[token.upper()] * (1 if token.isupper() == (side == 'b') else -1)
        hand_count += n
    king = next(((r, c) for owner, kind, r, c in board if owner == side and kind == 'K'), None)
    nearby = sum(owner != side and max(abs(r - king[0]), abs(c - king[1])) <= 2
                 for owner, kind, r, c in board if kind != 'K') if king else 0
    return dict(material_cp=material, enemy_pieces_near_king=nearby,
                board_nonpawn_nonking=sum(kind not in ('P', 'K') for _, kind, _, _ in board),
                hand_pieces=hand_count)


def pv_features(referee, history, pv, side):
    state = referee.state(position_command(history))
    applied = []
    for move in pv:
        if state['outcome'] != 'none' or move not in state['legal']:
            break
        state = referee.state('move ' + move)
        applied.append(move)
    return dict(sfen=state['sfen'], applied_pv=applied, terminal=state['outcome'],
                features=position_features(state['sfen'], side))


def annotate(record, referee):
    best, played = record['teacher_best_score'], record['teacher_played_score']
    history = record['history']
    before = position_features(record['sfen'], record['side'])
    a = pv_features(referee, history, best['pv'], record['side'])
    b = pv_features(referee, history, played['pv'], record['side'])
    tags = []
    if a['features']['material_cp'] - b['features']['material_cp'] >= 300:
        tags.append('material_loss_in_teacher_pv')
    if record['avoids_losing_mate'] or b['features']['enemy_pieces_near_king'] > before['enemy_pieces_near_king']:
        tags.append('king_danger_in_teacher_pv')
    if record['ply'] >= 100 or before['board_nonpawn_nonking'] <= 8 or best['type'] == 'mate' or played['type'] == 'mate':
        tags.append('endgame_or_mate')
    if not tags:
        tags.append('positional_or_unclassified')
    return dict(heuristic_categories=tags, category_limitation='PV observations, not proven causes; compared PVs may have different lengths.',
                before_features=before, best_pv_leaf=a, played_pv_leaf=b)


def search(teacher, command, nodes, moves=None):
    teacher.send('setoption name MultiPV value ' + ('2' if moves else '1'))
    teacher.send(command)
    teacher.send(f'go nodes {nodes}' + (' searchmoves ' + ' '.join(moves) if moves else ''))
    lines = teacher.until('bestmove ', timeout=120)
    if any('book hit' in line.lower() for line in lines):
        raise RuntimeError('Teacher unexpectedly used a book')
    return lines[-1].split()[1], lines


def parent_score(score, root_move):
    value = -score['value']
    if score['type'] == 'mate' and score.get('distance_known', True):
        value += 1 if value > 0 else -1
    return dict(score, value=value, pv=[root_move] + score.get('pv', []))


def teacher_move_comparison(teacher, referee, command, moves, nodes=100000, depth=10, timeout=120):
    """Compare legal children at one completed fixed depth, in parent perspective.

Some installed USI engines fail to restrict DROP searchmoves. Applying the root
move first is portable. A node cap may interrupt an iteration; in that case both
nonterminal children are rerun at a lower common completed depth. `depth` in the
result counts the root move, while `child_depth` is the requested teacher depth.
"""
    if depth < 1 or nodes < 1 or not moves or len(set(moves)) != len(moves):
        raise ValueError('Invalid child-comparison settings')
    root = referee.state(command)
    if any(move not in root['legal'] for move in moves):
        raise ValueError('Comparison includes an illegal root move')
    children, terminals = {}, {}
    for move in moves:
        referee.state(command)
        state = referee.state('move ' + move)
        child_command = command + (' ' if ' moves ' in command else ' moves ') + move
        if state['outcome'] == 'none':
            children[move] = child_command
        elif state['outcome'] == 'draw':
            terminals[move] = dict(type='cp', value=0, pv=[move], terminal_reason=state.get('reason'))
        else:
            sign = 1 if state['outcome'] == 'loss' else -1
            kind = 'mate' if state.get('reason') == 'checkmate' else 'terminal'
            terminals[move] = dict(type=kind, value=sign, pv=[move], distance_known=True,
                                   terminal_reason=state.get('reason'))
    attempts = {move: [] for move in children}
    target = depth
    while target >= 1:
        snapshots = {}
        for move, child_command in children.items():
            teacher.send('setoption name MultiPV value 1')
            teacher.send(child_command)
            teacher.send(f'go depth {target} nodes {nodes}')
            lines = teacher.until('bestmove ', timeout=timeout)
            if any('book hit' in line.lower() for line in lines):
                raise RuntimeError('Teacher used a book during child comparison')
            by_depth = exact_scores(lines)
            # MultiPV=1: use the latest exact PV score at each depth.
            snapshots[move] = {d: list(scores.values())[-1] for d, scores in by_depth.items() if d <= target}
            attempts[move].append(dict(requested_depth=target, exact_completed_depths=sorted(snapshots[move]),
                                       final_output=lines[-5:]))
        if all(target in values for values in snapshots.values()):
            scores = dict(terminals)
            scores.update({move: parent_score(values[target], move) for move, values in snapshots.items()})
            return dict(depth=target + 1, child_depth=target, scores=scores,
                        method='fixed-depth-child-search', nodes_per_child=nodes, child_searches=attempts)
        common = set.intersection(*(set(values) for values in snapshots.values())) if snapshots else set()
        lower = [d for d in common if d < target]
        if not lower:
            return None
        target = max(lower)
    return None


def diagnose_position(teacher, referee, request, args):
    command, played = request['position_command'], request['played_move']
    alternative, lines = search(teacher, command, args.nodes)
    result = dict(request, teacher_best_move=alternative)
    if alternative in ('win', 'resign', 'none'):
        return dict(result, status='teacher_terminal_response', raw_output=lines)
    state = referee.state(command)
    if alternative not in state['legal']:
        raise RuntimeError('Illegal teacher root move')
    moves = [alternative] if alternative == played else [alternative, played]
    if len(moves) == 2:
        comparison = teacher_move_comparison(teacher, referee, command, moves, args.compare_nodes // 2,
                                             args.compare_depth)
    else:
        comparison = completed_comparison(lines, moves)
    if not comparison:
        return dict(result, status='no_completed_exact_comparison', raw_output=lines)
    best, actual = comparison['scores'][alternative], comparison['scores'][played]
    result.update(status='compared', teacher_depth=comparison['depth'], teacher_best_score=best,
                  teacher_played_score=actual, teacher_best_score_cp=cp(best), teacher_played_score_cp=cp(actual),
                  teacher_best_score_cp_black=black_cp(best, state['side']),
                  teacher_played_score_cp_black=black_cp(actual, state['side']), **gap(best, actual))
    result['comparison_method'] = comparison.get('method', 'played_equals_unrestricted_best')
    if 'child_depth' in comparison:
        result['child_depth'] = comparison['child_depth']
        result['child_searches'] = comparison['child_searches']
    # A deeper restricted search may reverse the original nomination. Keep the
    # signed loss rather than claiming the nominated move remained best.
    result['alternative_reversed'] = result['cp_loss'] is not None and result['cp_loss'] < 0
    result.update(annotate(result, referee))
    return result


def replay(game, referee, openings_hash):
    state = referee.state('position startpos')
    candidate_plies = {e['ply'] for e in game['events'] if e['engine'] == 'candidate' and e.get('applied')}
    result, history = [], []
    for ply, move in enumerate(game['moves'], 1):
        if state['outcome'] != 'none' or move not in state['legal']:
            raise ValueError(f'Illegal recorded move in {game["id"]}:{ply}')
        if ply in candidate_plies:
            if state['side'] != game['candidate_side']:
                raise ValueError('Candidate side disagrees with move history')
            result.append(dict(id=f'{game["id"]}-ply{ply:03d}', source_match_game=game['id'],
                               source_game=f'match-opening:{openings_hash}:{game["opening_id"]}',
                               opening_id=game['opening_id'], ply=ply, history=list(history),
                               side=state['side'], sfen=state['sfen'], position_command=position_command(history),
                               played_move=move))
        history.append(move)
        state = referee.state('move ' + move)
    if state['sfen'] != game['final_sfen']:
        raise ValueError('Final SFEN differs from recorded game')
    return result


def run(args):
    if args.threshold < 1 or args.regressions < 1:
        raise ValueError('Threshold and regression count must be positive')
    paths = sorted((args.matches / 'games').glob('*.json'))
    games = [json.loads(p.read_text()) for p in paths]
    losses = [g for g in games if g['candidate_score'] == 0]
    if not losses:
        raise ValueError('No candidate losses')
    if any(not re.fullmatch(r'[A-Za-z0-9_.-]+', g['id']) for g in losses):
        raise ValueError('Unsafe game identifier')
    match_manifest = json.loads((args.matches / 'manifest.json').read_text())
    sources = {str(p.resolve()): digest_file(p) for p in (*paths, args.matches / 'manifest.json', args.teacher,
               args.referee, Path(__file__), Path(__file__).with_name('generate_teacher.py'),
               Path(__file__).with_name('match_book.py'), Path(__file__).with_name('build_book.py'))}
    sources.update(option_files(dict(option.split('=', 1) for option in args.option)))
    manifest = dict(schema_version=VERSION, sources=sources, nodes=args.nodes, compare_nodes=args.compare_nodes,
                    compare_depth=args.compare_depth,
                    threshold_cp=args.threshold, requested_regressions=args.regressions, options=args.option,
                    loss_game_ids=[g['id'] for g in losses],
                    method='Unrestricted teacher nomination, then fixed-depth child searches in parent perspective; budgets may lower the shared completed depth',
                    cache_note='Per-position cache is checksummed. Teacher TT is reused within each game; resuming may change uncached results.')
    args.output.mkdir(parents=True, exist_ok=True)
    frozen_manifest(args.output / 'manifest.json', manifest)

    def game_job(game):
        with Referee([str(args.referee.resolve())]) as referee:
            requests = replay(game, referee, match_manifest['openings_sha256'])
            records = []
            with Teacher(args.teacher, args.option) as teacher:
                teacher.send('usinewgame')
                for request in requests:
                    path = args.output / 'positions' / (request['id'] + '.json')
                    if path.exists():
                        cached = json.loads(path.read_text())
                        if cached['request_sha256'] != fingerprint(request) or cached['result_sha256'] != fingerprint(cached['result']):
                            raise ValueError('Cached position mismatch: ' + str(path))
                        result = cached['result']
                    else:
                        result = diagnose_position(teacher, referee, request, args)
                        write_json(path, dict(request_sha256=fingerprint(request), result_sha256=fingerprint(result), result=result))
                    records.append(result)
            selected, status = select_error(records, args.threshold)
            result = dict(game_id=game['id'], candidate_positions=len(records), status=status,
                          selected_position_id=selected['id'] if selected else None,
                          selected=selected, positions=[r['id'] for r in records],
                          search_statuses=dict(Counter(r['status'] for r in records)),
                          significant_positions=sum(significant(r, args.threshold) for r in records), teacher=teacher.identity)
            write_json(args.output / 'games' / (game['id'] + '.json'), result)
            print(json.dumps(dict(game=game['id'], positions=len(records), status=status,
                                  selected_ply=selected['ply'] if selected else None)), flush=True)
            return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(game_job, losses))
    if any(digest_file(Path(path)) != digest for path, digest in sources.items()):
        raise RuntimeError('Analysis sources changed during execution')
    selected, seen = [], set()
    for game in results:
        row = game['selected']
        if row is None:
            continue
        key = ' '.join(row['sfen'].split()[:3])
        if key in seen:
            continue
        seen.add(key)
        selected.append(dict(row, selection_status=game['status']))
    positions = selected[:args.regressions]
    suite = dict(schema_version=VERSION, positions=positions,
                 provenance=dict(manifest_sha256=digest_file(args.output / 'manifest.json'),
                                 source_losses=len(losses), distinct_selected_positions=len(selected),
                                 requested_positions=args.regressions, threshold_cp=args.threshold,
                                 limitation='Teacher-search regression examples, not unique proven best moves; do not reuse training games as final test games.'))
    write_json(args.output / 'regressions.json', suite)
    summary = dict(schema_version=VERSION, complete=True, loss_games=len(results),
                   candidate_positions=sum(r['candidate_positions'] for r in results),
                   game_statuses=dict(Counter(r['status'] for r in results)),
                   search_statuses=dict(sum((Counter(r['search_statuses']) for r in results), Counter())),
                   regression_positions=len(positions),
                   heuristic_categories=dict(Counter(tag for r in positions for tag in r['heuristic_categories'])),
                   manifest_sha256=digest_file(args.output / 'manifest.json'),
                   regressions_sha256=digest_file(args.output / 'regressions.json'))
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matches', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--option', action='append', default=[])
    parser.add_argument('--nodes', type=positive, default=100000)
    parser.add_argument('--compare-nodes', type=positive, default=200000)
    parser.add_argument('--compare-depth', type=positive, default=10)
    parser.add_argument('--threshold', type=positive, default=300)
    parser.add_argument('--regressions', type=positive, default=50)
    parser.add_argument('--workers', type=positive, default=4)
    parser.add_argument('--output', type=Path, required=True)
    return parser


if __name__ == '__main__':
    run(argument_parser().parse_args())

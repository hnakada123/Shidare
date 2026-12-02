#!/usr/bin/env python3
"""Replay saved book/engine matches and verify pairing, adjudication and scores."""
import argparse
import math
from types import SimpleNamespace
from collections import Counter
from pathlib import Path

from shidare_tools.files import digest_file, read_json, write_json
from shidare_tools.cli import positive
from shidare_tools.usi import position_command
from shidare_tools.engines import Referee
from shidare_tools.stats import book_score
from shidare_tools.parallel import parallel_jobs


def verify(args, game, opening, manifest):
    moves = game['moves']
    prefix = opening['moves']
    if game['opening_moves'] != prefix or moves[:len(prefix)] != prefix:
        raise ValueError(f'{game["id"]}: wrong opening')
    if game['group'] != opening['group'] or game['plies'] != len(moves):
        raise ValueError(f'{game["id"]}: wrong group/ply count')
    modern = game.get('schema_version', 1) >= 2
    applied_count = sum(e.get('applied', True) for e in game['events'])
    if applied_count != len(moves) - len(prefix):
        raise ValueError(f'{game["id"]}: event count mismatch')
    config = game.get('condition', {})
    clocks = {side: config.get('base_ms', 0) for side in ('b', 'w')}
    failure = None
    side = game.get('candidate_side', game.get('book_side'))
    missing = Counter()
    with Referee([str(args.referee.resolve())]) as ref:
        state = ref.state(position_command(prefix))
        for ply, event in enumerate(game['events'], len(prefix) + 1):
            if state['outcome'] != 'none':
                raise ValueError(f'{game["id"]}: event after terminal state at {ply}')
            if event['ply'] != ply or event['side'] != state['side']:
                raise ValueError(f'{game["id"]}: event mismatch at {ply}')
            if 'candidate_side' in game:
                expected = 'candidate' if event['side'] == side else 'baseline'
                if event['engine'] != expected or event['book_hit']:
                    raise ValueError(f'{game["id"]}: player/book mismatch')
            else:
                expected = 'book' if event['side'] == side else 'no_book'
                if event['player'] != expected or (event['book_hit'] and expected != 'book'):
                    raise ValueError(f'{game["id"]}: player/book mismatch')
            if modern:
                from match_search import command_and_deadline
                timing = SimpleNamespace(clock_tolerance_ms=manifest['clock_tolerance_ms'],
                                         response_timeout_ms=manifest['response_timeout_ms'])
                command, deadline, available = command_and_deadline(config, clocks, state['side'], timing)
                elapsed = event['elapsed_ms']
                if (not math.isfinite(elapsed) or elapsed < 0 or event['command'] != command or
                        event['response_timeout_ms'] != deadline or event['available_ms'] != available):
                    raise ValueError(f'{game["id"]}: invalid timing record')
                if config['mode'] == 'clock' and event['clock_before_ms'] != clocks[state['side']]:
                    raise ValueError(f'{game["id"]}: invalid clock before move')
                if event['applied'] and (event['failure'] or elapsed > deadline):
                    raise ValueError(f'{game["id"]}: accepted an expired or failed move')
                if not event['applied']:
                    failure = event['failure']
                    if (event is not game['events'][-1] or
                            failure not in {'timeout', 'engine_exit', 'illegal_move', 'resignation'} or
                            game['forfeit_side'] != state['side']):
                        raise ValueError(f'{game["id"]}: invalid forfeit')
                    if failure == 'timeout' and elapsed < deadline:
                        raise ValueError(f'{game["id"]}: premature timeout')
                    if failure == 'illegal_move' and event['move'] in state['legal']:
                        raise ValueError(f'{game["id"]}: a legal move recorded as illegal')
                    if failure == 'resignation' and event['move'] != 'resign':
                        raise ValueError(f'{game["id"]}: invalid resignation')
                    break
                if config['mode'] == 'clock':
                    clocks[state['side']] = max(0, clocks[state['side']] - elapsed) + config['increment_ms']
                    if event['clock_after_ms'] != clocks[state['side']]:
                        raise ValueError(f'{game["id"]}: invalid clock after move')
            if event['move'] not in state['legal'] or event['move'] != moves[ply - 1]:
                raise ValueError(f'{game["id"]}: illegal or mismatched move at {ply}')
            if not event['book_hit'] and event['score'] is None:
                missing[f'{game["nodes_per_move"]}:{expected}'] += 1
            state = ref.state('move ' + event['move'])
        outcome, reason = ('loss', failure) if failure else (state['outcome'], state['reason'])
        if outcome == 'none':
            if len(moves) != manifest['max_plies']:
                raise ValueError(f'{game["id"]}: unfinished game')
            outcome, reason = 'draw', 'runner_ply_cap'
        if len(moves) > manifest['max_plies']:
            raise ValueError(f'{game["id"]}: exceeded ply cap')
        score = game.get('candidate_score', game.get('book_score'))
        if (game['final_sfen'] != state['sfen'] or game['terminal_reason'] != reason or
                score != book_score(outcome, state['side'], side)):
            raise ValueError(f'{game["id"]}: wrong final state, terminal reason or score')
        if modern and (game['terminal_outcome'] != outcome or
                       (failure is None and game['forfeit_side'] is not None)):
            raise ValueError(f'{game["id"]}: wrong terminal outcome/forfeit')
        if 'book_side' in game:
            hits = [e['ply'] for e in game['events'] if e['book_hit']]
            misses = [e['ply'] for e in game['events'] if e['player'] == 'book' and not e['book_hit']]
            first = next((p for p in misses if hits and p > hits[0]), None)
            last = next((p for p in misses if hits and p > hits[-1]), None)
            if (hits != game['book_hit_plies'] or first != game['first_book_miss_ply'] or
                    last != game['permanent_exit_ply']):
                raise ValueError(f'{game["id"]}: wrong book hit/exit accounting')
    return {'plies': len(moves), 'reason': reason, 'missing': missing}


def run(args):
    manifest = read_json(args.output / 'manifest.json')
    if digest_file(args.referee) != manifest['referee_sha256']:
        raise ValueError('Referee differs from frozen match manifest')
    suite = read_json(args.output / 'openings.json')
    modern = manifest.get('schema_version', 1) >= 2
    if modern:
        from match_search import game_id
        jobs = [(game_id(c, o, s), o, c, s) for c in manifest['conditions']
                for o in suite['openings'] for s in ('b', 'w')]
    else:
        jobs = [(f'{n}-{o["id"]}-{s}', o, n, s)
                for n in manifest['nodes_per_move'] for o in suite['openings'] for s in ('b', 'w')]
    expected = {j[0] for j in jobs}
    actual = {p.stem for p in (args.output / 'games').glob('*.json')}
    if len(expected) != manifest['expected_games'] or actual - expected:
        raise ValueError('Extra or duplicate game IDs')
    if actual != expected and not (modern and manifest.get('sprt')):
        raise ValueError('Missing game IDs')
    loaded = []
    for gid, opening, budget, side in jobs:
        if gid not in actual:
            continue
        game = read_json(args.output / 'games' / (gid + '.json'))
        if (game['id'] != gid or game['opening_id'] != opening['id'] or
                (game.get('condition') != budget if modern else game['nodes_per_move'] != budget) or
                game.get('candidate_side', game.get('book_side')) != side):
            raise ValueError(f'{gid}: wrong pairing/budget')
        loaded.append((game, opening))
    sequential_results = {}
    if modern and manifest.get('sprt'):
        from match_search import sprt_status
        specification = manifest['sprt']
        settings = SimpleNamespace(sprt=(specification['elo0'], specification['elo1']),
                                   sprt_alpha=specification['alpha'], sprt_beta=specification['beta'],
                                   sprt_min_pairs=specification['minimum_pairs'], sprt_group=specification['group'])
        batch_size = manifest['pairs_per_batch']
        for condition in manifest['conditions']:
            by_id = {g['id']: g for g, _ in loaded if g['condition'] == condition}
            prefix, decision = [], None
            for start in range(0, len(suite['openings']), batch_size):
                ids = [game_id(condition, o, s) for o in suite['openings'][start:start + batch_size]
                       for s in ('b', 'w')]
                if not set(ids) <= by_id.keys():
                    raise ValueError('SPRT run is missing a complete ordered batch')
                prefix.extend(by_id[i] for i in ids)
                decision = sprt_status(prefix, settings)
                if decision['status'] != 'running':
                    break
            if {g['id'] for g in prefix} != by_id.keys():
                raise ValueError('SPRT game set extends beyond first stopping batch')
            if decision['status'] == 'running':
                decision['status'] = 'inconclusive'
            sequential_results[condition['id']] = decision
    reasons, missing = Counter(), Counter()
    plies = 0
    for _, r in parallel_jobs(loaded, lambda j: verify(args, *j, manifest), args.workers):
        plies += r['plies']
        reasons[r['reason']] += 1
        missing.update(r['missing'])
    if modern:
        from match_search import summarize
        report = read_json(args.output / 'summary.json')
        groups = sorted({'holdout', 'startpos'} | {o['group'] for o in suite['openings']})
        conditions = {condition['id']: {
            group: summarize([g for g, _ in loaded if g['condition'] == condition and g['group'] == group])
            for group in groups} for condition in manifest['conditions']}
        if (report.get('manifest') != manifest or not report.get('complete') or
                report.get('completed_games') != len(loaded) or
                report.get('all_openings_played') != (actual == expected) or
                report.get('conditions') != conditions or report.get('sprt') != sequential_results):
            raise ValueError('Summary does not match audited games and SPRT decisions')
    result = {'success': True, 'games': len(loaded), 'replayed_plies': plies,
              'terminal_reasons': dict(reasons), 'ordinary_moves_without_score': dict(missing),
              'manifest_sha256': digest_file(args.output / 'manifest.json'),
              'referee_sha256': digest_file(args.referee),
              'limitation': 'Legal replay uses Shidare Position, not an independent rules implementation'}
    write_json(args.output / 'validation.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--referee', type=Path, default=Path('build/shidare_match_referee'))
    parser.add_argument('--workers', type=positive, default=4)
    run(parser.parse_args())

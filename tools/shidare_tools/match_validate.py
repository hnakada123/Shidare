"""対局・定跡比較の独立した再生検証および時計課金・統計検算ロジック。

ランナー実装（match_runner / compare_books / match_search）へ一切依存せず、
保存された manifest・開局スイート・棋譜・定跡ファイルから独立に再計算して検証する。
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import zipfile

from .book import read_book as read_book_text
from .engines import Referee
from .files import (atomic_temp_path, connect_database, digest_file, read_json,
                    sqlite_readonly_uri, write_json)
from .match import (FORFEITS, Replay, SIDES, candidate_summary, check_openings,
                    command_and_deadline, game_id, sprt_status)
from .parallel import parallel_jobs
from .stats import book_score, paired_interval
from .usi import key, position_command

AUDIT_VARIANTS = ('current', 'candidate', 'none')
AUDIT_PAIRS = tuple(itertools.combinations(AUDIT_VARIANTS, 2))


def verify_match_game(referee_path: Path, game: dict, opening: dict, manifest: dict) -> dict:
    """match_search / match_book の 1 対局レコードを審判で再生し全規則・時計・スコアを検証する。"""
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
    clocks = {side: config.get('base_ms', 0) for side in SIDES}
    failure = None
    side = game.get('candidate_side', game.get('book_side'))
    missing = Counter()
    with Referee([str(referee_path.resolve())]) as ref:
        replay = Replay(ref, prefix, manifest['max_plies'], game['id'])
        for ply, event in enumerate(game['events'], len(prefix) + 1):
            replay.check(event)
            state = replay.state
            if 'candidate_side' in game:
                expected = 'candidate' if event['side'] == side else 'baseline'
                if event['engine'] != expected or event['book_hit']:
                    raise ValueError(f'{game["id"]}: player/book mismatch')
            else:
                expected = 'book' if event['side'] == side else 'no_book'
                if event['player'] != expected or (event['book_hit'] and expected != 'book'):
                    raise ValueError(f'{game["id"]}: player/book mismatch')
            if modern:
                command, deadline, available = command_and_deadline(
                    config, clocks, state['side'], manifest['clock_tolerance_ms'], manifest['response_timeout_ms'])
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
                            failure not in FORFEITS or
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
            if event['move'] != moves[ply - 1]:
                raise ValueError(f'{game["id"]}: mismatched move at {ply}')
            if not event['book_hit'] and event['score'] is None:
                missing[f'{game["nodes_per_move"]}:{expected}'] += 1
            replay.apply(event['move'])
        state = replay.state
        outcome, reason = replay.result(failure)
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


def validate_match_run(output: Path, referee_path: Path, workers: int) -> dict:
    """保存済み match_search / match_book 出力ディレクトリ全体を再生検証する。"""
    manifest = read_json(output / 'manifest.json')
    if digest_file(referee_path) != manifest['referee_sha256']:
        raise ValueError('Referee differs from frozen match manifest')
    suite = read_json(output / 'openings.json')
    modern = manifest.get('schema_version', 1) >= 2
    if modern:
        jobs = [(game_id(c, o, s), o, c, s) for c in manifest['conditions']
                for o in suite['openings'] for s in SIDES]
    else:
        jobs = [(f'{n}-{o["id"]}-{s}', o, n, s)
                for n in manifest['nodes_per_move'] for o in suite['openings'] for s in SIDES]
    expected = {j[0] for j in jobs}
    actual = {p.stem for p in (output / 'games').glob('*.json')}
    if len(expected) != manifest['expected_games'] or actual - expected:
        raise ValueError('Extra or duplicate game IDs')
    if actual != expected and not (modern and manifest.get('sprt')):
        raise ValueError('Missing game IDs')
    loaded = []
    for gid, opening, budget, side in jobs:
        if gid not in actual:
            continue
        game = read_json(output / 'games' / (gid + '.json'))
        if (game['id'] != gid or game['opening_id'] != opening['id'] or
                (game.get('condition') != budget if modern else game['nodes_per_move'] != budget) or
                game.get('candidate_side', game.get('book_side')) != side):
            raise ValueError(f'{gid}: wrong pairing/budget')
        loaded.append((game, opening))
    sequential_results = {}
    if modern and manifest.get('sprt'):
        specification = manifest['sprt']
        settings = [specification[name] for name in ('group', 'elo0', 'elo1', 'alpha', 'beta', 'minimum_pairs')]
        batch_size = manifest['pairs_per_batch']
        for condition in manifest['conditions']:
            by_id = {g['id']: g for g, _ in loaded if g['condition'] == condition}
            prefix, decision = [], None
            for start in range(0, len(suite['openings']), batch_size):
                ids = [game_id(condition, o, s) for o in suite['openings'][start:start + batch_size]
                       for s in SIDES]
                if not set(ids) <= by_id.keys():
                    raise ValueError('SPRT run is missing a complete ordered batch')
                prefix.extend(by_id[i] for i in ids)
                decision = sprt_status(prefix, *settings)
                if decision['status'] != 'running':
                    break
            if {g['id'] for g in prefix} != by_id.keys():
                raise ValueError('SPRT game set extends beyond first stopping batch')
            if decision['status'] == 'running':
                decision['status'] = 'inconclusive'
            sequential_results[condition['id']] = decision
    reasons, missing = Counter(), Counter()
    plies = 0
    for _, r in parallel_jobs(loaded, lambda j: verify_match_game(referee_path, *j, manifest), workers):
        plies += r['plies']
        reasons[r['reason']] += 1
        missing.update(r['missing'])
    if modern:
        report = read_json(output / 'summary.json')
        groups = sorted({'holdout', 'startpos'} | {o['group'] for o in suite['openings']})
        conditions = {condition['id']: {
            group: candidate_summary([g for g, _ in loaded if g['condition'] == condition and g['group'] == group])
            for group in groups} for condition in manifest['conditions']}
        if (report.get('manifest') != manifest or not report.get('complete') or
                report.get('completed_games') != len(loaded) or
                report.get('all_openings_played') != (actual == expected) or
                report.get('conditions') != conditions or report.get('sprt') != sequential_results):
            raise ValueError('Summary does not match audited games and SPRT decisions')
    result = {'success': True, 'games': len(loaded), 'replayed_plies': plies,
              'terminal_reasons': dict(reasons), 'ordinary_moves_without_score': dict(missing),
              'manifest_sha256': digest_file(output / 'manifest.json'),
              'referee_sha256': digest_file(referee_path),
              'limitation': 'Legal replay uses Shidare Position, not an independent rules implementation'}
    write_json(output / 'validation.json', result)
    print(result, flush=True)
    return result


# --- 3 条件定跡比較（compare_books）の独立検証 ---

def independent_clock_charge(remaining_ms: int, elapsed_ms: float, byoyomi_ms: int) -> tuple[int, int, bool]:
    """ランナー非依存の秒読み持ち時間検算: 実経過時間切り上げを本持ち時間から減算し、本持ち+秒読み超過で切れ。"""
    charged = int(math.ceil(elapsed_ms))
    expired = charged > (remaining_ms + byoyomi_ms)
    after = remaining_ms - charged if remaining_ms > charged else 0
    return after, charged, expired


def independent_comparison_jobs(suite: dict, nodes: int, clock_pairs: int) -> list[dict]:
    """ランナー非依存の 3 条件比較ジョブ仕様生成。"""
    openings = suite['openings']
    check_openings(openings)
    if any(o['group'] not in ('startpos', 'holdout') for o in openings):
        raise ValueError('Unknown opening group')
    holdout_clock = set(sorted(o['id'] for o in openings if o['group'] == 'holdout')[:clock_pairs])
    jobs = []
    for mode in ('nodes', 'clock'):
        for opening in openings:
            if mode == 'clock' and opening['group'] != 'startpos' and opening['id'] not in holdout_clock:
                continue
            for a, b in AUDIT_PAIRS:
                for side in SIDES:
                    jobs.append({'id': f'{mode}-{a}-{b}-{opening["id"]}-{side}',
                                 'mode': mode, 'opening': opening, 'a': a, 'b': b, 'a_side': side,
                                 'nodes': nodes if mode == 'nodes' else None})
    return jobs


def independent_comparison_statistics(games: list[dict]) -> dict:
    """ランナー非依存の 3 条件比較統計検算。"""
    ordered = sorted(games, key=lambda g: g['id'])
    grouped: dict[str, list[dict]] = defaultdict(list)
    for g in ordered:
        grouped[g['opening_id']].append(g)
    pair_scores = [
        (pair[0]['a_score'] + pair[1]['a_score']) / 2.0
        for pair in grouped.values()
        if len(pair) == 2 and {g['a_side'] for g in pair} == set(SIDES)
    ]
    counts = Counter(g['a_score'] for g in ordered)
    result = {'games': len(ordered), 'complete_pairs': len(pair_scores), 'a_wins': counts[1],
              'a_losses': counts[0], 'draws': counts[0.5],
              'a_score_rate': statistics.fmean(pair_scores) if pair_scores else None,
              'paired_bootstrap_95_percent_interval': paired_interval(pair_scores) if len(pair_scores) > 1 else None,
              'terminal_reasons': dict(Counter(g['terminal_reason'] for g in ordered)), 'variants': {}}
    variants = sorted({e['variant'] for g in ordered for e in g['events']})
    for variant in variants:
        accepted = [e for g in ordered for e in g['events'] if e['variant'] == variant and e['accepted']]
        hits = [e for e in accepted if e['book_hit']]
        misses = [e for e in accepted if not e['book_hit']]
        exits, clocks = [], []
        for g in ordered:
            own = [e for e in g['events'] if e['variant'] == variant and e['accepted']]
            book_events = [e for e in own if e['book_hit']]
            if book_events:
                last_hit_ply = book_events[-1]['ply']
                after = next((e for e in own if not e['book_hit'] and e['ply'] > last_hit_ply), None)
                if after:
                    exits.append(after['ply'])
            sample = next((e for e in own if e['ply'] >= 30 and 'clock_after_ms' in e), None)
            if sample:
                clocks.append(sample['clock_after_ms'][sample['side']])
        result['variants'][variant] = {
            'moves': len(accepted), 'book_hits': len(hits), 'last_hit_then_miss_games': len(exits),
            'median_exit_ply': statistics.median(exits) if exits else None,
            'mean_book_move_ms': statistics.fmean(e['elapsed_ms'] for e in hits) if hits else None,
            'mean_search_move_ms': statistics.fmean(e['elapsed_ms'] for e in misses) if misses else None,
            'total_book_ms': sum(e['elapsed_ms'] for e in hits),
            'total_search_ms': sum(e['elapsed_ms'] for e in misses),
            'median_remaining_ms_at_own_move_on_or_after_ply30': statistics.median(clocks) if clocks else None}
    return result


def read_book_moves(path: Path) -> dict:
    """エンジンと同じ解釈での {'entries': {局面キー: [指し手]}, 'max_ply'}。"""
    book = read_book_text(path)
    return {'entries': {k: [fields[0] for fields in entries] for k, entries in book.entries.items()},
            'max_ply': book.max_ply}


def verify_holdout_suite(suite: dict, work_db: Path, repo_root: Path) -> dict:
    """元棋譜単位の学習除外と、過去の検証集合との重複を確認する。"""
    excluded_positions, excluded_games = set(), set()
    root = repo_root.resolve()
    for filename, sha in suite['exclusions'].items():
        path = (root / filename).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'Exclusion path escapes repository root: {filename!r}')
        if digest_file(path) != sha:
            raise ValueError('Previous opening suite hash differs')
        for opening in read_json(path)['openings']:
            if 'sfen' in opening:
                excluded_positions.add(key(opening['sfen']))
            if 'source_game' in opening:
                excluded_games.add(opening['source_game'])
    seen_positions, seen_games = set(), set()
    with connect_database(sqlite_readonly_uri(work_db), uri=True) as db:
        for opening in suite['openings']:
            if opening['group'] != 'holdout':
                continue
            k, source = key(opening['sfen']), opening['source_game']
            if k in seen_positions | excluded_positions or source in seen_games | excluded_games:
                raise ValueError('Holdout position/source overlaps')
            row = db.execute('SELECT holdout,moves,sfens FROM games WHERE id=?', (source,)).fetchone()
            if row is None or row[0] != 1 or row[1].split()[:len(opening['moves'])] != opening['moves']:
                raise ValueError('Opening not in held-out source games')
            if json.loads(row[2])[len(opening['moves'])] != opening['sfen']:
                raise ValueError('Opening differs from source SFEN')
            seen_positions.add(k)
            seen_games.add(source)
        corpus = json.loads(db.execute("SELECT value FROM metadata WHERE key='corpus_sha256'").fetchone()[0])
    return {'success': True, 'unique_holdout_positions': len(seen_positions),
            'unique_holdout_source_games': len(seen_games), 'training_games_used': 0,
            'overlap_with_previous_suites_by_sfen_or_source_game': 0, 'corpus_sha256': corpus}


def compute_novelty_report(referee_path: Path, prior_sources: list[Path], suite: dict, games: list[dict]) -> dict:
    """以前の解析の根局面まで照合し、重複しない局面の補足集計を作る。"""
    def histories(value):
        if isinstance(value, list):
            for row in value:
                yield from histories(row)
        elif isinstance(value, dict):
            if isinstance(value.get('history'), list):
                yield tuple(value['history'])
            if 'request' in value:
                yield from histories(value['request'])
            if isinstance(value.get('positions'), list):
                yield from histories(value['positions'])

    prior, fp_parts = set(), []
    max_prefix = max(len(o['moves']) for o in suite['openings'])
    for source in prior_sources:
        files = sorted(source.glob('*.json')) if source.is_dir() else [source]
        for path in files:
            data = path.read_bytes()
            fp_parts.append(f'{path}:{hashlib.sha256(data).hexdigest()}')
            prior.update(histories(json.loads(data)))
    analyzed = set()
    with Referee([str(referee_path.resolve())]) as referee:
        for history in sorted(prior):
            analyzed.add(key(referee.state(position_command(history))['sfen']))
    overlap = sorted(o['id'] for o in suite['openings'] if o['group'] == 'holdout' and key(o['sfen']) in analyzed)
    eligible = sorted(o['id'] for o in suite['openings'] if o['group'] == 'holdout' and o['id'] not in overlap)
    comparisons = {}
    for mode in ('nodes', 'clock'):
        for a, b in AUDIT_PAIRS:
            comparisons[f'{mode}:{a}:{b}'] = independent_comparison_statistics([
                g for g in games if (g['mode'], g['a'], g['b']) == (mode, a, b) and g['opening_id'] in eligible])
    return {'analysis_sources': [str(p) for p in prior_sources],
            'source_files_fingerprint_sha256': hashlib.sha256('\n'.join(fp_parts).encode()).hexdigest(),
            'analyzed_root_positions': len(analyzed), 'suite_max_prefix': max_prefix,
            'overlapping_ids': overlap, 'eligible_ids': eligible, 'eligible_pair_count': len(eligible),
            'comparisons': comparisons,
            'limitations': ['Supplementary subset audit; not a replacement for the prespecified full-suite results',
                            'Exclusion depends only on prior analysis roots, never match outcomes',
                            'This excludes saved analysis roots, not internal search nodes or common positions in the training corpus']}


def verify_book_comparison_game(referee_path: Path, game: dict, job: dict, manifest: dict, books: dict) -> dict:
    """3 条件定跡比較の 1 対局を審判で再生し、時計・定跡照合・終局・スコアを独立検証する。"""
    def require(condition, message):
        if not condition:
            raise ValueError(f'{job["id"]}: {message}')

    opening = job['opening']
    for name in ('id', 'mode', 'a', 'b', 'a_side', 'nodes'):
        require(game[name] == job[name], f'wrong {name}')
    require(game['opening_id'] == opening['id'] and game['group'] == opening['group'], 'wrong opening/group')
    require(game['opening_moves'] == opening['moves'], 'wrong opening moves')
    remaining = {'b': manifest['main_ms'], 'w': manifest['main_ms']}
    expired, missing, hit_count = False, Counter(), Counter()
    with Referee([str(referee_path.resolve())]) as referee:
        replay = Replay(referee, opening['moves'], manifest['max_plies'], job['id'])
        if 'sfen' in opening:
            require(replay.state['sfen'] == opening['sfen'], 'wrong opening SFEN')
        for number, event in enumerate(game['events']):
            replay.check(event)
            state, side = replay.state, replay.state['side']
            variant = game['a'] if side == game['a_side'] else game['b']
            require(event['variant'] == variant, 'wrong event identity')
            require(math.isfinite(event['elapsed_ms']) and event['elapsed_ms'] >= 0, 'invalid elapsed time')
            if game['mode'] == 'clock':
                command = f'go btime {remaining["b"]} wtime {remaining["w"]} byoyomi {manifest["byoyomi_ms"]}'
                require(event['clock_before_ms'] == remaining, 'wrong clock before move')
                remaining[side], charged, expired = independent_clock_charge(
                    remaining[side], event['elapsed_ms'], manifest['byoyomi_ms'])
                require(event['clock_after_ms'] == remaining and event['charged_ms'] == charged, 'wrong clock charge')
            else:
                command = f'go nodes {manifest["nodes"]}'
            require(event['command'] == command, 'wrong search command')
            require(event['accepted'] == (not expired), 'wrong acceptance/timeout')
            if expired:
                require(number == len(game['events']) - 1, 'event after timeout')
                break
            book = books.get(variant)
            choices = (book['entries'].get(key(state['sfen']), []) if book and
                       (not book['max_ply'] or event['ply'] <= book['max_ply']) else [])
            expected_move = next((m for m in choices if m in state['legal']), None)
            require(event['book_hit'] == (expected_move is not None), 'incorrect book hit')
            if expected_move:
                require(event['move'] == expected_move, 'incorrect book move/order')
                hit_count[variant] += 1
            elif event['score'] is None:
                missing[variant] += 1
            replay.apply(event['move'])
        state, moves = replay.state, replay.moves
        outcome, reason = replay.result('time_forfeit' if expired else None)
        require(game['remaining_ms'] == (remaining if game['mode'] == 'clock' else None), 'wrong final clock')
        require(game['moves'] == moves and game['plies'] == len(moves), 'wrong full moves/plies')
        require(game['final_sfen'] == state['sfen'] and game['terminal_reason'] == reason, 'wrong final position/reason')
        require(game['a_score'] == book_score(outcome, state['side'], game['a_side']), 'wrong result')
    return {'plies': len(moves), 'reason': reason, 'missing': missing, 'hits': hit_count}


def validate_book_comparison_run(args, *, repo_root: Path) -> dict:
    """3 条件定跡比較ディレクトリ全体を独立再生・集計検算・任意 ZIP アーカイブする。"""
    manifest = read_json(args.output / 'manifest.json')
    for name in ('referee', 'current', 'candidate'):
        if digest_file(getattr(args, name)) != manifest[name + '_sha256']:
            raise ValueError(f'{name} differs from frozen manifest')
    openings = args.output / 'openings.json'
    if digest_file(openings) != manifest['openings_sha256']:
        raise ValueError('Opening suite differs from frozen manifest')
    jobs = independent_comparison_jobs(read_json(openings), manifest['nodes'], manifest['clock_pairs'])
    expected = {j['id'] for j in jobs}
    paths = sorted((args.output / 'games').glob('*.json'))
    if paths:
        payloads = {p.name: p.read_bytes() for p in paths}
    else:
        with zipfile.ZipFile(args.output / 'games.zip') as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or any(Path(name).name != name or not name.endswith('.json') for name in names):
                raise ValueError('Invalid or duplicate names in game archive')
            payloads = {name: archive.read(name) for name in names}
    actual = {Path(name).stem for name in payloads}
    if expected != actual or len(jobs) != manifest['expected_games']:
        raise ValueError('Missing or extra games')
    books = {name: read_book_moves(getattr(args, name)) for name in ('current', 'candidate')}
    loaded = [(json.loads(payloads[j['id'] + '.json']), j) for j in jobs]
    reasons, missing, hits, plies = Counter(), Counter(), Counter(), 0
    for _, result in parallel_jobs(
        loaded, lambda pair: verify_book_comparison_game(args.referee, *pair, manifest, books), args.workers
    ):
        plies += result['plies']
        reasons[result['reason']] += 1
        missing.update(result['missing'])
        hits.update(result['hits'])
    summary = read_json(args.output / 'summary.json')
    if summary['manifest'] != manifest or summary['completed_games'] != len(jobs) or not summary['complete']:
        raise ValueError('Incorrect summary manifest/count')
    for mode in ('nodes', 'clock'):
        for a, b in AUDIT_PAIRS:
            for group in ('holdout', 'startpos'):
                games = [g for g, _ in loaded if (g['mode'], g['a'], g['b'], g['group']) == (mode, a, b, group)]
                if summary['comparisons'][f'{mode}:{a}:{b}'][group] != independent_comparison_statistics(games):
                    raise ValueError('Incorrect summary statistics')
    fp = '\n'.join(f'{name}:{hashlib.sha256(data).hexdigest()}' for name, data in sorted(payloads.items()))
    result = {'success': True, 'games': len(jobs), 'replayed_plies': plies,
              'terminal_reasons': dict(reasons), 'ordinary_moves_without_score': dict(missing),
              'verified_book_hits': dict(hits), 'clocks_and_pairings_verified': True,
              'manifest_sha256': digest_file(args.output / 'manifest.json'),
              'game_files_fingerprint_sha256': hashlib.sha256(fp.encode()).hexdigest(),
              'referee_sha256': digest_file(args.referee),
              'limitation': 'Legal replay uses Shidare Position; real elapsed time is checked from saved records, not independently remeasured'}
    if getattr(args, 'archive_games', False):
        with atomic_temp_path(args.output / 'games.zip') as temporary:
            with zipfile.ZipFile(temporary, 'w') as archive:
                for name, data in sorted(payloads.items()):
                    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    if not paths or getattr(args, 'archive_games', False):
        result['games_archive_sha256'] = digest_file(args.output / 'games.zip')
    write_json(args.output / 'validation.json', result)
    if getattr(args, 'work_db', None):
        write_json(args.output / 'openings.validation.json',
                   verify_holdout_suite(read_json(openings), args.work_db, repo_root))
    if getattr(args, 'prior_analysis', None):
        write_json(args.output / 'novelty.json',
                   compute_novelty_report(args.referee, args.prior_analysis, read_json(openings),
                                          [g for g, _ in loaded]))
    print(result, flush=True)
    return result

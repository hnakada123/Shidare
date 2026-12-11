"""対局ランナー共通コア: Participant / TimeControl / 時計課金 / 並列対局・比較実行。"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
import itertools
import math
import os
from pathlib import Path
import queue
import statistics
import time

from .engines import Player, Referee, SearchPlayer
from .files import write_json
from .match import (FORFEITS, SIDES, candidate_summary, check_openings, command_and_deadline,
                    game_id, pair_means, play_game, sprt_status)
from .parallel import parallel_jobs
from .stats import paired_interval

COMPARISON_VARIANTS = ('current', 'candidate', 'none')
COMPARISON_PAIRS = tuple(itertools.combinations(COMPARISON_VARIANTS, 2))


@dataclass(frozen=True)
class Participant:
    """対局参加者 1 名の構成（エンジンバイナリ・スレッド・ハッシュ・定跡・追加オプション）。"""
    role: str
    executable: Path
    threads: int = 1
    hash_mb: int = 16
    book_path: Path | None = None
    options: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TimeControl:
    """1 対局条件の探索予算・持ち時間設定。"""
    mode: str  # 'nodes' | 'movetime' | 'clock'
    nodes: int | None = None
    movetime_ms: int | None = None
    base_ms: int = 0
    increment_ms: int = 0
    byoyomi_ms: int = 0
    threads: int = 1
    condition_id: str = ''

    def to_manifest_dict(self) -> dict:
        if self.mode == 'nodes':
            base = {'mode': 'nodes', 'nodes': self.nodes, 'key': str(self.nodes)}
        elif self.mode == 'movetime':
            base = {'mode': 'movetime', 'movetime_ms': self.movetime_ms, 'key': f'movetime{self.movetime_ms}'}
        else:
            base = {'mode': 'clock', 'base_ms': self.base_ms, 'increment_ms': self.increment_ms,
                    'byoyomi_ms': self.byoyomi_ms,
                    'key': f'clock{self.base_ms}+{self.increment_ms}+{self.byoyomi_ms}'}
        cid = self.condition_id or (base['key'] if self.threads == 1 else f'{base["key"]}-t{self.threads}')
        return dict(base, threads=self.threads, id=cid)


def available_physical_cores() -> list[int]:
    """Linux では同じ物理コアの SMT を重ねずに 1 論理 CPU ずつ返す。"""
    if not hasattr(os, 'sched_getaffinity'):
        return []
    seen, cores = set(), []
    for cpu in sorted(os.sched_getaffinity(0)):
        root = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        try:
            identity = ((root / 'physical_package_id').read_text(), (root / 'core_id').read_text())
        except OSError:
            identity = (cpu,)
        if identity not in seen:
            seen.add(identity)
            cores.append(cpu)
    return cores


def charge_byoyomi_clock(remaining: int, elapsed_ms: float, byoyomi_ms: int) -> tuple[int, int, bool]:
    """秒読み付き持ち時間の課金（ms 切り上げ）。(残り ms, 課金 ms, 時間切れ) を返す。"""
    spent = math.ceil(elapsed_ms)
    return max(0, remaining - spent), spent, spent > remaining + byoyomi_ms


def run_with_cpu_affinity(jobs, workers: int, cores: list[int], fn):
    """物理コアをワーカーへ固定割り当てして並列実行し、(job, result) を完了順に返す。"""
    resources: queue.Queue[int | None] = queue.Queue()
    for i in range(workers):
        resources.put(cores[i % len(cores)] if cores else None)

    def task(job):
        cpu = resources.get()
        try:
            return fn(job, cpu)
        finally:
            resources.put(cpu)

    yield from parallel_jobs(jobs, task, workers)


def play_search_game(
    *,
    opening: dict,
    condition: dict,
    candidate_side: str,
    candidate: Participant,
    baseline: Participant,
    referee_path: Path,
    max_plies: int,
    clock_tolerance_ms: int,
    response_timeout_ms: int,
    schema_version: int = 2,
) -> dict:
    """エンジン同士の 1 対局（match_search 用）を実行して保存用レコード辞書を返す。"""
    clocks = {color: condition.get('base_ms', 0) for color in SIDES}
    identities, settings = {}, {}
    with ExitStack() as stack:
        referee = stack.enter_context(Referee([str(referee_path.resolve())]))
        players = {}
        for color in SIDES:
            part = candidate if color == candidate_side else baseline
            players[color] = stack.enter_context(
                SearchPlayer(part.executable, condition['threads'], part.hash_mb, part.options)
            )
            identities[part.role], settings[part.role] = players[color].identity, players[color].options

        def search(state, moves):
            color = state['side']
            command, deadline, available = command_and_deadline(
                condition, clocks, color, clock_tolerance_ms, response_timeout_ms)
            result = players[color].search(moves, command, deadline)
            result.update(ply=len(moves) + 1, side=color,
                          engine='candidate' if color == candidate_side else 'baseline',
                          clock_before_ms=clocks[color] if condition['mode'] == 'clock' else None,
                          available_ms=available, applied=False)
            failure = result['failure']
            if available is not None and result['elapsed_ms'] > available + clock_tolerance_ms:
                failure = 'timeout'
            if result['book_hit']:
                raise RuntimeError(f'Unintended book use: {result}')
            return result, failure

        def accept(result):
            result['applied'] = True
            if condition['mode'] == 'clock':
                color = result['side']
                clocks[color] = max(0, clocks[color] - result['elapsed_ms']) + condition['increment_ms']
                result['clock_after_ms'] = clocks[color]

        game = play_game(referee, opening['moves'], max_plies, search, accept,
                         forfeit=lambda result, failure: result.update(failure=failure), forfeits=FORFEITS)
    return {'schema_version': schema_version, 'id': game_id(condition, opening, candidate_side),
            'opening_id': opening['id'], 'group': opening['group'], 'opening_moves': opening['moves'],
            'candidate_side': candidate_side, 'candidate_score': game.score(candidate_side),
            'condition': condition, 'nodes_per_move': condition.get('nodes'),
            'plies': len(game.moves), 'moves': game.moves, 'events': game.events,
            'terminal_reason': game.reason, 'terminal_outcome': game.outcome, 'forfeit_side': game.forfeit_side,
            'final_sfen': game.final['sfen'], 'identities': identities, 'engine_options': settings}


def play_book_pair_game(
    *,
    opening: dict,
    nodes: int,
    book_side: str,
    engine_path: Path,
    book_path: Path,
    referee_path: Path,
    max_plies: int,
    schema_version: int = 1,
) -> dict:
    """定跡あり vs なしの 1 対局（match_book 用）を実行して保存用レコード辞書を返す。"""
    gid = f'{nodes}-{opening["id"]}-{book_side}'
    started = time.monotonic()
    with ExitStack() as stack:
        referee = stack.enter_context(Referee([str(referee_path.resolve())]))
        players = {side: stack.enter_context(Player(engine_path, book_path if side == book_side else None))
                   for side in SIDES}

        def search(state, moves):
            side = state['side']
            result = players[side].search(moves, nodes)
            if result['book_hit'] and side != book_side:
                raise RuntimeError('Control player unexpectedly used a book')
            result.update(ply=len(moves) + 1, side=side, player='book' if side == book_side else 'no_book')
            return result, None

        game = play_game(referee, opening['moves'], max_plies, search)
    events = game.events
    hits = [e['ply'] for e in events if e['book_hit']]
    misses = [e['ply'] for e in events if e['player'] == 'book' and not e['book_hit']]
    first_miss = next((ply for ply in misses if hits and ply > hits[0]), None)
    exit_ply = next((ply for ply in misses if hits and ply > hits[-1]), None)
    return {'schema_version': schema_version, 'id': gid, 'opening_id': opening['id'],
            'group': opening['group'], 'opening_moves': opening['moves'], 'nodes_per_move': nodes,
            'book_side': book_side, 'book_score': game.score(book_side), 'terminal_reason': game.reason,
            'final_sfen': game.final['sfen'], 'plies': len(game.moves), 'moves': game.moves,
            'book_hit_plies': hits, 'first_book_miss_ply': first_miss,
            'permanent_exit_ply': exit_ply,
            'elapsed_seconds': round(time.monotonic() - started, 3), 'events': events}


def comparison_jobs_for(suite: dict, nodes: int, clock_pairs: int) -> list[dict]:
    """3 条件比較（current / candidate / none × nodes / clock）の対局ジョブ一覧を作る。"""
    jobs = []
    check_openings(suite['openings'])
    if any(o['group'] not in ('startpos', 'holdout') for o in suite['openings']):
        raise ValueError('Unknown opening group')
    clock_ids = {o['id'] for o in suite['openings'] if o['group'] == 'holdout'}
    clock_ids = set(sorted(clock_ids)[:clock_pairs])
    for mode in ('nodes', 'clock'):
        for opening in suite['openings']:
            if mode == 'clock' and opening['group'] != 'startpos' and opening['id'] not in clock_ids:
                continue
            for a, b in COMPARISON_PAIRS:
                for side in SIDES:
                    jobs.append({'id': f'{mode}-{a}-{b}-{opening["id"]}-{side}',
                                 'mode': mode, 'opening': opening, 'a': a, 'b': b, 'a_side': side,
                                 'nodes': nodes if mode == 'nodes' else None})
    return jobs


def play_book_comparison_game(
    *,
    job: dict,
    cpu: int | None,
    engine_path: Path,
    referee_path: Path,
    current_book: Path,
    candidate_book: Path,
    nodes: int,
    main_ms: int,
    byoyomi_ms: int,
    margin_ms: int,
    max_plies: int,
) -> dict:
    """3 条件定跡比較の 1 対局（compare_books 用）を実行して保存用レコード辞書を返す。"""
    opening = job['opening']
    remaining = {'b': main_ms, 'w': main_ms}
    paths = {'current': current_book, 'candidate': candidate_book, 'none': None}
    colors = {s: job['a'] if s == job['a_side'] else job['b'] for s in SIDES}
    timing = {'NetworkDelay': margin_ms, 'NetworkDelay2': margin_ms, 'MinimumThinkingTime': 0}
    with ExitStack() as stack:
        referee = stack.enter_context(Referee([str(referee_path.resolve())]))
        players = {s: stack.enter_context(Player(engine_path, paths[colors[s]], overrides=timing)) for s in SIDES}
        for player in players.values():
            if cpu is not None:
                os.sched_setaffinity(player.process.pid, {cpu})

        def search(state, moves):
            side = state['side']
            before = dict(remaining)
            command = f'go nodes {nodes}' if job['mode'] == 'nodes' else (
                f'go btime {remaining["b"]} wtime {remaining["w"]} byoyomi {byoyomi_ms}')
            deadline = (remaining[side] + byoyomi_ms) / 1000 + 1
            result = players[side].search_command(moves, command, timeout=120 if job['mode'] == 'nodes' else deadline,
                                                  watchdog=job['mode'] == 'clock')
            result.update(ply=len(moves) + 1, side=side, variant=colors[side], command=command)
            if job['mode'] == 'clock':
                remaining[side], spent, expired = charge_byoyomi_clock(remaining[side], result['elapsed_ms'], byoyomi_ms)
                result.update(clock_before_ms=before, clock_after_ms=dict(remaining), charged_ms=spent)
                if expired:
                    return result, 'time_forfeit'
            if colors[side] == 'none' and result['book_hit']:
                raise RuntimeError(f'{job["id"]}: unexpected book {result}')
            return result, None

        game = play_game(referee, opening['moves'], max_plies, search,
                         accept=lambda result: result.update(accepted=True),
                         forfeit=lambda result, failure: result.update(accepted=False), forfeits=('time_forfeit',))
    return {'schema_version': 1, **{k: v for k, v in job.items() if k != 'opening'},
            'opening_id': opening['id'], 'group': opening['group'], 'opening_moves': opening['moves'],
            'a_score': game.score(job['a_side']), 'plies': len(game.moves), 'moves': game.moves,
            'events': game.events, 'terminal_reason': game.reason, 'final_sfen': game.final['sfen'], 'cpu': cpu,
            'remaining_ms': remaining if job['mode'] == 'clock' else None}


def comparison_statistics(games: list[dict]) -> dict:
    """3 条件定跡比較のペア集計と各バリアントの定跡ヒット・消費時間統計を返す。"""
    games = sorted(games, key=lambda game: game['id'])
    pair_scores = pair_means(games, 'a_side', 'a_score', complete_only=True)
    counts = Counter(g['a_score'] for g in games)
    result = {'games': len(games), 'complete_pairs': len(pair_scores), 'a_wins': counts[1],
              'a_losses': counts[0], 'draws': counts[0.5],
              'a_score_rate': statistics.fmean(pair_scores) if pair_scores else None,
              'paired_bootstrap_95_percent_interval': paired_interval(pair_scores) if len(pair_scores) > 1 else None,
              'terminal_reasons': dict(Counter(g['terminal_reason'] for g in games)), 'variants': {}}
    for variant in sorted({e['variant'] for g in games for e in g['events']}):
        events = [e for g in games for e in g['events'] if e['variant'] == variant and e['accepted']]
        hits = [e for e in events if e['book_hit']]
        misses = [e for e in events if not e['book_hit']]
        exits, clocks = [], []
        for g in games:
            own = [e for e in g['events'] if e['variant'] == variant and e['accepted']]
            book = [e for e in own if e['book_hit']]
            after = next((e for e in own if book and not e['book_hit'] and e['ply'] > book[-1]['ply']), None)
            if after:
                exits.append(after['ply'])
            sample = next((e for e in own if e['ply'] >= 30 and 'clock_after_ms' in e), None)
            if sample:
                clocks.append(sample['clock_after_ms'][sample['side']])
        result['variants'][variant] = {
            'moves': len(events), 'book_hits': len(hits), 'last_hit_then_miss_games': len(exits),
            'median_exit_ply': statistics.median(exits) if exits else None,
            'mean_book_move_ms': statistics.fmean(e['elapsed_ms'] for e in hits) if hits else None,
            'mean_search_move_ms': statistics.fmean(e['elapsed_ms'] for e in misses) if misses else None,
            'total_book_ms': sum(e['elapsed_ms'] for e in hits),
            'total_search_ms': sum(e['elapsed_ms'] for e in misses),
            'median_remaining_ms_at_own_move_on_or_after_ply30': statistics.median(clocks) if clocks else None}
    return result


def run_paired_sprt_batches(
    *,
    configs: list[dict],
    openings: list[dict],
    workers: int,
    play_pair,
    sprt_args: tuple[float, float] | None,
    sprt_group: str,
    sprt_alpha: float,
    sprt_beta: float,
    sprt_min_pairs: int,
    sprt_path: Path,
) -> tuple[list[dict], dict[str, dict]]:
    """固定順のペアバッチを並列実行し、SPRT 指定時は完全バッチ単位で停止判定する。"""
    all_games, statuses = [], {}
    for config in configs:
        games = []
        for start in range(0, len(openings), workers):
            batch = [(o, config) for o in openings[start:start + workers]]
            completed = {job[0]['id']: result for job, result in parallel_jobs(batch, play_pair, workers)}
            for opening, _ in batch:
                games.extend(completed[opening['id']])
            if sprt_args:
                statuses[config['id']] = sprt_status(
                    games, sprt_group, *sprt_args, sprt_alpha, sprt_beta, sprt_min_pairs)
                write_json(sprt_path, statuses)
                if statuses[config['id']]['status'] != 'running':
                    break
        if sprt_args and statuses[config['id']]['status'] == 'running':
            statuses[config['id']]['status'] = 'inconclusive'
        all_games.extend(games)
    return all_games, statuses


__all__ = [
    'COMPARISON_PAIRS',
    'COMPARISON_VARIANTS',
    'Participant',
    'TimeControl',
    'available_physical_cores',
    'candidate_summary',
    'charge_byoyomi_clock',
    'comparison_jobs_for',
    'comparison_statistics',
    'play_book_comparison_game',
    'play_book_pair_game',
    'play_search_game',
    'run_paired_sprt_batches',
    'run_with_cpu_affinity',
]

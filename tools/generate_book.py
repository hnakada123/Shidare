#!/usr/bin/env python3
"""Build a self-generated DB2016 opening book by engine search and Minimax backpropagation.

No external game records (corpus) are required. Separate asymmetric narrow repertoire trees
for Black and White are grown from the initial position (plus optional weak-position
injections from match logs), backed up with cycle-safe Minimax retrograde analysis, and
merged into a single DB2016 book with reproducible provenance and audit reports.

Python standard library only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import hashlib
import json
from pathlib import Path
import queue
import sys

from shidare_tools.book import write_book
from shidare_tools.cli import positive
from shidare_tools.engines import Engine, Referee, replay
from shidare_tools.files import (atomic_write, code_fingerprint, connect_database, digest_file,
                                 read_json, write_json)
from shidare_tools.usi import (MATE_SCORE, MOVE, ResponseFailure, START_KEY, exact_by_depth,
                               is_book_hit, key, position_command, principal, search_record,
                               searchmoves)

SCHEMA_VERSION = 1
DEFAULT_FIRST_MOVES = ['2g2f']
DEFAULT_OPP_FIRST_MOVES = ['2g2f', '7g7f', '5g5f', '6g6f', '3g3f', '2h6h', '2h7h', '2h5h']
BASE_PROFILE = {
    'USI_OwnBook': 'false',
    'OwnBook': 'false',
    'USI_AnalyseMode': 'true',
    'USI_LimitStrength': 'false',
    'USI_Ponder': 'false',
    'BookFile': 'no_book',
    'ResignValue': '99999',
    'PvInterval': '0',
    'MaxMovesToDraw': '0',
    'EnteringKingRule': 'CSARule24',
}


def non_negative(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError('must be >= 0')
    return value


def parse_options(pairs):
    overrides = {}
    for item in pairs or ():
        if '=' not in item:
            raise ValueError(f'--option must be Name=Value: {item!r}')
        name, value = item.split('=', 1)
        overrides[name] = value
    return overrides


def engine_overrides(eval_file, threads, hash_mb, extra_options):
    overrides = dict(extra_options or {})
    if threads is not None:
        overrides['Threads'] = str(threads)
    if hash_mb is not None:
        overrides['Hash'] = str(hash_mb)
    if eval_file is not None:
        overrides['EvalFile'] = str(Path(eval_file).resolve())
    return overrides


def start_search_engine(executable, eval_file, threads, hash_mb, extra_options, multipv=1):
    profile = dict(BASE_PROFILE, MultiPV=str(multipv))
    if threads is not None:
        profile['Threads'] = str(threads)
    if hash_mb is not None:
        profile[('Hash', 'USI_Hash')] = str(hash_mb)
    overrides = dict(extra_options or {})
    if eval_file is not None:
        path = Path(eval_file).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'EvalFile not found: {path}')
        overrides['EvalFile'] = str(path)
    engine = Engine(executable, profile, overrides)
    if eval_file is not None:
        is_shidare = any(line.startswith('id name Shidare') for line in engine.identity)
        if is_shidare and not any('evaluation NNUE' in line for line in engine.ready_output):
            engine.close()
            raise RuntimeError(f'Shidare did not confirm NNUE load: {engine.ready_output}')
    return engine


def extract_multipv(lines, requested_k):
    """Return (depth, entries) from the deepest exact completed MultiPV iteration.

    entries is a list of dicts: {move, score, score_type, score_value, depth, nodes, pv}
    sorted by (-score, move).
    """
    depths = exact_by_depth(lines)
    chosen_depth = None
    chosen_infos = None
    if depths:
        full = [d for d, infos in depths.items() if len(infos) >= requested_k]
        if full:
            chosen_depth = max(full)
        else:
            max_count = max(len(infos) for infos in depths.values())
            chosen_depth = max(d for d, infos in depths.items() if len(infos) == max_count)
        chosen_infos = depths[chosen_depth]
    else:
        info = principal(lines)
        if info is None or not info.pv:
            return None, []
        chosen_depth = info.depth or 1
        chosen_infos = {info.pv[0]: info}

    entries = []
    for move, info in chosen_infos.items():
        rec = search_record(info)
        rec['move'] = move
        entries.append(rec)
    entries.sort(key=lambda e: (-e['score'], e['move']))
    return chosen_depth, entries


class EnginePool:
    """Thread-safe pool of persistent USI engine processes."""

    def __init__(self, count, executable, eval_file, threads, hash_mb, extra_options):
        self._queue: queue.Queue[tuple[Engine, int]] = queue.Queue()
        self._engines: list[Engine] = []
        self.identity: list[str] = []
        try:
            for _ in range(count):
                eng = start_search_engine(executable, eval_file, threads, hash_mb, extra_options, multipv=1)
                self._engines.append(eng)
                self._queue.put((eng, 1))
                if not self.identity:
                    self.identity = list(eng.identity)
        except BaseException:
            self.close()
            raise

    def search(self, history, nodes, multipv, restricted_moves=None, depth=None,
               clear_hash=False, timeout=600):
        eng, current_mpv = self._queue.get()
        try:
            if clear_hash:
                eng.send('usinewgame')
            if multipv != current_mpv:
                eng.send(f'setoption name MultiPV value {multipv}')
                eng.send('isready')
                eng.until('readyok', timeout=60)
                current_mpv = multipv
            cmd = f'go nodes {nodes}'
            if depth:
                cmd += f' depth {depth}'
            if restricted_moves:
                cmd += searchmoves(restricted_moves)
            result = eng.go(position_command(history), cmd, timeout=timeout)
            if result['failure']:
                raise ResponseFailure(result['failure'], result['lines'])
            if is_book_hit(result['lines']):
                raise RuntimeError('Search engine used an opening book while generating book')
            done_depth, entries = extract_multipv(result['lines'], multipv)
            return {'depth': done_depth or 0, 'entries': entries, 'bestmove': result['move'],
                    'elapsed_ms': result['elapsed_ms']}
        finally:
            self._queue.put((eng, current_mpv))

    def close(self):
        for eng in self._engines:
            try:
                eng.close()
            except Exception:
                pass
        self._engines.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def terminal_score_for_side(outcome, node_side, our_side):
    """Score from our_side's perspective for a terminal node."""
    if outcome == 'draw':
        return 0
    # Referee reports outcome from side-to-move (node_side) perspective.
    stm_score = MATE_SCORE if outcome == 'win' else -MATE_SCORE
    return stm_score if node_side == our_side else -stm_score


def to_our_perspective(score_stm, node_side, our_side):
    if score_stm is None:
        return None
    return score_stm if node_side == our_side else -score_stm


def load_graph(db):
    nodes = {}
    for row in db.execute(
        '''SELECT key, sfen, history, ply, side, in_black, in_white, pinned, outcome,
                  eval_score, eval_depth, eval_nodes, eval_multipv, eval_pv,
                  minimax_black, minimax_white, minimax_depth_black, minimax_depth_white
           FROM nodes'''
    ):
        nodes[row[0]] = {
            'key': row[0], 'sfen': row[1], 'history': json.loads(row[2]),
            'ply': row[3], 'side': row[4],
            'in_black': bool(row[5]), 'in_white': bool(row[6]),
            'pinned': bool(row[7]), 'outcome': row[8],
            'eval_score': row[9], 'eval_depth': row[10], 'eval_nodes': row[11],
            'eval_multipv': row[12], 'eval_pv': json.loads(row[13]) if row[13] else [],
            'minimax_black': row[14], 'minimax_white': row[15],
            'minimax_depth_black': row[16], 'minimax_depth_white': row[17],
        }
    edges = defaultdict(list)
    for row in db.execute(
        '''SELECT parent_key, move, child_key, score, depth, nodes, pv,
                  expanded_black, expanded_white, injected
           FROM edges ORDER BY parent_key, move'''
    ):
        edges[row[0]].append({
            'parent_key': row[0], 'move': row[1], 'child_key': row[2],
            'score': row[3], 'depth': row[4], 'nodes': row[5],
            'pv': json.loads(row[6]) if row[6] else [],
            'expanded_black': bool(row[7]), 'expanded_white': bool(row[8]),
            'injected': bool(row[9]),
        })
    return nodes, edges


def active_dag_edges(nodes, edges, our_side):
    """Return (reachable_nodes, dag_edges, cycle_edges) for one repertoire tree.

    Traverses only edges expanded in `our_side`'s tree from START_KEY, removing
    DFS back-edges so transposition merges (DAG) are preserved while cycles are
    strictly excluded.
    """
    exp_field = 'expanded_black' if our_side == 'b' else 'expanded_white'
    if START_KEY not in nodes:
        return set(), defaultdict(list), set()

    reachable = set()
    dag = defaultdict(list)
    cycle_edges = set()
    state = {}  # key -> 1 (visiting), 2 (done)

    # Iterative DFS for deterministic order and no recursion limit issues.
    def outgoing(u):
        result = [e for e in edges.get(u, ()) if e[exp_field] and e['child_key'] in nodes]
        # Visit higher-scored / deterministic moves first so main lines stay intact if a cycle meets them.
        result.sort(key=lambda e: (-(e['score'] if e['score'] is not None else -10**9), e['move']))
        return result

    stack = [(START_KEY, iter(outgoing(START_KEY)))]
    state[START_KEY] = 1
    reachable.add(START_KEY)
    while stack:
        u, it = stack[-1]
        try:
            edge = next(it)
        except StopIteration:
            state[u] = 2
            stack.pop()
            continue
        v = edge['child_key']
        st = state.get(v, 0)
        if st == 1:
            cycle_edges.add((u, edge['move']))
            continue
        dag[u].append(edge)
        if st == 0:
            state[v] = 1
            reachable.add(v)
            stack.append((v, iter(outgoing(v))))

    return reachable, dag, cycle_edges


def compute_minimax(nodes, edges, our_side):
    """Compute cycle-safe Minimax scores (from `our_side`'s perspective) on the DAG.

    Returns a dict:
      values: {key: int | None}       # our_side perspective score
      depths: {key: int}              # effective backed-up search depth
      best_edge: {key: edge | None}   # chosen edge for Minimax value
      subtree_size: {key: int}        # count of evaluated nodes in reachable subtree
      reachable: set[str]
      dag: dict[str, list[dict]]
      cycle_edges: set[tuple[str, str]]
    """
    reachable, dag, cycle_edges = active_dag_edges(nodes, edges, our_side)
    if not reachable:
        return {'values': {}, 'depths': {}, 'best_edge': {}, 'subtree_size': {},
                'reachable': set(), 'dag': dag, 'cycle_edges': cycle_edges}

    # Topological order (Kahn's algorithm) on the cycle-free subgraph.
    indegree = {u: 0 for u in reachable}
    for u in reachable:
        for e in dag.get(u, ()):
            indegree[e['child_key']] += 1
    q = deque(sorted(u for u, deg in indegree.items() if deg == 0))
    topo = []
    while q:
        u = q.popleft()
        topo.append(u)
        for e in dag.get(u, ()):
            v = e['child_key']
            indegree[v] -= 1
            if indegree[v] == 0:
                q.append(v)

    values = {}
    depths = {}
    best_edge = {}
    subtree_size = {}

    for u in reversed(topo):
        node = nodes[u]
        if node['outcome'] != 'none':
            values[u] = terminal_score_for_side(node['outcome'], node['side'], our_side)
            depths[u] = max(node['eval_depth'], 1)
            best_edge[u] = None
            subtree_size[u] = 1
            continue

        child_candidates = []
        size = 1 if node['eval_score'] is not None else 0
        for e in dag.get(u, ()):
            v = e['child_key']
            size += subtree_size.get(v, 0)
            if values.get(v) is not None:
                child_candidates.append((values[v], depths.get(v, 0) + 1, e))
            elif e['score'] is not None:
                # Expanded child not yet independently evaluated: use parent's MultiPV score as interim leaf.
                child_candidates.append((to_our_perspective(e['score'], node['side'], our_side),
                                         e['depth'], e))

        subtree_size[u] = max(size, 1)

        if not child_candidates:
            values[u] = to_our_perspective(node['eval_score'], node['side'], our_side)
            depths[u] = node['eval_depth']
            best_edge[u] = None
            continue

        if node['side'] == our_side:
            # Our turn: maximize our_side's score (tie-break: deeper, then lexicographical move).
            val, dep, chosen = min(child_candidates, key=lambda t: (-t[0], -t[1], t[2]['move']))
        else:
            # Opponent turn: minimize our_side's score.
            val, dep, chosen = min(child_candidates, key=lambda t: (t[0], -t[1], t[2]['move']))

        values[u] = val
        depths[u] = dep
        best_edge[u] = chosen

    return {'values': values, 'depths': depths, 'best_edge': best_edge,
            'subtree_size': subtree_size, 'reachable': reachable,
            'dag': dag, 'cycle_edges': cycle_edges}


def persist_minimax(db, nodes, edges, sides):
    results = {}
    for our_side in sides:
        res = compute_minimax(nodes, edges, our_side)
        results[our_side] = res
        val_col = 'minimax_black' if our_side == 'b' else 'minimax_white'
        dep_col = 'minimax_depth_black' if our_side == 'b' else 'minimax_depth_white'
        db.execute(f'UPDATE nodes SET {val_col}=NULL, {dep_col}=0')
        updates = [(res['values'].get(u), res['depths'].get(u, 0), u) for u in res['reachable']]
        db.executemany(f'UPDATE nodes SET {val_col}=?, {dep_col}=? WHERE key=?', updates)
    db.commit()
    return results


def pv_line(minimax_result, start_key=START_KEY, limit=80):
    line = []
    cur = start_key
    seen = {cur}
    for _ in range(limit):
        edge = minimax_result['best_edge'].get(cur)
        if edge is None:
            break
        line.append(edge['move'])
        nxt = edge['child_key']
        if nxt in seen:
            break
        seen.add(nxt)
        cur = nxt
    return line


def principal_path_keys(minimax_result, limit=80):
    keys = set()
    cur = START_KEY
    for _ in range(limit):
        if cur in keys or cur not in minimax_result['reachable']:
            break
        keys.add(cur)
        edge = minimax_result['best_edge'].get(cur)
        if edge is None:
            break
        cur = edge['child_key']
    return keys


def select_frontier(nodes, edges, sides, minimax_results, max_ply, prune_advantage, batch_size,
                    ply_penalty=15):
    """Select the highest-priority nodes to evaluate/expand next across active sides.

    Returns list of (key, active_sides_for_key, priority_tuple).
    """
    candidates = {}

    for our_side in sides:
        res = minimax_results[our_side]
        dag = res['dag']
        pv_keys = principal_path_keys(res)

        # Compute cumulative opponent loss from START_KEY along active DAG.
        # Lower cumulative loss = opponent played near-best moves to reach this position.
        opp_loss = {START_KEY: 0}
        queue_bfs = deque([START_KEY])
        while queue_bfs:
            u = queue_bfs.popleft()
            node = nodes[u]
            out = dag.get(u, ())
            if not out:
                continue
            best_child_score = None
            if node['side'] != our_side:
                scored = [e['score'] for e in out if e['score'] is not None]
                best_child_score = max(scored) if scored else None
            for e in out:
                v = e['child_key']
                step_loss = 0
                if node['side'] != our_side and best_child_score is not None and e['score'] is not None:
                    step_loss = max(0, best_child_score - e['score'])
                cand_loss = opp_loss[u] + step_loss
                if v not in opp_loss or cand_loss < opp_loss[v]:
                    opp_loss[v] = cand_loss
                    queue_bfs.append(v)

        for u in res['reachable']:
            node = nodes[u]
            if node['outcome'] != 'none':
                continue
            has_children = bool(dag.get(u))
            needs_eval = node['eval_nodes'] == 0
            # Already evaluated at max_ply -> finished leaf.
            if node['ply'] >= max_ply and not needs_eval and not node['pinned']:
                continue
            # Already expanded in this tree -> not a frontier node (unless unevaluated or pinned).
            if has_children and not needs_eval and not node['pinned']:
                continue
            # If this node was already evaluated, check whether it was intentionally pruned
            # (opponent already blundered past prune_advantage) unless pinned.
            if not needs_eval and not node['pinned'] and node['side'] != our_side:
                our_eval = to_our_perspective(node['eval_score'], node['side'], our_side)
                if our_eval is not None and our_eval >= prune_advantage:
                    continue

            tier = 0 if node['pinned'] else (1 if u in pv_keys else 2)
            # Evaluate unevaluated nodes before expanding deeper leaves at same tier.
            priority = (tier, opp_loss.get(u, 10**6) + node['ply'] * ply_penalty,
                        node['ply'], 0 if needs_eval else 1, u)
            prev = candidates.get(u)
            if prev is None:
                candidates[u] = [our_side, priority, {our_side}]
            else:
                prev[2].add(our_side)
                if priority < prev[1]:
                    prev[0] = our_side
                    prev[1] = priority

    ranked = sorted(((u, sorted(info[2]), info[1]) for u, info in candidates.items()),
                    key=lambda item: item[2])
    return ranked[:batch_size]


def find_holes(nodes, edges, sides, minimax_results, black_floor, white_floor, first_moves=None):
    """Detect OUR nodes where Minimax value dropped below floor or below an unexpanded sibling."""
    holes = []
    allowed_first = set(first_moves) if first_moves else None
    for our_side in sides:
        res = minimax_results[our_side]
        exp_field = 'expanded_black' if our_side == 'b' else 'expanded_white'
        floor = black_floor if our_side == 'b' else white_floor
        pv_keys = principal_path_keys(res)

        for u in res['reachable']:
            node = nodes[u]
            if node['outcome'] != 'none' or node['side'] != our_side:
                continue
            mm = res['values'].get(u)
            if mm is None:
                continue
            unexpanded = [e for e in edges.get(u, ())
                          if not e[exp_field] and e['score'] is not None
                          and not (u == START_KEY and our_side == 'b' and allowed_first
                                   and e['move'] not in allowed_first)]
            best_alt = max(unexpanded, key=lambda e: e['score'], default=None)
            alt_better = best_alt is not None and best_alt['score'] > mm
            below_floor = mm < floor
            if alt_better or below_floor:
                reason = []
                if alt_better:
                    reason.append(f"alt {best_alt['move']}({best_alt['score']}) > minimax({mm})")
                if below_floor:
                    reason.append(f"minimax({mm}) < floor({floor})")
                holes.append({
                    'key': u, 'our_side': our_side, 'ply': node['ply'],
                    'minimax': mm, 'on_pv': u in pv_keys,
                    'best_alt': best_alt['move'] if alt_better else None,
                    'best_alt_score': best_alt['score'] if alt_better else None,
                    'reason': '; '.join(reason),
                })

    holes.sort(key=lambda h: (0 if h['on_pv'] else 1, h['minimax'], h['ply'], h['key']))
    return holes


def ensure_child_node(db, referee, parent_node, move, our_side, mark_pinned=False):
    history = parent_node['history'] + [move]
    state = referee.state(position_command(history))
    child_sfen = state['sfen']
    child_key = key(child_sfen)
    child_side = 'b' if state['side'] == 'b' else 'w'
    child_ply = len(history)
    outcome = state['outcome']

    row = db.execute('SELECT history, ply, in_black, in_white, pinned FROM nodes WHERE key=?',
                     (child_key,)).fetchone()
    if row is None:
        db.execute(
            '''INSERT INTO nodes
               (key, sfen, history, ply, side, in_black, in_white, pinned, outcome)
               VALUES (?,?,?,?,?,?,?,?,?)''',
            (child_key, child_sfen, json.dumps(history), child_ply, child_side,
             int(our_side == 'b'), int(our_side == 'w'), int(mark_pinned), outcome)
        )
    else:
        old_ply, in_b, in_w, old_pin = row[1], row[2], row[3], row[4]
        new_in_b = in_b or int(our_side == 'b')
        new_in_w = in_w or int(our_side == 'w')
        new_pin = old_pin or int(mark_pinned)
        if child_ply < old_ply:
            db.execute(
                '''UPDATE nodes SET sfen=?, history=?, ply=?, in_black=?, in_white=?,
                   pinned=?, outcome=? WHERE key=?''',
                (child_sfen, json.dumps(history), child_ply, new_in_b, new_in_w,
                 new_pin, outcome, child_key)
            )
        else:
            db.execute(
                'UPDATE nodes SET in_black=?, in_white=?, pinned=?, outcome=? WHERE key=?',
                (new_in_b, new_in_w, new_pin, outcome, child_key)
            )
    return child_key, outcome


def upsert_edge(db, parent_key, move, child_key, score, depth, nodes_count, pv,
                expand_black=False, expand_white=False, injected=False):
    row = db.execute(
        '''SELECT score, depth, nodes, pv, expanded_black, expanded_white, injected
           FROM edges WHERE parent_key=? AND move=?''',
        (parent_key, move)
    ).fetchone()
    if row is None:
        db.execute(
            '''INSERT INTO edges
               (parent_key, move, child_key, score, depth, nodes, pv,
                expanded_black, expanded_white, injected)
               VALUES (?,?,?,?,?,?,?,?,?,?)''',
            (parent_key, move, child_key, score, depth, nodes_count, json.dumps(pv or []),
             int(expand_black), int(expand_white), int(injected))
        )
    else:
        old_score, old_depth, old_nodes, old_pv, old_eb, old_ew, old_inj = row
        # Keep the deeper / higher-node search evaluation for this edge.
        if score is not None and (old_score is None or nodes_count >= old_nodes or depth > old_depth):
            use_score, use_depth, use_nodes, use_pv = score, depth, nodes_count, json.dumps(pv or [])
        else:
            use_score, use_depth, use_nodes, use_pv = old_score, old_depth, old_nodes, old_pv
        db.execute(
            '''UPDATE edges SET child_key=?, score=?, depth=?, nodes=?, pv=?,
               expanded_black=?, expanded_white=?, injected=?
               WHERE parent_key=? AND move=?''',
            (child_key, use_score, use_depth, use_nodes, use_pv,
             old_eb or int(expand_black), old_ew or int(expand_white),
             old_inj or int(injected), parent_key, move)
        )


def parse_sides(text):
    if text == 'both':
        return ['b', 'w']
    if text == 'black':
        return ['b']
    if text == 'white':
        return ['w']
    raise ValueError(f'Unsupported side: {text!r}')


def read_metadata(db):
    meta = {k: json.loads(v) for k, v in db.execute('SELECT key, value FROM metadata')}
    if meta.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(f"Unsupported work DB schema_version: {meta.get('schema_version')}")
    return meta


def verify_engine_matches(meta, executable, eval_file, allow_change=False):
    eng_sha = digest_file(executable)
    eval_sha = digest_file(eval_file) if eval_file else None
    if not allow_change:
        if meta['engine_sha256'] != eng_sha:
            raise ValueError('Engine binary differs from work DB metadata (use --allow-engine-change to override)')
        if meta['eval_sha256'] != eval_sha:
            raise ValueError('EvalFile differs from work DB metadata (use --allow-engine-change to override)')
    return eng_sha, eval_sha


def cmd_init(args):
    if args.work_db.exists():
        raise ValueError(f'Work DB already exists: {args.work_db}')
    sides = parse_sides(args.sides)
    extra_options = parse_options(args.option)
    engine_path = args.engine.resolve()
    eval_path = args.eval_file.resolve() if args.eval_file else None
    if not engine_path.is_file():
        raise FileNotFoundError(f'Engine not found: {engine_path}')
    if eval_path and not eval_path.is_file():
        raise FileNotFoundError(f'EvalFile not found: {eval_path}')

    # Validate engine startup and NNUE loading immediately.
    with start_search_engine(engine_path, eval_path, threads=1, hash_mb=16,
                             extra_options=extra_options, multipv=1) as eng:
        identity = list(eng.identity)
        ready_output = list(eng.ready_output)

    with Referee([str(args.referee.resolve())]) as ref:
        root_state = ref.state('position startpos')
        if key(root_state['sfen']) != START_KEY:
            raise RuntimeError(f"Unexpected startpos SFEN: {root_state['sfen']}")
        for move in args.first_moves:
            if move not in root_state['legal']:
                raise ValueError(f'Illegal --first-moves entry: {move}')
        for move in args.opp_first_moves:
            if move not in root_state['legal']:
                raise ValueError(f'Illegal --opp-first-moves entry: {move}')

    args.work_db.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.work_db.with_suffix('.init.sqlite')
    if temporary.exists():
        temporary.unlink()

    metadata = {
        'schema_version': SCHEMA_VERSION,
        'source_type': 'self-search',
        'created_on': date.today().isoformat(),
        'sides': sides,
        'max_ply': args.max_ply,
        'first_moves': list(args.first_moves),
        'opp_first_moves': list(args.opp_first_moves),
        'engine_path': str(engine_path),
        'engine_sha256': digest_file(engine_path),
        'engine_identity': identity,
        'eval_file': str(eval_path) if eval_path else None,
        'eval_sha256': digest_file(eval_path) if eval_path else None,
        'eval_loaded_lines': [line for line in ready_output if 'evaluation ' in line],
        'extra_options': extra_options,
        'referee_sha256': digest_file(args.referee),
        'total_searches': 0,
    }

    with connect_database(temporary) as db:
        db.executescript('''
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE nodes (
                key TEXT PRIMARY KEY,
                sfen TEXT NOT NULL,
                history TEXT NOT NULL,
                ply INTEGER NOT NULL,
                side TEXT NOT NULL,
                in_black INTEGER NOT NULL DEFAULT 0,
                in_white INTEGER NOT NULL DEFAULT 0,
                pinned INTEGER NOT NULL DEFAULT 0,
                outcome TEXT NOT NULL DEFAULT 'none',
                eval_score INTEGER,
                eval_depth INTEGER NOT NULL DEFAULT 0,
                eval_nodes INTEGER NOT NULL DEFAULT 0,
                eval_multipv INTEGER NOT NULL DEFAULT 0,
                eval_pv TEXT,
                minimax_black INTEGER,
                minimax_white INTEGER,
                minimax_depth_black INTEGER NOT NULL DEFAULT 0,
                minimax_depth_white INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE edges (
                parent_key TEXT NOT NULL,
                move TEXT NOT NULL,
                child_key TEXT NOT NULL,
                score INTEGER,
                depth INTEGER NOT NULL DEFAULT 0,
                nodes INTEGER NOT NULL DEFAULT 0,
                pv TEXT,
                expanded_black INTEGER NOT NULL DEFAULT 0,
                expanded_white INTEGER NOT NULL DEFAULT 0,
                injected INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (parent_key, move)
            );
            CREATE INDEX idx_edges_child ON edges(child_key);
        ''')
        db.executemany('INSERT INTO metadata VALUES (?,?)',
                       [(k, json.dumps(v, ensure_ascii=False)) for k, v in metadata.items()])
        db.execute(
            '''INSERT INTO nodes (key, sfen, history, ply, side, in_black, in_white, pinned, outcome)
               VALUES (?,?,?,?,?,?,?,?,?)''',
            (START_KEY, root_state['sfen'], '[]', 0, 'b',
             int('b' in sides), int('w' in sides), 0, 'none')
        )

    temporary.replace(args.work_db)
    print(json.dumps({
        'work_db': str(args.work_db), 'sides': sides, 'max_ply': args.max_ply,
        'first_moves': args.first_moves, 'engine_identity': identity,
        'eval_loaded': metadata['eval_loaded_lines'],
    }, ensure_ascii=False, indent=2))


def apply_search_result(db, referee, node, active_sides, result, search_nodes, search_multipv,
                        meta, args):
    entries = result['entries']
    if not entries:
        raise RuntimeError(f"Engine returned no exact search score at {node['sfen']}")
    best = entries[0]
    new_children = 0

    # Update node evaluation if this search is at least as deep/budgeted.
    if search_nodes >= node['eval_nodes'] or result['depth'] > node['eval_depth']:
        db.execute(
            '''UPDATE nodes SET eval_score=?, eval_depth=?, eval_nodes=?, eval_multipv=?, eval_pv=?
               WHERE key=?''',
            (best['score'], result['depth'], search_nodes, search_multipv,
             json.dumps(best['pv']), node['key'])
        )

    can_expand = node['ply'] < meta['max_ply']
    for our_side in active_sides:
        is_our_turn = (node['side'] == our_side)
        selected_moves = []

        if can_expand:
            if is_our_turn:
                candidates = entries
                if node['key'] == START_KEY and our_side == 'b' and meta['first_moves']:
                    allowed = set(meta['first_moves'])
                    candidates = [e for e in entries if e['move'] in allowed]
                selected_moves = [e['move'] for e in candidates[:args.our_branching]]
            else:
                our_eval = to_our_perspective(best['score'], node['side'], our_side)
                pruned = (not node['pinned'] and our_eval is not None
                          and our_eval >= args.prune_advantage)
                if not pruned:
                    margin = args.early_opp_margin if node['ply'] <= args.early_ply else args.opp_margin
                    selected_moves = [e['move'] for e in entries
                                      if e['score'] >= best['score'] - margin][:args.opp_branching]
                    if node['key'] == START_KEY and our_side == 'w':
                        for m in meta.get('opp_first_moves', ()):
                            if m not in selected_moves:
                                selected_moves.append(m)

        selected_set = set(selected_moves)
        entry_by_move = {e['move']: e for e in entries}

        # Store all MultiPV edges (even unexpanded ones) so `deepen` can switch to alternatives later.
        for move in list(entry_by_move) + [m for m in selected_moves if m not in entry_by_move]:
            e = entry_by_move.get(move)
            expand_this = move in selected_set
            # Create child node only if expanded (or already existing) to keep DB lean.
            if expand_this:
                child_key, _ = ensure_child_node(db, referee, node, move, our_side, mark_pinned=False)
                new_children += 1
            else:
                state = referee.state(position_command(node['history'] + [move]))
                child_key = key(state['sfen'])
            upsert_edge(
                db, node['key'], move, child_key,
                score=e['score'] if e else None,
                depth=e['depth'] if e else 0,
                nodes_count=search_nodes if e else 0,
                pv=e['pv'] if e else [],
                expand_black=(expand_this and our_side == 'b'),
                expand_white=(expand_this and our_side == 'w'),
                injected=False,
            )

    # Clear pinned flag once the node has been evaluated and expanded.
    if node['pinned']:
        db.execute('UPDATE nodes SET pinned=0 WHERE key=?', (node['key'],))
    return new_children


def cmd_expand(args):
    if not args.work_db.is_file():
        raise FileNotFoundError(f'Work DB not found: {args.work_db}')
    extra_options = parse_options(args.option)

    with connect_database(args.work_db) as db:
        meta = read_metadata(db)
        engine_path = (args.engine or Path(meta['engine_path'])).resolve()
        eval_path = args.eval_file.resolve() if args.eval_file else (
            Path(meta['eval_file']).resolve() if meta.get('eval_file') else None)
        verify_engine_matches(meta, engine_path, eval_path, allow_change=args.allow_engine_change)
        sides = parse_sides(args.sides) if args.sides else list(meta['sides'])
        max_ply = meta['max_ply']

        completed = 0
        batch_size = args.batch_size or max(args.workers * 4, 4)

        with EnginePool(args.workers, engine_path, eval_path, args.threads, args.hash,
                        extra_options) as pool, \
                Referee([str(args.referee.resolve())]) as ref:
            nodes, edges = load_graph(db)
            mm = persist_minimax(db, nodes, edges, sides)

            while completed < args.budget_searches:
                if args.max_positions and len(nodes) >= args.max_positions:
                    print(f'reached --max-positions {args.max_positions}', flush=True)
                    break

                remaining = args.budget_searches - completed
                frontier = select_frontier(
                    nodes, edges, sides, mm, max_ply, args.prune_advantage,
                    min(batch_size, remaining), ply_penalty=args.ply_penalty
                )
                if not frontier:
                    print('no remaining frontier nodes', flush=True)
                    break

                tasks = []
                for u, active_sides, _ in frontier:
                    node = nodes[u]
                    any_our = any(node['side'] == s for s in active_sides)
                    any_opp = any(node['side'] != s for s in active_sides)
                    search_nodes = max(args.our_nodes if any_our else 0,
                                       args.opp_nodes if any_opp else 0)
                    mpv = max(args.our_multipv if any_our else 1,
                              args.opp_multipv if any_opp else 1)
                    restricted = None
                    if (u == START_KEY and active_sides == ['b'] and meta['first_moves']
                            and len(meta['first_moves']) >= 1):
                        restricted = list(meta['first_moves'])
                        mpv = min(mpv, len(restricted))
                    tasks.append((u, active_sides, node, search_nodes, mpv, restricted))

                with ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures = {
                        executor.submit(
                            pool.search, node['history'], s_nodes, mpv,
                            restricted_moves=restricted, depth=args.depth,
                            clear_hash=args.clear_hash, timeout=args.timeout
                        ): (u, active_sides, node, s_nodes, mpv)
                        for u, active_sides, node, s_nodes, mpv, restricted in tasks
                    }
                    try:
                        for future in as_completed(futures):
                            u, active_sides, node, s_nodes, mpv = futures[future]
                            result = future.result()
                            # When Black startpos is restricted to --first-moves, make sure
                            # every configured first move is scored even if White's MultiPV omitted it.
                            if u == START_KEY and 'b' in active_sides and meta['first_moves']:
                                present = {e['move'] for e in result['entries']}
                                missing = [m for m in meta['first_moves'] if m not in present]
                                if missing:
                                    extra = pool.search(
                                        node['history'], args.our_nodes, len(missing),
                                        restricted_moves=missing, depth=args.depth,
                                        clear_hash=args.clear_hash, timeout=args.timeout
                                    )
                                    merged = {e['move']: e for e in result['entries']}
                                    for e in extra['entries']:
                                        merged.setdefault(e['move'], e)
                                    result['entries'] = sorted(
                                        merged.values(), key=lambda e: (-e['score'], e['move']))
                            apply_search_result(db, ref, node, active_sides, result,
                                                s_nodes, mpv, meta, args)
                            completed += 1
                    except BaseException:
                        for f in futures:
                            f.cancel()
                        db.commit()
                        raise

                meta['total_searches'] = meta.get('total_searches', 0) + len(tasks)
                db.execute("INSERT OR REPLACE INTO metadata VALUES ('total_searches', ?)",
                           (json.dumps(meta['total_searches']),))
                db.commit()

                nodes, edges = load_graph(db)
                mm = persist_minimax(db, nodes, edges, sides)
                summary = {s: mm[s]['values'].get(START_KEY) for s in sides}
                print(f'expand {completed}/{args.budget_searches}: nodes={len(nodes)}, root_minimax={summary}',
                      flush=True)


def cmd_deepen(args):
    """Re-search holes (weak OUR branches) and principal leaves with a larger node budget."""
    if not args.work_db.is_file():
        raise FileNotFoundError(f'Work DB not found: {args.work_db}')
    extra_options = parse_options(args.option)

    with connect_database(args.work_db) as db:
        meta = read_metadata(db)
        engine_path = (args.engine or Path(meta['engine_path'])).resolve()
        eval_path = args.eval_file.resolve() if args.eval_file else (
            Path(meta['eval_file']).resolve() if meta.get('eval_file') else None)
        verify_engine_matches(meta, engine_path, eval_path, allow_change=args.allow_engine_change)
        sides = parse_sides(args.sides) if args.sides else list(meta['sides'])

        nodes, edges = load_graph(db)
        mm = persist_minimax(db, nodes, edges, sides)
        before = {s: mm[s]['values'].get(START_KEY) for s in sides}

        holes = find_holes(nodes, edges, sides, mm, args.black_floor, args.white_floor,
                           first_moves=meta.get('first_moves'))
        targets = []
        seen = set()

        # 1. Holes first: expand better unexpanded alternative OR re-search OUR node deeply.
        for h in holes:
            if h['key'] in seen:
                continue
            seen.add(h['key'])
            targets.append((h['key'], h['our_side'], 'hole', h))
            if len(targets) >= args.max_targets:
                break

        # 2. Also deepen principal-variation leaves if capacity remains.
        if len(targets) < args.max_targets:
            for our_side in sides:
                for u in principal_path_keys(mm[our_side]):
                    if u in seen:
                        continue
                    node = nodes[u]
                    if node['outcome'] != 'none':
                        continue
                    if not mm[our_side]['dag'].get(u) and node['eval_nodes'] < args.nodes:
                        seen.add(u)
                        targets.append((u, our_side, 'pv_leaf', None))
                        if len(targets) >= args.max_targets:
                            break

        if not targets:
            print(json.dumps({'deepened': 0, 'root_minimax': before}, indent=2))
            return

        with EnginePool(args.workers, engine_path, eval_path, args.threads, args.hash,
                        extra_options) as pool, \
                Referee([str(args.referee.resolve())]) as ref:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {}
                for u, our_side, kind, hole in targets:
                    node = nodes[u]
                    mpv = args.multipv if kind == 'hole' else 1
                    restricted = None
                    if u == START_KEY and our_side == 'b' and meta['first_moves']:
                        restricted = list(meta['first_moves'])
                        mpv = min(mpv, len(restricted))
                    fut = executor.submit(
                        pool.search, node['history'], args.nodes, mpv,
                        restricted_moves=restricted, depth=args.depth,
                        clear_hash=args.clear_hash, timeout=args.timeout
                    )
                    futures[fut] = (u, our_side, kind, hole, mpv)

                try:
                    for future in as_completed(futures):
                        u, our_side, kind, hole, mpv = futures[future]
                        result = future.result()
                        entries = result['entries']
                        if not entries:
                            continue
                        node = nodes[u]
                        best = entries[0]
                        if args.nodes >= node['eval_nodes'] or result['depth'] > node['eval_depth']:
                            db.execute(
                                '''UPDATE nodes SET eval_score=?, eval_depth=?, eval_nodes=?,
                                   eval_multipv=?, eval_pv=? WHERE key=?''',
                                (best['score'], result['depth'], args.nodes, mpv,
                                 json.dumps(best['pv']), u)
                            )
                        if kind == 'hole' and node['ply'] < meta['max_ply']:
                            exp_field = 'expanded_black' if our_side == 'b' else 'expanded_white'
                            already = {e['move'] for e in edges.get(u, ()) if e[exp_field]}
                            # Activate the strongest newly discovered or unexpanded alternative move.
                            for e in entries:
                                referee_child_state = ref.state(position_command(node['history'] + [e['move']]))
                                ck = key(referee_child_state['sfen'])
                                upsert_edge(
                                    db, u, e['move'], ck, e['score'], e['depth'], args.nodes, e['pv'],
                                    expand_black=False, expand_white=False, injected=False
                                )
                            alt_to_activate = next((e for e in entries if e['move'] not in already), None)
                            if alt_to_activate is not None and (
                                    hole is None or alt_to_activate['score'] > hole['minimax']):
                                ck, _ = ensure_child_node(db, ref, node, alt_to_activate['move'],
                                                          our_side, mark_pinned=True)
                                upsert_edge(
                                    db, u, alt_to_activate['move'], ck,
                                    alt_to_activate['score'], alt_to_activate['depth'],
                                    args.nodes, alt_to_activate['pv'],
                                    expand_black=(our_side == 'b'),
                                    expand_white=(our_side == 'w'),
                                    injected=False,
                                )
                except BaseException:
                    for f in futures:
                        f.cancel()
                    db.commit()
                    raise

            meta['total_searches'] = meta.get('total_searches', 0) + len(targets)
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('total_searches', ?)",
                       (json.dumps(meta['total_searches']),))
            db.commit()

        nodes, edges = load_graph(db)
        mm = persist_minimax(db, nodes, edges, sides)
        after = {s: mm[s]['values'].get(START_KEY) for s in sides}
        print(json.dumps({'deepened': len(targets), 'before': before, 'after': after},
                         ensure_ascii=False, indent=2))


def extract_move_sequences(path):
    """Read USI move sequences from match JSON or line-oriented USI text files."""
    text = path.read_text(encoding='utf-8').strip()
    if not text:
        return []
    if path.suffix.lower() == '.json' or text.startswith(('{', '[')):
        data = json.loads(text)
        sequences = []
        if isinstance(data, dict):
            if isinstance(data.get('moves'), list):
                sequences.append(data['moves'])
            for item in data.get('games', ()):
                if isinstance(item, dict) and isinstance(item.get('moves'), list):
                    sequences.append(item['moves'])
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and isinstance(item.get('moves'), list):
                    sequences.append(item['moves'])
                elif isinstance(item, list):
                    sequences.append(item)
        return sequences

    sequences = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('position startpos moves '):
            line = line[len('position startpos moves '):]
        moves = line.split()
        if moves and all(MOVE.fullmatch(m) for m in moves):
            sequences.append(moves)
        else:
            raise ValueError(f'Invalid USI move line in {path}: {raw!r}')
    return sequences


def cmd_inject(args):
    """Inject opening move sequences (e.g. from external match tests) as pinned positions.

    Only move sequences are imported; external scores are never copied. Subsequent
    `expand` / `deepen` runs let Shidare solve these positions with its own NNUE search.
    """
    if not args.work_db.is_file():
        raise FileNotFoundError(f'Work DB not found: {args.work_db}')

    sequences = []
    for path in args.input:
        sequences.extend(extract_move_sequences(path))
    if not sequences:
        raise ValueError('No move sequences found in input files')

    with connect_database(args.work_db) as db, Referee([str(args.referee.resolve())]) as ref:
        meta = read_metadata(db)
        sides = parse_sides(args.sides) if args.sides else list(meta['sides'])
        limit_ply = min(args.max_ply or meta['max_ply'], meta['max_ply'])

        injected_nodes = 0
        injected_edges = 0
        first_moves_set = set(meta.get('first_moves') or ())
        for seq in sequences:
            clipped = seq[:limit_ply]
            if not clipped:
                continue
            states = list(replay(ref, 'position startpos', clipped, label='Injected game'))
            for our_side in sides:
                # Do not pollute Black's narrow repertoire with games starting outside --first-moves.
                if our_side == 'b' and first_moves_set and clipped[0] not in first_moves_set:
                    continue
                for ply, move in enumerate(clipped):
                    parent_state = states[ply]
                    child_state = states[ply + 1]
                    parent_key = key(parent_state['sfen'])
                    child_key = key(child_state['sfen'])
                    parent_history = clipped[:ply]
                    parent_node = {'key': parent_key, 'history': parent_history}

                    if db.execute('SELECT 1 FROM nodes WHERE key=?', (parent_key,)).fetchone() is None:
                        db.execute(
                            '''INSERT INTO nodes (key, sfen, history, ply, side, in_black, in_white, pinned, outcome)
                               VALUES (?,?,?,?,?,?,?,?,?)''',
                            (parent_key, parent_state['sfen'], json.dumps(parent_history),
                             ply, parent_state['side'], int(our_side == 'b'), int(our_side == 'w'),
                             0, parent_state['outcome'])
                        )
                    else:
                        col = 'in_black' if our_side == 'b' else 'in_white'
                        db.execute(f'UPDATE nodes SET {col}=1 WHERE key=?', (parent_key,))

                    # Pin OUR-turn positions along the injected line so Shidare re-evaluates
                    # them with its own NNUE search to find the best reply.
                    if parent_state['side'] == our_side and parent_state['outcome'] == 'none':
                        db.execute('UPDATE nodes SET pinned=1 WHERE key=?', (parent_key,))
                    mark_pin = (child_state['side'] == our_side and child_state['outcome'] == 'none')
                    ensure_child_node(db, ref, parent_node, move, our_side, mark_pinned=mark_pin)
                    if mark_pin:
                        injected_nodes += 1
                    upsert_edge(
                        db, parent_key, move, child_key,
                        score=None, depth=0, nodes_count=0, pv=[],
                        expand_black=(our_side == 'b'),
                        expand_white=(our_side == 'w'),
                        injected=True,
                    )
                    injected_edges += 1

        db.commit()
        nodes, edges = load_graph(db)
        persist_minimax(db, nodes, edges, meta['sides'])
        print(json.dumps({
            'sequences': len(sequences),
            'pinned_our_nodes': injected_nodes,
            'injected_edges': injected_edges,
            'total_nodes': len(nodes),
        }, indent=2))


def cmd_status(args):
    if not args.work_db.is_file():
        raise FileNotFoundError(f'Work DB not found: {args.work_db}')
    with connect_database(args.work_db) as db:
        meta = read_metadata(db)
        nodes, edges = load_graph(db)
        sides = list(meta['sides'])
        mm = persist_minimax(db, nodes, edges, sides)
        ply_counts = Counter(n['ply'] for n in nodes.values() if n['eval_nodes'] > 0)
        holes = find_holes(nodes, edges, sides, mm, args.black_floor, args.white_floor,
                           first_moves=meta.get('first_moves'))
        report = {
            'work_db': str(args.work_db),
            'sides': sides,
            'max_ply': meta['max_ply'],
            'total_nodes': len(nodes),
            'evaluated_nodes': sum(1 for n in nodes.values() if n['eval_nodes'] > 0),
            'pinned_nodes': sum(1 for n in nodes.values() if n['pinned']),
            'total_searches': meta.get('total_searches', 0),
            'root_minimax': {s: mm[s]['values'].get(START_KEY) for s in sides},
            'principal_lines': {s: pv_line(mm[s]) for s in sides},
            'evaluated_by_ply': dict(sorted(ply_counts.items())),
            'top_holes': holes[:10],
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))


def build_rights_documents(report, output_db):
    identity = ', '.join(report['engine_identity']) or 'Unknown engine'
    is_shidare_only = any(line.startswith('id name Shidare') for line in report['engine_identity'])
    eval_desc = report.get('eval_file') or 'Handcrafted evaluation (built-in HCE)'
    eval_sha = report.get('eval_sha256') or 'builtin-hce'
    today = date.today().isoformat()

    if is_shidare_only:
        notice = '\n'.join([
            'Shidare 自己生成定跡の出典と配布条件',
            '',
            '生成方式: 外部棋譜を使用せず、Shidare 自身の探索と Minimax 後退解析のみで生成（self-search）',
            f'生成エンジン: {identity}',
            f'エンジン SHA-256: {report["engine_sha256"]}',
            f'評価関数: {eval_desc}',
            f'評価関数 SHA-256: {eval_sha}',
            f'定跡ファイル: {output_db.name}',
            f'定跡 SHA-256: {report["book_sha256"]}',
            '',
            'この定跡は外部棋譜および第三者評価関数を使用しておらず、Shidare プロジェクト自身の成果物として',
            'リポジトリの LICENSE（GNU General Public License v3.0）の下で再配布されます。',
            '',
        ])
        redistribution = {
            'schema_version': 1,
            'source_type': 'self-search',
            'checked_on': today,
            'status': 'confirmed',
            'book_sha256': report['book_sha256'],
            'engine_sha256': report['engine_sha256'],
            'eval_sha256': report.get('eval_sha256'),
            'scope': 'Shidare self-generated opening book (zero external corpus, zero external eval)',
            'permission_evidence_url': 'LICENSE',
            'permission_text': ('Generated exclusively by Shidare using its own evaluation function '
                                'without external game records; distributed under Shidare GPL-3.0 LICENSE.'),
            'release_book_ready': True,
        }
    else:
        notice = '\n'.join([
            '定跡の出典と配布確認（要ライセンス確認）',
            '',
            '生成方式: 外部 USI エンジンによる探索生成（self-search）',
            f'生成エンジン: {identity}',
            f'エンジン SHA-256: {report["engine_sha256"]}',
            f'評価関数: {eval_desc}',
            f'評価関数 SHA-256: {eval_sha}',
            f'定跡 SHA-256: {report["book_sha256"]}',
            '',
            'Shidare 以外のエンジンで生成されているため、使用したエンジンおよび評価関数の',
            '再配布条件を確認し、redistribution.json を更新するまで正式配布できません。',
            '',
        ])
        redistribution = {
            'schema_version': 1,
            'source_type': 'self-search',
            'checked_on': today,
            'status': 'unconfirmed',
            'book_sha256': report['book_sha256'],
            'engine_sha256': report['engine_sha256'],
            'eval_sha256': report.get('eval_sha256'),
            'scope': f'Opening book generated with external engine ({identity})',
            'permission_evidence_url': None,
            'permission_text': None,
            'release_book_ready': False,
        }
    return notice, redistribution


def cmd_export(args):
    if not args.work_db.is_file():
        raise FileNotFoundError(f'Work DB not found: {args.work_db}')

    with connect_database(args.work_db) as db, Referee([str(args.referee.resolve())]) as ref:
        meta = read_metadata(db)
        sides = parse_sides(args.sides) if args.sides else list(meta['sides'])
        nodes, edges = load_graph(db)
        mm = persist_minimax(db, nodes, edges, sides)

        provenance = []
        exported_keys = set()

        for our_side in sides:
            res = mm[our_side]
            dag = res['dag']
            for u in sorted(res['reachable']):
                node = nodes[u]
                if node['side'] != our_side or node['outcome'] != 'none':
                    continue
                if u in exported_keys:
                    continue

                state = ref.state(position_command(node['history']))
                if state['sfen'] != node['sfen'] or state['outcome'] != 'none':
                    continue

                ranked = []
                allowed_first = (set(meta['first_moves'])
                                 if u == START_KEY and our_side == 'b' and meta.get('first_moves')
                                 else None)
                for e in dag.get(u, ()):
                    if e['move'] not in state['legal']:
                        continue
                    if allowed_first is not None and e['move'] not in allowed_first:
                        continue
                    v = e['child_key']
                    child = nodes[v]
                    # Skip moves that immediately produce an unwanted terminal state or lack score.
                    if child['outcome'] in ('draw', 'win'):
                        continue
                    score = res['values'].get(v)
                    if score is None:
                        if e['score'] is None:
                            continue
                        score = to_our_perspective(e['score'], node['side'], our_side)
                    depth = max(res['depths'].get(v, 0) + 1 if res['values'].get(v) is not None else e['depth'],
                                e['depth'], 1)
                    if depth < args.min_depth:
                        continue
                    count = max(res['subtree_size'].get(v, 1), 1)
                    ranked.append((score, depth, count, e, child))

                if not ranked:
                    continue

                # Sort strictly by Minimax value descending (1st entry is chosen by Book::select).
                ranked.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3]['move']))
                best_score = ranked[0][0]

                entries = []
                for score, depth, count, e, child in ranked:
                    if entries and score < best_score - args.export_margin:
                        continue
                    if len(entries) >= args.max_candidates:
                        break

                    # Determine a verified legal ponder move (opponent's Minimax-best reply).
                    ponder = 'none'
                    ref.state(position_command(node['history']))
                    after_state = ref.state('move ' + e['move'])
                    if after_state['outcome'] == 'none':
                        opp_best = res['best_edge'].get(child['key'])
                        cand_ponder = opp_best['move'] if opp_best else (
                            e['pv'][1] if len(e['pv']) >= 2 else None)
                        if cand_ponder and cand_ponder in after_state['legal']:
                            ponder = cand_ponder

                    entries.append({
                        'move': e['move'],
                        'ponder': ponder,
                        'score': int(score),
                        'depth': int(depth),
                        'count': int(count),
                    })

                if entries:
                    exported_keys.add(u)
                    provenance.append({
                        'sfen': node['sfen'],
                        'history': node['history'],
                        'our_side': our_side,
                        'minimax_score': res['values'].get(u),
                        'leaf_score': node['eval_score'],
                        'leaf_depth': node['eval_depth'],
                        'leaf_nodes': node['eval_nodes'],
                        'entries': entries,
                    })

        if not provenance:
            raise ValueError('No exportable positions found; run expand first')

        provenance.sort(key=lambda p: p['sfen'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        content = write_book(provenance, meta['max_ply'])
        book_sha = hashlib.sha256(content).hexdigest()
        is_shidare_only = any(line.startswith('id name Shidare') for line in meta['engine_identity'])

        repo_root = Path(__file__).resolve().parents[1]
        raw_code_hashes = code_fingerprint(__file__)
        code_hashes = {}
        for path_str, digest in sorted(raw_code_hashes.items()):
            try:
                rel = Path(path_str).relative_to(repo_root).as_posix()
            except ValueError:
                rel = Path(path_str).name
            code_hashes[rel] = digest

        report = {
            'schema_version': SCHEMA_VERSION,
            'source_type': 'self-search',
            'created_on': meta['created_on'],
            'exported_on': date.today().isoformat(),
            'sides': sides,
            'max_ply': meta['max_ply'],
            'first_moves': meta['first_moves'],
            'opp_first_moves': meta.get('opp_first_moves', []),
            'engine_identity': meta['engine_identity'],
            'engine_sha256': meta['engine_sha256'],
            'eval_file': Path(meta['eval_file']).name if meta.get('eval_file') else None,
            'eval_sha256': meta.get('eval_sha256'),
            'eval_loaded_lines': meta.get('eval_loaded_lines', []),
            'total_searches': meta.get('total_searches', 0),
            'code_sha256': code_hashes,
            'export_settings': {
                'max_candidates': args.max_candidates,
                'export_margin_cp': args.export_margin,
                'min_depth': args.min_depth,
                'selection': 'minimax backed-up value order on cycle-free repertoire DAG',
            },
            'root_minimax': {s: mm[s]['values'].get(START_KEY) for s in sides},
            'principal_lines': {s: pv_line(mm[s]) for s in sides},
            'book_sha256': book_sha,
            'positions': len(provenance),
            'entries': sum(len(p['entries']) for p in provenance),
            'redistribution_status': (
                'Self-generated by Shidare without external game records or external evaluation'
                if is_shidare_only else
                'Generated with an external engine; verify engine/eval redistribution terms before release'
            ),
        }

        atomic_write(args.output.with_suffix('.json'),
                     (json.dumps(report, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
        atomic_write(args.output.with_suffix('.positions.jsonl'),
                     b''.join((json.dumps(p, ensure_ascii=False, sort_keys=True) + '\n').encode('utf-8')
                              for p in provenance))
        atomic_write(args.output, content)

        if args.write_rights:
            notice_text, rights = build_rights_documents(report, args.output)
            notice_path = args.notice or args.output.with_name('NOTICE.txt')
            rights_path = args.redistribution or args.output.with_name('redistribution.json')
            atomic_write(notice_path, notice_text.encode('utf-8'))
            write_json(rights_path, rights)

        print(json.dumps({
            'output': str(args.output),
            'positions': report['positions'],
            'entries': report['entries'],
            'root_minimax': report['root_minimax'],
            'book_sha256': book_sha,
        }, ensure_ascii=False, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p_init = sub.add_parser('init', help='initialize a self-search opening book work DB')
    p_init.add_argument('--work-db', type=Path, required=True)
    p_init.add_argument('--engine', type=Path, default=Path('build-avx2/shidare'))
    p_init.add_argument('--eval-file', type=Path, help='NNUE model path (passed as EvalFile)')
    p_init.add_argument('--referee', type=Path, default=Path('build-avx2/shidare_match_referee'))
    p_init.add_argument('--sides', choices=('both', 'black', 'white'), default='both')
    p_init.add_argument('--max-ply', type=positive, default=44)
    p_init.add_argument('--first-moves', nargs='+', default=DEFAULT_FIRST_MOVES,
                        help='allowed Black first moves (default: 2g2f)')
    p_init.add_argument('--opp-first-moves', nargs='+', default=DEFAULT_OPP_FIRST_MOVES,
                        help='opponent first moves always covered in White repertoire')
    p_init.add_argument('--option', action='append', default=[], help='extra USI Name=Value')

    p_exp = sub.add_parser('expand', help='grow repertoire trees and back up Minimax values')
    p_exp.add_argument('--work-db', type=Path, required=True)
    p_exp.add_argument('--engine', type=Path, help='override engine path (must match SHA-256 by default)')
    p_exp.add_argument('--eval-file', type=Path, help='override EvalFile path')
    p_exp.add_argument('--referee', type=Path, default=Path('build-avx2/shidare_match_referee'))
    p_exp.add_argument('--sides', choices=('both', 'black', 'white'))
    p_exp.add_argument('--budget-searches', type=positive, default=200,
                       help='number of node searches to perform in this run')
    p_exp.add_argument('--max-positions', type=non_negative, default=0,
                       help='stop once DB node count reaches this limit (0 = unlimited)')
    p_exp.add_argument('--our-nodes', type=positive, default=2000000,
                       help='search node budget on our turn')
    p_exp.add_argument('--opp-nodes', type=positive, default=1000000,
                       help='search node budget on opponent turn')
    p_exp.add_argument('--depth', type=positive, help='optional maximum depth cap per search')
    p_exp.add_argument('--our-multipv', type=positive, default=3)
    p_exp.add_argument('--opp-multipv', type=positive, default=5)
    p_exp.add_argument('--our-branching', type=positive, default=1)
    p_exp.add_argument('--opp-branching', type=positive, default=5)
    p_exp.add_argument('--opp-margin', type=non_negative, default=150,
                       help='expand opponent replies within this cp of opponent best')
    p_exp.add_argument('--early-ply', type=non_negative, default=10)
    p_exp.add_argument('--early-opp-margin', type=non_negative, default=250)
    p_exp.add_argument('--prune-advantage', type=positive, default=250,
                       help='stop expanding opponent branch when our advantage reaches this cp')
    p_exp.add_argument('--ply-penalty', type=non_negative, default=15)
    p_exp.add_argument('--workers', type=positive, default=4)
    p_exp.add_argument('--threads', type=positive, default=1, help='Threads per worker engine')
    p_exp.add_argument('--hash', type=positive, default=64, help='Hash MB per worker engine')
    p_exp.add_argument('--batch-size', type=positive, help='frontier nodes per DB commit & Minimax pass')
    p_exp.add_argument('--timeout', type=positive, default=600)
    p_exp.add_argument('--clear-hash', action='store_true')
    p_exp.add_argument('--allow-engine-change', action='store_true')
    p_exp.add_argument('--option', action='append', default=[])

    p_deep = sub.add_parser('deepen', help='re-search Minimax holes and PV leaves more deeply')
    p_deep.add_argument('--work-db', type=Path, required=True)
    p_deep.add_argument('--engine', type=Path)
    p_deep.add_argument('--eval-file', type=Path)
    p_deep.add_argument('--referee', type=Path, default=Path('build-avx2/shidare_match_referee'))
    p_deep.add_argument('--sides', choices=('both', 'black', 'white'))
    p_deep.add_argument('--nodes', type=positive, default=10000000)
    p_deep.add_argument('--depth', type=positive)
    p_deep.add_argument('--multipv', type=positive, default=4)
    p_deep.add_argument('--max-targets', type=positive, default=20)
    p_deep.add_argument('--black-floor', type=int, default=0,
                        help='treat Black-tree OUR nodes below this Minimax cp as holes')
    p_deep.add_argument('--white-floor', type=int, default=-120,
                        help='treat White-tree OUR nodes below this Minimax cp as holes')
    p_deep.add_argument('--workers', type=positive, default=2)
    p_deep.add_argument('--threads', type=positive, default=2)
    p_deep.add_argument('--hash', type=positive, default=256)
    p_deep.add_argument('--timeout', type=positive, default=1200)
    p_deep.add_argument('--clear-hash', action='store_true')
    p_deep.add_argument('--allow-engine-change', action='store_true')
    p_deep.add_argument('--option', action='append', default=[])

    p_inj = sub.add_parser('inject', help='inject move sequences from match tests as pinned positions')
    p_inj.add_argument('--work-db', type=Path, required=True)
    p_inj.add_argument('--input', type=Path, nargs='+', required=True,
                       help='match JSON or USI move-sequence text files')
    p_inj.add_argument('--referee', type=Path, default=Path('build-avx2/shidare_match_referee'))
    p_inj.add_argument('--sides', choices=('both', 'black', 'white'))
    p_inj.add_argument('--max-ply', type=positive)

    p_stat = sub.add_parser('status', help='show work DB statistics, PV, and top Minimax holes')
    p_stat.add_argument('--work-db', type=Path, required=True)
    p_stat.add_argument('--black-floor', type=int, default=0)
    p_stat.add_argument('--white-floor', type=int, default=-120)

    p_out = sub.add_parser('export', help='export DB2016 book, report, provenance, and optional rights')
    p_out.add_argument('--work-db', type=Path, required=True)
    p_out.add_argument('--output', type=Path, default=Path('book/shidare_book.db'))
    p_out.add_argument('--referee', type=Path, default=Path('build-avx2/shidare_match_referee'))
    p_out.add_argument('--sides', choices=('both', 'black', 'white'))
    p_out.add_argument('--max-candidates', type=positive, default=1,
                       help='max moves per position (1 = strict Minimax narrow book)')
    p_out.add_argument('--export-margin', type=non_negative, default=30,
                       help='when max-candidates > 1, keep moves within this cp of best')
    p_out.add_argument('--min-depth', type=positive, default=1)
    p_out.add_argument('--write-rights', action='store_true',
                       help='write adjacent NOTICE.txt and redistribution.json')
    p_out.add_argument('--notice', type=Path)
    p_out.add_argument('--redistribution', type=Path)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        'init': cmd_init,
        'expand': cmd_expand,
        'deepen': cmd_deepen,
        'inject': cmd_inject,
        'status': cmd_status,
        'export': cmd_export,
    }
    dispatch[args.command](args)


if __name__ == '__main__':
    main()

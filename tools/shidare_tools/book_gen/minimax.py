"""I/O ゼロの純粋グラフ計算: 閉路除去 DAG、Minimax 後退解析、フロンティア選択、穴検出。"""
from __future__ import annotations

from collections import defaultdict, deque

from ..usi import MATE_SCORE, START_KEY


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
    """Compute cycle-safe Minimax scores (from `our_side`'s perspective) on the DAG."""
    reachable, dag, cycle_edges = active_dag_edges(nodes, edges, our_side)
    if not reachable:
        return {'values': {}, 'depths': {}, 'best_edge': {}, 'subtree_size': {},
                'reachable': set(), 'dag': dag, 'cycle_edges': cycle_edges}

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
                child_candidates.append((to_our_perspective(e['score'], node['side'], our_side),
                                         e['depth'], e))

        subtree_size[u] = max(size, 1)

        if not child_candidates:
            values[u] = to_our_perspective(node['eval_score'], node['side'], our_side)
            depths[u] = node['eval_depth']
            best_edge[u] = None
            continue

        if node['side'] == our_side:
            val, dep, chosen = min(child_candidates, key=lambda t: (-t[0], -t[1], t[2]['move']))
        else:
            val, dep, chosen = min(child_candidates, key=lambda t: (t[0], -t[1], t[2]['move']))

        values[u] = val
        depths[u] = dep
        best_edge[u] = chosen

    return {'values': values, 'depths': depths, 'best_edge': best_edge,
            'subtree_size': subtree_size, 'reachable': reachable,
            'dag': dag, 'cycle_edges': cycle_edges}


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
    """Select the highest-priority nodes to evaluate/expand next across active sides."""
    candidates = {}

    for our_side in sides:
        res = minimax_results[our_side]
        dag = res['dag']
        pv_keys = principal_path_keys(res)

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
            if node['ply'] >= max_ply and not needs_eval and not node['pinned']:
                continue
            if has_children and not needs_eval and not node['pinned']:
                continue
            if not needs_eval and not node['pinned'] and node['side'] != our_side:
                our_eval = to_our_perspective(node['eval_score'], node['side'], our_side)
                if our_eval is not None and our_eval >= prune_advantage:
                    continue

            tier = 0 if node['pinned'] else (1 if u in pv_keys else 2)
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

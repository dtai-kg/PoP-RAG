"""Candidate and path selection for Step 2 of the paper, Optimal Path Discovery via Propagation (Eq. 1, Eq. 4, Eq. 7).

Selects the top-N nodes by propagated score (excluding topic entities and,
optionally, CVT mediators) and reconstructs the optimal path from each topic to
each candidate, restoring the real KG triple direction in the output. Entry point:
``select_candidates_and_paths(triples, node_scores, node_index, rel_to_sim, topic_entities, direction, ...)``.
"""
import re
from collections import defaultdict, deque
from heapq import heappush, heappop
from math import log

import numpy as np


_VALID_DIRECTIONS = ("directed", "undirected", "bidirectional-max")
_VALID_RECONSTRUCTIONS = ("dijkstra", "bfs")


# CVT detection
# A CVT is a bare Freebase MID pattern ``m.xxx`` or ``g.xxx``; empty/None is treated as CVT.
_CVT_PATTERN = re.compile(r'[mg]\.[\w.]+')


def is_cvt(name):
    """Return ``True`` iff ``name`` looks like a bare Freebase MID."""
    if not name:
        return True
    return bool(_CVT_PATTERN.fullmatch(name))


# Adjacency construction

def _build_adjacency(triples, node_index, rel_to_sim, direction, weighted_eps):
    """Return ``(forward_adj, reverse_adj, edge_triple)``."""
    # dedup per ordered pair, keep max W_q + corresponding triple
    best = {}
    for t in triples:
        if not isinstance(t, (list, tuple)) or len(t) < 3:
            continue
        h, r, ta = t[0], t[1], t[2]
        if h not in node_index or ta not in node_index:
            continue
        u, v = node_index[h], node_index[ta]
        if u == v:
            continue
        w = min(max(float(rel_to_sim.get(r, 0.0)), 0.0), 1.0)
        prev = best.get((u, v))
        if prev is None or w > prev[0]:
            best[(u, v)] = (w, (h, r, ta))

    cost_of = lambda w: -log(max(w, weighted_eps))   # w in [0,1] -> cost >= 0

    forward = defaultdict(list)
    reverse = defaultdict(list)
    edge_triple = {}
    edge_id = 0

    if direction == "undirected":
        # undirected: max over the two stored directions
        pair_best = {}
        for (u, v), (w, tri) in best.items():
            key = (min(u, v), max(u, v))
            cur = pair_best.get(key)
            if cur is None or w > cur[0]:
                pair_best[key] = (w, tri)
        for (a, b), (w, tri) in pair_best.items():
            edge_triple[edge_id] = tri
            cost = cost_of(w)
            forward[a].append((b, cost, edge_id))
            forward[b].append((a, cost, edge_id))
            edge_id += 1
        return forward, None, edge_triple

    # directed / bidirectional-max
    for (u, v), (w, tri) in best.items():
        edge_triple[edge_id] = tri
        cost = cost_of(w)
        forward[u].append((v, cost, edge_id))
        if direction == "bidirectional-max":
            # reverse adjacency: original edge v -> u
            reverse[v].append((u, cost, edge_id))
        edge_id += 1

    return forward, (reverse if direction == "bidirectional-max" else None), edge_triple


# Path reconstruction algorithms

def _dijkstra_path(adj, edge_triple, src, dst):
    """Shortest path src->dst; list of stored triples, ``None`` if unreachable."""
    if src == dst:
        return []
    dist = {src: 0.0}
    prev = {src: (None, None)}   # node -> (prev_node, edge_id)
    pq = [(0.0, src)]
    while pq:
        d, u = heappop(pq)
        if u == dst:
            break
        if d > dist.get(u, float('inf')) + 1e-12:
            continue
        for v, cost, eid in adj.get(u, []):
            nd = d + cost
            if nd + 1e-12 < dist.get(v, float('inf')):
                dist[v] = nd
                prev[v] = (u, eid)
                heappush(pq, (nd, v))
    if dst not in prev:
        return None
    out = []
    cur = dst
    while cur != src:
        p, eid = prev[cur]
        out.append(edge_triple[eid])
        cur = p
    out.reverse()
    return out


def _bfs_path(adj, edge_triple, src, dst):
    """Edge-count shortest path src→dst; ignores edge weights."""
    if src == dst:
        return []
    prev = {src: (None, None)}
    q = deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            break
        for v, _cost, eid in adj.get(u, []):
            if v not in prev:
                prev[v] = (u, eid)
                q.append(v)
    if dst not in prev:
        return None
    out = []
    cur = dst
    while cur != src:
        p, eid = prev[cur]
        out.append(edge_triple[eid])
        cur = p
    out.reverse()
    return out


def _path_product_cost(triples, rel_to_sim, weighted_eps):
    """Sum of -log(W+eps) over the path's edges; lower = higher product."""
    total = 0.0
    for h, r, _ta in triples:
        w = min(max(float(rel_to_sim.get(r, 0.0)), 0.0), 1.0)
        total += -log(max(w, weighted_eps))
    return total


# Public entry point

def select_candidates_and_paths(
        triples,
        node_scores,
        node_index,
        rel_to_sim,
        topic_entities,
        direction,
        path_reconstruction="dijkstra",
        exclude_cvt=True,
        k_nodes=20,
        weighted_eps=1e-6):
    """Select top candidates by score and reconstruct each candidate's paths."""
    if direction not in _VALID_DIRECTIONS:
        raise ValueError(
            f"direction must be one of {_VALID_DIRECTIONS}, got {direction!r}"
        )
    if path_reconstruction not in _VALID_RECONSTRUCTIONS:
        raise ValueError(
            f"path_reconstruction must be one of {_VALID_RECONSTRUCTIONS}, "
            f"got {path_reconstruction!r}"
        )
    if k_nodes < 0:
        raise ValueError(f"k_nodes must be non-negative, got {k_nodes}")

    node_scores = np.asarray(node_scores, dtype=np.float64)
    N = node_scores.shape[0]
    if N == 0 or k_nodes == 0:
        return []

    inv_node = {i: n for n, i in node_index.items()}
    topic_idx_set = {node_index[t] for t in topic_entities if t in node_index}

    # candidate selection
    ranked = np.argsort(-node_scores, kind="stable")    # descending
    candidates_idx = []
    for i in ranked:
        ii = int(i)
        if ii in topic_idx_set:
            continue
        name = inv_node.get(ii)
        if name is None:
            continue
        if exclude_cvt and is_cvt(name):
            continue
        candidates_idx.append(ii)
        if len(candidates_idx) >= k_nodes:
            break

    if not candidates_idx:
        return []

    # adjacency + reconstruction
    fwd_adj, rev_adj, edge_triple = _build_adjacency(
        triples, node_index, rel_to_sim, direction, weighted_eps,
    )
    reconstruct = _dijkstra_path if path_reconstruction == "dijkstra" else _bfs_path

    # topic name -> matrix index
    topic_pairs = []
    for t_name in topic_entities:
        if t_name in node_index:
            topic_pairs.append((t_name, node_index[t_name]))

    out = []
    for cand_idx in candidates_idx:
        cand_name = inv_node[cand_idx]
        main_paths = []
        for t_name, t_idx in topic_pairs:
            if direction == "bidirectional-max":
                # try forward and reverse, keep the higher-product (or fewer-edge) path
                p_fwd = reconstruct(fwd_adj, edge_triple, t_idx, cand_idx)
                p_rev = reconstruct(rev_adj, edge_triple, t_idx, cand_idx)
                chosen, win_dir = _pick_better(
                    p_fwd, p_rev, path_reconstruction,
                    rel_to_sim, weighted_eps,
                )
                if chosen is None:
                    continue
            else:
                # directed / undirected: single forward pass
                chosen = reconstruct(fwd_adj, edge_triple, t_idx, cand_idx)
                if chosen is None:
                    continue
                win_dir = "na"
            main_paths.append({"topic": t_name, "path": chosen,
                               "direction": win_dir})

        out.append({
            "candidate": cand_name,
            "score": float(node_scores[cand_idx]),
            "main_paths": main_paths,
            "siblings": [],
        })

    return out


def _pick_better(p_fwd, p_rev, path_reconstruction, rel_to_sim, weighted_eps):
    """Choose the better of the forward/reverse paths; returns ``(path, direction)``."""
    if p_fwd is None and p_rev is None:
        return None, None
    if p_fwd is None:
        return p_rev, "rev"
    if p_rev is None:
        return p_fwd, "fwd"
    if path_reconstruction == "dijkstra":
        c_fwd = _path_product_cost(p_fwd, rel_to_sim, weighted_eps)
        c_rev = _path_product_cost(p_rev, rel_to_sim, weighted_eps)
        return (p_fwd, "fwd") if c_fwd <= c_rev else (p_rev, "rev")
    # bfs
    return (p_fwd, "fwd") if len(p_fwd) <= len(p_rev) else (p_rev, "rev")

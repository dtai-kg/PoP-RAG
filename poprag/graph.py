"""Weighted-graph assembly for Step 1 of the paper, Weighted Graph Construction (Eq. 3, Eq. 6).

Builds the question-specific weighted graph from the subgraph triples and the
per-relation scores from ``scoring.py``: each edge takes its weight from its
relation's score under the configured direction and aggregation. Entry point:
``build_graph(triples, rel_to_sim, direction=..., aggregation=...)``.
"""
from collections import defaultdict

import scipy.sparse as sp


_VALID_DIRECTIONS = ("directed", "undirected", "bidirectional-max")
_VALID_AGGREGATIONS = ("max", "sum")


def build_graph(triples, rel_to_sim,
                direction="bidirectional-max",
                aggregation="max"):
    """Build the weighted graph matrix ``Wq`` and node index for Step 3 propagation."""
    if direction not in _VALID_DIRECTIONS:
        raise ValueError(
            f"direction must be one of {_VALID_DIRECTIONS}, got {direction!r}"
        )
    if aggregation not in _VALID_AGGREGATIONS:
        raise ValueError(
            f"aggregation must be one of {_VALID_AGGREGATIONS}, "
            f"got {aggregation!r}"
        )

    symmetric = (direction == "undirected")

    # node set: head/tail entities in first-appearance order
    node_index = {}
    valid_triples = []
    for t in triples:
        if not isinstance(t, (list, tuple)) or len(t) < 3:
            continue
        h, r, ta = t[0], t[1], t[2]
        if h not in node_index:
            node_index[h] = len(node_index)
        if ta not in node_index:
            node_index[ta] = len(node_index)
        valid_triples.append((h, r, ta))

    N = len(node_index)
    if N == 0:
        return sp.csr_matrix((0, 0), dtype="float64"), {}

    # max across copies of the same (aggregation key, relation)
    pair_rel_wq = {}    # (agg_key, relation) -> max W_q over copies
    for h, r, ta in valid_triples:
        u = node_index[h]
        v = node_index[ta]
        if u == v:
            continue   # drop self-loops
        w = rel_to_sim.get(r, 0.0)
        if w < 0.0:
            w = 0.0
        elif w > 1.0:          # cap at 1.0
            w = 1.0
        if symmetric:
            agg_key = (min(u, v), max(u, v))
        else:
            agg_key = (u, v)
        key = (agg_key, r)
        prev = pair_rel_wq.get(key)
        if prev is None or w > prev:
            pair_rel_wq[key] = w

    # per aggregation key, fold across distinct relations
    if aggregation == "max":
        agg = {}
        for (agg_key, _r), w in pair_rel_wq.items():
            prev = agg.get(agg_key)
            if prev is None or w > prev:
                agg[agg_key] = w
    else:  # aggregation == "sum"
        agg = defaultdict(float)
        for (agg_key, _r), w in pair_rel_wq.items():
            agg[agg_key] += w

    # assemble the sparse matrix
    rows = []
    cols = []
    vals = []
    if symmetric:
        for (a, b), w in agg.items():
            rows.append(a); cols.append(b); vals.append(w)
            rows.append(b); cols.append(a); vals.append(w)
    else:
        for (u, v), w in agg.items():
            rows.append(u); cols.append(v); vals.append(w)

    Wq = sp.csr_matrix((vals, (rows, cols)), shape=(N, N), dtype="float64")
    return Wq, node_index

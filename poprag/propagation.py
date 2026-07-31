"""Propagation for Step 2 of the paper, Optimal Path Discovery via Propagation (Eq. 1, Eq. 4, Eq. 7).

Propagates scores from the topic entities across the weighted graph so every node
receives a score, combining paths by the configured aggregation (the main
configuration uses the max-product) and then merging across topics. Entry point:
``propagate(Wq, topics_idx, direction, path_aggregation, ...)``.
"""
import numpy as np
import scipy.sparse as sp


_VALID_DIRECTIONS = ("directed", "undirected", "bidirectional-max")
_VALID_PATH_AGGREGATIONS = ("product", "sum", "mean", "geomean", "none")
_VALID_MULTI_TOPIC_AGGREGATIONS = ("product", "sum", "mean")


# Public entry point

def propagate(Wq, topics_idx, direction,
              path_aggregation="product",
              multi_topic_aggregation="product",
              max_hops=5):
    """Return the per-node propagation score vector."""
    # argument validation
    if direction not in _VALID_DIRECTIONS:
        raise ValueError(
            f"direction must be one of {_VALID_DIRECTIONS}, got {direction!r}"
        )
    if path_aggregation not in _VALID_PATH_AGGREGATIONS:
        raise ValueError(
            f"path_aggregation must be one of {_VALID_PATH_AGGREGATIONS}, "
            f"got {path_aggregation!r}"
        )
    if multi_topic_aggregation not in _VALID_MULTI_TOPIC_AGGREGATIONS:
        raise ValueError(
            f"multi_topic_aggregation must be one of "
            f"{_VALID_MULTI_TOPIC_AGGREGATIONS}, got {multi_topic_aggregation!r}"
        )
    if max_hops < 0:
        raise ValueError(f"max_hops must be non-negative, got {max_hops}")

    N = Wq.shape[0]
    if N == 0:
        return np.zeros(0, dtype=np.float64)

    # "none" baseline: bypass propagation
    if path_aggregation == "none":
        return _none_baseline(Wq, N)

    if not topics_idx:
        # no source: all zeros
        return np.zeros(N, dtype=np.float64)

    for ti in topics_idx:
        if not (0 <= ti < N):
            raise IndexError(
                f"topic index {ti} out of bounds for matrix of size {N}"
            )

    # product requires non-negative weights
    if path_aggregation == "product":
        Wcoo = Wq.tocoo() if not sp.isspmatrix_coo(Wq) else Wq
        if Wcoo.data.size > 0 and (Wcoo.data < 0).any():
            raise ValueError(
                "path_aggregation='product' requires non-negative edge "
                "weights, but Wq contains negative entries. Step 1's "
                "non-negative clip should have caught this."
            )

    # per-topic propagation
    per_topic_scores = []
    for ti in topics_idx:
        score_t = _propagate_from_topic(
            Wq, ti, direction, path_aggregation, max_hops
        )
        per_topic_scores.append(score_t)

    # cross-topic combination
    return _combine_topics(per_topic_scores, multi_topic_aggregation)


# Internals

def _none_baseline(Wq, N):
    """``node_scores[v]`` = max W_q over all edges incident on ``v``."""
    node_scores = np.zeros(N, dtype=np.float64)
    Wcoo = Wq.tocoo()
    for k in range(Wcoo.data.size):
        u = int(Wcoo.row[k])
        v = int(Wcoo.col[k])
        w = float(Wcoo.data[k])
        if w > node_scores[u]:
            node_scores[u] = w
        if w > node_scores[v]:
            node_scores[v] = w
    return node_scores


def _propagate_from_topic(Wq, topic_idx, direction, path_aggregation, max_hops):
    """For one topic, return its per-node score vector under ``direction``."""
    if direction in ("undirected", "directed"):
        # one forward pass on the Step 2 matrix
        return _one_pass(Wq, topic_idx, path_aggregation, max_hops)

    # direction == "bidirectional-max": forward on Wq + reverse on Wq.T, per-node max
    fwd = _one_pass(Wq, topic_idx, path_aggregation, max_hops)
    rev = _one_pass(Wq.T, topic_idx, path_aggregation, max_hops)
    return np.maximum(fwd, rev)


def _one_pass(Wq, topic_idx, path_aggregation, max_hops):
    """Single-direction propagation from one topic."""
    N = Wq.shape[0]
    Wcoo = Wq.tocoo()
    rows = Wcoo.row.astype(np.int64)
    cols = Wcoo.col.astype(np.int64)
    vals = Wcoo.data.astype(np.float64)
    n_edges = vals.size

    if path_aggregation == "product":
        score = np.zeros(N, dtype=np.float64)
        score[topic_idx] = 1.0
        for _ in range(max_hops):
            new_score = score.copy()
            for k in range(n_edges):
                u = int(rows[k])
                cand = score[u] * vals[k]
                v = int(cols[k])
                if cand > new_score[v]:
                    new_score[v] = cand
            if np.allclose(new_score, score):
                break
            score = new_score
        # topic node -> 0
        score[topic_idx] = 0.0
        return score

    if path_aggregation == "sum":
        score = np.full(N, -np.inf, dtype=np.float64)
        score[topic_idx] = 0.0
        for _ in range(max_hops):
            new_score = score.copy()
            for k in range(n_edges):
                u = int(rows[k])
                if score[u] == -np.inf:
                    continue   # u unreached so far
                cand = score[u] + vals[k]
                v = int(cols[k])
                if cand > new_score[v]:
                    new_score[v] = cand
            if np.allclose(new_score, score, equal_nan=False):
                break
            score = new_score
        # unreachable -> 0; topic -> 0
        out = np.where(np.isinf(score), 0.0, score)
        out[topic_idx] = 0.0
        return out

    if path_aggregation == "geomean":
        # geometric mean of edge weights, computed in log space
        eps = 1e-12
        logv = np.log(np.maximum(vals, eps))           # ln(w) <= 0 for w in (0,1]
        logsum = np.zeros(N, dtype=np.float64)
        hops = np.zeros(N, dtype=np.int64)
        reached = np.zeros(N, dtype=bool)
        reached[topic_idx] = True
        for _ in range(max_hops):
            new_logsum = logsum.copy(); new_hops = hops.copy(); new_reached = reached.copy()
            changed = False
            for k in range(n_edges):
                u = int(rows[k])
                if not reached[u]:
                    continue
                v = int(cols[k])
                if v == topic_idx:
                    continue
                cand_h = hops[u] + 1
                cand_sum = logsum[u] + logv[k]
                cand_mean = cand_sum / cand_h
                if (not new_reached[v]) or cand_mean > (new_logsum[v] / new_hops[v]):
                    new_logsum[v] = cand_sum; new_hops[v] = cand_h
                    new_reached[v] = True; changed = True
            if not changed:
                break
            logsum, hops, reached = new_logsum, new_hops, new_reached
        out = np.zeros(N, dtype=np.float64)
        m = reached & (hops > 0)
        out[m] = np.exp(logsum[m] / hops[m])
        out[topic_idx] = 0.0
        return out

    # path_aggregation == "mean": greedy, one (sum, hops) per node
    sums = np.full(N, -np.inf, dtype=np.float64)
    hops = np.zeros(N, dtype=np.int64)
    sums[topic_idx] = 0.0
    hops[topic_idx] = 0

    for _ in range(max_hops):
        new_sums = sums.copy()
        new_hops = hops.copy()
        for k in range(n_edges):
            u = int(rows[k])
            if sums[u] == -np.inf:
                continue
            cand_sum = sums[u] + vals[k]
            cand_hops = hops[u] + 1
            cand_mean = cand_sum / cand_hops
            v = int(cols[k])
            if new_hops[v] == 0:
                # no path to v yet
                if cand_mean > 0.0:
                    new_sums[v] = cand_sum
                    new_hops[v] = cand_hops
            else:
                cur_mean = new_sums[v] / new_hops[v]
                if cand_mean > cur_mean:
                    new_sums[v] = cand_sum
                    new_hops[v] = cand_hops
        # converged: no (sum, hops) changed
        if (np.allclose(new_sums, sums, equal_nan=False)
                and np.array_equal(new_hops, hops)):
            break
        sums = new_sums
        hops = new_hops

    out = np.zeros(N, dtype=np.float64)
    reached = hops > 0
    out[reached] = sums[reached] / hops[reached]
    out[topic_idx] = 0.0
    return out


def _combine_topics(per_topic_scores, multi_topic_aggregation):
    """Combine per-topic score vectors into a single (N,) vector."""
    if len(per_topic_scores) == 1:
        return per_topic_scores[0].astype(np.float64)

    stacked = np.vstack(per_topic_scores).astype(np.float64)   # (n_topics, N)
    if multi_topic_aggregation == "product":
        return np.prod(stacked, axis=0)
    if multi_topic_aggregation == "sum":
        return np.sum(stacked, axis=0)
    # mean
    return np.mean(stacked, axis=0)

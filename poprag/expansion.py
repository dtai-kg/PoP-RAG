"""Step 3 of the paper, Compensatory Neighborhood Expansion (Eq. 8).

Adds to each candidate a set of sibling edges from its local neighbourhood:
direction-aware, de-duplicated to one representative relation per distinct
neighbour, with CVT mediators followed in the candidate's own direction. Entry
point: ``expand_siblings(candidates, triples, node_scores, node_index, rel_to_sim, ...)``.
"""
from collections import defaultdict

import numpy as np

from .candidates import is_cvt


_VALID_SIBLING_DIRECTIONS = ("downstream", "both", "best_path")
_VALID_SIBLING_WEIGHT_SOURCES = ("propagated", "original")
_VALID_CVT_PASSTHROUGH_RANKS = ("propagated", "original")


# Helpers (private)

def _collect_topics(candidates):
    """Topic set from ``candidates[*].main_paths[*].topic``."""
    topics = set()
    for c in candidates:
        for mp in c.get("main_paths", []):
            t = mp.get("topic")
            if t:
                topics.add(t)
    return topics


def _index_edges_by_node(triples):
    """Per entity name, the stored triples it participates in; self-loops dropped."""
    by_node = defaultdict(list)
    for t in triples:
        if not isinstance(t, (list, tuple)) or len(t) < 3:
            continue
        h, r, ta = t[0], t[1], t[2]
        if h == ta:
            continue
        tri = (h, r, ta)
        by_node[h].append(tri)
        by_node[ta].append(tri)
    return by_node


def _other_end(edge, x_name):
    h, _r, t = edge
    return t if h == x_name else h


def _sort_key_score(score):
    """``-score`` for descending stable sort."""
    return -float(score)


# Public entry point

def expand_siblings(
        candidates,
        triples,
        node_scores,
        node_index,
        rel_to_sim,
        sibling=True,
        sibling_direction="downstream",
        sibling_weight_source="propagated",
        sibling_cap=5,
        cvt_passthrough_rank="propagated"):
    """Fill each candidate's ``siblings`` and return the list."""
    if sibling_direction not in _VALID_SIBLING_DIRECTIONS:
        raise ValueError(
            f"sibling_direction must be one of {_VALID_SIBLING_DIRECTIONS}, "
            f"got {sibling_direction!r}"
        )
    if sibling_weight_source not in _VALID_SIBLING_WEIGHT_SOURCES:
        raise ValueError(
            f"sibling_weight_source must be one of "
            f"{_VALID_SIBLING_WEIGHT_SOURCES}, got {sibling_weight_source!r}"
        )
    if cvt_passthrough_rank not in _VALID_CVT_PASSTHROUGH_RANKS:
        raise ValueError(
            f"cvt_passthrough_rank must be one of "
            f"{_VALID_CVT_PASSTHROUGH_RANKS}, got {cvt_passthrough_rank!r}"
        )

    if not sibling:
        for c in candidates:
            c["siblings"] = []
        return candidates

    topic_set = _collect_topics(candidates)
    edges_by_node = _index_edges_by_node(triples)
    node_scores = np.asarray(node_scores, dtype=np.float64)

    for c in candidates:
        x_name = c["candidate"]

        # main_path edges as exact (h, r, t) tuples
        main_path_edges = set()
        for mp in c.get("main_paths", []):
            for tr in mp.get("path", []):
                main_path_edges.add(tuple(tr))

        # resolve per-candidate expansion direction flags
        if sibling_direction == "downstream":
            allow_down, allow_up = True, False
        elif sibling_direction == "both":
            allow_down, allow_up = True, True
        else:   # best_path
            dirs = [mp.get("direction", "na") for mp in c.get("main_paths", [])]
            if not dirs:
                allow_down, allow_up = True, True      # no path → both fallback
            else:
                allow_down = any(d in ("fwd", "na") for d in dirs)
                allow_up = any(d in ("rev", "na") for d in dirs)

        sib_candidates = _build_sibling_candidates(
            x_name=x_name,
            edges_by_node=edges_by_node,
            main_path_edges=main_path_edges,
            topic_set=topic_set,
            node_scores=node_scores,
            node_index=node_index,
            rel_to_sim=rel_to_sim,
            sibling_direction=sibling_direction,
            allow_down=allow_down,
            allow_up=allow_up,
            sibling_weight_source=sibling_weight_source,
            cvt_passthrough_rank=cvt_passthrough_rank,
        )

        sib_candidates.sort(key=lambda s: _sort_key_score(s["sort_score"]))

        if sibling_cap is not None and sibling_cap > 0:
            sib_candidates = sib_candidates[:sibling_cap]

        c["siblings"] = [{"path": s["path"]} for s in sib_candidates]

    return candidates


# Sibling-candidate building

def _filter_edges_by_direction(edges, x_name, allow_down, allow_up):
    """Keep incident edges per the resolved (allow_down, allow_up) flags."""
    out = []
    for edge in edges:
        h, _r, t = edge
        if h == t:
            continue   # self-loop
        if h == x_name:          # downstream edge (x, r, Y)
            if allow_down:
                out.append(edge)
        else:                    # x at tail: upstream edge (Z, r, x)
            if allow_up:
                out.append(edge)
    return out


def _group_by_neighbour(edges, x_name):
    """Group incident edges by the non-X endpoint (neighbour Y)."""
    by_y = defaultdict(list)
    for edge in edges:
        y = _other_end(edge, x_name)
        if y == x_name:
            continue
        by_y[y].append(edge)
    return by_y


def _pick_representative_edge(y_edges, main_path_edges, rel_to_sim):
    """Choose one representative edge for a neighbour group, or ``None`` if all are in ``main_path_edges``."""
    unused = [e for e in y_edges if tuple(e) not in main_path_edges]
    if not unused:
        return None
    unused.sort(key=lambda e: -float(rel_to_sim.get(e[1], 0.0)))
    return tuple(unused[0])


def _build_sibling_candidates(*, x_name, edges_by_node,
                                main_path_edges, topic_set,
                                node_scores, node_index, rel_to_sim,
                                sibling_direction, allow_down, allow_up,
                                sibling_weight_source,
                                cvt_passthrough_rank):
    """Per-candidate sibling building (unsorted)."""
    x_edges_filtered = _filter_edges_by_direction(
        edges_by_node.get(x_name, []), x_name, allow_down, allow_up,
    )
    by_neighbour = _group_by_neighbour(x_edges_filtered, x_name)

    out = []
    for y_name, y_edges in by_neighbour.items():
        rep_edge = _pick_representative_edge(y_edges, main_path_edges, rel_to_sim)
        if rep_edge is None:
            continue   # all relations to Y are in main_paths

        # rep edge direction: head==C -> downstream, else upstream
        rep_is_down = (rep_edge[0] == x_name)

        # topic exclusion
        if sibling_direction == "both" and y_name in topic_set:
            continue
        if sibling_direction == "best_path" and (not rep_is_down) and y_name in topic_set:
            continue

        # second edge follows the first edge's direction
        if sibling_direction == "best_path":
            second_edge_mode = "downstream" if rep_is_down else "upstream"
        else:
            second_edge_mode = sibling_direction   # "downstream" or "both"

        if is_cvt(y_name):
            sib = _maybe_cvt_passthrough(
                x_name=x_name,
                first_edge=rep_edge,
                cvt_name=y_name,
                edges_by_node=edges_by_node,
                main_path_edges=main_path_edges,
                topic_set=topic_set,
                node_scores=node_scores,
                node_index=node_index,
                rel_to_sim=rel_to_sim,
                second_edge_mode=second_edge_mode,
                sibling_weight_source=sibling_weight_source,
                cvt_passthrough_rank=cvt_passthrough_rank,
            )
            if sib is not None:
                out.append(sib)
        else:
            _h, r, _t = rep_edge
            if sibling_weight_source == "propagated":
                sort_score = (float(node_scores[node_index[y_name]])
                              if y_name in node_index else 0.0)
            else:
                sort_score = float(rel_to_sim.get(r, 0.0))
            out.append({
                "path": [rep_edge],
                "sort_score": sort_score,
            })

    return out


# CVT passthrough

def _maybe_cvt_passthrough(*, x_name, first_edge, cvt_name,
                            edges_by_node, main_path_edges, topic_set,
                            node_scores, node_index, rel_to_sim,
                            second_edge_mode,
                            sibling_weight_source,
                            cvt_passthrough_rank):
    """Try to build a 2-hop ``C -> CVT -> Y'`` sibling."""
    if first_edge in main_path_edges:
        return None

    cvt_edges = edges_by_node.get(cvt_name, [])
    yp_options = []
    for ce in cvt_edges:
        ce_t = tuple(ce)
        ch, _cr, ct = ce
        # direction filter
        if second_edge_mode == "downstream":
            if ch != cvt_name:
                continue   # CVT not at head
        elif second_edge_mode == "upstream":
            if ct != cvt_name:
                continue   # CVT not at tail
        # else "both": keep all directions
        yp = ct if ch == cvt_name else ch
        # exclusions
        if yp == x_name:        # loop-back through CVT
            continue
        if yp == cvt_name:      # self-loop on CVT
            continue
        if is_cvt(yp):          # don't recurse into another CVT
            continue
        if yp in topic_set:     # topic
            continue
        yp_options.append((yp, ce_t))

    if not yp_options:
        return None

    if cvt_passthrough_rank == "propagated":
        def _rank(item):
            yp, _ce = item
            return -(float(node_scores[node_index[yp]])
                     if yp in node_index else 0.0)
    else:   # original: rank by CVT->Y' relation
        def _rank(item):
            _yp, ce = item
            _h, r2, _t = ce
            return -float(rel_to_sim.get(r2, 0.0))
    yp_options.sort(key=_rank)
    best_yp, best_second_edge = yp_options[0]

    # outer sort score
    _h, r, _t = first_edge
    if sibling_weight_source == "propagated":
        sort_score = (float(node_scores[node_index[best_yp]])
                      if best_yp in node_index else 0.0)
    else:
        sort_score = float(rel_to_sim.get(r, 0.0))

    return {
        "path": [first_edge, best_second_edge],
        "sort_score": sort_score,
    }

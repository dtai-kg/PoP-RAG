"""Per-question retrieval: runs the paper's three steps for one question.

Given a question's subgraph and optionally pre-computed relation scores, runs
Step 1 (weighted graph), Step 2 (propagation, candidate and path selection) and
Step 3 (neighbourhood expansion), returning the ranked candidates with their
paths plus per-question gold-coverage marks for evaluation. Pure CPU. Entry
point: ``retrieve_one(question_data, cfg, rel_to_sim=None, encoder=None, ...)``.
"""
import os as _os
import sys as _sys
_POPRAG_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _POPRAG_DIR not in _sys.path:
    _sys.path.insert(0, _POPRAG_DIR)

from .scoring import score_relations
from .graph import build_graph
from .propagation import propagate
from .candidates import select_candidates_and_paths, is_cvt
from .expansion import expand_siblings


_DEFAULT_WEIGHTED_EPS = 1e-6


# Public entry point

def retrieve_one(question_data, cfg, rel_to_sim=None, encoder=None,
                  verbalization_map=None, weighted_eps=_DEFAULT_WEIGHTED_EPS):
    """Run Step 2-5 (optionally Step 1) on one question; returns ``{qid, candidates, gold_marks}``."""
    qid = question_data["qid"]
    topic_entities = list(question_data.get("topic_entities") or [])
    triples = list(question_data.get("triples") or [])
    golds = list(question_data.get("golds") or [])

    # Step 1: relation scoring (only if no cache)
    if rel_to_sim is None:
        if encoder is None:
            raise ValueError(
                "retrieve_one needs either a pre-computed rel_to_sim "
                "(combo mode) or an encoder (cache-population mode)"
            )
        relations = sorted({t[1] for t in triples
                             if isinstance(t, (list, tuple)) and len(t) >= 3})
        rel_to_sim = score_relations(
            question_data.get("question", ""),
            relations,
            topic_entities,
            encoder,
            use_verbalization=cfg.use_verbalization,
            verbalization_map=verbalization_map if cfg.use_verbalization else None,
            relation_segmentation=cfg.relation_segmentation,
            question_processing=cfg.question_processing,
            strip_topic=cfg.strip_topic,
        )

    # Step 2: graph
    Wq, node_index = build_graph(
        triples, rel_to_sim,
        direction=cfg.direction,
        aggregation=cfg.edge_aggregation,
    )

    # empty subgraph: emit empty candidates
    if Wq.shape[0] == 0:
        return {
            "qid": qid,
            "candidates": [],
            "gold_marks": _empty_gold_marks(qid, golds),
        }

    # Step 3: propagation
    topics_idx = [node_index[t] for t in topic_entities if t in node_index]
    import numpy as np
    node_scores = propagate(
        Wq, topics_idx, cfg.direction,
        path_aggregation=cfg.path_aggregation,
        multi_topic_aggregation=cfg.multi_topic_aggregation,
        max_hops=cfg.max_hops,
    )
    node_scores = np.asarray(node_scores)

    # Step 4: candidates + paths
    candidates = select_candidates_and_paths(
        triples=triples,
        node_scores=node_scores,
        node_index=node_index,
        rel_to_sim=rel_to_sim,
        topic_entities=topic_entities,
        direction=cfg.direction,
        path_reconstruction=cfg.path_reconstruction,
        exclude_cvt=cfg.exclude_cvt,
        k_nodes=cfg.k_nodes,
        weighted_eps=weighted_eps,
    )

    # Step 5: sibling expansion (mutates candidates in place)
    expand_siblings(
        candidates=candidates,
        triples=triples,
        node_scores=node_scores,
        node_index=node_index,
        rel_to_sim=rel_to_sim,
        sibling=cfg.sibling,
        sibling_direction=cfg.sibling_direction,
        sibling_weight_source=cfg.sibling_weight_source,
        sibling_cap=cfg.sibling_cap,
        cvt_passthrough_rank=cfg.cvt_passthrough_rank,
    )

    # gold position marks
    gold_marks = _compute_gold_marks(
        qid=qid,
        golds=golds,
        candidates=candidates,
        node_scores=node_scores,
        node_index=node_index,
        topic_entities=topic_entities,
        exclude_cvt=cfg.exclude_cvt,
    )

    return {
        "qid": qid,
        "candidates": candidates,
        "gold_marks": gold_marks,
    }


# Gold position marks
def _compute_gold_marks(*, qid, golds, candidates, node_scores, node_index,
                         topic_entities, exclude_cvt):
    """Per-gold position marks for one question."""
    inv_node = {i: n for n, i in node_index.items()}
    topic_idx_set = {node_index[t] for t in topic_entities
                      if t in node_index}

    # full ordering of candidate-eligible nodes
    import numpy as np
    order = np.argsort(-np.asarray(node_scores), kind="stable")
    full_order_names = []
    for i in order:
        ii = int(i)
        if ii in topic_idx_set:
            continue
        name = inv_node.get(ii)
        if name is None:
            continue
        if exclude_cvt and is_cvt(name):
            continue
        full_order_names.append(name)
    name_to_rank = {n: idx + 1 for idx, n in enumerate(full_order_names)}

    # precompute (in_path, in_sibling) per entity name
    in_path_entities = set()
    in_sibling_entities = set()
    for c in candidates:
        for mp in c.get("main_paths", []):
            for tr in mp.get("path", []):
                in_path_entities.add(tr[0])
                in_path_entities.add(tr[2])
        for s in c.get("siblings", []):
            for tr in s.get("path", []):
                in_sibling_entities.add(tr[0])
                in_sibling_entities.add(tr[2])

    per_gold = []
    for g in golds:
        per_gold.append({
            "gold":       g,
            "cand_rank":  name_to_rank.get(g),    # None if not in ordering
            "in_path":    g in in_path_entities,
            "in_sibling": g in in_sibling_entities,
        })

    return {
        "qid":      qid,
        "golds":    list(golds),
        "per_gold": per_gold,
    }


def _empty_gold_marks(qid, golds):
    """Marks for the empty-subgraph case: every gold a miss."""
    return {
        "qid":   qid,
        "golds": list(golds),
        "per_gold": [
            {"gold": g, "cand_rank": None, "in_path": False, "in_sibling": False}
            for g in golds
        ],
    }

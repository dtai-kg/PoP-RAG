"""Efficient encoder for Step-1 relation scoring.

Encodes each unique relation's fragments and each question's fragments once and
scores by cosine, storing per-fragment embeddings. Fragment construction matches
``scoring.py``.
"""
from pathlib import Path
import numpy as np

from .scoring import _relation_fragments, _question_fragments


def relation_fragment_texts(r, use_verbalization, verbalization_map, relation_segmentation):
    """(texts, is_candidate_set) for one relation."""
    if use_verbalization and verbalization_map and r in verbalization_map:
        v = verbalization_map[r]
        cands = v if isinstance(v, list) else [v]
        return cands, (len(cands) > 1)
    return _relation_fragments(r, relation_segmentation), False


def _encode_all(texts, encoder):
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    e = encoder.encode(texts, batch_size=256, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(e)


def build_relation_store(unique_relations, encoder, *, use_verbalization,
                         verbalization_map, relation_segmentation):
    """Encode every unique relation's fragments once; returns (rel_emb, is_cand)."""
    all_texts, spans, is_cand = [], {}, {}
    for r in unique_relations:
        texts, cand = relation_fragment_texts(
            r, use_verbalization, verbalization_map, relation_segmentation)
        spans[r] = (len(all_texts), len(all_texts) + len(texts))
        all_texts.extend(texts)
        is_cand[r] = cand
    embs = _encode_all(all_texts, encoder)
    print(f"[embed_store] encoded {len(all_texts)} relation fragments "
          f"for {len(unique_relations)} unique relations", flush=True)
    return {r: embs[a:b] for r, (a, b) in spans.items()}, is_cand


def build_question_store(questions, encoder, *, question_processing, strip_topic):
    """Encode every question's fragments once; returns {qid: embeddings}."""
    all_texts, spans = [], {}
    for qd in questions:
        frags = _question_fragments(qd["question"], qd.get("topic_entities") or [],
                                    processing=question_processing, strip_topic=strip_topic)
        spans[qd["qid"]] = (len(all_texts), len(all_texts) + len(frags))
        all_texts.extend(frags)
    embs = _encode_all(all_texts, encoder)
    print(f"[embed_store] encoded {len(all_texts)} question fragments "
          f"for {len(questions)} questions", flush=True)
    return {qid: embs[a:b] for qid, (a, b) in spans.items()}


def _aggregate(frag_scores, is_cand, candidate_aggregation):
    if len(frag_scores) == 0:
        return 0.0
    f = frag_scores
    if is_cand and len(f) > 1 and candidate_aggregation != "max":
        a = candidate_aggregation
        if a == "mean":  return float(f.mean())
        if a == "cand1": return float(f[0])
        if a == "cand2": return float(f[1] if len(f) > 1 else f[-1])
        if a == "cand3": return float(f[2] if len(f) > 2 else f[-1])
    return float(f.max())


def score_from_store(rel_emb, is_cand, q_store, questions, candidate_aggregation="max"):
    """Produce {qid: {relation: score}} via cosine, without encoding."""
    out = {}
    for qd in questions:
        qid = qd["qid"]
        qE = q_store.get(qid)
        rels = sorted({t[1] for t in qd["triples"]
                       if isinstance(t, (list, tuple)) and len(t) >= 3})
        d = {}
        if qE is None or qE.shape[0] == 0:
            out[qid] = {r: 0.0 for r in rels}
            continue
        for r in rels:
            rE = rel_emb.get(r)
            if rE is None or rE.shape[0] == 0:
                d[r] = 0.0
                continue
            per_frag = np.clip((rE @ qE.T).max(axis=1), 0.0, 1.0)
            d[r] = _aggregate(per_frag, is_cand.get(r, False), candidate_aggregation)
        out[qid] = d
    return out

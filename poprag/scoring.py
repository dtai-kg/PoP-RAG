"""Relation scoring for Step 1 of the paper, Weighted Graph Construction (Eq. 3, Eq. 6).

Computes a cosine similarity between the question and every relation in the
subgraph with a sentence encoder. Options control relation segmentation, question
fragmentation, verbalization and topic-string stripping; the main configuration
uses the defaults. Entry point: ``score_relations(question, relations, topic_entities, encoder, ...)``.
"""
import re

import numpy as np


_VALID_RELATION_SEGMENTATION = ("full", "last2", "last1", "all-seg-max")
_VALID_QUESTION_PROCESSING = ("full", "halves", "ngram")


# Helpers (private)

def _segment_relation_text(relation):
    """Split ``domain.type.property`` into dot segments, underscores to spaces."""
    parts = relation.split(".")
    segs = [p.replace("_", " ").strip() for p in parts if p.strip()]
    return segs


def _relation_fragments(relation, segmentation):
    """Return the text fragments for ``relation`` under ``segmentation``."""
    segs = _segment_relation_text(relation)
    if not segs:
        return []
    if segmentation == "full":
        return [" ".join(segs)]
    if segmentation == "last2":
        return [" ".join(segs[-2:])]
    if segmentation == "last1":
        return [segs[-1]]
    if segmentation == "all-seg-max":
        return list(segs)
    raise ValueError(
        f"relation_segmentation must be one of {_VALID_RELATION_SEGMENTATION}, "
        f"got {segmentation!r}"
    )


def _strip_topic_substrings(question, topic_entities):
    """Case-insensitive substring removal of each topic name from the question."""
    if not topic_entities:
        return question
    out = question
    for t in topic_entities:
        if not t:
            continue
        out = re.sub(re.escape(t), "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _question_fragments(question, topic_entities, processing, strip_topic):
    """Return the question fragments under ``processing`` and ``strip_topic``."""
    if processing not in _VALID_QUESTION_PROCESSING:
        raise ValueError(
            f"question_processing must be one of {_VALID_QUESTION_PROCESSING}, "
            f"got {processing!r}"
        )

    if strip_topic and processing in ("full", "halves"):
        q = _strip_topic_substrings(question, topic_entities)
    else:
        q = question

    if processing == "full":
        return [q]

    if processing == "halves":
        tokens = q.split()
        if len(tokens) < 2:
            return [q]
        mid = len(tokens) // 2
        return [" ".join(tokens[:mid]), " ".join(tokens[mid:])]

    # processing == "ngram": alphanumeric tokens, lowered, n=2..5
    tokens = re.findall(r"[A-Za-z0-9]+", question.lower())
    ngrams = []
    for n in (2, 3, 4, 5):
        if len(tokens) < n:
            continue
        for i in range(len(tokens) - n + 1):
            ngrams.append(" ".join(tokens[i:i + n]))
    if not ngrams:
        return [question]
    return ngrams


# Public entry point

def score_relations(question, relations, topic_entities, encoder,
                    use_verbalization=False,
                    verbalization_map=None,
                    relation_segmentation="full",
                    question_processing="full",
                    strip_topic=False,
                    candidate_aggregation="max",
                    return_per_candidate=False):
    """Score every relation against the question; returns ``{relation: float}``."""
    # argument validation
    if relation_segmentation not in _VALID_RELATION_SEGMENTATION:
        raise ValueError(
            f"relation_segmentation must be one of {_VALID_RELATION_SEGMENTATION}, "
            f"got {relation_segmentation!r}"
        )
    if question_processing not in _VALID_QUESTION_PROCESSING:
        raise ValueError(
            f"question_processing must be one of {_VALID_QUESTION_PROCESSING}, "
            f"got {question_processing!r}"
        )
    if use_verbalization and verbalization_map is None:
        raise ValueError(
            "verbalization_map must be provided when use_verbalization=True"
        )

    relations = list(relations)
    if not relations:
        return {}

    # question side: produce fragments once for the whole call
    q_fragments = _question_fragments(
        question,
        topic_entities or [],
        processing=question_processing,
        strip_topic=strip_topic,
    )
    if not q_fragments:
        return {r: 0.0 for r in relations}

    # relation side: fragments per relation with owner index
    # rel_frag_owners[k] = index into `relations` for the k-th fragment
    # rel_frag_texts[k]  = the text of the k-th fragment
    rel_frag_owners = []
    rel_frag_texts = []
    verb_cand_owners = set()      # owners whose fragments are verbalization candidates
    for ri, r in enumerate(relations):
        if use_verbalization and r in verbalization_map:
            # verbalized text used as-is; a list value becomes one fragment per candidate
            v = verbalization_map[r]
            cands = v if isinstance(v, list) else [v]
            if len(cands) > 1:
                verb_cand_owners.add(ri)
            for c in cands:
                rel_frag_owners.append(ri)
                rel_frag_texts.append(c)
        else:
            fragments = _relation_fragments(r, relation_segmentation)
            for f in fragments:
                rel_frag_owners.append(ri)
                rel_frag_texts.append(f)

    # initialise scores; relations with no fragments stay at 0
    rel_to_sim = {r: 0.0 for r in relations}
    if not rel_frag_texts:
        return rel_to_sim

    # batch encode both sides
    q_emb = encoder.encode(
        q_fragments,
        batch_size=256,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    r_emb = encoder.encode(
        rel_frag_texts,
        batch_size=256,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    q_emb = np.asarray(q_emb)
    r_emb = np.asarray(r_emb)

    # NaN/inf in embeddings: zero out this question's scores
    if not (np.isfinite(q_emb).all() and np.isfinite(r_emb).all()):
        import sys
        print(
            f"[step1] WARNING: NaN/inf in fp16 embeddings for "
            f"q={question[:80]!r}; zeroing rel_to_sim for this question",
            file=sys.stderr, flush=True,
        )
        return {r: 0.0 for r in relations}

    # cosine matrix
    cos = r_emb @ q_emb.T   # shape (n_rel_frag, n_q_frag)

    # per fragment: max over question fragments
    per_frag_max = cos.max(axis=1)   # shape (n_rel_frag,)

    # group per-fragment scores per relation by owner, clipped to [0,1]
    per_rel = {ri: [] for ri in range(len(relations))}
    for owner, score in zip(rel_frag_owners, per_frag_max):
        per_rel[owner].append(min(max(float(score), 0.0), 1.0))

    if return_per_candidate:
        # ordered per-candidate clipped scores
        return {relations[ri]: per_rel[ri] for ri in range(len(relations))}

    # aggregate per relation
    def _agg(frags, is_cand):
        if not frags:
            return 0.0
        if is_cand and len(frags) > 1 and candidate_aggregation != "max":
            a = candidate_aggregation
            if a == "mean":  return sum(frags) / len(frags)
            if a == "cand1": return frags[0]
            if a == "cand2": return frags[1] if len(frags) > 1 else frags[-1]
            if a == "cand3": return frags[2] if len(frags) > 2 else frags[-1]
        return max(frags)

    return {relations[ri]: _agg(per_rel[ri], ri in verb_cand_owners)
            for ri in range(len(relations))}

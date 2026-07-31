#!/usr/bin/env python3
"""Propagation convergence-round distribution reported in the supplement, validating
the 5-round propagation cap.
Replays the retrieval propagation (product path aggregation, bidirectional-max: forward pass plus
reverse pass on the transpose, per-node max) and counts, per question, the relaxation rounds until
the score vector reaches a fixpoint, with no cap. A question's convergence round is the max over its
topic-by-direction passes. Reports the round distribution for CWQ and WebQSP against the 5-round
cap."""
import json, os, sys, statistics as st
from collections import Counter
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_DS = dict(
    cwq=("data/cache",
         "data/cwq_subgraphs.json",
         "data/cwq_gold.jsonl"),
    webqsp=("data/cache",
            "data/webqsp_subgraphs.json",
            "data/webqsp_gold.jsonl"),
)
HARD_CAP = 100  # safety upper bound

def rounds_one_pass(Wcoo, topic_idx, N):
    """Product-mode relaxation from one topic; return #rounds to fixpoint."""
    rows = Wcoo.row; cols = Wcoo.col; vals = Wcoo.data
    score = np.zeros(N); score[topic_idx] = 1.0
    for it in range(HARD_CAP):
        new = score.copy()
        cand = score[rows] * vals
        np.maximum.at(new, cols, cand)
        if np.allclose(new, score):
            return it
        score = new
    return HARD_CAP

def analyze(ds):
    root, sg, gold = _DS[ds]
    os.environ["POPRAG_CACHE_ROOT"] = root
    from poprag.data import load_questions_with_golds, load_relations_cache
    from poprag.graph import build_graph
    cache = load_relations_cache("4b67f26c2c4a") or {}
    qs = load_questions_with_golds(sg, gold)
    q_rounds = []
    by_topics = {}   # #topics -> list of rounds
    for qd in qs:
        triples = qd.get("triples") or []
        r2s = cache.get(qd["qid"])
        if r2s is None or not triples:
            continue
        Wq, node_index = build_graph(triples, r2s, direction="bidirectional-max", aggregation="max")
        if Wq.shape[0] == 0:
            continue
        topics_idx = [node_index[t] for t in (qd.get("topic_entities") or []) if t in node_index]
        if not topics_idx:
            continue
        N = Wq.shape[0]
        Wc = Wq.tocoo(); Wtc = Wq.T.tocoo()
        mx = 0
        for ti in topics_idx:
            mx = max(mx, rounds_one_pass(Wc, ti, N), rounds_one_pass(Wtc, ti, N))
        q_rounds.append(mx)
        by_topics.setdefault(len(topics_idx), []).append(mx)
    arr = sorted(q_rounds)
    n = len(arr)
    def pct(p): return arr[min(n-1, int(p*n))]
    dist = Counter(arr)
    print(f"\n===== {ds.upper()} (n={n}) =====")
    print(f"mean={st.mean(arr):.2f}  median={st.median(arr)}  P90={pct(0.90)}  max={arr[-1]}")
    print(f"share needing >5 rounds: {100*sum(1 for r in arr if r>5)/n:.2f}%  ({sum(1 for r in arr if r>5)})")
    print("round histogram:", dict(sorted(dist.items())))
    print("by #topics (mean rounds):", {k: round(st.mean(v),2) for k,v in sorted(by_topics.items())})
    return dict(n=n, mean=st.mean(arr), median=st.median(arr), p90=pct(0.90), max=arr[-1],
                over5=sum(1 for r in arr if r>5), hist=dict(sorted(dist.items())))

def main():
    out = {ds: analyze(ds) for ds in ("cwq", "webqsp")}
    json.dump(out, open("data/t7_convergence.json", "w"), indent=2)
    print("\n=== T7_CONVERGENCE_DONE ===")

if __name__ == "__main__":
    main()

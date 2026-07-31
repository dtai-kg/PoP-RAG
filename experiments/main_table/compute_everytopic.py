#!/usr/bin/env python3
"""Fraction of gold answers reachable from every topic entity, for the appendix
scoring-operator attribution.
Restricts to questions with >=2 topic entities in the graph; for each gold in the graph checks
whether an undirected path (plain BFS) reaches it from every one of those topics. Runs CWQ then
CSQA under the same rule; CSQA gold = text of the correct choice."""
import json, os, sys
from collections import defaultdict, deque
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def norm(s): return " ".join(str(s or "").lower().split())

def undirected_reach(triples):
    adj = defaultdict(set); nodes = set()
    for t in triples:
        if len(t) < 3: continue
        h, v = norm(t[0]), norm(t[2])
        if h == v: continue
        adj[h].add(v); adj[v].add(h); nodes.add(h); nodes.add(v)
    return adj, nodes

def reach_from(adj, src):
    seen = {src}; dq = deque([src])
    while dq:
        u = dq.popleft()
        for w in adj.get(u, ()):
            if w not in seen: seen.add(w); dq.append(w)
    return seen

def analyze(questions, label, min_topics=2):
    # questions: list of (topics, triples, golds)
    n_q = 0; gold_tot = 0; gold_every = 0
    for topics, triples, golds in questions:
        adj, nodes = undirected_reach(triples)
        tin = [norm(t) for t in topics if norm(t) in nodes]
        if len(tin) < min_topics: continue
        n_q += 1
        reach = {t: reach_from(adj, t) for t in tin}
        for g in set(norm(x) for x in golds if x):
            if g not in nodes: continue
            gold_tot += 1
            if all(g in reach[t] for t in tin): gold_every += 1
    print(f"{label}: multi-topic questions (>={min_topics} topics)={n_q}; gold answers present={gold_tot}; "
          f"reachable from EVERY topic = {gold_every} ({100*gold_every/max(gold_tot,1):.1f}%)")
    return 100*gold_every/max(gold_tot,1)

def main():
    # CWQ
    os.environ["POPRAG_CACHE_ROOT"] = "data/cache"
    from poprag.data import load_questions_with_golds
    qs = load_questions_with_golds("data/cwq_subgraphs.json",
                                   "data/cwq_gold.jsonl")
    cwq_q = [(qd.get("topic_entities") or [], qd.get("triples") or [], qd.get("golds") or []) for qd in qs]
    analyze(cwq_q, "CWQ (reference)")
    # CSQA
    subs = json.load(open("data/inputs/csqa_subgraphs.json"))
    csqa_q = []
    for s in subs:
        ch = {c["label"]: c["text"] for c in (s.get("choices") or [])}
        gold = ch.get(s.get("answerKey"))
        csqa_q.append((s.get("q_entity") or [], s.get("graph_triples") or [], [gold] if gold else []))
    analyze(csqa_q, "CSQA")
    print("\n=== EVERYTOPIC_DONE ===")

if __name__ == "__main__":
    main()

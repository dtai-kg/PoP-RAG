#!/usr/bin/env python3
"""Main-text CSQA / ConceptNet statistics (one-hop share of gold answers and mean
topic-entity count).
Reads the CSQA subgraphs, gold = text of the correct choice (choices[answerKey].text),
cross-checked against the gold file when present. Reports the gold-answer hop distribution
(1/2/>=3-hop) with answerable fraction, where hop is the max-product path length from a topic
(edge cost -log relation similarity), and per-question topic-entity count (raw and in-graph)."""
import json, os, sys, math, statistics as st
from collections import defaultdict, Counter
from heapq import heappush, heappop
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poprag.scoring import score_relations
from poprag.data import load_encoder
SUB = "data/inputs/csqa_subgraphs.json"; EPS = 1e-6

def norm(s): return " ".join(str(s or "").lower().split())

def dij(adj, srcs, goals):
    dist = {s: 0.0 for s in srcs}; prev = {s: None for s in srcs}
    h = [(0.0, s) for s in srcs]; import heapq; heapq.heapify(h); goalset = set(goals)
    while h:
        d, u = heappop(h)
        if d > dist.get(u, 1e18) + 1e-12: continue
        for v, c in adj.get(u, ()):
            nd = d + c
            if nd + 1e-12 < dist.get(v, 1e18): dist[v] = nd; prev[v] = u; heappush(h, (nd, v))
    out = {}
    for g in goalset:
        if g in dist:
            n = 0; cur = g
            while prev.get(cur) is not None: n += 1; cur = prev[cur]
            out[g] = n
    return out

def main():
    subs = json.load(open(SUB))
    # gold = correct choice
    gld = {}
    for s in subs:
        ak = s.get("answerKey")
        ch = {c["label"]: c["text"] for c in (s.get("choices") or [])}
        gld[s["id"]] = ch.get(ak)
    # cross-check gold file
    gf = "data/inputs/csqa_gold.jsonl"
    match = tot = 0
    if os.path.exists(gf):
        gj = {}
        for l in open(gf):
            if l.strip(): d = json.loads(l); gj[str(d.get("id") or d.get("qid"))] = d
        for s in subs:
            g2 = gj.get(s["id"], {})
            gn = g2.get("gold_names") or g2.get("answer") or g2.get("gold") or []
            if isinstance(gn, str): gn = [gn]
            if gld[s["id"]] and gn: tot += 1; match += (norm(gld[s["id"]]) in [norm(x) for x in gn])
        print(f"(c) gold=choices[answerKey].text matches csqa_gold.jsonl on {match}/{tot} questions")
    else:
        print("(c) csqa_gold.jsonl not found; using choices[answerKey].text as gold")

    enc = load_encoder("BAAI/bge-large-en-v1.5", device="cpu")
    hopc = defaultdict(int); unreach = 0; nogold = 0
    tcounts = []; tcounts_ingraph = []
    for s in subs:
        tris = s.get("graph_triples") or []
        nodes = set(); rels = set()
        for t in tris:
            if len(t) < 3: continue
            nodes.add(norm(t[0])); nodes.add(norm(t[2])); rels.add(t[1])
        topics = [norm(t) for t in (s.get("q_entity") or [])]
        tcounts.append(len(set(topics)))
        tin = [t for t in set(topics) if t in nodes]
        tcounts_ingraph.append(len(tin))
        gold = norm(gld.get(s["id"]))
        if not gold: nogold += 1; continue
        if gold not in nodes:
            unreach += 1; continue
        # path weights
        r2s = score_relations(s["question"], sorted(rels), s.get("q_entity") or [], enc,
            relation_segmentation="full", question_processing="full", strip_topic=True, candidate_aggregation="max")
        adj = defaultdict(list); pw = {}
        for t in tris:
            if len(t) < 3: continue
            u, r, v = norm(t[0]), t[1], norm(t[2])
            if u == v: continue
            w = min(max(float(r2s.get(r, 0.0)), 0.0), 1.0); k = (u, v) if u <= v else (v, u)
            if k not in pw or w > pw[k]: pw[k] = w
        for (x, y), w in pw.items():
            c = -math.log(max(w, EPS)); adj[x].append((y, c)); adj[y].append((x, c))
        if not tin:
            unreach += 1; continue
        lens = dij(adj, tin, [gold])
        if gold not in lens: unreach += 1; continue
        h = lens[gold]; hopc[1 if h == 1 else (2 if h == 2 else 3)] += 1

    n = len(subs); reach = sum(hopc.values())
    print(f"\n(a) CSQA gold-answer hop distribution (N={n}, gold present+reachable={reach}):")
    for b, lab in ((1,"1-hop"),(2,"2-hop"),(3,">=3-hop")):
        print(f"    {lab:<8} {hopc[b]:>5}  ({100*hopc[b]/n:.1f}% of all, {100*hopc[b]/reach:.1f}% of reachable)")
    print(f"    unreachable/absent: {unreach+nogold}  ({100*(unreach+nogold)/n:.1f}%)")
    print(f"    answerable (gold reachable): {100*reach/n:.1f}%")

    print(f"\n(b) #topic-entity per question (q_entity):")
    print(f"    mean={st.mean(tcounts):.2f} median={st.median(tcounts)} max={max(tcounts)}  "
          f"hist={dict(sorted(Counter(tcounts).items()))}")
    print(f"    #topics ACTUALLY in graph: mean={st.mean(tcounts_ingraph):.2f} median={st.median(tcounts_ingraph)} "
          f"single-topic questions={100*sum(1 for x in tcounts_ingraph if x==1)/n:.1f}%  multi-topic={100*sum(1 for x in tcounts_ingraph if x>1)/n:.1f}%")
    print("\n=== CSQA_STATS_DONE ===")

if __name__ == "__main__":
    main()

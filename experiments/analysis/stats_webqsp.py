#!/usr/bin/env python3
"""Supplement Table 2: WebQSP test-set statistics (single row, no question-type breakdown).
Topics are the subgraph q_entity, golds the subgraph a_entity, edge weights the step-1
relation-similarity cache; hop is the max-product hop from stats_cwq.question_hop. Reports hop
distribution, average number of answers, answerable fraction, and multi-topic fraction. No LLM."""
import json, os, sys
os.environ["POPRAG_CACHE_ROOT"] = "data/cache"
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poprag.data import load_relations_cache
from stats_cwq import question_hop
SUB = "data/webqsp_subgraphs.json"
subs = json.load(open(SUB))
cache = load_relations_cache("4b67f26c2c4a") or {}
n_total = 0; ans = 0; unreach = 0; hops = []; nans = []; multitopic = 0
for s in subs:
    qid = s.get("id")
    if not qid: continue
    n_total += 1
    topics = [t for t in (s.get("q_entity") or []) if t]
    golds = [g for g in (s.get("a_entity") or []) if g]
    triples = [t for t in (s.get("graph_triples") or []) if isinstance(t, (list, tuple)) and len(t) >= 3]
    if len(topics) >= 2: multitopic += 1
    nans.append(len(golds))
    hop, answerable = question_hop(topics, triples, golds, cache.get(qid, {}))
    if answerable: ans += 1
    if hop is None: unreach += 1
    else: hops.append(hop)
n = len(hops)
h1 = sum(1 for h in hops if h == 1) / n * 100 if n else 0
h2 = sum(1 for h in hops if h == 2) / n * 100 if n else 0
h3 = sum(1 for h in hops if h >= 3) / n * 100 if n else 0
print(f"WebQSP test stats (n_total={n_total})")
print(f"{'1hop':>6} {'2hop':>6} {'>=3hop':>6} | {'Avg#Ans':>7} {'Answerable%':>11} {'unreach':>7} {'multi-topic%':>12}")
print(f"{h1:>6.1f} {h2:>6.1f} {h3:>6.1f} | {sum(nans)/len(nans):>7.1f} {ans/n_total*100:>11.1f} {unreach:>7} {multitopic/n_total*100:>12.1f}")
print("(hop-dist denominator = reachable; answerable% = reachable/total)")
print("=== STATS_WEBQSP_DONE ===")

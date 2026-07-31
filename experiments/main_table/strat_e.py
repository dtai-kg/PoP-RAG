#!/usr/bin/env python3
"""Main-text stratified Hit/F1 by gold-answer hop and topic count for four methods
(PoP-RAG / GNN-RAG / GNN-RAG+RA / GCR), plus the no-retrieval (vanilla) benefit deltas.
Reads each method's prediction records (fp16 Qwen-72B) and scores every question against a shared
gold. Hit is a one-directional substring match on the joined answer pieces; F1 is macro comma-set
match. Each question is bucketed by gold-answer hop (max-product path length; buckets 0/1/2/>=3,
unreachable separate) and topic-entity count (single vs multi); cells are printed for the overall
set, each stratum, and the topic-by-hop cross (CWQ). When vanilla records are present, adds a
PoP-RAG-minus-vanilla Hit/F1 delta per stratum and mean answers per question. Run per dataset:
--dataset {cwq|webqsp}."""
import argparse, json, os, sys, math, re, string, statistics as st
from collections import defaultdict
from heapq import heappush, heappop

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--dataset", default="cwq")
_pa, _ = _pre.parse_known_args()
DS = _pa.dataset
CFG = dict(
    cwq=dict(cache="data/cache",
             subg="data/cwq_subgraphs.json",
             parq="data/cwq_retrieval.parquet",
             gold="data/cwq_gold.jsonl",
             preds=dict(poprag="data_base_cwq.jsonl",
                        gnn="data/gnn_base_cwq_fp16.jsonl",
                        gnn_ra="data/gnn_ra_cwq_fp16.jsonl",
                        gcr="data/gcr_cwq_fp16.jsonl")),
    webqsp=dict(cache="data/cache",
                subg="data/webqsp_subgraphs.json",
                parq="data/wqcap2/main_wq.parquet",
                gold="data/webqsp_gold.jsonl",
                preds=dict(poprag="data_base_wq.jsonl",
                           gnn="data/gnn_base_wq_fp16.jsonl",
                           gnn_ra="data/gnn_ra_wq_fp16.jsonl",
                           gcr="data/gcr_wq_fp16.jsonl")),
)[DS]
os.environ["POPRAG_CACHE_ROOT"] = CFG["cache"]
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pyarrow.parquet as pq
from poprag.data import load_relations_cache
from evaluation.metrics import eval_question, _pred_list, _match_rog


def _rejoin_hit(pred, golds):
    """Hit on the joined answer pieces."""
    j = " ".join(_pred_list(pred))
    return 1 if any(_match_rog(j, g) for g in golds) else 0
EPS = 1e-6
VAN = {"cwq": "data/records_cwq_van.jsonl",
       "webqsp": "data/records_webqsp_van.jsonl"}[DS]

# hop
def dijkstra_lengths(adj, src, goals):
    dist = {src: 0.0}; prev = {src: None}; pqh = [(0.0, src)]; goalset = set(goals)
    while pqh:
        d, u = heappop(pqh)
        if d > dist.get(u, 1e18) + 1e-12: continue
        for v, c in adj.get(u, ()):
            nd = d + c
            if nd + 1e-12 < dist.get(v, 1e18):
                dist[v] = nd; prev[v] = u; heappush(pqh, (nd, v))
    out = {}
    for g in goalset:
        if g in dist:
            n = 0; cur = g
            while prev.get(cur) is not None: n += 1; cur = prev[cur]
            out[g] = n
    return out

def hop_bucket(topics, triples, golds, wq):
    pair_w = {}; nodes = set()
    for tr in triples:
        if len(tr) < 3: continue
        h, r, tt = tr[0], tr[1], tr[2]
        if h == tt: continue
        nodes.add(h); nodes.add(tt)
        w = min(max(float(wq.get(r, 0.0)), 0.0), 1.0)
        k = (h, tt) if h <= tt else (tt, h)
        if k not in pair_w or w > pair_w[k]: pair_w[k] = w
    adj = defaultdict(list)
    for (x, y), w in pair_w.items():
        c = -math.log(max(w, EPS)); adj[x].append((y, c)); adj[y].append((x, c))
    tset = [t for t in topics if t in nodes]
    glist = [g for g in golds if g not in set(topics)]
    n_topic_golds = len(golds) - len(glist)
    per_gold = defaultdict(list)
    for t in tset:
        for g, L in dijkstra_lengths(adj, t, [g for g in glist if g in nodes]).items():
            per_gold[g].append(L)
    reach = {g: v for g, v in per_gold.items() if v}
    if not reach and not n_topic_golds:
        return "unreach"
    hop_max = max([max(v) for v in reach.values()] + ([0] if n_topic_golds else []))
    return 0 if hop_max == 0 else (1 if hop_max == 1 else (2 if hop_max == 2 else 3))

# load strata
t = pq.read_table(CFG["parq"], columns=["qid", "gold_marks"])
golds_map = {q: ((json.loads(g) if g else {}).get("golds") or [])
             for q, g in zip(t.column("qid").to_pylist(), t.column("gold_marks").to_pylist())}
subg = {r["id"]: (list(r.get("q_entity") or []), r.get("graph_triples") or [])
        for r in json.load(open(CFG["subg"]))}
wqcache = load_relations_cache("4b67f26c2c4a") or {}
print(f"[{DS}] parq_qids={len(golds_map)} subg={len(subg)} wqcache={len(wqcache)}", flush=True)

hop_of = {}; ntopic_of = {}
for q in golds_map:
    if q not in subg or not golds_map[q]:
        continue
    topics, triples = subg[q]
    ntopic_of[q] = len(topics)
    hop_of[q] = hop_bucket(topics, triples, golds_map[q], wqcache.get(q, {}) or {})

# eval golds
def lg(p):
    g = {}
    for l in open(p):
        d = json.loads(l); q = d.get("id") or d.get("qid"); n = d.get("gold_names") or d.get("a_entity") or []
        if q: g[q] = [x for x in n if x]
    return g
EVGOLD = lg(CFG["gold"])

def load_pred(p):
    d = {}
    for l in open(p):
        l = l.strip()
        if not l: continue
        r = json.loads(l); q = r.get("id") or r.get("qid")
        d[q] = r.get("pred") or r.get("prediction") or r.get("response")
    return d

# per-question (hit,f1) per method
METH = ["poprag", "gnn", "gnn_ra", "gcr"]
scores = {}  # method -> qid -> (hit,f1)
for m in METH:
    preds = load_pred(CFG["preds"][m])
    s = {}
    for q, golds in EVGOLD.items():
        if not golds: continue
        e = eval_question(preds.get(q), golds)
        s[q] = (_rejoin_hit(preds.get(q), golds), e["f1"]) if e else (0, 0.0)
    scores[m] = s
    print(f"[{DS}] loaded {m}: preds={len(preds)} scored={len(s)}", flush=True)

# vanilla
van_score = {}; van_nans = {}; poprag_nans = {}
if os.path.exists(VAN):
    vpred = load_pred(VAN)
    for q, golds in EVGOLD.items():
        if not golds: continue
        e = eval_question(vpred.get(q), golds)
        van_score[q] = (_rejoin_hit(vpred.get(q), golds), e["f1"]) if e else (0, 0.0)
        van_nans[q] = len(_pred_list(vpred.get(q)))
    pp = load_pred(CFG["preds"]["poprag"])
    for q in EVGOLD:
        poprag_nans[q] = len(_pred_list(pp.get(q)))
    print(f"[{DS}] vanilla loaded: scored={len(van_score)}", flush=True)
else:
    print(f"[{DS}] vanilla records MISSING ({VAN}) -- F section skipped", flush=True)

# stratification universe
uni = [q for q in hop_of if q in ntopic_of and all(q in scores[m] for m in METH)]
print(f"[{DS}] stratification universe N={len(uni)} (of {len(EVGOLD)} eval-gold qids)", flush=True)

def cell(qids):
    return {m: (len(qids),
                round(100 * st.mean([scores[m][q][0] for q in qids]), 2) if qids else 0,
                round(100 * st.mean([scores[m][q][1] for q in qids]), 2) if qids else 0)
            for m in METH}

def show(name, qids):
    if not qids:
        print(f"  {name:34s} n=0"); return
    c = cell(qids)
    parts = " | ".join(f"{m}:{c[m][1]:.2f}/{c[m][2]:.2f}" for m in METH)
    print(f"  {name:34s} n={len(qids):4d}   {parts}")

def sel(**kw):
    out = []
    for q in uni:
        if "hop" in kw and hop_of[q] not in kw["hop"]: continue
        if "multi" in kw:
            ismulti = ntopic_of[q] >= 2
            if kw["multi"] != ismulti: continue
        out.append(q)
    return out

print(f"\n========== {DS.upper()} stratified Hit/F1 (poprag | gnn | gnn_ra | gcr) ==========")
print("[overall]"); show("ALL", uni)
print("[by hop bucket]  (0=gold==topic, unreach=not reachable)")
for h, nm in [({0}, "0-hop (gold=topic)"), ({1}, "1-hop"), ({2}, "2-hop"), ({3}, ">=3-hop")]:
    show(nm, sel(hop=h))
show("unreachable", [q for q in uni if hop_of[q] == "unreach"])
print("[by topic count]")
show("single-topic", sel(multi=False)); show("multi-topic", sel(multi=True))
if DS == "cwq":
    print("[cross: topic x hop]  (multihop = 2 or >=3)")
    show("single-topic x 1-hop", sel(multi=False, hop={1}))
    show("single-topic x multihop", sel(multi=False, hop={2, 3}))
    show("multi-topic x 1-hop", sel(multi=True, hop={1}))
    show("multi-topic x multihop", sel(multi=True, hop={2, 3}))

# vanilla baseline + PoP-RAG minus vanilla
if van_score:
    uf = [q for q in uni if q in van_score]
    def showF(name, qids):
        if not qids:
            print(f"  {name:34s} n=0"); return
        vh = 100 * st.mean([van_score[q][0] for q in qids]); vf = 100 * st.mean([van_score[q][1] for q in qids])
        ph = 100 * st.mean([scores["poprag"][q][0] for q in qids]); pf = 100 * st.mean([scores["poprag"][q][1] for q in qids])
        print(f"  {name:34s} n={len(qids):4d}   vanilla:{vh:.2f}/{vf:.2f}  poprag:{ph:.2f}/{pf:.2f}  "
              f"(poprag-van Hit={ph-vh:+.2f} F1={pf-vf:+.2f})")
    print(f"\n========== {DS.upper()} [F] no-retrieval vanilla vs PoP-RAG (uf N={len(uf)}) ==========")
    print(f"  mean answers/q: vanilla={st.mean([van_nans[q] for q in uf]):.2f}  "
          f"poprag={st.mean([poprag_nans[q] for q in uf]):.2f}")
    showF("ALL", uf)
    print("[by hop]")
    for h, nm in [({0}, "0-hop"), ({1}, "1-hop"), ({2}, "2-hop"), ({3}, ">=3-hop")]:
        showF(nm, [q for q in uf if hop_of[q] in h])
    showF("unreachable", [q for q in uf if hop_of[q] == "unreach"])
    print("[by topic]")
    showF("single-topic", [q for q in uf if ntopic_of[q] < 2])
    showF("multi-topic", [q for q in uf if ntopic_of[q] >= 2])
    if DS == "cwq":
        print("[cross]")
        showF("single x 1-hop", [q for q in uf if ntopic_of[q] < 2 and hop_of[q] == 1])
        showF("single x multihop", [q for q in uf if ntopic_of[q] < 2 and hop_of[q] in (2, 3)])
        showF("multi x 1-hop", [q for q in uf if ntopic_of[q] >= 2 and hop_of[q] == 1])
        showF("multi x multihop", [q for q in uf if ntopic_of[q] >= 2 and hop_of[q] in (2, 3)])
print(f"=== STRAT_E_{DS}_DONE ===")

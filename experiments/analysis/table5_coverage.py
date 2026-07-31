#!/usr/bin/env python3
"""Supplement Table 5: answer coverage (%) under path-level x topic-level scoring operators,
over the answerable subset stratified by topic structure and hop.
Candidates come from retrieve_one reusing the step-1 relation cache; coverage counts a gold as a
RoG-normalized substring of the prompt body (base template, 15 candidates, sibling_cap 5). Four
combos are swept: path aggregation in {product, mean} x topic aggregation in {mean, product}.
Questions are stratified by topic count (single=1, multi>=2) and hop. Two modes:
--chunk-id/--num-chunks computes one shard; --aggregate prints the stratified grid."""
import argparse, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="cwq")
ap.add_argument("--num-chunks", type=int, default=1)
ap.add_argument("--chunk-id", type=int, default=0)
ap.add_argument("--aggregate", action="store_true")
ap.add_argument("--out-dir", default="data/t5cov")
args = ap.parse_args()
DS = args.dataset

CFGDS = dict(
    cwq=dict(cache="data/cache",
             subg="data/cwq_subgraphs.json",
             gold="data/cwq_gold.jsonl"),
    webqsp=dict(cache="data/cache",
                subg="data/webqsp_subgraphs.json",
                gold="data/webqsp_gold.jsonl"),
)[DS]
os.environ["POPRAG_CACHE_ROOT"] = CFGDS["cache"]
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import re, string, math
from collections import defaultdict
from heapq import heappush, heappop
from poprag.config import Config
from poprag.pipeline import retrieve_one
from poprag.data import load_questions_with_golds, load_relations_cache
from poprag.prompting import build_prompt, DEFAULT_CFG

BASE = dict(candidate_aggregation="max", cvt_passthrough_rank="propagated",
    direction="bidirectional-max", edge_aggregation="max",
    encoder="BAAI/bge-large-en-v1.5", exclude_cvt=False, k_nodes=20, max_hops=5,
    multi_topic_aggregation="mean", path_aggregation="product",
    path_reconstruction="dijkstra", question_processing="full",
    relation_segmentation="full", sibling=True, sibling_cap=5,
    sibling_direction="both", sibling_weight_source="original",
    strip_topic=True, use_verbalization=False, verbalization_map="")
COMBOS = [("product", "mean"), ("product", "product"), ("mean", "mean"), ("mean", "product")]

def gnorm(s):
    s = (s or "").lower(); s = "".join(c for c in s if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
def covered(body, golds):
    nb = gnorm(body); return any(gnorm(g) in nb for g in golds if g)
RCFG = dict(DEFAULT_CFG); RCFG.update(prompt_template="base", n_candidates=15, sibling_cap=5, include_sibling=True)

_EPS = 1e-6
def _dij_lengths(adj, src, goals):
    dist = {src: 0.0}; hop = {src: 0}; pqh = [(0.0, src)]; gs = set(goals)
    while pqh:
        d, u = heappop(pqh)
        if d > dist.get(u, 1e18) + 1e-12: continue
        for v, c in adj.get(u, ()):
            nd = d + c
            if nd + 1e-12 < dist.get(v, 1e18):
                dist[v] = nd; hop[v] = hop[u] + 1; heappush(pqh, (nd, v))
    return {g: hop[g] for g in gs if g in hop}

def hop_str(topics, triples, golds, rts):
    """Stratification hop bucket ("0"/"1"/"2"/">=3"/"unreach"): undirected max-product graph,
    per-gold MAX over topics, question MIN over golds."""
    pair_w = {}; nodes = set()
    for tr in triples:
        if len(tr) < 3: continue
        h, r, tt = tr[0], tr[1], tr[2]
        if h == tt: continue
        nodes.add(h); nodes.add(tt)
        w = min(max(float(rts.get(r, 0.0)), 0.0), 1.0)
        k = (h, tt) if h <= tt else (tt, h)
        if k not in pair_w or w > pair_w[k]: pair_w[k] = w
    adj = defaultdict(list)
    for (x, y), w in pair_w.items():
        c = -math.log(max(w, _EPS)); adj[x].append((y, c)); adj[y].append((x, c))
    tset = [t for t in topics if t in nodes]
    tops = set(topics)
    glist = [g for g in golds if g not in tops]
    per = defaultdict(list)
    for t in tset:
        for g, L in _dij_lengths(adj, t, [g for g in glist if g in nodes]).items():
            per[g].append(L)
    gh = {g: max(v) for g, v in per.items() if v}
    for g in golds:
        if g in tops: gh[g] = 0
    if not gh:
        return "unreach"
    hq = min(gh.values())
    return "0" if hq == 0 else ("1" if hq == 1 else ("2" if hq == 2 else ">=3"))

# aggregate mode
if args.aggregate:
    per = {}
    for dsname in ("cwq", "webqsp"):
        rows = []
        d = args.out_dir
        for fn in sorted(os.listdir(d)):
            if fn.startswith(f"cov_{dsname}_c") and fn.endswith(".jsonl"):
                for l in open(os.path.join(d, fn)):
                    if l.strip(): rows.append(json.loads(l))
        per[dsname] = rows
    def strata(dsname):
        return ([("Single 1-hop", 1, {"1"}), ("Single >1-hop", 1, {"2", ">=3"}),
                 ("Multi 1-hop", 2, {"1"}), ("Multi >1-hop", 2, {"2", ">=3"})] if dsname == "cwq"
                else [("Single 1-hop", 1, {"1"}), ("Single >1-hop", 1, {"2", ">=3"})])
    for dsname in ("cwq", "webqsp"):
        rows = [r for r in per[dsname] if r["hop"] != "unreach"]   # answerable subset
        def sel(mult, hops):
            return [r for r in rows if ((r["ntopic"] >= 2) == (mult == 2)) and r["hop"] in hops]
        COLS = strata(dsname)
        bc = {b: sum(1 for r in rows if r["hop"] == b) for b in ("0", "1", "2", ">=3")}
        print(f"\n[{dsname}] answerable={len(rows)}  buckets {bc}  (0=gold==topic; unreach excluded)")
        print(f"[{dsname}] column Ns: " + "  ".join(f"{nm}={len(sel(m,h))}" for nm, m, h in COLS))
        print(f"#### TABLE 5 [{dsname.upper()}]  (K=15, kappa=5, answerable) ####")
        print("Path x Topic       " + "  ".join(f"{nm:>13}" for nm, _, _ in COLS))
        for ci, (pa_, ta) in enumerate(COMBOS):
            cells = []
            for nm, m, h in COLS:
                q = sel(m, h)
                cells.append("     n=0     " if not q else f"{100.0*sum(r['cov'][ci] for r in q)/len(q):13.2f}")
            print(f"{pa_:7} x {ta:7}  " + "  ".join(cells))
        # alt fold
        AC = [(nm.replace("1-hop", "1-hop*"), m, ({"0", "1"} if h == {"1"} else h)) for nm, m, h in COLS]
        print(f"[{dsname}] alt (1-hop includes gold=topic):")
        for ci, (pa_, ta) in enumerate(COMBOS):
            cells = []
            for nm, m, h in AC:
                q = sel(m, h)
                cells.append("     n=0     " if not q else f"{100.0*sum(r['cov'][ci] for r in q)/len(q):13.2f}")
            print(f"{pa_:7} x {ta:7}  " + "  ".join(cells))
    print("=== TABLE5_AGGREGATE_DONE ===")
    sys.exit(0)

# compute mode
cache = load_relations_cache("4b67f26c2c4a") or {}
subg = {r["id"]: (list(r.get("q_entity") or []), r.get("graph_triples") or [], r.get("question", ""),
                  [g for g in (r.get("a_entity") or []) if g])
        for r in json.load(open(CFGDS["subg"]))}
cov_gold = {}
for l in open(CFGDS["gold"]):
    if l.strip():
        d = json.loads(l); q = d.get("id") or d.get("qid")
        if q: cov_gold[q] = [x for x in (d.get("gold_names") or d.get("a_entity") or d.get("golds") or []) if x]
qs = load_questions_with_golds(CFGDS["subg"], CFGDS["gold"])
qs = [qd for i, qd in enumerate(qs) if i % args.num_chunks == args.chunk_id]
os.makedirs(args.out_dir, exist_ok=True)
outp = os.path.join(args.out_dir, f"cov_{DS}_c{args.chunk_id}.jsonl")
print(f"[{DS} chunk {args.chunk_id}/{args.num_chunks}] {len(qs)} questions -> {outp}", flush=True)
n = 0
with open(outp, "w") as fo:
    for qd in qs:
        q = qd["qid"]
        if q not in subg or q not in cov_gold or not cov_gold[q]:
            continue
        topics, triples, question, golds_node = subg[q]
        r2s = cache.get(q)
        hop = hop_str(topics, triples, golds_node, r2s or {})
        covs = []
        for (pa_, ta) in COMBOS:
            if r2s is None:
                covs.append(0); continue
            cfg = Config(**{**BASE, "path_aggregation": pa_, "multi_topic_aggregation": ta})
            out = retrieve_one(qd, cfg, rel_to_sim=r2s)
            _, user, _ = build_prompt(question, topics, out["candidates"], RCFG)
            covs.append(int(covered(user, cov_gold[q])))
        fo.write(json.dumps({"qid": q, "hop": hop, "ntopic": len(topics), "cov": covs}) + "\n")
        n += 1
        if n % 250 == 0: print(f"  {DS} c{args.chunk_id}: {n}", flush=True)
print(f"=== TABLE5_SHARD_{DS}_c{args.chunk_id}_DONE ({n}) ===", flush=True)

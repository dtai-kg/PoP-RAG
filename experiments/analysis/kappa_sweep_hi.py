#!/usr/bin/env python3
"""Supplement Table 4, high-kappa tail (kappa 6..10).
Re-runs retrieve_one with sibling_cap=15, then sweeps the render expansion kappa 0..10
(base template, 15 candidates, sibling_cap=kappa). Coverage = gold as RoG-normalized substring
of the prompt body. Runs in chunks; --aggregate reads the shards and prints the 0..10 curve."""
import argparse, json, os, re, string, sys
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="cwq")
ap.add_argument("--num-chunks", type=int, default=1)
ap.add_argument("--chunk-id", type=int, default=0)
ap.add_argument("--aggregate", action="store_true")
ap.add_argument("--out-dir", default="data")
a = ap.parse_args()
DS = a.dataset
CFGDS = dict(
    cwq=dict(cache="data/cache",
             subg="data/cwq_subgraphs.json",
             gold="data/cwq_gold.jsonl"),
    webqsp=dict(cache="data/cache",
                subg="data/webqsp_subgraphs.json",
                gold="data/webqsp_gold.jsonl"))[DS]
os.environ["POPRAG_CACHE_ROOT"] = CFGDS["cache"]
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poprag.prompting import build_prompt, DEFAULT_CFG
def gnorm(s):
    s = (s or "").lower(); s = "".join(c for c in s if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
def covered(body, golds):
    nb = gnorm(body); return any(gnorm(g) in nb for g in golds if g)
KAPPAS = list(range(0, 11))

if a.aggregate:
    for dsname in ("cwq", "webqsp"):
        agg = {k: [0, 0] for k in KAPPAS}  # covered, n
        for fn in sorted(os.listdir(a.out_dir)):
            if fn.startswith(f"kh_{dsname}_c") and fn.endswith(".jsonl"):
                for l in open(os.path.join(a.out_dir, fn)):
                    if not l.strip(): continue
                    d = json.loads(l)
                    for k in KAPPAS:
                        agg[k][0] += d["cov"][k]; agg[k][1] += 1
        print(f"{dsname}," + ",".join(f"{100.0*agg[k][0]/agg[k][1]:.2f}" if agg[k][1] else "NA" for k in KAPPAS))
    print("=== KAPPA_SWEEP_HI_AGG_DONE ===")
    sys.exit(0)

from poprag.config import Config
from poprag.pipeline import retrieve_one
from poprag.data import load_questions_with_golds, load_relations_cache
BASE = dict(candidate_aggregation="max", cvt_passthrough_rank="propagated", direction="bidirectional-max",
    edge_aggregation="max", encoder="BAAI/bge-large-en-v1.5", exclude_cvt=False, k_nodes=20, max_hops=5,
    multi_topic_aggregation="mean", path_aggregation="product", path_reconstruction="dijkstra",
    question_processing="full", relation_segmentation="full", sibling=True, sibling_cap=15,
    sibling_direction="both", sibling_weight_source="original", strip_topic=True,
    use_verbalization=False, verbalization_map="")
cache = load_relations_cache("4b67f26c2c4a") or {}
subg = {r["id"]: (list(r.get("q_entity") or []), r.get("question", "")) for r in json.load(open(CFGDS["subg"]))}
gold = {}
for l in open(CFGDS["gold"]):
    if l.strip():
        d = json.loads(l); q = d.get("id") or d.get("qid")
        if q: gold[q] = [x for x in (d.get("gold_names") or d.get("a_entity") or d.get("golds") or []) if x]
qs = load_questions_with_golds(CFGDS["subg"], CFGDS["gold"])
qs = [qd for i, qd in enumerate(qs) if i % a.num_chunks == a.chunk_id]
os.makedirs(a.out_dir, exist_ok=True)
outp = os.path.join(a.out_dir, f"kh_{DS}_c{a.chunk_id}.jsonl")
cfg = Config(**BASE)
print(f"[{DS} c{a.chunk_id}] {len(qs)} q -> {outp}", flush=True)
n = 0
with open(outp, "w") as fo:
    for qd in qs:
        q = qd["qid"]; g = gold.get(q)
        if not g or q not in subg: continue
        r2s = cache.get(q)
        if r2s is None:
            fo.write(json.dumps({"qid": q, "cov": [0]*len(KAPPAS)}) + "\n"); continue
        out = retrieve_one(qd, cfg, rel_to_sim=r2s)
        topics, question = subg[q]
        cov = []
        for k in KAPPAS:
            rc = dict(DEFAULT_CFG); rc.update(prompt_template="base", n_candidates=15, sibling_cap=k, include_sibling=(k > 0))
            _, user, _ = build_prompt(question, topics, out["candidates"], rc)
            cov.append(int(covered(user, g)))
        fo.write(json.dumps({"qid": q, "cov": cov}) + "\n")
        n += 1
        if n % 250 == 0: print(f"  {DS} c{a.chunk_id}: {n}", flush=True)
print(f"=== KH_{DS}_c{a.chunk_id}_DONE ({n}) ===", flush=True)

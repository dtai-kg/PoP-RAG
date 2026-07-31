#!/usr/bin/env python3
"""Main-text efficiency numbers: per-question retrieval latency and max-product
convergence rounds, CPU, no LLM.
Input is a subgraph file (CWQ or WebQSP). Step-1 relation scoring is timed on a
100-question sample; Steps 2-5 retrieval time and convergence rounds over the full set."""
import argparse, json, time, statistics, sys, collections
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poprag.config import enumerate_configs
from poprag.data import load_subgraphs, load_encoder
from poprag.scoring import score_relations
import poprag.propagation as P
from poprag.pipeline import retrieve_one

class CachingEncoder:
    """Memoise encode() per unique text."""
    def __init__(self, enc): self.enc = enc; self.cache = {}
    def encode(self, texts, **kw):
        texts = list(texts); out = [None]*len(texts); todo = []; idx = []
        for i, t in enumerate(texts):
            e = self.cache.get(t)
            if e is None: todo.append(t); idx.append(i)
            else: out[i] = e
        if todo:
            emb = self.enc.encode(todo, **kw)
            emb = np.asarray(emb)
            for j, i in enumerate(idx):
                self.cache[todo[j]] = emb[j]; out[i] = emb[j]
        return np.asarray(out)

ROUND_LOG = []
_orig = P._one_pass
def instr_one_pass(Wq, topic_idx, path_aggregation, max_hops):
    if path_aggregation != "product":
        return _orig(Wq, topic_idx, path_aggregation, max_hops)
    N = Wq.shape[0]; Wcoo = Wq.tocoo()
    rows = Wcoo.row.astype(np.int64); cols = Wcoo.col.astype(np.int64); vals = Wcoo.data.astype(np.float64)
    ne = vals.size
    score = np.zeros(N); score[topic_idx] = 1.0; used = 0
    for it in range(max_hops):
        new = score.copy()
        for k in range(ne):
            u = int(rows[k]); cand = score[u]*vals[k]; v = int(cols[k])
            if cand > new[v]: new[v] = cand
        used = it+1
        if np.allclose(new, score): break
        score = new
    score[topic_idx] = 0.0; ROUND_LOG.append(used); return score

def score_q(qd, cfg, enc):
    rels = sorted({t[1] for t in qd.get("triples", []) if len(t) >= 2})
    return score_relations(qd.get("question",""), rels, qd.get("topic_entities",[]), enc,
                           use_verbalization=cfg.use_verbalization,
                           relation_segmentation=cfg.relation_segmentation,
                           question_processing=cfg.question_processing,
                           strip_topic=cfg.strip_topic,
                           candidate_aggregation=cfg.candidate_aggregation)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subgraphs", required=True); ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    grid = json.load(open("data/grid_best.json"))
    cfg = enumerate_configs({k: v for k, v in grid.items() if not k.startswith("_")})[0]
    subs = load_subgraphs(args.subgraphs); qds = list(subs.values())
    if args.limit: qds = qds[:args.limit]
    for qd in qds: qd.setdefault("golds", [])
    raw_enc = load_encoder("BAAI/bge-large-en-v1.5", device="cpu")
    print(f"[{args.dataset}] {len(qds)} questions; encoding ...", flush=True)

    # Step-1 timing
    t1 = 0.0; n1 = min(100, len(qds))
    for qd in qds[:n1]:
        t0 = time.perf_counter(); score_q(qd, cfg, raw_enc); t1 += time.perf_counter()-t0

    # rel_to_sim precompute
    enc = CachingEncoder(raw_enc); rel_cache = {}
    for i, qd in enumerate(qds):
        rel_cache[qd["qid"]] = score_q(qd, cfg, enc)
        if (i+1) % 500 == 0: print(f"  encoded {i+1}/{len(qds)}", flush=True)

    # Steps 2-5 timing
    t25 = 0.0
    for qd in qds:
        t0 = time.perf_counter(); retrieve_one(qd, cfg, rel_to_sim=rel_cache[qd["qid"]]); t25 += time.perf_counter()-t0

    # convergence rounds
    P._one_pass = instr_one_pass; ROUND_LOG.clear(); per_q_max = []
    for qd in qds:
        b = len(ROUND_LOG); retrieve_one(qd, cfg, rel_to_sim=rel_cache[qd["qid"]])
        c = ROUND_LOG[b:]
        if c: per_q_max.append(max(c))
    P._one_pass = _orig

    n = len(qds)
    print(f"\n#### EFFSTATS [{args.dataset}]  n={n} ####")
    print(f"Step-1 relation scoring (RAW CPU BGE, n={n1} sample): {1000*t1/n1:.1f} ms/q  "
          f"[encoder-amortised in production; not the novel part]")
    print(f"Steps 2-5 graph retrieval (propagation+candidates+expansion, CPU): {1000*t25/n:.2f} ms/q  "
          f"({t25/n:.4f} s/q)  <- deterministic retrieval compute")
    print(f"max-product convergence rounds: mean={statistics.mean(ROUND_LOG):.2f} max={max(ROUND_LOG)} "
          f"(over {len(ROUND_LOG)} propagation calls)")
    print(f"per-question max rounds: mean={statistics.mean(per_q_max):.2f} max={max(per_q_max)}")
    print("rounds distribution:", dict(sorted(collections.Counter(ROUND_LOG).items())))
    print(f"=== EFFSTATS {args.dataset} DONE ===", flush=True)

if __name__ == "__main__":
    main()

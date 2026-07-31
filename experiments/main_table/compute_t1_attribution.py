#!/usr/bin/env python3
"""Identifies the WebQSP questions the two ablations answer discordantly and writes the
win-side id lists consumed by the stratified analysis.
The two configs have expansion off and differ only in propagation (on vs off). Scores each by
Hit (substring match on the joined prediction after lowercasing and stripping punctuation and
articles), splits discordant questions into the two win sides, and per side reports retrieval
structure from the parquets (candidate count, top-K hop distribution, same-type competitors,
candidate type entropy, first-answer MRR, reasoner input tokens). Writes the two win-side id lists."""
import json, os, sys, math, statistics as st
from collections import defaultdict, Counter
import os
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

BFS = "data/evaluation/coverage/bfs"
REC = "data/t1rec"        # prediction records
PK_PARQ = "data/wqcap2/main_wq.parquet"   # w/o-exp
PB_PARQ = "data/cfg_woprop_wq.parquet"     # w/o-both
SGP = "data/webqsp_subgraphs.json"
N_CAND = 15

import pyarrow.parquet as pq
from poprag.prompting import build_prompt, is_cvt

def eval_hit(pred, golds):
    import re, string
    def norm(s):
        s = s.lower(); s = "".join(c for c in s if c not in set(string.punctuation))
        s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())
    p = norm(pred if isinstance(pred, str) else " ".join(map(str, pred or [])))
    return 1 if any(norm(g) in p for g in golds) else 0

def load_records(path):
    R = {}
    for l in open(path):
        if not l.strip(): continue
        d = json.loads(l); q = d.get("qid") or d.get("id")
        R[q] = (d.get("pred") or "", [g for g in (d.get("golds") or []) if g])
    return R

def load_parq(path):
    t = pq.read_table(path).to_pydict()
    return {q: (json.loads(c), json.loads(g)) for q, c, g in
            zip(t["qid"], t["candidates"], t["gold_marks"])}

def cand_entity(c):
    for k in ("candidate", "entity", "name", "node"):
        if c.get(k): return c[k]
    return None

def path_hops(c):
    mps = c.get("main_paths") or []
    if not mps: return None
    p = mps[0].get("path") or []
    return len(p)  # number of KG edges

def build_types(subs):
    ent_types = defaultdict(set)
    for s in subs:
        for tr in (s.get("graph_triples") or s.get("triples") or []):
            if len(tr) >= 3 and tr[1] == "common.topic.notable_types":
                ent_types[tr[0]].add(tr[2])
    return ent_types

def metrics_for(cands, gm, ent_types, tok):
    cands = cands[:N_CAND]
    ents = [cand_entity(c) for c in cands]
    ents = [e for e in ents if e]
    golds = gm.get("golds") or []
    gold_types = set()
    for g in golds:
        gold_types |= ent_types.get(g, set())
    # same-type competitors
    comp = 0
    if gold_types:
        for e in ents:
            if e in golds: continue
            if ent_types.get(e, set()) & gold_types: comp += 1
    # type entropy
    tcount = Counter()
    for e in ents:
        ts = ent_types.get(e, set())
        tcount[sorted(ts)[0] if ts else "<none>"] += 1
    tot = sum(tcount.values())
    ent_entropy = -sum((n/tot)*math.log2(n/tot) for n in tcount.values()) if tot else 0.0
    # hop distribution
    hb = Counter()
    for c in cands:
        h = path_hops(c)
        hb["1" if h == 1 else "2" if h == 2 else ">=3" if h else "none"] += 1
    # first-answer MRR
    ranks = [pg.get("cand_rank") for pg in (gm.get("per_gold") or []) if pg.get("cand_rank")]
    mrr = 1.0/min(ranks) if ranks else 0.0
    # input tokens
    ntok = None
    if tok is not None:
        try:
            body = build_prompt("", [], cands, None)
            ntok = len(tok(body)["input_ids"]) if isinstance(body, str) else None
        except Exception:
            ntok = None
    return dict(n_cand=len(ents), comp=comp, entropy=ent_entropy,
               hop1=hb["1"], hop2=hb["2"], hop3=hb[">=3"], mrr=mrr, ntok=ntok)

def main():
    recK = load_records(f"{REC}/records_woK_wq.jsonl")     # w/o-exp
    recB = load_records(f"{REC}/records_woboth_wq.jsonl")  # w/o-both
    qids = [q for q in recK if q in recB]
    hitK = {q: eval_hit(*recK[q]) for q in qids}
    hitB = {q: eval_hit(*recB[q]) for q in qids}
    Bwins = [q for q in qids if hitB[q] == 1 and hitK[q] == 0]  # w/o-both right, w/o-exp wrong
    Kwins = [q for q in qids if hitK[q] == 1 and hitB[q] == 0]
    disc = Bwins + Kwins
    print(f"[t1] N={len(qids)}  Hit(woExp/woK)={100*sum(hitK.values())/len(qids):.2f}  "
          f"Hit(woBoth)={100*sum(hitB.values())/len(qids):.2f}")
    print(f"[t1] discordant={len(disc)}  Bwins(woBoth-only-right)={len(Bwins)}  Kwins(woExp-only-right)={len(Kwins)}  net={len(Bwins)-len(Kwins)}")

    pK = load_parq(PK_PARQ)
    pB = load_parq(PB_PARQ)
    subs = json.load(open(SGP))
    ent_types = build_types(subs)
    ntype_cov = sum(1 for q in disc for g in (pB.get(q, ([], {}))[1].get("golds") or []) if ent_types.get(g))
    print(f"[t1] gold notable_types available for {ntype_cov} (gold,q) pairs in discordant set")
    try:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-72B-Instruct")
        tok = lambda s: tk(s)
    except Exception as e:
        print("[t1] tokenizer unavailable, input-token column skipped:", e); tok = None

    def agg(group, parq, label):
        rows = []
        for q in group:
            if q not in parq: continue
            c, gm = parq[q]
            rows.append(metrics_for(c, gm, ent_types, tok))
        if not rows:
            print(f"  {label}: (empty)"); return
        def m(k):
            vs = [r[k] for r in rows if r[k] is not None]
            return st.mean(vs) if vs else float("nan")
        print(f"  {label:<28} nCand={m('n_cand'):.1f} comp={m('comp'):.2f} entropy={m('entropy'):.2f} "
              f"hop1={m('hop1'):.1f} hop2={m('hop2'):.1f} hop>=3={m('hop3'):.1f} MRR={m('mrr'):.3f} tok={m('ntok'):.0f}")

    print("\n=== discordant-set structure: same questions under each config ===")
    print("[Bwins = questions w/o-both gets right but w/o-exp gets wrong -> what does removing propagation change?]")
    agg(Bwins, pK, "Bwins under w/o-exp(prop)")
    agg(Bwins, pB, "Bwins under w/o-both(noprop)")
    agg(Kwins, pK, "Kwins under w/o-exp(prop)")
    agg(Kwins, pB, "Kwins under w/o-both(noprop)")
    print("\n=== all discordant, paired by config ===")
    agg(disc, pK, "discordant under w/o-exp")
    agg(disc, pB, "discordant under w/o-both")
    json.dump({"Bwins": Bwins, "Kwins": Kwins}, open("data/t1_discordant.json", "w"))
    print("\n=== T1_ATTRIBUTION_DONE ===")

if __name__ == "__main__":
    main()

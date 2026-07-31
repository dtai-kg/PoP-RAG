#!/usr/bin/env python3
"""Supplement Table 4: answer coverage (%) vs expansion size kappa, K fixed at 15,
for CWQ and WebQSP.
Input is the deployed retrieval parquet plus subgraphs and gold. Per kappa the candidates
are re-rendered (base template, 15 candidates, sibling_cap=kappa, siblings when kappa>0) and
a question counts as covered when a gold answer appears as a RoG-normalized substring of the
prompt body, over gold-bearing questions. Sweeps kappa 0..10; no LLM."""
import json, re, string, sys, statistics
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pyarrow.parquet as pq
from poprag.prompting import build_prompt, DEFAULT_CFG
def gnorm(s):
    s = (s or "").lower(); s = "".join(c for c in s if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
def covered(body, golds):
    nb = gnorm(body); return any(gnorm(g) in nb for g in golds if g)
def load_gold(p):
    g = {}
    for l in open(p):
        if l.strip():
            d = json.loads(l); q = d.get("id") or d.get("qid")
            if q: g[q] = [x for x in (d.get("gold_names") or d.get("a_entity") or d.get("golds") or []) if x]
    return g
RD = "data"; SUB = "data"; CT = "data"
DS = {"cwq": (f"{RD}/cwq_retrieval.parquet", f"{SUB}/cwq_subgraphs.json", f"{CT}/cwq_gold.jsonl"),
      "webqsp": (f"{RD}/webqsp_retrieval.parquet", f"{SUB}/webqsp_subgraphs.json", f"{CT}/webqsp_gold.jsonl")}
KAPPAS = list(range(0, 11))
print("dataset," + ",".join(f"k{k}" for k in KAPPAS))
for ds, (pqf, sgf, gf) in DS.items():
    gold = load_gold(gf); subs = json.load(open(sgf))
    qmeta = {s["id"]: (s.get("question", ""), list(s.get("q_entity") or [])) for s in subs if s.get("id")}
    t = pq.read_table(pqf, columns=["qid", "candidates"])
    rows = [(q, json.loads(cs) if cs else []) for q, cs in zip(t.column("qid").to_pylist(), t.column("candidates").to_pylist())]
    out = []
    for k in KAPPAS:
        cfg = dict(DEFAULT_CFG); cfg.update(prompt_template="base", n_candidates=15, sibling_cap=k, include_sibling=(k > 0))
        c = n = 0
        for qid, cands in rows:
            g = gold.get(qid)
            if not g: continue
            q, tp = qmeta.get(qid, ("", []))
            _, user, _ = build_prompt(q, tp, cands, cfg)
            n += 1; c += int(covered(user, g))
        out.append(100.0 * c / n)
    print(f"{ds}," + ",".join(f"{v:.2f}" for v in out), flush=True)
print("=== KAPPA_SWEEP_DONE ===")

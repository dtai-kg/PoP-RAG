#!/usr/bin/env python3
"""Mean reciprocal rank of the first answer-bearing retrieval path (Appendix, Full Paired Conversion).

Per question, A_q = 1/rank of the first retrieval unit whose text covers a gold answer
(RoG-normalized substring), 0 if no unit covers gold. Units are parsed in order per method:
PoP-RAG uses [N] path lines and indented ' -> ' neighbor lines; GNN-RAG/GCR use ' -> ' lines;
SubgraphRAG uses '(...)' triplet lines. For each pair (PoP-RAG@15 vs a baseline), restricted to
the common-coverage set, reports each side's mean MRR and their difference. For the pair against
GNN-RAG+RA it also reports each side's per-question quintiles, and it reports the mean number of
reasoning paths per question for GNN-RAG-base. Writes mrr_pair.json."""
import json, re, sys
import numpy as np
import os
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.metrics import _match_rog  # noqa

CT = "data"; KS = "data"
GOLD = {"cwq": f"{CT}/cwq_gold.jsonl", "webqsp": f"{CT}/webqsp_gold.jsonl"}

def lg(p):
    g = {}
    for l in open(p):
        d = json.loads(l); q = d.get("id") or d.get("qid")
        if q:
            g[q] = [x for x in (d.get("gold_names") or d.get("a_entity") or d.get("golds") or []) if x]
    return g

def hg(t, g):
    return any(_match_rog(t or "", x) for x in g)

def x_gnn(i):
    k = (i or "").find("Reasoning Paths:"); s = i[k:] if k >= 0 else (i or "")
    return s.rsplit("[/INST]", 1)[0]

def x_gcr(i):
    j = (i or "").rfind("Based on the reasoning"); return (i[:j] if j > 0 else (i or ""))

def units(kind, text):
    """Return the ordered list of retrieval units parsed from one method's text."""
    if kind == "poprag":
        u = []
        for ln in text.splitlines():
            s = ln.strip()
            if re.match(r"^\[\d+\] ", ln):
                u.append(re.sub(r"^\[\d+\] ", "", s))
            elif ln[:1] in (" ", "\t") and " -> " in ln and not s.endswith(":"):
                u.append(s)
        return u
    if kind == "sgrag":
        i = text.find("Triplets:"); j = text.find("Question:"); seg = text[i:j] if i >= 0 else text
        return [l.strip() for l in seg.splitlines() if l.strip().startswith("(") and l.strip().endswith(")")]
    return [l.strip() for l in text.splitlines() if " -> " in l]  # gnn / gcr

def A_of(kind, text, g):
    us = units(kind, text)
    rank = next((k + 1 for k, u in enumerate(us) if hg(u, g)), None)
    return (1.0 / rank) if rank else 0.0

# ---- load per-q (coverage C, reciprocal rank A) for each method/dataset ----
def poprag_CA(ds, G):
    ksf = f"{KS}/{ds}_K15_cap5.jsonl"; CA = {}
    for l in open(ksf):
        r = json.loads(l); q = r.get("qid") or r.get("id"); t = r["user"]; g = G.get(q, r.get("golds") or [])
        CA[q] = (hg(t, g), A_of("poprag", t, g))
    return CA

def base_CA(path, fld, kind, G):
    CA = {}
    for l in open(path):
        if not l.strip():
            continue
        r = json.loads(l); q = r.get("id") or r.get("qid"); g = G.get(q, [x for x in (r.get("ground_truth") or []) if x])
        t = r.get(fld) or ""
        t = x_gnn(t) if kind == "gnn" else (x_gcr(t) if kind == "gcr" else t)
        CA[q] = (hg(t, g), A_of(kind, t, g))
    return CA

BMAP = {"GNN-RAG-base": ("gnn_base", "input", "gnn"), "GNN-RAG+RA": ("gnn_ra", "input", "gnn"),
        "GCR": ("gcr", "input", "gcr"), "SubgraphRAG": ("sgrag", "user_query", "sgrag")}

def quint(xs):
    a = np.array(xs, float)
    ps = {f"P{p}": round(float(np.percentile(a, p)), 4) for p in (0, 20, 40, 50, 60, 80, 100)}
    ps["mean"] = round(float(a.mean()), 4)
    ps["frac_rank1(A=1.0)"] = round(float((a == 1.0).mean()), 4)
    ps["frac_uncovered(A=0)"] = round(float((a == 0.0).mean()), 4)
    ps["frac_deeptail(A<=0.2)"] = round(float((a <= 0.2).mean()), 4)
    return ps

OUT = {"pair_mrr_on_Qcap": [], "focus_quintiles": {}, "gnn_base_avg_paths": {}}
for ds in ["cwq", "webqsp"]:
    G = lg(GOLD[ds]); Rz = poprag_CA(ds, G)
    sfx = "cwq" if ds == "cwq" else "wq"
    for B, (fp, fld, kind) in BMAP.items():
        Bm = base_CA(f"{CT}/{fp}_{sfx}.jsonl", fld, kind, G)
        I = [q for q in Rz if q in Bm and Rz[q][0] and Bm[q][0]]
        ar = [Rz[q][1] for q in I]; ab = [Bm[q][1] for q in I]
        row = {"dataset": ds, "pair": f"POPRAG@15 vs {B}", "|Qcap|": len(I),
               "MRR_POPRAG": round(float(np.mean(ar)), 4) if ar else 0.0,
               "MRR_B": round(float(np.mean(ab)), 4) if ab else 0.0,
               "dMRR(POPRAG-B)": round(float(np.mean(ar) - np.mean(ab)), 4) if ar else 0.0}
        OUT["pair_mrr_on_Qcap"].append(row)
        print(row, flush=True)
        if B == "GNN-RAG+RA":
            OUT["focus_quintiles"][ds] = {"|Qcap|": len(I), "POPRAG": quint(ar), "GNN-RAG+RA": quint(ab)}

# ---- GNN-RAG-base mean #reasoning-paths per question (whole file) ----
for ds, sfx in [("cwq", "cwq"), ("webqsp", "wq")]:
    n = tot = 0
    for l in open(f"{CT}/gnn_base_{sfx}.jsonl"):
        if not l.strip():
            continue
        r = json.loads(l); tot += len(units("gnn", x_gnn(r.get("input") or ""))); n += 1
    OUT["gnn_base_avg_paths"][ds] = {"n_q": n, "avg_paths_per_q": round(tot / n, 3) if n else 0.0}

print("\n=== FOCUS QUINTILES (POPRAG@15 vs GNN-RAG+RA) ===")
for ds in ["cwq", "webqsp"]:
    fq = OUT["focus_quintiles"][ds]; print(f"[{ds}] |Qcap|={fq['|Qcap|']}")
    for side in ("POPRAG", "GNN-RAG+RA"):
        print(f"  {side:11s} {fq[side]}")
print("\n=== GNN-RAG-base avg reasoning-paths / question ===")
for ds, v in OUT["gnn_base_avg_paths"].items():
    print(f"  {ds:7s} n={v['n_q']:5d}  avg_paths={v['avg_paths_per_q']}")

json.dump(OUT, open("mrr_pair.json", "w"), indent=2)
print("\nwrote mrr_pair.json")
print("=== MRR_DONE ===")

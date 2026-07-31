"""Supplement B.1: answer coverage under propagation-direction variants.
Input is the deployed retrieval parquet for CWQ and WebQSP per variant. Coverage counts a
question as covered when a gold answer appears (RoG-normalized substring) in the rendered
prompt body (base template, 15 candidates, sibling_cap 5), over gold-bearing questions.
Also reports top-15 set and gold-rank shifts between variants."""
import json, re, string, sys, statistics as st
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pyarrow.parquet as pq
from poprag.prompting import build_prompt, DEFAULT_CFG
def gnorm(s):
    s=(s or "").lower(); s="".join(c for c in s if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",s).split())
def covered(body, golds): 
    nb=gnorm(body); return any(gnorm(g) in nb for g in golds if g)
CFG=dict(DEFAULT_CFG); CFG.update(prompt_template="base", n_candidates=15, sibling_cap=5, include_sibling=True)
def load_gold(p):
    g={}
    for l in open(p):
        if l.strip():
            d=json.loads(l); q=d.get("id") or d.get("qid")
            if q: g[q]=[x for x in (d.get("gold_names") or d.get("a_entity") or d.get("golds") or []) if x]
    return g
RD="data"; SUB="data"; CT="data"
SG={"cwq":f"{SUB}/cwq_subgraphs.json","webqsp":f"{SUB}/webqsp_subgraphs.json"}
GD={"cwq":f"{CT}/cwq_gold.jsonl","webqsp":f"{CT}/webqsp_gold.jsonl"}
def analyze(pqf, ds):
    gold=load_gold(GD[ds]); subs=json.load(open(SG[ds]))
    qmeta={s["id"]:(s.get("question",""),list(s.get("q_entity") or [])) for s in subs if s.get("id")}
    t=pq.read_table(pqf,columns=["qid","candidates","gold_marks"])
    cov={}; top15={}; grank={}
    for qid,cs,gm in zip(t.column("qid").to_pylist(),t.column("candidates").to_pylist(),t.column("gold_marks").to_pylist()):
        golds=gold.get(qid)
        if not golds: continue
        cands=json.loads(cs) if cs else []
        q,tp=qmeta.get(qid,("",[]))
        _,user,_=build_prompt(q,tp,cands,CFG)
        cov[qid]=int(covered(user,golds))
        top15[qid]=frozenset(gnorm(c.get("candidate")) for c in cands[:15])
        g=json.loads(gm) if gm else {}
        rk=[pg.get("cand_rank") for pg in (g.get("per_gold") or []) if isinstance(pg.get("cand_rank"),int) and pg.get("cand_rank")>=0]
        grank[qid]=min(rk) if rk else None
    return cov,top15,grank
def pct(cov): return f"{100*sum(cov.values())/len(cov):.2f}% ({sum(cov.values())}/{len(cov)})"
# CWQ variants
dc,dt,dg = analyze(f"{RD}/cwq_retrieval.parquet","cwq")          # default
bi,bt,bg = analyze(f"{RD}/cwq_directed.parquet","cwq")           # directed
ui,ut,ug = analyze(f"{RD}/cwq_undirected.parquet","cwq")              # undirected
cc,ct,cg = analyze(f"{RD}/cwq_converged.parquet","cwq")                # converged
print("=== B.1 (render-layer coverage, CWQ, K=15 kappa=5) ===")
print(f"  (a) default bidirectional-max : {pct(dc)}")
print(f"  (b) directed (no transpose)   : {pct(bi)}")
print(f"  (c) undirected  coverage      : {pct(ui)}")
com=[q for q in dc if q in bi]
dchg=100*sum(1 for q in com if dt[q]!=bt[q])/len(com)
print(f"  (d) top-15 set changed (default vs directed): {dchg:.2f}% ({sum(1 for q in com if dt[q]!=bt[q])}/{len(com)})")
drops=[ug[q]-dg[q] for q in dg if dg.get(q) is not None and ug.get(q) is not None]
worse=sum(1 for d in drops if d>0)
print(f"  (e) gold rank change undirected vs default (n={len(drops)}): median Δrank={st.median(drops):+.1f}  (dropped in {worse}, mean Δ={st.mean(drops):+.2f})")
# B.4
dcw,dtw,dgw = analyze(f"{RD}/webqsp_retrieval.parquet","webqsp")   # default
ccw,ctw,cgw = analyze(f"{RD}/webqsp_converged.parquet","webqsp")           # converged
print("=== B.4 (render-layer coverage, K=15 kappa=5) ===")
print(f"  (f) 5-round cap  CWQ={pct(dc)}  WebQSP={pct(dcw)}")
print(f"  (g) converged    CWQ={pct(cc)}  WebQSP={pct(ccw)}")
for ds,a_t,b_t in [("CWQ",dt,ct),("WebQSP",dtw,ctw)]:
    com2=[q for q in a_t if q in b_t]; diff=sum(1 for q in com2 if a_t[q]!=b_t[q])
    print(f"  (h) {ds} top-15 identical (cap vs converged): {100*(len(com2)-diff)/len(com2):.2f}%  disagree={diff}/{len(com2)}")
print("=== VARIANTS_DONE ===")

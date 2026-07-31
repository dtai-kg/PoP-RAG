"""Figure 3 and Supplement Figure 1: Hit vs retrieval size K, for CWQ and WebQSP.
Input is the deployed retrieval parquet plus the per-K reader record files. For K 1..35 it
reports render-layer coverage (gold as RoG-normalized substring of the prompt body, base
template, n_candidates=K) and the reader's Hit over the fixed dataset denominator. Hit columns
differ only in whether the prediction is split on list delimiters before the RoG-normalized
one-directional substring match."""
import json, re, string, sys, statistics as st
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pyarrow.parquet as pq
from poprag.prompting import build_prompt, DEFAULT_CFG
def gnorm(s):
    s=(s or "").lower(); s="".join(c for c in s if c not in set(string.punctuation))
    s=re.sub(r"\b(a|an|the)\b"," ",s); s=re.sub(r"\b(<pad>)\b"," ",s); return " ".join(s.split())
def covered(body,golds): nb=gnorm(body); return any(gnorm(g) in nb for g in golds if g)
SPLIT=re.compile(r"[,\n;\[\]]+")
def predlist(p):
    raw=SPLIT.split(str(p or "")); out=[]; seen=set()
    for x in raw:
        x=x.strip().strip("'\"`").strip()
        if x and x not in seen: seen.add(x); out.append(x)
    return out
def eval_hit(pred,golds):
    golds=[g for g in golds if g]
    if not golds: return None
    raw=pred if isinstance(pred,str) else " ".join(map(str,pred or []))
    nr=gnorm(raw); return 1 if any(gnorm(g) in nr for g in golds) else 0
def rog_hit(pred,golds):
    golds=[g for g in golds if g]
    if not golds: return None
    ps=" ".join(predlist(pred)); nr=gnorm(ps); return 1 if any(gnorm(g) in nr for g in golds) else 0
RD="data"; SUB="data"; CT="data"
DS={"cwq":(f"{RD}/cwq_retrieval.parquet",f"{SUB}/cwq_subgraphs.json",f"{CT}/cwq_gold.jsonl",
           lambda K:f"{RD}/run_k{K}/records_k{K}.jsonl",3531),
    "webqsp":(f"{RD}/webqsp_retrieval.parquet",f"{SUB}/webqsp_subgraphs.json",f"{CT}/webqsp_gold.jsonl",
           lambda K:f"{RD}/run_wqk{K}/records_wqk{K}.jsonl",1628)}
def load_gold(p):
    g={}
    for l in open(p):
        if l.strip():
            d=json.loads(l); q=d.get("id") or d.get("qid")
            if q: g[q]=[x for x in (d.get("gold_names") or d.get("a_entity") or d.get("golds") or []) if x]
    return g
print("dataset,K,coverage_eval,hit_eval,hit_rog")
for ds,(pqf,sgf,gf,recf,N) in DS.items():
    gold=load_gold(gf); subs=json.load(open(sgf))
    qmeta={s["id"]:(s.get("question",""),list(s.get("q_entity") or [])) for s in subs if s.get("id")}
    t=pq.read_table(pqf,columns=["qid","candidates"])
    rows=[(q,json.loads(c) if c else []) for q,c in zip(t.column("qid").to_pylist(),t.column("candidates").to_pylist()) if gold.get(q)]
    for K in range(1,36):
        cfg=dict(DEFAULT_CFG); cfg.update(prompt_template="base",n_candidates=K,sibling_cap=5,include_sibling=True)
        cov=0; ntot=0
        for qid,cands in rows:
            q,tp=qmeta.get(qid,("",[])); _,u,_=build_prompt(q,tp,cands,cfg)
            cov+=int(covered(u,gold[qid])); ntot+=1
        try:
            he=[]; hr=[]
            for l in open(recf(K)):
                if l.strip():
                    r=json.loads(l); e=eval_hit(r.get("pred"),r.get("golds") or []); ro=rog_hit(r.get("pred"),r.get("golds") or [])
                    if e is not None: he.append(e); hr.append(ro)
            hit_e=100*sum(he)/N; hit_r=100*sum(hr)/N
        except FileNotFoundError:
            hit_e=hit_r=float('nan')
        print(f"{ds},{K},{100*cov/ntot:.2f},{hit_e:.2f},{hit_r:.2f}",flush=True)
print("=== KFIG_DONE ===")

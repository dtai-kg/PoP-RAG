#!/usr/bin/env python3
"""Main-text discrimination gap: retrieval coverage of correct-answer vs wrong-answer questions.
Input is the retrieval parquet plus reader records for CWQ, WebQSP, QALD, and CSQA. An answer text
is "in" when its RoG-normalized form exactly matches an entity from the top-15 candidates' paths;
for correct questions the gold is matched, for wrong the predicted answer. Gap = correct-in% minus
wrong-in%. Correctness: CWQ/WebQSP by Hit (gold as substring of the joined prediction), QALD by
F1>0, CSQA by strict match. Reports correct-in, wrong-in, gap, and n per dataset."""
import json, re, string, ast, sys
import pyarrow.parquet as pq
Q="data/qald10"
GT="data"
CSQA="data/csqa_sweep_qc"
def norm(s):
    s=(s or "").lower(); s="".join(c for c in s if c not in set(string.punctuation))
    s=re.sub(r"\b(a|an|the)\b"," ",s); return " ".join(s.split())
def cand_entities(cand):
    ents=set()
    if not isinstance(cand,dict): return ents
    if cand.get("candidate"): ents.add(norm(cand["candidate"]))
    for key in ("main_paths","siblings"):
        for p in cand.get(key,[]) or []:
            path=(p.get("path") if isinstance(p,dict) else p) or []
            for tr in path:
                if isinstance(tr,(list,tuple)) and len(tr)>=3:
                    ents.add(norm(tr[0])); ents.add(norm(tr[2]))
    return {e for e in ents if e}
_SPLIT=re.compile(r"[,\n;\[\]]+")
def pieces(p): return [x.strip(" '\"") for x in _SPLIT.split(str(p or "")) if x.strip(" '\"")]
def qald_f1(pred, gold):
    gset=[norm(g) for g in gold if norm(g)]; pset=[norm(p) for p in pieces(pred) if norm(p)]
    if not gset: return 1.0 if not pset else 0.0
    if not pset: return 0.0
    rec=sum(1 for g in gset if any(g==p or g in p for p in pset))/len(gset)
    prec=sum(1 for p in pset if any(g==p or g in p for g in gset))/len(pset)
    return 0.0 if prec+rec==0 else 2*prec*rec/(prec+rec)
def parse(x):
    if isinstance(x,(list,dict)): return x
    if not isinstance(x,str): return x
    try: return json.loads(x)
    except Exception:
        try: return ast.literal_eval(x)
        except Exception: return x
def load_parq(path):
    tcols=set(pq.read_table(path).column_names)
    cols=["qid","candidates"]
    t=pq.read_table(path,columns=cols)
    return {str(q):(json.loads(cs) if cs else []) for q,cs in zip(t.column("qid").to_pylist(),t.column("candidates").to_pylist())}
def adapt(kind, r):
    """return (qid, correct:bool, gold_list, pred_pieces)."""
    qid=str(r["qid"])
    if kind=="kgqa":
        golds=parse(r.get("golds")) or []
        preds=parse(r.get("pred"))
        pp = preds if isinstance(preds,list) else pieces(preds)
        joined=" ".join(str(p) for p in pp)
        correct = (any(norm(str(g)) in norm(joined) for g in golds) if golds
                   else str(r.get("jr_hit"))=="1")
        return qid, correct, [str(g) for g in golds], [str(p) for p in pp]
    if kind=="qald":
        gold=r["gold"]; pred=r["pred"]
        return qid, qald_f1(pred,gold)>0, list(gold), pieces(pred)
    if kind=="csqa":
        correct = str(r.get("strict"))=="1"
        gold=[r.get("gold_text","")]
        chs=parse(r.get("choices")) or []
        pl=r.get("pred_label")
        chosen=next((t for lab,t in chs if lab==pl), r.get("pred_raw",""))
        return qid, correct, gold, [chosen]
def run(name, kind, records, parquet, k=15):
    by=load_parq(parquet)
    recs=[json.loads(l) for l in open(records) if l.strip()]
    if kind=="qald":  # entity-type questions only
        recs=[r for r in recs if r.get("qtype")=="entity"]
    nC=nW=cin=win=nomatch=0
    for r in recs:
        qid,correct,golds,pp=adapt(kind,r)
        cands=by.get(qid)
        if cands is None: nomatch+=1; cands=[]
        ents=set()
        for c in cands[:k]: ents|=cand_entities(c)
        def hit(x):
            x=norm(x); return bool(x) and x in ents
        if correct:
            nC+=1; cin+= 1 if any(hit(g) for g in golds) else 0
        else:
            nW+=1; win+= 1 if any(hit(p) for p in pp) else 0
    gap=100*cin/max(1,nC)-100*win/max(1,nW)
    print(f"[{name:16}] WRONG n={nW:4} wrong-in={100*win/max(1,nW):5.1f}%  |  "
          f"CORRECT n={nC:4} correct-in={100*cin/max(1,nC):5.1f}%  |  gap={gap:+6.1f}   (qid-nomatch={nomatch})",flush=True)
if __name__=="__main__":
    reasoner=sys.argv[1] if len(sys.argv)>1 else "72b"
    R="72b" if reasoner=="72b" else "32b"
    run(f"CWQ {R}","kgqa", f"{GT}/run_fp16_k15/records_fp16_k15.jsonl", f"{GT}/cwq_retrieval.parquet")
    run(f"WebQSP {R}","kgqa", f"{GT}/run_fp16_wqk15/records_fp16_wqk15.jsonl", f"{GT}/webqsp_retrieval.parquet")
    run(f"CSQAqc {R}","csqa", f"{CSQA}/records_sw_qc_k15_ka5_{R}.jsonl", "data/parquet_csqa_qc.parquet")
    run(f"QALD-C {R}","qald", f"{Q}/reason/qwen-{R}_C_4000/records.jsonl", f"{Q}/parquet_C_4000.parquet")
    run(f"QALD-old {R}","qald", f"{Q}/reason/q{R}_poprag/records.jsonl", f"{Q}/parquet_qald.parquet")
    print("=== WRONGINRET_MULTI DONE ===",flush=True)

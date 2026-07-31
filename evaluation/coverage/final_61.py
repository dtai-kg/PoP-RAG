#!/usr/bin/env python3
"""Paired conversion analysis (Table 2 of the paper, Table 7 of the supplement).

For each baseline and each dataset (CWQ, WebQSP), restricts to questions whose gold answer is
covered in the retrieval text of both PoP-RAG and the baseline, counts the discordant outcomes,
and applies McNemar's exact two-sided binomial test. Hit = RoG-normalized substring match on the
joined prediction list. Emits the LaTeX rows and JSON for the table, plus the focus-pair
dissection of the both-uncovered cell."""
import json, re, sys, math, os, random, collections
import os
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.metrics import _normalize_rog, _match_rog, _pred_list, _hit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "experiments", "analysis"))
from stats_cwq import question_hop
from poprag.data import load_relations_cache
B="data"; KS="data"
SG={"cwq":"data/cwq_subgraphs.json",
    "webqsp":"data/webqsp_subgraphs.json"}
GOLD={"cwq":f"{B}/cwq_gold.jsonl","webqsp":f"{B}/webqsp_gold.jsonl"}
RB={"cwq":f"{B}/poprag_base_cwq.jsonl","webqsp":f"{B}/poprag_base_wq.jsonl"}
QPRED={"GNN-RAG":{"cwq":f"{B}/gnn_base_qwen_cwq.jsonl","webqsp":f"{B}/gnn_base_qwen_wq.jsonl"},
       "GNN-RAG+RA":{"cwq":f"{B}/gnn_ra_qwen_cwq.jsonl","webqsp":f"{B}/gnn_ra_qwen_wq.jsonl"}}
random.seed(42)
def lg(p):
    g={}
    for l in open(p):
        d=json.loads(l); q=d.get("id") or d.get("qid")
        if q: g[q]=[x for x in (d.get("gold_names") or d.get("a_entity") or d.get("golds") or []) if x]
    return g
_SP=re.compile(r" (?:->|<-) ")
def nodes(c): return _SP.split(c.strip())[0::2]
def cov(t,g): return 1 if any(_match_rog(t or "",x) for x in g) else 0          # coverage: substring in text
def ans_ex(p):
    a=[m.group(1).strip() for m in re.finditer(r"(?i)ans:\s*(.*)",p or "") if m.group(1).strip()]
    return ", ".join(a) if a else ((p or "").strip().split("\n")[-1] if (p or "").strip() else "")
def hitp(raw,g,is_sg):                                                          # Table-2 hit path
    pred=ans_ex(raw) if is_sg else (raw or "")
    return 1 if _hit(" ".join(_pred_list(pred)), g, _match_rog) else 0
def x_gnn(i): k=(i or "").find("Reasoning Paths:"); s=i[k:] if k>=0 else (i or ""); return s.rsplit("[/INST]",1)[0]
def x_gcr(i): j=(i or "").rfind("Based on the reasoning"); return (i[:j] if j>0 else (i or ""))
def units_of(kind,text):
    if kind=="poprag":
        U=[];CH=[];NB=[]
        for ln in text.splitlines():
            s=ln.strip()
            if re.match(r"^\[\d+\] ",ln): t=re.sub(r"^\[\d+\] ","",s);U.append(t);CH.append(t)
            elif ln[:1] in (" ","\t") and " -> " in ln and not s.endswith(":"): U.append(s);NB.append(s)
        return U,CH,NB
    if kind=="sgrag":
        i=text.find("Triplets:");j=text.find("Question:");seg=text[i:j] if i>=0 else text
        return [l.strip() for l in seg.splitlines() if l.strip().startswith("(") and l.strip().endswith(")")],[],[]
    U=[l.strip() for l in text.splitlines() if " -> " in l]; return U,U,[]
def PA(kind,text,g):
    U,_,_=units_of(kind,text)
    P=round(sum(1 for u in U if cov(u,g))/len(U),4) if U else 0.0
    rk=next((k+1 for k,u in enumerate(U) if cov(u,g)),None); return P,(round(1.0/rk,4) if rk else 0.0)
def Sval(kind,text,g,tp):
    U,CH,NB=units_of(kind,text)
    if kind=="sgrag":
        for u in U:
            p=u.strip()[1:-1].split(",")
            if len(p)>=3 and ((_normalize_rog(p[0].strip()) in tp and any(_match_rog(p[-1].strip(),x) for x in g)) or (_normalize_rog(p[-1].strip()) in tp and any(_match_rog(p[0].strip(),x) for x in g))): return 1
        return 0
    for c in CH:
        n=nodes(c)
        if n and _normalize_rog(n[0]) in tp and cov(c,g): return 1
    if kind=="poprag" and any(cov(nb,g) for nb in NB): return 1
    return 0
def exact_p(a,b):
    n=a+b
    return 1.0 if n==0 else min(1.0, 2*sum(math.comb(n,i) for i in range(min(a,b)+1))/(2**n))
def alnum(s): return re.sub(r"[^a-z0-9]","",(s or "").lower())

BMAP={"GNN-RAG":("gnn_base","input","gnn"),"GNN-RAG+RA":("gnn_ra","input","gnn"),
      "GCR":("gcr","input","gcr"),"SubgraphRAG":("sgrag","user_query","sgrag")}
latexY=[];jrows=[];latexZ=[];tp_out={}
for ds in ["cwq","webqsp"]:
    G=lg(GOLD[ds]); subs={s["id"]:s for s in json.load(open(SG[ds])) if s.get("id")}
    TOP={q:{_normalize_rog(x) for x in (s.get("q_entity") or []) if x} for q,s in subs.items()}
    os.environ["POPRAG_CACHE_ROOT"]="data/cache" if ds=="cwq" else "data/cache"
    cache=load_relations_cache("4b67f26c2c4a") or {}
    Rtext={};Rpred={}
    for l in open(f"{KS}/{ds}_K15_cap5.jsonl"): r=json.loads(l);q=r.get("qid") or r.get("id");Rtext[q]=r["user"]
    for l in open(RB[ds]): r=json.loads(l);q=r.get("qid") or r.get("id");Rpred[q]=r.get("pred") or ""
    def hopb(q):
        s=subs.get(q)
        if not s: return "unreach"
        try: h,_=question_hop([t for t in (s.get("q_entity") or []) if t],[t for t in (s.get("graph_triples") or []) if isinstance(t,(list,tuple)) and len(t)>=3],[x for x in (s.get("a_entity") or []) if x],cache.get(q,{}))
        except Exception: h=None
        return "unreach" if h is None else ("1" if h==1 else "2" if h==2 else ">=3")
    for Bn,(fp,fld,kind) in BMAP.items():
        is_sg=(kind=="sgrag"); Btext={};Bpred={}
        for l in open(f"{B}/{fp}_{'cwq' if ds=='cwq' else 'wq'}.jsonl"):
            if not l.strip(): continue
            r=json.loads(l);q=r.get("id") or r.get("qid");t=r.get(fld) or ""
            Btext[q]=x_gnn(t) if kind=="gnn" else (x_gcr(t) if kind=="gcr" else t)
            Bpred[q]=r.get("prediction") or ""
        if Bn in QPRED:
            Bpred={}
            for l in open(QPRED[Bn][ds]): rr=json.loads(l); Bpred[rr.get("id") or rr.get("qid")]=rr.get("prediction") or ""
        I=[q for q in Rtext if q in Btext and q in Rpred and q in Bpred and G.get(q) and cov(Rtext[q],G[q]) and cov(Btext[q],G[q])]
        no=sum(1 for q in I if hitp(Rpred[q],G[q],False) and not hitp(Bpred[q],G[q],is_sg))
        nb=sum(1 for q in I if hitp(Bpred[q],G[q],is_sg) and not hitp(Rpred[q],G[q],False))
        p=exact_p(no,nb); d=no-nb; dsl="CWQ" if ds=="cwq" else "WebQSP"
        latexY.append(f"{dsl} & {Bn} & {len(I)} & {no} & {nb} & ${'+' if d>=0 else '-'}{abs(d)}$ & {('%.3g'%p) if p<0.001 else ('%.3f'%p)} \\\\")
        jrows.append({"dataset":ds,"baseline":Bn,"I":len(I),"n_ours":no,"n_B":nb,"delta":d,"exact_p":p}); print(jrows[-1],flush=True)
        if ds=="cwq" and Bn=="GNN-RAG+RA":
            for dn,c in [("ours_only",lambda q: hitp(Rpred[q],G[q],False) and not hitp(Bpred[q],G[q],False)),("B_only",lambda q: hitp(Bpred[q],G[q],False) and not hitp(Rpred[q],G[q],False))]:
                sub=[q for q in I if c(q)]
                rP=sum(PA("poprag",Rtext[q],G[q])[0] for q in sub)/len(sub);rA=sum(PA("poprag",Rtext[q],G[q])[1] for q in sub)/len(sub)
                bP=sum(PA("gnn",Btext[q],G[q])[0] for q in sub)/len(sub);bA=sum(PA("gnn",Btext[q],G[q])[1] for q in sub)/len(sub)
                latexZ.append(f"{dn} & {len(sub)} & {rA:.3f} & {bA:.3f} & {rP:.3f} & {bP:.3f} \\\\")
                tp_out[f"focus_{dn}"]={"n":len(sub),"poprag_A":round(rA,4),"B_A":round(bA,4),"poprag_P":round(rP,4),"B_P":round(bP,4),"hop":dict(collections.Counter(hopb(q) for q in sub))}
            allq={q for q in (set(Rtext)&set(Btext)&set(Rpred)&set(Bpred)) if G.get(q)}
            quad={};
            for q in allq:
                rc=cov(Rtext[q],G[q]);bc=cov(Btext[q],G[q]);cell="R+B+" if rc and bc else "R+B-" if rc else "R-B+" if bc else "R-B-"
                rh=hitp(Rpred[q],G[q],False);bh=hitp(Bpred[q],G[q],False)
                e=quad.setdefault(cell,{"n":0,"R_ok":0,"B_ok":0,"net":0});e["n"]+=1;e["R_ok"]+=rh;e["B_ok"]+=bh;e["net"]+=rh-bh
            Rc=sum(hitp(Rpred[q],G[q],False) for q in allq);Bc=sum(hitp(Bpred[q],G[q],False) for q in allq)
            tp_out["focus_quadrants"]={"cells":quad,"sum_net":sum(c["net"] for c in quad.values()),"R_correct":Rc,"B_correct":Bc,"diff":Rc-Bc,"N":len(allq)}
            # dissect the both-uncovered cell where PoP-RAG is still correct
            rbm=[q for q in allq if not cov(Rtext[q],G[q]) and not cov(Btext[q],G[q]) and hitp(Rpred[q],G[q],False)]
            buckets={"alias_present":[],"partial_evidence":[],"pure_parametric":[]}
            for q in rbm:
                txt=Rtext[q]; gl=G[q]; nt=alnum(txt)
                alias=any(alnum(x) and alnum(x) in nt for x in gl)              # gold matches under alphanum-only (not rog)
                toks=set(w for x in gl for w in re.findall(r"[a-z0-9]{4,}",x.lower()))
                partial=any(re.search(r"\b"+re.escape(w)+r"\b",txt.lower()) for w in toks)
                buckets["alias_present" if alias else ("partial_evidence" if partial else "pure_parametric")].append(q)
            tp_out["focus_RBminus_dissect"]={"n_RBminus_total":quad.get("R-B-",{}).get("n",0),
                "R_correct_in_RBminus":len(rbm),
                "alias_present":len(buckets["alias_present"]),"partial_evidence":len(buckets["partial_evidence"]),"pure_parametric":len(buckets["pure_parametric"]),
                "examples":{k:[{"qid":qq,"gold":G[qq],"q":subs.get(qq,{}).get("question",""),"snippet":Rtext[qq][:200]} for qq in v[:3]] for k,v in buckets.items()}}
        if ds=="cwq" and Bn=="SubgraphRAG":
            for dn,c in [("ours_only",lambda q: hitp(Rpred[q],G[q],False) and not hitp(Bpred[q],G[q],True)),("B_only",lambda q: hitp(Bpred[q],G[q],True) and not hitp(Rpred[q],G[q],False))]:
                sub=[q for q in I if c(q)]
                rS=sum(Sval("poprag",Rtext[q],G[q],TOP.get(q,set())) for q in sub)/len(sub) if sub else 0
                bS=sum(Sval("sgrag",Btext[q],G[q],TOP.get(q,set())) for q in sub)/len(sub) if sub else 0
                tp_out[f"poprag_vs_sgrag_{dn}"]={"n":len(sub),"poprag_S":round(100*rS,2),"sgrag_S":round(100*bS,2)}
print("\n--TABLE Y--");[print(r) for r in latexY]
print("\n--TABLE Z--");[print(r) for r in latexZ]
print("\n--TEXTPACK--");print(json.dumps(tp_out,ensure_ascii=False))
json.dump({"tableY":jrows,"textpack":tp_out},open(f"{B}/final_61.json","w"),ensure_ascii=False,indent=1)
open(f"{B}/final_61_latex.txt","w").write("% TABLE Y\n"+"\n".join(latexY)+"\n\n% TABLE Z (focus POPRAG vs GNN-RAG+RA CWQ)\n"+"\n".join(latexZ)+"\n")
print("=== FINAL61_DONE ===")

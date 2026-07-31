#!/usr/bin/env python3
"""Extract the QALD-10 2-hop subgraphs (Table 4) from a local Virtuoso endpoint holding the
frozen Wikidata dump.

Input: the parsed QALD-10 question set, each question carrying its anchor entities. Per anchor:
2 hops; per direction the first hop keeps at most 400 edges; the second hop expands at most 150
neighbours, each contributing at most 20 edges; no property blocklist. Entity and property
labels are fetched in batches after extraction. Writes qald10_subgraphs.json in the PoP-RAG
subgraph schema.
"""
import json, urllib.parse, urllib.request, sys, time
ENDPOINT="http://localhost:8891/sparql"; G="http://www.wikidata.org/"
WDT="http://www.wikidata.org/prop/direct/"; ENT="http://www.wikidata.org/entity/"
RDFSL="http://www.w3.org/2000/01/rdf-schema#label"
CAP_TOTAL=10**9; CAP_1HOP=400; CAP_2HOP_NEIGH=150; CAP_2HOP_EDGE=20
PREFIX=f"PREFIX wdt: <{WDT}> PREFIX wd: <{ENT}> "

def sparql(q,retries=3,timeout=90):
    data=urllib.parse.urlencode({"query":q,"format":"application/sparql-results+json"}).encode()
    for a in range(retries):
        try:
            req=urllib.request.Request(ENDPOINT,data=data,headers={"Accept":"application/sparql-results+json"})
            with urllib.request.urlopen(req,timeout=timeout) as r:
                return json.loads(r.read().decode())["results"]["bindings"]
        except Exception:
            if a==retries-1: return []
            time.sleep(2)
    return []
def qid(u): return u.rsplit("/",1)[-1] if u.startswith(ENT) else None
def pid(u): return u.rsplit("/",1)[-1] if u.startswith(WDT) else None

def one_hop(a):
    tris=set()
    for b in sparql(PREFIX+f"SELECT ?p ?o WHERE {{ GRAPH <{G}> {{ wd:{a} ?p ?o. "
                    f"FILTER(STRSTARTS(STR(?p),'{WDT}') && isIRI(?o) && STRSTARTS(STR(?o),'{ENT}Q')) }} }} LIMIT {CAP_1HOP}"):
        p,o=pid(b['p']['value']),qid(b['o']['value'])
        if p and o: tris.add((a,p,o))
    for b in sparql(PREFIX+f"SELECT ?s ?p WHERE {{ GRAPH <{G}> {{ ?s ?p wd:{a}. "
                    f"FILTER(STRSTARTS(STR(?p),'{WDT}') && STRSTARTS(STR(?s),'{ENT}Q')) }} }} LIMIT {CAP_1HOP}"):
        s,p=qid(b['s']['value']),pid(b['p']['value'])
        if s and p: tris.add((s,p,a))
    return tris

def extract(anchors):
    tris=set(); neigh=set()
    for a in anchors:
        t=one_hop(a); tris|=t
        for (h,p,o) in t: neigh.add(o if h==a else h)
        if len(tris)>=CAP_TOTAL: return list(tris)[:CAP_TOTAL]
    for nb in list(neigh-set(anchors))[:CAP_2HOP_NEIGH]:
        if len(tris)>=CAP_TOTAL: break
        for b in sparql(PREFIX+f"SELECT ?p ?o WHERE {{ GRAPH <{G}> {{ wd:{nb} ?p ?o. "
                        f"FILTER(STRSTARTS(STR(?p),'{WDT}') && isIRI(?o) && STRSTARTS(STR(?o),'{ENT}Q')) }} }} LIMIT {CAP_2HOP_EDGE}"):
            p,o=pid(b['p']['value']),qid(b['o']['value'])
            if p and o: tris.add((nb,p,o))
    return list(tris)[:CAP_TOTAL]

def fetch_labels(ids):
    """Batched rdfs:label for wd:Q* and wd:P*."""
    m={}; ids=list(ids)
    for i in range(0,len(ids),150):
        chunk=ids[i:i+150]; vals=" ".join(f"wd:{x}" for x in chunk)
        for b in sparql(PREFIX+f"SELECT ?e ?l WHERE {{ GRAPH <{G}> {{ VALUES ?e {{ {vals} }} "
                        f"?e <{RDFSL}> ?l. FILTER(LANG(?l)='en') }} }}"):
            m[b['e']['value'].rsplit('/',1)[-1]]=b['l']['value']
    return m
def norm(s): return " ".join(str(s).split())

def main():
    limit=int(sys.argv[1]) if len(sys.argv)>1 else 0
    parsed=json.load(open("data/qald10/qald10_parsed.json"))
    todo=[r for r in parsed if r["anchors"]]
    if limit: todo=todo[:limit]
    out=[]; all_ids=set()
    for i,r in enumerate(todo):
        tris=extract(r["anchors"])
        for h,p,o in tris: all_ids.add(h); all_ids.add(o); all_ids.add(p)
        all_ids.update(r["anchors"])
        out.append({**r,"_tris":tris})
        if (i+1)%25==0: print(f"  extracted {i+1}/{len(todo)} (last n_tris={len(tris)})",flush=True)
    print(f"[labels] fetching {len(all_ids)} labels (Q+P) ...",flush=True)
    lbl=fetch_labels(all_ids)
    def L(x): return norm(lbl.get(x,x))
    subs=[]
    for r in out:
        subs.append({"id":r["id"],"question":r["question"],
                     "topic_entities":[L(a) for a in r["anchors"]],
                     "graph_triples":[[L(h),L(p),L(o)] for h,p,o in r["_tris"]],
                     "qtype":r["qtype"]})
    outp="data/qald10/qald10_subgraphs.json"
    json.dump(subs,open(outp,"w"))
    nt=[len(s["graph_triples"]) for s in subs]
    print(f"[done] {len(subs)} subgraphs; triples/q min={min(nt)} med={sorted(nt)[len(nt)//2]} "
          f"max={max(nt)} empty={sum(1 for x in nt if x==0)} -> {outp}")

if __name__=="__main__": main()

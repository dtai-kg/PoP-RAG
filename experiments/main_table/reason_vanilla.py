#!/usr/bin/env python3
"""No-retrieval (LLM-only) reasoner whose prediction records feed the vanilla-baseline
deltas in the stratified analysis.
For each question it sends only the question text with a system instruction to answer as a simple
list and no reasoning-paths block. Decoding is temperature 0, max_tokens 400. Golds come from the
retrieval parquet's gold_marks and questions from the subgraph file; each record stores the
prediction, its evaluation, and the comma-set answer count. Supports chunked parallel runs via
--num-chunks / --chunk-id."""
import argparse, json, sys, urllib.request
from pathlib import Path
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.metrics import eval_question, _pred_list

VANILLA_SYS = ("Please answer the given question. Please keep the answer as simple as "
               "possible and return all the possible answers as a list.")

CFG = dict(
    cwq=("data/cwq_retrieval.parquet",
         "data/cwq_subgraphs.json"),
    webqsp=("data/wqcap2/main_wq.parquet",
            "data/webqsp_subgraphs.json"),
)

def call_vllm(system, user, url, model, temperature=0.0, max_tokens=400, timeout=180):
    payload = json.dumps({"model": model, "temperature": temperature, "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())["choices"][0]["message"]["content"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="vanilla")
    ap.add_argument("--vllm-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="qwen-72b")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--num-chunks", type=int, default=1)
    ap.add_argument("--chunk-id", type=int, default=0)
    a = ap.parse_args()
    parq, subgp = CFG[a.dataset]
    import pyarrow.parquet as pq
    t = pq.read_table(parq, columns=["qid", "gold_marks"])
    golds_map = {q: ((json.loads(g) if g else {}).get("golds") or [])
                 for q, g in zip(t.column("qid").to_pylist(), t.column("gold_marks").to_pylist())}
    qmeta = {sg["id"]: sg.get("question", "") for sg in json.load(open(subgp)) if sg.get("id")}
    sel = [q for q in golds_map]
    if a.num_chunks > 1:
        sel = sel[a.chunk_id::a.num_chunks]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    recs = []
    for i, qid in enumerate(sel):
        golds = golds_map.get(qid) or []
        question = qmeta.get(qid, "")
        user = f"Question: {question}"
        try:
            raw = call_vllm(VANILLA_SYS, user, a.vllm_url, a.model, 0.0, a.max_tokens); err = None
        except Exception as e:
            raw = ""; err = f"{type(e).__name__}: {e}"; print(f"[van] FAIL {qid}: {err}", flush=True)
        ev = eval_question(raw, golds)
        recs.append({"qid": qid, "question": question, "golds": golds, "pred": raw,
                     "n_answers": len(_pred_list(raw)), "error": err, "eval": ev})
        if (i + 1) % 200 == 0 or i < 3:
            print(f"[van {a.dataset}] {i+1}/{len(sel)} {qid} hit={(ev or {}).get('hit')} "
                  f"nans={len(_pred_list(raw))} pred[:50]={raw[:50]!r}", flush=True)
    rn = f"records_{a.tag}.jsonl" if a.num_chunks <= 1 else f"records_{a.tag}_c{a.chunk_id}.jsonl"
    (out / rn).write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    print(f"=== REASON_VANILLA {a.dataset} c{a.chunk_id} wrote {len(recs)} -> {rn} ===", flush=True)

if __name__ == "__main__":
    main()

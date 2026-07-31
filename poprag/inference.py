"""LLM reasoner: render the retrieved paths into a prompt, call a reasoner model, and score the answer.

One CLI over three backends: ``vllm`` (a local OpenAI-compatible server, for the
open-weights reasoners), ``openrouter`` (the hosted API reasoners, key read from
the environment at call time), and ``none`` (render prompts without calling a
model). Reads the retrieval parquet and writes the reasoner output records.

    python -m poprag.inference --parquet retrievals/cwq.parquet --subgraphs <subgraphs.json> \\
        --backend vllm --url http://localhost:8000/v1 --model <served-name>
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from poprag.prompting import build_prompt, jr_hit, DEFAULT_CFG
from evaluation.metrics import eval_question, aggregate, format_report

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# questions needing numeric reasoning the KG prompt cannot supply
# (calling codes, ISO numeric, UTC offsets, area codes)
_NUMERIC_RE = re.compile(r"calling code|iso (numeric|3166|code)|utc offset|area code", re.I)


def _numeric_constraint(q):
    return bool(_NUMERIC_RE.search(q or ""))


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

def call_vllm(system, user, url, model, temperature=0.0, max_tokens=400, timeout=180):
    """One chat completion against a local OpenAI-compatible server."""
    payload = json.dumps({
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"], None, {}


def get_api_key():
    """Return the OpenRouter API key from the OPENROUTER_API_KEY environment variable."""
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k.strip()
    raise SystemExit("No API key found. Set OPENROUTER_API_KEY.")


def call_openrouter(system, user, key, model, max_tokens=400, temperature=0.0,
                    timeout=120, retries=4, provider=None, reasoning=None):
    """One chat completion against OpenRouter with backoff on 429/5xx; returns ``(text, error, usage)``."""
    # no system text: send only the user message
    if system:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
    else:
        messages = [{"role": "user", "content": user}]
    body = {"model": model, "temperature": temperature,
            "max_tokens": max_tokens, "messages": messages}
    # pin the upstream provider only when asked
    if provider:
        body["provider"] = {"order": [provider], "allow_fallbacks": False}
    if reasoning:
        body["reasoning"] = {"effort": reasoning}
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {key}",
               "HTTP-Referer": "https://github.com/local/pop-rag",
               "X-Title": "pop-rag-kgqa"}
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(OPENROUTER_URL, data=payload, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            u = d.get("usage") or {}
            det = u.get("completion_tokens_details") or {}
            usage = {"prompt_tokens": u.get("prompt_tokens"),
                     "completion_tokens": u.get("completion_tokens"),
                     "reasoning_tokens": det.get("reasoning_tokens"),
                     "total_tokens": u.get("total_tokens"),
                     "cost": u.get("cost"),
                     "finish_reason": (d["choices"][0] or {}).get("finish_reason")}
            return d["choices"][0]["message"]["content"], None, usage
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:200]
            last = f"HTTP{e.code}: {detail}"
            if e.code not in (429, 500, 502, 503, 524):
                break  # auth / bad request
            time.sleep(2 ** attempt)
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt)
    return "", last, {}


# --------------------------------------------------------------------------
# Morphology ablations (variants C and D)
# --------------------------------------------------------------------------

FLATTEN_SEED = 20260611


def naked_direction(body):
    """Variant D: rewrite every reverse hop ``A <- r <- B`` as naked-forward ``A -> r -> B``."""
    return body.replace(" <- ", " -> ")


def flatten(default_body, qid=""):
    """Variant C: re-render the default body de-labelled, de-annotated, and shuffled."""
    m = re.search(r"\nReasoning Paths:\n", default_body)
    if not m:
        return default_body
    head = default_body[:m.end()]          # "Question: ...\n\nReasoning Paths:\n"
    content = []
    for ln in default_body[m.end():].split("\n"):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("candidates on this chain:"):
            continue                        # drop candidate annotation
        if re.match(r".+'s neighbors:$", s):
            continue                        # drop neighbour-group header
        s = re.sub(r"^\[\d+\]\s*", "", s)   # strip [N] label
        content.append(s)
    rng = random.Random(FLATTEN_SEED if not qid else f"{FLATTEN_SEED}:{qid}")
    rng.shuffle(content)
    return head + "\n".join(content)


# --------------------------------------------------------------------------
# Answer extraction
# --------------------------------------------------------------------------

def extract_answer(text):
    """Final answer from a CoT generation: text after the last ``Answer:`` > last ``[...]`` list > last non-empty line."""
    if not text:
        return text
    parts = re.split(r"(?i)\banswer\s*:", text)
    if len(parts) > 1:
        return parts[-1].strip()
    lists = re.findall(r"\[[^\[\]]*\]", text, re.DOTALL)
    if lists:
        return lists[-1]
    lines = [ln for ln in text.strip().split("\n") if ln.strip()]
    return lines[-1] if lines else text


# --------------------------------------------------------------------------
# Prompt construction from a retrieval parquet
# --------------------------------------------------------------------------

def _read_ids(path, n, dedupe_base=False):
    if not path or n == 0:
        return []
    ids = [ln.strip() for ln in open(path) if ln.strip()]
    if dedupe_base:
        # keep one variant per base qid (WebQTrn-1394_<hash> -> WebQTrn-1394)
        seen, out = set(), []
        for q in ids:
            base = q.split("_", 1)[0]
            if base not in seen:
                seen.add(base)
                out.append(q)
        ids = out
    return ids[:n] if n > 0 else ids


def render_prompts(parquet, subgraphs, cfg, selection, morphology=None):
    """Render one prompt per selected qid, yielding record dicts."""
    import pyarrow.parquet as pq
    t = pq.read_table(parquet, columns=["qid", "candidates", "gold_marks"])
    by_qid = {}
    for qid, cs, g in zip(t.column("qid").to_pylist(),
                          t.column("candidates").to_pylist(),
                          t.column("gold_marks").to_pylist()):
        by_qid[qid] = (json.loads(cs) if cs else [],
                       json.loads(g) if g else {"golds": [], "per_gold": []})
    subs = json.load(open(subgraphs))
    qmeta = {sg["id"]: (sg.get("question", ""), list(sg.get("q_entity") or []))
             for sg in subs if sg.get("id")}

    for qid, subset in selection(by_qid):
        if qid not in by_qid:
            print(f"[infer] {qid} not in parquet, skip", flush=True)
            continue
        cands, gm = by_qid[qid]
        question, topics = qmeta.get(qid, ("", []))
        system, user, surf = build_prompt(question, topics, cands, cfg)
        if morphology == "flatten":
            user = flatten(user, qid)
        elif morphology == "naked":
            user = naked_direction(user)
        yield {"qid": qid, "subset": subset, "question": question,
               "golds": gm.get("golds") or [], "system": system,
               "user": user, "surfaces": surf}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_argparser():
    ap = argparse.ArgumentParser(
        description="PoP-RAG reasoner inference (vLLM / OpenRouter / render-only)")

    src = ap.add_argument_group("input (parquet OR pre-rendered prompts)")
    src.add_argument("--parquet", help="retrieval output (qid, candidates, gold_marks)")
    src.add_argument("--subgraphs", help="subgraph JSON providing question + topic entities")
    src.add_argument("--prompts", help="pre-rendered prompts JSONL (skips retrieval/render)")

    sel = ap.add_argument_group("question selection")
    sel.add_argument("--qids", default="", help="comma-separated qids (overrides canon/hard)")
    sel.add_argument("--canon-ids", default="", help="canonical-subset id file")
    sel.add_argument("--hard-ids", default="", help="hard-subset id file")
    sel.add_argument("--n-canon", type=int, default=0)
    sel.add_argument("--n-hard", type=int, default=0)
    sel.add_argument("--all-qids", action="store_true",
                    help="run EVERY qid in the parquet (full set); tag subset by "
                         "membership in the canon/hard id files, else 'full_other'")
    sel.add_argument("--dedupe-base", action="store_true",
                    help="keep one variant per base qid (distinct questions)")
    sel.add_argument("--limit", type=int, default=0, help="only first N (smoke test)")
    sel.add_argument("--num-chunks", type=int, default=1,
                    help="split the question set into N strided shards for parallel "
                         "processes hitting ONE server; merge records afterwards")
    sel.add_argument("--chunk-id", type=int, default=0, help="which shard, in [0, num-chunks)")

    bk = ap.add_argument_group("backend")
    bk.add_argument("--backend", choices=["vllm", "openrouter", "none"], default="vllm")
    bk.add_argument("--url", default="http://localhost:8000/v1", help="vLLM base URL")
    bk.add_argument("--model", default="qwen-72b")
    bk.add_argument("--max-tokens", type=int, default=400,
                    help="reasoner max_tokens; raise for CoT/reasoning models")
    bk.add_argument("--temperature", type=float, default=0.0)
    bk.add_argument("--workers", type=int, default=8, help="openrouter concurrency")
    bk.add_argument("--provider", default="", help="pin OpenRouter provider (e.g. OpenAI)")
    bk.add_argument("--reasoning", default="", help="reasoning effort for thinking models")

    rn = ap.add_argument_group("prompt config (overrides poprag.prompting.DEFAULT_CFG)")
    rn.add_argument("--cfg-json", default="", help="JSON dict of cfg overrides")
    rn.add_argument("--n-candidates", type=int, default=None)
    rn.add_argument("--sibling-cap", type=int, default=None)
    rn.add_argument("--prompt-template", default=None, help="base | v1 | gcrte | ...")
    rn.add_argument("--path-rendering", default=None,
                    choices=["unidir", "old_uniform", "bidir", "natural"])
    rn.add_argument("--grouping", default=None, choices=["by_chain", "flat"])
    rn.add_argument("--question-position", default=None, choices=["front", "end", "both"])
    rn.add_argument("--path-merge", default=None, choices=["on", "off"])
    rn.add_argument("--drop-schema", default=None, choices=["off", "noise_only", "all_schema"])
    rn.add_argument("--no-cand-annot", action="store_true",
                    help="ablation: suppress the 'candidates on this chain:' line")
    rn.add_argument("--cand-annot-all", action="store_true",
                    help="annotate EVERY chain, incl. single-candidate chains")
    rn.add_argument("--morphology", choices=["flatten", "naked"], default=None,
                    help="paper variant C (flatten) or D (naked-forward arrows)")

    out = ap.add_argument_group("output")
    out.add_argument("--out-dir", required=True)
    out.add_argument("--tag", default="run")
    out.add_argument("--dump-prompts", default=None,
                    help="write rendered prompts here as JSONL (implies --backend none "
                         "unless a backend is given); lets the LLM run on another host "
                         "so an API key never reaches the cluster")
    out.add_argument("--save-prompts", action="store_true",
                    help="also write one human-readable <qid>.txt per question")
    out.add_argument("--extract-answer", action="store_true",
                    help="post-process CoT output down to the final answer before eval")
    return ap


def cfg_from_args(args):
    cfg = dict(DEFAULT_CFG)
    if args.cfg_json:
        cfg.update(json.loads(args.cfg_json))
    for attr, key in (("n_candidates", "n_candidates"), ("sibling_cap", "sibling_cap"),
                      ("prompt_template", "prompt_template"), ("path_rendering", "path_rendering"),
                      ("grouping", "grouping"), ("question_position", "question_position"),
                      ("drop_schema", "drop_schema")):
        v = getattr(args, attr)
        if v is not None:
            cfg[key] = v
    if args.path_merge is not None:
        cfg["path_merge"] = (args.path_merge == "on")
    if args.no_cand_annot:
        cfg["show_cand_annot"] = False
    if args.cand_annot_all:
        cfg["cand_annot_all"] = True
    return cfg


def _selector(args):
    """Return a callable mapping ``by_qid`` -> list of (qid, subset)."""
    def select(by_qid):
        if args.all_qids:
            canon = set(_read_ids(args.canon_ids, -1))
            hard = set(_read_ids(args.hard_ids, -1))
            sel = [(q, "canon" if q in canon else ("hard" if q in hard else "full_other"))
                   for q in by_qid]
        elif args.qids:
            sel = [(q, "given") for q in args.qids.split(",") if q]
        else:
            sel = ([(q, "canon") for q in _read_ids(args.canon_ids, args.n_canon, args.dedupe_base)]
                   + [(q, "hard") for q in _read_ids(args.hard_ids, args.n_hard, args.dedupe_base)])
        if args.num_chunks > 1:
            sel = sel[args.chunk_id::args.num_chunks]
            print(f"[infer] shard {args.chunk_id}/{args.num_chunks}: {len(sel)} questions",
                  flush=True)
        if args.limit:
            sel = sel[:args.limit]
        return sel
    return select


def _run_openrouter(rows, args, out_dir):
    """Concurrent OpenRouter run (order-preserving)."""
    key = get_api_key()
    print(f"[infer] {len(rows)} prompts | model={args.model} | workers={args.workers}",
          flush=True)
    results, done = {}, 0

    def work(idx, row):
        return (idx,) + call_openrouter(
            row["system"], row["user"], key, args.model,
            max_tokens=args.max_tokens, temperature=args.temperature,
            provider=args.provider or None, reasoning=args.reasoning or None)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, i, r) for i, r in enumerate(rows)]
        for fut in as_completed(futs):
            idx, raw, err, usage = fut.result()
            results[idx] = (raw, err, usage)
            done += 1
            if done % 100 == 0 or done == len(rows):
                print(f"[infer] {done}/{len(rows)}", flush=True)
    return [results[i] for i in range(len(rows))]


def _run_vllm(rows, args, out_dir):
    """Sequential vLLM run."""
    outs = []
    for i, row in enumerate(rows):
        try:
            raw, err, usage = call_vllm(row["system"], row["user"], args.url, args.model,
                                        temperature=args.temperature,
                                        max_tokens=args.max_tokens)
        except Exception as e:  # noqa: BLE001
            raw, err, usage = "", f"{type(e).__name__}: {e}", {}
            print(f"[infer] LLM call FAILED on {row['qid']}: {err}", flush=True)
        outs.append((raw, err, usage))
        print(f"[infer] {i+1}/{len(rows)} {row['subset']} {row['qid']} "
              f"pred[:60]={raw[:60]!r}", flush=True)
    return outs


def main():
    args = build_argparser().parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # gather prompts: render or load a pre-rendered dump
    if args.prompts:
        rows = [json.loads(ln) for ln in open(args.prompts) if ln.strip()]
        if args.limit:
            rows = rows[:args.limit]
        if args.num_chunks > 1:
            rows = rows[args.chunk_id::args.num_chunks]
    else:
        if not (args.parquet and args.subgraphs):
            raise SystemExit("need --parquet and --subgraphs (or --prompts)")
        rows = list(render_prompts(args.parquet, args.subgraphs, cfg_from_args(args),
                                   _selector(args), morphology=args.morphology))

    if args.dump_prompts:
        dp = Path(args.dump_prompts)
        dp.parent.mkdir(parents=True, exist_ok=True)
        with dp.open("w") as fh:
            for r in rows:
                fh.write(json.dumps({k: r[k] for k in
                                     ("qid", "subset", "question", "golds", "system", "user")})
                         + "\n")
        print(f"[infer] dumped {len(rows)} prompts -> {dp}", flush=True)
        if args.backend == "none":
            return

    if args.backend == "none":
        print(f"[infer] backend=none and no --dump-prompts: rendered {len(rows)}, nothing written")
        return

    outs = (_run_openrouter(rows, args, out) if args.backend == "openrouter"
            else _run_vllm(rows, args, out))

    # assemble records
    recs, n_err = [], 0
    for row, (raw, err, usage) in zip(rows, outs):
        if err:
            n_err += 1
        pred = extract_answer(raw) if args.extract_answer else raw
        ev = eval_question(pred, row.get("golds") or [])
        rec = {"qid": row["qid"], "subset": row.get("subset", ""),
               "question": row.get("question", ""), "golds": row.get("golds") or [],
               "pred": pred, "error": err, "eval": ev}
        if "surfaces" in row:
            rec["jr_hit"] = jr_hit(row["surfaces"], row.get("golds") or [])
        rec["numeric_constraint"] = _numeric_constraint(row.get("question", ""))
        if usage:
            rec["usage"] = usage
        if args.extract_answer:
            rec["raw"] = raw
        recs.append(rec)
        if args.save_prompts:
            (out / f"{row['qid']}.txt").write_text(
                f"### subset={rec['subset']}  golds={rec['golds']}\n"
                f"### eval={json.dumps(ev)}\n\n=== SYSTEM ===\n{row['system']}\n\n"
                f"=== USER ===\n{row['user']}\n\n=== LLM RAW ===\n{raw}\n"
                + (f"\n=== ERROR ===\n{err}\n" if err else ""))

    name = (f"records_{args.tag}.jsonl" if args.num_chunks <= 1
            else f"records_{args.tag}_c{args.chunk_id}.jsonl")
    (out / name).write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    print(f"[infer] wrote {len(recs)} records ({n_err} errors) -> {out / name}", flush=True)

    for subset in sorted(set(r["subset"] for r in recs)):
        sub = [r for r in recs if r["subset"] == subset]
        print(f"\n===== subset={subset} =====")
        print(format_report(aggregate([r["eval"] for r in sub])))
        if any("jr_hit" in r for r in sub):
            for label, want in (("jr_hit=1", 1), ("jr_hit=0", 0)):
                a = aggregate([r["eval"] for r in sub if r.get("jr_hit") == want])
                print(f"  [{label}] n={a['n']} Hit={a['hit']*100:.1f}%")


if __name__ == "__main__":
    main()

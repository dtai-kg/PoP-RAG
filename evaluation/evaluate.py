"""Score a records file against its gold answers (CPU, no LLM).

    python -m evaluation.evaluate --local runs/mine/records_base.jsonl --dataset-size 3531
    python -m evaluation.evaluate --local <subgraphrag records> --parse subgraphrag_ans --dataset-size 3531

``--parse`` selects the answer extraction (default ``raw``; ``subgraphrag_ans``
and ``tog_brace`` for those methods). ``--dataset-size`` is the full-set
denominator; a question absent from the file counts as wrong.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import eval_question, aggregate
from evaluation.parsers import get as get_parser


def load_records(path):
    """Read a records JSONL, or a directory of ``records_*.jsonl`` shards."""
    p = Path(path)
    files = sorted(p.glob("records_*.jsonl")) if p.is_dir() else [p]
    if not files:
        raise SystemExit(f"no records_*.jsonl under {p}")
    recs = []
    for f in files:
        with open(f) as fh:
            for ln in fh:
                if ln.strip():
                    recs.append(json.loads(ln))
    return recs


def score(recs, n_total=None, parse="raw"):
    """Aggregate Hit / F1 over the records. ``n_total`` zero-fills the missing
    questions as wrong; pass None to score only what is present."""
    parser = get_parser(parse)
    seen, per_q = set(), []
    for r in recs:
        qid = r.get("qid")
        if qid in seen:
            continue
        seen.add(qid)
        ev = eval_question(parser(r.get("pred", "")), r.get("golds") or [])
        if ev is not None:
            per_q.append(ev)
    n_scored = len(per_q)
    if n_total and n_total > n_scored:
        per_q += [{"hit": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}] * (n_total - n_scored)
    agg = aggregate(per_q)
    agg["n_scored"] = n_scored
    agg["coverage"] = n_scored / n_total if n_total else 1.0
    return agg


def main():
    ap = argparse.ArgumentParser(description="Score a records file against gold answers")
    ap.add_argument("--local", required=True, help="records file or shard directory")
    ap.add_argument("--dataset-size", type=int, default=0,
                    help="full-set N (else the scored-only denominator)")
    ap.add_argument("--parse", default="raw",
                    help="answer parser: raw | subgraphrag_ans | tog_brace")
    ap.add_argument("--covered-only", action="store_true",
                    help="denominator = covered questions, not the full test set")
    ap.add_argument("--json", help="also write the aggregate as JSON here")
    args = ap.parse_args()

    n_total = None if args.covered_only else (args.dataset_size or None)
    agg = score(load_records(args.local), n_total, parse=args.parse)
    print(f"{args.local}  [parse={args.parse}]\n  n={agg['n_scored']}  "
          f"Hit={agg['hit']*100:.2f}  F1={agg['f1']*100:.2f}  "
          f"cov={agg['coverage']*100:.1f}%")
    if args.json:
        Path(args.json).write_text(json.dumps(agg, indent=2) + "\n")


if __name__ == "__main__":
    main()

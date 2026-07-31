"""Scores ToG's predictions for Table 1 of the paper.

The answer is taken from the ``{...}`` braces that ToG's prompt places around
its final answer, and matched after joining the extracted spans. The Hit / F1
metric itself is the shared one in ``metrics.py``.

    python -m evaluation.baselines.score_tog --local <records> --dataset-size 3531
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from evaluation.evaluate import load_records, score


def main():
    ap = argparse.ArgumentParser(description="Score ToG predictions")
    ap.add_argument("--local", required=True, help="ToG records JSONL")
    ap.add_argument("--dataset-size", type=int, default=0,
                    help="full-set N (3531 for CWQ, 1628 for WebQSP)")
    args = ap.parse_args()
    agg = score(load_records(args.local), args.dataset_size or None,
                parse="tog_brace")
    print(f"ToG  n={agg['n_scored']}  "
          f"Hit={agg['hit']*100:.2f}  F1={agg['f1']*100:.2f}")


if __name__ == "__main__":
    main()

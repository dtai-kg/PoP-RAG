"""Evaluation: one Hit / F1 caliber, applied to every method.

    metrics.py    the caliber
    evaluate.py   CLI: score a local records file against the gold answers
    parsers.py    per-method answer extraction applied before the metric
"""

from evaluation.metrics import (  # noqa: F401
    eval_question,
    aggregate,
    eval_predictions,
    format_report,
)

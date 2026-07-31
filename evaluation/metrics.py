"""Hit / F1 scoring for KGQA predictions (CPU, no LLM).

Hit: RoG-normalize the prediction text (lowercase, drop punctuation and the
articles a/an/the), then test whether a gold answer is a substring of it.
F1: split each side into answer pieces, match piece to gold under the same rule
with one-to-one consumption, and average the per-question F1.
"""
import re
import string


def _normalize_rog(s):
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def _match_rog(pred, gold):
    return _normalize_rog(gold) in _normalize_rog(pred)


_PIECE_SPLIT = re.compile(r"[,\n;\[\]]+")


def _pred_list(prediction):
    if isinstance(prediction, list):
        raw = [str(p) for p in prediction]
    else:
        raw = _PIECE_SPLIT.split(str(prediction or ""))
    out, seen = [], set()
    for p in raw:
        p = p.strip().strip("'\"`").strip()
        if p and p not in seen:
            seen.add(p); out.append(p)
    return out


def _hit(pred_str, golds, matcher=_match_rog):
    return 1 if any(matcher(pred_str, g) for g in golds) else 0


def _f1_setmatch(pred_list, golds):
    """Macro F1 with one-to-one consumption between prediction pieces and golds."""
    if not pred_list or not golds:
        return 0.0, 0.0, 0.0
    matched_gold = set()
    matched_pred = 0
    for p in pred_list:
        for g in golds:
            if g in matched_gold:
                continue
            if _match_rog(p, g):
                matched_gold.add(g)
                matched_pred += 1
                break
    precision = matched_pred / len(pred_list)
    recall = len(matched_gold) / len(golds)
    if precision + recall == 0:
        return 0.0, precision, recall
    return 2 * precision * recall / (precision + recall), precision, recall


def eval_question(prediction, golds):
    """Return {hit, f1, precision, recall} for one question, or None if it has no gold."""
    golds = [g for g in (golds or []) if g]
    if not golds:
        return None
    pred_list = _pred_list(prediction)
    raw_str = prediction if isinstance(prediction, str) else " ".join(
        str(p) for p in (prediction or []))
    f1, p, r = _f1_setmatch(pred_list, golds)
    return {"hit": _hit(raw_str, golds), "f1": f1, "precision": p, "recall": r}


_METRIC_KEYS = ("hit", "f1", "precision", "recall")


def aggregate(per_question):
    """Mean of each metric over the non-None questions; adds n."""
    valid = [p for p in per_question if p is not None]
    n = len(valid)
    row = {"n": n}
    for k in _METRIC_KEYS:
        row[k] = (sum(p.get(k, 0) for p in valid) / n) if n else 0.0
    return row


def eval_predictions(pred_by_qid, gold_by_qid):
    per_q = []
    for qid, pred in pred_by_qid.items():
        golds = gold_by_qid.get(qid)
        if golds is None:
            continue
        per_q.append(eval_question(pred, golds))
    return aggregate(per_q), per_q


def format_report(agg):
    return "\n".join([
        f"n = {agg['n']}",
        f"Hit = {agg['hit']*100:.2f}%",
        f"F1 = {agg['f1']*100:.2f}%   P = {agg['precision']*100:.2f}%   R = {agg['recall']*100:.2f}%",
    ])

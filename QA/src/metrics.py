from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Any


def normalize_for_eval(s: str) -> str:
    """
    Normalisation type SQuAD:
    - lower
    - remove articles
    - remove punctuation
    - whitespace fix
    """
    s = (s or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_for_eval(pred) == normalize_for_eval(gold))


def f1_score(pred: str, gold: str) -> float:
    pred_tokens = normalize_for_eval(pred).split()
    gold_tokens = normalize_for_eval(gold).split()

    if len(pred_tokens) == 0 and len(gold_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_em_f1_fallback(predictions: Dict[str, str], references: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    predictions: {id: pred_text}
    references: [{"id": ..., "answers": {"text":[...], "answer_start":[...]}}]
    """
    ems, f1s = [], []

    for ref in references:
        ex_id = ref["id"]
        gold_texts = ref["answers"]["text"]

        # SQuAD v2: si pas d'answer => gold = [""]
        if not gold_texts or len(gold_texts) == 0:
            gold_texts = [""]

        pred_text = predictions.get(ex_id, "")

        ems.append(max(exact_match(pred_text, gt) for gt in gold_texts))
        f1s.append(max(f1_score(pred_text, gt) for gt in gold_texts))

    return {
        "exact_match": 100.0 * (sum(ems) / len(ems) if ems else 0.0),
        "f1": 100.0 * (sum(f1s) / len(f1s) if f1s else 0.0),
    }

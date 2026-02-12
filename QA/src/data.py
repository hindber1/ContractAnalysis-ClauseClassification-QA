#données propres
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from datasets import Dataset, DatasetDict

from .utils import normalize_text


def load_cuad_json(path: str | Path) -> dict:
    import json
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CUAD file not found: {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_cuad(cuad_json: dict) -> pd.DataFrame:
    """
    Transforme CUAD_v1.json en table SQuAD-like:
    columns: id, doc_title, context, question, answers(dict{text,answer_start})
    """
    rows = []
    for doc_i, doc in enumerate(cuad_json.get("data", [])):
        doc_title = doc.get("title", f"doc_{doc_i}")
        for p_i, p in enumerate(doc.get("paragraphs", [])):
            context = normalize_text(p.get("context", ""))
            for qa in p.get("qas", []):
                qid = str(qa.get("id", f"{doc_title}_{p_i}_{len(rows)}"))
                question = normalize_text(qa.get("question", ""))
                is_impossible = bool(qa.get("is_impossible", False))

                answers = qa.get("answers", [])
                norm_texts = []
                norm_starts = []

                # CUAD parfois answers dict: {"text":[...], "answer_start":[...]}
                if isinstance(answers, dict):
                    texts = answers.get("text", [])
                    starts = answers.get("answer_start", [])
                    for t, st in zip(texts, starts):
                        t = normalize_text(t)
                        if t:
                            norm_texts.append(t)
                            norm_starts.append(int(st))

                # ou liste de dicts [{"text":..., "answer_start":...}]
                elif isinstance(answers, list):
                    for a in answers:
                        if isinstance(a, dict):
                            t = normalize_text(a.get("text", ""))
                            st = a.get("answer_start", -1)
                            if t:
                                norm_texts.append(t)
                                norm_starts.append(int(st) if st is not None else -1)

                has_answer = (len(norm_texts) > 0) and (not is_impossible)

                answers_dict = {"text": norm_texts, "answer_start": norm_starts} if has_answer else {"text": [], "answer_start": []}

                rows.append({
                    "id": qid,
                    "doc_title": doc_title,
                    "context": context,
                    "question": question,
                    "answers": answers_dict,
                })

    return pd.DataFrame(rows)


def split_by_contract(
    df: pd.DataFrame,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split train/val/test par doc_title (contrat) pour éviter fuite.
    """
    docs = df["doc_title"].unique().tolist()
    rng = random.Random(seed)
    rng.shuffle(docs)

    n = len(docs)
    n_train = int(train_ratio * n)
    n_val = int(val_ratio * n)

    train_docs = set(docs[:n_train])
    val_docs = set(docs[n_train:n_train + n_val])
    test_docs = set(docs[n_train + n_val:])

    train_df = df[df["doc_title"].isin(train_docs)].reset_index(drop=True)
    val_df = df[df["doc_title"].isin(val_docs)].reset_index(drop=True)
    test_df = df[df["doc_title"].isin(test_docs)].reset_index(drop=True)

    return train_df, val_df, test_df


def build_datasetdict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> DatasetDict:
    return DatasetDict({
        "train": Dataset.from_pandas(train_df[["id", "context", "question", "answers"]], preserve_index=False),
        "validation": Dataset.from_pandas(val_df[["id", "context", "question", "answers"]], preserve_index=False),
        "test": Dataset.from_pandas(test_df[["id", "context", "question", "answers"]], preserve_index=False),
    })

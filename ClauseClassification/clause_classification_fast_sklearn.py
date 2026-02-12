# -*- coding: utf-8 -*-
"""
=============================================================================
FAST CLAUSE CLASSIFICATION PIPELINE (NO TRANSFORMERS)
=============================================================================
TF–IDF + Linear SVM on CUAD clauses.

- Trains in seconds on CPU.
- Lower accuracy than LegalBERT, but very fast and simple.

Run:
    python clause_classification_fast_sklearn.py
=============================================================================
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split


DATA_PATH = "dataset/master_clauses.csv"
OUTPUT_DIR = Path("outputs/fast_sklearn_classifier")


def load_cuad_csv(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def get_category_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if "Answer" not in c and c != "Filename"]


def extract_clause_text(raw_value) -> str:
    if pd.isna(raw_value):
        return ""
    s = str(raw_value).strip()
    if not s or s == "[]":
        return ""
    if s.startswith("['") and s.endswith("']"):
        s = s[2:-2].replace("\\'", "'")
    elif s.startswith('["') and s.endswith('"]'):
        s = s[2:-2].replace('\\"', '"')
    return s.strip()


def build_clause_label_pairs(
    df: pd.DataFrame, category_columns: list, min_len: int = 30
) -> Tuple[List[str], List[str]]:
    texts, labels = [], []
    for _, row in df.iterrows():
        for cat in category_columns:
            raw = row[cat]
            text = extract_clause_text(raw)
            if len(text) >= min_len:
                texts.append(text)
                labels.append(cat)
    return texts, labels


def main():
    print("=== FAST SKLEARN CLAUSE CLASSIFIER ===")
    df = load_cuad_csv(DATA_PATH)
    cats = get_category_columns(df)
    print(f"Contracts: {len(df)}, Categories: {len(cats)}")

    texts, labels = build_clause_label_pairs(df, cats, min_len=30)
    print(f"Total clauses: {len(texts)}")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # TF–IDF with unigrams + bigrams
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        lowercase=True,
        sublinear_tf=True,
    )
    print("Fitting TF–IDF...")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("Training Logistic Regression classifier...")
    clf = LogisticRegression(
        max_iter=2000,
        n_jobs=-1,
        multi_class="auto",
    )
    clf.fit(X_train_tfidf, y_train)

    print("Evaluating...")
    y_pred = clf.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    print("\n--- OVERALL METRICS (SKLEARN) ---")
    print(f"Accuracy:      {acc:.4f}")
    print(f"F1 (macro):    {f1_macro:.4f}")
    print(f"F1 (weighted): {f1_weighted:.4f}")

    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred, digits=3))

    # Save model artifacts
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(vectorizer, OUTPUT_DIR / "tfidf.joblib")
    joblib.dump(clf, OUTPUT_DIR / "classifier.joblib")
    with open(OUTPUT_DIR / "labels.json", "w") as f:
        json.dump(sorted(list(set(labels))), f, indent=2)

    print(f"\nArtifacts saved in: {OUTPUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()


# -*- coding: utf-8 -*-
"""
=============================================================================
CLAUSE CLASSIFICATION PIPELINE
Contract Understanding — CUAD Dataset
=============================================================================
Classifies legal contract clauses into 41 categories (e.g. termination,
liability, confidentiality, governing law, IP assignment, etc.)
=============================================================================
"""

from __future__ import annotations

import os
import re
import json
import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset as TorchDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from datasets import Dataset as HFDataset

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

CONFIG = {
    "data_path": "dataset/master_clauses.csv",
    "output_dir": "outputs/clause_classifier",
    "model_name": "nlpaueb/legal-bert-base-uncased",  
    "max_length": 256,
    "batch_size": 16,
    "epochs": 5,
    "learning_rate": 2e-5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "seed": 42,
    "min_clause_length": 30,
    "max_clause_length": 2000,
    "train_subset_ratio": 1.0,  
}

# Fast mode: smaller model, shorter sequences, fewer epochs, less data (~5–10x faster)
FAST_CONFIG = {
    "model_name": "distilbert-base-uncased",
    "max_length": 128,
    "batch_size": 16,
    "epochs": 1,
    "train_subset_ratio": 0.05,
}


# -----------------------------------------------------------------------------
# 1. DATA LOADING
# -----------------------------------------------------------------------------

def load_cuad_csv(csv_path: str) -> pd.DataFrame:
    """Load the CUAD master clauses CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    return df


def get_category_columns(df: pd.DataFrame) -> list:
    """Return column names that contain clause text (no Answer columns)."""
    return [c for c in df.columns if "Answer" not in c and c != "Filename"]


# -----------------------------------------------------------------------------
# 2. TEXT PREPROCESSING
# -----------------------------------------------------------------------------

def extract_clause_text(raw_value) -> str:
    """
    Extract clean clause text from CSV cell (may be list repr e.g. "['text']").
    """
    if pd.isna(raw_value):
        return ""
    s = str(raw_value).strip()
    if not s or s == "[]":
        return ""
    # Remove outer list representation
    if s.startswith("['") and s.endswith("']"):
        s = s[2:-2].replace("\\'", "'")
    elif s.startswith('["') and s.endswith('"]'):
        s = s[2:-2].replace('\\"', '"')
    return s.strip()


def build_clause_label_pairs(
    df: pd.DataFrame, category_columns: list, min_len: int, max_len: int = None
) -> Tuple[List[str], List[str]]:
    """Build (text, label) lists from the master CSV."""
    max_len = max_len or CONFIG["max_clause_length"]
    texts, labels = [], []
    for _, row in df.iterrows():
        for cat in category_columns:
            raw = row[cat]
            text = extract_clause_text(raw)
            if len(text) >= min_len and len(text) <= max_len:
                texts.append(text)
                labels.append(cat)
    return texts, labels


# -----------------------------------------------------------------------------
# 3. METRICS
# -----------------------------------------------------------------------------

def compute_metrics(eval_pred):
    """Compute accuracy and F1 for the Trainer."""
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    acc = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    f1_weighted = f1_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted}


# -----------------------------------------------------------------------------
# 4. MAIN PIPELINE
# -----------------------------------------------------------------------------

def run_pipeline(
    data_path: str = None,
    output_dir: str = None,
    model_name: str = None,
    do_train: bool = True,
    do_eval: bool = True,
    fast: bool = False,
):
    """Full pipeline: load data → train → evaluate → save."""
    cfg = dict(CONFIG)
    if fast:
        cfg.update(FAST_CONFIG)
        print("\n*** FAST MODE: smaller model, 2 epochs, 50% training data ***\n")
    data_path = data_path or cfg["data_path"]
    output_dir = output_dir or cfg["output_dir"]
    model_name = model_name or cfg["model_name"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    # ----- 1. Load data -----
    print("\n" + "=" * 60)
    print("1. LOADING DATA")
    print("=" * 60)
    df = load_cuad_csv(data_path)
    category_columns = get_category_columns(df)
    print(f"   Contracts: {len(df)}, Categories: {len(category_columns)}")

    # ----- 2. Build clause–label pairs -----
    print("\n" + "=" * 60)
    print("2. PREPROCESSING (CLAUSE – LABEL PAIRS)")
    print("=" * 60)
    texts, labels = build_clause_label_pairs(
        df, category_columns, cfg["min_clause_length"], cfg["max_clause_length"]
    )
    print(f"   Total clauses: {len(texts)}")

    # Label encoding
    unique_labels = sorted(set(labels))
    label2id = {l: i for i, l in enumerate(unique_labels)}
    id2label = {i: l for l, i in label2id.items()}
    num_labels = len(unique_labels)

    # ----- 3. Train / validation / test split (stratified) -----
    print("\n" + "=" * 60)
    print("3. TRAIN / VALIDATION / TEST SPLIT (STRATIFIED)")
    print("=" * 60)
    X_rem, X_test, y_rem, y_test = train_test_split(
        texts, labels, test_size=0.15, stratify=labels, random_state=cfg["seed"]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rem, y_rem, test_size=0.15, stratify=y_rem, random_state=cfg["seed"]
    )
    print(f"   Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # ----- 4. Tokenizer & model -----
    print("\n" + "=" * 60)
    print("4. TOKENIZER & MODEL")
    print("=" * 60)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )
    model.config.id2label = id2label
    model.config.label2id = label2id

    # HuggingFace Datasets for Trainer
    def to_hf(examples_texts, examples_labels):
        return HFDataset.from_dict({
            "text": examples_texts,
            "label": [label2id[l] for l in examples_labels],
        })

    train_ds = to_hf(X_train, y_train)
    val_ds = to_hf(X_val, y_val)
    test_ds = to_hf(X_test, y_test)

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            max_length=cfg["max_length"],
            padding="max_length",
            truncation=True,
        )

    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    # Subsample training data for faster runs (e.g. fast mode)
    subset_ratio = cfg.get("train_subset_ratio", 1.0)
    if subset_ratio < 1.0:
        n_train = len(train_ds)
        n_keep = max(100, int(n_train * subset_ratio))
        rng = np.random.RandomState(cfg["seed"])
        indices = rng.choice(n_train, n_keep, replace=False)
        train_ds = train_ds.select(sorted(indices.tolist()))
        print(f"   Using {len(train_ds)} / {n_train} training samples (subset_ratio={subset_ratio})")

    # Wrap in PyTorch Dataset to avoid NumPy 2.x bug in datasets torch formatter
    class _TorchWrap(TorchDataset):
        def __init__(self, hf_ds):
            self.hf_ds = hf_ds

        def __len__(self):
            return len(self.hf_ds)

        def __getitem__(self, i):
            row = self.hf_ds[i]
            return {
                "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
                "labels": torch.tensor(row["label"], dtype=torch.long),
            }

    train_ds = _TorchWrap(train_ds)
    val_ds = _TorchWrap(val_ds)
    test_ds = _TorchWrap(test_ds)

    # ----- 5. Training -----
    if do_train:
        print("\n" + "=" * 60)
        print("5. TRAINING")
        print("=" * 60)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=CONFIG["epochs"],
            per_device_train_batch_size=CONFIG["batch_size"],
            per_device_eval_batch_size=CONFIG["batch_size"],
            learning_rate=CONFIG["learning_rate"],
            warmup_ratio=CONFIG["warmup_ratio"],
            weight_decay=CONFIG["weight_decay"],
            report_to="none",
            logging_steps=50,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            save_total_limit=2,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )
        trainer.train()
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        with open(os.path.join(output_dir, "label2id.json"), "w") as f:
            json.dump(label2id, f, indent=2)
    else:
        # Load for eval only
        model = AutoModelForSequenceClassification.from_pretrained(output_dir)
        tokenizer = AutoTokenizer.from_pretrained(output_dir)
        with open(os.path.join(output_dir, "label2id.json")) as f:
            label2id = json.load(f)
        id2label = {int(v): k for k, v in label2id.items()}
        num_labels = len(label2id)
        trainer = Trainer(model=model)

    # ----- 6. Evaluation on test set -----
    if do_eval:
        print("\n" + "=" * 60)
        print("6. EVALUATION (TEST SET)")
        print("=" * 60)
        if do_train:
            pred_output = trainer.predict(test_ds)
        else:
            pred_output = trainer.predict(test_ds)
        preds = np.argmax(pred_output.predictions, axis=1)
        test_labels = pred_output.label_ids
        if hasattr(test_labels, "numpy"):
            test_labels = test_labels.numpy()
        else:
            test_labels = np.asarray(test_labels)

        acc = accuracy_score(test_labels, preds)
        f1_macro = f1_score(test_labels, preds, average="macro")
        f1_weighted = f1_score(test_labels, preds, average="weighted")

        print("\n--- OVERALL METRICS ---")
        print(f"   Accuracy:      {acc:.4f}")
        print(f"   F1 (macro):    {f1_macro:.4f}")
        print(f"   F1 (weighted): {f1_weighted:.4f}")

        print("\n--- CLASSIFICATION REPORT ---")
        target_names = [id2label.get(i, str(i)) for i in range(num_labels)]
        print(classification_report(test_labels, preds, target_names=target_names, digits=3))

        # Save metrics
        metrics_path = os.path.join(output_dir, "test_metrics.json")
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump({
                "accuracy": acc,
                "f1_macro": f1_macro,
                "f1_weighted": f1_weighted,
            }, f, indent=2)
        print(f"\n   Metrics saved to: {metrics_path}")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    return model, tokenizer, label2id


# -----------------------------------------------------------------------------
# ENTRY POINT
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clause classification pipeline")
    parser.add_argument("--data_path", default=CONFIG["data_path"], help="Path to master_clauses.csv")
    parser.add_argument("--output_dir", default=CONFIG["output_dir"], help="Output directory")
    parser.add_argument("--model_name", default=CONFIG["model_name"], help="HuggingFace model name")
    parser.add_argument("--fast", action="store_true", help="Fast mode: DistilBERT, 2 epochs, 50%% data (~5–10x faster)")
    parser.add_argument("--no_train", action="store_true", help="Skip training (eval only)")
    parser.add_argument("--no_eval", action="store_true", help="Skip evaluation")
    args = parser.parse_args()

    run_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        model_name=args.model_name,
        do_train=not args.no_train,
        do_eval=not args.no_eval,
        fast=args.fast,
    )

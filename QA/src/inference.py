# démo finale
# src/inference.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Any

import numpy as np
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

from .config import TrainConfig, InferenceConfig, build_paths
from .features import prepare_eval_features, postprocess_qa_predictions_threshold
from .utils import load_json, normalize_text


def load_reader(model_dir: str | Path):
    model_dir = Path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir)
    model.eval()
    return tokenizer, model


def answer_question(
    context: str,
    question: str,
    tokenizer,
    model,
    train_cfg: TrainConfig,
    infer_cfg: InferenceConfig,
) -> Dict[str, Any]:
    """
    Inference SQuAD v2 style sur un (context, question) long:
    - on chunk (overflow+stride)
    - on fait passer tous les chunks
    - on postprocess avec seuil
    """
    context = normalize_text(context)
    question = normalize_text(question)

    # fake "dataset-like" single example
    examples = [{"id": "ex_0", "context": context, "question": question}]

    # build features like eval
    # on reproduit la logique de prepare_eval_features, mais en mode "single"
    tokenized = tokenizer(
        [question],
        [context],
        truncation="only_second",
        max_length=train_cfg.max_length,
        stride=train_cfg.doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
        return_tensors="np",
    )

    overflow = tokenized.pop("overflow_to_sample_mapping").tolist()
    offsets = tokenized["offset_mapping"].tolist()

    # build features list format compatible avec postprocess_qa_predictions_threshold
    features = []
    for i in range(len(overflow)):
        input_ids = tokenized["input_ids"][i].tolist()
        attention_mask = tokenized["attention_mask"][i].tolist()

        # nettoyer offsets: None hors contexte
        seq_ids = tokenized.sequence_ids(i)
        cleaned = []
        for k, o in enumerate(offsets[i]):
            cleaned.append(tuple(o) if seq_ids[k] == 1 else None)

        features.append({
            "example_id": "ex_0",
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "offset_mapping": cleaned,
        })

    # forward pass batch
    import torch
    input_ids = torch.tensor([f["input_ids"] for f in features])
    attention_mask = torch.tensor([f["attention_mask"] for f in features])

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        start_logits = outputs.start_logits.cpu().numpy()
        end_logits = outputs.end_logits.cpu().numpy()

    preds = postprocess_qa_predictions_threshold(
        examples=examples,
        features=features,
        raw_predictions=(start_logits, end_logits),
        tokenizer=tokenizer,
        threshold=infer_cfg.null_threshold,
        n_best_size=infer_cfg.n_best_size,
        max_answer_length=infer_cfg.max_answer_length,
    )

    return {
        "question": question,
        "answer": preds["ex_0"],
        "no_answer": (preds["ex_0"] == ""),
        "threshold": infer_cfg.null_threshold,
    }


def predict_clauses(
    context: str,
    questions: List[str],
    tokenizer,
    model,
    train_cfg: TrainConfig,
    infer_cfg: InferenceConfig,
) -> List[Dict[str, Any]]:
    """
    Petit helper: plusieurs questions (clauses) sur un même contrat.
    """
    outputs = []
    for q in questions:
        outputs.append(answer_question(context, q, tokenizer, model, train_cfg, infer_cfg))
    return outputs


if __name__ == "__main__":
    paths = build_paths()

    # 1) modèle final
    model_dir = paths.models_dir / "baseline_reader" / "final"

    # 2) charger le meilleur seuil si tu as lancé evaluate.py
    infer_cfg = InferenceConfig()
    summary_path = paths.metrics_dir / "eval_summary.json"
    if summary_path.exists():
        summary = load_json(summary_path)
        infer_cfg = InferenceConfig(null_threshold=float(summary.get("best_threshold", 0.0)))
        print("Loaded best threshold:", infer_cfg.null_threshold)

    train_cfg = TrainConfig()

    tokenizer, model = load_reader(model_dir)

    # Démo rapide (à remplacer par un vrai texte)
    demo_context = "This Agreement is governed by the laws of the State of California..."
    demo_question = "What is the governing law?"

    out = answer_question(demo_context, demo_question, tokenizer, model, train_cfg, infer_cfg)
    print(out)

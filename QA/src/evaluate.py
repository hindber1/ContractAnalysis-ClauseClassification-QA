# src/evaluate.py
from __future__ import annotations

from pathlib import Path

import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    Trainer,
    default_data_collator,
    set_seed,
)

from .config import TrainConfig, InferenceConfig, build_paths, ensure_dirs
from .data import load_cuad_json, flatten_cuad, split_by_contract, build_datasetdict
from .features import prepare_eval_features, postprocess_qa_predictions_threshold
from .metrics import compute_em_f1_fallback
from .utils import save_json, Timer


def evaluate_reader(
    train_cfg: TrainConfig,
    infer_cfg: InferenceConfig,
    model_dir: str | Path,
    thresholds=None,
    limit_eval_features: int | None = None,
) -> dict:
    """
    - Rebuild split (same seed) to reproduce val/test
    - Predict on val/test
    - Grid-search threshold on val, apply best to test
    - Save metrics + predictions
    """
    paths = build_paths()
    ensure_dirs(paths)
    set_seed(train_cfg.seed)

    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model dir not found: {model_dir.resolve()}")

    # ---- Load CUAD & rebuild same split ----
    cuad = load_cuad_json(paths.cuad_json)
    df = flatten_cuad(cuad)

    train_df, val_df, test_df = split_by_contract(
        df,
        seed=train_cfg.seed,
        train_ratio=train_cfg.train_ratio,
        val_ratio=train_cfg.val_ratio,
    )
    raw = build_datasetdict(train_df, val_df, test_df)

    # ---- Load model/tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir)

    # ---- Build eval features ----
    with Timer("map val features"):
        val_features = raw["validation"].map(
            lambda ex: prepare_eval_features(ex, tokenizer, train_cfg.max_length, train_cfg.doc_stride),
            batched=True,
            remove_columns=raw["validation"].column_names,
        )

    with Timer("map test features"):
        test_features = raw["test"].map(
            lambda ex: prepare_eval_features(ex, tokenizer, train_cfg.max_length, train_cfg.doc_stride),
            batched=True,
            remove_columns=raw["test"].column_names,
        )

    # Optional: limit for speed
    if limit_eval_features is None:
        limit_eval_features = train_cfg.limit_eval_features

    if limit_eval_features and limit_eval_features > 0:
        val_features = val_features.select(range(min(limit_eval_features, len(val_features))))
        test_features = test_features.select(range(min(limit_eval_features, len(test_features))))

    trainer = Trainer(model=model, data_collator=default_data_collator)

    # ---- Predict (VAL) ----
    val_examples = raw["validation"]
    with Timer("predict VAL"):
        pred_val = trainer.predict(val_features)
    start_logits_val, end_logits_val = pred_val.predictions

    val_refs = [{"id": ex["id"], "answers": ex["answers"]} for ex in val_examples]

    # ---- Threshold grid ----
    if thresholds is None:
        thresholds = [-5, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 5]

    grid = []
    for th in thresholds:
        preds = postprocess_qa_predictions_threshold(
            examples=val_examples,
            features=val_features,
            raw_predictions=(start_logits_val, end_logits_val),
            tokenizer=tokenizer,
            threshold=float(th),
            n_best_size=infer_cfg.n_best_size,
            max_answer_length=infer_cfg.max_answer_length,
        )
        res = compute_em_f1_fallback(preds, val_refs)
        grid.append({"threshold": float(th), "exact_match": res["exact_match"], "f1": res["f1"]})

    grid_df = pd.DataFrame(grid).sort_values("f1", ascending=False).reset_index(drop=True)
    best_threshold = float(grid_df.iloc[0]["threshold"])
    best_val = grid_df.iloc[0].to_dict()

    # ---- Evaluate VAL at best threshold ----
    val_predictions_best = postprocess_qa_predictions_threshold(
        examples=val_examples,
        features=val_features,
        raw_predictions=(start_logits_val, end_logits_val),
        tokenizer=tokenizer,
        threshold=best_threshold,
        n_best_size=infer_cfg.n_best_size,
        max_answer_length=infer_cfg.max_answer_length,
    )
    results_val_best = compute_em_f1_fallback(val_predictions_best, val_refs)

    # ---- Predict (TEST) ----
    test_examples = raw["test"]
    with Timer("predict TEST"):
        pred_test = trainer.predict(test_features)
    start_logits_test, end_logits_test = pred_test.predictions

    test_refs = [{"id": ex["id"], "answers": ex["answers"]} for ex in test_examples]

    test_predictions_best = postprocess_qa_predictions_threshold(
        examples=test_examples,
        features=test_features,
        raw_predictions=(start_logits_test, end_logits_test),
        tokenizer=tokenizer,
        threshold=best_threshold,
        n_best_size=infer_cfg.n_best_size,
        max_answer_length=infer_cfg.max_answer_length,
    )
    results_test_best = compute_em_f1_fallback(test_predictions_best, test_refs)

    # ---- Save outputs ----
    out = {
        "model_dir": str(model_dir),
        "best_threshold": best_threshold,
        "val_best": best_val,
        "val_metrics_best": results_val_best,
        "test_metrics_best": results_test_best,
        "threshold_grid_top5": grid_df.head(5).to_dict(orient="records"),
    }

    save_json(paths.metrics_dir / "threshold_grid.json", grid_df.to_dict(orient="records"))
    save_json(paths.metrics_dir / "val_metrics.json", results_val_best)
    save_json(paths.metrics_dir / "test_metrics.json", results_test_best)
    save_json(paths.metrics_dir / "eval_summary.json", out)

    # Predictions (optionnel mais utile)
    save_json(paths.predictions_dir / "val_predictions.json", val_predictions_best)
    save_json(paths.predictions_dir / "test_predictions.json", test_predictions_best)

    print("✅ Best threshold:", best_threshold)
    print("✅ VAL:", results_val_best)
    print("✅ TEST:", results_test_best)

    return out


if __name__ == "__main__":
    train_cfg = TrainConfig()
    infer_cfg = InferenceConfig()

    paths = build_paths()
    # modèle sauvegardé par train.py : results/models/baseline_reader/final
    model_dir = paths.models_dir / "baseline_reader" / "final"

    out = evaluate_reader(train_cfg, infer_cfg, model_dir=model_dir)
    print(out)

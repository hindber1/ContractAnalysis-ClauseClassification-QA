# src/train.py
from __future__ import annotations

from pathlib import Path

from datasets import DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    default_data_collator,
    set_seed,
)

from .config import TrainConfig, build_paths, ensure_dirs
from .data import load_cuad_json, flatten_cuad, split_by_contract, build_datasetdict
from .features import prepare_train_features, prepare_eval_features
from .utils import save_json, Timer


def train_reader(
    cfg: TrainConfig,
    output_subdir: str = "baseline_reader",
) -> dict:
    """
    Entraîne un modèle extractif QA baseline (SQuAD v2 style) sur CUAD.
    Retourne un dict avec infos utiles (paths, tailles, etc.)
    """
    paths = build_paths()
    ensure_dirs(paths)

    set_seed(cfg.seed)

    # -------- Load & flatten CUAD --------
    cuad = load_cuad_json(paths.cuad_json)
    df = flatten_cuad(cuad)

    train_df, val_df, test_df = split_by_contract(
        df,
        seed=cfg.seed,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
    )

    raw: DatasetDict = build_datasetdict(train_df, val_df, test_df)

    # -------- Tokenizer --------
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)

    # -------- Feature mapping --------
    with Timer("map train features"):
        train_features = raw["train"].map(
            lambda ex: prepare_train_features(ex, tokenizer, cfg.max_length, cfg.doc_stride),
            batched=True,
            remove_columns=raw["train"].column_names,
        )

    with Timer("map eval features"):
        val_features = raw["validation"].map(
            lambda ex: prepare_eval_features(ex, tokenizer, cfg.max_length, cfg.doc_stride),
            batched=True,
            remove_columns=raw["validation"].column_names,
        )

    # Fast dev limits (éviter de perdre du temps)
    if cfg.limit_train_features and cfg.limit_train_features > 0:
        train_features = train_features.select(range(min(cfg.limit_train_features, len(train_features))))
    if cfg.limit_eval_features and cfg.limit_eval_features > 0:
        val_features = val_features.select(range(min(cfg.limit_eval_features, len(val_features))))

    # -------- Model --------
    model = AutoModelForQuestionAnswering.from_pretrained(cfg.model_name)

    # -------- Output dirs --------
    run_dir = paths.models_dir / output_subdir
    run_dir.mkdir(parents=True, exist_ok=True)

    # -------- TrainingArgs --------
    args = TrainingArguments(
        output_dir=str(run_dir),
        eval_strategy=cfg.eval_strategy,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,              # si tu veux full epochs: mets -1 dans config
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=cfg.logging_steps,
        save_total_limit=cfg.save_total_limit,
        report_to=cfg.report_to,
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_features,
        eval_dataset=val_features,
        data_collator=default_data_collator,
    )

    # -------- Train --------
    with Timer("TRAIN"):
        trainer.train()

    # -------- Save final --------
    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    info = {
        "model_name": cfg.model_name,
        "max_length": cfg.max_length,
        "doc_stride": cfg.doc_stride,
        "seed": cfg.seed,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_features_used": int(len(train_features)),
        "val_features_used": int(len(val_features)),
        "final_dir": str(final_dir),
    }

    save_json(run_dir / "run_info.json", info)
    return info


if __name__ == "__main__":
    cfg = TrainConfig()
    out = train_reader(cfg, output_subdir="baseline_reader")
    print("✅ Training done.")
    print(out)

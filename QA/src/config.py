# paramètres
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    # Racine du projet = dossier qui contient datasets/, results/, src/
    project_root: Path

    @property
    def datasets_dir(self) -> Path:
        return self.project_root / "datasets"

    @property
    def cuad_json(self) -> Path:
        return self.datasets_dir / "CUAD_v1.json"

    @property
    def results_dir(self) -> Path:
        return self.project_root / "results"

    @property
    def models_dir(self) -> Path:
        return self.results_dir / "models"

    @property
    def metrics_dir(self) -> Path:
        return self.results_dir / "metrics"

    @property
    def predictions_dir(self) -> Path:
        return self.results_dir / "predictions"


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42

    # Model
    model_name: str = "roberta-base"   # plus tard: "microsoft/deberta-v3-base"

    # QA chunking
    max_length: int = 384             # 256 est très court; 384 est un bon compromis
    doc_stride: int = 128             # overlap utile pour spans coupés

    # Training (mode "rapide" par défaut)
    num_train_epochs: float = 1.0
    max_steps: int = 500              # tu peux mettre -1 pour "full epoch"
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8

    eval_strategy: str = "epoch"      # "steps" possible
    logging_steps: int = 50
    save_total_limit: int = 2
    report_to: str = "none"

    # Dataset split (by contract)
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    # test_ratio = 1 - train_ratio - val_ratio

    # Dev mode (pour ne pas perdre du temps)
    limit_train_features: int = 2000  # 0 => no limit
    limit_eval_features: int = 500    # 0 => no limit


@dataclass(frozen=True)
class InferenceConfig:
    # Postprocess
    n_best_size: int = 20
    max_answer_length: int = 200

    # No-answer calibration threshold
    # decision: answer if best_score > best_null_score + threshold
    null_threshold: float = 0.0


def get_project_root() -> Path:
    """
    Retourne la racine du projet en se basant sur l'emplacement de src/.
    Si ton projet est: ContractAnalysisProject/src/config.py
    alors project_root = ContractAnalysisProject
    """
    return Path(__file__).resolve().parents[1]


def build_paths(project_root: Path | None = None) -> Paths:
    root = project_root or get_project_root()
    return Paths(project_root=root)


def ensure_dirs(paths: Paths) -> None:
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.metrics_dir.mkdir(parents=True, exist_ok=True)
    paths.predictions_dir.mkdir(parents=True, exist_ok=True)

#helpers
from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def normalize_text(s: str | None) -> str:
    """
    Normalisation légère (utile pour CUAD):
    - remplace NBSP
    - compresse les espaces
    """
    if s is None:
        return ""
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def set_global_seed(seed: int) -> None:
    """
    Seed python / numpy + variables d'environnement utiles.
    (HF/torch seed sera géré côté train avec transformers.set_seed)
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def save_json(path: str | Path, data: Any, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Support dataclasses (TrainConfig etc.)
    if is_dataclass(data):
        data = asdict(data)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class Timer:
    """
    Petit timer pour mesurer des blocs sans complexité.
    Usage:
        with Timer("tokenize"):
            ...
    """
    def __init__(self, name: str = ""):
        self.name = name
        self.t0 = 0.0

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, exc_type, exc, tb):
        dt = time.time() - self.t0
        if self.name:
            print(f"[Timer] {self.name}: {dt:.2f}s")
        else:
            print(f"[Timer] {dt:.2f}s")
        return False

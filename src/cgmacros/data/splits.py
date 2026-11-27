from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.model_selection import GroupKFold

from ..config import CONFIG

DEFAULT_N_SPLITS = 5


def build_splits(
    subjects: Sequence[str],
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    seed: int = CONFIG.seed,
) -> dict:
    unique = sorted({str(subject) for subject in subjects}, key=int)
    if len(unique) < n_splits:
        raise ValueError("numero de participantes menor que o numero de folds")

    groups = np.asarray(unique)
    splitter = GroupKFold(n_splits=n_splits)
    folds = [
        {
            "fold": fold,
            "train": groups[train_indices].tolist(),
            "test": groups[test_indices].tolist(),
        }
        for fold, (train_indices, test_indices) in enumerate(
            splitter.split(groups, groups=groups)
        )
    ]

    return {"seed": int(seed), "n_splits": int(n_splits), "folds": folds}


def save_splits(splits: dict, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(splits, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def load_splits(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def fold_masks(groups: pd.Series, splits: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    values = groups.to_numpy()
    masks: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in splits["folds"]:
        train = np.isin(values, fold["train"])
        test = np.isin(values, fold["test"])
        if train.any() and test.any():
            masks.append((train, test))
    if not masks:
        raise ValueError("nenhum fold com treino e teste disponiveis")
    return masks

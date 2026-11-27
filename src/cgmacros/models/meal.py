from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ..config import CONFIG
from ..features.meal import FEATURE_COLUMNS, MealDataset
from .metrics import per_subject_metrics, summarize_metrics
from .validation import fold_masks

TARGET_TRANSFORMS = ("identity", "log1p")


@dataclass(frozen=True)
class VariantResult:
    features: list[str]
    target_transform: str
    predictions: np.ndarray
    fold_ids: np.ndarray
    metrics: dict[str, Any]
    model: XGBRegressor


def make_model() -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=CONFIG.seed,
        n_jobs=CONFIG.n_jobs,
    )


def apply_transform(values: np.ndarray, transform: str) -> np.ndarray:
    if transform == "identity":
        return values.astype(float)
    if transform == "log1p":
        return np.log1p(np.maximum(values, 0.0))
    raise ValueError(f"transform desconhecido: {transform}")


def invert_transform(values: np.ndarray, transform: str) -> np.ndarray:
    if transform == "identity":
        restored = values
    elif transform == "log1p":
        restored = np.expm1(values)
    else:
        raise ValueError(f"transform desconhecido: {transform}")
    return np.maximum(restored, 0.0)


def predictions_metrics(dataset: MealDataset, predictions: np.ndarray) -> dict[str, Any]:
    frame = pd.DataFrame(
        {
            "subject": dataset.groups.to_numpy(),
            "y_true": dataset.y.to_numpy(),
            "y_pred": predictions,
        }
    )
    per_subject = per_subject_metrics(frame)
    return {
        "summary": summarize_metrics(per_subject),
        "per_subject": per_subject,
    }


def oof_predictions(
    dataset: MealDataset,
    splits: dict[str, Any],
    features: list[str],
    transform: str,
) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.full(len(dataset.y), np.nan, dtype=float)
    fold_ids = np.full(len(dataset.y), -1, dtype=int)
    targets = apply_transform(dataset.y.to_numpy(), transform)

    for fold_number, (train, test) in enumerate(fold_masks(dataset.groups, splits)):
        model = make_model()
        model.fit(dataset.X.loc[train, features], targets[train])
        predictions[test] = invert_transform(
            model.predict(dataset.X.loc[test, features]),
            transform,
        )
        fold_ids[test] = fold_number

    if not np.isfinite(predictions).all():
        raise ValueError("previsoes out-of-fold faltantes")
    return predictions, fold_ids


def evaluate_variant(
    dataset: MealDataset,
    splits: dict[str, Any],
    features: list[str],
) -> VariantResult:
    candidates: dict[str, tuple[float, np.ndarray, np.ndarray, dict[str, Any]]] = {}
    for transform in TARGET_TRANSFORMS:
        predictions, fold_ids = oof_predictions(dataset, splits, features, transform)
        metrics = predictions_metrics(dataset, predictions)
        candidates[transform] = (
            metrics["summary"]["mae"],
            predictions,
            fold_ids,
            metrics,
        )

    transform = min(candidates, key=lambda name: candidates[name][0])
    _, predictions, fold_ids, metrics = candidates[transform]

    model = make_model()
    model.fit(
        dataset.X.loc[:, features],
        apply_transform(dataset.y.to_numpy(), transform),
    )

    return VariantResult(
        features=list(features),
        target_transform=transform,
        predictions=predictions,
        fold_ids=fold_ids,
        metrics=metrics,
        model=model,
    )

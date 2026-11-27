from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..data.splits import load_splits
from ..features.meal import MealDataset, load_meal_dataset
from .metrics import per_subject_metrics, summarize_metrics

CARBS_FEATURES = ["adj_carbs"]
PRE_CGM_CARBS_FEATURES = ["pre_cgm_mean_15", "adj_carbs"]
BASELINE_NAMES = ("subject_mean", "carbs_linear", "pre_cgm_carbs_ridge")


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


def subject_mean_predictions(
    y: pd.Series,
    groups: pd.Series,
    splits: dict[str, Any],
) -> np.ndarray:
    predictions = np.full(len(y), np.nan, dtype=float)
    y_values = y.to_numpy(dtype=float)
    group_values = groups.to_numpy()

    for train, test in fold_masks(groups, splits):
        training = pd.DataFrame(
            {"subject": group_values[train], "y": y_values[train]}
        )
        means = training.groupby("subject")["y"].mean()
        fallback = float(y_values[train].mean())
        predictions[test] = (
            pd.Series(group_values[test]).map(means).fillna(fallback).to_numpy()
        )

    if not np.isfinite(predictions).all():
        raise ValueError("previsoes faltantes na baseline de media por participante")
    return predictions


def sklearn_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    splits: dict[str, Any],
    estimator: Pipeline,
    feature_columns: list[str],
) -> np.ndarray:
    predictions = np.full(len(y), np.nan, dtype=float)
    features = X.loc[:, feature_columns]

    for train, test in fold_masks(groups, splits):
        model = clone(estimator)
        model.fit(features.loc[train], y.loc[train])
        predictions[test] = model.predict(features.loc[test])

    if not np.isfinite(predictions).all():
        raise ValueError("previsoes faltantes na baseline sklearn")
    return predictions


def make_linear_baseline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LinearRegression()),
        ]
    )


def make_ridge_baseline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    )


def evaluate_baselines(
    dataset: MealDataset,
    splits: dict[str, Any],
) -> dict[str, dict[str, object]]:
    predictions = {
        "subject_mean": subject_mean_predictions(dataset.y, dataset.groups, splits),
        "carbs_linear": sklearn_predictions(
            dataset.X,
            dataset.y,
            dataset.groups,
            splits,
            make_linear_baseline(),
            CARBS_FEATURES,
        ),
        "pre_cgm_carbs_ridge": sklearn_predictions(
            dataset.X,
            dataset.y,
            dataset.groups,
            splits,
            make_ridge_baseline(),
            PRE_CGM_CARBS_FEATURES,
        ),
    }

    frame = pd.DataFrame(
        {
            "subject": dataset.groups.to_numpy(),
            "y_true": dataset.y.to_numpy(),
        }
    )
    results: dict[str, dict[str, object]] = {}
    for name in BASELINE_NAMES:
        per_subject = per_subject_metrics(frame.assign(y_pred=predictions[name]))
        results[name] = {
            "summary": summarize_metrics(per_subject),
            "per_subject": per_subject,
        }
    return results


def evaluate_baselines_from_artifacts(
    processed_dir: str | Path,
) -> dict[str, dict[str, object]]:
    root = Path(processed_dir)
    dataset = load_meal_dataset(root)
    splits = load_splits(root / "splits.json")
    return evaluate_baselines(dataset, splits)

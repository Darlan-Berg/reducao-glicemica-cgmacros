from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..features.meal import load_meal_dataset
from ..models.artifacts import load_model_bundle
from ..models.explain import feature_importance
from ..models.json_utils import to_json_text
from ..models.metrics import per_subject_metrics, summarize_metrics


def save_feature_importance(
    artifacts_dir: str | Path,
    importance_type: str = "gain",
) -> dict[str, Any]:
    bundle = load_model_bundle(artifacts_dir)
    table = feature_importance(bundle.model, bundle.features, importance_type)
    metrics_dir = Path(artifacts_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "importance_type": importance_type,
        "rows": table.to_dict(orient="records"),
    }
    (metrics_dir / "feature_importance.json").write_text(
        to_json_text(report),
        encoding="utf-8",
    )
    return report


def error_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    errors = frame["y_true"] - frame["y_pred"]
    subject_summary = summarize_metrics(per_subject_metrics(frame))
    return {
        "n": int(len(frame)),
        "n_subjects": int(frame["subject"].nunique()),
        "mae": subject_summary["mae"],
        "rmse": subject_summary["rmse"],
        "spearman": subject_summary["spearman"],
        "mae_std": subject_summary["mae_std"],
        "row_mae": float(errors.abs().mean()),
        "row_rmse": float(np.sqrt((errors**2).mean())),
        "bias": float(errors.mean()),
        "y_true_mean": float(frame["y_true"].mean()),
        "y_pred_mean": float(frame["y_pred"].mean()),
    }


def group_error_rows(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for values, group in frame.groupby(columns, sort=True, dropna=False):
        keys = values if isinstance(values, tuple) else (values,)
        row: dict[str, Any] = {
            column: str(value) for column, value in zip(columns, keys)
        }
        row.update(error_metrics(group))
        rows.append(row)
    rows.sort(key=lambda row: row["mae"], reverse=True)
    return rows


def save_error_analysis(artifacts_dir: str | Path) -> dict[str, Any]:
    root = Path(artifacts_dir)
    processed = root / "processed"
    metrics_dir = root / "metrics"

    dataset = load_meal_dataset(processed)
    static = pd.read_parquet(processed / "participants.parquet")
    predictions = pd.read_csv(
        metrics_dir / "meal_predictions.csv",
        parse_dates=["timestamp"],
    )

    details = dataset.frame.loc[:, ["subject", "timestamp", "meal_type"]].copy()
    details["subject"] = details["subject"].astype(str)
    details["timestamp"] = pd.to_datetime(details["timestamp"])
    status = static.loc[:, ["subject", "diabetes_status"]].copy()
    status["subject"] = status["subject"].astype(str)

    frame = predictions.copy()
    frame["subject"] = frame["subject"].astype(str)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.merge(
        details,
        on=["subject", "timestamp"],
        how="left",
        validate="one_to_one",
    )
    frame = frame.merge(
        status,
        on="subject",
        how="left",
        validate="many_to_one",
    )
    if frame["meal_type"].isna().any() or frame["diabetes_status"].isna().any():
        raise ValueError("previsoes sem status ou tipo de refeicao")

    report = {
        "overall": error_metrics(frame),
        "by_status": group_error_rows(frame, ["diabetes_status"]),
        "by_meal_type": group_error_rows(frame, ["meal_type"]),
        "by_status_meal_type": group_error_rows(
            frame,
            ["diabetes_status", "meal_type"],
        ),
    }
    (metrics_dir / "error_analysis.json").write_text(
        to_json_text(report),
        encoding="utf-8",
    )
    return report

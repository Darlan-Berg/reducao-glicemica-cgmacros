from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ..config import CONFIG
from ..data.activity import ACTIVITY_FEATURE_COLUMNS
from ..data.splits import load_splits
from ..features.meal import FEATURE_COLUMNS, MealDataset, load_meal_dataset
from ..models.baselines import evaluate_baselines
from ..models.meal import VariantResult, evaluate_variant

NO_ACTIVITY_FEATURES = [
    feature for feature in FEATURE_COLUMNS if feature not in ACTIVITY_FEATURE_COLUMNS
]


def load_context(artifacts_dir: str | Path) -> tuple[MealDataset, dict[str, Any]]:
    processed = Path(artifacts_dir) / "processed"
    return load_meal_dataset(processed), load_splits(processed / "splits.json")


def baseline_summaries(
    baselines: dict[str, dict[str, object]],
) -> dict[str, dict[str, float]]:
    return {
        name: result["summary"]
        for name, result in baselines.items()
    }


def persist_variant(
    artifacts_dir: str | Path,
    result: VariantResult,
    dataset: MealDataset,
    *,
    baselines: dict[str, dict[str, object]] | None = None,
    ablation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(artifacts_dir)
    models_dir = root / "models"
    metrics_dir = root / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(result.model, models_dir / "meal.joblib")
    model_info = {
        "model": "XGBRegressor",
        "features": result.features,
        "target_transform": result.target_transform,
        "seed": CONFIG.seed,
        "n_jobs": CONFIG.n_jobs,
    }
    (models_dir / "meal_features.json").write_text(
        json.dumps(model_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    predictions = pd.DataFrame(
        {
            "subject": dataset.groups.to_numpy(),
            "timestamp": dataset.timestamps.to_numpy(),
            "fold": result.fold_ids,
            "y_true": dataset.y.to_numpy(),
            "y_pred": result.predictions,
        }
    )
    predictions.to_csv(metrics_dir / "meal_predictions.csv", index=False)

    report: dict[str, Any] = {
        "model": model_info,
        "summary": result.metrics["summary"],
        "per_subject": result.metrics["per_subject"].to_dict(orient="records"),
    }
    if baselines is not None:
        report["baselines"] = baseline_summaries(baselines)
    if ablation is not None:
        report["ablation"] = ablation

    (metrics_dir / "meal.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def train_meal(artifacts_dir: str | Path) -> dict[str, Any]:
    dataset, splits = load_context(artifacts_dir)
    baselines = evaluate_baselines(dataset, splits)
    result = evaluate_variant(dataset, splits, FEATURE_COLUMNS)
    return persist_variant(artifacts_dir, result, dataset, baselines=baselines)


def run_ablation(artifacts_dir: str | Path) -> dict[str, Any]:
    dataset, splits = load_context(artifacts_dir)
    with_activity = evaluate_variant(dataset, splits, FEATURE_COLUMNS)
    without_activity = evaluate_variant(dataset, splits, NO_ACTIVITY_FEATURES)

    mae_with = with_activity.metrics["summary"]["mae"]
    mae_without = without_activity.metrics["summary"]["mae"]
    improvement = mae_without - mae_with
    selected = "with_activity" if improvement >= 0 else "without_activity"
    report = {
        "mae_with_activity": mae_with,
        "mae_without_activity": mae_without,
        "mae_improvement_with_activity": improvement,
        "selected": selected,
        "with_activity": {
            "target_transform": with_activity.target_transform,
            "summary": with_activity.metrics["summary"],
        },
        "without_activity": {
            "target_transform": without_activity.target_transform,
            "summary": without_activity.metrics["summary"],
        },
    }

    metrics_dir = Path(artifacts_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "ablation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    baselines = evaluate_baselines(dataset, splits)
    chosen = with_activity if selected == "with_activity" else without_activity
    persist_variant(
        artifacts_dir,
        chosen,
        dataset,
        baselines=baselines,
        ablation=report,
    )
    return report

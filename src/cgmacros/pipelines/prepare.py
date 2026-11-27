from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.activity import PRE_OFFSETS


def data_version(data_root: str | Path) -> str:
    root = Path(data_root)
    entries = sorted(
        (
            path.relative_to(root).as_posix(),
            path.stat().st_size,
        )
        for path in root.rglob("*.csv")
    )
    payload = "\n".join(f"{name}:{size}" for name, size in entries).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def pre_window_coverage(meals: pd.DataFrame, activity: pd.DataFrame, column: str) -> float:
    grids = {
        subject: group.set_index("timestamp").sort_index()
        for subject, group in activity.groupby("subject")
    }
    values = []
    for row in meals.itertuples(index=False):
        grid = grids.get(row.subject)
        if grid is None:
            values.append(0.0)
            continue
        start = row.timestamp.floor("5min")
        times = [start - pd.Timedelta(minutes=minute) for minute in PRE_OFFSETS]
        values.append(float(grid[column].reindex(times).notna().mean()))
    return float(np.mean(values))


def build_qc_report(
    data_root: str | Path,
    participants: dict[str, pd.DataFrame],
    static: pd.DataFrame,
    cgm: pd.DataFrame,
    meals: pd.DataFrame,
    activity: pd.DataFrame,
    activity_features: pd.DataFrame,
    splits: dict[str, Any],
) -> dict[str, Any]:
    targets_valid = meals["baseline_glucose"].notna()

    return {
        "data_version": data_version(data_root),
        "counts": {
            "participants": len(participants),
            "static_rows": len(static),
            "cgm_bins": len(cgm),
            "meals": len(meals),
            "meals_with_targets": int(targets_valid.sum()),
            "activity_bins": len(activity),
            "activity_feature_rows": len(activity_features),
            "folds": len(splits["folds"]),
            "subjects_per_test_fold": [len(fold["test"]) for fold in splits["folds"]],
        },
        "flags": {
            "amount_consumed_missing": int(meals["amount_consumed_missing_flag"].sum()),
            "fiber_missing": int(meals["fiber_missing_flag"].sum()),
            "macro_outliers": int(meals["macro_outlier_flag"].sum()),
            "calories_nonpositive": int((meals["calories"] <= 0).sum()),
            "overlap": int(meals["overlap_flag"].sum()),
            "cgm_coverage_ok": int(meals["coverage_flag"].sum()),
            "activity_missing": int(activity_features["act_missing"].sum()),
        },
        "coverage": {
            "dexcom_observed": float(cgm["cgm_mask"].mean()),
            "cgm_interpolated_bins": int((cgm["cgm_mask"] == 0).sum()),
            "target_valid": float(targets_valid.mean()),
            "met_observed_pre_2h": pre_window_coverage(meals, activity, "mets"),
            "hr_observed_pre_2h": pre_window_coverage(meals, activity, "hr"),
            "calories_activity_observed_pre_2h": pre_window_coverage(
                meals, activity, "calories_activity"
            ),
        },
        "splits": {
            "seed": splits["seed"],
            "n_splits": splits["n_splits"],
        },
    }


def save_qc_report(report: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination

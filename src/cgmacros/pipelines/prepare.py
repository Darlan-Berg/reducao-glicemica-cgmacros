from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import CONFIG
from ..data.activity import PRE_OFFSETS, build_activity, build_activity_features
from ..data.cgm import build_cgm
from ..data.load import load_participants
from ..data.meals import build_meals
from ..data.splits import DEFAULT_N_SPLITS, build_splits, save_splits
from ..data.static import load_static


def data_version(data_root: str | Path) -> str:
    root = Path(data_root)
    entries = []
    for path in sorted(root.rglob("*.csv")):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        name = path.relative_to(root).as_posix()
        entries.append(f"{name}:{digest.hexdigest()}")
    payload = "\n".join(entries).encode("utf-8")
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
    targets_valid = meals["target_valid_flag"].astype(bool)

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
            "amount_consumed_invalid": int(meals["amount_consumed_invalid_flag"].sum()),
            "fiber_missing": int(meals["fiber_missing_flag"].sum()),
            "macro_outliers": int(meals["macro_outlier_flag"].sum()),
            "calories_nonpositive": int((meals["calories"] <= 0).sum()),
            "overlap": int(meals["overlap_flag"].sum()),
            "cgm_coverage_ok": int(meals["coverage_flag"].sum()),
            "target_valid_flag": int(meals["target_valid_flag"].sum()),
            "activity_missing": int(activity_features["act_missing"].sum()),
        },
        "coverage": {
            "dexcom_observed": float(cgm["cgm_mask"].mean()),
            "cgm_unobserved_bins": int((cgm["cgm_mask"] == 0).sum()),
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


def write_parquet(frame: pd.DataFrame, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, engine="pyarrow")
    temporary.replace(destination)
    return destination


def prepare(
    data_root: str | Path,
    out: str | Path,
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    seed: int = CONFIG.seed,
) -> dict[str, Any]:
    participants = load_participants(data_root)
    static = load_static(data_root)
    cgm = build_cgm(participants)
    meals = build_meals(participants, cgm=cgm)
    activity = build_activity(participants)
    activity_features = build_activity_features(meals, activity)
    splits = build_splits(participants, n_splits=n_splits, seed=seed)
    report = build_qc_report(
        data_root,
        participants,
        static,
        cgm,
        meals,
        activity,
        activity_features,
        splits,
    )

    processed = Path(out) / "processed"
    write_parquet(static, processed / "participants.parquet")
    write_parquet(cgm, processed / "cgm_5min.parquet")
    write_parquet(meals, processed / "meals.parquet")
    write_parquet(activity, processed / "activity_5min.parquet")
    save_splits(splits, processed / "splits.json")
    save_qc_report(report, processed / "qc.json")
    return report

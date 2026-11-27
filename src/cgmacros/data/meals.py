from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE_MEAL_COLUMNS = [
    "subject",
    "timestamp",
    "meal_type",
    "calories",
    "carbs",
    "protein",
    "fat",
    "fiber",
    "amount_consumed",
    "amount_consumed_missing_flag",
    "amount_consumed_invalid_flag",
    "adj_calories",
    "adj_carbs",
    "adj_protein",
    "adj_fat",
    "adj_fiber",
    "fiber_missing_flag",
    "macro_outlier_flag",
]
TARGET_COLUMNS = [
    "baseline_glucose",
    "iauc_0_2h",
    "peak",
    "glucose_2h",
    "time_to_peak",
    "overlap_flag",
    "coverage_flag",
    "target_valid_flag",
]
MEAL_COLUMNS = BASE_MEAL_COLUMNS + TARGET_COLUMNS
ADJUSTED_COLUMNS = {
    "calories": "adj_calories",
    "carbs": "adj_carbs",
    "protein": "adj_protein",
    "fat": "adj_fat",
    "fiber": "adj_fiber",
}
MACRO_RANGES = {
    "calories": (30.0, 1180.0),
    "carbs": (0.0, 176.0),
    "protein": (3.0, 176.0),
    "fat": (0.0, 176.0),
    "fiber": (0.0, 176.0),
}
MEAL_TYPE_CATEGORIES = ("breakfast", "lunch", "dinner", "snack")
MEAL_TYPE_MAP = {
    "breakfast": "breakfast",
    "lunch": "lunch",
    "dinner": "dinner",
    "snack": "snack",
    "snacks": "snack",
    "snack 1": "snack",
}
BASELINE_OFFSETS = (15, 10, 5)
POST_OFFSETS = tuple(range(5, 121, 5))
MIN_BASELINE_BINS = 2
MIN_COVERAGE = 0.8
GRID_MINUTES = 5
OVERLAP_WINDOW_MINUTES = 120


def normalize_meal_type(value: str) -> str:
    normalized = str(value).replace("_", " ").replace("-", " ").strip().lower()
    normalized = re.sub(r"\s+", " ", normalized)
    if normalized not in MEAL_TYPE_MAP:
        raise ValueError(f"meal_type desconhecido: {value}")
    return MEAL_TYPE_MAP[normalized]


def adjust_macros(meals: pd.DataFrame) -> pd.DataFrame:
    result = meals.copy()
    amount = pd.to_numeric(result["amount_consumed"], errors="coerce")
    missing = amount.isna()
    invalid = amount.notna() & ((amount < 0.0) | (amount > 100.0))
    result["amount_consumed_missing_flag"] = missing.astype("int8")
    result["amount_consumed_invalid_flag"] = invalid.astype("int8")
    factor = amount.where(~(missing | invalid), 100.0) / 100.0

    for raw, adjusted in ADJUSTED_COLUMNS.items():
        result[adjusted] = result[raw] * factor

    result["fiber_missing_flag"] = (
        result["fiber"].isna() | (result["fiber"] <= 0)
    ).astype("int8")

    outlier = pd.Series(False, index=result.index)
    for column, (low, high) in MACRO_RANGES.items():
        values = result[column]
        outlier |= values.notna() & ((values < low) | (values > high))
    outlier |= amount.notna() & ((amount < 0.0) | (amount > 100.0))
    result["macro_outlier_flag"] = outlier.astype("int8")

    return result


def add_targets(meals: pd.DataFrame, cgm: pd.DataFrame) -> pd.DataFrame:
    result = meals.copy()
    result["overlap_flag"] = np.int8(0)

    for _, group in result.groupby("subject", sort=False):
        ordered = group.sort_values("timestamp")
        gap = ordered["timestamp"].diff().dt.total_seconds().div(60)
        flagged = gap.le(OVERLAP_WINDOW_MINUTES) | gap.shift(-1).le(OVERLAP_WINDOW_MINUTES)
        result.loc[ordered.index, "overlap_flag"] = flagged.fillna(False).astype("int8").to_numpy()

    grids = {
        subject: group.set_index("timestamp").sort_index()
        for subject, group in cgm.groupby("subject")
    }

    for column in ("baseline_glucose", "iauc_0_2h", "peak", "glucose_2h", "time_to_peak"):
        result[column] = np.nan
    result["coverage_flag"] = np.int8(0)
    result["target_valid_flag"] = np.int8(0)

    for index, row in result.iterrows():
        grid = grids.get(row["subject"])
        if grid is None:
            continue

        start = row["timestamp"].floor("5min")
        pre_times = [start - pd.Timedelta(minutes=minute) for minute in BASELINE_OFFSETS]
        post_times = [start + pd.Timedelta(minutes=minute) for minute in POST_OFFSETS]

        pre_mask = grid["cgm_mask"].reindex(pre_times).to_numpy()
        post_mask = grid["cgm_mask"].reindex(post_times).to_numpy()
        pre_values = grid["dexcom"].reindex(pre_times).to_numpy(dtype=float)
        post_values = grid["dexcom"].reindex(post_times).to_numpy(dtype=float)

        coverage = float((post_mask == 1).mean())
        result.at[index, "coverage_flag"] = np.int8(coverage >= MIN_COVERAGE)

        if (pre_mask == 1).sum() < MIN_BASELINE_BINS:
            continue
        if coverage < MIN_COVERAGE or not np.isfinite(post_values).all():
            continue

        baseline = float(np.nanmean(pre_values[pre_mask == 1]))
        if not np.isfinite(baseline):
            continue

        increments = np.maximum(post_values - baseline, 0.0)
        peak_index = int(np.argmax(post_values))

        result.at[index, "baseline_glucose"] = baseline
        result.at[index, "iauc_0_2h"] = float(increments.sum() * GRID_MINUTES)
        result.at[index, "peak"] = float(post_values[peak_index] - baseline)
        result.at[index, "glucose_2h"] = float(post_values[-1])
        result.at[index, "time_to_peak"] = float(POST_OFFSETS[peak_index])
        result.at[index, "target_valid_flag"] = np.int8(1)

    return result.loc[:, MEAL_COLUMNS]


def extract_meals(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"subject", "timestamp", "meal_type", "calories", "carbs", "protein", "fat", "fiber"}
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"colunas ausentes: {sorted(missing)}")

    meals = frame.loc[frame["meal_type"].notna()].copy()
    meals["subject"] = meals["subject"].astype(str)
    meals["meal_type"] = meals["meal_type"].map(normalize_meal_type)

    for column in ("calories", "carbs", "protein", "fat", "fiber"):
        meals[column] = pd.to_numeric(meals[column], errors="coerce")

    if "amount_consumed" in meals.columns:
        meals["amount_consumed"] = pd.to_numeric(meals["amount_consumed"], errors="coerce")
    else:
        meals["amount_consumed"] = np.nan

    meals = adjust_macros(meals)
    result = meals.loc[:, BASE_MEAL_COLUMNS].copy()
    result["meal_type"] = pd.Categorical(result["meal_type"], categories=MEAL_TYPE_CATEGORIES)
    return result.reset_index(drop=True)


def build_meals(
    participants: dict[str, pd.DataFrame],
    cgm: pd.DataFrame | None = None,
) -> pd.DataFrame:
    frames = [extract_meals(frame) for frame in participants.values()]
    if not frames:
        raise ValueError("nenhum participante fornecido")

    result = pd.concat(frames, ignore_index=True)
    result = (
        result.assign(_subject_num=result["subject"].astype(int))
        .sort_values(["_subject_num", "timestamp"], ignore_index=True)
        .drop(columns="_subject_num")
        .reset_index(drop=True)
    )

    if cgm is not None:
        result = add_targets(result, cgm)

    return result


def load_meals(data_root: str | Path, cgm: pd.DataFrame | None = None) -> pd.DataFrame:
    from .load import load_participants

    return build_meals(load_participants(data_root), cgm=cgm)

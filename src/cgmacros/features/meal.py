from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.activity import ACTIVITY_FEATURE_COLUMNS, build_activity_features
from ..data.meals import MEAL_TYPE_CATEGORIES
from ..data.static import STATUS_CATEGORIES

PRE_CGM_FEATURES = [
    "pre_cgm_mean_15",
    "pre_cgm_min_15",
    "pre_cgm_max_15",
    "pre_cgm_slope_30",
    "time_since_last_meal_min",
]
ADJUSTED_MACRO_FEATURES = [
    "adj_calories",
    "adj_carbs",
    "adj_protein",
    "adj_fat",
    "adj_fiber",
]
RATIO_FEATURES = [
    "carb_ratio",
    "fiber_carb_ratio",
    "protein_cal_ratio",
    "fat_cal_ratio",
]
MEAL_TYPE_FEATURES = [f"meal_type_{category}" for category in MEAL_TYPE_CATEGORIES]
CYCLIC_FEATURES = ["hour_sin", "hour_cos"]
STATIC_FEATURES = [
    "age",
    "sex_m",
    "bmi",
    "hba1c",
    "fasting_glucose",
    "insulin",
    "homa_ir",
    *[f"diabetes_status_{category}" for category in STATUS_CATEGORIES],
]
MEAL_FEATURES = [
    *ADJUSTED_MACRO_FEATURES,
    *RATIO_FEATURES,
    *MEAL_TYPE_FEATURES,
    *CYCLIC_FEATURES,
]
FEATURE_COLUMNS = [
    *PRE_CGM_FEATURES,
    *MEAL_FEATURES,
    *ACTIVITY_FEATURE_COLUMNS,
    *STATIC_FEATURES,
]
FORBIDDEN_COLUMNS = frozenset(
    {
        "subject",
        "timestamp",
        "image_path",
        "meal_type",
        "dexcom",
        "libre",
        "cgm_source",
        "cgm_mask",
        "activity_mask",
        "baseline_glucose",
        "iauc_0_2h",
        "peak",
        "glucose_2h",
        "time_to_peak",
        "overlap_flag",
        "coverage_flag",
        "target_valid_flag",
    }
)


@dataclass(frozen=True)
class MealDataset:
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    timestamps: pd.Series
    frame: pd.DataFrame


def assert_no_forbidden_features(frame: pd.DataFrame) -> None:
    found = FORBIDDEN_COLUMNS.intersection(frame.columns)
    if found:
        raise ValueError(f"features proibidas: {sorted(found)}")


def pre_cgm_features(meals: pd.DataFrame, cgm: pd.DataFrame) -> pd.DataFrame:
    grids = {
        subject: group.set_index("timestamp").sort_index()
        for subject, group in cgm.groupby("subject")
    }
    offsets_15 = (15, 10, 5)
    offsets_30 = (30, 25, 20, 15, 10, 5)
    rows: list[dict[str, float]] = []

    for row in meals.itertuples(index=False):
        grid = grids.get(row.subject)
        if grid is None:
            rows.append({column: np.nan for column in PRE_CGM_FEATURES[:-1]})
            continue

        start = row.timestamp.floor("5min")
        times_15 = [start - pd.Timedelta(minutes=minute) for minute in offsets_15]
        times_30 = [start - pd.Timedelta(minutes=minute) for minute in offsets_30]

        raw_15 = grid["dexcom"].reindex(times_15).to_numpy(dtype=float)
        mask_15 = grid["cgm_mask"].reindex(times_15).to_numpy() == 1
        values_15 = np.where(mask_15, raw_15, np.nan)
        observed_15 = np.isfinite(values_15)

        raw_30 = grid["dexcom"].reindex(times_30).to_numpy(dtype=float)
        mask_30 = grid["cgm_mask"].reindex(times_30).to_numpy() == 1
        values_30 = np.where(mask_30, raw_30, np.nan)
        observed_30 = np.isfinite(values_30)

        slope = np.nan
        if observed_30.sum() >= 2:
            minutes = -np.asarray(offsets_30, dtype=float)
            slope = float(np.polyfit(minutes[observed_30], values_30[observed_30], 1)[0])

        rows.append(
            {
                "pre_cgm_mean_15": float(values_15[observed_15].mean())
                if observed_15.any()
                else np.nan,
                "pre_cgm_min_15": float(values_15[observed_15].min())
                if observed_15.any()
                else np.nan,
                "pre_cgm_max_15": float(values_15[observed_15].max())
                if observed_15.any()
                else np.nan,
                "pre_cgm_slope_30": slope,
            }
        )

    return pd.DataFrame(rows, index=meals.index)


def time_since_last_meal(
    meals: pd.DataFrame,
    history: pd.DataFrame | None = None,
) -> pd.Series:
    source = meals if history is None else history
    history_by_subject = {
        subject: group["timestamp"].sort_values()
        for subject, group in source.groupby("subject", sort=False)
    }
    result = pd.Series(np.nan, index=meals.index, dtype=float)

    for subject, group in meals.groupby("subject", sort=False):
        ordered = history_by_subject.get(subject)
        if ordered is None:
            continue
        timestamps = pd.DatetimeIndex(group["timestamp"]).to_numpy()
        positions = ordered.searchsorted(group["timestamp"], side="left") - 1
        gaps = np.full(len(group), np.nan, dtype=float)
        valid = positions >= 0
        if valid.any():
            previous = ordered.iloc[positions[valid]].to_numpy()
            gaps[valid] = (timestamps[valid] - previous) / np.timedelta64(1, "m")
        result.loc[group.index] = gaps

    return result


def build_meal_features(
    meals: pd.DataFrame,
    activity_features: pd.DataFrame,
    static: pd.DataFrame,
    cgm: pd.DataFrame,
) -> MealDataset:
    primary = meals["target_valid_flag"].eq(1) & meals["overlap_flag"].eq(0)
    source = meals.loc[primary].reset_index(drop=True)
    if source.empty:
        raise ValueError("nenhuma refeicao elegivel para features")

    X = pd.DataFrame(index=source.index)
    pre = pre_cgm_features(source, cgm)
    for column in PRE_CGM_FEATURES[:-1]:
        X[column] = pre[column].to_numpy()
    X["time_since_last_meal_min"] = time_since_last_meal(
        source,
        history=meals,
    ).to_numpy()

    for column in ADJUSTED_MACRO_FEATURES:
        X[column] = source[column].to_numpy()

    calories = source["adj_calories"].replace(0, np.nan)
    carbs = source["adj_carbs"]
    protein = source["adj_protein"]
    fat = source["adj_fat"]
    fiber = source["adj_fiber"]
    macro_total = (carbs + protein + fat).replace(0, np.nan)
    carbs_safe = carbs.replace(0, np.nan)

    X["carb_ratio"] = carbs / macro_total
    X["fiber_carb_ratio"] = fiber / carbs_safe
    X["protein_cal_ratio"] = 4.0 * protein / calories
    X["fat_cal_ratio"] = 9.0 * fat / calories

    meal_types = pd.Categorical(source["meal_type"], categories=MEAL_TYPE_CATEGORIES)
    meal_type_values = np.asarray(meal_types)
    for category in MEAL_TYPE_CATEGORIES:
        X[f"meal_type_{category}"] = (meal_type_values == category).astype("int8")

    hours = source["timestamp"].dt.hour + source["timestamp"].dt.minute.div(60)
    X["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0).to_numpy()
    X["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0).to_numpy()

    activity_keys = pd.MultiIndex.from_frame(source[["subject", "timestamp"]])
    activity_indexed = activity_features.set_index(["subject", "timestamp"])
    aligned_activity = activity_indexed.reindex(activity_keys)
    for column in ACTIVITY_FEATURE_COLUMNS:
        X[column] = aligned_activity[column].to_numpy()

    static_indexed = static.set_index("subject")
    aligned_static = static_indexed.reindex(source["subject"])
    X["age"] = aligned_static["age"].to_numpy()
    X["sex_m"] = aligned_static["sex"].astype("string").eq("M").astype("int8").to_numpy()
    X["bmi"] = aligned_static["bmi"].to_numpy()
    X["hba1c"] = aligned_static["hba1c"].to_numpy()
    X["fasting_glucose"] = aligned_static["fasting_glucose"].to_numpy()
    X["insulin"] = aligned_static["insulin"].to_numpy()
    X["homa_ir"] = aligned_static["homa_ir"].to_numpy()
    status = pd.Categorical(
        aligned_static["diabetes_status"],
        categories=STATUS_CATEGORIES,
    )
    status_values = np.asarray(status)
    for category in STATUS_CATEGORIES:
        X[f"diabetes_status_{category}"] = (status_values == category).astype("int8")

    X = X.loc[:, FEATURE_COLUMNS]
    assert_no_forbidden_features(X)

    return MealDataset(
        X=X,
        y=source["iauc_0_2h"].astype(float),
        groups=source["subject"].astype(str),
        timestamps=source["timestamp"],
        frame=source,
    )


def load_meal_dataset(processed_dir: str | Path) -> MealDataset:
    root = Path(processed_dir)
    meals = pd.read_parquet(root / "meals.parquet")
    cgm = pd.read_parquet(root / "cgm_5min.parquet")
    static = pd.read_parquet(root / "participants.parquet")
    activity = pd.read_parquet(root / "activity_5min.parquet")
    activity_features = build_activity_features(meals, activity)
    return build_meal_features(meals, activity_features, static, cgm)

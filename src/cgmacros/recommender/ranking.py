from __future__ import annotations

import math
from typing import Any

import pandas as pd

from ..data.meals import MEAL_TYPE_CATEGORIES
from ..features.meal import MealDataset
from ..models.artifacts import MealModelBundle, predict_with_bundle
from .filters import MIN_SUPPORT

MIN_DELTA_PCT = 0.05
MAX_CHANGED_GROUPS = 1
DAYS = 3
PER_DAY = 2
CALORIE_PENALTY_WEIGHT = 0.50
CHANGE_PENALTY_WEIGHT = 0.02
CONFIDENCE_PENALTY_WEIGHT = 0.02
RANK_COLUMNS = [
    "subject",
    "meal_type",
    "candidate_id",
    "change_type",
    "changed_groups",
    "time_shift_min",
    "calorie_ratio",
    "confidence",
    "baseline_prediction",
    "candidate_prediction",
    "delta",
    "delta_pct",
    "penalty",
    "score",
]


def reference_indices(dataset: MealDataset) -> tuple[dict[tuple[str, str], int], dict[str, int]]:
    frame = dataset.frame.reset_index(drop=True)
    work = frame.loc[:, ["subject", "meal_type", "timestamp"]].copy()
    work["subject"] = work["subject"].astype(str)
    work["meal_type"] = work["meal_type"].astype(str)
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work["_index"] = work.index
    ordered = work.sort_values("timestamp")

    by_type = {
        (subject, meal_type): int(index)
        for (subject, meal_type), index in ordered.drop_duplicates(
            ["subject", "meal_type"],
            keep="last",
        ).set_index(["subject", "meal_type"])["_index"].items()
    }
    by_subject = {
        subject: int(index)
        for subject, index in ordered.drop_duplicates("subject", keep="last")
        .set_index("subject")["_index"]
        .items()
    }
    return by_type, by_subject


def candidate_features(
    dataset: MealDataset,
    reference_index: int,
    meal_type: str,
    carbs: float,
    protein: float,
    fat: float,
    fiber: float,
    calories: float,
    time_shift_min: int,
    feature_order: list[str],
) -> pd.DataFrame:
    frame = dataset.X.iloc[[reference_index]].copy()
    timestamp = pd.Timestamp(dataset.frame.iloc[reference_index]["timestamp"])
    timestamp = timestamp + pd.Timedelta(minutes=int(time_shift_min))
    hours = timestamp.hour + timestamp.minute / 60.0

    carbs = float(carbs)
    protein = float(protein)
    fat = float(fat)
    fiber = float(fiber)
    calories = float(calories)
    macro_total = carbs + protein + fat
    calorie_safe = max(calories, 1e-9)

    frame["hour_sin"] = math.sin(2.0 * math.pi * hours / 24.0)
    frame["hour_cos"] = math.cos(2.0 * math.pi * hours / 24.0)
    frame["adj_calories"] = calories
    frame["adj_carbs"] = carbs
    frame["adj_protein"] = protein
    frame["adj_fat"] = fat
    frame["adj_fiber"] = fiber
    frame["carb_ratio"] = carbs / macro_total if macro_total > 0 else 0.0
    frame["fiber_carb_ratio"] = fiber / carbs if carbs > 0 else 0.0
    frame["protein_cal_ratio"] = 4.0 * protein / calorie_safe
    frame["fat_cal_ratio"] = 9.0 * fat / calorie_safe
    for category in MEAL_TYPE_CATEGORIES:
        frame[f"meal_type_{category}"] = int(category == meal_type)
    return frame.loc[:, feature_order]


def rank_candidates(
    dataset: MealDataset,
    typical: pd.DataFrame,
    candidates: pd.DataFrame,
    bundle: MealModelBundle,
    min_delta_pct: float = MIN_DELTA_PCT,
    max_changed_groups: int = MAX_CHANGED_GROUPS,
) -> pd.DataFrame:
    active = candidates.loc[
        candidates["kind"].eq("candidate")
        & candidates["changed_groups"].le(max_changed_groups)
    ].copy()
    if active.empty:
        return pd.DataFrame(columns=RANK_COLUMNS)

    by_type, by_subject = reference_indices(dataset)
    typical_index = typical.set_index(["subject", "meal_type"])
    rows: list[dict[str, Any]] = []

    for (subject, meal_type), group in active.groupby(
        ["subject", "meal_type"],
        sort=False,
    ):
        reference_index = by_type.get((subject, meal_type), by_subject.get(subject))
        if reference_index is None or (subject, meal_type) not in typical_index.index:
            continue
        base = typical_index.loc[(subject, meal_type)]
        base_prediction = float(
            predict_with_bundle(
                bundle,
                candidate_features(
                    dataset,
                    reference_index,
                    str(meal_type),
                    base["carbs_g"],
                    base["protein_g"],
                    base["fat_g"],
                    base["fiber_g"],
                    base["calories"],
                    0,
                    bundle.features,
                ),
            )[0]
        )
        if base_prediction <= 0:
            continue

        confidence = min(float(base["n"]) / MIN_SUPPORT, 1.0)
        for _, candidate in group.iterrows():
            prediction = float(
                predict_with_bundle(
                    bundle,
                    candidate_features(
                        dataset,
                        reference_index,
                        str(meal_type),
                        candidate["carbs_g"],
                        candidate["protein_g"],
                        candidate["fat_g"],
                        candidate["fiber_g"],
                        candidate["calories"],
                        candidate["time_shift_min"],
                        bundle.features,
                    ),
                )[0]
            )
            delta = base_prediction - prediction
            delta_pct = delta / base_prediction
            penalty = (
                CALORIE_PENALTY_WEIGHT
                * abs(float(candidate["calorie_ratio"]) - 1.0)
                + CHANGE_PENALTY_WEIGHT * int(candidate["changed_groups"])
                + CONFIDENCE_PENALTY_WEIGHT * (1.0 - confidence)
            )
            rows.append(
                {
                    "subject": str(subject),
                    "meal_type": str(meal_type),
                    "candidate_id": str(candidate["candidate_id"]),
                    "change_type": str(candidate["change_type"]),
                    "changed_groups": int(candidate["changed_groups"]),
                    "time_shift_min": int(candidate["time_shift_min"]),
                    "calorie_ratio": float(candidate["calorie_ratio"]),
                    "confidence": float(confidence),
                    "baseline_prediction": base_prediction,
                    "candidate_prediction": prediction,
                    "delta": float(delta),
                    "delta_pct": float(delta_pct),
                    "penalty": float(penalty),
                    "score": float(delta_pct - penalty),
                }
            )

    ranked = pd.DataFrame(rows, columns=RANK_COLUMNS)
    if ranked.empty:
        return ranked
    eligible = ranked.loc[
        ranked["delta_pct"].ge(min_delta_pct) & ranked["score"].gt(0)
    ].copy()
    return eligible.sort_values(
        ["subject", "score", "delta_pct"],
        ascending=[True, False, False],
    ).reset_index(drop=True)


def build_three_day_plan(
    ranked: pd.DataFrame,
    days: int = DAYS,
    per_day: int = PER_DAY,
) -> dict[str, dict[str, Any]]:
    plans: dict[str, dict[str, Any]] = {}
    if ranked.empty:
        return plans

    for subject, group in ranked.groupby("subject", sort=True):
        group = group.drop_duplicates("meal_type", keep="first")
        used: set[str] = set()
        day_records: list[dict[str, Any]] = []
        for day_number in range(1, days + 1):
            options = group.loc[~group["meal_type"].isin(used)].sort_values(
                ["score", "delta_pct"],
                ascending=[False, False],
            )
            chosen = options.head(per_day)
            opportunities: list[dict[str, Any]] = []
            for _, row in chosen.iterrows():
                opportunities.append(
                    {
                        "meal_type": str(row["meal_type"]),
                        "candidate_id": str(row["candidate_id"]),
                        "change_type": str(row["change_type"]),
                        "changed_groups": int(row["changed_groups"]),
                        "time_shift_min": int(row["time_shift_min"]),
                        "delta_pct": float(row["delta_pct"]),
                        "score": float(row["score"]),
                    }
                )
                used.add(str(row["meal_type"]))
            day_records.append({"day": day_number, "opportunities": opportunities})
        plans[str(subject)] = {"days": day_records}
    return plans


def recommend_days(
    dataset: MealDataset,
    typical: pd.DataFrame,
    candidates: pd.DataFrame,
    bundle: MealModelBundle,
    **kwargs: Any,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    ranked = rank_candidates(dataset, typical, candidates, bundle, **kwargs)
    return ranked, build_three_day_plan(ranked)

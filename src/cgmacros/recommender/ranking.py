from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..data.meals import MEAL_TYPE_CATEGORIES
from ..features.meal import MealDataset
from ..models.artifacts import MealModelBundle, predict_with_bundle
from .filters import MIN_SUPPORT
from .safety import assess_candidate_safety, history_tbr_pct

MIN_DELTA_PCT = 0.05
MAX_TOTAL_CHANGES = 1
DAYS = 3
PER_DAY = 2
CALORIE_PENALTY_WEIGHT = 0.50
CHANGE_PENALTY_WEIGHT = 0.02
CONFIDENCE_PENALTY_WEIGHT = 0.02
CLOSE_SCORE_MARGIN = 0.02
FALLBACK_CONFIDENCE_FACTOR = 0.75
FIBER_PROTEIN_PRIORITY_BONUS = 0.03
FIBER_PROTEIN_PRIORITY_PENALTY = 0.03
PRE_CGM_COLUMNS = [
    "pre_cgm_mean_15",
    "pre_cgm_min_15",
    "pre_cgm_max_15",
    "pre_cgm_slope_30",
]
RANK_COLUMNS = [
    "subject",
    "meal_type",
    "source",
    "candidate_id",
    "change_type",
    "changed_groups",
    "total_changes",
    "time_shift_min",
    "candidate_timestamp",
    "calorie_ratio",
    "confidence",
    "baseline_prediction",
    "candidate_prediction",
    "delta",
    "delta_pct",
    "penalty",
    "score",
    "safe",
    "safety_flags",
    "safety_notes",
    "pre_cgm_mean_15",
    "tbr_pct",
    "time_window",
    "current_calories",
    "current_carbs_g",
    "current_protein_g",
    "current_fat_g",
    "current_fiber_g",
    "recommended_calories",
    "recommended_carbs_g",
    "recommended_protein_g",
    "recommended_fat_g",
    "recommended_fiber_g",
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


def pre_cgm_at(cgm: pd.DataFrame | None, subject: str, timestamp: Any) -> dict[str, float]:
    empty = {column: float("nan") for column in PRE_CGM_COLUMNS}
    if cgm is None or cgm.empty:
        return empty
    work = cgm.loc[cgm["subject"].astype(str).eq(str(subject))].copy()
    if work.empty:
        return empty
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    grid = work.set_index("timestamp").sort_index()
    start = pd.Timestamp(timestamp).floor("5min")

    offsets_15 = (15, 10, 5)
    offsets_30 = (30, 25, 20, 15, 10, 5)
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
    slope = float("nan")
    if observed_30.sum() >= 2:
        minutes = -np.asarray(offsets_30, dtype=float)
        slope = float(np.polyfit(minutes[observed_30], values_30[observed_30], 1)[0])

    return {
        "pre_cgm_mean_15": float(values_15[observed_15].mean())
        if observed_15.any()
        else float("nan"),
        "pre_cgm_min_15": float(values_15[observed_15].min())
        if observed_15.any()
        else float("nan"),
        "pre_cgm_max_15": float(values_15[observed_15].max())
        if observed_15.any()
        else float("nan"),
        "pre_cgm_slope_30": slope,
    }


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
    cgm: pd.DataFrame | None = None,
    subject: str | None = None,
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

    if cgm is not None and subject is not None:
        for column, value in pre_cgm_at(cgm, subject, timestamp).items():
            frame[column] = value
    if time_shift_min and "time_since_last_meal_min" in frame.columns:
        current_gap = frame.iloc[0]["time_since_last_meal_min"]
        if pd.notna(current_gap):
            frame["time_since_last_meal_min"] = max(
                float(current_gap) + int(time_shift_min),
                0.0,
            )
    return frame.loc[:, feature_order]


def build_time_window(reference_timestamp: Any, time_shift_min: int) -> str:
    center = pd.Timestamp(reference_timestamp) + pd.Timedelta(minutes=int(time_shift_min))
    start = center - pd.Timedelta(minutes=30)
    end = center + pd.Timedelta(minutes=30)
    return f"{start:%H:%M}-{end:%H:%M}"


def safety_priority_adjustment(prefer_fiber_protein: bool, change_type: str) -> float:
    if not prefer_fiber_protein:
        return 0.0
    if "fiber" in change_type or "protein" in change_type:
        return FIBER_PROTEIN_PRIORITY_BONUS
    if "carbs" in change_type:
        return -FIBER_PROTEIN_PRIORITY_PENALTY
    return 0.0


def rank_candidates(
    dataset: MealDataset,
    typical: pd.DataFrame,
    candidates: pd.DataFrame,
    bundle: MealModelBundle,
    cgm: pd.DataFrame | None = None,
    static: pd.DataFrame | None = None,
    min_delta_pct: float = MIN_DELTA_PCT,
    max_total_changes: int = MAX_TOTAL_CHANGES,
) -> pd.DataFrame:
    active = candidates.loc[
        candidates["kind"].eq("candidate")
        & candidates["total_changes"].le(max_total_changes)
    ].copy()
    if active.empty:
        return pd.DataFrame(columns=RANK_COLUMNS)

    by_type, by_subject = reference_indices(dataset)
    typical_index = typical.set_index(["subject", "meal_type"])
    status_by_subject = (
        static.assign(subject=static["subject"].astype(str))
        .set_index("subject")["diabetes_status"]
        .astype(str)
        .to_dict()
        if static is not None
        else {}
    )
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
                    cgm=cgm,
                    subject=str(subject),
                ),
            )[0]
        )
        if base_prediction <= 0:
            continue

        source = str(base.get("source", "subject"))
        confidence_factor = (
            FALLBACK_CONFIDENCE_FACTOR if source != "subject" else 1.0
        )
        confidence = (
            min(float(base["n"]) / MIN_SUPPORT, 1.0) * confidence_factor
        )
        reference_timestamp = pd.Timestamp(dataset.frame.iloc[reference_index]["timestamp"])
        default_pre_cgm = dataset.X.iloc[reference_index]["pre_cgm_mean_15"]
        tbr_pct = history_tbr_pct(cgm, subject, reference_timestamp)
        diabetes_status = status_by_subject.get(str(subject), "unknown")

        for _, candidate in group.iterrows():
            candidate_timestamp = reference_timestamp + pd.Timedelta(
                minutes=int(candidate["time_shift_min"])
            )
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
                        cgm=cgm,
                        subject=str(subject),
                    ),
                )[0]
            )
            delta = base_prediction - prediction
            delta_pct = delta / base_prediction
            penalty = (
                CALORIE_PENALTY_WEIGHT
                * abs(float(candidate["calorie_ratio"]) - 1.0)
                + CHANGE_PENALTY_WEIGHT * int(candidate["total_changes"])
                + CONFIDENCE_PENALTY_WEIGHT * (1.0 - confidence)
            )
            pre_cgm = (
                pre_cgm_at(cgm, subject, candidate_timestamp)["pre_cgm_mean_15"]
                if cgm is not None
                else default_pre_cgm
            )
            candidate_tbr = history_tbr_pct(cgm, subject, candidate_timestamp)
            safety = assess_candidate_safety(
                pre_cgm_mean_15=pre_cgm,
                tbr_pct=candidate_tbr,
                diabetes_status=diabetes_status,
                current_carbs_g=base["carbs_g"],
                candidate_carbs_g=candidate["carbs_g"],
                calorie_ratio=candidate["calorie_ratio"],
            )
            priority = safety_priority_adjustment(
                bool(safety["prefer_fiber_protein"]),
                str(candidate["change_type"]),
            )
            score = float(delta_pct - penalty + priority)
            rows.append(
                {
                    "subject": str(subject),
                    "meal_type": str(meal_type),
                    "source": source,
                    "candidate_id": str(candidate["candidate_id"]),
                    "change_type": str(candidate["change_type"]),
                    "changed_groups": int(candidate["changed_groups"]),
                    "total_changes": int(candidate["total_changes"]),
                    "time_shift_min": int(candidate["time_shift_min"]),
                    "candidate_timestamp": candidate_timestamp,
                    "calorie_ratio": float(candidate["calorie_ratio"]),
                    "confidence": float(confidence),
                    "baseline_prediction": base_prediction,
                    "candidate_prediction": prediction,
                    "delta": float(delta),
                    "delta_pct": float(delta_pct),
                    "penalty": float(penalty),
                    "score": score,
                    "safe": bool(safety["safe"]),
                    "safety_flags": list(safety["flags"]),
                    "safety_notes": list(safety["notes"]),
                    "pre_cgm_mean_15": safety["pre_cgm_mean_15"],
                    "tbr_pct": float(safety["tbr_pct"]),
                    "time_window": build_time_window(
                        reference_timestamp,
                        candidate["time_shift_min"],
                    ),
                    "current_calories": float(base["calories"]),
                    "current_carbs_g": float(base["carbs_g"]),
                    "current_protein_g": float(base["protein_g"]),
                    "current_fat_g": float(base["fat_g"]),
                    "current_fiber_g": float(base["fiber_g"]),
                    "recommended_calories": float(candidate["calories"]),
                    "recommended_carbs_g": float(candidate["carbs_g"]),
                    "recommended_protein_g": float(candidate["protein_g"]),
                    "recommended_fat_g": float(candidate["fat_g"]),
                    "recommended_fiber_g": float(candidate["fiber_g"]),
                }
            )

    ranked = pd.DataFrame(rows, columns=RANK_COLUMNS)
    if ranked.empty:
        return ranked
    eligible = ranked.loc[
        ranked["delta_pct"].ge(min_delta_pct)
        & ranked["score"].gt(0)
        & ranked["safe"]
    ].copy()
    return eligible.sort_values(
        ["subject", "score", "delta_pct"],
        ascending=[True, False, False],
    ).reset_index(drop=True)


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def build_three_day_plan(
    ranked: pd.DataFrame,
    days: int = DAYS,
    per_day: int = PER_DAY,
) -> dict[str, dict[str, Any]]:
    plans: dict[str, dict[str, Any]] = {}
    if ranked.empty:
        return plans

    for subject, group in ranked.groupby("subject", sort=True):
        pool = group.copy()
        used_ids: set[str] = set()
        used_types: set[str] = set()
        day_records: list[dict[str, Any]] = []
        for day_number in range(1, days + 1):
            options = pool.loc[~pool["candidate_id"].isin(used_ids)].copy()
            if len(options) < per_day:
                fillers = pool.loc[pool["candidate_id"].isin(used_ids)].sort_values(
                    ["score", "delta_pct"],
                    ascending=[False, False],
                )
                options = pd.concat([options, fillers])
            options["adjusted_score"] = options["score"] - np.where(
                options["meal_type"].isin(used_types),
                CLOSE_SCORE_MARGIN,
                0.0,
            )
            options = options.sort_values(
                ["adjusted_score", "score", "delta_pct"],
                ascending=[False, False, False],
            )
            chosen: list[pd.Series] = []
            chosen_types: set[str] = set()
            for _, row in options.iterrows():
                meal_type = str(row["meal_type"])
                if meal_type in chosen_types:
                    continue
                chosen.append(row)
                chosen_types.add(meal_type)
                if len(chosen) >= per_day:
                    break
            if not chosen:
                break

            opportunities: list[dict[str, Any]] = []
            for row in chosen:
                opportunities.append(
                    {
                        "meal_type": str(row["meal_type"]),
                        "candidate_id": str(row["candidate_id"]),
                        "change_type": str(row["change_type"]),
                        "changed_groups": int(row["changed_groups"]),
                        "total_changes": int(row["total_changes"]),
                        "time_window": str(row["time_window"]),
                        "time_shift_min": int(row["time_shift_min"]),
                        "delta_pct": float(row["delta_pct"]),
                        "score": float(row["score"]),
                        "current": {
                            "calories": float(row["current_calories"]),
                            "carbs_g": float(row["current_carbs_g"]),
                            "protein_g": float(row["current_protein_g"]),
                            "fat_g": float(row["current_fat_g"]),
                            "fiber_g": float(row["current_fiber_g"]),
                        },
                        "recommended": {
                            "calories": float(row["recommended_calories"]),
                            "carbs_g": float(row["recommended_carbs_g"]),
                            "protein_g": float(row["recommended_protein_g"]),
                            "fat_g": float(row["recommended_fat_g"]),
                            "fiber_g": float(row["recommended_fiber_g"]),
                        },
                        "baseline_prediction": float(row["baseline_prediction"]),
                        "candidate_prediction": float(row["candidate_prediction"]),
                        "confidence": float(row["confidence"]),
                        "safety": {
                            "flags": [
                                str(item) for item in _as_list(row["safety_flags"])
                            ],
                            "notes": [
                                str(item) for item in _as_list(row["safety_notes"])
                            ],
                        },
                    }
                )
                used_ids.add(str(row["candidate_id"]))
                used_types.add(str(row["meal_type"]))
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

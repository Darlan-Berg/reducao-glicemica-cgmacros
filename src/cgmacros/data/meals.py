from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

MEAL_COLUMNS = [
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
    "adj_calories",
    "adj_carbs",
    "adj_protein",
    "adj_fat",
    "adj_fiber",
    "fiber_missing_flag",
    "macro_outlier_flag",
]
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


def normalize_meal_type(value: str) -> str:
    normalized = str(value).replace("_", " ").replace("-", " ").strip().lower()
    normalized = re.sub(r"\s+", " ", normalized)
    if normalized not in MEAL_TYPE_MAP:
        raise ValueError(f"meal_type desconhecido: {value}")
    return MEAL_TYPE_MAP[normalized]


def adjust_macros(meals: pd.DataFrame) -> pd.DataFrame:
    result = meals.copy()
    amount = pd.to_numeric(result["amount_consumed"], errors="coerce")
    result["amount_consumed_missing_flag"] = amount.isna().astype("int8")
    factor = amount.fillna(100.0) / 100.0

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
    result = meals.loc[:, MEAL_COLUMNS].copy()
    result["meal_type"] = pd.Categorical(result["meal_type"], categories=MEAL_TYPE_CATEGORIES)
    return result.reset_index(drop=True)


def build_meals(participants: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = [extract_meals(frame) for frame in participants.values()]
    if not frames:
        raise ValueError("nenhum participante fornecido")

    result = pd.concat(frames, ignore_index=True)
    return (
        result.assign(_subject_num=result["subject"].astype(int))
        .sort_values(["_subject_num", "timestamp"], ignore_index=True)
        .drop(columns="_subject_num")
        .reset_index(drop=True)
    )


def load_meals(data_root: str | Path) -> pd.DataFrame:
    from .load import load_participants

    return build_meals(load_participants(data_root))

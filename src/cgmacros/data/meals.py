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
]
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

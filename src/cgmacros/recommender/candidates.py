from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from .typical import estimate_calories

CARB_REDUCTIONS = (0.0, 0.10, 0.20, 0.30)
FIBER_ADDITIONS = (0.0, 5.0, 10.0)
PROTEIN_ADDITIONS = (0.0, 5.0, 10.0)
FAT_ADJUSTMENTS = (-5.0, 0.0, 5.0)
TIME_SHIFTS = (-60, -30, 0)
MAX_CHANGED_GROUPS = 2
MIN_CARBS_G = 20.0
MIN_CALORIE_RATIO = 0.70
OUTPUT_COLUMNS = [
    "candidate_id",
    "subject",
    "diabetes_status",
    "meal_type",
    "source",
    "kind",
    "change_type",
    "carb_reduction_pct",
    "fiber_add_g",
    "protein_add_g",
    "fat_adjust_g",
    "time_shift_min",
    "changed_groups",
    "total_changes",
    "tolerance",
    "calories",
    "original_calories",
    "calorie_ratio",
    "carbs_g",
    "protein_g",
    "fat_g",
    "fiber_g",
]
REQUIRED_COLUMNS = {
    "subject",
    "diabetes_status",
    "meal_type",
    "source",
    "calories",
    "carbs_g",
    "protein_g",
    "fat_g",
    "fiber_g",
    "carbs_p05",
    "carbs_p95",
    "protein_p05",
    "protein_p95",
    "fat_p05",
    "fat_p95",
    "fiber_p05",
    "fiber_p95",
}


def _within_bounds(row: pd.Series, macro: str, value: float) -> bool:
    lower = float(row[f"{macro}_p05"])
    upper = float(row[f"{macro}_p95"])
    if not np.isfinite(lower) or not np.isfinite(upper):
        return True
    return lower <= value <= upper


def _change_type(
    reduction: float,
    fiber_add: float,
    protein_add: float,
    fat_adjust: float,
    time_shift: int,
) -> str:
    parts: list[str] = []
    if reduction:
        parts.append(f"carbs-{int(round(reduction * 100))}pct")
    if fiber_add:
        parts.append(f"fiber+{int(fiber_add)}g")
    if protein_add:
        parts.append(f"protein+{int(protein_add)}g")
    if fat_adjust:
        parts.append(f"fat{fat_adjust:+g}g")
    if time_shift:
        parts.append(f"time{time_shift:+d}min")
    return "|".join(parts) if parts else "no_change"


def _candidate(
    row: pd.Series,
    index: int,
    reduction: float,
    fiber_add: float,
    protein_add: float,
    fat_adjust: float,
    time_shift: int,
    original_calories: float,
    tolerance: float,
) -> dict[str, Any]:
    carbs = float(row["carbs_g"]) * (1.0 - reduction)
    protein = float(row["protein_g"]) + protein_add
    fat = float(row["fat_g"]) + fat_adjust
    fiber = float(row["fiber_g"]) + fiber_add
    calories = estimate_calories(carbs, protein, fat)
    changed_groups = (
        int(reduction > 0)
        + int(fiber_add > 0)
        + int(protein_add > 0)
        + int(fat_adjust != 0)
    )
    return {
        "candidate_id": f"{row['subject']}_{row['meal_type']}_{index:03d}",
        "subject": str(row["subject"]),
        "diabetes_status": str(row["diabetes_status"]),
        "meal_type": str(row["meal_type"]),
        "source": str(row["source"]),
        "kind": "candidate",
        "change_type": _change_type(
            reduction,
            fiber_add,
            protein_add,
            fat_adjust,
            time_shift,
        ),
        "carb_reduction_pct": float(reduction),
        "fiber_add_g": float(fiber_add),
        "protein_add_g": float(protein_add),
        "fat_adjust_g": float(fat_adjust),
        "time_shift_min": int(time_shift),
        "changed_groups": int(changed_groups),
        "total_changes": int(changed_groups + int(time_shift != 0)),
        "tolerance": float(tolerance),
        "calories": float(calories),
        "original_calories": float(original_calories),
        "calorie_ratio": float(calories / original_calories),
        "carbs_g": float(carbs),
        "protein_g": float(protein),
        "fat_g": float(fat),
        "fiber_g": float(fiber),
    }


def _no_change(row: pd.Series, original_calories: float) -> dict[str, Any]:
    return {
        "candidate_id": f"{row['subject']}_{row['meal_type']}_000",
        "subject": str(row["subject"]),
        "diabetes_status": str(row["diabetes_status"]),
        "meal_type": str(row["meal_type"]),
        "source": str(row["source"]),
        "kind": "sem_mudanca",
        "change_type": "no_change",
        "carb_reduction_pct": 0.0,
        "fiber_add_g": 0.0,
        "protein_add_g": 0.0,
        "fat_adjust_g": 0.0,
        "time_shift_min": 0,
        "changed_groups": 0,
        "total_changes": 0,
        "tolerance": 0.0,
        "calories": float(original_calories),
        "original_calories": float(original_calories),
        "calorie_ratio": 1.0,
        "carbs_g": float(row["carbs_g"]),
        "protein_g": float(row["protein_g"]),
        "fat_g": float(row["fat_g"]),
        "fiber_g": float(row["fiber_g"]),
    }


def generate_candidates(
    row: pd.Series,
    tolerance: float = 0.10,
    relaxed_tolerance: float = 0.15,
    max_changed_groups: int = MAX_CHANGED_GROUPS,
) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS.difference(row.index))
    if missing:
        raise ValueError(f"colunas ausentes na refeicao tipica: {missing}")

    original_calories = float(row["calories"])
    if original_calories <= 0:
        return pd.DataFrame([_no_change(row, original_calories)], columns=OUTPUT_COLUMNS)

    strict: list[dict[str, Any]] = []
    relaxed: list[dict[str, Any]] = []
    combinations = itertools.product(
        CARB_REDUCTIONS,
        FIBER_ADDITIONS,
        PROTEIN_ADDITIONS,
        FAT_ADJUSTMENTS,
        TIME_SHIFTS,
    )

    for reduction, fiber_add, protein_add, fat_adjust, time_shift in combinations:
        changed_groups = (
            int(reduction > 0)
            + int(fiber_add > 0)
            + int(protein_add > 0)
            + int(fat_adjust != 0)
        )
        if changed_groups > max_changed_groups:
            continue

        carbs = float(row["carbs_g"]) * (1.0 - reduction)
        protein = float(row["protein_g"]) + protein_add
        fat = float(row["fat_g"]) + fat_adjust
        fiber = float(row["fiber_g"]) + fiber_add
        values = {
            "carbs": carbs,
            "protein": protein,
            "fat": fat,
            "fiber": fiber,
        }
        if any(value < 0 for value in values.values()):
            continue
        if values["carbs"] < MIN_CARBS_G:
            continue

        calories = estimate_calories(carbs, protein, fat)
        calorie_ratio = calories / original_calories
        if calorie_ratio < MIN_CALORIE_RATIO:
            continue
        if not all(_within_bounds(row, macro, value) for macro, value in values.items()):
            continue

        deviation = abs(calorie_ratio - 1.0)
        if deviation <= tolerance:
            bucket = strict
            accepted_tolerance = tolerance
        elif deviation <= relaxed_tolerance:
            bucket = relaxed
            accepted_tolerance = relaxed_tolerance
        else:
            continue
        bucket.append(
            _candidate(
                row,
                len(strict) + len(relaxed),
                reduction,
                fiber_add,
                protein_add,
                fat_adjust,
                time_shift,
                original_calories,
                accepted_tolerance,
            )
        )

    selected = strict or relaxed
    if not selected:
        selected = [_no_change(row, original_calories)]
    return pd.DataFrame(selected, columns=OUTPUT_COLUMNS)


def generate_candidates_table(typical: pd.DataFrame) -> pd.DataFrame:
    if typical.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    frames = [generate_candidates(row) for _, row in typical.iterrows()]
    return pd.concat(frames, ignore_index=True)

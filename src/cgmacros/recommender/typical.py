from __future__ import annotations

import pandas as pd

from ..data.meals import MEAL_TYPE_CATEGORIES

MACRO_COLUMNS = [
    "adj_calories",
    "adj_carbs",
    "adj_protein",
    "adj_fat",
    "adj_fiber",
]
OUTPUT_COLUMNS = [
    "subject",
    "diabetes_status",
    "meal_type",
    "source",
    "n",
    "window_end",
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
]


def estimate_calories(carbs: float, protein: float, fat: float) -> float:
    return float(4.0 * (carbs + protein) + 9.0 * fat)


def _summarize(group: pd.DataFrame) -> dict[str, object]:
    return {
        "n": len(group),
        "median": group[MACRO_COLUMNS].median(),
        "p05": group[MACRO_COLUMNS].quantile(0.05),
        "p95": group[MACRO_COLUMNS].quantile(0.95),
    }


def _summary_has_macros(summary: dict[str, object]) -> bool:
    medians = summary["median"]
    return estimate_calories(
        float(medians["adj_carbs"]),
        float(medians["adj_protein"]),
        float(medians["adj_fat"]),
    ) > 0


def typical_meals(
    frame: pd.DataFrame,
    static: pd.DataFrame,
    window_days: int = 6,
    min_meals: int = 3,
) -> pd.DataFrame:
    required = {"subject", "timestamp", "meal_type", *MACRO_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"colunas ausentes em meals: {sorted(missing)}")

    meals = frame.loc[frame["meal_type"].isin(MEAL_TYPE_CATEGORIES)].copy()
    if meals.empty:
        raise ValueError("nenhuma refeicao com tipo valido")
    meals["subject"] = meals["subject"].astype(str)
    meals["timestamp"] = pd.to_datetime(meals["timestamp"])
    meals["meal_type"] = meals["meal_type"].astype(str)

    cutoffs = meals.groupby("subject")["timestamp"].transform("max") - pd.Timedelta(
        days=window_days
    )
    recent = meals.loc[meals["timestamp"] >= cutoffs]
    global_end = meals["timestamp"].max()
    subject_end = meals.groupby("subject")["timestamp"].max().to_dict()

    subject_summaries = {
        (subject, meal_type): _summarize(group)
        for (subject, meal_type), group in recent.groupby(
            ["subject", "meal_type"], sort=False
        )
    }

    status_by_subject = (
        static.loc[:, ["subject", "diabetes_status"]]
        .assign(subject=lambda value: value["subject"].astype(str))
        .drop_duplicates("subject")
        .set_index("subject")["diabetes_status"]
        .to_dict()
    )
    population = meals.assign(
        diabetes_status=lambda value: value["subject"].map(status_by_subject)
    )
    population_summaries = {
        (status, meal_type): _summarize(group)
        for (status, meal_type), group in population.groupby(
            ["diabetes_status", "meal_type"], sort=False
        )
        if isinstance(status, str)
    }
    global_summaries = {
        meal_type: _summarize(group)
        for meal_type, group in meals.groupby("meal_type", sort=False)
    }

    rows: list[dict[str, object]] = []
    for subject in sorted(meals["subject"].unique()):
        status = status_by_subject.get(subject, "unknown")
        for meal_type in MEAL_TYPE_CATEGORIES:
            subject_summary = subject_summaries.get((subject, meal_type))
            if (
                subject_summary is not None
                and int(subject_summary["n"]) >= min_meals
                and _summary_has_macros(subject_summary)
            ):
                summary = subject_summary
                source = "subject"
                window_end = subject_end[subject]
            else:
                summary = population_summaries.get((status, meal_type))
                source = "population_status"
                window_end = global_end
                if summary is not None and not _summary_has_macros(summary):
                    summary = None
                if summary is None:
                    summary = global_summaries.get(meal_type)
                    source = "population"
                if summary is None or not _summary_has_macros(summary):
                    continue

            medians = summary["median"]
            lower = summary["p05"]
            upper = summary["p95"]
            row: dict[str, object] = {
                "subject": subject,
                "diabetes_status": status,
                "meal_type": meal_type,
                "source": source,
                "n": int(summary["n"]),
                "window_end": window_end,
                "calories": estimate_calories(
                    float(medians["adj_carbs"]),
                    float(medians["adj_protein"]),
                    float(medians["adj_fat"]),
                ),
                "carbs_g": float(medians["adj_carbs"]),
                "protein_g": float(medians["adj_protein"]),
                "fat_g": float(medians["adj_fat"]),
                "fiber_g": float(medians["adj_fiber"]),
            }
            for macro in ("carbs", "protein", "fat", "fiber"):
                row[f"{macro}_p05"] = float(lower[f"adj_{macro}"])
                row[f"{macro}_p95"] = float(upper[f"adj_{macro}"])
            rows.append(row)

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)

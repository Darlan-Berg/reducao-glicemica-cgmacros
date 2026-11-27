from __future__ import annotations

import pandas as pd

MIN_SUPPORT = 3
MIN_FALLBACK_SUPPORT = 1
MIN_CARBS_G = 20.0
MIN_CALORIE_RATIO = 0.70
MACRO_COLUMNS = ["carbs_g", "protein_g", "fat_g", "fiber_g"]


def supported_typical(typical: pd.DataFrame, min_support: int = MIN_SUPPORT) -> pd.DataFrame:
    required = {"subject", "meal_type", "n"}
    missing = required.difference(typical.columns)
    if missing:
        raise ValueError(f"colunas ausentes em typical: {sorted(missing)}")
    if "source" not in typical.columns:
        return typical.loc[typical["n"].ge(min_support)].copy()
    subject_rows = typical["source"].eq("subject") & typical["n"].ge(min_support)
    fallback_rows = ~typical["source"].eq("subject") & typical["n"].ge(
        MIN_FALLBACK_SUPPORT
    )
    return typical.loc[subject_rows | fallback_rows].copy()


def filter_extreme_candidates(
    candidates: pd.DataFrame,
    min_carbs_g: float = MIN_CARBS_G,
    min_calorie_ratio: float = MIN_CALORIE_RATIO,
) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()
    required = {"kind", "calorie_ratio", *MACRO_COLUMNS}
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"colunas ausentes em candidates: {sorted(missing)}")

    active = candidates["kind"].eq("candidate")
    valid = active.copy()
    valid &= candidates["carbs_g"].ge(min_carbs_g)
    valid &= candidates.loc[:, MACRO_COLUMNS].ge(0).all(axis=1)
    valid &= candidates["calorie_ratio"].ge(min_calorie_ratio)
    return candidates.loc[~active | valid].copy()


def filter_candidates(
    typical: pd.DataFrame,
    candidates: pd.DataFrame,
    min_support: int = MIN_SUPPORT,
) -> pd.DataFrame:
    supported = supported_typical(typical, min_support)
    keys = set(zip(supported["subject"], supported["meal_type"]))
    if candidates.empty:
        return candidates.copy()
    keep = [
        (subject, meal_type) in keys
        for subject, meal_type in zip(candidates["subject"], candidates["meal_type"])
    ]
    return filter_extreme_candidates(candidates.loc[keep].copy())

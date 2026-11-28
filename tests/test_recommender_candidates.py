import pandas as pd

from cgmacros.recommender.candidates import generate_candidates
from cgmacros.recommender.typical import estimate_calories


def typical_row() -> pd.Series:
    return pd.Series(
        {
            "subject": "1",
            "diabetes_status": "t2d",
            "meal_type": "lunch",
            "source": "subject",
            "calories": estimate_calories(80.0, 30.0, 20.0),
            "carbs_g": 80.0,
            "protein_g": 30.0,
            "fat_g": 20.0,
            "fiber_g": 5.0,
            "carbs_p05": 50.0,
            "carbs_p95": 100.0,
            "protein_p05": 20.0,
            "protein_p95": 50.0,
            "fat_p05": 10.0,
            "fat_p95": 30.0,
            "fiber_p05": 0.0,
            "fiber_p95": 20.0,
        }
    )


def test_generate_candidates_respects_constraints():
    row = typical_row()

    candidates = generate_candidates(row)

    assert not candidates.empty
    assert (candidates["changed_groups"] <= 2).all()
    assert (candidates["total_changes"] >= candidates["changed_groups"]).all()
    time_only = candidates.loc[candidates["change_type"].eq("time-30min")]
    assert not time_only.empty
    assert time_only.iloc[0]["changed_groups"] == 0
    assert time_only.iloc[0]["total_changes"] == 1
    assert (candidates["carbs_g"] >= 20.0).all()
    assert (candidates["calorie_ratio"] >= 0.90).all()
    assert (candidates["calorie_ratio"] - 1.0).abs().max() <= 0.10
    assert candidates["carbs_g"].between(50.0, 100.0).all()
    assert candidates["protein_g"].between(20.0, 50.0).all()
    assert candidates["fat_g"].between(10.0, 30.0).all()
    assert candidates["fiber_g"].between(0.0, 20.0).all()
    assert not (
        (candidates["carb_reduction_pct"] > 0)
        & (candidates["fiber_add_g"] > 0)
        & (candidates["protein_add_g"] > 0)
    ).any()
    assert (
        candidates.loc[candidates["change_type"].eq("no_change"), "calories"]
        == row["calories"]
    ).any()


def test_generate_candidates_returns_no_change_when_all_are_extreme():
    row = typical_row()
    row["calories"] = estimate_calories(10.0, 10.0, 5.0)
    row["carbs_g"] = 10.0
    row["protein_g"] = 10.0
    row["fat_g"] = 5.0
    row["fiber_g"] = 0.0
    row["carbs_p05"] = 0.0
    row["carbs_p95"] = 20.0
    row["protein_p05"] = 0.0
    row["protein_p95"] = 20.0
    row["fat_p05"] = 0.0
    row["fat_p95"] = 20.0
    row["fiber_p05"] = 0.0
    row["fiber_p95"] = 20.0

    candidates = generate_candidates(row)

    assert len(candidates) == 1
    assert candidates.iloc[0]["kind"] == "sem_mudanca"
    assert candidates.iloc[0]["change_type"] == "no_change"


def test_generate_candidates_respects_custom_tolerance():
    candidates = generate_candidates(typical_row(), tolerance=0.05)

    assert not candidates.empty
    assert (candidates["tolerance"].eq(0.05)).all()
    assert (candidates["calorie_ratio"] - 1.0).abs().max() <= 0.05

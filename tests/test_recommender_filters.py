import pandas as pd

from cgmacros.recommender.filters import (
    filter_candidates,
    filter_extreme_candidates,
    supported_typical,
)


def typical_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject": ["1", "2", "3"],
            "meal_type": ["lunch", "dinner", "snack"],
            "source": ["subject", "subject", "population_status"],
            "n": [2, 4, 1],
        }
    )


def candidate_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject": ["1", "1", "2", "2", "2", "2", "3"],
            "meal_type": [
                "lunch",
                "dinner",
                "dinner",
                "dinner",
                "dinner",
                "dinner",
                "snack",
            ],
            "kind": [
                "candidate",
                "candidate",
                "candidate",
                "candidate",
                "candidate",
                "sem_mudanca",
                "candidate",
            ],
            "carbs_g": [80.0, 10.0, 60.0, -1.0, 60.0, 10.0, 30.0],
            "protein_g": [30.0, 30.0, 25.0, 25.0, 25.0, 10.0, 15.0],
            "fat_g": [20.0, 20.0, 15.0, 15.0, 15.0, 5.0, 8.0],
            "fiber_g": [5.0, 5.0, 4.0, 4.0, 4.0, 0.0, 2.0],
            "calorie_ratio": [1.0, 0.9, 0.95, 0.95, 0.6, 0.5, 1.0],
        }
    )


def test_supported_typical_filters_low_support():
    result = supported_typical(typical_frame())

    assert result["subject"].tolist() == ["2", "3"]


def test_filter_extreme_candidates_keeps_only_valid_active_rows():
    result = filter_extreme_candidates(candidate_frame())

    assert result["kind"].tolist() == ["candidate", "candidate", "sem_mudanca", "candidate"]
    assert result["carbs_g"].tolist() == [80.0, 60.0, 10.0, 30.0]


def test_filter_candidates_uses_supported_typical():
    result = filter_candidates(typical_frame(), candidate_frame())

    assert set(zip(result["subject"], result["meal_type"])) == {
        ("2", "dinner"),
        ("3", "snack"),
    }
    assert result["kind"].tolist() == ["candidate", "sem_mudanca", "candidate"]

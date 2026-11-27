import pandas as pd

from cgmacros.recommender.typical import estimate_calories, typical_meals


def test_typical_meals_uses_recent_subject_median():
    frame = pd.DataFrame(
        {
            "subject": ["1"] * 5,
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01 08:00",
                    "2026-01-10 08:00",
                    "2026-01-11 08:00",
                    "2026-01-12 08:00",
                    "2026-01-13 08:00",
                ]
            ),
            "meal_type": ["breakfast"] * 5,
            "adj_carbs": [1000.0, 40.0, 50.0, 60.0, 70.0],
            "adj_protein": [1000.0, 20.0, 20.0, 20.0, 20.0],
            "adj_fat": [1000.0, 10.0, 10.0, 10.0, 10.0],
            "adj_fiber": [1000.0, 5.0, 5.0, 5.0, 5.0],
            "adj_calories": [4000.0, 360.0, 400.0, 440.0, 480.0],
        }
    )
    static = pd.DataFrame(
        {"subject": ["1"], "diabetes_status": ["t2d"]}
    )

    result = typical_meals(frame, static, window_days=6, min_meals=3)
    breakfast = result.loc[result["meal_type"].eq("breakfast")].iloc[0]

    assert breakfast["source"] == "subject"
    assert breakfast["n"] == 4
    assert breakfast["carbs_g"] == 55.0
    assert breakfast["calories"] == estimate_calories(55.0, 20.0, 10.0)
    assert breakfast["carbs_p05"] <= breakfast["carbs_g"] <= breakfast["carbs_p95"]


def test_typical_meals_falls_back_to_population_status():
    frame = pd.DataFrame(
        {
            "subject": ["2", "2"],
            "timestamp": pd.to_datetime(["2026-01-10 08:00", "2026-01-10 12:00"]),
            "meal_type": ["breakfast", "lunch"],
            "adj_carbs": [80.0, 90.0],
            "adj_protein": [25.0, 30.0],
            "adj_fat": [15.0, 20.0],
            "adj_fiber": [6.0, 8.0],
            "adj_calories": [555.0, 650.0],
        }
    )
    static = pd.DataFrame(
        {"subject": ["2"], "diabetes_status": ["healthy"]}
    )

    result = typical_meals(frame, static, window_days=6, min_meals=3)
    lunch = result.loc[result["meal_type"].eq("lunch")].iloc[0]

    assert lunch["source"] == "population_status"
    assert lunch["n"] == 1
    assert lunch["carbs_g"] == 90.0

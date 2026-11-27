import pandas as pd

from cgmacros.recommender.ranking import RANK_COLUMNS, build_three_day_plan


def ranked_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "subject": "1",
                "meal_type": "breakfast",
                "candidate_id": "c1",
                "change_type": "reduce_carbs",
                "changed_groups": 1,
                "time_shift_min": 0,
                "delta_pct": 0.20,
                "score": 0.19,
            },
            {
                "subject": "1",
                "meal_type": "lunch",
                "candidate_id": "c2",
                "change_type": "add_fiber",
                "changed_groups": 1,
                "time_shift_min": -30,
                "delta_pct": 0.15,
                "score": 0.14,
            },
            {
                "subject": "1",
                "meal_type": "dinner",
                "candidate_id": "c3",
                "change_type": "shift_time",
                "changed_groups": 1,
                "time_shift_min": -60,
                "delta_pct": 0.10,
                "score": 0.09,
            },
            {
                "subject": "2",
                "meal_type": "snack",
                "candidate_id": "c4",
                "change_type": "reduce_carbs",
                "changed_groups": 1,
                "time_shift_min": 0,
                "delta_pct": 0.12,
                "score": 0.11,
            },
        ],
        columns=RANK_COLUMNS,
    )


def test_build_three_day_plan_limits_two_per_day_and_avoids_repeats():
    plan = build_three_day_plan(ranked_frame())

    assert set(plan) == {"1", "2"}
    assert [len(day["opportunities"]) for day in plan["1"]["days"]] == [2, 1, 0]
    assert [item["candidate_id"] for item in plan["1"]["days"][0]["opportunities"]] == [
        "c1",
        "c2",
    ]
    meal_types = [
        item["meal_type"]
        for day in plan["1"]["days"]
        for item in day["opportunities"]
    ]
    assert len(meal_types) == len(set(meal_types))
    assert all(
        len(day["opportunities"]) <= 2
        for subject in plan.values()
        for day in subject["days"]
    )

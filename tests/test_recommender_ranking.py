import pandas as pd

from cgmacros.recommender.ranking import (
    FIBER_PROTEIN_PRIORITY_BONUS,
    FIBER_PROTEIN_PRIORITY_PENALTY,
    RANK_COLUMNS,
    build_three_day_plan,
    safety_priority_adjustment,
)


def ranked_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "subject": "1",
                "meal_type": "breakfast",
                "candidate_id": "c1",
                "change_type": "reduce_carbs",
                "changed_groups": 1,
                "total_changes": 1,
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
                "total_changes": 1,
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
                "total_changes": 1,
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
                "total_changes": 1,
                "time_shift_min": 0,
                "delta_pct": 0.12,
                "score": 0.11,
            },
        ],
        columns=RANK_COLUMNS,
    )


def test_safety_priority_favors_fiber_and_protein_over_carbs():
    assert safety_priority_adjustment(True, "fiber+5g") == FIBER_PROTEIN_PRIORITY_BONUS
    assert safety_priority_adjustment(True, "protein+5g") == FIBER_PROTEIN_PRIORITY_BONUS
    assert safety_priority_adjustment(True, "carbs-20pct") == -FIBER_PROTEIN_PRIORITY_PENALTY
    assert safety_priority_adjustment(True, "time-30min") == 0.0
    assert safety_priority_adjustment(False, "carbs-20pct") == 0.0


def test_build_three_day_plan_fills_days_and_limits_two_per_day():
    plan = build_three_day_plan(ranked_frame())

    assert set(plan) == {"1", "2"}
    assert [len(day["opportunities"]) for day in plan["1"]["days"]] == [2, 2, 2]
    assert [len(day["opportunities"]) for day in plan["2"]["days"]] == [1, 1, 1]
    assert [item["candidate_id"] for item in plan["1"]["days"][0]["opportunities"]] == [
        "c1",
        "c2",
    ]
    for subject in plan.values():
        for day in subject["days"]:
            types = [item["meal_type"] for item in day["opportunities"]]
            assert 1 <= len(types) <= 2
            assert len(types) == len(set(types))
    repeated = [
        item["candidate_id"]
        for day in plan["2"]["days"]
        for item in day["opportunities"]
    ]
    assert len(set(repeated)) == 1

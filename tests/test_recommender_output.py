from types import SimpleNamespace

import pytest

from cgmacros.models.json_utils import from_json_text
from cgmacros.recommender.output import (
    build_subject_payload,
    describe_changes,
    validate_subject_payload,
    write_subject_payload,
)


def metrics() -> dict:
    return {"summary": {"mae": 2012.3634871669858, "n": 1211}}


def opportunity(
    meal_type: str,
    time_window: str,
    carbs_g: float,
    recommended_carbs_g: float,
) -> dict:
    return {
        "meal_type": meal_type,
        "time_window": time_window,
        "current": {
            "calories": 700.0,
            "carbs_g": carbs_g,
            "protein_g": 30.0,
            "fat_g": 25.0,
            "fiber_g": 4.0,
        },
        "recommended": {
            "calories": 690.0,
            "carbs_g": recommended_carbs_g,
            "protein_g": 38.0,
            "fat_g": 25.0,
            "fiber_g": 10.0,
        },
        "baseline_prediction": 2200.0,
        "candidate_prediction": 1900.0,
        "time_shift_min": -30,
        "confidence": 1.0,
        "safety": {
            "flags": ["t2d_monitoring"],
            "notes": ["não alterar medicação"],
        },
    }


def days() -> list[dict]:
    return [
        {
            "day": 1,
            "opportunities": [
                opportunity("dinner", "18:30-19:30", 80.0, 60.0),
            ],
        },
        {
            "day": 2,
            "opportunities": [
                opportunity("lunch", "12:00-13:00", 70.0, 60.0),
                opportunity("snack", "15:00-16:00", 30.0, 35.0),
            ],
        },
        {
            "day": 3,
            "opportunities": [
                opportunity("breakfast", "07:00-08:00", 60.0, 50.0),
            ],
        },
    ]


def payload() -> dict:
    return build_subject_payload(
        "12",
        days(),
        SimpleNamespace(features=["a", "b", "c"]),
        metrics(),
        generated_at="2026-11-27T12:00:00Z",
    )


def test_build_subject_payload_matches_schema():
    result = payload()

    assert result["model"] == {"iauc_mae": 2012.4, "n_eval": 1211, "n_features": 3}
    assert result["days"][0]["opportunities"][0]["changes"] == [
        "reduzir carboidratos em ~25%",
        "aumentar fibra em ~6 g",
        "aumentar proteína em ~8 g",
        "antecipar horário em 30 min",
    ]
    assert [len(day["opportunities"]) for day in result["days"]] == [1, 2, 1]
    validate_subject_payload(result)


def test_describe_changes_handles_zero_current_carbs():
    result = describe_changes(
        {"carbs_g": 0.0, "fiber_g": 0.0, "protein_g": 0.0},
        {"carbs_g": 10.0, "fiber_g": 0.0, "protein_g": 0.0},
        0,
    )

    assert result == ["aumentar carboidratos para ~10 g"]


def test_write_subject_payload_is_strict_and_round_trips(tmp_path):
    result = payload()
    path = tmp_path / "subject_12.json"

    write_subject_payload(result, path)

    assert from_json_text(path.read_text(encoding="utf-8")) == result


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda value: value["days"][1].__setitem__("opportunities", []), "1 ou 2"),
        (lambda value: value["days"][2].__setitem__("day", 2), "1, 2 e 3"),
        (
            lambda value: value["days"][0]["opportunities"][0].__setitem__(
                "time_window", "25:00-26:00"
            ),
            "horário inválido",
        ),
        (
            lambda value: value["days"][0]["opportunities"][0].__setitem__(
                "predicted_reduction", 400.0
            ),
            "inconsistente",
        ),
        (
            lambda value: value["days"][0]["opportunities"][0].__setitem__(
                "predicted_reduction", 300.1
            ),
            "inconsistente",
        ),
        (
            lambda value: value["days"][0]["opportunities"][0].__setitem__(
                "confidence", "unknown"
            ),
            "confidence",
        ),
    ],
)
def test_validate_subject_payload_rejects_invalid_days(mutate, message):
    result = payload()
    mutate(result)

    with pytest.raises(ValueError, match=message):
        validate_subject_payload(result)

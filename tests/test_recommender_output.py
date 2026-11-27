from types import SimpleNamespace

import pytest

from cgmacros.models.json_utils import from_json_text
from cgmacros.recommender.output import (
    build_subject_payload,
    validate_subject_payload,
    write_subject_payload,
)


def metrics() -> dict:
    return {"summary": {"mae": 2012.3634871669858, "n": 1211}}


def days() -> list[dict]:
    return [
        {
            "day": 1,
            "opportunities": [
                {
                    "meal_type": "dinner",
                    "time_window": "18:30-19:30",
                    "current": {
                        "calories": 700.0,
                        "carbs_g": 80.0,
                        "protein_g": 30.0,
                        "fat_g": 25.0,
                        "fiber_g": 4.0,
                    },
                    "recommended": {
                        "calories": 690.0,
                        "carbs_g": 60.0,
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
            ],
        }
    ]


def test_build_subject_payload_matches_schema():
    bundle = SimpleNamespace(features=["a", "b", "c"])
    payload = build_subject_payload(
        "12",
        days(),
        bundle,
        metrics(),
        generated_at="2026-11-27T12:00:00Z",
    )

    assert payload["model"] == {"iauc_mae": 2012.4, "n_train": 1211, "n_features": 3}
    assert payload["days"][0]["opportunities"][0]["changes"] == [
        "reduzir carboidratos em ~25%",
        "aumentar fibra em ~6 g",
        "aumentar proteína em ~8 g",
        "antecipar horário em 30 min",
    ]
    validate_subject_payload(payload)


def test_write_subject_payload_is_strict_and_round_trips(tmp_path):
    payload = build_subject_payload(
        "12",
        days(),
        SimpleNamespace(features=["a"]),
        metrics(),
        generated_at="2026-11-27T12:00:00Z",
    )
    path = tmp_path / "subject_12.json"

    write_subject_payload(payload, path)

    assert from_json_text(path.read_text(encoding="utf-8")) == payload


def test_validate_subject_payload_rejects_unsupported_confidence():
    payload = build_subject_payload(
        "12",
        days(),
        SimpleNamespace(features=["a"]),
        metrics(),
        generated_at="2026-11-27T12:00:00Z",
    )
    payload["days"][0]["opportunities"][0]["confidence"] = "unknown"

    with pytest.raises(ValueError, match="confidence"):
        validate_subject_payload(payload)

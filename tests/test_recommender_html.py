from types import SimpleNamespace

import pytest

from cgmacros.recommender.html_report import render_subject_html, write_subject_html
from cgmacros.recommender.output import build_subject_payload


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
            "opportunities": [opportunity("dinner", "18:30-19:30", 80.0, 60.0)],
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
            "opportunities": [opportunity("breakfast", "07:00-08:00", 60.0, 50.0)],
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


def test_render_subject_html_contains_plan_sections():
    result = render_subject_html(payload())

    assert result.startswith("<!DOCTYPE html>")
    assert "Plano de 3 dias — participante 12" in result
    assert "Gerado em 2026-11-27T12:00:00Z" in result
    assert "MAE: 2.012,4 mg/dL·min" in result
    assert "Avaliação: 1211 refeições" in result
    assert "Features: 3" in result
    assert all(f"Dia {day}" in result for day in (1, 2, 3))
    assert all(
        label in result
        for label in ("Café da manhã", "Almoço", "Jantar", "Lanche")
    )
    assert "Confiança Alta" in result
    assert "reduzir carboidratos em ~25%" in result
    assert "t2d_monitoring" in result
    assert "não alterar medicação" in result
    assert "Estimativa associacional; não é prescrição médica." in result


def test_render_subject_html_formats_macros_and_iauc():
    result = render_subject_html(payload())

    assert "−10 kcal" in result
    assert "−20,0 g" in result
    assert "+8,0 g" in result
    assert "+6,0 g" in result
    assert "Redução prevista: <strong>300,0</strong> mg/dL·min" in result
    assert "(13,6%)" in result
    assert "width:100.0%" in result
    assert "width:86.4%" in result


def test_render_subject_html_escapes_untrusted_text():
    result = payload()
    result["subject"] = "<script>alert(1)</script>"
    result["days"][0]["opportunities"][0]["safety"]["notes"] = [
        "<img src=x onerror=alert(2)>"
    ]

    html = render_subject_html(result)

    assert "<script>" not in html
    assert "<img" not in html
    assert "&lt;script&gt;" in html
    assert "&lt;img" in html


def test_render_subject_html_has_no_external_resources():
    result = render_subject_html(payload())

    assert "<script" not in result
    assert "http://" not in result
    assert "https://" not in result
    assert "<link" not in result


def test_write_subject_html_creates_parent_and_file(tmp_path):
    path = tmp_path / "reports" / "plano_12.html"

    written = write_subject_html(payload(), path)

    assert written == path
    assert path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_render_subject_html_rejects_invalid_payload():
    result = payload()
    result["days"][0]["opportunities"][0]["predicted_reduction"] = 1.0

    with pytest.raises(ValueError, match="inconsistente"):
        render_subject_html(result)

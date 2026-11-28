import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from cgmacros import cli
from cgmacros.data.load import load_participants
from cgmacros.data.meals import POST_OFFSETS, add_targets, adjust_macros
from cgmacros.models.json_utils import from_json_text
from cgmacros.recommender import build_subject_payload


def smoke_payload() -> dict:
    days = [
        {
            "day": day,
            "opportunities": [
                {
                    "meal_type": "lunch",
                    "time_window": "12:00-13:00",
                    "current": {
                        "calories": 700.0,
                        "carbs_g": 80.0,
                        "protein_g": 30.0,
                        "fat_g": 25.0,
                        "fiber_g": 4.0,
                    },
                    "recommended": {
                        "calories": 700.0,
                        "carbs_g": 64.0,
                        "protein_g": 38.0,
                        "fat_g": 25.0,
                        "fiber_g": 10.0,
                    },
                    "baseline_prediction": 2200.0,
                    "candidate_prediction": 1208.3,
                    "time_shift_min": 0,
                    "confidence": 1.0,
                    "safety": {
                        "flags": [],
                        "notes": ["nao alterar medicao"],
                    },
                }
            ],
        }
        for day in (1, 2, 3)
    ]
    return build_subject_payload(
        "12",
        days,
        SimpleNamespace(features=[f"feature_{index}" for index in range(30)]),
        {"summary": {"mae": 2012.3634871669858, "n": 1211}},
        generated_at="2026-11-27T12:00:00Z",
    )


def test_module_entrypoint_exposes_commands():
    result = subprocess.run(
        [sys.executable, "-m", "cgmacros", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert all(command in result.stdout for command in ("prepare", "train-meal", "demo"))


def test_cli_smoke_pipeline(capsys, monkeypatch, tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    monkeypatch.setattr(cli, "configure_runtime", lambda: None)
    monkeypatch.setattr(
        cli,
        "prepare",
        lambda data_root, out: {
            "counts": {
                "participants": 45,
                "meals": 1706,
                "meals_with_targets": 1645,
            }
        },
    )
    monkeypatch.setattr(
        cli,
        "run_ablation",
        lambda root: {
            "selected": "without_activity",
            "without_activity": {"summary": {"mae": 2012.4}},
        },
    )
    monkeypatch.setattr(cli, "save_feature_importance", lambda root: None)
    monkeypatch.setattr(cli, "save_error_analysis", lambda root: None)
    monkeypatch.setattr(cli, "build_subject_plan", lambda root, subject: smoke_payload())

    prepare_code = cli.main(
        [
            "prepare",
            "--data-root",
            str(tmp_path / "data"),
            "--out",
            str(artifacts),
        ]
    )
    train_code = cli.main(["train-meal", "--artifacts", str(artifacts)])
    demo_code = cli.main(["demo", "--subject", "12", "--artifacts", str(artifacts)])
    demo_output = capsys.readouterr().out
    json_code = cli.main(
        ["demo", "--subject", "12", "--artifacts", str(artifacts), "--json"]
    )
    json_output = capsys.readouterr().out

    assert [prepare_code, train_code, demo_code, json_code] == [0, 0, 0, 0]
    assert "Plano para participante 12" in demo_output
    assert all(f"Dia {day}" in demo_output for day in (1, 2, 3))
    assert from_json_text(json_output) == smoke_payload()


def test_load_two_participants_preserves_identity_and_timestamp(tmp_path: Path):
    for subject in ("1", "2"):
        folder = tmp_path / f"CGMacros-{subject}"
        folder.mkdir()
        pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-11-27 08:15"]),
                "meal_type": ["lunch"],
                "calories": [500.0],
                "carbs": [60.0],
                "protein": [30.0],
                "fat": [20.0],
                "fiber": [5.0],
                "amount_consumed": [100.0],
            }
        ).to_csv(folder / f"CGMacros-{subject}.csv", index=False)

    participants = load_participants(tmp_path)

    assert set(participants) == {"1", "2"}
    for subject, frame in participants.items():
        assert set(frame["subject"]) == {subject}
        assert pd.api.types.is_datetime64_any_dtype(frame["timestamp"])


def test_add_targets_covers_zero_to_120_minutes_and_positive_iauc():
    times = pd.date_range("2026-11-27 08:00", periods=28, freq="5min")
    glucose = np.full(len(times), 100.0)
    glucose[5] = 150.0
    glucose[6] = 130.0
    cgm = pd.DataFrame(
        {
            "subject": ["1"] * len(times),
            "timestamp": times,
            "dexcom": glucose,
            "libre": glucose,
            "cgm_source": ["dexcom"] * len(times),
            "cgm_mask": [1] * len(times),
        }
    )
    meals = pd.DataFrame(
        {
            "subject": ["1"],
            "timestamp": pd.to_datetime(["2026-11-27 08:15"]),
            "meal_type": ["lunch"],
            "calories": [500.0],
            "carbs": [60.0],
            "protein": [30.0],
            "fat": [20.0],
            "fiber": [5.0],
            "amount_consumed": [100.0],
        }
    )

    targets = add_targets(adjust_macros(meals), cgm)
    row = targets.iloc[0]

    assert POST_OFFSETS[0] == 0
    assert POST_OFFSETS[-1] == 120
    assert len(POST_OFFSETS) == 25
    assert row["coverage_flag"] == 1
    assert row["target_valid_flag"] == 1
    assert row["iauc_0_2h"] >= 0

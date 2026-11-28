import subprocess
import sys
from pathlib import Path

from cgmacros import cli
from cgmacros.models.json_utils import from_json_text


def smoke_payload() -> dict:
    return {
        "subject": "12",
        "model": {"iauc_mae": 2012.4, "n_eval": 1211, "n_features": 30},
        "days": [
            {
                "day": day,
                "opportunities": [
                    {
                        "meal_type": "lunch",
                        "time_window": "12:00-13:00",
                        "changes": ["reduzir carboidratos em ~20%"],
                        "predicted_reduction": 991.7,
                        "confidence": "high",
                        "safety": {"flags": []},
                    }
                ],
            }
            for day in (1, 2, 3)
        ],
        "disclaimer": "estimativa associacional; nao e prescricao medica.",
    }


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

    codes = [
        cli.main(
            [
                "prepare",
                "--data-root",
                str(tmp_path / "data"),
                "--out",
                str(artifacts),
            ]
        ),
        cli.main(["train-meal", "--artifacts", str(artifacts)]),
        cli.main(["demo", "--subject", "12", "--artifacts", str(artifacts)]),
        cli.main(["demo", "--subject", "12", "--artifacts", str(artifacts), "--json"]),
    ]

    assert codes == [0, 0, 0, 0]
    output = capsys.readouterr().out
    assert "Plano para participante 12" in output
    json_output = output[output.index('{\n  "subject"') :]
    assert from_json_text(json_output) == smoke_payload()

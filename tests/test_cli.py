from pathlib import Path

from cgmacros import cli
from cgmacros.models.json_utils import from_json_text


def test_prepare_command_runs_pipeline(capsys, monkeypatch, tmp_path: Path):
    calls: list[tuple[str, object]] = []

    def fake_prepare(data_root: object, out: object) -> dict:
        calls.append(("prepare", (data_root, out)))
        return {
            "counts": {
                "participants": 45,
                "meals": 1706,
                "meals_with_targets": 1645,
            }
        }

    monkeypatch.setattr(cli, "configure_runtime", lambda: calls.append(("config", None)))
    monkeypatch.setattr(cli, "prepare", fake_prepare)

    code = cli.main(
        [
            "prepare",
            "--data-root",
            str(tmp_path / "data"),
            "--out",
            str(tmp_path / "artifacts"),
        ]
    )

    assert code == 0
    assert calls[0] == ("config", None)
    assert calls[1][0] == "prepare"
    data_root, out = calls[1][1]
    assert data_root == tmp_path / "data"
    assert out == tmp_path / "artifacts"
    assert capsys.readouterr().out.strip() == (
        "prepare concluido: 45 participantes, 1706 refeicoes, 1645 alvos; "
        f"artefatos em {tmp_path / 'artifacts' / 'processed'}"
    )


def test_prepare_command_reports_pipeline_error(capsys, monkeypatch, tmp_path: Path):
    def fake_prepare(data_root: object, out: object) -> dict:
        raise FileNotFoundError("dados ausentes")

    monkeypatch.setattr(cli, "configure_runtime", lambda: None)
    monkeypatch.setattr(cli, "prepare", fake_prepare)

    code = cli.main(
        [
            "prepare",
            "--data-root",
            str(tmp_path / "data"),
            "--out",
            str(tmp_path / "artifacts"),
        ]
    )

    assert code == 1
    assert capsys.readouterr().err.strip() == "erro: dados ausentes"


def ablation_report() -> dict:
    return {
        "selected": "without_activity",
        "with_activity": {"summary": {"mae": 2028.7}},
        "without_activity": {"summary": {"mae": 2012.3634871669858}},
    }


def test_train_meal_command_trains_and_saves_reports(capsys, monkeypatch, tmp_path: Path):
    calls: list[tuple[str, object]] = []

    def fake_run_ablation(artifacts: object) -> dict:
        calls.append(("train", artifacts))
        return ablation_report()

    monkeypatch.setattr(cli, "configure_runtime", lambda: None)
    monkeypatch.setattr(cli, "run_ablation", fake_run_ablation)
    monkeypatch.setattr(
        cli,
        "save_feature_importance",
        lambda artifacts: calls.append(("importance", artifacts)),
    )
    monkeypatch.setattr(
        cli,
        "save_error_analysis",
        lambda artifacts: calls.append(("errors", artifacts)),
    )

    code = cli.main(["train-meal", "--artifacts", str(tmp_path / "artifacts")])

    assert code == 0
    assert [name for name, _ in calls] == ["train", "importance", "errors"]
    assert all(artifacts == tmp_path / "artifacts" for _, artifacts in calls)
    assert capsys.readouterr().out.strip() == (
        "treino concluido: variante without_activity, MAE 2012.4; "
        f"artefatos em {tmp_path / 'artifacts'}"
    )


def test_train_meal_command_reports_training_error(
    capsys, monkeypatch, tmp_path: Path
):
    def fake_run_ablation(artifacts: object) -> dict:
        raise FileNotFoundError("processed ausentes")

    monkeypatch.setattr(cli, "configure_runtime", lambda: None)
    monkeypatch.setattr(cli, "run_ablation", fake_run_ablation)

    code = cli.main(["train-meal", "--artifacts", str(tmp_path / "artifacts")])

    assert code == 1
    assert capsys.readouterr().err.strip() == "erro: processed ausentes"


def demo_payload() -> dict:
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
                        "safety": {"flags": ["t2d_monitoring"]},
                    }
                ],
            }
            for day in (1, 2, 3)
        ],
        "disclaimer": "estimativa associacional; nao e prescricao medica.",
    }


def test_demo_command_prints_three_day_plan(capsys, monkeypatch, tmp_path: Path):
    calls: list[tuple[object, str]] = []

    def fake_build(artifacts: object, subject: str) -> dict:
        calls.append((artifacts, subject))
        return demo_payload()

    monkeypatch.setattr(cli, "configure_runtime", lambda: None)
    monkeypatch.setattr(cli, "build_subject_plan", fake_build)

    code = cli.main(["demo", "--subject", "12", "--artifacts", str(tmp_path / "artifacts")])

    assert code == 0
    assert calls == [(tmp_path / "artifacts", "12")]
    output = capsys.readouterr().out
    assert "Plano para participante 12" in output
    assert all(f"Dia {day}" in output for day in (1, 2, 3))
    assert "reduzir carboidratos em ~20%" in output
    assert "reducao estimada 991.7" in output
    assert "seguranca: t2d_monitoring" in output
    assert output.strip().endswith(demo_payload()["disclaimer"])


def test_demo_json_command_emits_strict_json(capsys, monkeypatch, tmp_path: Path):
    monkeypatch.setattr(cli, "configure_runtime", lambda: None)
    monkeypatch.setattr(cli, "build_subject_plan", lambda artifacts, subject: demo_payload())

    code = cli.main(
        [
            "demo",
            "--subject",
            "12",
            "--artifacts",
            str(tmp_path / "artifacts"),
            "--json",
        ]
    )

    output = capsys.readouterr().out
    assert code == 0
    assert from_json_text(output) == demo_payload()
    assert "Plano para participante" not in output


def test_demo_command_reports_missing_plan(capsys, monkeypatch, tmp_path: Path):
    def fake_build(artifacts: object, subject: str) -> dict:
        raise ValueError("sem plano para participante 99")

    monkeypatch.setattr(cli, "configure_runtime", lambda: None)
    monkeypatch.setattr(cli, "build_subject_plan", fake_build)

    code = cli.main(["demo", "--subject", "99", "--artifacts", str(tmp_path / "artifacts")])

    assert code == 1
    assert capsys.readouterr().err.strip() == "erro: sem plano para participante 99"

from pathlib import Path

from cgmacros import cli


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

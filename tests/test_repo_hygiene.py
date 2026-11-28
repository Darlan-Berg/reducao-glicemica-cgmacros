from pathlib import Path

from cgmacros.features.meal import FEATURE_COLUMNS, FORBIDDEN_COLUMNS

FIXED_PATH_TOKENS = ("/home/", "/srv/", "/caminho/")


def test_source_has_no_fixed_absolute_paths():
    root = Path(__file__).resolve().parents[1]
    offenders: list[str] = []

    for path in sorted((root / "src").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in FIXED_PATH_TOKENS:
            if token in text:
                offenders.append(f"{path.relative_to(root).as_posix()}: {token}")

    assert offenders == []


def test_model_features_exclude_forbidden_columns():
    assert not FORBIDDEN_COLUMNS.intersection(FEATURE_COLUMNS)

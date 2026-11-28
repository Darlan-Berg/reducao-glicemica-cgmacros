import re
import subprocess
from pathlib import Path

from cgmacros.data.splits import build_splits, load_splits, save_splits
from cgmacros.features.meal import FEATURE_COLUMNS, FORBIDDEN_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_FEATURES = {
    "activity",
    "cgm_24h_mean",
    "heart_rate",
    "steps",
    "timestep_cgm",
}
FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".joblib", ".parquet", ".db", ".sqlite", ".log")
FIXED_PATH_PATTERN = re.compile(
    r"(?:[A-Za-z]:\\|/)(?:home|srv|tmp|caminho|usr|var|opt)(?:[/\\]|$)",
    re.IGNORECASE,
)


def test_no_fixed_paths_in_source_and_tests():
    offenders = []
    for folder in ("src", "tests"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if FIXED_PATH_PATTERN.search(text):
                offenders.append(str(path.relative_to(ROOT)))

    assert offenders == []


def test_forbidden_features_are_absent_from_model_features():
    assert set(FEATURE_COLUMNS).isdisjoint(FORBIDDEN_FEATURES)


def test_source_forbidden_columns_cover_full_data_contract():
    expected = {
        "subject",
        "timestamp",
        "image_path",
        "dexcom",
        "libre",
        "cgm_source",
        "cgm_mask",
        "iauc_0_2h",
        "overlap_flag",
        "target_valid_flag",
    }
    assert expected <= FORBIDDEN_COLUMNS
    assert set(FEATURE_COLUMNS).isdisjoint(FORBIDDEN_COLUMNS)


def test_tracked_files_exclude_raw_data_and_binaries():
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    tracked = [path for path in result.stdout.decode("utf-8").split("\0") if path]
    offenders = [
        path
        for path in tracked
        if path.startswith("CGMacros/")
        or Path(path).suffix.lower() in FORBIDDEN_SUFFIXES
    ]

    assert offenders == []


def test_splits_have_no_subject_leakage(tmp_path: Path):
    subjects = [str(subject) for subject in range(1, 46)]
    path = save_splits(build_splits(subjects), tmp_path / "splits.json")
    splits = load_splits(path)
    folds = splits["folds"]
    all_subjects = {
        str(subject)
        for fold in folds
        for subject in [*fold["train"], *fold["test"]]
    }
    test_subjects = [
        str(subject) for fold in folds for subject in fold["test"]
    ]

    assert len(folds) == splits["n_splits"]
    assert len(test_subjects) == len(all_subjects)
    assert set(test_subjects) == all_subjects
    for fold in folds:
        train = {str(subject) for subject in fold["train"]}
        test = {str(subject) for subject in fold["test"]}
        assert not train & test

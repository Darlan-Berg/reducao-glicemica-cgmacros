from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_INDEX_COLUMNS = {"", "index", "level_0", "recordindex"}
_TEXT_COLUMNS = {
    "timestamp",
    "meal_type",
    "image_path",
    "subject",
    "gender",
    "sex",
    "self_identify",
}
_SUBJECT_PATTERN = re.compile(r"CGMacros-(\d+)", re.IGNORECASE)


def normalize_column_name(name: str) -> str:
    cleaned = str(name).replace("\ufeff", "").strip().lower()
    cleaned = re.sub(r"[^0-9a-z]+", "_", cleaned).strip("_")
    return cleaned or "column"


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    names: dict[str, str] = {}
    counts: dict[str, int] = {}

    for original in frame.columns:
        base = normalize_column_name(original)
        if base in _INDEX_COLUMNS or base.startswith("unnamed_"):
            continue

        count = counts.get(base, 0)
        name = base if count == 0 else f"{base}_{count + 1}"
        counts[base] = count + 1
        names[original] = name

    return frame.rename(columns=names).loc[:, list(names.values())]


def parse_timestamps(frame: pd.DataFrame, column: str = "timestamp") -> pd.DataFrame:
    if column not in frame.columns:
        raise KeyError(f"coluna de timestamp ausente: {column}")

    original = frame[column]
    parsed = pd.to_datetime(original, errors="coerce")
    present = original.notna() & (original.astype(str).str.strip() != "")
    invalid = present & parsed.isna()
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} timestamps invalidos em {column}")

    frame[column] = parsed
    return frame


def coerce_numeric(frame: pd.DataFrame, exclude: set[str] = _TEXT_COLUMNS) -> pd.DataFrame:
    for column in frame.columns:
        if column in exclude:
            continue

        values = frame[column]
        present = values.dropna()
        converted = pd.to_numeric(present, errors="coerce")
        if present.empty or converted.notna().mean() >= 0.8:
            frame[column] = pd.to_numeric(values, errors="coerce")
    return frame


def read_csv(path: str | Path, *, timestamp_column: str | None = "timestamp") -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    frame = normalize_columns(frame)

    if timestamp_column and timestamp_column in frame.columns:
        frame = parse_timestamps(frame, timestamp_column)

    return coerce_numeric(frame)


def subject_from_path(path: str | Path) -> str:
    candidate = Path(path)
    match = _SUBJECT_PATTERN.search(candidate.stem)
    if match is None:
        match = _SUBJECT_PATTERN.search(candidate.parent.name)
    if match is None:
        raise ValueError(f"nao foi possivel inferir subject de {path}")
    return str(int(match.group(1)))


def read_participant_csv(path: str | Path) -> pd.DataFrame:
    frame = read_csv(path)
    frame["subject"] = subject_from_path(path)
    return frame.loc[:, ["subject"] + [column for column in frame.columns if column != "subject"]]


def discover_participant_files(data_root: str | Path) -> list[Path]:
    root = Path(data_root)
    paths = sorted(root.glob("CGMacros-*/CGMacros-*.csv"))
    if not paths:
        raise FileNotFoundError(f"nenhum CSV de participante encontrado em {root}")
    return paths


def load_participants(data_root: str | Path) -> dict[str, pd.DataFrame]:
    participants: dict[str, pd.DataFrame] = {}
    for path in discover_participant_files(data_root):
        frame = read_participant_csv(path)
        subject = frame["subject"].iloc[0]
        if subject in participants:
            raise ValueError(f"subject duplicado: {subject}")
        participants[subject] = frame
    return participants

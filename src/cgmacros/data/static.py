from __future__ import annotations

from pathlib import Path

import pandas as pd

CONTRACT_COLUMNS = [
    "subject",
    "age",
    "sex",
    "bmi",
    "hba1c",
    "fasting_glucose",
    "insulin",
    "homa_ir",
    "diabetes_status",
]
SEX_CATEGORIES = ("F", "M")
STATUS_CATEGORIES = ("healthy", "prediabetes", "t2d")


def derive_diabetes_status(hba1c: float) -> str:
    if pd.isna(hba1c):
        raise ValueError("hba1c ausente")
    if hba1c < 5.7:
        return "healthy"
    if hba1c < 6.5:
        return "prediabetes"
    return "t2d"


def clean_static(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "subject",
        "age",
        "gender",
        "bmi",
        "a1c_pdl_lab",
        "fasting_glu_pdl_lab",
        "insulin",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"colunas ausentes em bio.csv: {sorted(missing)}")

    result = pd.DataFrame(
        {
            "subject": frame["subject"].map(lambda value: str(int(value))),
            "age": pd.to_numeric(frame["age"], errors="coerce").astype(float),
            "sex": frame["gender"].astype(str).str.strip().str.upper().map({"M": "M", "F": "F"}),
            "bmi": pd.to_numeric(frame["bmi"], errors="coerce").astype(float),
            "hba1c": pd.to_numeric(frame["a1c_pdl_lab"], errors="coerce").astype(float),
            "fasting_glucose": pd.to_numeric(frame["fasting_glu_pdl_lab"], errors="coerce").astype(float),
            "insulin": pd.to_numeric(frame["insulin"], errors="coerce").astype(float),
        }
    )

    if result["subject"].duplicated().any():
        raise ValueError("subject duplicado em bio.csv")
    if result.isna().any().any():
        columns = result.columns[result.isna().any()].tolist()
        raise ValueError(f"valores ausentes em bio.csv: {columns}")

    result["homa_ir"] = result["insulin"] * result["fasting_glucose"] / 405
    result["diabetes_status"] = result["hba1c"].map(derive_diabetes_status)
    result["sex"] = pd.Categorical(result["sex"], categories=SEX_CATEGORIES)
    result["diabetes_status"] = pd.Categorical(
        result["diabetes_status"], categories=STATUS_CATEGORIES
    )

    return result.loc[:, CONTRACT_COLUMNS]


def load_static(data_root: str | Path) -> pd.DataFrame:
    from .load import read_csv

    path = Path(data_root) / "bio.csv"
    return clean_static(read_csv(path, timestamp_column=None))

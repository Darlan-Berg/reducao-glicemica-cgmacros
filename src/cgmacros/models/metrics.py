from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    errors = actual - predicted
    if np.unique(actual).size < 2 or np.unique(predicted).size < 2:
        spearman = np.nan
    else:
        spearman = pd.Series(actual).corr(pd.Series(predicted), method="spearman")
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "spearman": float(spearman) if pd.notna(spearman) else np.nan,
        "n": int(len(actual)),
    }


def per_subject_metrics(
    frame: pd.DataFrame,
    *,
    groups_col: str = "subject",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for subject, group in frame.groupby(groups_col, sort=True):
        metrics = regression_metrics(group[y_true_col], group[y_pred_col])
        rows.append({"subject": str(subject), **metrics})
    return pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)


def summarize_metrics(per_subject: pd.DataFrame) -> dict[str, float]:
    return {
        "mae": float(per_subject["mae"].mean()),
        "rmse": float(per_subject["rmse"].mean()),
        "spearman": float(per_subject["spearman"].mean(skipna=True)),
        "mae_std": float(per_subject["mae"].std(ddof=0)),
        "n": int(per_subject["n"].sum()),
    }

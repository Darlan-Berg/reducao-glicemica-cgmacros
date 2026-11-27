from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ACTIVITY_COLUMNS = [
    "subject",
    "timestamp",
    "hr",
    "calories_activity",
    "mets",
    "intensity",
    "activity_mask",
]
ACTIVITY_FEATURE_COLUMNS = [
    "act_met_min_2h",
    "act_mod_min_2h",
    "act_vig_min_2h",
    "act_hr_mean_2h",
    "act_hr_max_2h",
    "act_minutes_since_bout",
    "act_missing",
]
ACTIVITY_MEAL_COLUMNS = ["subject", "timestamp"] + ACTIVITY_FEATURE_COLUMNS
FREQUENCY = "5min"
MET_DIVISOR = 10.0
MIN_COVERAGE = 0.8
MODERATE_MET = 3.0
VIGOROUS_MET = 6.0
PRE_OFFSETS = tuple(range(120, 0, -5))


def _column(indexed: pd.DataFrame, name: str) -> pd.Series:
    if name not in indexed.columns:
        return pd.Series(np.nan, index=indexed.index, dtype=float)
    return pd.to_numeric(indexed[name], errors="coerce")


def build_activity_grid(frame: pd.DataFrame, *, subject: str | None = None) -> pd.DataFrame:
    if subject is None:
        if "subject" not in frame.columns:
            raise ValueError("subject e obrigatorio quando o frame nao contem a coluna")
        subject = str(frame["subject"].iloc[0])

    ordered = frame.sort_values("timestamp")
    if ordered.empty:
        raise ValueError("frame de participante vazio")

    start = ordered["timestamp"].min().floor(FREQUENCY)
    end = ordered["timestamp"].max().floor(FREQUENCY)
    grid = pd.date_range(start=start, end=end, freq=FREQUENCY)
    indexed = ordered.set_index("timestamp")

    hr = _column(indexed, "hr").reindex(grid)
    calories = _column(indexed, "calories_activity").reindex(grid)
    mets = _column(indexed, "mets").reindex(grid) / MET_DIVISOR
    intensity = _column(indexed, "intensity").reindex(grid)
    mask = hr.notna() | calories.notna() | mets.notna() | intensity.notna()

    return pd.DataFrame(
        {
            "subject": str(subject),
            "timestamp": grid,
            "hr": hr.to_numpy(),
            "calories_activity": calories.to_numpy(),
            "mets": mets.to_numpy(),
            "intensity": intensity.to_numpy(),
            "activity_mask": mask.astype("int8").to_numpy(),
        }
    )


def build_activity(participants: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = [
        build_activity_grid(frame, subject=subject)
        for subject, frame in participants.items()
    ]
    if not frames:
        raise ValueError("nenhum participante fornecido")

    return pd.concat(frames, ignore_index=True).sort_values(
        ["subject", "timestamp"], ignore_index=True
    )


def build_activity_features(meals: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    grids = {
        subject: group.set_index("timestamp").sort_index()
        for subject, group in activity.groupby("subject")
    }
    rows: list[dict[str, object]] = []

    for row in meals.itertuples(index=False):
        grid = grids.get(row.subject)
        if grid is None:
            rows.append(
                {
                    "subject": row.subject,
                    "timestamp": row.timestamp,
                    **{column: np.nan for column in ACTIVITY_FEATURE_COLUMNS[:-1]},
                    "act_missing": np.int8(1),
                }
            )
            continue

        start = row.timestamp.floor(FREQUENCY)
        times = [start - pd.Timedelta(minutes=minute) for minute in PRE_OFFSETS]
        hr = grid["hr"].reindex(times).to_numpy(dtype=float)
        mets = grid["mets"].reindex(times).to_numpy(dtype=float)

        mets_present = np.isfinite(mets)
        met_coverage = float(mets_present.mean())
        moderate = mets_present & (mets >= MODERATE_MET) & (mets < VIGOROUS_MET)
        vigorous = mets_present & (mets >= VIGOROUS_MET)
        bout_positions = np.flatnonzero(vigorous | moderate)

        minutes_since_bout = np.nan
        if bout_positions.size:
            end_time = times[int(bout_positions[-1])] + pd.Timedelta(minutes=5)
            minutes_since_bout = float((start - end_time).total_seconds() / 60)

        rows.append(
            {
                "subject": row.subject,
                "timestamp": row.timestamp,
                "act_met_min_2h": float(np.nansum(mets[mets_present]) * 5)
                if mets_present.any()
                else np.nan,
                "act_mod_min_2h": float(moderate.sum() * 5) if mets_present.any() else np.nan,
                "act_vig_min_2h": float(vigorous.sum() * 5) if mets_present.any() else np.nan,
                "act_hr_mean_2h": float(np.nanmean(hr)) if np.isfinite(hr).any() else np.nan,
                "act_hr_max_2h": float(np.nanmax(hr)) if np.isfinite(hr).any() else np.nan,
                "act_minutes_since_bout": minutes_since_bout,
                "act_missing": np.int8(met_coverage < MIN_COVERAGE or not np.isfinite(hr).any()),
            }
        )

    return pd.DataFrame(rows, columns=ACTIVITY_MEAL_COLUMNS)


def load_activity(data_root: str | Path) -> pd.DataFrame:
    from .load import load_participants

    return build_activity(load_participants(data_root))

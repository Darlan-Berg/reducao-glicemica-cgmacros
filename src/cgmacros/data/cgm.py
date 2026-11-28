from __future__ import annotations

import numpy as np
import pandas as pd

MAX_GAP_MINUTES = 15
FREQUENCY = "5min"
CGM_SOURCES = ("dexcom", "libre")


def interpolate_short_gaps(
    series: pd.Series,
    *,
    max_gap_minutes: int = MAX_GAP_MINUTES,
    frequency: str = FREQUENCY,
) -> pd.Series:
    spacing = pd.tseries.frequencies.to_offset(frequency).nanos / 60_000_000_000
    # Uma lacuna de N bins ausentes separa duas leituras por (N + 1) * spacing.
    max_bins = max(0, int(max_gap_minutes // spacing) - 1)

    result = series.astype(float).copy()
    values = result.to_numpy(copy=True)
    missing = result.isna().to_numpy()
    boundaries = np.flatnonzero(np.diff(np.r_[False, missing, False].astype(int)))
    runs = boundaries.reshape(-1, 2)

    for start, end in runs:
        length = end - start
        if length > max_bins or start == 0 or end == len(values):
            continue
        values[start:end] = np.linspace(values[start - 1], values[end], length + 2)[1:-1]

    return pd.Series(values, index=result.index, name=result.name)


def build_cgm_grid(
    frame: pd.DataFrame,
    *,
    subject: str | None = None,
    max_gap_minutes: int = MAX_GAP_MINUTES,
) -> pd.DataFrame:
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
    dexcom_raw = indexed["dexcom_gl"].reindex(grid)
    libre_raw = indexed["libre_gl"].reindex(grid)
    mask = dexcom_raw.notna().astype("int8")

    return pd.DataFrame(
        {
            "subject": str(subject),
            "timestamp": grid,
            "dexcom": interpolate_short_gaps(dexcom_raw, max_gap_minutes=max_gap_minutes).to_numpy(),
            "libre": interpolate_short_gaps(libre_raw, max_gap_minutes=max_gap_minutes).to_numpy(),
            "cgm_source": pd.Categorical(["dexcom"] * len(grid), categories=CGM_SOURCES),
            "cgm_mask": mask.to_numpy(),
        }
    )


def build_cgm(
    participants: dict[str, pd.DataFrame],
    *,
    max_gap_minutes: int = MAX_GAP_MINUTES,
) -> pd.DataFrame:
    frames = [
        build_cgm_grid(frame, subject=subject, max_gap_minutes=max_gap_minutes)
        for subject, frame in participants.items()
    ]
    if not frames:
        raise ValueError("nenhum participante fornecido")

    return pd.concat(frames, ignore_index=True).sort_values(
        ["subject", "timestamp"], ignore_index=True
    )

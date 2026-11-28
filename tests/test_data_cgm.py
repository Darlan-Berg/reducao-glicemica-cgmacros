import numpy as np
import pandas as pd

from cgmacros.data.cgm import interpolate_short_gaps


def test_interpolate_short_gaps_respects_15_minute_limit():
    index = pd.date_range("2026-01-01 08:00", periods=6, freq="5min")

    short_gap = pd.Series(
        [100.0, np.nan, np.nan, 130.0, np.nan, 160.0],
        index=index,
    )
    filled = interpolate_short_gaps(short_gap, max_gap_minutes=15)

    assert filled.iloc[1] == 110.0
    assert filled.iloc[2] == 120.0
    assert filled.iloc[4] == 145.0

    long_gap = pd.Series(
        [100.0, np.nan, np.nan, np.nan, 140.0, 150.0],
        index=index,
    )
    preserved = interpolate_short_gaps(long_gap, max_gap_minutes=15)

    assert preserved.iloc[1:4].isna().all()

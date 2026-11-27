from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


def feature_importance(
    model: XGBRegressor,
    features: list[str],
    importance_type: str = "gain",
) -> pd.DataFrame:
    scores = model.get_booster().get_score(importance_type=importance_type)
    rows: list[dict[str, object]] = []
    for index, feature in enumerate(features):
        value = scores.get(feature)
        if value is None:
            value = scores.get(f"f{index}", 0.0)
        rows.append({"feature": feature, "importance": float(value)})

    frame = pd.DataFrame(rows).sort_values(
        ["importance", "feature"],
        ascending=[False, True],
    )
    frame = frame.reset_index(drop=True)
    total = frame["importance"].sum()
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    frame["share"] = frame["importance"] / total if total > 0 else 0.0
    return frame.loc[:, ["rank", "feature", "importance", "share"]]

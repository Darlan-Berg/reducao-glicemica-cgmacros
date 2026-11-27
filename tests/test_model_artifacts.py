import json

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from cgmacros.features.meal import time_since_last_meal
from cgmacros.models.artifacts import (
    load_model_bundle,
    predict_with_bundle,
    save_model_bundle,
)
from cgmacros.models.json_utils import to_json_text


def test_time_since_last_meal_uses_full_history():
    meals = pd.DataFrame(
        {
            "subject": ["s", "s", "s"],
            "timestamp": pd.to_datetime(
                ["2026-01-01 08:00", "2026-01-01 08:10", "2026-01-01 08:20"]
            ),
            "target_valid_flag": [0, 1, 1],
            "overlap_flag": [0, 0, 0],
        }
    )
    eligible = meals.loc[meals["target_valid_flag"].eq(1)]

    gaps = time_since_last_meal(eligible, history=meals)

    assert gaps.iloc[0] == 10.0
    assert gaps.iloc[1] == 10.0


def test_model_bundle_roundtrip(tmp_path):
    frame = pd.DataFrame(
        {
            "carbs": [10.0, 20.0, 30.0],
            "cgm": [90.0, 100.0, 110.0],
        }
    )
    targets = np.array([100.0, 200.0, 300.0])
    model = XGBRegressor(
        n_estimators=2,
        max_depth=2,
        random_state=42,
        n_jobs=1,
    )
    model.fit(frame, targets)

    metadata = save_model_bundle(model, tmp_path, ["carbs", "cgm"], "identity")
    bundle = load_model_bundle(tmp_path)
    predictions = predict_with_bundle(bundle, frame)

    assert bundle.features == metadata["features"]
    assert bundle.target_transform == "identity"
    assert bundle.model.n_features_in_ == 2
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()


def test_json_output_is_strict():
    def reject_constant(value):
        raise ValueError(value)

    text = to_json_text({"spearman": float("nan"), "values": [np.nan, 1.0]})
    parsed = json.loads(text, parse_constant=reject_constant)

    assert parsed == {"spearman": None, "values": [None, 1.0]}

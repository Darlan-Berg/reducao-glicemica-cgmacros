from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ..config import CONFIG
from .json_utils import from_json_text, to_json_text
from .meal import TARGET_TRANSFORMS, invert_transform


@dataclass(frozen=True)
class MealModelBundle:
    model: XGBRegressor
    features: list[str]
    target_transform: str
    metadata: dict[str, Any]


def save_model_bundle(
    model: XGBRegressor,
    artifacts_dir: str | Path,
    features: list[str],
    target_transform: str,
) -> dict[str, Any]:
    if target_transform not in TARGET_TRANSFORMS:
        raise ValueError(f"transform desconhecido: {target_transform}")
    if not features or not all(isinstance(feature, str) for feature in features):
        raise ValueError("features invalidas")
    if len(set(features)) != len(features):
        raise ValueError("features duplicadas")

    models_dir = Path(artifacts_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": "XGBRegressor",
        "features": list(features),
        "target_transform": target_transform,
        "seed": CONFIG.seed,
        "n_jobs": CONFIG.n_jobs,
    }
    joblib.dump(model, models_dir / "meal.joblib")
    (models_dir / "meal_features.json").write_text(
        to_json_text(metadata),
        encoding="utf-8",
    )
    return metadata


def load_model_bundle(artifacts_dir: str | Path) -> MealModelBundle:
    models_dir = Path(artifacts_dir) / "models"
    model_path = models_dir / "meal.joblib"
    metadata_path = models_dir / "meal_features.json"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    metadata = from_json_text(metadata_path.read_text(encoding="utf-8"))
    features = metadata.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("bundle sem lista de features")
    if not all(isinstance(feature, str) for feature in features):
        raise ValueError("bundle com feature nao string")
    if len(set(features)) != len(features):
        raise ValueError("bundle com features duplicadas")

    target_transform = metadata.get("target_transform")
    if target_transform not in TARGET_TRANSFORMS:
        raise ValueError(f"transform invalido no bundle: {target_transform}")

    model = joblib.load(model_path)
    n_features = getattr(model, "n_features_in_", None)
    if n_features is not None and n_features != len(features):
        raise ValueError("bundle inconsistente: modelo e features divergem")

    return MealModelBundle(model, features, target_transform, metadata)


def predict_with_bundle(bundle: MealModelBundle, frame: pd.DataFrame) -> np.ndarray:
    missing = [feature for feature in bundle.features if feature not in frame.columns]
    if missing:
        raise ValueError(f"features ausentes no frame: {missing}")
    return invert_transform(
        bundle.model.predict(frame.loc[:, bundle.features]),
        bundle.target_transform,
    )

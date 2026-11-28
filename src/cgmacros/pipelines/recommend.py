from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..features.meal import load_meal_dataset
from ..models.artifacts import load_model_bundle
from ..models.json_utils import from_json_text
from ..recommender import (
    build_subject_payload,
    filter_candidates,
    generate_candidates_table,
    rank_candidates,
    typical_meals,
)
from ..recommender.ranking import build_three_day_plan


def build_subject_plan(
    artifacts_dir: str | Path,
    subject: str,
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    root = Path(artifacts_dir)
    processed = root / "processed"
    dataset = load_meal_dataset(processed)
    static = pd.read_parquet(processed / "participants.parquet")
    cgm = pd.read_parquet(processed / "cgm_5min.parquet")
    bundle = load_model_bundle(root)
    metrics = from_json_text((root / "metrics" / "meal.json").read_text(encoding="utf-8"))

    typical = typical_meals(dataset.frame, static)
    candidates = filter_candidates(typical, generate_candidates_table(typical))
    ranked = rank_candidates(dataset, typical, candidates, bundle, cgm=cgm, static=static)
    plans = build_three_day_plan(ranked)

    subject_key = str(subject)
    if subject_key not in plans:
        raise ValueError(f"sem plano para participante {subject_key}")
    return build_subject_payload(
        subject_key,
        plans[subject_key]["days"],
        bundle,
        metrics,
        generated_at=generated_at,
    )

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..models.artifacts import load_model_bundle
from ..models.explain import feature_importance
from ..models.json_utils import to_json_text


def save_feature_importance(
    artifacts_dir: str | Path,
    importance_type: str = "gain",
) -> dict[str, Any]:
    bundle = load_model_bundle(artifacts_dir)
    table = feature_importance(bundle.model, bundle.features, importance_type)
    metrics_dir = Path(artifacts_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "importance_type": importance_type,
        "rows": table.to_dict(orient="records"),
    }
    (metrics_dir / "feature_importance.json").write_text(
        to_json_text(report),
        encoding="utf-8",
    )
    return report

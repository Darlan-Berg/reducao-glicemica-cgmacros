from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


def _reject_constant(value: str) -> Any:
    raise ValueError(f"JSON invalido: {value}")


def json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def to_json_text(payload: Any) -> str:
    return json.dumps(
        json_safe(payload),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ) + "\n"


def from_json_text(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_constant)

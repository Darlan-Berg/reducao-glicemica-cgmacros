from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..data.meals import MEAL_TYPE_CATEGORIES
from ..models.json_utils import from_json_text, to_json_text
from .safety import DISCLAIMER

MACRO_KEYS = ("calories", "carbs_g", "protein_g", "fat_g", "fiber_g")
OPPORTUNITY_KEYS = {
    "meal_type",
    "time_window",
    "current",
    "recommended",
    "changes",
    "predicted_iauc_current",
    "predicted_iauc_recommended",
    "predicted_reduction",
    "confidence",
    "safety",
}
CONFIDENCE_LEVELS = {"low", "medium", "high"}
TIME_WINDOW_PATTERN = re.compile(r"^\d{2}:\d{2}-\d{2}:\d{2}$")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_keys(value: Any, keys: set[str] | tuple[str, ...], path: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{path}: esperado objeto")
    missing = set(keys).difference(value)
    if missing:
        raise ValueError(f"{path}: chaves ausentes {sorted(missing)}")


def _require_number(value: Any, path: str, minimum: float | None = None) -> None:
    if not _is_number(value):
        raise ValueError(f"{path}: esperado número finito")
    if minimum is not None and float(value) < minimum:
        raise ValueError(f"{path}: valor abaixo do mínimo {minimum}")


def _require_integer(value: Any, path: str, minimum: int | None = None) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{path}: esperado inteiro")
    if minimum is not None and value < minimum:
        raise ValueError(f"{path}: valor abaixo do mínimo {minimum}")


def _require_string(value: Any, path: str, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{path}: esperado texto")
    if not allow_empty and not value.strip():
        raise ValueError(f"{path}: texto vazio")


def _require_string_list(value: Any, path: str) -> None:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{path}: esperada lista de textos")


def _require_time_window(value: Any, path: str) -> None:
    _require_string(value, path)
    match = TIME_WINDOW_PATTERN.match(value)
    if not match:
        raise ValueError(f"{path}: formato inválido")
    start, end = value.split("-")
    for part in (start, end):
        hour, minute = (int(piece) for piece in part.split(":"))
        if hour > 23 or minute > 59:
            raise ValueError(f"{path}: horário inválido")
    if start >= end:
        raise ValueError(f"{path}: janela de horário inválida")


def describe_changes(current: dict[str, Any], recommended: dict[str, Any], time_shift_min: int) -> list[str]:
    changes: list[str] = []
    current_carbs = float(current["carbs_g"])
    recommended_carbs = float(recommended["carbs_g"])
    if current_carbs > 0 and recommended_carbs < current_carbs - 0.5:
        percent = round((current_carbs - recommended_carbs) / current_carbs * 100.0)
        changes.append(f"reduzir carboidratos em ~{percent}%")
    elif recommended_carbs > current_carbs + 0.5:
        if current_carbs > 0:
            percent = round((recommended_carbs - current_carbs) / current_carbs * 100.0)
            changes.append(f"aumentar carboidratos em ~{percent}%")
        else:
            changes.append(f"aumentar carboidratos para ~{round(recommended_carbs)} g")

    fiber_delta = float(recommended["fiber_g"]) - float(current["fiber_g"])
    if fiber_delta >= 1.0:
        changes.append(f"aumentar fibra em ~{round(fiber_delta)} g")
    protein_delta = float(recommended["protein_g"]) - float(current["protein_g"])
    if protein_delta >= 1.0:
        changes.append(f"aumentar proteína em ~{round(protein_delta)} g")

    shift = int(time_shift_min)
    if shift:
        direction = "antecipar" if shift < 0 else "atrasar"
        changes.append(f"{direction} horário em {abs(shift)} min")
    if not changes:
        changes.append("manter macronutrientes atuais")
    return changes


def confidence_label(confidence: Any) -> str:
    value = float(confidence)
    if value >= 0.9:
        return "high"
    if value >= 0.6:
        return "medium"
    return "low"


def validate_subject_payload(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise ValueError("payload: esperado objeto")
    for key in ("subject", "generated_at", "model", "days", "disclaimer"):
        if key not in payload:
            raise ValueError(f"payload: chave ausente {key}")

    _require_string(payload["subject"], "payload.subject")
    _require_string(payload["generated_at"], "payload.generated_at")
    try:
        datetime.fromisoformat(str(payload["generated_at"]).replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("payload.generated_at: data inválida") from error

    _require_keys(payload["model"], {"iauc_mae", "n_eval", "n_features"}, "payload.model")
    _require_number(payload["model"]["iauc_mae"], "payload.model.iauc_mae", 0.0)
    _require_integer(payload["model"]["n_eval"], "payload.model.n_eval", 1)
    _require_integer(payload["model"]["n_features"], "payload.model.n_features", 1)

    if not isinstance(payload["days"], list):
        raise ValueError("payload.days: esperada lista")
    if len(payload["days"]) != 3:
        raise ValueError("payload.days: esperados exatamente 3 dias")
    for day_index, day in enumerate(payload["days"]):
        day_path = f"payload.days[{day_index}]"
        _require_keys(day, {"day", "opportunities"}, day_path)
        _require_integer(day["day"], f"{day_path}.day", 1)
        if day["day"] != day_index + 1:
            raise ValueError(f"{day_path}.day: dias devem ser 1, 2 e 3")
        opportunities = day["opportunities"]
        if not isinstance(opportunities, list):
            raise ValueError(f"{day_path}.opportunities: esperada lista")
        if not 1 <= len(opportunities) <= 2:
            raise ValueError(f"{day_path}.opportunities: esperadas 1 ou 2 oportunidades")
        for opportunity_index, opportunity in enumerate(opportunities):
            path = f"{day_path}.opportunities[{opportunity_index}]"
            _require_keys(opportunity, OPPORTUNITY_KEYS, path)
            _require_string(opportunity["meal_type"], f"{path}.meal_type")
            if opportunity["meal_type"] not in MEAL_TYPE_CATEGORIES:
                raise ValueError(f"{path}.meal_type: valor não suportado")
            _require_time_window(opportunity["time_window"], f"{path}.time_window")
            for block_name in ("current", "recommended"):
                block_path = f"{path}.{block_name}"
                _require_keys(opportunity[block_name], MACRO_KEYS, block_path)
                for key in MACRO_KEYS:
                    _require_number(opportunity[block_name][key], f"{block_path}.{key}", 0.0)
            _require_string_list(opportunity["changes"], f"{path}.changes")
            for key in (
                "predicted_iauc_current",
                "predicted_iauc_recommended",
                "predicted_reduction",
            ):
                _require_number(opportunity[key], f"{path}.{key}", 0.0)
            reduction = (
                opportunity["predicted_iauc_current"]
                - opportunity["predicted_iauc_recommended"]
            )
            if abs(float(opportunity["predicted_reduction"]) - reduction) > 0.11:
                raise ValueError(f"{path}.predicted_reduction: valor inconsistente")
            _require_string(opportunity["confidence"], f"{path}.confidence")
            if opportunity["confidence"] not in CONFIDENCE_LEVELS:
                raise ValueError(f"{path}.confidence: valor não suportado")
            safety = opportunity["safety"]
            safety_path = f"{path}.safety"
            _require_keys(safety, {"flags", "notes"}, safety_path)
            _require_string_list(safety["flags"], f"{safety_path}.flags")
            _require_string_list(safety["notes"], f"{safety_path}.notes")

    _require_string(payload["disclaimer"], "payload.disclaimer")


def build_subject_payload(
    subject: str,
    days: list[dict[str, Any]],
    bundle: Any,
    metrics: dict[str, Any],
    generated_at: str | None = None,
) -> dict[str, Any]:
    summary = metrics["summary"]
    payload = {
        "subject": str(subject),
        "generated_at": generated_at
        or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "model": {
            "iauc_mae": round(float(summary["mae"]), 1),
            "n_eval": int(summary["n"]),
            "n_features": len(bundle.features),
        },
        "days": [
            {
                "day": int(day["day"]),
                "opportunities": [
                    {
                        "meal_type": str(item["meal_type"]),
                        "time_window": str(item["time_window"]),
                        "current": {
                            key: float(item["current"][key]) for key in MACRO_KEYS
                        },
                        "recommended": {
                            key: float(item["recommended"][key]) for key in MACRO_KEYS
                        },
                        "changes": describe_changes(
                            item["current"],
                            item["recommended"],
                            item["time_shift_min"],
                        ),
                        "predicted_iauc_current": round(
                            float(item["baseline_prediction"]),
                            1,
                        ),
                        "predicted_iauc_recommended": round(
                            float(item["candidate_prediction"]),
                            1,
                        ),
                        "predicted_reduction": round(
                            round(float(item["baseline_prediction"]), 1)
                            - round(float(item["candidate_prediction"]), 1),
                            1,
                        ),
                        "confidence": confidence_label(item["confidence"]),
                        "safety": {
                            "flags": [str(flag) for flag in item["safety"]["flags"]],
                            "notes": [str(note) for note in item["safety"]["notes"]],
                        },
                    }
                    for item in day["opportunities"]
                ],
            }
            for day in days
        ],
        "disclaimer": DISCLAIMER,
    }
    validate_subject_payload(payload)
    return payload


def write_subject_payload(payload: dict[str, Any], path: str | Path) -> None:
    validate_subject_payload(payload)
    text = to_json_text(payload)
    validate_subject_payload(from_json_text(text))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")

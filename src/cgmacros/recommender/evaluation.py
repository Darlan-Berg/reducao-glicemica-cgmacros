from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

import pandas as pd

from ..models.artifacts import predict_with_bundle
from ..models.json_utils import from_json_text, to_json_text
from .ranking import candidate_features, pre_cgm_at, reference_indices
from .safety import assess_candidate_safety, history_tbr_pct

HEURISTICS = {
    "carbs_20": "carbs-20pct",
    "fiber_5": "fiber+5g",
    "protein_5": "protein+5g",
    "time_minus_30": "time-30min",
    "no_change": "no_change",
}


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _round(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


def summarize_records(
    records: list[dict[str, Any]],
    evaluated_groups: int | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "groups": len(records),
        "safe_rate": 0.0,
        "observed_iauc_mae": None,
        "mean_predicted_reduction": None,
        "median_predicted_reduction": None,
        "mean_relative_reduction": None,
        "mean_calorie_deviation_pct": None,
        "mean_changed_groups": None,
        "mean_total_changes": None,
    }
    if evaluated_groups is not None:
        result["evaluated_groups"] = evaluated_groups
        result["eligible_rate"] = (
            round(len(records) / evaluated_groups, 4) if evaluated_groups else 0.0
        )
    if not records:
        return result

    deltas = [float(record["delta"]) for record in records]
    relative = [float(record["delta_pct"]) for record in records]
    calorie_error = [
        abs(float(record["calorie_ratio"]) - 1.0) * 100.0 for record in records
    ]
    changed = [float(record["changed_groups"]) for record in records]
    total = [float(record["total_changes"]) for record in records]
    observed_mae = [
        abs(float(record["observed_iauc"]) - float(record["baseline_prediction"]))
        for record in records
        if record.get("observed_iauc") is not None
    ]
    result.update(
        {
            "safe_rate": round(
                sum(bool(record["safe"]) for record in records) / len(records),
                4,
            ),
            "observed_iauc_mae": _round(_mean(observed_mae), 1),
            "mean_predicted_reduction": _round(_mean(deltas), 1),
            "median_predicted_reduction": _round(statistics.median(deltas), 1),
            "mean_relative_reduction": _round(_mean(relative)),
            "mean_calorie_deviation_pct": _round(_mean(calorie_error), 1),
            "mean_changed_groups": _round(_mean(changed), 2),
            "mean_total_changes": _round(_mean(total), 2),
        }
    )
    return result


def _record(
    subject: str,
    meal_type: str,
    observed_iauc: float | None,
    baseline_prediction: float,
    candidate: pd.Series,
    prediction: float,
    safe: bool,
) -> dict[str, Any]:
    delta = baseline_prediction - prediction
    return {
        "subject": subject,
        "meal_type": meal_type,
        "observed_iauc": observed_iauc,
        "baseline_prediction": baseline_prediction,
        "candidate_prediction": prediction,
        "delta": delta,
        "delta_pct": delta / baseline_prediction if baseline_prediction > 0 else 0.0,
        "calorie_ratio": float(candidate["calorie_ratio"]),
        "changed_groups": int(candidate["changed_groups"]),
        "total_changes": int(candidate["total_changes"]),
        "safe": bool(safe),
    }


def _eligible(record: dict[str, Any], min_delta_pct: float) -> bool:
    return bool(record["safe"]) and float(record["delta_pct"]) >= min_delta_pct


def evaluate_recommender(
    dataset: Any,
    typical: pd.DataFrame,
    candidates: pd.DataFrame,
    ranked: pd.DataFrame,
    bundle: Any,
    cgm: pd.DataFrame | None,
    static: pd.DataFrame | None,
    metrics: dict[str, Any],
    min_delta_pct: float = 0.05,
) -> dict[str, Any]:
    by_type, by_subject = reference_indices(dataset)
    typical_index = typical.set_index(["subject", "meal_type"])
    status_by_subject = (
        static.assign(subject=static["subject"].astype(str))
        .set_index("subject")["diabetes_status"]
        .astype(str)
        .to_dict()
        if static is not None
        else {}
    )

    model_rows = (
        ranked.sort_values("score", ascending=False)
        .drop_duplicates(["subject", "meal_type"])
        if not ranked.empty
        else ranked
    )
    model_records: list[dict[str, Any]] = []
    for _, row in model_rows.iterrows():
        reference = by_type.get(
            (row["subject"], row["meal_type"]),
            by_subject.get(row["subject"]),
        )
        observed = (
            _finite_float(dataset.frame.iloc[reference]["iauc_0_2h"])
            if reference is not None
            else None
        )
        model_records.append(
            {
                "subject": str(row["subject"]),
                "meal_type": str(row["meal_type"]),
                "observed_iauc": observed,
                "baseline_prediction": float(row["baseline_prediction"]),
                "candidate_prediction": float(row["candidate_prediction"]),
                "delta": float(row["delta"]),
                "delta_pct": float(row["delta_pct"]),
                "calorie_ratio": float(row["calorie_ratio"]),
                "changed_groups": int(row["changed_groups"]),
                "total_changes": int(row["total_changes"]),
                "safe": bool(row["safe"]),
            }
        )

    heuristic_records = {name: [] for name in HEURISTICS}
    active = candidates.loc[candidates["kind"].eq("candidate")]
    for (subject, meal_type), group in active.groupby(
        ["subject", "meal_type"],
        sort=False,
    ):
        reference = by_type.get((subject, meal_type), by_subject.get(subject))
        if reference is None or (subject, meal_type) not in typical_index.index:
            continue
        base = typical_index.loc[(subject, meal_type)]
        base_prediction = float(
            predict_with_bundle(
                bundle,
                candidate_features(
                    dataset,
                    reference,
                    str(meal_type),
                    base["carbs_g"],
                    base["protein_g"],
                    base["fat_g"],
                    base["fiber_g"],
                    base["calories"],
                    0,
                    bundle.features,
                    cgm=cgm,
                    subject=str(subject),
                ),
            )[0]
        )
        if base_prediction <= 0:
            continue
        observed = _finite_float(dataset.frame.iloc[reference]["iauc_0_2h"])
        reference_timestamp = pd.Timestamp(dataset.frame.iloc[reference]["timestamp"])
        default_pre_cgm = dataset.X.iloc[reference]["pre_cgm_mean_15"]
        diabetes_status = status_by_subject.get(str(subject), "unknown")

        for name, change_type in HEURISTICS.items():
            matches = group.loc[group["change_type"].eq(change_type)]
            if matches.empty:
                continue
            candidate = matches.iloc[0]
            candidate_timestamp = reference_timestamp + pd.Timedelta(
                minutes=int(candidate["time_shift_min"])
            )
            prediction = float(
                predict_with_bundle(
                    bundle,
                    candidate_features(
                        dataset,
                        reference,
                        str(meal_type),
                        candidate["carbs_g"],
                        candidate["protein_g"],
                        candidate["fat_g"],
                        candidate["fiber_g"],
                        candidate["calories"],
                        candidate["time_shift_min"],
                        bundle.features,
                        cgm=cgm,
                        subject=str(subject),
                    ),
                )[0]
            )
            pre_cgm = (
                pre_cgm_at(cgm, subject, candidate_timestamp)["pre_cgm_mean_15"]
                if cgm is not None
                else default_pre_cgm
            )
            safety = assess_candidate_safety(
                pre_cgm_mean_15=pre_cgm,
                tbr_pct=history_tbr_pct(cgm, subject, candidate_timestamp),
                diabetes_status=diabetes_status,
                current_carbs_g=base["carbs_g"],
                candidate_carbs_g=candidate["carbs_g"],
                calorie_ratio=candidate["calorie_ratio"],
            )
            heuristic_records[name].append(
                _record(
                    str(subject),
                    str(meal_type),
                    observed,
                    base_prediction,
                    candidate,
                    prediction,
                    safety["safe"],
                )
            )

    eligible_records = {
        name: [record for record in records if _eligible(record, min_delta_pct)]
        for name, records in heuristic_records.items()
    }
    strategies = {"model": summarize_records(model_records, len(model_records))}
    strategies.update(
        {
            name: summarize_records(eligible_records[name], len(records))
            for name, records in heuristic_records.items()
        }
    )

    heuristic_names = [name for name in HEURISTICS if name != "no_change"]
    model_keys = {
        (record["subject"], record["meal_type"]) for record in model_records
    }
    matched: dict[str, dict[str, Any]] = {}
    for name in heuristic_names:
        keys = model_keys.intersection(
            {
                (record["subject"], record["meal_type"])
                for record in eligible_records[name]
            }
        )
        matched[name] = {
            "groups": len(keys),
            "model": summarize_records(
                [
                    record
                    for record in model_records
                    if (record["subject"], record["meal_type"]) in keys
                ]
            ),
            "heuristic": summarize_records(
                [
                    record
                    for record in eligible_records[name]
                    if (record["subject"], record["meal_type"]) in keys
                ]
            ),
        }

    def gain(name: str) -> float:
        values = matched[name]
        return (values["model"]["mean_predicted_reduction"] or 0.0) - (
            values["heuristic"]["mean_predicted_reduction"] or 0.0
        )

    best_name = max(
        heuristic_names,
        key=lambda name: matched[name]["heuristic"]["mean_predicted_reduction"]
        or float("-inf"),
    )
    best = matched[best_name]
    comparison = {
        "best_heuristic": best_name,
        "matched_groups": best["groups"],
        "model_mean_predicted_reduction": best["model"]["mean_predicted_reduction"],
        "heuristic_mean_predicted_reduction": best["heuristic"]["mean_predicted_reduction"],
        "mean_predicted_reduction_gain": _round(gain(best_name), 1),
        "mean_relative_reduction_gain": _round(
            (best["model"]["mean_relative_reduction"] or 0.0)
            - (best["heuristic"]["mean_relative_reduction"] or 0.0),
        ),
    }

    return {
        "n_typical_groups": int(typical.groupby(["subject", "meal_type"]).ngroups),
        "n_candidates": int(len(candidates)),
        "n_model_groups": int(len(model_records)),
        "model_info": {
            "iauc_mae": _round(metrics["summary"]["mae"], 1),
            "n_features": len(bundle.features),
        },
        "strategies": strategies,
        "comparison": comparison,
        "limitations": [
            "avaliacao associativa; nao ha contrafactual intervencionista",
            "modelo e heuristicas filtrados por seguranca e reducao minima de 5%",
            "atividade permanece do horario de referencia quando ha deslocamento",
            "sem causalidade e sem ajuste de medicacao",
        ],
    }


def write_evaluation(payload: dict[str, Any], path: str | Path) -> None:
    text = to_json_text(payload)
    from_json_text(text)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")

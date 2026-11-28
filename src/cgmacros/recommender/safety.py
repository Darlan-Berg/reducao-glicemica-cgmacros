from __future__ import annotations

from typing import Any

import pandas as pd

HYPO_MGDL = 70.0
LOW_MGDL = 90.0
TBR_LIMIT_PCT = 4.0
AGGRESSIVE_CARB_REDUCTION_PCT = 0.10
TBR_CARB_REDUCTION_PCT = 0.05
EXTREME_CARB_REDUCTION_PCT = 0.30
EXTREME_CALORIE_RATIO = 0.80
DISCLAIMER = "Estimativa associacional; não é prescrição médica."
MEDICATION_NOTE = "não alterar medicação"


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) else None


def history_tbr_pct(cgm: pd.DataFrame | None, subject: str, timestamp: Any) -> float:
    if cgm is None or cgm.empty:
        return 0.0
    work = cgm.loc[
        cgm["subject"].astype(str).eq(str(subject))
        & pd.to_datetime(cgm["timestamp"]).le(pd.Timestamp(timestamp))
    ]
    if work.empty:
        return 0.0
    work = work.loc[work["cgm_mask"].eq(1)]
    values = work["dexcom"].where(work["cgm_source"].eq("dexcom"), work["libre"]).dropna()
    if values.empty:
        return 0.0
    return float(values.lt(HYPO_MGDL).mean() * 100.0)


def assess_candidate_safety(
    pre_cgm_mean_15: Any,
    tbr_pct: Any,
    diabetes_status: Any,
    current_carbs_g: Any,
    candidate_carbs_g: Any,
    calorie_ratio: Any,
) -> dict[str, Any]:
    flags: list[str] = []
    notes: list[str] = [MEDICATION_NOTE]
    safe = True
    prefer_fiber_protein = False

    pre_cgm = _finite_float(pre_cgm_mean_15)
    tbr = _finite_float(tbr_pct) or 0.0
    current_carbs = _finite_float(current_carbs_g)
    candidate_carbs = _finite_float(candidate_carbs_g)
    ratio = _finite_float(calorie_ratio)
    reduction_pct = 0.0
    if current_carbs and current_carbs > 0 and candidate_carbs is not None:
        reduction_pct = max((current_carbs - candidate_carbs) / current_carbs, 0.0)

    if pre_cgm is not None and pre_cgm < HYPO_MGDL:
        flags.append("hypoglycemia_pre_meal")
        notes.append("CGM pré-refeição <70 mg/dL: não reduzir carboidratos")
        if reduction_pct > 0.0:
            safe = False
    elif pre_cgm is not None and pre_cgm < LOW_MGDL:
        flags.append("low_pre_meal_glucose")
        prefer_fiber_protein = True
        notes.append(
            "CGM pré-refeição 70–90 mg/dL: evitar redução agressiva; priorizar fibra/proteína"
        )
        if reduction_pct > AGGRESSIVE_CARB_REDUCTION_PCT:
            safe = False

    if tbr > TBR_LIMIT_PCT:
        flags.append("high_tbr_history")
        prefer_fiber_protein = True
        notes.append("histórico de TBR >4%: reduzir agressividade")
        if reduction_pct > TBR_CARB_REDUCTION_PCT:
            safe = False

    if str(diabetes_status) == "t2d":
        flags.append("t2d_monitoring")
        notes.append("mudanças alimentares exigem acompanhamento")

    if str(diabetes_status) == "t2d":
        notes.append("não prometer perda de peso")

    if (ratio is not None and ratio < EXTREME_CALORIE_RATIO) or (
        reduction_pct > EXTREME_CARB_REDUCTION_PCT
    ):
        flags.append("extreme_reduction")
        notes.append("evitar dietas extremas")
        safe = False

    return {
        "safe": safe,
        "flags": flags,
        "notes": notes,
        "pre_cgm_mean_15": pre_cgm,
        "tbr_pct": tbr,
        "carb_reduction_pct": reduction_pct,
        "prefer_fiber_protein": prefer_fiber_protein,
    }

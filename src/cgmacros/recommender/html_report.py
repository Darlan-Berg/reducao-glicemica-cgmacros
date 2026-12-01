from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .output import validate_subject_payload

MEAL_LABELS = {
    "breakfast": "Café da manhã",
    "lunch": "Almoço",
    "dinner": "Jantar",
    "snack": "Lanche",
}
CONFIDENCE_LABELS = {
    "low": "Baixa",
    "medium": "Média",
    "high": "Alta",
}
MACRO_ROWS = (
    ("calories", "Calorias", "kcal", 0),
    ("carbs_g", "Carboidratos", "g", 1),
    ("protein_g", "Proteína", "g", 1),
    ("fat_g", "Gordura", "g", 1),
    ("fiber_g", "Fibra", "g", 1),
)


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _format_number(value: Any, decimals: int = 1) -> str:
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def _format_delta(current: Any, recommended: Any, decimals: int = 1) -> str:
    difference = float(recommended) - float(current)
    if abs(difference) < 0.05:
        return "—"
    sign = "+" if difference > 0 else "−"
    return f"{sign}{_format_number(abs(difference), decimals)}"


def _relative_reduction(current: Any, reduction: Any) -> str:
    current_value = float(current)
    if current_value <= 0:
        return ""
    percent = float(reduction) / current_value * 100.0
    return f"{_format_number(percent)}%"


def _bar_width(value: Any, maximum: float) -> float:
    if maximum <= 0:
        return 0.0
    return max(min(float(value) / maximum * 100.0, 100.0), 0.0)


def _macro_table(opportunity: dict[str, Any]) -> str:
    current = opportunity["current"]
    recommended = opportunity["recommended"]
    rows = []
    for key, label, unit, decimals in MACRO_ROWS:
        rows.append(
            "<tr>"
            f"<th scope=\"row\">{_escape(label)}</th>"
            f"<td>{_format_number(current[key], decimals)} {unit}</td>"
            f"<td>{_format_number(recommended[key], decimals)} {unit}</td>"
            f"<td class=\"delta\">{_format_delta(current[key], recommended[key], decimals)} {unit}</td>"
            "</tr>"
        )
    return (
        "<table class=\"macros\">"
        "<caption>Macronutrientes por refeição</caption>"
        "<thead><tr>"
        "<th scope=\"col\">Nutriente</th>"
        "<th scope=\"col\">Atual</th>"
        "<th scope=\"col\">Recomendado</th>"
        "<th scope=\"col\">Mudança</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )


def _changes_list(changes: list[str]) -> str:
    items = "".join(f"<li>{_escape(change)}</li>" for change in changes)
    return f"<ul class=\"changes\">{items}</ul>"


def _iauc_chart(opportunity: dict[str, Any]) -> str:
    current = float(opportunity["predicted_iauc_current"])
    recommended = float(opportunity["predicted_iauc_recommended"])
    reduction = float(opportunity["predicted_reduction"])
    maximum = max(current, recommended, 1.0)
    relative = _relative_reduction(current, reduction)
    relative_text = f" ({_escape(relative)})" if relative else ""
    return (
        "<div class=\"iauc\">"
        "<div class=\"iauc-row\">"
        "<span class=\"iauc-label\">Atual</span>"
        "<span class=\"bar\">"
        f"<span class=\"bar-fill current\" style=\"width:{_bar_width(current, maximum):.1f}%\"></span>"
        "</span>"
        f"<span class=\"iauc-value\">{_format_number(current)}</span>"
        "</div>"
        "<div class=\"iauc-row\">"
        "<span class=\"iauc-label\">Recomendado</span>"
        "<span class=\"bar\">"
        f"<span class=\"bar-fill recommended\" style=\"width:{_bar_width(recommended, maximum):.1f}%\"></span>"
        "</span>"
        f"<span class=\"iauc-value\">{_format_number(recommended)}</span>"
        "</div>"
        f"<p class=\"reduction\">Redução prevista: <strong>{_format_number(reduction)}</strong> "
        f"mg/dL·min{relative_text}</p>"
        "</div>"
    )


def _safety_block(safety: dict[str, Any]) -> str:
    flags = safety.get("flags", [])
    notes = safety.get("notes", [])
    if flags:
        flag_items = "".join(
            f"<li class=\"flag\">{_escape(flag)}</li>" for flag in flags
        )
        flags_html = f"<ul class=\"flags\">{flag_items}</ul>"
    else:
        flags_html = "<p class=\"muted\">Nenhuma flag de segurança.</p>"
    if notes:
        note_items = "".join(f"<li>{_escape(note)}</li>" for note in notes)
        notes_html = f"<ul class=\"notes\">{note_items}</ul>"
    else:
        notes_html = ""
    return (
        "<div class=\"safety\">"
        "<h4>Segurança</h4>"
        f"{flags_html}{notes_html}"
        "</div>"
    )


def _opportunity_card(opportunity: dict[str, Any]) -> str:
    meal_type = str(opportunity["meal_type"])
    meal_label = MEAL_LABELS.get(meal_type, meal_type)
    confidence = str(opportunity["confidence"])
    confidence_label = CONFIDENCE_LABELS.get(confidence, confidence)
    return (
        "<article class=\"card\">"
        "<header class=\"card-header\">"
        f"<div><h3>{_escape(meal_label)}</h3>"
        f"<p class=\"time\">{_escape(opportunity['time_window'])}</p></div>"
        f"<span class=\"badge confidence-{_escape(confidence)}\">Confiança {_escape(confidence_label)}</span>"
        "</header>"
        f"{_changes_list(opportunity['changes'])}"
        f"{_macro_table(opportunity)}"
        f"{_iauc_chart(opportunity)}"
        f"{_safety_block(opportunity['safety'])}"
        "</article>"
    )


def _day_section(day: dict[str, Any]) -> str:
    cards = "".join(_opportunity_card(item) for item in day["opportunities"])
    return (
        "<section class=\"day\">"
        f"<h2>Dia {_escape(day['day'])}</h2>"
        f"<div class=\"cards\">{cards}</div>"
        "</section>"
    )


def render_subject_html(payload: dict[str, Any]) -> str:
    validate_subject_payload(payload)
    model = payload["model"]
    days = "".join(_day_section(day) for day in payload["days"])
    subject = _escape(payload["subject"])
    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"pt-BR\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>Plano de 3 dias — participante {subject}</title>\n"
        "<style>\n"
        ":root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--ink:#1f2933;"
        "--muted:#5f6b7a;--line:#d9dee5;--accent:#2563eb;--good:#15803d;"
        "--warn:#b45309;--bad:#b91c1c;}\n"
        "@media (prefers-color-scheme:dark){:root{--bg:#111827;--card:#1f2937;"
        "--ink:#f3f4f6;--muted:#9ca3af;--line:#374151;--accent:#60a5fa;"
        "--good:#4ade80;--warn:#fbbf24;--bad:#f87171;}}\n"
        "*{box-sizing:border-box}\n"
        "body{margin:0;padding:24px;background:var(--bg);color:var(--ink);"
        "font-family:system-ui,-apple-system,\"Segoe UI\",Roboto,sans-serif;"
        "line-height:1.5}\n"
        "main{max-width:1100px;margin:0 auto}\n"
        "h1{font-size:1.7rem;margin:0 0 4px}\n"
        "h2{font-size:1.3rem;margin:32px 0 12px;border-bottom:2px solid var(--line);"
        "padding-bottom:6px}\n"
        "h3{font-size:1.1rem;margin:0}\n"
        "h4{font-size:.95rem;margin:16px 0 6px;color:var(--muted);"
        "text-transform:uppercase;letter-spacing:.04em}\n"
        ".meta{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0 8px;"
        "color:var(--muted);font-size:.9rem}\n"
        ".meta span{background:var(--card);border:1px solid var(--line);"
        "border-radius:999px;padding:4px 10px}\n"
        ".cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));"
        "gap:16px}\n"
        ".card{background:var(--card);border:1px solid var(--line);border-radius:12px;"
        "padding:16px;box-shadow:0 1px 2px rgba(0,0,0,.05)}\n"
        ".card-header{display:flex;justify-content:space-between;align-items:flex-start;"
        "gap:12px;margin-bottom:8px}\n"
        ".time{margin:2px 0 0;color:var(--muted);font-size:.9rem}\n"
        ".badge{white-space:nowrap;border-radius:999px;padding:4px 10px;"
        "font-size:.78rem;font-weight:600;border:1px solid var(--line)}\n"
        ".confidence-high{color:var(--good);border-color:var(--good)}\n"
        ".confidence-medium{color:var(--warn);border-color:var(--warn)}\n"
        ".confidence-low{color:var(--bad);border-color:var(--bad)}\n"
        ".changes{margin:8px 0;padding-left:20px}\n"
        ".changes li{margin:2px 0}\n"
        "table.macros{width:100%;border-collapse:collapse;margin:12px 0;"
        "font-size:.9rem}\n"
        "table.macros caption{caption-side:top;text-align:left;color:var(--muted);"
        "font-size:.85rem;padding-bottom:4px}\n"
        "table.macros th,table.macros td{padding:6px 8px;border-bottom:1px solid var(--line);"
        "text-align:right}\n"
        "table.macros thead th{font-size:.78rem;text-transform:uppercase;"
        "letter-spacing:.03em;color:var(--muted)}\n"
        "table.macros th[scope=row]{text-align:left;font-weight:500}\n"
        "table.macros td.delta{color:var(--accent);font-weight:600}\n"
        ".iauc{margin:12px 0}\n"
        ".iauc-row{display:grid;grid-template-columns:90px 1fr 90px;align-items:center;"
        "gap:8px;margin:4px 0;font-size:.85rem}\n"
        ".iauc-label{color:var(--muted)}\n"
        ".iauc-value{text-align:right;font-variant-numeric:tabular-nums}\n"
        ".bar{display:block;height:12px;background:var(--line);border-radius:999px;"
        "overflow:hidden}\n"
        ".bar-fill{display:block;height:100%;border-radius:999px}\n"
        ".bar-fill.current{background:var(--muted)}\n"
        ".bar-fill.recommended{background:var(--accent)}\n"
        ".reduction{margin:8px 0 0;color:var(--good)}\n"
        ".safety{margin-top:12px;padding-top:8px;border-top:1px dashed var(--line)}\n"
        ".flags{display:flex;flex-wrap:wrap;gap:6px;list-style:none;margin:0;padding:0}\n"
        ".flags .flag{background:var(--bad);color:#fff;border-radius:999px;"
        "padding:2px 8px;font-size:.75rem;font-weight:600}\n"
        ".notes{margin:8px 0 0;padding-left:20px;font-size:.85rem;color:var(--muted)}\n"
        ".muted{color:var(--muted);font-size:.85rem}\n"
        "footer{margin-top:32px;padding-top:12px;border-top:1px solid var(--line);"
        "color:var(--muted);font-size:.85rem}\n"
        "@media print{body{background:#fff;color:#000;padding:0}"
        ".card{box-shadow:none;break-inside:avoid}}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "<main>\n"
        "<header>\n"
        f"<h1>Plano de 3 dias — participante {subject}</h1>\n"
        f"<p class=\"muted\">Gerado em {_escape(payload['generated_at'])}</p>\n"
        "<div class=\"meta\">\n"
        f"<span>MAE: {_format_number(model['iauc_mae'])} mg/dL·min</span>\n"
        f"<span>Avaliação: {_escape(model['n_eval'])} refeições</span>\n"
        f"<span>Features: {_escape(model['n_features'])}</span>\n"
        "</div>\n"
        "</header>\n"
        f"{days}\n"
        f"<footer>{_escape(payload['disclaimer'])}</footer>\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


def write_subject_html(payload: dict[str, Any], path: str | Path) -> Path:
    validate_subject_payload(payload)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_subject_html(payload), encoding="utf-8")
    return destination

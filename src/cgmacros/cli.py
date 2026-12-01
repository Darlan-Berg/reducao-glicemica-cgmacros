from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .config import configure_runtime
from .models.json_utils import from_json_text, to_json_text
from .pipelines.prepare import prepare
from .pipelines.recommend import build_subject_plan
from .pipelines.report import save_error_analysis, save_feature_importance
from .pipelines.train_meal import run_ablation
from .recommender import validate_subject_payload, write_subject_html


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cgmacros",
        description="Pipeline do recomendador CGMacros",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Processar os participantes e salvar os artefatos",
    )
    prepare_parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Diretorio com os CSVs CGMacros",
    )
    prepare_parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Diretorio de artefatos",
    )

    train_parser = subparsers.add_parser(
        "train-meal",
        help="Treinar o modelo de refeicao e salvar os artefatos",
    )
    train_parser.add_argument(
        "--artifacts",
        required=True,
        type=Path,
        help="Diretorio de artefatos",
    )

    demo_parser = subparsers.add_parser(
        "demo",
        help="Imprimir um plano de 3 dias para um participante",
    )
    demo_parser.add_argument(
        "--subject",
        required=True,
        help="Identificador do participante",
    )
    demo_parser.add_argument(
        "--artifacts",
        required=True,
        type=Path,
        help="Diretorio de artefatos",
    )
    output_group = demo_parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--json",
        action="store_true",
        help="Imprimir o plano como JSON valido",
    )
    output_group.add_argument(
        "--html",
        type=Path,
        metavar="ARQUIVO",
        help="Salvar o plano como relatorio HTML autocontido",
    )

    return parser


def format_plan(payload: dict[str, Any]) -> str:
    model = payload["model"]
    lines = [
        f"Plano para participante {payload['subject']}:",
        f"modelo: MAE {model['iauc_mae']:.1f}, n_eval {model['n_eval']}, "
        f"{model['n_features']} features",
    ]
    for day in payload["days"]:
        lines.append(f"Dia {day['day']}")
        for opportunity in day["opportunities"]:
            changes = "; ".join(opportunity["changes"])
            flags = opportunity["safety"]["flags"]
            safety = f" | seguranca: {', '.join(flags)}" if flags else ""
            lines.append(
                f"  - {opportunity['meal_type']} {opportunity['time_window']} | "
                f"{changes} | reducao estimada "
                f"{opportunity['predicted_reduction']:.1f} | "
                f"confianca {opportunity['confidence']}{safety}"
            )
    lines.append(str(payload["disclaimer"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_runtime()

    if args.command == "prepare":
        try:
            report = prepare(args.data_root, args.out)
        except (FileNotFoundError, KeyError, ValueError, OSError) as error:
            print(f"erro: {error}", file=sys.stderr)
            return 1

        counts = report["counts"]
        print(
            f"prepare concluido: {counts['participants']} participantes, "
            f"{counts['meals']} refeicoes, {counts['meals_with_targets']} alvos; "
            f"artefatos em {args.out / 'processed'}"
        )
        return 0

    if args.command == "train-meal":
        try:
            ablation = run_ablation(args.artifacts)
            save_feature_importance(args.artifacts)
            save_error_analysis(args.artifacts)
        except (FileNotFoundError, KeyError, ValueError, OSError) as error:
            print(f"erro: {error}", file=sys.stderr)
            return 1

        selected = str(ablation["selected"])
        mae = float(ablation[selected]["summary"]["mae"])
        print(
            f"treino concluido: variante {selected}, MAE {mae:.1f}; "
            f"artefatos em {args.artifacts}"
        )
        return 0

    if args.command == "demo":
        try:
            payload = build_subject_plan(args.artifacts, args.subject)
        except (FileNotFoundError, KeyError, ValueError, OSError) as error:
            print(f"erro: {error}", file=sys.stderr)
            return 1

        try:
            if args.json:
                text = to_json_text(payload)
                decoded = from_json_text(text)
                validate_subject_payload(decoded)
                if decoded != payload:
                    raise ValueError("JSON gerado nao corresponde ao payload")
                sys.stdout.write(text)
            elif args.html:
                destination = write_subject_html(payload, args.html)
                print(f"relatorio html salvo em {destination}")
            else:
                print(format_plan(payload))
        except (ValueError, OSError) as error:
            print(f"erro: {error}", file=sys.stderr)
            return 1
        return 0

    return 2

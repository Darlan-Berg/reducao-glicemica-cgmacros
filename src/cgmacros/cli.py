from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import configure_runtime
from .pipelines.prepare import prepare
from .pipelines.report import save_error_analysis, save_feature_importance
from .pipelines.train_meal import run_ablation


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

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_runtime()

    if args.command == "prepare":
        try:
            report = prepare(args.data_root, args.out)
        except (FileNotFoundError, KeyError, ValueError) as error:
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

    return 2

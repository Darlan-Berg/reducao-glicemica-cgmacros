from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import configure_runtime
from .pipelines.prepare import prepare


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

    return 2

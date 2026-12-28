"""Command line: ``crisprf run config.yaml`` and ``crisprf --version``."""

from __future__ import annotations

import argparse
import sys

from ._version import __version__


def main(argv=None) -> int:
    """Entry point for the ``crisprf`` console script."""
    parser = argparse.ArgumentParser(
        prog="crisprf",
        description="CRISP-RF: sparse Radon filtering of Ps receiver functions.",
    )
    parser.add_argument("--version", action="version", version=f"crisprf {__version__}")
    sub = parser.add_subparsers(dest="command")
    run_parser = sub.add_parser("run", help="run the chain from a YAML or JSON config")
    run_parser.add_argument("config", help="path to config.yaml or config.json")
    run_parser.add_argument(
        "--crust",
        default=None,
        help=(
            "JSON object with H, Vp, Vs (and optional target) for the "
            "predicted-phase lines in the receiver-function figure; without "
            "it the figure draws no predicted lines"
        ),
    )
    args = parser.parse_args(argv)

    if args.command == "run":
        from .pipeline import run

        result = run(args.config, crust=args.crust)
        print(f"receiver functions: {result.rf_path}")
        print(f"filtered:           {result.filtered_path}")
        print(f"parameters:         {result.params_path}")
        for key, path in result.figures.items():
            print(f"figure {key}: {path}")
        if result.rejected:
            print(f"rejected events: {len(result.rejected)} (see the parameter record)")
        if result.failures:
            print(f"failed downloads: {len(result.failures)} (see the parameter record)")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())

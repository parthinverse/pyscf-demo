"""Command-line entry point for the PySCF environment and calculation demo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .calculations import PRESETS, MethodName, resolve_molecule, run_calculation
from .checks import EnvironmentReport, verify_environment
from .errors import DemoError, EnvironmentCheckError
from .formatting import (
    build_json_payload,
    format_calculation_text,
    format_environment_text,
    format_json,
    should_use_color,
)


def _add_output_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format written to stdout (default: text).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to also write structured JSON results.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI status colors in text output.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print full Python tracebacks on unexpected or runtime errors.",
    )


def _add_calculation_flags(parser: argparse.ArgumentParser) -> None:
    geom_group = parser.add_mutually_exclusive_group()
    geom_group.add_argument(
        "--molecule",
        choices=sorted(PRESETS),
        default="h2o",
        help="Built-in molecule preset (default: h2o).",
    )
    geom_group.add_argument(
        "--xyz",
        type=Path,
        default=None,
        help="Path to a standard XYZ coordinate file (overrides --molecule).",
    )
    parser.add_argument(
        "--method",
        choices=("rhf", "rks", "mp2"),
        default="rhf",
        help="Electronic structure method (default: rhf).",
    )
    parser.add_argument(
        "--basis",
        default="sto-3g",
        help="Gaussian basis set name (default: sto-3g).",
    )
    parser.add_argument(
        "--xc",
        default="b3lyp",
        help="Exchange-correlation functional for --method rks (default: b3lyp).",
    )
    parser.add_argument(
        "--charge",
        type=int,
        default=0,
        help="Total molecular charge (default: 0).",
    )
    parser.add_argument(
        "--spin",
        type=int,
        default=0,
        help="Number of unpaired electrons, 2S (default: 0 for singlet).",
    )
    parser.add_argument(
        "--max-cycle",
        type=int,
        default=50,
        help="Maximum SCF iterations (default: 50).",
    )
    parser.add_argument(
        "--conv-tol",
        type=float,
        default=1e-9,
        help="SCF convergence tolerance in Hartree (default: 1e-9).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with ``demo``, ``verify``, and ``run``."""
    parser = argparse.ArgumentParser(
        prog="pyscf-demo",
        description=(
            "Verify a scientific Python / PySCF environment, run a baseline "
            "quantum chemistry calculation, and emit structured results."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_parser = subparsers.add_parser(
        "verify",
        help="Verify Python, NumPy, SciPy, BLAS/LAPACK, PySCF, and libcint.",
    )
    _add_output_flags(verify_parser)

    run_parser = subparsers.add_parser(
        "run",
        help="Run a single-point RHF, RKS (DFT), or MP2 calculation.",
    )
    _add_calculation_flags(run_parser)
    run_parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="Skip environment verification before running the calculation.",
    )
    _add_output_flags(run_parser)

    demo_parser = subparsers.add_parser(
        "demo",
        help="Run full environment verification followed by a demo calculation.",
    )
    _add_calculation_flags(demo_parser)
    _add_output_flags(demo_parser)

    return parser


def _write_json_file(path: Path, payload_text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload_text + "\n", encoding="utf-8")
    except OSError as exc:
        raise DemoError(
            f"Could not write JSON output to '{path}': {exc}",
            hint="Verify the destination directory is writable and not a directory path.",
        ) from exc


def _emit_report(
    *,
    args: argparse.Namespace,
    command: str,
    environment: EnvironmentReport | None,
    calculation: object | None,
) -> None:
    payload = build_json_payload(
        command=command,
        environment=environment,
        calculation=calculation,  # type: ignore[arg-type]
    )
    json_text = format_json(payload)

    if args.json_out is not None:
        _write_json_file(args.json_out, json_text)

    if args.format == "json":
        print(json_text)
    else:
        use_color = should_use_color(args.no_color)
        sections: list[str] = []
        if environment is not None:
            sections.append(format_environment_text(environment, use_color=use_color))
        if calculation is not None:
            sections.append(format_calculation_text(calculation))  # type: ignore[arg-type]
        if args.json_out is not None:
            sections.append(f"Saved JSON report to: {args.json_out}")
        print("\n\n".join(sections))


def _execute(args: argparse.Namespace) -> int:
    command: str = args.command
    environment: EnvironmentReport | None = None

    if command in ("verify", "demo") or (command == "run" and not args.skip_checks):
        environment = verify_environment()
        if not environment.passed:
            # Emit the detailed report even on failure so CI logs show what broke.
            _emit_report(
                args=args,
                command=command,
                environment=environment,
                calculation=None,
            )
            failed_names = ", ".join(
                item.name for item in environment.checks if item.status == "fail"
            )
            print(
                f"error: scientific environment check failed ({failed_names}).",
                file=sys.stderr,
            )
            print(
                "hint:  install required dependencies with `pip install -r requirements.txt`.",
                file=sys.stderr,
            )
            return EnvironmentCheckError.exit_code

    if command == "verify":
        _emit_report(
            args=args,
            command=command,
            environment=environment,
            calculation=None,
        )
        return 0

    method: MethodName = args.method
    spec = resolve_molecule(
        molecule=None if args.xyz is not None else args.molecule,
        xyz_path=args.xyz,
        charge=args.charge,
        spin=args.spin,
    )
    calculation = run_calculation(
        spec,
        method=method,
        basis=args.basis,
        xc_functional=args.xc,
        max_cycle=args.max_cycle,
        conv_tol=args.conv_tol,
    )
    _emit_report(
        args=args,
        command=command,
        environment=environment,
        calculation=calculation,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, execute the requested command, and return exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return _execute(args)
    except DemoError as exc:
        if args.debug:
            raise
        print(f"error: {exc.message}", file=sys.stderr)
        if exc.hint:
            print(f"hint:  {exc.hint}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("error: interrupted by user", file=sys.stderr)
        return 130
    except Exception as exc:
        if args.debug:
            raise
        print(
            f"error: unexpected {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        print("hint:  re-run with --debug to see the full traceback.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

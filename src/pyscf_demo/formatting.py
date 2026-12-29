"""Human-readable and JSON output formatters for demo reports."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any

from . import __version__
from .calculations import CalculationResult
from .checks import CheckStatus, EnvironmentReport

SCHEMA_VERSION = "1.0"

_ANSI_RESET = "\033[0m"
_STATUS_COLOR = {
    "pass": "\033[32m",
    "warn": "\033[33m",
    "fail": "\033[31m",
}
_STATUS_LABEL = {
    "pass": "PASS",
    "warn": "WARN",
    "fail": "FAIL",
}


def should_use_color(no_color: bool = False) -> bool:
    """Enable ANSI color only on interactive terminals unless disabled."""
    if no_color or os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def _tag(status: CheckStatus, use_color: bool) -> str:
    label = _STATUS_LABEL[status]
    if not use_color:
        return f"[{label}]"
    return f"{_STATUS_COLOR[status]}[{label}]{_ANSI_RESET}"


def format_environment_text(report: EnvironmentReport, *, use_color: bool = False) -> str:
    """Render environment verification checks as a compact, aligned table."""
    lines = [
        "Environment Check",
        "-" * 60,
        f"  Platform : {report.platform} | {report.cpu_count} CPU(s)",
    ]
    for item in report.checks:
        lines.append(f"  {_tag(item.status, use_color)} {item.name:<14} {item.detail}")
        if item.hint and item.status != "pass":
            lines.append(f"         hint: {item.hint}")

    overall = "READY" if report.passed else "FAILED"
    summary_parts = [f"{overall}"]
    if report.warnings:
        summary_parts.append(f"{report.warnings} warning(s)")
    if report.failures:
        summary_parts.append(f"{report.failures} failure(s)")
    lines.append(f"  Result   : {', '.join(summary_parts)}")
    return "\n".join(lines)


def format_calculation_text(result: CalculationResult) -> str:
    """Render single-point calculation observables with consistent atomic units."""
    method_label = (
        f"{result.method} ({result.xc_functional})"
        if result.xc_functional
        else result.method
    )
    lines = [
        "Calculation Summary",
        "-" * 60,
        f"  Molecule          : {result.molecule} ({result.formula}), "
        f"{result.atoms} atoms, {result.electrons} electrons",
        f"  State             : charge={result.charge}, spin(2S)={result.spin}, "
        f"{result.basis_functions} basis functions",
        f"  Level of theory   : {method_label} / {result.basis}",
        f"  SCF convergence   : {'converged' if result.converged else 'NOT converged'} "
        f"in {result.scf_cycles} cycles (tol={result.conv_tol:.1e} Eh)",
        f"  Nuclear repulsion : {result.nuclear_repulsion_eh: .8f} Eh",
        f"  SCF energy        : {result.scf_energy_eh: .8f} Eh",
    ]
    if result.correlation_energy_eh is not None:
        lines.append(f"  MP2 correlation   : {result.correlation_energy_eh: .8f} Eh")
    lines.extend(
        [
            f"  Total energy      : {result.total_energy_eh: .8f} Eh "
            f"({result.total_energy_ev: .4f} eV)",
        ]
    )

    if result.homo_eh is not None and result.lumo_eh is not None:
        lines.append(
            f"  Frontier orbitals : HOMO={result.homo_eh: .6f} Eh | "
            f"LUMO={result.lumo_eh: .6f} Eh | gap={result.homo_lumo_gap_ev:.4f} eV"
        )
    elif result.homo_eh is not None:
        lines.append(f"  Frontier orbitals : HOMO={result.homo_eh: .6f} Eh | LUMO=none (minimal basis)")

    ref_note = " (RHF ref)" if result.method == "MP2" else ""
    dx, dy, dz = result.dipole_debye
    lines.append(
        f"  Dipole moment     : {result.dipole_magnitude_debye:.4f} D "
        f"(x={dx:+.4f}, y={dy:+.4f}, z={dz:+.4f}){ref_note}"
    )

    charge_tokens = [
        f"{item['element']}{item['index']}={item['charge']:+.4f}"
        for item in result.mulliken_charges
    ]
    lines.append(
        f"  Mulliken charges  : {', '.join(charge_tokens)} "
        f"(sum={result.mulliken_charge_sum:+.2e}){ref_note}"
    )
    lines.append(f"  Runtime           : {result.runtime_seconds:.4f} s")
    return "\n".join(lines)


def build_json_payload(
    *,
    command: str,
    environment: EnvironmentReport | None = None,
    calculation: CalculationResult | None = None,
) -> dict[str, Any]:
    """Assemble the versioned JSON payload written to stdout or ``--json-out``."""
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "pyscf-cli-demo",
        "tool_version": __version__,
        "command": command,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if environment is not None:
        payload["environment"] = environment.to_dict()
    if calculation is not None:
        payload["calculation"] = calculation.to_dict()
    return payload


def format_json(payload: dict[str, Any]) -> str:
    """Serialize a structured report payload with stable indentation."""
    return json.dumps(payload, indent=2, sort_keys=False)

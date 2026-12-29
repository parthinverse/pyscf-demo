"""Molecule presets, XYZ parsing, and single-point PySCF calculations.

All coordinates are handled in Angstrom and converted internally by PySCF.
Energies are reported primarily in Hartree (Eh) alongside electron-volts (eV)
because Eh is the native atomic unit for quantum chemistry comparisons while
eV is often easier to sanity-check for orbital gaps.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .errors import CalculationError, EnvironmentCheckError, GeometryError

HARTREE_TO_EV = 27.211386245988
MethodName = Literal["rhf", "rks", "mp2"]


@dataclass(frozen=True)
class MoleculeSpec:
    """Validated molecular geometry and electronic state definition."""

    name: str
    atom: str
    charge: int = 0
    spin: int = 0  # Number of unpaired electrons (2S), PySCF convention.
    description: str = ""


# Reference geometries in Angstrom chosen for quick single-point verification.
PRESETS: dict[str, MoleculeSpec] = {
    "h2": MoleculeSpec(
        name="h2",
        atom="H 0.0000 0.0000 0.0000; H 0.0000 0.0000 0.7400",
        description="Hydrogen dimer (r = 0.74 A)",
    ),
    "h2o": MoleculeSpec(
        name="h2o",
        atom=(
            "O  0.0000  0.0000  0.1173; "
            "H  0.0000  0.7572 -0.4692; "
            "H  0.0000 -0.7572 -0.4692"
        ),
        description="Water molecule (near equilibrium geometry)",
    ),
    "lih": MoleculeSpec(
        name="lih",
        atom="Li 0.0000 0.0000 0.0000; H 0.0000 0.0000 1.5950",
        description="Lithium hydride (r = 1.595 A)",
    ),
    "ch4": MoleculeSpec(
        name="ch4",
        atom=(
            "C  0.0000  0.0000  0.0000; "
            "H  0.6291  0.6291  0.6291; "
            "H -0.6291 -0.6291  0.6291; "
            "H -0.6291  0.6291 -0.6291; "
            "H  0.6291 -0.6291 -0.6291"
        ),
        description="Tetrahedral methane",
    ),
}


@dataclass(frozen=True)
class CalculationResult:
    """Structured observables extracted from a completed single-point run."""

    molecule: str
    formula: str
    method: str
    xc_functional: str | None
    basis: str
    charge: int
    spin: int
    electrons: int
    atoms: int
    basis_functions: int
    converged: bool
    scf_cycles: int
    conv_tol: float
    nuclear_repulsion_eh: float
    scf_energy_eh: float
    correlation_energy_eh: float | None
    total_energy_eh: float
    total_energy_ev: float
    homo_eh: float | None
    lumo_eh: float | None
    homo_lumo_gap_ev: float | None
    dipole_debye: tuple[float, float, float]
    dipole_magnitude_debye: float
    mulliken_charges: list[dict[str, Any]]
    mulliken_charge_sum: float
    runtime_seconds: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dipole_debye"] = list(self.dipole_debye)
        return payload


def parse_xyz_file(path: Path) -> tuple[str, str]:
    """Parse a standard XYZ coordinate file into a PySCF atom string.

    Returns ``(atom_string, comment_line)``. Rejects empty files, mismatched
    atom counts, non-numeric coordinates, and non-finite floats early so users
    get line-numbered feedback instead of a deep PySCF parsing error.
    """
    if not path.exists():
        raise GeometryError(
            f"XYZ file not found: {path}",
            hint="Pass an existing .xyz file or use --molecule h2o|h2|lih|ch4.",
        )
    if not path.is_file():
        raise GeometryError(f"XYZ path is not a regular file: {path}")

    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise GeometryError(f"Could not read XYZ file '{path}': {exc}") from exc

    if len(raw_lines) < 3:
        raise GeometryError(
            f"XYZ file '{path}' is too short ({len(raw_lines)} lines).",
            hint="Expected: atom count on line 1, comment on line 2, coordinates from line 3.",
        )

    try:
        expected_atoms = int(raw_lines[0].strip())
    except ValueError as exc:
        raise GeometryError(
            f"Line 1 of '{path}' must be an integer atom count, got {raw_lines[0]!r}."
        ) from exc

    if expected_atoms <= 0:
        raise GeometryError(
            f"Atom count in '{path}' must be positive, got {expected_atoms}."
        )

    comment = raw_lines[1].strip()
    coord_lines = [line.strip() for line in raw_lines[2:] if line.strip()]
    if len(coord_lines) < expected_atoms:
        raise GeometryError(
            f"XYZ file '{path}' declares {expected_atoms} atoms "
            f"but contains only {len(coord_lines)} coordinate lines."
        )

    parsed_atoms: list[str] = []
    for offset, line in enumerate(coord_lines[:expected_atoms], start=3):
        parts = line.split()
        if len(parts) < 4:
            raise GeometryError(
                f"Malformed coordinate on line {offset} of '{path}': {line!r}.",
                hint="Each atom line must contain: <Element> <x> <y> <z>.",
            )
        symbol = parts[0]
        if not symbol.isalpha():
            raise GeometryError(
                f"Invalid element symbol {symbol!r} on line {offset} of '{path}'."
            )
        try:
            coords = [float(parts[1]), float(parts[2]), float(parts[3])]
        except ValueError as exc:
            raise GeometryError(
                f"Non-numeric coordinate on line {offset} of '{path}': {line!r}."
            ) from exc
        if not all(math.isfinite(val) for val in coords):
            raise GeometryError(
                f"Non-finite coordinate (NaN/Inf) on line {offset} of '{path}'."
            )
        parsed_atoms.append(f"{symbol} {coords[0]:.8f} {coords[1]:.8f} {coords[2]:.8f}")

    return "; ".join(parsed_atoms), comment


def resolve_molecule(
    *,
    molecule: str | None,
    xyz_path: Path | None,
    charge: int,
    spin: int,
) -> MoleculeSpec:
    """Resolve either a built-in preset or an external XYZ file."""
    if xyz_path is not None:
        atom, comment = parse_xyz_file(xyz_path)
        return MoleculeSpec(
            name=xyz_path.stem,
            atom=atom,
            charge=charge,
            spin=spin,
            description=comment or f"Loaded from {xyz_path}",
        )

    key = (molecule or "h2o").lower()
    if key not in PRESETS:
        choices = ", ".join(sorted(PRESETS))
        raise GeometryError(
            f"Unknown molecule preset {molecule!r}.",
            hint=f"Choose one of: {choices} (or supply --xyz <file>).",
        )
    preset = PRESETS[key]
    return MoleculeSpec(
        name=preset.name,
        atom=preset.atom,
        charge=charge,
        spin=spin,
        description=preset.description,
    )


def _format_formula(symbols: list[str]) -> str:
    """Format a compact Hill-style formula (C, H, then alphabetical)."""
    counts = Counter(symbols)
    ordered: list[str] = []
    if "C" in counts:
        ordered.append("C")
        if "H" in counts:
            ordered.append("H")
    for sym in sorted(counts):
        if sym not in ordered:
            ordered.append(sym)
    return "".join(f"{sym}{counts[sym] if counts[sym] > 1 else ''}" for sym in ordered)


def _frontier_orbitals(mo_energy: Any, mo_occ: Any) -> tuple[float | None, float | None, float | None]:
    """Extract HOMO, LUMO (Eh), and gap (eV) from orbital energies and occupations."""
    occupied_idx = [i for i, occ in enumerate(mo_occ) if occ > 1e-6]
    virtual_idx = [i for i, occ in enumerate(mo_occ) if occ <= 1e-6]
    homo = float(mo_energy[occupied_idx[-1]]) if occupied_idx else None
    lumo = float(mo_energy[virtual_idx[0]]) if virtual_idx else None
    gap_ev = (lumo - homo) * HARTREE_TO_EV if homo is not None and lumo is not None else None
    return homo, lumo, gap_ev


def _build_molecule(spec: MoleculeSpec, basis: str) -> Any:
    """Build and validate a PySCF ``gto.Mole`` object."""
    try:
        from pyscf import gto
    except Exception as exc:
        raise EnvironmentCheckError(
            f"PySCF is not available: {type(exc).__name__}: {exc}",
            hint="Run `pyscf-demo verify` or install dependencies via `pip install -r requirements.txt`.",
        ) from exc

    if spec.spin < 0:
        raise GeometryError(
            f"Spin (unpaired electrons, 2S) cannot be negative; got {spec.spin}."
        )

    mol = gto.Mole()
    mol.atom = spec.atom
    mol.basis = basis
    mol.charge = spec.charge
    mol.spin = spec.spin
    mol.unit = "Angstrom"
    mol.verbose = 0

    try:
        mol.build()
    except Exception as exc:
        raise GeometryError(
            f"PySCF rejected molecule '{spec.name}' with basis '{basis}': {exc}",
            hint=(
                "Check element symbols, basis name (e.g. sto-3g, 6-31g, def2-svp), "
                "and that charge/spin match the electron parity."
            ),
        ) from exc

    return mol


def run_calculation(
    spec: MoleculeSpec,
    *,
    method: MethodName = "rhf",
    basis: str = "sto-3g",
    xc_functional: str = "b3lyp",
    max_cycle: int = 50,
    conv_tol: float = 1e-9,
) -> CalculationResult:
    """Execute a restricted single-point calculation and extract observables.

    Parameters
    ----------
    spec:
        Molecular geometry, charge, and spin multiplicity (PySCF ``2S``).
    method:
        ``"rhf"`` (Hartree-Fock), ``"rks"`` (Kohn-Sham DFT), or ``"mp2"``
        (RHF followed by second-order Moller-Plesset correlation).
    basis:
        Gaussian basis set name understood by PySCF (e.g. ``sto-3g``, ``6-31g``).
    xc_functional:
        Exchange-correlation functional used when ``method == "rks"``.
    max_cycle:
        Maximum SCF iterations before declaring non-convergence.
    conv_tol:
        SCF energy convergence tolerance in Hartree (default ``1e-9`` Eh).
    """
    if method not in ("rhf", "rks", "mp2"):
        raise CalculationError(
            f"Unsupported method {method!r}.",
            hint="Supported methods: rhf, rks, mp2.",
        )
    if max_cycle < 1:
        raise CalculationError(f"max_cycle must be >= 1, got {max_cycle}.")
    if conv_tol <= 0:
        raise CalculationError(f"conv_tol must be positive, got {conv_tol}.")

    mol = _build_molecule(spec, basis)

    if mol.spin != 0:
        raise GeometryError(
            f"Method '{method}' is restricted and requires a closed-shell singlet "
            f"(spin=0), but '{spec.name}' has spin={mol.spin} ({mol.nelectron} electrons).",
            hint="Use --spin 0 for closed-shell systems or adjust --charge to even electron count.",
        )

    try:
        import numpy as np
        from pyscf import dft, mp, scf
    except Exception as exc:
        raise EnvironmentCheckError(
            f"Failed to import required scientific dependencies: {type(exc).__name__}: {exc}",
            hint="Run `pyscf-demo verify` or install dependencies via `pip install -r requirements.txt`.",
        ) from exc

    start = time.perf_counter()

    if method == "rks":
        mf = dft.RKS(mol)
        mf.xc = xc_functional
        used_xc: str | None = xc_functional
    else:
        mf = scf.RHF(mol)
        used_xc = None

    mf.max_cycle = max_cycle
    mf.conv_tol = conv_tol
    mf.verbose = 0

    # Track exact iteration count via callback instead of scraping stdout.
    iteration_count = 0

    def _count_cycle(_envs: dict[str, Any]) -> None:
        nonlocal iteration_count
        iteration_count += 1

    mf.callback = _count_cycle

    try:
        scf_energy = float(mf.kernel())
    except Exception as exc:
        raise CalculationError(
            f"{method.upper()} calculation failed for '{spec.name}' ({basis}): {exc}",
            hint="Verify that the basis set supports all elements and that xc is valid for rks.",
        ) from exc

    converged = bool(mf.converged)
    if not converged:
        raise CalculationError(
            f"SCF did not converge for '{spec.name}' ({method.upper()}/{basis}) "
            f"within {max_cycle} cycles (last energy {scf_energy:.8f} Eh).",
            hint="Retry with a higher --max-cycle or check molecular geometry for overlapping atoms.",
        )

    correlation_energy: float | None = None
    total_energy = scf_energy
    if method == "mp2":
        if mol.nao <= mol.nelectron // 2:
            raise CalculationError(
                f"MP2 requires virtual orbitals, but '{spec.name}/{basis}' has only "
                f"{mol.nao} basis functions for {mol.nelectron // 2} occupied orbitals.",
                hint="Use a larger basis set (for example, --basis 6-31g or --basis cc-pvdz).",
            )
        try:
            mp2_solver = mp.MP2(mf)
            mp2_solver.verbose = 0
            e_corr, _ = mp2_solver.kernel()
            correlation_energy = float(e_corr)
            total_energy = scf_energy + correlation_energy
        except Exception as exc:
            raise CalculationError(
                f"MP2 post-SCF step failed for '{spec.name}' ({basis}): {exc}"
            ) from exc

    runtime = time.perf_counter() - start
    homo, lumo, gap_ev = _frontier_orbitals(mf.mo_energy, mf.mo_occ)

    dipole_vec = mf.dip_moment(unit="Debye", verbose=0)
    dipole_tuple = tuple(round(float(x), 6) for x in dipole_vec)
    dipole_mag = float(np.linalg.norm(dipole_vec))

    _, charges = mf.mulliken_pop(verbose=0)
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    mulliken_list = [
        {"index": i, "element": symbols[i], "charge": round(float(charges[i]), 6)}
        for i in range(mol.natm)
    ]

    return CalculationResult(
        molecule=spec.name,
        formula=_format_formula(symbols),
        method=method.upper(),
        xc_functional=used_xc,
        basis=basis,
        charge=mol.charge,
        spin=mol.spin,
        electrons=int(mol.nelectron),
        atoms=int(mol.natm),
        basis_functions=int(mol.nao),
        converged=converged,
        scf_cycles=iteration_count,
        conv_tol=conv_tol,
        nuclear_repulsion_eh=float(mol.energy_nuc()),
        scf_energy_eh=scf_energy,
        correlation_energy_eh=correlation_energy,
        total_energy_eh=total_energy,
        total_energy_ev=total_energy * HARTREE_TO_EV,
        homo_eh=homo,
        lumo_eh=lumo,
        homo_lumo_gap_ev=gap_ev,
        dipole_debye=(dipole_tuple[0], dipole_tuple[1], dipole_tuple[2]),
        dipole_magnitude_debye=dipole_mag,
        mulliken_charges=mulliken_list,
        mulliken_charge_sum=float(np.sum(charges)),
        runtime_seconds=round(runtime, 4),
    )

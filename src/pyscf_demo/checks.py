"""Runtime checks for Python, PySCF, and underlying linear-algebra libraries.

A simple ``import pyscf`` is not enough on many machines: broken BLAS/LAPACK
wheels or a missing ``libcint`` shared library often surface only when the first
integral or diagonalization runs. These checks execute tiny smoke tests up
front so environment problems fail fast with clear diagnostics.
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Literal

CheckStatus = Literal["pass", "warn", "fail"]

MIN_PYTHON = (3, 10)


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single environment verification probe."""

    name: str
    status: CheckStatus
    detail: str
    hint: str | None = None


@dataclass(frozen=True)
class EnvironmentReport:
    """Aggregated environment verification results and host metadata."""

    python_version: str
    platform: str
    cpu_count: int
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        """Return True when every required check passes (warnings are allowed)."""
        return all(item.status != "fail" for item in self.checks)

    @property
    def warnings(self) -> int:
        return sum(1 for item in self.checks if item.status == "warn")

    @property
    def failures(self) -> int:
        return sum(1 for item in self.checks if item.status == "fail")

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "python_version": self.python_version,
            "platform": self.platform,
            "cpu_count": self.cpu_count,
            "summary": {
                "passed": sum(1 for item in self.checks if item.status == "pass"),
                "warnings": self.warnings,
                "failures": self.failures,
            },
            "checks": [asdict(item) for item in self.checks],
        }


def _check_python() -> CheckResult:
    version = platform.python_version()
    if sys.version_info >= MIN_PYTHON:
        return CheckResult(name="python", status="pass", detail=f"Python {version}")
    req = ".".join(str(v) for v in MIN_PYTHON)
    return CheckResult(
        name="python",
        status="fail",
        detail=f"Python {version} is older than required {req}+",
        hint=f"Recreate your virtual environment with Python {req} or newer.",
    )


def _check_package(
    name: str,
    *,
    required: bool,
    install_hint: str,
) -> tuple[CheckResult, object | None]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        # Catch broad Exception (not only ImportError) because misbuilt native
        # extensions frequently raise OSError when a shared library is missing.
        status: CheckStatus = "fail" if required else "warn"
        return (
            CheckResult(
                name=name,
                status=status,
                detail=f"Failed to import {name}: {type(exc).__name__}: {exc}",
                hint=install_hint,
            ),
            None,
        )

    version = getattr(module, "__version__", "unknown")
    return CheckResult(name=name, status="pass", detail=f"{name} {version}"), module


def _check_linear_algebra(np: object, scipy_linalg: object) -> CheckResult:
    """Confirm SciPy's LAPACK eigensolver returns exact values for a 2x2 matrix."""
    try:
        matrix = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)
        eigvals, _ = scipy_linalg.eigh(matrix)
        expected = np.array([1.0, 3.0], dtype=np.float64)
        if not np.allclose(eigvals, expected, atol=1e-12):
            return CheckResult(
                name="blas_lapack",
                status="fail",
                detail=f"Unexpected eigenvalues {eigvals.tolist()} (expected [1.0, 3.0])",
                hint="Reinstall numpy/scipy wheels or verify your BLAS/LAPACK library.",
            )
        return CheckResult(
            name="blas_lapack",
            status="pass",
            detail="scipy.linalg.eigh passed 2x2 sanity test (atol=1e-12)",
        )
    except Exception as exc:
        return CheckResult(
            name="blas_lapack",
            status="fail",
            detail=f"Eigensolver check failed: {type(exc).__name__}: {exc}",
            hint="Check native BLAS/LAPACK library compatibility for this platform.",
        )


def _check_libcint(pyscf_gto: object, np: object) -> CheckResult:
    """Verify PySCF's C integral engine (libcint) computes normalized overlaps."""
    try:
        mol = pyscf_gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
        overlap = mol.intor("int1e_ovlp")
        diag = np.diag(overlap)
        if overlap.shape != (2, 2) or not np.allclose(diag, 1.0, atol=1e-10):
            return CheckResult(
                name="pyscf_libcint",
                status="fail",
                detail=f"Unexpected H2 overlap diagonal: {diag.tolist()}",
                hint="PySCF's libcint library returned unnormalized basis functions.",
            )
        return CheckResult(
            name="pyscf_libcint",
            status="pass",
            detail=f"libcint overlap integral ok (H2 S[0,1]={overlap[0, 1]:.4f})",
        )
    except Exception as exc:
        return CheckResult(
            name="pyscf_libcint",
            status="fail",
            detail=f"Integral evaluation failed: {type(exc).__name__}: {exc}",
            hint="Reinstall pyscf via pip or conda-forge to restore compiled libraries.",
        )


def _check_scratch_dir() -> CheckResult:
    scratch = os.environ.get("PYSCF_TMPDIR") or tempfile.gettempdir()
    try:
        with tempfile.NamedTemporaryFile(dir=scratch, prefix="pyscf_demo_"):
            pass
    except OSError as exc:
        return CheckResult(
            name="scratch_dir",
            status="warn",
            detail=f"Scratch directory '{scratch}' is not writable: {exc}",
            hint="Set PYSCF_TMPDIR to a writable location before running large jobs.",
        )
    return CheckResult(
        name="scratch_dir",
        status="pass",
        detail=f"Writable scratch directory: {scratch}",
    )


def verify_environment() -> EnvironmentReport:
    """Run all scientific stack checks and return a structured report."""
    checks: list[CheckResult] = [_check_python()]

    np_check, np_mod = _check_package(
        "numpy",
        required=True,
        install_hint="Install dependencies with: pip install -r requirements.txt",
    )
    checks.append(np_check)

    scipy_check, _ = _check_package(
        "scipy",
        required=True,
        install_hint="Install dependencies with: pip install -r requirements.txt",
    )
    checks.append(scipy_check)

    h5py_check, _ = _check_package(
        "h5py",
        required=False,
        install_hint="Optional for SCF checkpointing: pip install h5py",
    )
    checks.append(h5py_check)

    pyscf_check, pyscf_mod = _check_package(
        "pyscf",
        required=True,
        install_hint="Install PySCF with: pip install pyscf (or conda install -c conda-forge pyscf)",
    )
    checks.append(pyscf_check)

    if np_mod is not None and scipy_check.status == "pass":
        scipy_linalg = importlib.import_module("scipy.linalg")
        checks.append(_check_linear_algebra(np_mod, scipy_linalg))

    if pyscf_mod is not None and np_mod is not None:
        pyscf_gto = importlib.import_module("pyscf.gto")
        checks.append(_check_libcint(pyscf_gto, np_mod))

    checks.append(_check_scratch_dir())

    return EnvironmentReport(
        python_version=platform.python_version(),
        platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_count=os.cpu_count() or 1,
        checks=tuple(checks),
    )

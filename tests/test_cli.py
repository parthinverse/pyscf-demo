"""Unit and smoke tests for pyscf_demo (run with ``python -m unittest``)."""

from __future__ import annotations

import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from pyscf_demo.calculations import (
    _format_formula,
    parse_xyz_file,
    resolve_molecule,
    run_calculation,
)
from pyscf_demo.checks import CheckResult, EnvironmentReport, verify_environment
from pyscf_demo.cli import main
from pyscf_demo.errors import CalculationError, GeometryError


class TestGeometryParsing(unittest.TestCase):
    def test_valid_sample_xyz(self) -> None:
        xyz_path = Path(__file__).resolve().parent.parent / "examples" / "water.xyz"
        atom_str, comment = parse_xyz_file(xyz_path)
        self.assertIn("Water", comment)
        self.assertEqual(len(atom_str.split(";")), 3)

    def test_missing_xyz_raises_geometry_error(self) -> None:
        with self.assertRaises(GeometryError):
            parse_xyz_file(Path("/nonexistent/molecule.xyz"))

    def test_malformed_xyz_cases(self) -> None:
        bad_payloads = [
            "only one line\n",
            "abc\ncomment\nH 0 0 0\n",
            "0\nempty\n",
            "2\ntoo few atoms\nH 0 0 0\n",
            "1\nbad coordinate\nH 0.0 not_a_num 0.0\n",
            "1\nnan coordinate\nH 0.0 nan 0.0\n",
            "1\nbad element\n123 0.0 0.0 0.0\n",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, content in enumerate(bad_payloads):
                path = Path(tmpdir) / f"bad_{idx}.xyz"
                path.write_text(content, encoding="utf-8")
                with self.subTest(case=idx):
                    with self.assertRaises(GeometryError):
                        parse_xyz_file(path)

    def test_hill_formula_ordering(self) -> None:
        self.assertEqual(_format_formula(["H", "O", "H"]), "H2O")
        self.assertEqual(_format_formula(["H", "C", "H", "H", "H"]), "CH4")
        self.assertEqual(_format_formula(["O", "C", "O"]), "CO2")

    def test_unknown_preset_raises(self) -> None:
        with self.assertRaises(GeometryError):
            resolve_molecule(molecule="unobtanium", xyz_path=None, charge=0, spin=0)


class TestCalculationsAndCLI(unittest.TestCase):
    def test_environment_report_passes(self) -> None:
        report = verify_environment()
        self.assertTrue(report.passed, msg=f"Unexpected failures: {report.checks}")
        names = {item.name for item in report.checks}
        self.assertIn("pyscf", names)
        self.assertIn("blas_lapack", names)
        self.assertIn("pyscf_libcint", names)

    def test_h2o_rhf_reference_values(self) -> None:
        spec = resolve_molecule(molecule="h2o", xyz_path=None, charge=0, spin=0)
        result = run_calculation(spec, method="rhf", basis="sto-3g")
        self.assertTrue(result.converged)
        self.assertEqual(result.formula, "H2O")
        self.assertEqual(result.electrons, 10)
        self.assertEqual(result.basis_functions, 7)
        # Reference STO-3G RHF energy for the built-in water geometry is -74.96302314 Eh.
        self.assertAlmostEqual(result.total_energy_eh, -74.96302314, delta=1e-6)
        self.assertGreater(result.homo_lumo_gap_ev or 0.0, 10.0)
        self.assertAlmostEqual(result.mulliken_charge_sum, 0.0, delta=1e-6)
        self.assertGreater(result.dipole_magnitude_debye, 1.0)

    def test_h2_mp2_lowers_energy_below_rhf(self) -> None:
        spec = resolve_molecule(molecule="h2", xyz_path=None, charge=0, spin=0)
        result = run_calculation(spec, method="mp2", basis="sto-3g")
        self.assertTrue(result.converged)
        self.assertIsNotNone(result.correlation_energy_eh)
        self.assertLess(result.correlation_energy_eh, 0.0)
        self.assertLess(result.total_energy_eh, result.scf_energy_eh)

    def test_h2_rks_b3lyp_converges(self) -> None:
        spec = resolve_molecule(molecule="h2", xyz_path=None, charge=0, spin=0)
        result = run_calculation(spec, method="rks", basis="sto-3g", xc_functional="b3lyp")
        self.assertTrue(result.converged)
        self.assertEqual(result.xc_functional, "b3lyp")
        self.assertAlmostEqual(result.dipole_magnitude_debye, 0.0, delta=1e-6)

    def test_restricted_method_rejects_open_shell_spin(self) -> None:
        spec = resolve_molecule(molecule="h2o", xyz_path=None, charge=0, spin=2)
        with self.assertRaises(GeometryError):
            run_calculation(spec, method="rhf", basis="sto-3g")

    def test_unsupported_method_raises_calculation_error(self) -> None:
        spec = resolve_molecule(molecule="h2", xyz_path=None, charge=0, spin=0)
        with self.assertRaises(CalculationError):
            run_calculation(spec, method="ccsd")  # type: ignore[arg-type]

    def test_cli_demo_json_and_file_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "nested" / "demo.json"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "demo",
                        "--molecule",
                        "h2o",
                        "--format",
                        "json",
                        "--json-out",
                        str(out_path),
                    ]
                )
            self.assertEqual(code, 0, msg=stderr.getvalue())
            self.assertTrue(out_path.exists())

            data = json.loads(stdout.getvalue())
            self.assertEqual(data["schema_version"], "1.0")
            self.assertEqual(data["command"], "demo")
            self.assertTrue(data["environment"]["passed"])
            self.assertEqual(data["calculation"]["formula"], "H2O")
            self.assertTrue(data["calculation"]["converged"])
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8"))["command"], "demo")

    def test_cli_returns_exit_code_2_for_bad_xyz(self) -> None:
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            code = main(["run", "--skip-checks", "--xyz", "/does/not/exist.xyz"])
        self.assertEqual(code, 2)
        self.assertIn("XYZ file not found", stderr.getvalue())

    def test_cli_max_cycle_1_exits_with_code_1_on_non_convergence(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["run", "--skip-checks", "--molecule", "h2o", "--max-cycle", "1"])
        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        err = stderr.getvalue()
        self.assertIn("SCF did not converge", err)
        self.assertIn("within 1 cycles", err)
        self.assertNotIn("Traceback", err)

    def test_cli_returns_exit_code_3_when_env_check_fails(self) -> None:
        broken_report = EnvironmentReport(
            python_version="3.12.0",
            platform="Linux",
            cpu_count=2,
            checks=(
                CheckResult(
                    name="pyscf",
                    status="fail",
                    detail="ModuleNotFoundError: No module named 'pyscf'",
                    hint="pip install pyscf",
                ),
            ),
        )
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch("pyscf_demo.cli.verify_environment", return_value=broken_report):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["verify", "--format", "json"])
        self.assertEqual(code, 3)
        payload = json.loads(stdout.getvalue())
        self.assertFalse(payload["environment"]["passed"])
        self.assertIn("scientific environment check failed (pyscf)", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_cli_missing_pyscf_in_verify_exits_with_code_3(self) -> None:
        real_import = importlib.import_module

        def _fail_pyscf(name: str, package: str | None = None) -> object:
            if name == "pyscf" or name.startswith("pyscf."):
                raise ModuleNotFoundError("No module named 'pyscf'")
            return real_import(name, package)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch("pyscf_demo.checks.importlib.import_module", side_effect=_fail_pyscf):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["verify"])
        self.assertEqual(code, 3)
        self.assertIn("[FAIL] pyscf", stdout.getvalue())
        self.assertIn("scientific environment check failed (pyscf)", stderr.getvalue())
        self.assertNotIn("Traceback", stdout.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_cli_missing_pyscf_with_skip_checks_exits_with_code_3(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.dict(sys.modules, {"pyscf": None, "pyscf.gto": None}):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["run", "--skip-checks", "--molecule", "h2o"])
        self.assertEqual(code, 3)
        err = stderr.getvalue()
        self.assertIn("PySCF is not available", err)
        self.assertIn("pip install -r requirements.txt", err)
        self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()

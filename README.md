# pyscf-demo

A clean Python CLI demo that verifies a scientific Python / [PySCF](https://pyscf.org/) environment, runs a baseline quantum chemistry single-point calculation, and emits structured human-readable or JSON output.

Designed as a lightweight, reproducible smoke test for local workstations, Docker containers, and CI pipelines.

## What it does

1. **Verifies the scientific stack (`verify`)**:
   - Checks Python version (`>= 3.10`), `numpy`, `scipy`, `pyscf`, and optional `h5py`
   - Runs a 2×2 symmetric eigendecomposition via `scipy.linalg.eigh` to verify BLAS/LAPACK shared libraries load and return accurate values
   - Evaluates an H₂ overlap integral (`int1e_ovlp`) to verify PySCF's compiled `libcint` engine works
   - Checks that `PYSCF_TMPDIR` (or the system temp directory) is writable
2. **Runs a single-point calculation (`run`)**:
   - Built-in presets (`h2`, `h2o`, `lih`, `ch4`) or any standard `.xyz` file
   - Restricted Hartree-Fock (`rhf`), Kohn-Sham DFT (`rks`, default `b3lyp`), and second-order Møller-Plesset perturbation theory (`mp2`)
   - Reports convergence status, exact SCF cycle count, nuclear repulsion, SCF/correlation/total energy (Eh and eV), HOMO/LUMO gap, dipole moment (Debye), Mulliken charges, and runtime
3. **Combines both (`demo`)** with deterministic exit codes and optional schema-versioned JSON output (`--format json`, `--json-out`).

## Supported environments

- **Python:** `3.10`, `3.11`, and `3.12+`
- **Linux (x86_64 / arm64):** Primary supported target; prebuilt PySCF `manylinux` wheels work directly via `pip`.
- **Docker:** Fully supported via the included slim `Dockerfile` (`python:3.12-slim` + `libgomp1`).
- **macOS (Intel & Apple Silicon):** Supported with `pip` where prebuilt wheels match your Python/OS version. On Apple Silicon or older macOS versions where OpenMP/`libcint` wheels are unavailable or fail to load, install via `conda-forge` (`conda install -c conda-forge pyscf numpy scipy h5py`) and then run `pip install -e . --no-deps`.
- **Windows:** Native Windows wheels are generally unavailable for PySCF; use **WSL2 (Ubuntu)** or **Docker**.

## Project layout

```text
pyscf-demo/
├── .github/workflows/ci.yml   # Python 3.10–3.12 matrix + Docker build/test CI
├── examples/water.xyz         # Sample custom XYZ geometry
├── src/pyscf_demo/
│   ├── __init__.py            # Package version
│   ├── __main__.py            # Supports `python -m pyscf_demo`
│   ├── calculations.py        # Presets, strict XYZ parser, RHF/RKS/MP2 runner
│   ├── checks.py              # Runtime, BLAS/LAPACK, libcint, and scratch checks
│   ├── cli.py                 # argparse CLI, exit codes, error formatting
│   ├── errors.py              # Focused exception hierarchy with exit codes
│   └── formatting.py          # Text and schema-versioned JSON formatters
├── tests/test_cli.py          # Unit and smoke tests (stdlib unittest)
├── .dockerignore
├── .gitignore
├── Dockerfile
├── LICENSE                    # MIT License
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and install into a virtual environment:

```bash
git clone https://github.com/parthinverse/pyscf-demo.git
cd pyscf-demo

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

> **Tip:** If you prefer Conda-managed BLAS/LAPACK (common on macOS or HPC clusters), create a Conda environment with `conda install -c conda-forge python=3.12 pyscf numpy scipy h5py`, then run `pip install -e . --no-deps`.

## Running the CLI

```bash
# Full demo: verify environment + H2O RHF/STO-3G single-point calculation
pyscf-demo demo

# Run without installing the console entry point
PYTHONPATH=src python -m pyscf_demo demo

# Environment check only
pyscf-demo verify

# Additional methods, basis sets, and custom XYZ input
pyscf-demo run --molecule ch4 --method rks --xc b3lyp --basis 6-31g
pyscf-demo run --molecule h2o --method mp2 --basis sto-3g
pyscf-demo run --xyz examples/water.xyz --method rhf --basis sto-3g

# Structured JSON output (stdout and file)
pyscf-demo demo --molecule h2o --format json --json-out results/h2o_demo.json
```

### Key options

| Flag | Default | Purpose |
| --- | --- | --- |
| `--molecule` | `h2o` | Preset geometry: `h2`, `h2o`, `lih`, `ch4` |
| `--xyz` | none | Path to a custom `.xyz` file (overrides `--molecule`) |
| `--method` | `rhf` | `rhf`, `rks`, or `mp2` |
| `--basis` | `sto-3g` | Gaussian basis set understood by PySCF |
| `--xc` | `b3lyp` | XC functional used with `--method rks` |
| `--charge` | `0` | Total molecular charge |
| `--spin` | `0` | Unpaired electrons (`2S`); restricted methods require `0` |
| `--max-cycle` | `50` | Maximum SCF iterations |
| `--conv-tol` | `1e-9` | SCF energy convergence threshold (Eh) |
| `--format` | `text` | `text` or `json` |
| `--json-out` | none | Write structured JSON report to this file path |
| `--no-color` | off | Disable ANSI colors (`NO_COLOR` is also honored) |
| `--debug` | off | Show full tracebacks on failure |

> **Note on MP2 observables:** For `--method mp2`, `total_energy_eh` includes the MP2 correlation energy, while dipole moment, frontier orbitals, and Mulliken charges are evaluated from the RHF reference determinant.

## Sample output

Verified output from running `pyscf-demo demo`:

```text
Environment Check
------------------------------------------------------------
  Platform : Linux 6.18.65 (x86_64) | 4 CPU(s)
  [PASS] python         Python 3.12.16
  [PASS] numpy          numpy 2.6.0
  [PASS] scipy          scipy 1.18.1
  [PASS] h5py           h5py 3.16.0
  [PASS] pyscf          pyscf 2.15.1
  [PASS] blas_lapack    scipy.linalg.eigh passed 2x2 sanity test (atol=1e-12)
  [PASS] pyscf_libcint  libcint overlap integral ok (H2 S[0,1]=0.6599)
  [PASS] scratch_dir    Writable scratch directory: /tmp
  Result   : READY

Calculation Summary
------------------------------------------------------------
  Molecule          : h2o (H2O), 3 atoms, 10 electrons
  State             : charge=0, spin(2S)=0, 7 basis functions
  Level of theory   : RHF / sto-3g
  SCF convergence   : converged in 6 cycles (tol=1.0e-09 Eh)
  Nuclear repulsion :  9.18953376 Eh
  SCF energy        : -74.96302314 Eh
  Total energy      : -74.96302314 Eh (-2039.8478 eV)
  Frontier orbitals : HOMO=-0.391236 Eh | LUMO= 0.605172 Eh | gap=27.1136 eV
  Dipole moment     : 1.7253 D (x=-0.0000, y=+0.0000, z=-1.7253)
  Mulliken charges  : O0=-0.3657, H1=+0.1829, H2=+0.1829 (sum=-3.89e-15)
  Runtime           : 0.2270 s
```

## Reference values (H₂O)

Recorded single-point reference values for the built-in water geometry (`examples/water.xyz`, Angstrom):

```text
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
```

| Observable | `RHF / sto-3g` | `MP2 / sto-3g` |
| --- | --- | --- |
| Electrons / basis functions | `10` / `7` | `10` / `7` |
| SCF cycles (`conv_tol = 1e-9 Eh`) | `6` | `6` |
| Nuclear repulsion | `9.18953376 Eh` | `9.18953376 Eh` |
| SCF energy | `-74.96302314 Eh` | `-74.96302314 Eh` |
| MP2 correlation energy | — | `-0.03554563 Eh` |
| Total energy | `-74.96302314 Eh` | `-74.99856877 Eh` |
| HOMO / LUMO (RHF ref) | `-0.391236` / `0.605172 Eh` | `-0.391236` / `0.605172 Eh` |
| HOMO-LUMO gap (RHF ref) | `27.1136 eV` | `27.1136 eV` |
| Dipole moment (RHF ref) | `1.7253 D` | `1.7253 D` |
| Mulliken charges (RHF ref) | `O=-0.3657, H=+0.1829` | `O=-0.3657, H=+0.1829` |

### Cross-verification note

These values match the expected minimal-basis water benchmark (`~-74.963 Eh` for `RHF/sto-3g`) and can be cross-verified directly against other electronic structure packages (such as **Psi4**, **NWChem**, **ORCA**, or **Gaussian**) and reference databases like **NIST CCCBDB** using the exact Cartesian coordinates above, `sto-3g`, `charge=0`, `spin=0`, and tight SCF convergence (`<= 1e-9 Eh`). Small differences on the order of `1e-6`–`1e-5 Eh` across codes typically come from slightly different `Bohr`/`Angstrom` conversion constants or basis-function contraction normalization, so verify the identical geometry and units when comparing tightly.

## Running tests

### Locally

```bash
python -m unittest discover -s tests -v
```

### Via Docker

Build the slim image and run the demo or full test suite in a clean container:

```bash
# Build image
docker build -t pyscf-demo .

# Run the default CLI demo
docker run --rm pyscf-demo

# Run the full unit test suite inside the container
docker run --rm pyscf-demo python -m unittest discover -s tests -v

# Spot-check non-convergence (exit 1) and missing dependency (exit 3)
docker run --rm pyscf-demo pyscf-demo run --skip-checks --molecule h2o --max-cycle 1; echo "exit=$?"
docker run --rm pyscf-demo python -c 'import sys; sys.modules["pyscf"] = None; from pyscf_demo.cli import main; raise SystemExit(main(["verify"]))'; echo "exit=$?"
```

## Verification

| Check | Expected outcome |
| --- | --- |
| Reference energy (`H2O / RHF / sto-3g`) | Matches `-74.96302314 Eh` within **`±1e-6 Eh`** (enforced in `tests/test_cli.py` and CI) |
| Charge neutrality | Mulliken charge sum `~0.0` (`< 1e-6`) |
| MP2 correlation | Negative correlation energy (`-0.03554563 Eh` for `H2O/sto-3g`), lowering total energy below RHF |
| Exit code `0` | Environment checks pass and calculation converges |
| Exit code `1` | Calculation error or SCF non-convergence (e.g., `pyscf-demo run --skip-checks --molecule h2o --max-cycle 1`, clear stderr message, no traceback) |
| Exit code `2` | Invalid CLI input (missing/malformed `.xyz`, unknown preset, incompatible spin/charge) |
| Exit code `3` | Missing scientific dependency or failed backend check in `verify`, `demo`, `run`, or `run --skip-checks` (clear error + install hint on stderr, no traceback) |

Quick JSON verification snippet:

```bash
pyscf-demo demo --molecule h2o --format json --json-out results/h2o_demo.json > /dev/null
python -c '
import json
d = json.load(open("results/h2o_demo.json"))
assert d["schema_version"] == "1.0"
assert d["environment"]["passed"] is True
c = d["calculation"]
assert c["converged"] is True
assert abs(c["mulliken_charge_sum"]) < 1e-6
assert abs(c["total_energy_eh"] - (-74.96302314)) <= 1e-6
print("JSON verification passed:", c["formula"], c["total_energy_eh"], "Eh")
'
```

## Troubleshooting

- **`pyscf_libcint` or `blas_lapack` check fails:** Reinstall wheels in a clean venv (`pip install --force-reinstall --no-cache-dir numpy scipy pyscf`) or use `conda-forge`.
- **Scratch directory warning:** Export `PYSCF_TMPDIR=/path/to/writable/dir` before running larger calculations.
- **SCF does not converge:** Inspect your XYZ coordinates (units must be Angstrom, no overlapping atoms), or try a higher `--max-cycle`.
- **Need open-shell calculations:** This demo intentionally uses restricted `rhf`/`rks`/`mp2` to stay focused; odd-electron or high-spin systems require PySCF's `scf.UHF` / `dft.UKS` solvers.

## License

Licensed under the [MIT License](LICENSE).

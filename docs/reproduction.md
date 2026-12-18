# Reproduction guide

Run the commands below from the directory containing [reproduce.py](../reproduce.py). The complete [reference data](../data/README.md) and [four figures](../figures/README.md) are included. No download is needed after installing the dependencies.

## Environment

The archived calculation used Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, SymPy 1.14.0 and mpmath 1.3.0. For a new installation use Python 3.11 with the same [pinned packages](../requirements.txt). A POSIX shell example follows.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify.py
python -m unittest discover -s tests -v
```

In Windows PowerShell, create the environment with `py -3.11 -m venv .venv` and activate it using `.\.venv\Scripts\Activate.ps1`. The subsequent Python commands are the same. The checksum script uses only the standard library. It verifies the archived data and rendered figures against [SHA256SUMS](../SHA256SUMS).

## Choose a calculation

| Command | What runs | Where to look |
|---|---|---|
| `python reproduce.py --from-data` | Re-extract the radii and reassemble observables and diagnostics from the archived results | `build/from-data/` |
| `python reproduce.py --branch-only` | Solve the main branch by both methods, refine, vary the match point and compare profiles | `build/branch/` |
| `python reproduce.py --all` | Run the preceding solves plus direct five-field evolution, Jacobian rank, analytic slopes, flat core and extended AdS continuation | `build/full/` |

The default is `--all`. Use `--output build/my-run` for a separate run. Reusing a destination updates its generated files. The two solve modes run in temporary directories, then save the CSV and JSON results under `raw/` and the driver output under `logs/`. The faster `--from-data` mode reads [data/raw/](../data/raw/) in place. Its runtime metadata describe the archived solves.

The full run needs no TeX installation. It solves the ODEs without reading archived guesses. The analytic endpoint replaces the numerical $b=1$ solution only when assembling Table 1 and its curves. The collocation solve also uses the analytic profile as its initial seed. Shooting starts with a separate four-parameter trial.

## Expected results

- `table1_rows.tex` agrees with the [nine printed rows](../data/table1_rows.tex). For $b=10$ the last three entries are $10.2700034$, $947.402224$ and $0.183443$.
- `curves.csv` contains 32 temperatures. The driver compares all four columns with the [reference values](../data/curves.csv) at relative tolerance $10^{-10}$.
- `comparison.csv` contains four shooting comparisons. In the archived run, the largest relative discrepancy in the tails is $1.37\times10^{-12}$ and the largest center-normalized profile discrepancy is $1.67\times10^{-12}$.
- `checks.json` reports the numerical diagnostics. Full runs compare the slopes, flat-core results and $b=50$ values to the reference at relative tolerance $10^{-7}$ and require the separate rank check to pass.

The tests exercise both solvers against the exact endpoint, including coincident UV powers. They also check the archived grids, independent density quadrature, refined rows and source hashes. See [the methods](methods.md) for the meaning of each diagnostic. Some empirical maxima are reported for inspection rather than enforced on every platform. The comparison tolerances are regression checks, not rigorous error bounds.

## Figures

The plotting script needs pdfLaTeX with the `standalone` class, TikZ and PGFPlots 1.17 or later. If Poppler's `pdftoppm` is available, it also generates PNGs. To render only vector PDFs, add `--no-png`.

```sh
python scripts/plot_figures.py
python scripts/plot_figures.py --data build/full --output build/full/figures
```

The first command reads `data/` and writes `build/figures/`. The second uses a fresh full solve. Both require the extended profiles for Figure 3. The summary-only and main-branch output directories omit those files. Different TeX installations may change fonts, layout or PDF hashes.

## A different temperature

For example, to obtain a collocation solution at $b=3$ with three refinement levels, run

```sh
python numerics/generic_b/collocation/run_generic.py --targets 3 --refine 3 --output-dir build/b3
```

The driver includes $b=1$ and automatically inserts intermediate continuation steps. Look for the row with `b=3` in `build/b3/profile_parameters.csv`, then select that value of `b` in `build/b3/profiles.csv`. This example uses collocation alone. The original low-level shooting and audit scripts write beside their source files, so use the main driver for the paper reproduction.

## Troubleshooting

If the solver stops, check the traceback and the last successful temperature in `logs/`. Confirm the package versions with `python -m pip list`. On machines with many BLAS threads, setting `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before starting Python can help. Floating-point libraries can change adaptive node counts and last digits. Preserve the full precision of CSV radii for interpolation and compare numerical results rather than checksums between independent runs.

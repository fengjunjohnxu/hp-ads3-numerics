# Horowitz–Polchinski strings in AdS₃ with pure NS–NS flux

Numerical supplement to the paper by **Luis Apolo, Wen-Xin Lai, Xiaoyi Shi, Wei Song and Fengjun Xu**.

[Table 1](data/table1.csv) · [Figures](figures/README.md) · [Raw data](data/raw/) · [Data dictionary](data/README.md) · [Numerical methods](docs/methods.md) · [Reproduction guide](docs/reproduction.md)

As the temperature decreases, the winding condensate becomes more concentrated. Between $b=1$ and $b=10$, the radius enclosing half the winding density falls from $0.8814\,\ell$ to $0.1834\,\ell$, while the integrated density grows from $1$ to $10.27$.

[![The scalar profile narrows and the binding potential deepens as b increases. Solid curves from collocation agree with open shooting markers.](figures/figure1.png)](figures/figure1.pdf)

*Figure 1. The analytic solution at $b=1$ is shown in black. Colored curves are collocation solutions and open circles are independent shooting results. The right panel uses a logarithmic scale.*

## Find a result

| In the paper | Numerical data | Calculation |
|---|---|---|
| Table 1 · center values, tails and half-density radii | [CSV](data/table1.csv) · [LaTeX rows](data/table1_rows.tex) | [Collocation](numerics/generic_b/collocation/run_generic.py) · [Observable extraction](reproduce.py) |
| Figure 1 · radial profiles | [Collocation](data/raw/generic_b/collocation/profiles.csv) · [Shooting](data/raw/generic_b/shooting/) | [Two-sided shooting](numerics/generic_b/shooting/run_shooting.py) |
| Figures 2 and 4 · tail amplitudes and entropy | [32 samples](data/curves.csv) | [Continuation](numerics/generic_b/collocation/run_generic.py) · [Plots](scripts/plot_figures.py) |
| Section 3.5 · slopes at $b=1$ | [Analytic checks](data/raw/generic_b/analytic/analytic_checks.json) | [Linear response](numerics/generic_b/analytic/check_generic_identities.py) |
| Figure 3 · $b=50$ and the large-$b$ limit | [AdS branch](data/raw/large_b/branch_coefficients.csv) · [Flat core](data/raw/large_b/asymptotics/core_profile.csv) | [Extended branch](numerics/large_b/solve_branch.py) · [Core solver](numerics/large_b/asymptotics/logarithmic_core.py) |
| Appendix A · convergence and independent checks | [Method comparison](data/comparison.csv) · [Diagnostics](data/checks.json) | [Profile comparison](numerics/generic_b/reconcile.py) · [Five-field evolution](numerics/reconstruction_audit/full_evolution/check_full_evolution.py) · [Jacobian rank](numerics/count_btz/numerics/check_matching_rank.py) |

The [Mathematica notebook](numerics/generic_b/fem/LargeKStringStar-sanitized.nb) uses finite elements to continue the $b=1$ solution to $b>1$ and to compute a nodal solution.

## Reproduce the results

The CSV files and figures can be read directly. To run the calculations, use Python 3.9–3.12 and execute the following from the repository root in a POSIX shell.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify.py
python reproduce.py --from-data
```

The last command recovers the table, the plotted samples and the numerical diagnostics from the archived data. It checks all nine rows at the printed precision. To solve the equations again, run

```sh
python reproduce.py --all
```

The calculation writes new files to [`build/`](docs/reproduction.md) and leaves the supplied data intact. The solvers start from independent seeds. No external data or credentials are required. With pdfLaTeX and PGFPlots installed, run `python scripts/plot_figures.py` to generate all four figure PDFs. See the [reproduction guide](docs/reproduction.md) for tests, custom temperatures, plotting prerequisites and expected outputs.

## Reading the results

Use [table1.csv](data/table1.csv) for the paper's notation. In the raw solver records, **`u2` means $\zeta$ and `sigma` means $\eta=-\zeta/2$**. The half-density radius follows from the flux condition $\sinh\rho\cosh\rho\,\mathcal U'(\rho)=\eta/2$. The older field `half_radius` measures half the central amplitude.

The calculation follows the positive nodeless branch of the leading large-$k$ equations. The independent checks at $b=1.25,2.5,3.7,10$ give relative differences below $2\times10^{-12}$ in both tail coefficients. This empirical comparison leaves global uniqueness and finite-$k$ corrections open.

## Citation

Please cite *Horowitz–Polchinski strings in AdS₃ with pure NS–NS flux* and identify the numerical supplement by its version or commit. The [citation metadata](CITATION.cff) lists the authors in paper order. See the [release notes](CHANGELOG.md) for the contents of version 1.0.0.

## Licenses

The code, plotting templates and documentation use the [MIT License](LICENSE). The numerical data and rendered figures use [CC BY 4.0](LICENSE-DATA.md).

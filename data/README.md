# Numerical data

Use the files in this directory for the paper's notation. [`raw/`](raw/) contains the solver outputs before the analytic endpoint and final column conventions are applied. All quantities in the tables are dimensionless. See [Numerical methods](../docs/methods.md) for the equations, cutoffs and error estimates.

| File | Contents |
|---|---|
| [table1.csv](table1.csv) | Nine solutions. `b` increases as temperature decreases. `chi_c` and `U_c` are the center values, `zeta` and `gamma` the potential and scalar tail amplitudes, `eta` the integrated winding density and `R_half_over_ell` the radius enclosing half of it in AdS units. |
| [table1_rows.tex](table1_rows.tex) | The same rows at the precision printed in Table 1, with exact entries at $b=1$. |
| [curves.csv](curves.csv) | All 32 points in Figures 2 and 4. The normalized entropy is `eta` $=-\zeta/2$. |
| [comparison.csv](comparison.csv) | Relative tail differences, center-normalized profile discrepancies and matching Jacobian diagnostics at four temperatures. `sigma_relative` applies to both $\eta$ and $\zeta$. |
| [checks.json](checks.json) | Numerical environment, error summaries, slopes at $b=1$, limiting core parameters and the $b=50$ observables. |

## Read one profile

Run from the repository root. The CSV files have one header row. Select by `b` before interpolating since several profiles share the same file.

```python
import numpy as np

table = np.genfromtxt("data/table1.csv", delimiter=",", names=True)
np.testing.assert_allclose(table["eta"], -table["zeta"] / 2)

profiles = np.genfromtxt("data/raw/generic_b/collocation/profiles.csv",
                         delimiter=",", names=True)
p = profiles[profiles["b"] == 10]
rho = p["rho"]
flux = np.sinh(rho) * np.cosh(rho) * p["U_prime"]
assert np.all(np.diff(rho) > 0)
print(len(p), flux[-1])  # 803 samples, approximately 10.2700034
```

**Precision.** Keep the radii in double precision and use a reader that preserves round trips. The combined grid at $b=10$ contains two distinct radii near $0.0003$ separated by about $1.08\times10^{-19}$. Rounding before interpolation can merge them. Use the supplied derivatives for fluxes and slopes. Finite differences across this pair are ill-conditioned. The digits stored for reproducibility exceed the accuracy established by refinement.

## Raw column conventions

| Raw fields | Interpretation |
|---|---|
| `X`, `A_center` (`A` in shooting) | $\chi_c$, $\mathcal U_c$ in the branch coefficients. |
| `u2`, `sigma`, `gamma` | The paper's $\zeta,\eta,\gamma$. In [selected_coefficients.csv](raw/generic_b/selected_coefficients.csv), `zeta` is the **subleading scalar coefficient** $-4\eta\gamma/(1+b)$. |
| `half_radius` | Radius where $\chi=\chi_c/2$. The half-density radius in Table 1 solves $w\mathcal U'=\eta/2$ using [`half_density`](../reproduce.py). |
| `m`, `ri`, `ro`, `rm` | $b^2-1$, inner cutoff, outer cutoff and shooting match radius. `tol` controls collocation and `rtol` controls integration. |
| `rho`, `chi1`, `U` | Centered radius, rescaled winding field $\chi$ and potential $\mathcal U$. The extended branch uses `chi`. Suffixes `_prime` and `_second` give radial derivatives. |
| `phi1` through `phi4`, or `f1` through `f4` | Centered relative perturbations. The [field conversion](../docs/methods.md#full-fields-and-local-rank) gives the paper's additive perturbations in the original radial coordinate. |

## Solver outputs

- **[Collocation](raw/generic_b/collocation/)** supplies the solid numerical curves in Figure 1. `continuation.csv` contains 32 initial solves and `coefficients.csv` the nine table temperatures before refinement. `profile_parameters.csv` identifies the nine solves used for `profiles.csv`, including the finest results at $b=1.25,2.5,3.7,10$. `refinement.csv` and `separate_scans.csv` record joint and individual parameter changes. `results.json` includes all runs and equation residuals.
- **[Shooting](raw/generic_b/shooting/)** supplies the open markers in Figure 1. Each `profile_b*.csv` names its temperature. Filter `refinement.csv` by `kind` to separate continuation from refinement. `results.json` and `summary.json` contain the roots and spreads. `matching_radius_residuals.json` and `diagnostic_summary.json` cover the match-radius tests.
- **[Method comparison](raw/generic_b/)** collects `selected_coefficients.csv`, `comparison.csv` and `validation.json`. The raw $b=1$ solution is numerical. The top-level table and curves substitute the analytic endpoint. [Analytic checks](raw/generic_b/analytic/analytic_checks.json) include `sigma_prime_at_one`, the slope $\eta'(1)$.
- **[Full evolution](raw/reconstruction_audit/full_evolution/)** contains 36 runs in `refinement.csv` and `results.json`, with the finest profiles by temperature and case. Use `source_free` for the physical branch. In these files only, `eta` means the center offset $f_2(0)-f_1(0)$ and `H` means $f_4(0)$. The two additional cases perturb the center data. [Matching rank](raw/count_btz/numerics/) records the finite-difference steps, singular values, Jacobians and input hashes.
- **[Extended branch](raw/large_b/)** tabulates 86 AdS solutions through $b=100$ in `branch_coefficients.csv`, `branch_results.json` and `profiles.csv`. Figure 3 uses $b=50$ with scaled radius $r=\sqrt{\eta}\,\rho$.
- **[Flat core](raw/large_b/asymptotics/)** uses `r` as the independent variable. `core_profile.csv` gives `X` $=X_0$, `P` $=P_0$ and `W` $=(P_0-c_0)/8$. `core_refinement.csv` and `core_results.json` use `mu_star` for $c_0$. The `curvature_*` files give the first correction in $1/\eta$ and `leading_predictions.json` records the asymptotic density estimates.

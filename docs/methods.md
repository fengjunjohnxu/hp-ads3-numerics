# From the radial equations to Table 1

[Table 1](../data/table1.csv) follows the real, positive, nodeless solution of the leading large-$k$ equations as $b$ increases from 1 to 10. Larger $b$ means lower temperature. Adaptive collocation supplies the numerical entries. Two-sided shooting follows the branch independently and tests four of those entries. The [comparison](../data/comparison.csv) and [numerical diagnostics](../data/checks.json) quantify agreement on the sampled branch.

## Boundary conditions

As in Appendix A, $\rho$ denotes the dimensionless radius measured from the regular center. Write $w=\sinh\rho\cosh\rho$, $\mu=b^2-1$ and $\lambda=1+b$. The equations retain the full radial dependence of thermal AdS.

$$
\mathcal L\chi=(\mu+8\mathcal U)\chi,\qquad
\mathcal L\mathcal U=4\chi^2,\qquad
\mathcal L=\frac{1}{w}\frac{d}{d\rho}\left(w\frac{d}{d\rho}\right).
$$

The two center values are free. Smoothness gives even series beginning with

$$
\chi=\chi_c+\frac{(\mu+8\mathcal U_c)\chi_c}{4}\rho^2+O(\rho^4),\qquad
\mathcal U=\mathcal U_c+\chi_c^2\rho^2+O(\rho^4).
$$

Each solver recursively determines the coefficients of $\rho^{2j}$ by dividing the known terms at order $\rho^{2j-2}$ by $4j^2$. At infinity the scalar source and constant potential vanish. The amplitudes of the remaining tails, $\chi\sim\gamma e^{-\lambda\rho}$ and $\mathcal U\sim\zeta e^{-2\rho}$, are outputs of the boundary-value problem.

At $b=1$ the exact solution is $\chi=1/(\sqrt{2}\cosh^2\rho)$ and $\mathcal U=-1/(2\cosh^2\rho)$. This fixes the first row of Table 1 and gives a direct check of the normalizations below.

## Independent continuations

**Collocation.** The function `solve` in [log_collocation.py](../numerics/generic_b/collocation/log_collocation.py) uses $\chi=e^{-\lambda\rho+y}$ and $\mathcal U=-e^{-2\rho+v}$. Removing the leading exponentials keeps both tail variables finite. SciPy's `solve_bvp` determines $(y,y',v,v')$ and $(\log\chi_c,\log(-\mathcal U_c))$. Four conditions at $\rho_{\rm IR}$ match `center_series` through $\rho^{10}$. At $R=\rho_{\rm UV}$ the first tail corrections give the Robin conditions

$$
y'(R)=-\frac{4\mathcal U(R)}{\lambda},\qquad
v'(R)=-\frac{2\chi(R)^2}{\lambda\mathcal U(R)}.
$$

[run_generic.py](../numerics/generic_b/collocation/run_generic.py) starts at the exact solution and merges $10^{j/24}$ for $j=0,\ldots,24$ with the table values of $b$, giving [32 distinct points](../data/raw/generic_b/collocation/continuation.csv). On the next mesh the previous solution seeds the solve with $y\mapsto y+\Delta b\,\rho$ and $y'\mapsto y'+\Delta b$, preserving $\chi$.

The initial 401 nodes have fractional positions $(e^{5j/400}-1)/(e^5-1)$ on $[0.01/b,11]$. The tolerance is $2\times10^{-9}$, the boundary tolerance is 0.03 times this value and the mesh can grow to 70,000 nodes.

**Shooting.** [run_shooting.py](../numerics/generic_b/shooting/run_shooting.py) starts from the trial $(\chi_c,\mathcal U_c,\gamma,\zeta)=(0.8,-0.55,3,-2.10)$ at $b=1$. It carries forward only its own roots, taking steps of 0.1 through $b=2$, 0.2 through 5 and 0.5 through 10, with the four comparison points inserted.

In [shooting_engine.py](../numerics/generic_b/shooting/shooting_engine.py), `ir_endpoint` retains terms through $\rho^{16}$. With $z=e^{-\rho}$, `uv_endpoint` expands $(\chi/z^\lambda,\mathcal U/z^2)$ in $z^{2n+2bm}$ for $0\le n\le8$, $0\le m\le4$. `Problem.match` integrates from both endpoints with DOP853, converts the inward solution to physical fields and matches $(\chi,\chi',\mathcal U,\mathcal U')$ at $\rho_m=\max(0.22,1.4/\sqrt b)$. It divides the mismatch componentwise by $(b^2,b^3,b^2,b^3)$.

The hybrid root solver varies $(\log(\chi_c/b^2),\mathcal U_c/b^2,\log\gamma,\zeta/b^2)$. Complex-step differentiation of endpoint data with step $10^{-25}$ initializes the variational equations for the Jacobian. The root tolerance is $2\times10^{-10}$, with up to 120 function calls.

The continuation uses $[0.001/b,7]$ and relative tolerance $10^{-10}$. The absolute tolerance is 0.002 times the relative tolerance and the maximum step is $\min(0.08,0.6/b)$. `Problem.solve` accepts a match if the scaled residual has maximum norm below $\max(10^{-8},50\,\mathrm{rtol})$, $\chi_c>10^{-4}$ and $\chi$ is positive at 1,201 equally spaced radii.

## Tail amplitudes and half-density radius

Shooting determines both tails by matching. For collocation, `solve` integrates the interpolated derivative variables starting from the inner values of $y,v$. It extracts

$$
\gamma\simeq\frac{e^{y(R)}}{1+2\mathcal U(R)/\lambda},\qquad
\zeta\simeq-e^{v(R)}-\frac{\gamma^2}{b\lambda}e^{-2bR},\qquad
\eta=-\frac{\zeta}{2}.
$$

In [selected_coefficients.csv](../data/raw/generic_b/selected_coefficients.csv), `X`, `A_center`, `u2`, `sigma` and `gamma` correspond to $\chi_c,\mathcal U_c,\zeta,\eta,\gamma$, respectively. The raw `zeta` column there denotes the subleading scalar coefficient $-4\eta\gamma/(1+b)$.

The flux $F$ measures the enclosed winding density. The Poisson equation implies

$$
F(\rho)=w\mathcal U'=4\int_0^\rho w(t)\chi(t)^2\,dt,\qquad
F'=4w\chi^2,\qquad F(\infty)=\eta.
$$

[`half_density`](../reproduce.py) uses these values and slopes for cubic Hermite interpolation on the exported profiles and finds $F(\rho_{1/2})=\eta/2$ with Brent's method. The last column is $R_{1/2}/\ell=\rho_{1/2}$. The raw `half_radius` instead solves $\chi=\chi_c/2$. At $b=1$, $F=\tanh^2\rho$ gives the analytic radius $\operatorname{artanh}(1/\sqrt2)$.

**Integral checks.** The density integral checks $\eta$. Using the Wronskian with the center-regular free solution $R_b=P_{(b-1)/2}(\cosh 2\rho)$, [`gamma_integral`](../numerics/generic_b/collocation/run_generic.py) evaluates

$$
\gamma=-\frac{16}{b\mathcal C_b}\int_0^\infty wR_b\mathcal U\chi\,d\rho,\qquad
\mathcal C_b=\frac{\Gamma(b/2)}{\sqrt\pi\,\Gamma((b+1)/2)}.
$$

Both integrals use the center series below the inner cutoff. Above $R$ the collocation calculation adds $\gamma^2 e^{-2bR}/(2b)$ to the density and $I(R)(1-\zeta e^{-2R}/\lambda)/2$ to the Wronskian integral, where $I=wR_b\mathcal U\chi$.

The largest relative discrepancy for either extraction is $1.39\times10^{-11}$ over the nine selected numerical profiles. Across the 32 initial continuation solves the maximum for $\gamma$ is $1.52\times10^{-11}$ at $b\simeq1.33352$.

## Refinement and comparison

At $b=1.25,2.5,3.7,10$, each method restarts from its own converged continuation solution. The entries below give $(b\rho_{\rm IR},R,\mathrm{tol},N)$ for collocation and $(b\rho_{\rm IR},R,\mathrm{rtol})$ for shooting. $N$ counts initial nodes.

| Level | [Collocation](../data/raw/generic_b/collocation/refinement.csv) | [Shooting](../data/raw/generic_b/shooting/refinement.csv) |
|---|---|---|
| 1 | `0.03, 7, 2e-8, 201` | `0.003, 5, 1e-8` |
| 2 | `0.01, 9, 2e-9, 351` | `0.001, 7, 1e-10` |
| 3 | `0.003, 11, 2e-10, 601` | `0.0003, 9, 3e-12` |

For each method and temperature the spread is the range of a coefficient across the three levels divided by its absolute value at level 3. The largest spread in either tail is $2.98\times10^{-10}$. At level 3, the maximum relative differences between methods are $1.37\times10^{-12}$ in $\gamma$ and $5.03\times10^{-13}$ in $\zeta$.

The finest collocation values replace the four initial solves in [Table 1](../data/table1.csv) and the [curves for Figures 2 and 4](../data/curves.csv). Both use the analytic endpoint. Figure 4 plots the normalized entropy $\eta$.

[reconcile.py](../numerics/generic_b/reconcile.py) evaluates each finest shooting solution on the collocation grid up to $R=9$. The grid combines 501 uniform points on $[0,11]$, 301 logarithmic points from $\rho_{\rm IR}/100$ to 3 and the collocation inner cutoff. Removing duplicates and applying the shooting cutoff leaves 712 radii per temperature.

For each field the reported metric is the maximum absolute difference divided by the magnitude of its collocation center value. The largest discrepancy is $1.67\times10^{-12}$. [check_shooting.py](../numerics/generic_b/shooting/check_shooting.py) repeats the match at $0.8\rho_m$ and $1.2\rho_m$ and differentiates the dense-output polynomials to check the equations.

## Full fields and local rank

The raw profile columns `chi1` and `phi1` through `phi4` store the rescaled $\chi$ and four relative perturbations $f_i$ in the centered coordinate. Write $s=\sinh\rho$, $c=\cosh\rho$. On the source-free branch, [`profile`](../numerics/generic_b/collocation/run_generic.py) reconstructs

$$
(f_1,f_2,f_3,f_4)=(c^2\mathcal U,c^2\mathcal U,s^2\mathcal U,s^2\mathcal U+\eta).
$$

To obtain the paper's additive perturbations in the original coordinate, restore the shift $\rho_0=\zeta/(4k)+O(k^{-2})$. At the order retained this gives

$$
(\phi_1,\phi_2,\phi_3,\phi_4)
=(cf_1,s^2f_2,s^2f_3,-cf_4)-\frac{\zeta}{4}(s,cs,cs,s).
$$

The five-equation residuals use the relative fields and divide each absolute residual by $1+|\mathrm{lhs}|+\sum_j|r_j|$ for right-hand terms $r_j$. The maximum is $9.05\times10^{-10}$ on the selected profiles.

[`full_rhs`](../numerics/reconstruction_audit/full_evolution/check_full_evolution.py) evolves all five fields without imposing their reconstruction, starting from the solved center amplitudes and a separate series through $\rho^{12}$. The [interior tests](../data/raw/reconstruction_audit/full_evolution/refinement.csv) stop at $\min(3,12/b)$ to limit outward amplification of source errors. They include two perturbed center choices alongside `source_free`. In these tests only, `eta` labels $f_2(0)-f_1(0)$, which vanishes for `source_free`. The largest reconstruction discrepancy at the finest level is $1.097\times10^{-11}$.

[`residual_independent`](../numerics/count_btz/numerics/check_matching_rank.py) integrates the four matching variables without sensitivities. Symmetric differences at $b=1,1.25,2.5,10$ give [rank four](../data/raw/count_btz/numerics/refinement.csv). This supports local isolation in the chosen gauge. The numerical comparisons give empirical accuracy estimates and leave global uniqueness open.

## Limits in Section 3.5

**Near unity.** [check_generic_identities.py](../numerics/generic_b/analytic/check_generic_identities.py) evaluates the hypergeometric linear response at $\mu=0$ and the digamma expressions for the slopes. Differentiating $e^{-(1+b)\rho}$ contributes the term proportional to $\rho$ in the scalar response. The [analytic results](../data/raw/generic_b/analytic/analytic_checks.json) give $\eta'(1)=0.43059259$, $\zeta'(1)=-2\eta'(1)$ and $\gamma'(1)=3.66452646$.

**Large $b$.** In $r=\sqrt{\eta}\,\rho$, [`solve_core`](../numerics/large_b/asymptotics/logarithmic_core.py) solves the limiting flat radial problem with $\Delta_r=\partial_r^2+r^{-1}\partial_r$,

$$
\Delta_r X_0=P_0X_0,\qquad \Delta_r P_0=32X_0^2,\qquad
4\int_0^\infty rX_0^2\,dr=1.
$$

The central derivatives vanish. At the outer cutoff the solver sets $X_0=0$ and imposes the normalization through $rP_0'=8$. The half-density condition is $rP_0'=4$. The [limiting core](../data/raw/large_b/asymptotics/core_refinement.csv) gives $r_{1/2}=0.574076$ and $P_0-8\log r\to c_0\simeq0.352259$ (`mu_star`). Matching to the exterior gives $(b^2-1)/\eta=4\log\eta+c_0+o(1)$.

On the [flat-core grid](../data/raw/large_b/asymptotics/core_profile.csv) for $0\le r\le3$, the rounded approximation to $X_0$ in Section 3.5 has maximum relative error $0.749\%$. This fit concerns the limiting core.

Figure 3 uses the finite-$b$ AdS solution from [solve_branch.py](../numerics/large_b/solve_branch.py). At [$b=50$](../data/raw/large_b/branch_coefficients.csv), $\eta\simeq126.7352$ and $r_{1/2}\simeq0.575145$, hence $R_{1/2}/\ell\simeq0.051089$.

#!/usr/bin/env python3
"""Solve the normalized two-dimensional logarithmic core in the large-b limit.

Use X″ + X′/r = P X and P″ + P′/r = 32 X² with a regular center, X → 0 and
r P′ → 8. The output mu_star = lim(P − 8 log r) is c0 in the paper. The
extended AdS branch is computed separately in solve_branch.py.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.special import expi, lambertw

OUT = Path(__file__).resolve().parent


def solve_core(radius=12.0, tol=1e-10, nodes=601, previous=None):
    """Solve on [0, radius] with the singular radial terms handled by solve_bvp."""

    def rhs(r, y):
        x, xp, p, pp = y
        return np.array([xp, p * x, pp, 32 * x * x])

    def bc(ya, yb):
        return np.array([ya[1], ya[3], yb[0], radius * yb[3] - 8])

    grid = np.linspace(0, radius, nodes)
    if previous is None:
        x = np.exp(-grid * grid)
        # A Gaussian gives this exact regular logarithmic Poisson potential.
        wp = np.zeros_like(grid)
        wp[1:] = -np.expm1(-2 * grid[1:] ** 2) / grid[1:]
        w = np.empty_like(grid)
        w[0] = -(np.euler_gamma + np.log(2)) / 2
        w[1:] = np.log(grid[1:]) - expi(-2 * grid[1:] ** 2) / 2
        p = 8 * w + 4 * np.euler_gamma - 2
        y = np.array([x, -2 * grid * x, p, 8 * wp])
    else:
        y = previous.sol(grid)
    sol = solve_bvp(
        rhs,
        bc,
        grid,
        y,
        S=np.diag([0.0, -1.0, 0.0, -1.0]),
        tol=tol,
        bc_tol=tol * 0.1,
        max_nodes=50000,
    )
    if not sol.success:
        raise RuntimeError(sol.message)

    def integrate(fun):
        return quad(fun, 0, radius, epsabs=2e-12, epsrel=2e-12, limit=500)[0]

    mu = float(sol.y[2, -1] - 8 * np.log(radius))
    norm = integrate(lambda r: 4 * r * sol.sol(r)[0] ** 2)
    kinetic = integrate(lambda r: r * sol.sol(r)[1] ** 2)
    potential = integrate(lambda r: r * (sol.sol(r)[2] - mu) * sol.sol(r)[0] ** 2 / 8)
    curvature_moment = integrate(lambda r: r**4 * sol.sol(r)[0] ** 2 * sol.sol(r)[3])
    mu1_moment = -4 / 3 + 4 * curvature_moment / 3
    # These use independent quadrature, not the endpoint flux normalization.
    virial = kinetic - 0.5
    integrated_scalar = kinetic + 8 * potential + mu * norm / 4
    probe = (sol.x[:-1, None] + np.diff(sol.x)[:, None] * np.array([0.173, 0.419, 0.781])).ravel()
    y = sol.sol(probe)
    dy = sol.sol(probe, 1)
    want = rhs(probe, y)
    want[1] -= y[1] / probe
    want[3] -= y[3] / probe
    residual = float(np.max(abs(dy - want) / (1 + abs(dy) + abs(want))))
    record = dict(
        radius=radius,
        tol=tol,
        initial_nodes=nodes,
        final_nodes=int(sol.x.size),
        X0=float(sol.y[0, 0]),
        P0=float(sol.y[2, 0]),
        mu_star=mu,
        norm_quadrature=norm,
        kinetic=kinetic,
        virial_residual=virial,
        curvature_moment=curvature_moment,
        mu1_from_moment=mu1_moment,
        integrated_scalar_residual=integrated_scalar,
        boundary_residual=float(max(abs(bc(sol.y[:, 0], sol.y[:, -1])))),
        offgrid_first_order_residual=residual,
        scalar_min=float(np.min(sol.sol(np.linspace(0, radius, 4001))[0])),
        outer_scalar_derivative=float(sol.y[1, -1]),
    )
    return sol, record


def solve_first_curvature(core, radius, tol=2e-10, nodes=601):
    """Independent linear BVP for the first correction in 1/sigma.

    X=X0+X1/sigma, P=P0+P1/sigma, and P1~mu1-8 r^2/3.
    The normalization 4 integral w_sigma X^2=1 removes a log tail in P1.
    """

    def rhs(r, y):
        x, xp, p, pp = core.sol(r)
        z, zp, h, hp = y
        return np.array([zp, p * z + x * h - 4 * r * xp / 3, hp, 64 * x * z - 4 * r * pp / 3])

    def bc(a, b):
        return np.array([a[1], a[3], b[0], b[3] + 16 * radius / 3])

    grid = np.linspace(0, radius, nodes)
    y = np.zeros((4, nodes))
    y[2] = -8 * grid**2 / 3
    y[3] = -16 * grid / 3
    sol = solve_bvp(
        rhs,
        bc,
        grid,
        y,
        S=np.diag([0.0, -1.0, 0.0, -1.0]),
        tol=tol,
        bc_tol=tol * 0.1,
        max_nodes=50000,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    norm1 = quad(
        lambda r: 8 * r * core.sol(r)[0] * sol.sol(r)[0] + 8 * r**3 * core.sol(r)[0] ** 2 / 3,
        0,
        radius,
        epsabs=2e-12,
        epsrel=2e-12,
        limit=500,
    )[0]
    r = (sol.x[:-1, None] + np.diff(sol.x)[:, None] * np.array([0.173, 0.419, 0.781])).ravel()
    y = sol.sol(r)
    dy = sol.sol(r, 1)
    target = rhs(r, y)
    target[1] -= y[1] / r
    target[3] -= y[3] / r
    rec = dict(
        radius=radius,
        tol=tol,
        final_nodes=int(sol.x.size),
        mu1_from_linear_bvp=float(sol.y[2, -1] + 8 * radius**2 / 3),
        normalization_linear_residual=norm1,
        boundary_residual=float(max(abs(bc(sol.y[:, 0], sol.y[:, -1])))),
        offgrid_first_order_residual=float(np.max(abs(dy - target) / (1 + abs(dy) + abs(target)))),
    )
    return sol, rec


def leading_sigma(m, mu_star):
    """Leading matched relation m=sigma*(4 log sigma+mu_star), m>0."""
    return float(m / (4 * lambertw(m * np.exp(mu_star / 4) / 4).real))


def main():
    records = []
    correction_records = []
    selected = None
    for radius, tol, nodes in [
        (6.0, 1e-8, 301),
        (8.0, 1e-9, 401),
        (10.0, 1e-10, 501),
        (12.0, 2e-11, 601),
        (16.0, 2e-11, 801),
    ]:
        sol, rec = solve_core(radius, tol, nodes)
        records.append(rec)
        selected = sol
        print(json.dumps(rec), flush=True)
        corr, crec = solve_first_curvature(sol, radius)
        crec["mu1_from_moment"] = rec["mu1_from_moment"]
        crec["linear_minus_moment"] = crec["mu1_from_linear_bvp"] - rec["mu1_from_moment"]
        correction_records.append(crec)
        print(json.dumps(crec), flush=True)
    result = dict(
        equations="X''+X'/r=P X; P''+P'/r=32 X^2",
        normalization="4 integral_0^infty r X^2 dr=1; r P' -> 8",
        mu_definition="mu_star=lim(P-8 log r)",
        matching="m=sigma*(4 log sigma+mu_star)+mu1+O(sigma^-1), formal matched expansion",
        meaning="Numerical core constant and formal matched asymptotics",
        records=records,
        correction_records=correction_records,
        selected_mu_star=records[-1]["mu_star"],
        selected_mu1=records[-1]["mu1_from_moment"],
        numerical_constant_error_estimate=1e-9,
        error_estimate_scope="Empirical refinement bound",
    )
    (OUT / "core_results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUT / "core_refinement.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (OUT / "curvature_refinement.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(correction_records[0]))
        writer.writeheader()
        writer.writerows(correction_records)
    r = np.linspace(0, 16, 4001)
    x, xp, p, pp = selected.sol(r)
    mu = records[-1]["mu_star"]
    w = (p - mu) / 8
    np.savetxt(
        OUT / "core_profile.csv",
        np.column_stack([r, x, xp, p, pp, w]),
        delimiter=",",
        header="r,X,X_prime,P,P_prime,W",
        comments="",
    )
    x1, x1p, p1, p1p = corr.sol(r)
    np.savetxt(
        OUT / "curvature_profile.csv",
        np.column_stack([r, x1, x1p, p1, p1p]),
        delimiter=",",
        header="r,X1,X1_prime,P1,P1_prime",
        comments="",
    )
    mu1 = records[-1]["mu1_from_moment"]
    predictions = [
        dict(
            b=b,
            m=b * b - 1,
            sigma_leading=leading_sigma(b * b - 1, mu),
            sigma_first_curvature=leading_sigma(b * b - 1 - mu1, mu),
        )
        for b in [2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0, 80.0]
    ]
    (OUT / "leading_predictions.json").write_text(json.dumps(predictions, indent=2) + "\n")


if __name__ == "__main__":
    main()

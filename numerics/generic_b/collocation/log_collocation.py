#!/usr/bin/env python3
"""Solve the positive, nodeless branch by adaptive collocation.

The four first-order variables are y, y', v, v' in Appendix A. The code
uses z for v, m for b²−1, X and A for the center amplitudes, u2 for ζ,
and sigma for η. See run_generic.py for the continuation used in Table 1.
"""
import math

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.optimize import brentq

# PC[j] multiplies rho**(2*j-1) in 2*coth(2*rho) - 1/rho.
PC = [0] + [
    16.0**j * float(v) / math.factorial(2 * j)
    for j, v in enumerate([0, 1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730, 7 / 6])
    if j
]


def center_series(X, A, m, r, nmax=6):
    """Evaluate chi, chi′, U and U′ at a positive inner radius through order 2(nmax−1)."""
    xx = np.zeros(nmax)
    uu = np.zeros(nmax)
    xx[0] = X
    uu[0] = A
    for n in range(1, nmax):
        xx[n] = (
            m * xx[n - 1]
            + 8 * sum(uu[j] * xx[n - 1 - j] for j in range(n))
            - sum(PC[j] * 2 * (n - j) * xx[n - j] for j in range(1, n))
        ) / (4 * n * n)
        uu[n] = (
            4 * sum(xx[j] * xx[n - 1 - j] for j in range(n))
            - sum(PC[j] * 2 * (n - j) * uu[n - j] for j in range(1, n))
        ) / (4 * n * n)
    nn = np.arange(nmax)
    w = r ** (2 * nn)
    return xx @ w, xx @ (2 * nn * w / r), uu @ w, uu @ (2 * nn * w / r)


def solve(b, ri=None, ro=10.0, tol=1e-9, nodes=401, seed=None):
    """Return a diagnostic record, the SciPy solution and a physical field evaluator.

    ri and ro are dimensionless radial cutoffs. Pass a preceding SciPy solution
    as seed for continuation. The default seed uses the analytic b = 1 profile.
    For the exact Table 1 cutoffs and solver settings, use run_generic.py.
    """
    if b < 1:
        raise ValueError("This study is restricted to b>=1")
    if ri is None:
        ri = 1e-2 / b
    lam = 1 + b
    m = b * b - 1
    # y=log(x)+lam*r, p=y', z=log(-U)+2*r, q=z'.
    def fun(r, Y, par):
        y, p, z, q = Y
        drag = 2 / np.tanh(2 * r)
        u = -np.exp(z - 2 * r)
        xx_over_u = -np.exp(2 * y - z - 2 * b * r)
        gap = 4 / np.expm1(4 * r)
        return np.array(
            [
                p,
                (2 * lam - drag) * p - p * p + lam * gap + 8 * u,
                q,
                (4 - drag) * q - q * q + 2 * gap + 4 * xx_over_u,
            ]
        )

    def bc(ya, yb, par):
        """Match the regular series at the center and the first tail corrections at ro."""
        X, A = np.exp(par[0]), -np.exp(par[1])
        x, xp, u, up = center_series(X, A, m, ri)
        if x <= 0 or u >= 0:
            return np.full(6, 1e10)
        # Leading fast-tail correction; omitted terms decrease as e^(-4 ro).
        ur = -np.exp(yb[2] - 2 * ro)
        xr2_over_ur = -np.exp(2 * yb[0] - yb[2] - 2 * b * ro)
        return np.array(
            [
                ya[0] - np.log(x) - lam * ri,
                ya[1] - xp / x - lam,
                ya[2] - np.log(-u) - 2 * ri,
                ya[3] - up / u - 2,
                yb[1] + 4 * ur / lam,
                yb[3] + 2 * xr2_over_ur / lam,
            ]
        )

    r = ri + (ro - ri) * np.expm1(np.linspace(0, 5, nodes)) / np.expm1(5)
    r[0] = ri
    r[-1] = ro
    if seed is None:
        f = 1 / np.cosh(r) ** 2
        Y = np.array(
            [
                np.log(f / np.sqrt(2)) + lam * r,
                lam - 2 * np.tanh(r),
                np.log(f / 2) + 2 * r,
                2 - 2 * np.tanh(r),
            ]
        )
        par = np.log([1 / np.sqrt(2), 0.5])
    else:
        Y = seed.sol(r).copy()
        # Preserve the physical starting profile when b changes.
        Y[0] += (b - seed.b) * r
        Y[1] += b - seed.b
        par = seed.p.copy()

    def jac(r, Y, par):
        y, p, z, q = Y
        drag = 2 / np.tanh(2 * r)
        u = -np.exp(z - 2 * r)
        ratio = -np.exp(2 * y - z - 2 * b * r)
        J = np.zeros((4, 4, len(r)))
        J[0, 1] = 1
        J[1, 1] = 2 * lam - drag - 2 * p
        J[1, 2] = 8 * u
        J[2, 3] = 1
        J[3, 0] = 8 * ratio
        J[3, 2] = -4 * ratio
        J[3, 3] = 4 - drag - 2 * q
        return J, np.zeros((4, 2, len(r)))

    sol = solve_bvp(fun, bc, r, Y, p=par, tol=tol, bc_tol=tol * 0.03, max_nodes=70000, fun_jac=jac)
    if not sol.success:
        raise RuntimeError(sol.message)
    sol.b = b
    X, A = np.exp(sol.p[0]), -np.exp(sol.p[1])
    if X < 0.1 or A > -0.1:
        raise RuntimeError("Rejected trivial/near-trivial root")
    # Integrating the independently solved derivative states produces actual C2
    # log fields without differencing rounded near-constant values twice.
    # No derivative or second derivative here is assigned from an equation RHS.
    anti = sol.sol.antiderivative()
    anchor = anti(ri)

    def hy(r):
        return sol.y[0, 0] + anti(r)[1] - anchor[1]

    def hz(r):
        return sol.y[2, 0] + anti(r)[3] - anchor[3]

    def fields(r, second=False):
        """Reconstruct physical fields and first derivatives, optionally including second derivatives."""
        Y = sol.sol(r)
        D = sol.sol(r, 1)
        x = np.exp(hy(r) - lam * r)
        u = -np.exp(hz(r) - 2 * r)
        p = Y[1] - lam
        q = Y[3] - 2
        if second:
            return x, x * p, x * (D[1] + p * p), u, u * q, u * (D[3] + q * q)
        return np.array([x, x * p, u, u * q])

    # Remove the first tail corrections before extracting the amplitudes.
    loggam = hy(ro) - np.log1p(2 * fields(ro)[2] / lam)
    gam = np.exp(loggam)
    u2 = -np.exp(hz(ro)) - gam * gam / (b * lam) * np.exp(-2 * b * ro)
    sigma = -u2 / 2
    w = lambda r: np.sinh(r) * np.cosh(r)
    integ = lambda fn: quad(fn, ri, ro, epsabs=tol * 0.05, epsrel=tol * 0.05, limit=500)[0]
    norm_ir = quad(
        lambda r: np.sinh(r) * np.cosh(r) * center_series(X, A, m, max(r, 1e-30))[0] ** 2,
        0,
        ri,
        epsabs=1e-13,
    )[0]
    tail = np.exp(2 * loggam - 2 * b * ro) / (8 * b)
    sigint = 4 * (integ(lambda r: w(r) * fields(r)[0] ** 2) + norm_ir + tail)
    # This diagnostic records the half-amplitude radius. The top-level
    # driver computes the half-density radius for Table 1 from the flux.
    rhalf = brentq(lambda r: fields(r)[0] - X / 2, ri, ro)
    action = integ(lambda r: w(r) * fields(r)[3] ** 2) + u2 * u2 * np.exp(-2 * ro) / 2

    # Test all five equations at off-mesh radii using the reconstructed derivatives.
    check = np.unique(
        np.r_[
            ri,
            ro,
            np.geomspace(ri, ro, 1701),
            (sol.x[:-1, None] + np.diff(sol.x)[:, None] * np.array([0.173, 0.417, 0.789])).ravel(),
        ]
    )
    x, xp, xpp, u, up, upp = fields(check, True)
    s = np.sinh(check)
    c = np.cosh(check)
    t = s / c
    v = c / s
    fp1 = 2 * s * c * u + c * c * up
    fp3 = 2 * s * c * u + s * s * up
    fpp1 = 2 * (c * c + s * s) * u + 4 * s * c * up + c * c * upp
    fpp3 = 2 * (c * c + s * s) * u + 4 * s * c * up + s * s * upp
    terms = [
        [-(t + v) * xp, (m + 8 * u) * x],
        [-(t + v) * fp1, 4 * t * fp1, -t * fp3, t * fp3, 4 * u, 4 * c * c * x * x],
        [v * fp3, v * fp3, 2 * v * fp1, -(3 * v - t) * fp1, 4 * c * c * x * x],
        [v * fp3, -(2 * v + t) * fp3, 4 * t * fp1, 4 * u, 4 * s * s * x * x],
        [-(v + 2 * t) * fp3, 4 * t * fp1, t * fp3, 4 * u, 4 * s * s * x * x],
    ]
    res = [
        float(
            np.max(
                abs(lhs - np.sum(ts, axis=0)) / (1 + abs(lhs) + np.sum(abs(np.array(ts)), axis=0))
            )
        )
        for lhs, ts in zip([xpp, fpp1, fpp1, fpp3, fpp3], terms)
    ]
    ct = np.array([t * fp1, -2 * t * fp1, -t * fp3, (t + v) * fp3, -2 * u])
    cons = float(np.max(abs(ct.sum(axis=0)) / (1 + abs(ct).sum(axis=0))))
    YY = sol.sol(check)
    DY = sol.sol(check, 1)
    rhs = fun(check, YY, sol.p)
    first = float(np.max(abs(DY - rhs) / (1 + abs(DY) + abs(rhs))))
    raw = sol.sol(check, 2)
    rawres = float(
        max(
            np.max(abs(raw[0] - rhs[1]) / (1 + abs(raw[0]) + abs(rhs[1]))),
            np.max(abs(raw[2] - rhs[3]) / (1 + abs(raw[2]) + abs(rhs[3]))),
        )
    )
    rfit = np.linspace(ro - 2, ro, 150)
    # Fit free amplitudes plus subleading responses without imposing the sigma flux identity.
    E = np.exp(-2 * rfit)
    ug = fields(rfit)[2] * np.exp(2 * rfit)
    # Integer geometric powers and the scalar-driven q^(2b) term.
    powers = sorted(set([0.0, 2.0, 4.0, 2 * b]))
    mat = np.column_stack([np.exp(-p * (rfit - (ro - 2))) for p in powers])
    fit = np.linalg.lstsq(mat, ug, rcond=None)[0]
    sigma_fit = -fit[0] / 2
    # Extract gamma from the log fast amplitude, allowing independent q^2,q^4 terms.
    gf = np.linalg.lstsq(
        np.column_stack([np.ones_like(E), E / E[0], (E / E[0]) ** 2]), hy(rfit), rcond=None
    )[0]
    row = dict(
        b=float(b),
        m=float(m),
        ri=ri,
        ro=ro,
        tol=tol,
        initial_nodes=len(r),
        final_nodes=len(sol.x),
        X=float(X),
        A_center=float(A),
        gamma=float(gam),
        log_gamma=float(loggam),
        u2=float(u2),
        sigma=float(sigma),
        sigma_integral=float(sigint),
        sigma_uv_fit=float(sigma_fit),
        gamma_uv_fit=float(np.exp(gf[0])),
        sigma_flux_relative=float((sigint - sigma) / sigma),
        sigma_fit_relative=float((sigma_fit - sigma) / sigma),
        gamma_fit_relative=float(np.expm1(gf[0] - loggam)),
        half_radius=float(rhalf),
        action=float(action),
        H=float(sigma),
        delta=float(-sigma / 2),
        normalized_all_equation_residual=max(res),
        equation_residuals=res,
        normalized_constraint_residual=cons,
        normalized_first_order_residual=first,
        raw_log_second_residual=rawres,
        integrated_log_profile_change=float(
            max(np.max(abs(hy(check) - YY[0])), np.max(abs(hz(check) - YY[2])))
        ),
        boundary_residual=float(np.max(abs(bc(sol.y[:, 0], sol.y[:, -1], sol.p)))),
        scalar_norm_IR=float(norm_ir),
        scalar_norm_UV=float(tail),
        min_chi=float(np.min(x)),
        max_chi_derivative=float(np.max(xp)),
        test_points=len(check),
    )
    return row, sol, fields

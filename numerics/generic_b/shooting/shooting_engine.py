#!/usr/bin/env python3
"""Two-sided shooting for the coupled scalar and binding potential.

The center and UV series are independent of the collocation implementation.
X and A are the center amplitudes, g is γ, u2 is ζ and sigma is η.
The continuation and refinement driver is run_shooting.py.
"""
import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import root

BERN = [0, 1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730, 7 / 6, -3617 / 510]
PC = [0] + [16.0**j * BERN[j] / math.factorial(2 * j) for j in range(1, 9)]


def ir_endpoint(X, A, b, r, order=8):
    """Evaluate chi, chi′, U, U′ from the regular series through order 2*order."""
    dt = np.result_type(X, A, float)
    x = np.zeros(order + 1, dtype=dt)
    u = np.zeros_like(x)
    x[0] = X
    u[0] = A
    for n in range(1, order + 1):
        x[n] = (
            (b * b - 1) * x[n - 1]
            + 8 * sum(u[j] * x[n - 1 - j] for j in range(n))
            - sum(PC[j] * 2 * (n - j) * x[n - j] for j in range(1, n))
        ) / (4 * n * n)
        u[n] = (
            4 * sum(x[j] * x[n - 1 - j] for j in range(n))
            - sum(PC[j] * 2 * (n - j) * u[n - j] for j in range(1, n))
        ) / (4 * n * n)
    n = np.arange(order + 1)
    w = r ** (2 * n)
    return np.array([x @ w, x @ (2 * n * w / r), u @ w, u @ (2 * n * w / r)])


def uv_endpoint(g, u2, b, r, nn=8, mm=4):
    """Evaluate h, h′, g, g′ in the UV variables of Appendix A at r."""
    # x=q^(1+b) sum x_nm q^(2n+2bm); U=q² sum u_nm q^(2n+2bm).
    # q = exp(-r). The argument g is the leading scalar amplitude gamma.
    dt = np.result_type(g, u2, float)
    x = np.zeros((nn + 1, mm + 1), dtype=dt)
    u = np.zeros_like(x)
    x[0, 0] = g
    u[0, 0] = u2
    lam = b + 1
    for total in range(1, nn + mm + 1):
        for n in range(nn + 1):
            m = total - n
            if not 0 <= m <= mm:
                continue
            d = n + b * m
            sx = 0.0
            su = 0.0
            if n:
                sx = 8 * sum(u[j, k] * x[n - 1 - j, m - k] for j in range(n) for k in range(m + 1))
            if m:
                su = 4 * sum(x[j, k] * x[n - j, m - 1 - k] for j in range(n + 1) for k in range(m))
            for ell in range(1, n // 2 + 1):
                old = n - 2 * ell + b * m
                sx += 4 * (lam + 2 * old) * x[n - 2 * ell, m]
                su += 4 * (2 + 2 * old) * u[n - 2 * ell, m]
            x[n, m] = sx / (4 * d * (b + d))
            u[n, m] = su / (4 * d * (1 + d))
    n, m = np.indices(x.shape)
    p = 2 * n + 2 * b * m
    w = np.exp(-r * p)
    return np.array([np.sum(x * w), np.sum(-p * x * w), np.sum(u * w), np.sum(-p * u * w)])


class Problem:
    """Match the two shots for a fixed b.

    The ri argument specifies b times the inner radius. The attributes
    self.ri, self.rm and self.ro store the actual radii used by DOP853.
    """

    def __init__(self, b, ri=0.001, ro=7.0, rm=None, tol=1e-10):
        self.b = b
        self.ri = ri / b
        self.ro = ro
        self.rm = rm or max(0.22, 1.4 / np.sqrt(b))
        self.tol = tol
        self.calls = 0
        self.last = None
        self.scale = np.array([b * b, b**3, b * b, b**3])

    def params(self, p):
        return (
            self.b * self.b * np.exp(p[0]),
            self.b * self.b * p[1],
            np.exp(p[2]),
            self.b * self.b * p[3],
        )

    def rhs(self, r, y, side):
        """Propagate the state and its sensitivities to the two parameters on this side."""
        b = self.b
        la = b + 1
        d = 2 / np.tanh(2 * r)
        x, p, u, v = y[:4]
        if side == "ir":
            out = np.array([p, (b * b - 1 + 8 * u) * x - d * p, v, 4 * x * x - d * v])
            J = np.array(
                [[0, 1, 0, 0], [b * b - 1 + 8 * u, -d, 8 * x, 0], [0, 0, 0, 1], [8 * x, 0, 0, -d]]
            )
        else:
            q2 = np.exp(-2 * r)
            qb = np.exp(-2 * b * r)
            out = np.array(
                [
                    p,
                    (2 * la - d) * p + la * (d - 2) * x + 8 * q2 * u * x,
                    v,
                    (4 - d) * v + 2 * (d - 2) * u + 4 * qb * x * x,
                ]
            )
            J = np.array(
                [
                    [0, 1, 0, 0],
                    [la * (d - 2) + 8 * q2 * u, 2 * la - d, 8 * q2 * x, 0],
                    [0, 0, 0, 1],
                    [8 * qb * x, 0, 2 * (d - 2), 4 - d],
                ]
            )
        if len(y) == 4:
            return out
        return np.r_[out, (J @ y[4:].reshape(4, 2)).ravel()]

    def endpoint(self, p, side):
        X, A, g, u2 = self.params(p)
        return (
            ir_endpoint(X, A, self.b, self.ri)
            if side == "ir"
            else uv_endpoint(g, u2, self.b, self.ro)
        )

    def initial(self, p, side):
        """Compute endpoint sensitivities by complex-step differentiation."""
        y = self.endpoint(p, side)
        j = np.empty((4, 2))
        inds = [0, 1] if side == "ir" else [2, 3]
        for k, i in enumerate(inds):
            pc = np.array(p, dtype=complex)
            pc[i] += 1e-25j
            j[:, k] = self.endpoint(pc, side).imag / 1e-25
        return np.r_[y, j.ravel()]

    def match(self, p):
        """Return the scaled four-component mismatch and its Jacobian."""
        if self.last is not None and np.array_equal(p, self.last):
            return self.res, self.jac
        self.calls += 1
        opts = dict(
            method="DOP853",
            rtol=self.tol,
            atol=self.tol * 0.002,
            max_step=min(0.08, 0.6 / self.b),
            dense_output=True,
        )
        ir = solve_ivp(
            lambda r, y: self.rhs(r, y, "ir"), (self.ri, self.rm), self.initial(p, "ir"), **opts
        )
        uv = solve_ivp(
            lambda r, y: self.rhs(r, y, "uv"), (self.ro, self.rm), self.initial(p, "uv"), **opts
        )
        if not (ir.success and uv.success):
            raise RuntimeError("Integration failed: " + ir.message + " / " + uv.message)
        la = self.b + 1
        r = self.rm
        # Convert the rescaled inward shot to the physical fields and derivatives.
        T = np.array(
            [
                [np.exp(-la * r), 0, 0, 0],
                [-la * np.exp(-la * r), np.exp(-la * r), 0, 0],
                [0, 0, np.exp(-2 * r), 0],
                [0, 0, -2 * np.exp(-2 * r), np.exp(-2 * r)],
            ]
        )
        self.res = (ir.y[:4, -1] - T @ uv.y[:4, -1]) / self.scale
        self.jac = (
            np.column_stack([ir.y[4:, -1].reshape(4, 2), -T @ uv.y[4:, -1].reshape(4, 2)])
            / self.scale[:, None]
        )
        self.last = np.array(p)
        self.ir = ir
        self.uv = uv
        return self.res, self.jac

    def profile(self, r):
        """Return chi, chi′, U, U′ on either side of the matching point."""
        r = np.atleast_1d(r)
        out = np.empty((4, len(r)))
        left = r <= self.rm
        if left.any():
            out[:, left] = self.ir.sol(r[left])[:4]
        if (~left).any():
            rr = r[~left]
            y = self.uv.sol(rr)[:4]
            la = self.b + 1
            out[:, ~left] = [
                np.exp(-la * rr) * y[0],
                np.exp(-la * rr) * (y[1] - la * y[0]),
                np.exp(-2 * rr) * y[2],
                np.exp(-2 * rr) * (y[3] - 2 * y[2]),
            ]
        return out

    def solve(self, p):
        """Find a root in log(X/b²), A/b², log(gamma), u2/b²."""
        result = root(
            lambda p: self.match(p)[0],
            p,
            jac=lambda p: self.match(p)[1],
            method="hybr",
            options={"xtol": 2e-10, "maxfev": 120},
        )
        res, jac = self.match(result.x)
        X, A, g, u2 = self.params(result.x)
        r = np.linspace(self.ri, self.ro, 1201)
        y = self.profile(r)
        norm = float(max(abs(res)))
        accept = norm < max(1e-8, 50 * self.tol) and X > 1e-4 and np.min(y[0]) > 0
        sv = np.linalg.svd(jac, compute_uv=False)
        # Leading endpoint estimates. The driver also integrates the full series.
        integ = lambda rr: 4 * np.sinh(rr) * np.cosh(rr) * float(self.profile([rr])[0, 0]) ** 2
        flux0 = 2 * X * X * self.ri**2
        flux1, e1 = quad(integ, self.ri, self.rm, epsabs=1e-9, epsrel=2e-10, limit=100)
        flux2, e2 = quad(integ, self.rm, self.ro, epsabs=1e-9, epsrel=2e-10, limit=100)
        tail = g * g * np.exp(-2 * self.b * self.ro) / (2 * self.b)
        row = dict(
            b=self.b,
            ri=self.ri,
            ro=self.ro,
            rm=self.rm,
            rtol=self.tol,
            accepted=bool(accept),
            root_success=bool(result.success),
            message=str(result.message),
            X=float(X),
            A=float(A),
            gamma=float(g),
            u2=float(u2),
            sigma=float(-u2 / 2),
            sigma_flux=flux0 + flux1 + flux2 + tail,
            matching_residual=norm,
            singular_values=sv.tolist(),
            jacobian_rank=int(np.linalg.matrix_rank(jac)),
            jacobian_condition=float(sv[0] / sv[-1]),
            calls=self.calls,
            parameters=result.x.tolist(),
        )
        return row, result.x

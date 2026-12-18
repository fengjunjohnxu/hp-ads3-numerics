#!/usr/bin/env python3
"""Integrate the full five-field system from the matched center data.

Solve the regular series recursively from all five ODEs. Compare the evolved
fields with their reconstruction inside the integration interval. The raw
variable eta here denotes the center offset phi2(0) - phi1(0). The integrated
density of the paper is sigma.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline

OUT = Path(__file__).resolve().parent


def locate_reference(out=OUT):
    """Locate the selected collocation coefficients and the four shooting profiles."""
    reference = Path(out).resolve().parents[1] / "generic_b"
    required = [reference / "selected_coefficients.csv"]
    required.extend(reference / "shooting" / f"profile_b{b:g}.csv" for b in [1.25, 2.5, 3.7, 10.0])
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the two solvers and reconcile.py first.")
    return reference


REFERENCE = OUT.parents[1] / "generic_b"
DEG = 14


def pad(v):
    return np.pad(v, (0, max(0, DEG + 1 - len(v))))[: DEG + 1]


def mul(a, b):
    return pad(np.convolve(a, b))


def der(a):
    return pad(np.arange(1, len(a)) * a[1:])


r = sp.symbols("r")
T = np.array(
    [
        float(sp.expand(sp.series(sp.tanh(r), r, 0, DEG + 1).removeO()).coeff(r, j))
        for j in range(DEG + 1)
    ]
)
V = np.array(
    [
        float(sp.expand(sp.series(sp.coth(r) - 1 / r, r, 0, DEG + 1).removeO()).coeff(r, j))
        for j in range(DEG + 1)
    ]
)
S2 = np.array([0 if j == 0 or j % 2 else 2 ** (j - 1) / math.factorial(j) for j in range(DEG + 1)])
C2 = S2.copy()
C2[0] = 1.0


def v_times_der(a):
    d = der(a)
    return pad(d[1:]) + mul(V, d)


def series_residual(a, b):
    """Coefficients of y'' minus the five original full-system right sides."""
    x, f1, f2, f3, f4 = a
    xp, p1, p2, p3, p4 = [der(v) for v in a]
    v1, v2, v3, v4 = [v_times_der(v) for v in [f1, f2, f3, f4]]
    w = f1 - 2 * f2 + f3
    u = mul(C2, f1) + mul(S2, f3 - 2 * f2)
    xx = mul(x, x)
    rhs = np.array(
        [
            -mul(T, xp) - v_times_der(x) + (b * b - 1) * x + 8 * mul(u, x),
            -mul(T, p1) - v1 + 4 * mul(T, p2) - mul(T, p3) + mul(T, p4) - 4 * w + 4 * mul(C2, xx),
            v4 + v3 + 2 * v1 - 3 * v2 + mul(T, p2) + 4 * mul(C2, xx),
            v4 - 2 * v3 - mul(T, p3) + 4 * mul(T, p2) - 4 * w + 4 * mul(S2, xx),
            -v4 - 2 * mul(T, p4) + 4 * mul(T, p2) + mul(T, p3) - 4 * w + 4 * mul(S2, xx),
        ]
    )
    return np.array([der(der(v)) for v in a]) - rhs


def center_coefficients(b, X, A, F, H, nmax=6):
    a = np.zeros((5, DEG + 1))
    a[:, 0] = [X, A, F, 0, H]
    matrices = []
    for n in range(1, nmax + 1):
        j = 2 * n
        target = j - 2
        baseline = series_residual(a, b)[:, target]
        # Indicial matrix is independent of lower coefficients. Computing it
        # on zero data avoids subtracting large nonlinear center coefficients.
        zero = np.zeros_like(a)
        cols = []
        for k in range(5):
            trial = zero.copy()
            trial[k, j] = 1
            cols.append(series_residual(trial, b)[:, target])
        matrix = np.column_stack(cols)
        a[:, j] = np.linalg.solve(matrix, -baseline)
        matrices.append(float(np.linalg.cond(matrix)))
    return a, matrices


def center_eval(a, rr):
    return np.ravel(
        np.column_stack(
            [
                np.polynomial.polynomial.polyval(rr, a.T),
                np.polynomial.polynomial.polyval(rr, np.array([der(v) for v in a]).T),
            ]
        )
    )


def full_rhs(rr, y, b):
    # No reconstruction relation is imposed in this evolution function.
    x, xp, f1, p1, f2, p2, f3, p3, f4, p4 = y
    s = np.sinh(rr)
    c = np.cosh(rr)
    t = s / c
    v = c / s
    w = f1 - 2 * f2 + f3
    u = c * c * f1 + s * s * (f3 - 2 * f2)
    return np.array(
        [
            xp,
            -(t + v) * xp + (b * b - 1 + 8 * u) * x,
            p1,
            -(t + v) * p1 + 4 * t * p2 - t * p3 + t * p4 - 4 * w + 4 * c * c * x * x,
            p2,
            v * (p4 + p3 + 2 * p1) - (3 * v - t) * p2 + 4 * c * c * x * x,
            p3,
            v * p4 - (2 * v + t) * p3 + 4 * t * p2 - 4 * w + 4 * s * s * x * x,
            p4,
            -(v + 2 * t) * p4 + 4 * t * p2 + t * p3 - 4 * w + 4 * s * s * x * x,
        ]
    )


def diagnostics(sol, b, A, X, H, eta, ref, ri):
    rr = np.linspace(max(ri * 2, 0.002 / b), sol.t[-1], 901)
    y = sol.sol(rr)
    x, xp, f1, p1, f2, p2, f3, p3, f4, p4 = y
    s = np.sinh(rr)
    c = np.cosh(rr)
    t = s / c
    v = c / s
    u = c * c * f1 + s * s * (f3 - 2 * f2)
    up = 2 * s * c * (f1 + f3 - 2 * f2) + c * c * p1 + s * s * (p3 - 2 * p2)
    prediction = np.array(
        [
            c * c * u + 2 * eta * s * s,
            c * c * u + eta * (1 + 2 * s * s),
            s * s * u + 2 * eta * s * s,
            s * s * u + 2 * eta * s * s + H,
        ]
    )
    evolved = np.array([f1, f2, f3, f4])
    relative = np.max(np.abs(evolved - prediction) / (1 + np.abs(prediction)))
    terms = np.array([t * (p1 - 2 * p2 - p3), (t + v) * p4, 2 * (f1 - 2 * f2 + f3)])
    constraint = np.max(np.abs(np.sum(terms, axis=0)) / (1 + np.sum(np.abs(terms), axis=0)))
    xr = ref["x"](rr)
    ur = ref["u"](rr)
    referrx = np.max(np.abs(x - xr) / (1 + np.abs(xr)))
    referru = np.max(np.abs(u - ur) / (1 + np.abs(ur)))
    # Also compare at the stored reference grid itself to avoid attributing
    # cubic interpolation error to either differential-equation solver.
    a = ref["data"]
    keep = (a["rho"] >= ri) & (a["rho"] <= sol.t[-1])
    a = a[keep]
    yr = sol.sol(a["rho"])
    sr = np.sinh(a["rho"])
    cr = np.cosh(a["rho"])
    ur_full = cr * cr * yr[2] + sr * sr * (yr[6] - 2 * yr[4])
    nodeerrx = np.max(np.abs(yr[0] - a["chi1"]) / (1 + np.abs(a["chi1"])))
    nodeerru = np.max(np.abs(ur_full - a["U"]) / (1 + np.abs(a["U"])))
    # Differentiate dense-output values; do not set the derivative equal to RHS.
    h = 0.0005 / b
    rd = np.linspace(max(ri + 5 * h, 0.01 / b), sol.t[-1] - 5 * h, 501)
    offsets = np.array([-4, -3, -2, -1, 1, 2, 3, 4])
    weights = np.array([3, -32, 168, -672, 672, -168, 32, -3]) / (840 * h)
    derivative = sum(w * sol.sol(rd + j * h) for j, w in zip(offsets, weights))
    rhs = np.array([full_rhs(a, z, b) for a, z in zip(rd, sol.sol(rd).T)]).T
    residual = np.max(np.abs(derivative - rhs) / (1 + np.abs(derivative) + np.abs(rhs)))
    # U is independently measured from the evolved fields in every diagnostic.
    delta12 = f2 - f1
    delta43 = f4 - f3
    eta_err = np.max(np.abs(delta12 - eta))
    H_err = np.max(np.abs(delta43 - H))
    record = dict(
        max_reconstruction_normalized=float(relative),
        max_constraint_normalized=float(constraint),
        max_reference_chi_normalized=float(referrx),
        max_reference_U_normalized=float(referru),
        max_reference_node_chi_normalized=float(nodeerrx),
        max_reference_node_U_normalized=float(nodeerru),
        dense_output_all_first_order_residual=float(residual),
        max_eta_drift=float(eta_err),
        max_H_drift=float(H_err),
        final_eta=float(delta12[-1]),
        final_H=float(delta43[-1]),
        final_growing_mode_coefficient=float((f3[-1] - s[-1] ** 2 * u[-1]) / s[-1] ** 2),
        final_U=float(u[-1]),
        final_chi=float(x[-1]),
    )
    profile = np.column_stack([rr, y.T, u, up])
    return record, profile


def load_reference(b, reference=REFERENCE):
    a = np.genfromtxt(reference / "shooting" / f"profile_b{b:g}.csv", delimiter=",", names=True)
    return {
        "data": a,
        "x": CubicHermiteSpline(a["rho"], a["chi1"], a["chi1_prime"]),
        "u": CubicHermiteSpline(a["rho"], a["U"], a["U_prime"]),
    }


def load_coefficients(reference=REFERENCE):
    with (reference / "selected_coefficients.csv").open() as f:
        return {float(a["b"]): a for a in csv.DictReader(f)}


def main():
    reference = locate_reference()
    data = load_coefficients(reference)
    results = []
    for b in [1.25, 2.5, 3.7, 10.0]:
        row = data[b]
        X = float(row["X"])
        A = float(row["A_center"])
        sigma = float(row["sigma"])
        ref = load_reference(b, reference)
        for case, eta, offset in [
            ("source_free", 0.0, 0.0),
            ("eta_plus", 0.02, 0.0),
            ("eta_minus_H", -0.03, 0.17),
        ]:
            H = sigma + offset
            F = A + eta
            a, cond = center_coefficients(b, X, A, F, H)
            # Explicit check against the independently listed leading center data.
            d = -A + 2 * F
            expected = np.array([X * (b * b - 1 + 8 * A) / 4, d + X * X, d + X * X, d, d])
            center_error = float(np.max(np.abs(a[:, 2] - expected)))
            for refinement, (start, tol, step) in enumerate(
                [(3e-4, 1e-8, 0.045), (1e-4, 1e-10, 0.025), (3e-5, 2e-12, 0.012)]
            ):
                ri = start / b
                ro = min(3.0, 12.0 / b)
                sol = solve_ivp(
                    lambda r, y: full_rhs(r, y, b),
                    (ri, ro),
                    center_eval(a, ri),
                    method="DOP853",
                    rtol=tol,
                    atol=tol * 0.025,
                    dense_output=True,
                    max_step=step / b,
                )
                if not sol.success:
                    raise RuntimeError(sol.message)
                diag, profile = diagnostics(sol, b, A, X, H, eta, ref, ri)
                result = dict(
                    b=b,
                    case=case,
                    eta=eta,
                    H=H,
                    H_minus_sigma=offset,
                    refinement=refinement,
                    ri=ri,
                    ro=ro,
                    rtol=tol,
                    max_step=step / b,
                    steps=len(sol.t),
                    center_rho2_error=center_error,
                    max_series_matrix_condition=max(cond),
                    **diag,
                )
                results.append(result)
                print(json.dumps(result), flush=True)
                if refinement == 2:
                    np.savetxt(
                        OUT / f"profile_b{b:g}_{case}.csv",
                        profile,
                        delimiter=",",
                        header="rho,chi1,chi1_prime,phi1,phi1_prime,phi2,phi2_prime,phi3,phi3_prime,phi4,phi4_prime,U,U_prime",
                        comments="",
                    )
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    with (OUT / "refinement.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print("DONE", len(results))


if __name__ == "__main__":
    main()

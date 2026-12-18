#!/usr/bin/env python3
"""Independent match-location and dense-polynomial residual diagnostics.

Use the shooting roots in this directory. Differentiating DOP853's dense
output polynomials supplies second derivatives independently of the ODEs.
"""
import json
from pathlib import Path

import numpy as np
from run_shooting import accurate_flux
from shooting_engine import Problem

OUT = Path(__file__).resolve().parent


def dense_derivative(interp, r):
    # Differentiate the DOP853 dense output recurrence. The F coefficients
    # and h, y_old attributes follow the SciPy 1.13.1 implementation.
    x = (np.asarray(r) - interp.t_old) / interp.h
    v = np.zeros((len(x), len(interp.y_old)))
    d = np.zeros_like(v)
    for i, f in enumerate(reversed(interp.F)):
        v += f
        if i % 2 == 0:
            d = d * x[:, None] + v
            v *= x[:, None]
        else:
            d = d * (1 - x[:, None]) - v
            v *= 1 - x[:, None]
    return (d / interp.h).T


def residuals(problem):
    """Test the reconstructed equations at three interior points in every DOP853 step."""
    chunks = []
    first_order = []
    for side, solution in [("ir", problem.ir), ("uv", problem.uv)]:
        for poly in solution.sol.interpolants:
            r = poly.t_old + (poly.t - poly.t_old) * np.array([0.17, 0.43, 0.79])
            y = poly(r)[:4]
            dy = dense_derivative(poly, r)[:4]
            if side == "ir":
                x, xp, u, up = y
                xpp = dy[1]
                upp = dy[3]
                first_order.extend((abs(dy[0] - xp) / (1 + abs(dy[0]) + abs(xp))).tolist())
                first_order.extend((abs(dy[2] - up) / (1 + abs(dy[2]) + abs(up))).tolist())
            else:
                la = problem.b + 1
                ex = np.exp(-la * r)
                eu = np.exp(-2 * r)
                x = ex * y[0]
                xp = ex * (y[1] - la * y[0])
                xpp = ex * (dy[1] - 2 * la * y[1] + la * la * y[0])
                u = eu * y[2]
                up = eu * (y[3] - 2 * y[2])
                upp = eu * (dy[3] - 4 * y[3] + 4 * y[2])
                first_order.extend((abs(ex * (dy[0] - la * y[0]) - xp) / (1 + abs(xp))).tolist())
                first_order.extend((abs(eu * (dy[2] - 2 * y[2]) - up) / (1 + abs(up))).tolist())
            chunks.append(np.array([r, x, xp, xpp, u, up, upp]))
    r, x, xp, xpp, u, up, upp = np.concatenate(chunks, axis=1)
    s = np.sinh(r)
    c = np.cosh(r)
    t = s / c
    v = c / s
    f1 = c * c * u
    f2 = f1
    f3 = s * s * u
    p1 = c * c * up + 2 * s * c * u
    p2 = p1
    p3 = s * s * up + 2 * s * c * u
    p4 = p3
    pp1 = c * c * upp + 4 * s * c * up + 2 * (s * s + c * c) * u
    pp2 = pp1
    pp3 = s * s * upp + 4 * s * c * up + 2 * (s * s + c * c) * u
    pp4 = pp3
    W = f1 - 2 * f2 + f3
    terms = {
        "chi1": [xpp, (t + v) * xp, -(problem.b**2 - 1) * x, -8 * u * x],
        "phi1": [pp1, (t + v) * p1, -4 * t * p2, t * p3, -t * p4, 4 * W, -4 * c * c * x * x],
        "phi2": [pp2, -v * p4, -v * p3, -2 * v * p1, (3 * v - t) * p2, -4 * c * c * x * x],
        "phi3": [pp3, -v * p4, (2 * v + t) * p3, -4 * t * p2, 4 * W, -4 * s * s * x * x],
        "phi4": [pp4, (v + 2 * t) * p4, -4 * t * p2, -t * p3, 4 * W, -4 * s * s * x * x],
        "constraint": [t * p1, -2 * t * p2, -t * p3, (t + v) * p4, 2 * W],
        "U": [upp, (t + v) * up, -4 * x * x],
    }
    normalized = {
        k: float(np.max(abs(np.sum(a, axis=0)) / (1 + np.sum(abs(np.array(a)), axis=0))))
        for k, a in terms.items()
    }
    return dict(
        sample_count=len(r),
        normalized_residuals=normalized,
        normalized_first_order_consistency=max(first_order),
        derivative_method="analytic differentiation of the DOP853 dense interpolation polynomials",
    )


def main():
    data = json.loads((OUT / "results.json").read_text())
    roots = [r for r in data["cases"] if r["kind"] == "refinement" and r["ro"] == 9]
    rows = []
    for root in roots:
        for factor in [0.8, 1.0, 1.2]:
            p = Problem(root["b"], ri=0.0003, ro=9, tol=3e-12, rm=factor * root["rm"])
            row, params = p.solve(np.array(root["parameters"]))
            if not row["accepted"]:
                raise RuntimeError("Unaccepted matching-radius check")
            accurate_flux(p, row)
            row["matching_radius_factor"] = factor
            row["gamma_relative_change"] = abs(row["gamma"] / root["gamma"] - 1)
            row["sigma_relative_change"] = abs(row["sigma"] / root["sigma"] - 1)
            row.update(residuals(p))
            rows.append(row)
            print(json.dumps(row), flush=True)
            (OUT / "matching_radius_residuals.json").write_text(
                json.dumps({"cases": rows}, indent=2) + "\n"
            )
    summary = {
        "all_matching_rank_four": all(r["jacobian_rank"] == 4 for r in rows),
        "max_gamma_relative_change": max(r["gamma_relative_change"] for r in rows),
        "max_sigma_relative_change": max(r["sigma_relative_change"] for r in rows),
        "max_normalized_all_equation_residual": max(
            r["normalized_residuals"][k]
            for r in rows
            for k in ["chi1", "phi1", "phi2", "phi3", "phi4"]
        ),
        "max_normalized_constraint_residual": max(
            r["normalized_residuals"]["constraint"] for r in rows
        ),
        "max_normalized_first_order_consistency": max(
            r["normalized_first_order_consistency"] for r in rows
        ),
        "max_sigma_flux_relative": max(r["sigma_flux_relative"] for r in rows),
    }
    (OUT / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

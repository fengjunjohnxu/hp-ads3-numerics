#!/usr/bin/env python3
"""Continue the two-sided shooting roots and refine the four comparison points.

The seed at each step comes entirely from the preceding shooting solution.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from shooting_engine import Problem, ir_endpoint, uv_endpoint

OUT = Path(__file__).resolve().parent


def accurate_flux(problem, row):
    """Integrate the density across the center series, both shots and the UV series."""
    b, ri, ro = problem.b, problem.ri, problem.ro
    X, A, g, u2 = row["X"], row["A"], row["gamma"], row["u2"]
    density = lambda r: 4 * np.sinh(r) * np.cosh(r) * float(problem.profile([r])[0, 0]) ** 2
    center = quad(
        lambda r: 4 * np.sinh(r) * np.cosh(r) * float(ir_endpoint(X, A, b, r)[0]) ** 2,
        0,
        ri,
        epsabs=1e-15,
        epsrel=2e-13,
    )[0]
    inner, e1 = quad(density, ri, problem.rm, epsabs=2e-12, epsrel=3e-13, limit=150)
    outer, e2 = quad(density, problem.rm, ro, epsabs=2e-12, epsrel=3e-13, limit=150)

    def tail_density(t):
        if t == 0:
            return 0.0
        h = float(uv_endpoint(g, u2, b, ro - np.log(t))[0])
        return np.exp(-2 * b * ro) * t ** (2 * b - 1) * (1 - np.exp(-4 * ro) * t**4) * h * h

    tail, e3 = quad(tail_density, 0, 1, epsabs=1e-15, epsrel=3e-13, limit=100)
    row["sigma_flux_legacy"] = row["sigma_flux"]
    row["sigma_flux"] = center + inner + outer + tail
    row["sigma_flux_relative"] = abs(row["sigma_flux"] - row["sigma"]) / row["sigma"]
    row["flux_quadrature_error_estimate"] = e1 + e2 + e3
    row["flux_center"] = center
    row["flux_uv_tail"] = tail
    row["c3"] = -5 * row["sigma"] / 6
    row["delta"] = -row["sigma"] / 2


def save_profile(problem, row):
    """Export the finest profile and reconstructed fields in the centered radial coordinate."""
    grid = np.unique(
        np.r_[0, np.geomspace(problem.ri, 0.1, 100), np.linspace(0.1, problem.ro, 1800)]
    )
    values = problem.profile(grid)
    # The exact center series is used where the IVP has not been integrated.
    for j, r in enumerate(grid):
        if r < problem.ri:
            values[:, j] = (
                [row["X"], 0, row["A"], 0]
                if r == 0
                else ir_endpoint(row["X"], row["A"], problem.b, r)
            )
    chi, chip, U, Up = values
    c = np.cosh(grid)
    s = np.sinh(grid)
    relative = np.array([c * c * U, c * c * U, s * s * U, s * s * U + row["sigma"]])
    np.savetxt(
        OUT / ("profile_b%g.csv" % problem.b),
        np.c_[grid, values.T, relative.T],
        delimiter=",",
        header="rho,chi1,chi1_prime,U,U_prime,phi1,phi2,phi3,phi4",
        comments="",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--targets",
        help="Values of b to refine after continuation",
        type=float,
        nargs="+",
        default=[1.25, 2.5, 3.7, 10.0],
    )
    args = ap.parse_args()
    targets = sorted(set(args.targets))
    if min(targets) < 1:
        raise ValueError("Only b>=1 is included.")
    # At b = 1 start away from the exact solution and vary all four amplitudes.
    p = np.array([np.log(0.8), -0.55, np.log(3.0), -2.1])
    previous = 1.0
    schedule = np.unique(
        np.r_[
            1.0,
            np.arange(1.1, min(max(targets), 2.0) + 0.001, 0.1),
            np.arange(2.2, min(max(targets), 5.0) + 0.001, 0.2),
            np.arange(5.5, max(targets) + 0.001, 0.5),
            targets,
        ]
    )
    rows = []
    failures = []
    t0 = time.time()
    meta = {
        "method": "independent two-sided DOP853 with parameter sensitivities",
        "fixed_sources": ["b per case", "zero scalar source", "U infinity zero"],
        "no_collocation_inputs": True,
        "targets": targets,
        "engine_sha256": hashlib.sha256((OUT / "shooting_engine.py").read_bytes()).hexdigest(),
    }

    def store():
        (OUT / "results.json").write_text(
            json.dumps(
                dict(meta, cases=rows, failures=failures, wall_seconds=time.time() - t0), indent=2
            )
            + "\n"
        )
        cols = [
            "kind",
            "b",
            "ri",
            "ro",
            "rm",
            "rtol",
            "accepted",
            "X",
            "A",
            "gamma",
            "u2",
            "sigma",
            "sigma_flux",
            "sigma_flux_relative",
            "matching_residual",
            "jacobian_rank",
            "jacobian_condition",
        ]
        with (OUT / "refinement.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    for b in schedule:
        # Keep the previous physical amplitudes as b changes the parameter scaling.
        b = float(b)
        seed = p.copy()
        seed[0] += 2 * np.log(previous / b)
        seed[1] *= (previous / b) ** 2
        seed[3] *= (previous / b) ** 2
        try:
            problem = Problem(b)
            row, pp = problem.solve(seed)
            row["kind"] = "continuation"
            if not row["accepted"]:
                raise RuntimeError("Unaccepted match: " + repr(row))
            accurate_flux(problem, row)
            rows.append(row)
            p = pp
            previous = b
            print(json.dumps(row), flush=True)
            store()
        except Exception as exc:
            failures.append(dict(b=b, kind="continuation", error=repr(exc)))
            store()
            raise
        if any(abs(b - t) < 1e-9 for t in targets):
            for ro, tol, ri in [(5.0, 1e-8, 0.003), (7.0, 1e-10, 0.001), (9.0, 3e-12, 0.0003)]:
                try:
                    fine = Problem(b, ri=ri, ro=ro, tol=tol)
                    rr, pp = fine.solve(p)
                    rr["kind"] = "refinement"
                    if not rr["accepted"]:
                        raise RuntimeError("Unaccepted match: " + repr(rr))
                    accurate_flux(fine, rr)
                    rows.append(rr)
                    if ro == 9:
                        save_profile(fine, rr)
                    print(json.dumps(rr), flush=True)
                    store()
                except Exception as exc:
                    failures.append(dict(b=b, kind="refinement", ro=ro, rtol=tol, error=repr(exc)))
                    store()
                    raise
    fine = [r for r in rows if r["kind"] == "refinement" and r["ro"] == 9]
    summary = {
        "completed": True,
        "target_count": len(fine),
        "all_matching_rank_four": all(r["jacobian_rank"] == 4 for r in fine),
        "max_fine_matching_residual": max(r["matching_residual"] for r in fine),
        "max_fine_flux_relative": max(r["sigma_flux_relative"] for r in fine),
        "failure_count": len(failures),
        "refinements": [],
    }
    for b in targets:
        rr = [r for r in rows if r["kind"] == "refinement" and abs(r["b"] - b) < 1e-9]
        summary["refinements"].append(
            dict(
                b=b,
                **{
                    k + "_relative_spread": np.ptp([r[k] for r in rr]) / abs(rr[-1][k])
                    for k in ["X", "A", "gamma", "sigma"]
                },
            )
        )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

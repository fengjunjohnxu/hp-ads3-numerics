#!/usr/bin/env python3
"""Continue and refine the collocation branch for Table 1 and Figures 1, 2 and 4.

The two center values are free parameters. The density and Wronskian
integrals independently check the amplitudes inferred from the tails.
"""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from log_collocation import PC, solve
from scipy.integrate import quad
from scipy.special import eval_legendre, gammaln

SOURCE_DIR = Path(__file__).resolve().parent
OUT = SOURCE_DIR


def gamma_integral(row, fields):
    """Independent a posteriori projection onto the regular vacuum solution.

    R_b=P_((b-1)/2)(cosh(2rho)), C_b=Gamma(b/2)/(sqrt(pi)Gamma((b+1)/2)).
    This identity is never a boundary condition of the collocation solve.
    The UV integrand decays as e^(-2rho). Its endpoint value determines
    the tail correction independently of the extracted gamma.
    """
    b = row["b"]
    ri = row["ri"]
    ro = row["ro"]
    tol = row["tol"]
    cb = np.exp(gammaln(b / 2) - 0.5 * np.log(np.pi) - gammaln((b + 1) / 2))

    def integrand(r):
        if r < ri:
            vals = center_full(row["X"], row["A_center"], row["m"], r)
            x = vals[0]
            u = vals[3]
        else:
            x, _, u, _ = fields(r)
        return np.sinh(r) * np.cosh(r) * eval_legendre((b - 1) / 2, np.cosh(2 * r)) * u * x

    interior, err = quad(
        integrand, 0, ro, epsabs=tol * 0.01, epsrel=tol * 0.01, limit=500, points=[ri]
    )
    leading_tail = integrand(ro) / 2
    a2 = 2 * row["u2"] / (1 + b)
    next_tail = -leading_tail * a2 * np.exp(-2 * ro) / 2
    tail = leading_tail + next_tail
    value = -16 * (interior + tail) / (b * cb)
    row.update(
        gamma_integral=float(value),
        gamma_integral_relative=float((value - row["gamma"]) / row["gamma"]),
        gamma_integral_quad_error=float(16 * err / (b * cb)),
        gamma_integral_tail=float(-16 * tail / (b * cb)),
        gamma_integral_tail_first_correction=float(-16 * next_tail / (b * cb)),
    )


def center_full(X, A, m, r, nmax=6):
    """Even center Taylor series and two derivatives, including the origin."""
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

    def values(a):
        return [
            sum(
                a[n] * np.prod(np.arange(2 * n - d + 1, 2 * n + 1)) * r ** (2 * n - d)
                for n in range(nmax)
                if 2 * n >= d
            )
            for d in range(3)
        ]

    return np.array(values(xx) + values(uu))


def profile(row, fields):
    """Sample both fields and the four reconstructed fields on a common radial grid."""
    b = row["b"]
    ri = row["ri"]
    ro = row["ro"]
    rr = np.unique(np.r_[0.0, np.linspace(0, ro, 501), np.geomspace(ri / 100, min(3, ro), 301), ri])
    vals = np.empty((6, len(rr)))
    inside = rr < ri
    vals[:, ~inside] = np.array(fields(rr[~inside], True))
    for i in np.flatnonzero(inside):
        vals[:, i] = center_full(row["X"], row["A_center"], row["m"], rr[i])
    x, xp, xpp, u, up, upp = vals
    s = np.sinh(rr)
    c = np.cosh(rr)
    p1 = c * c * u
    p3 = s * s * u
    p1p = 2 * s * c * u + c * c * up
    p3p = 2 * s * c * u + s * s * up
    p1pp = 2 * (c * c + s * s) * u + 4 * s * c * up + c * c * upp
    p3pp = 2 * (c * c + s * s) * u + 4 * s * c * up + s * s * upp
    return np.column_stack(
        [
            np.full(len(rr), b),
            rr,
            x,
            xp,
            xpp,
            u,
            up,
            upp,
            p1,
            p1p,
            p1pp,
            p1,
            p1p,
            p1pp,
            p3,
            p3p,
            p3pp,
            p3 + row["sigma"],
            p3p,
            p3pp,
        ]
    )


def dump(result, profiles):
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, key in [
        ("coefficients.csv", "cases"),
        ("continuation.csv", "continuation"),
        ("refinement.csv", "refinement"),
        ("separate_scans.csv", "separate_scans"),
        ("profile_parameters.csv", "profile_parameters"),
    ]:
        rows = result[key]
        if rows:
            with (OUT / name).open("w", newline="") as f:
                keys = [k for k in rows[0] if k != "equation_residuals"]
                w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
    if profiles:
        np.savetxt(
            OUT / "profiles.csv",
            np.vstack([profiles[b] for b in sorted(profiles)]),
            delimiter=",",
            header="b,rho,chi1,chi1_prime,chi1_second,U,U_prime,U_second,phi1,phi1_prime,phi1_second,phi2,phi2_prime,phi2_second,phi3,phi3_prime,phi3_second,phi4,phi4_prime,phi4_second",
            comments="",
        )


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--targets",
        "--b-values",
        dest="targets",
        help="Values of b for profile export (default Table 1)",
        type=float,
        nargs="+",
        default=[1, 1.1, 1.25, 1.5, 2, 2.5, 3.7, 5, 10],
    )
    ap.add_argument(
        "--refine",
        help="Subset of targets for joint refinement. Use an empty list to skip joint refinement.",
        type=float,
        nargs="*",
        default=None,
    )
    ap.add_argument(
        "--output-dir",
        help="Output directory (default script directory)",
        type=Path,
        default=SOURCE_DIR,
    )
    args = ap.parse_args()
    if any(b < 1 for b in args.targets):
        ap.error("This continuation requires b>=1.")
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    # With the Table 1 targets, the geometric grid contributes b = 10**(j/24).
    target = sorted(set([1.0] + args.targets))
    path = sorted(
        set(target + np.geomspace(1, max(target), int(np.log(max(target)) / 0.10) + 2).tolist())
    )
    if args.refine is None:
        args.refine = [b for b in [1.25, 2.5, 3.7, 10.0] if b in target]
    if any(b not in target for b in args.refine):
        ap.error("Every refined b must also be in --b-values.")
    result = dict(
        model="M0 leading large-k all-rho fixed-source positive nodeless sector",
        runtime=dict(
            python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__
        ),
        method="logarithmic adaptive collocation with free center amplitudes X and A",
        source_solver_sha256=hashlib.sha256(
            (SOURCE_DIR / "log_collocation.py").read_bytes()
        ).hexdigest(),
        cases=[],
        continuation=[],
        refinement=[],
        separate_scans=[],
        profile_parameters=[],
        failures=[],
    )
    profiles = {}
    saved = {}
    seed = None
    start = time.time()
    for b in path:
        try:
            row, sol, fields = solve(b, ri=0.01 / b, ro=11, tol=2e-9, nodes=401, seed=seed)
            gamma_integral(row, fields)
            seed = sol
            result["continuation"].append(row)
            if b in target:
                result["cases"].append(row)
                saved[b] = sol
                profiles[b] = profile(row, fields)
                result["profile_parameters"].append(row)
            print(
                "CONTINUE",
                b,
                "sigma",
                row["sigma"],
                "gamma",
                row["gamma"],
                "nodes",
                row["final_nodes"],
                flush=True,
            )
        except Exception as e:
            result["failures"].append(dict(stage="continuation", b=b, error=repr(e)))
            dump(result, profiles)
            raise
        dump(result, profiles)
    for b in args.refine:
        if b not in saved:
            raise ValueError("Refinement b must be a target")
        for ri, ro, tol, nodes in [
            (0.03 / b, 7.0, 2e-8, 201),
            (0.01 / b, 9.0, 2e-9, 351),
            (0.003 / b, 11.0, 2e-10, 601),
        ]:
            try:
                row, sol, fields = solve(b, ri=ri, ro=ro, tol=tol, nodes=nodes, seed=saved[b])
                gamma_integral(row, fields)
                result["refinement"].append(row)
                # Use the finest refinement in place of the initial continuation result.
                if tol == 2e-10:
                    profiles[b] = profile(row, fields)
                    result["profile_parameters"] = [
                        r for r in result["profile_parameters"] if r["b"] != b
                    ] + [row]
                print(
                    "REFINE",
                    b,
                    ri,
                    ro,
                    tol,
                    "sigma",
                    row["sigma"],
                    "gamma",
                    row["gamma"],
                    "residual",
                    row["normalized_all_equation_residual"],
                    flush=True,
                )
            except Exception as e:
                result["failures"].append(
                    dict(stage="refinement", b=b, ri=ri, ro=ro, tol=tol, error=repr(e))
                )
                dump(result, profiles)
                raise
            dump(result, profiles)
    # Separately vary each numerical input at the two specified targets.
    for b in [1.25, 3.7]:
        if b not in saved:
            continue
        scans = [("UV cutoff", 0.003 / b, ro, 2e-10, 601) for ro in [5.0, 7.0, 9.0, 11.0]]
        scans += [("IR cutoff", ri / b, 11.0, 2e-10, 601) for ri in [0.03, 0.01, 0.003, 0.001]]
        scans += [("tolerance", 0.003 / b, 11.0, tol, 401) for tol in [2e-7, 2e-8, 2e-9, 2e-10]]
        for kind, ri, ro, tol, nodes in scans:
            try:
                row, _, fields = solve(b, ri=ri, ro=ro, tol=tol, nodes=nodes, seed=saved[b])
                gamma_integral(row, fields)
                row["scan"] = kind
                result["separate_scans"].append(row)
                print("SEPARATE", b, kind, ri, ro, tol, row["sigma"], row["gamma"], flush=True)
            except Exception as e:
                result["failures"].append(
                    dict(
                        stage="separate scan", scan=kind, b=b, ri=ri, ro=ro, tol=tol, error=repr(e)
                    )
                )
                dump(result, profiles)
                raise
            dump(result, profiles)
    result["elapsed_seconds"] = time.time() - start
    result["refinement_summary"] = []
    for b in args.refine:
        rows = [r for r in result["refinement"] if r["b"] == b]
        result["refinement_summary"].append(
            dict(
                b=b,
                relative_sigma_spread=np.ptp([r["sigma"] for r in rows]) / rows[-1]["sigma"],
                relative_gamma_spread=np.ptp([r["gamma"] for r in rows]) / rows[-1]["gamma"],
            )
        )
    dump(result, profiles)
    assert not result["failures"]
    assert max(r["normalized_all_equation_residual"] for r in result["cases"]) < 1e-8
    assert max(abs(r["sigma_flux_relative"]) for r in result["cases"]) < 1e-7


if __name__ == "__main__":
    main()

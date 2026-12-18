#!/usr/bin/env python3
"""Continue the AdS branch to large b, including the b = 50 solution of Figure 3.

This scan uses the same collocation equations as Table 1, with a denser
continuation schedule and a separate output grid for the profiles.
"""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "generic_b" / "collocation"))
from log_collocation import solve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--b-max", type=float, default=100.0, help="Largest b for the extended branch (default 100)"
    )
    p.add_argument("--tol", type=float, default=2e-9)
    p.add_argument(
        "--refine",
        action="store_true",
        help="Also vary cutoffs and tolerances at selected values of b",
    )
    args = p.parse_args()
    if args.b_max < 1:
        p.error("The continuation starts at b = 1.")
    targets = sorted(
        set(
            [1.0, 1.05, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0]
            + np.geomspace(1, args.b_max, max(2, int(np.log(args.b_max) / 0.06) + 1)).tolist()
        )
    )
    targets = [b for b in targets if b <= args.b_max]
    cases = []
    profiles = []
    saved = {}
    failures = []
    seed = None
    for b in targets:
        try:
            row, sol, fields = solve(b, ro=11.0, tol=args.tol, seed=seed)
        except Exception as e:
            failures.append(dict(b=b, error=str(e)))
            print("FAIL", b, str(e), flush=True)
            break
        seed = sol
        cases.append(row)
        saved[b] = sol
        rr = np.unique(np.r_[np.linspace(0, 11, 401), np.geomspace(row["ri"], min(3, 11), 300)])
        rr = rr[rr > 0]
        ff = fields(rr)
        hh = row["H"]
        full = np.array(
            [
                np.cosh(rr) ** 2 * ff[2],
                np.cosh(rr) ** 2 * ff[2],
                np.sinh(rr) ** 2 * ff[2],
                np.sinh(rr) ** 2 * ff[2] + hh,
            ]
        )
        profiles.append(
            [b, 0.0, row["X"], 0.0, row["A_center"], 0.0, row["A_center"], row["A_center"], 0.0, hh]
        )
        profiles.extend(np.column_stack([np.full_like(rr, b), rr, ff.T, full.T]).tolist())
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in [
                        "b",
                        "X",
                        "A_center",
                        "gamma",
                        "sigma",
                        "half_radius",
                        "normalized_all_equation_residual",
                        "sigma_flux_relative",
                        "final_nodes",
                    ]
                }
            ),
            flush=True,
        )
    refinement = []
    if args.refine:
        for b in [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
            if b not in saved:
                continue
            configs = [
                (3e-2 / b, 7.0, 2e-8, 201),
                (1e-2 / b, 9.0, 2e-9, 351),
                (3e-3 / b, 11.0, 2e-10, 601),
            ]
            if b >= 50:
                configs = [
                    (3e-2 / b, 7.0, 2e-7, 201),
                    (1e-2 / b, 9.0, 2e-8, 351),
                    (3e-3 / b, 11.0, 2e-9, 601),
                ]
            for ri, ro, tol, nodes in configs:
                row, _, _ = solve(b, ri=ri, ro=ro, tol=tol, nodes=nodes, seed=saved[b])
                refinement.append(row)
                print(
                    "REFINE",
                    b,
                    ro,
                    row["sigma"],
                    row["gamma"],
                    row["normalized_all_equation_residual"],
                    flush=True,
                )
    out = dict(
        model="M0, leading large-k all-rho equations",
        method="adaptive collocation with free X and A and integrated logarithmic derivatives",
        runtime=dict(
            python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__
        ),
        cases=cases,
        refinement=refinement,
        failures=failures,
    )
    (OUT / "branch_results.json").write_text(json.dumps(out, indent=2) + "\n")
    for name, rows in [("branch_coefficients.csv", cases), ("refinement.csv", refinement)]:
        if rows:
            with (OUT / name).open("w", newline="") as f:
                keys = [k for k in rows[0] if k != "equation_residuals"]
                wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
                wr.writeheader()
                wr.writerows(rows)
    np.savetxt(
        OUT / "profiles.csv",
        profiles,
        delimiter=",",
        header="b,rho,chi,chi_prime,U,U_prime,f1,f2,f3,f4",
        comments="",
    )
    if failures:
        sys.exit(1)
    assert max(r["normalized_all_equation_residual"] for r in cases) < 1e-8
    assert max(abs(r["sigma_flux_relative"]) for r in cases) < 1e-7


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Solve the positive winding branch or reanalyse the archived solutions.

The solver stage never uses the reference data. The final stage compares the
computed observables to the paper and writes the results under build/.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data"

BRANCH = (
    "generic_b/collocation/run_generic.py",
    "generic_b/shooting/run_shooting.py",
    "generic_b/shooting/check_shooting.py",
    "generic_b/reconcile.py",
)
ADDITIONAL = (
    "reconstruction_audit/full_evolution/check_full_evolution.py",
    "count_btz/numerics/check_matching_rank.py",
    "generic_b/analytic/check_generic_identities.py",
    "large_b/asymptotics/logarithmic_core.py",
    "large_b/solve_branch.py",
)


def solve(output, full):
    """Run each driver in isolation from the distributed data and source tree."""
    scripts = BRANCH + ADDITIONAL if full else BRANCH
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "numerics"
        for src in (HERE / "numerics").rglob("*.py"):
            dest = work / src.relative_to(HERE / "numerics")
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dest)
        for i, script in enumerate(scripts, 1):
            print(f"[{i}/{len(scripts)}] {script}", flush=True)
            command = [sys.executable, "-B", str(work / script)]
            if script.endswith("check_matching_rank.py"):
                command.extend(["--shooting-dir", str(work / "generic_b/shooting")])
            with (logs / (Path(script).stem + ".log")).open("w") as log:
                subprocess.run(command, stdout=log, cwd=work, check=True)
        for src in sorted(work.rglob("*")):
            if src.suffix in (".csv", ".json"):
                dest = output / "raw" / src.relative_to(work)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
    return output / "raw"


def rows(path):
    with path.open() as f:
        return {float(row["b"]): row for row in csv.DictReader(f)}


def profiles(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def half_density(p, eta, scalar="chi1"):
    # F = w U', F' = 4 w chi^2. The old half_radius instead solves chi = X/2.
    r = p["rho"]
    w = np.sinh(r) * np.cosh(r)
    flux = CubicHermiteSpline(r, w * p["U_prime"], 4 * w * p[scalar] ** 2)
    return brentq(lambda x: flux(x) - eta / 2, 0, r[-1])


def observables(b, row):
    if b == 1:
        return (1 / math.sqrt(2), -0.5, -2.0, 1.0, 2 * math.sqrt(2))
    # u2 and sigma are the potential coefficient and integrated density.
    return tuple(float(row[k]) for k in ("X", "A_center", "u2", "sigma", "gamma"))


def table_and_curves(branch):
    selected = rows(branch / "selected_coefficients.csv")
    data = profiles(branch / "collocation/profiles.csv")
    table, tex = [], []
    for b, row in sorted(selected.items()):
        chi, u, zeta, eta, gamma = observables(b, row)
        radius = math.asinh(1) if b == 1 else half_density(data[data["b"] == b], eta)
        table.append((b, chi, u, zeta, eta, gamma, radius))
        cells = [format(x, "#.9g") for x in (chi, u, zeta, eta, gamma)]
        if b == 1:
            cells = [r"1/\sqrt{2}", "-1/2", "-2", "1", r"2\sqrt{2}"]
        tex.append(" & ".join([f"{b:g}", *cells, f"{radius:.6f}"]) + r" \\")

    continuation = rows(branch / "collocation/continuation.csv")
    continuation.update(selected)  # Includes the four finest collocation results.
    curves = []
    for b, row in sorted(continuation.items()):
        _, _, zeta, eta, gamma = observables(b, row)
        curves.append((b, zeta, gamma, eta))
    return table, tex, np.asarray(curves)


def additional_results(base):
    branch = base / "generic_b"
    full = json.loads((base / "reconstruction_audit/full_evolution/results.json").read_text())
    rank = json.loads((base / "count_btz/numerics/results.json").read_text())
    slopes = json.loads((branch / "analytic/analytic_checks.json").read_text())
    eta_prime = float(slopes["sigma_prime_at_one"])
    core = base / "large_b/asymptotics"
    params = json.loads((core / "core_results.json").read_text())["records"][-1]
    p = profiles(core / "core_profile.csv")
    r, x = p["r"], p["X"]
    flux = CubicHermiteSpline(r, r * p["P_prime"], 32 * r * x**2)
    # Evaluate the rounded fit printed in Section 3.5 against the core solve.
    fit = 1.04545 * np.exp(-1.21844 * r**2 / (1 + 0.46084 * r**2) ** 0.31226)
    eta50 = float(rows(base / "large_b/branch_coefficients.csv")[50]["sigma"])
    large = profiles(base / "large_b/profiles.csv")
    rho50 = half_density(large[large["b"] == 50], eta50, scalar="chi")
    return {
        "max_reconstruction_error_finest": max(
            t["max_reconstruction_normalized"] for t in full if t["refinement"] == 2
        ),
        "finite_difference_rank_check": rank["passed"],
        "rank_check_b": [case["b"] for case in rank["cases"]],
        "slopes_at_one": {
            "eta": eta_prime,
            "zeta": -2 * eta_prime,
            "gamma": float(slopes["gamma_prime_at_one"]),
        },
        "flat_core": {
            "A": params["X0"],
            "P_c": params["P0"],
            "c0": params["mu_star"],
            "r_half": brentq(lambda t: flux(t) - 4, 0, r[-1]),
            "max_relative_fit_error_to_r3": float(max(abs(fit[r <= 3] / x[r <= 3] - 1))),
        },
        "b50": {
            "eta": eta50,
            "rho_core": 1 / math.sqrt(eta50),
            "R_half_over_ell": rho50,
            "r_half": math.sqrt(eta50) * rho50,
        },
    }


def summary_metrics(base, full):
    branch = base / "generic_b"
    audit = json.loads((branch / "validation.json").read_text())
    collocation = json.loads((branch / "collocation/results.json").read_text())
    shooting = json.loads((branch / "shooting/summary.json").read_text())
    worst = max(collocation["continuation"], key=lambda r: abs(r["gamma_integral_relative"]))
    spreads = {}
    for old, new in [("sigma", "zeta_and_eta"), ("gamma", "gamma")]:
        spreads[new] = {
            "collocation": max(r[f"relative_{old}_spread"] for r in audit["primary_refinement"]),
            "shooting": max(r[f"{old}_relative_spread"] for r in shooting["refinements"]),
        }
    summary = {
        "runtime": collocation["runtime"],
        "selected_profiles": audit["primary_metrics"],
        "max_gamma_integral_error_unrefined_continuation": {
            "b": worst["b"],
            "relative": abs(worst["gamma_integral_relative"]),
        },
        "max_relative_spreads": spreads,
        "shooting_vs_collocation": audit["independent_comparison_max"],
        "match_radius_variation": audit["shooting_diagnostics"],
    }
    if full:
        summary.update(additional_results(base))
    return summary


def compare_to_paper(table, tex, curves, summary):
    """Check printed digits, plotted inputs and the independent methods."""
    if len(table) != 9 or curves.shape != (32, 4):
        raise ValueError("Unexpected number of rows or continuation samples")
    expected = (REFERENCE / "table1_rows.tex").read_text()
    if expected.split() != " ".join(tex).split():
        raise ValueError(
            "Table 1 differs at printed precision. See table1_rows.tex in the output directory."
        )
    ref_curves = np.loadtxt(REFERENCE / "curves.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(curves, ref_curves, rtol=1e-10, atol=0, equal_nan=False)
    if not all(0 <= v < 2e-12 for v in summary["shooting_vs_collocation"].values()):
        raise ValueError("Shooting and collocation disagree beyond the paper tolerance")
    if "flat_core" in summary:
        if not summary["finite_difference_rank_check"]:
            raise ValueError("The finite-difference rank check failed")
        for group in ("slopes_at_one", "flat_core", "b50"):
            ref = json.loads((REFERENCE / "checks.json").read_text())[group]
            for key, value in ref.items():
                np.testing.assert_allclose(
                    summary[group][key],
                    value,
                    rtol=1e-7,
                    atol=0,
                    equal_nan=False,
                    err_msg=f"{group}.{key}",
                )


def export(base, output, full):
    table, tex, curves = table_and_curves(base / "generic_b")
    summary = summary_metrics(base, full)
    for name, header, data in [
        ("table1", "b,chi_c,U_c,zeta,eta,gamma,R_half_over_ell", table),
        ("curves", "b,zeta,gamma,eta", curves),
    ]:
        with (output / (name + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(data)
    (output / "table1_rows.tex").write_text("\n".join(tex) + "\n")
    shutil.copyfile(base / "generic_b/comparison.csv", output / "comparison.csv")
    (output / "checks.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    compare_to_paper(table, tex, curves, summary)
    print("\n".join(tex))
    print(f"Matched Table 1 and all 32 continuation samples. Results in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--from-data", action="store_true", help="Use archived raw data without solving the ODEs"
    )
    mode.add_argument(
        "--branch-only",
        action="store_true",
        help="Run only the two branch solvers and their checks",
    )
    mode.add_argument("--all", action="store_true", help="Run all solvers and checks (default)")
    parser.add_argument(
        "--output", type=Path, help="Destination for this run, outside the reference data"
    )
    args = parser.parse_args()
    kind = "from-data" if args.from_data else "branch" if args.branch_only else "full"
    output = (args.output or HERE / "build" / kind).resolve()
    if output == HERE or any(
        output == p or p in output.parents for p in (REFERENCE, HERE / "numerics")
    ):
        parser.error("Choose a separate output directory, e.g. build/full")
    output.mkdir(parents=True, exist_ok=True)
    full = not args.branch_only
    base = REFERENCE / "raw" if args.from_data else solve(output, full)
    export(base, output, full)


if __name__ == "__main__":
    main()

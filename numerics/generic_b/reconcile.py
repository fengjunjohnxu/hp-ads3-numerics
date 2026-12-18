#!/usr/bin/env python3
"""Compare converged collocation and shooting results at common radii.

Run after run_generic.py, run_shooting.py and check_shooting.py. This script
exports the selected collocation values and independent checks. The top-level
reproduce.py assembles Table 1 and computes the half-density radii.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shooting"))
from shooting_engine import Problem, ir_endpoint


def main():
    primary = json.loads((ROOT / "collocation/results.json").read_text())
    shooting = json.loads((ROOT / "shooting/results.json").read_text())
    diagnostics = json.loads((ROOT / "shooting/diagnostic_summary.json").read_text())
    assert not primary["failures"] and not shooting["failures"]
    selected = {r["b"]: r for r in primary["profile_parameters"]}
    profiles = np.genfromtxt(ROOT / "collocation/profiles.csv", delimiter=",", names=True)
    comparisons = []
    for other in shooting["cases"]:
        if other["kind"] != "refinement" or other["ro"] != 9:
            continue
        b = other["b"]
        row = selected[b]
        p = Problem(b, ri=other["ri"] * b, ro=other["ro"], rm=other["rm"], tol=other["rtol"])
        replay, _ = p.solve(np.array(other["parameters"]))
        assert replay["accepted"]
        grid = profiles[(profiles["b"] == b) & (profiles["rho"] <= other["ro"])]
        rho = grid["rho"]
        fields = p.profile(rho)
        for j in np.flatnonzero(rho < p.ri):
            fields[:, j] = (
                [other["X"], 0.0, other["A"], 0.0]
                if rho[j] == 0
                else ir_endpoint(other["X"], other["A"], b, rho[j])
            )
        comparisons.append(
            dict(
                b=b,
                sigma_relative=abs(row["sigma"] / other["sigma"] - 1),
                gamma_relative=abs(row["gamma"] / other["gamma"] - 1),
                chi_profile_center_normalized=float(
                    np.max(abs(fields[0] - grid["chi1"])) / row["X"]
                ),
                U_profile_center_normalized=float(
                    np.max(abs(fields[2] - grid["U"])) / abs(row["A_center"])
                ),
                matching_rank=other["jacobian_rank"],
                smallest_matching_singular_value=other["singular_values"][-1],
                profile_points=len(rho),
                rho_max=float(rho[-1]),
            )
        )
    metrics = {
        k: max(abs(r[k]) for r in selected.values())
        for k in [
            "normalized_all_equation_residual",
            "normalized_constraint_residual",
            "sigma_flux_relative",
            "sigma_fit_relative",
            "gamma_fit_relative",
            "gamma_integral_relative",
        ]
    }
    comparison_max = {
        k: max(r[k] for r in comparisons)
        for k in [
            "sigma_relative",
            "gamma_relative",
            "chi_profile_center_normalized",
            "U_profile_center_normalized",
        ]
    }
    out = dict(
        scope="Leading large-k positive branch at fixed sources. Empirical errors and local checks only.",
        selected_cases=list(selected.values()),
        primary_metrics=metrics,
        primary_refinement=primary["refinement_summary"],
        independent_comparison=comparisons,
        independent_comparison_max=comparison_max,
        shooting_diagnostics=diagnostics,
        source_rule="Shooting and collocation use independent continuation seeds.",
    )
    (ROOT / "validation.json").write_text(json.dumps(out, indent=2) + "\n")
    with (ROOT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comparisons[0])
        writer.writeheader()
        writer.writerows(comparisons)
    with (ROOT / "selected_coefficients.csv").open("w", newline="") as f:
        # Here u2 = zeta and sigma = eta in the paper. The raw zeta column
        # is a subleading scalar coefficient, -4*eta*gamma/(1+b).
        keys = ["b", "X", "A_center", "gamma", "sigma", "u2", "c3", "delta", "zeta"]
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for b, row in sorted(selected.items()):
            writer.writerow(
                dict(
                    row,
                    c3=-5 * row["sigma"] / 6,
                    delta=-row["sigma"] / 2,
                    zeta=-4 * row["sigma"] * row["gamma"] / (1 + b),
                )
            )
    assert metrics["normalized_all_equation_residual"] < 1e-8
    assert metrics["normalized_constraint_residual"] < 1e-8
    assert max(comparison_max.values()) < 1e-8
    # Check the precision quoted for the nine selected profiles.
    assert comparison_max["gamma_relative"] < 2e-12
    assert comparison_max["sigma_relative"] < 2e-12
    assert max(metrics[k] for k in ["sigma_flux_relative", "gamma_integral_relative"]) < 1.5e-11
    print(json.dumps(dict(primary_metrics=metrics, independent_comparison=comparisons), indent=2))


if __name__ == "__main__":
    main()

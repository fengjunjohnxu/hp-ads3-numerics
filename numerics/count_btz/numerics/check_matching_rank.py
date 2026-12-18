#!/usr/bin/env python3
"""Check the four-parameter matching Jacobian by symmetric finite differences.

Use the finest shooting roots and the exact b = 1 solution. Each perturbed
shot shares only endpoint series with the shooting engine and evolves four
state variables without variational equations.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent


def find_shooting(explicit=None):
    candidate = Path(explicit).resolve() if explicit else HERE.parents[1] / "generic_b" / "shooting"
    for name in ("shooting_engine.py", "results.json"):
        if not (candidate / name).is_file():
            raise FileNotFoundError(
                f"Missing {name} in {candidate}. Run run_shooting.py first or pass --shooting-dir."
            )
    return candidate


def residual_independent(p, b, ri, ro, rm, tol, engine):
    """Integrate the four physical or scaled variables without sensitivities."""
    X = b * b * np.exp(p[0])
    A = b * b * p[1]
    gamma = np.exp(p[2])
    u2 = b * b * p[3]

    def physical_rhs(r, y):
        x, xp, u, up = y
        friction = 2.0 / np.tanh(2.0 * r)
        return [xp, (b * b - 1.0 + 8.0 * u) * x - friction * xp, up, 4.0 * x * x - friction * up]

    def scaled_rhs(r, y):
        h, hp, v, vp = y
        friction = 2.0 / np.tanh(2.0 * r)
        lam = 1.0 + b
        return [
            hp,
            (2.0 * lam - friction) * hp
            + lam * (friction - 2.0) * h
            + 8.0 * np.exp(-2.0 * r) * v * h,
            vp,
            (4.0 - friction) * vp + 2.0 * (friction - 2.0) * v + 4.0 * np.exp(-2.0 * b * r) * h * h,
        ]

    options = dict(method="DOP853", rtol=tol, atol=tol * 0.002, max_step=min(0.04, 0.3 / b))
    ir = solve_ivp(physical_rhs, (ri, rm), engine.ir_endpoint(X, A, b, ri), **options)
    uv = solve_ivp(scaled_rhs, (ro, rm), engine.uv_endpoint(gamma, u2, b, ro), **options)
    if not ir.success or not uv.success:
        raise RuntimeError((ir.message, uv.message))
    h, hp, v, vp = uv.y[:, -1]
    lam = 1.0 + b
    right = np.array(
        [
            np.exp(-lam * rm) * h,
            np.exp(-lam * rm) * (hp - lam * h),
            np.exp(-2.0 * rm) * v,
            np.exp(-2.0 * rm) * (vp - 2.0 * v),
        ]
    )
    return (ir.y[:, -1] - right) / np.array([b * b, b**3, b * b, b**3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shooting-dir")
    parser.add_argument("--output-dir", default=str(HERE))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = find_shooting(args.shooting_dir)
    spec = importlib.util.spec_from_file_location(
        "audit_shooting_engine", src / "shooting_engine.py"
    )
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    prior = json.loads((src / "results.json").read_text())["cases"]
    started = time.time()
    rows = []
    cases = []
    steps = [1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5, 3.0e-6, 1.0e-6]
    for b in [1.0, 1.25, 2.5, 10.0]:
        if b == 1.0:
            p = np.array([np.log(1.0 / np.sqrt(2.0)), -0.5, np.log(2.0 * np.sqrt(2.0)), -2.0])
            origin = "exact b=1 solution"
        else:
            record = min(
                (r for r in prior if abs(r["b"] - b) < 1.0e-8 and r.get("accepted")),
                key=lambda r: (r["rtol"], -r["ro"]),
            )
            p = np.array(record["parameters"])
            origin = "finest two-sided shooting root"
        ri = 0.0003 / b
        ro = 9.0
        rm = max(0.22, 1.4 / np.sqrt(b))
        tol = 2.0e-13
        variational = engine.Problem(b, ri=0.0003, ro=ro, rm=rm, tol=tol)
        vr, vj = variational.match(p)
        base = residual_independent(p, b, ri, ro, rm, tol, engine)
        vsv = np.linalg.svd(vj, compute_uv=False)
        local = []
        for h in steps:
            j = np.empty((4, 4))
            for k in range(4):
                dp = np.zeros(4)
                dp[k] = h
                plus = residual_independent(p + dp, b, ri, ro, rm, tol, engine)
                minus = residual_independent(p - dp, b, ri, ro, rm, tol, engine)
                j[:, k] = (plus - minus) / (2.0 * h)
            sv = np.linalg.svd(j, compute_uv=False)
            err = float(np.linalg.norm(j - vj, ord=2))
            row = dict(
                b=b,
                step=h,
                singular_values=sv.tolist(),
                rank=int(np.linalg.matrix_rank(j)),
                condition=float(sv[0] / sv[-1]),
                difference_operator_norm=err,
                relative_difference_operator_norm=err / float(vsv[0]),
                singular_value_uncertainty_ratio=err / float(sv[-1]),
                jacobian=j.tolist(),
            )
            local.append(row)
            rows.append(row)
        case = dict(
            b=b,
            amplitude_source=origin,
            parameters=p.tolist(),
            physical_parameters=variational.params(p),
            ri=ri,
            ro=ro,
            rm=rm,
            rtol=tol,
            matching_residual_max=float(max(abs(base))),
            independent_vs_variational_residual_max=float(max(abs(base - vr))),
            variational_singular_values=vsv.tolist(),
            variational_jacobian=vj.tolist(),
            steps=local,
        )
        cases.append(case)
        print(
            json.dumps(
                {k: case[k] for k in ("b", "matching_residual_max", "variational_singular_values")}
            ),
            flush=True,
        )
    passing = all(r["rank"] == 4 for r in rows) and all(
        c["steps"][-1]["relative_difference_operator_norm"] < 1.0e-7 for c in cases
    )
    passing = passing and all(
        c["steps"][-1]["singular_value_uncertainty_ratio"] < 1.0e-5 for c in cases
    )
    passing = passing and all(c["matching_residual_max"] < 1.0e-9 for c in cases)
    result = dict(
        passed=bool(passing),
        method="symmetric finite differences of separately integrated four-state matching residual",
        scope="local rank at the computed shooting roots",
        variables=["p0=log(X/b^2)", "p1=U_c/b^2", "p2=log(gamma)", "p3=u2/b^2"],
        residual_rows=["Delta chi/b^2", "Delta chi_prime/b^3", "Delta U/b^2", "Delta U_prime/b^3"],
        dependencies={"numpy": np.__version__, "scipy": scipy.__version__},
        endpoint_series={
            "shared_with_engine": True,
            "regular_center_order": "rho^16",
            "UV_double_graded_orders": [8, 4],
        },
        finite_difference_steps=steps,
        cases=cases,
        wall_seconds=time.time() - started,
    )
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "refinement.csv").open("w", newline="") as f:
        fields = [
            "b",
            "step",
            "rank",
            "condition",
            "smax",
            "smin",
            "relative_difference_operator_norm",
            "singular_value_uncertainty_ratio",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    **{k: r[k] for k in fields if k in r},
                    "smax": r["singular_values"][0],
                    "smin": r["singular_values"][-1],
                }
            )
    hashes = {
        name: hashlib.sha256((src / name).read_bytes()).hexdigest()
        for name in ["shooting_engine.py", "results.json"]
    }
    hashes["check_matching_rank.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out / "input_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(json.dumps({"passed": passing, "wall_seconds": result["wall_seconds"]}), flush=True)
    if not passing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

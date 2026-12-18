"""Short analytic and numerical checks independent of a full continuation."""
import hashlib
import json
import math
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import simpson

import reproduce
from numerics.generic_b.collocation.log_collocation import solve
from numerics.generic_b.shooting.shooting_engine import Problem, ir_endpoint, uv_endpoint

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
BRANCH = RAW / "generic_b"
EXACT = np.array([1 / math.sqrt(2), -0.5, 2 * math.sqrt(2), -2.0])


class AnalyticEndpoint(unittest.TestCase):
    def test_regular_series(self):
        r = 0.01
        f = 1 / np.cosh(r) ** 2
        np.testing.assert_allclose(
            ir_endpoint(*EXACT[:2], 1, r),
            [f / np.sqrt(2), -np.sqrt(2) * f * np.tanh(r), -f / 2, f * np.tanh(r)],
            rtol=2e-14,
        )

    def test_coincident_uv_powers(self):
        r = 6.0
        q = np.exp(-2 * r)
        h, g = EXACT[2:] / (1 + q) ** 2
        fac = 4 * q / (1 + q)
        np.testing.assert_allclose(
            uv_endpoint(*EXACT[2:], 1, r), [h, h * fac, g, g * fac], rtol=1e-12
        )

    def test_collocation(self):
        row, _, fields = solve(1.0, ri=0.01, ro=11.0, tol=2e-9, nodes=401)
        np.testing.assert_allclose(
            [row[k] for k in ("X", "A_center", "gamma", "u2")], EXACT, rtol=1e-9
        )
        r = np.linspace(0.01, 10, 100)
        chi, _, u, _ = fields(r)
        f = np.cosh(r) ** -2
        np.testing.assert_allclose(chi, f / np.sqrt(2), rtol=1e-9)
        np.testing.assert_allclose(u, -f / 2, rtol=1e-9)

    def test_shooting_from_trial(self):
        row, _ = Problem(1.0).solve(np.array([np.log(0.8), -0.55, np.log(3.0), -2.1]))
        self.assertTrue(row["accepted"])
        self.assertEqual(row["jacobian_rank"], 4)
        np.testing.assert_allclose([row[k] for k in ("X", "A", "gamma", "u2")], EXACT, rtol=1e-9)


class ArchivedBranch(unittest.TestCase):
    def test_table_selection_and_notation(self):
        table = reproduce.rows(DATA / "table1.csv")
        params = reproduce.rows(BRANCH / "collocation/profile_parameters.csv")
        curves = reproduce.rows(DATA / "curves.csv")
        self.assertEqual(set(table), {1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.7, 5.0, 10.0})
        self.assertEqual(len(curves), 32)
        for b, row in table.items():
            with self.subTest(b=b):
                if b == 1:
                    self.assertAlmostEqual(float(row["R_half_over_ell"]), math.asinh(1))
                    continue
                p = params[b]
                self.assertEqual(float(p["tol"]), 2e-10 if b in (1.25, 2.5, 3.7, 10) else 2e-9)
                for key, raw in [("zeta", "u2"), ("eta", "sigma"), ("gamma", "gamma")]:
                    self.assertEqual(float(row[key]), float(p[raw]))
                    self.assertEqual(float(curves[b][key]), float(p[raw]))
        self.assertAlmostEqual(float(table[10]["R_half_over_ell"]), 0.183443, places=6)
        self.assertGreater(float(params[10]["half_radius"]), 0.24)

    def test_independent_density_quadrature(self):
        # Direct quadrature on exported samples avoids using U' to check its own flux.
        p = reproduce.profiles(BRANCH / "collocation/profiles.csv")
        for b, row in reproduce.rows(DATA / "table1.csv").items():
            with self.subTest(b=b):
                v = p[p["b"] == b]
                r = v["rho"]
                self.assertTrue(np.all(np.diff(r) > 0))
                self.assertTrue(np.all(v["chi1"] > 0))
                self.assertTrue(np.all(v["U"] < 0))
                density = 4 * np.sinh(r) * np.cosh(r) * v["chi1"] ** 2
                eta = float(row["eta"])
                self.assertLess(abs(simpson(density, x=r) / eta - 1), 2e-5)
                self.assertAlmostEqual(
                    reproduce.half_density(v, eta), float(row["R_half_over_ell"]), places=8
                )

    def test_independent_refinements(self):
        comparison = reproduce.rows(DATA / "comparison.csv")
        self.assertEqual(set(comparison), {1.25, 2.5, 3.7, 10.0})
        for row in comparison.values():
            self.assertEqual(int(row["profile_points"]), 712)
            self.assertEqual(int(row["matching_rank"]), 4)
            for col in (
                "sigma_relative",
                "gamma_relative",
                "chi_profile_center_normalized",
                "U_profile_center_normalized",
            ):
                self.assertLess(abs(float(row[col])), 2e-12)
        checks = reproduce.summary_metrics(RAW, True)
        self.assertTrue(checks["finite_difference_rank_check"])
        self.assertLess(checks["max_reconstruction_error_finest"], 1.1e-11)
        self.assertLess(checks["flat_core"]["max_relative_fit_error_to_r3"], 0.0075)
        self.assertAlmostEqual(checks["b50"]["R_half_over_ell"], 0.0511, places=4)

    def test_archived_source_hashes(self):
        for name, script, key in [
            ("collocation", "log_collocation.py", "source_solver_sha256"),
            ("shooting", "shooting_engine.py", "engine_sha256"),
        ]:
            source = DATA.parent / "numerics/generic_b" / name / script
            results = json.loads((BRANCH / name / "results.json").read_text())
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), results[key])


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Check the reduced equations and analytic response about b = 1.

The compact variable z is tanh(rho)². The output sigma_prime_at_one
denotes the derivative of the integrated density eta with respect to b.
"""
import json
from pathlib import Path

import mpmath as mp
import sympy as s

z = s.symbols("z", positive=True)
nu, mu, A, p = s.symbols("nu mu A p", real=True)
h, v, x, u, R = [s.Function(n)(z) for n in ("h", "v", "x", "u", "R")]
checks = {}


def equal(name, expr):
    out = s.simplify(s.expand(expr))
    if out != 0:
        # The physical compact domain is 0<z<1; make 1-z positive explicitly
        # so fractional powers combine without a complex branch ambiguity.
        out = s.simplify(out.subs(z, 1 - s.Symbol("t", positive=True)))
    checks[name] = str(out)
    assert out == 0, (name, out)


def L(f):
    return 4 * (1 - z) ** 2 * (z * s.diff(f, z, 2) + s.diff(f, z))


def main():
    chi = (1 - z) ** nu * h
    U = (1 - z) * v
    scalar_compact = (
        z * (1 - z) * s.diff(h, z, 2)
        + (1 - (1 + 2 * nu) * z) * s.diff(h, z)
        - nu**2 * h
        - 2 * v * h
    )
    poisson_compact = (
        z * (1 - z) * s.diff(v, z, 2)
        + (1 - 3 * z) * s.diff(v, z)
        - v
        - (1 - z) ** (2 * nu - 2) * h**2
    )
    equal(
        "compact_scalar",
        (L(chi) - (4 * nu * (nu - 1) + 8 * U) * chi) / (4 * (1 - z) ** (nu + 1)) - scalar_compact,
    )
    equal("compact_poisson", (L(U) - 4 * chi**2) / (4 * (1 - z) ** 2) - poisson_compact)

    f = (1 - z) ** (p / 2)
    equal("sech_power_radial_operator", L(f) - f * (p * (p - 2) - p**2 * (1 - z)))
    ansatz_U = -(p**2) * (1 - z) / 8
    equal("sech_power_poisson_lhs", L(ansatz_U) - p**2 * (1 - z) ** 2 / 2)
    equal("exact_b1_scalar", L((1 - z) / s.sqrt(2)) - 8 * (-(1 - z) / 2) * ((1 - z) / s.sqrt(2)))
    equal("exact_b1_poisson", L(-(1 - z) / 2) - 4 * ((1 - z) / s.sqrt(2)) ** 2)

    # Linearization at mu=0, including the explicit mu chi source.
    eps = s.symbols("eps")
    pp, vv = s.Function("p")(z), s.Function("v1")(z)
    x0, u0 = (1 - z) / s.sqrt(2), -(1 - z) / 2
    sc_lin = s.diff(L(x0 + eps * pp) - (eps + 8 * (u0 + eps * vv)) * (x0 + eps * pp), eps).subs(
        eps, 0
    )
    po_lin = s.diff(L(u0 + eps * vv) - 4 * (x0 + eps * pp) ** 2, eps).subs(eps, 0)
    equal(
        "linearized_positive_operator",
        sc_lin
        + s.sqrt(2) * po_lin
        - (L(pp + s.sqrt(2) * vv) - 4 * (1 - z) * (pp + s.sqrt(2) * vv) - (1 - z) / s.sqrt(2)),
    )
    equal(
        "linearized_other_operator",
        sc_lin
        - po_lin / s.sqrt(2)
        - (L(pp - vv / s.sqrt(2)) + 8 * (1 - z) * (pp - vv / s.sqrt(2)) - (1 - z) / s.sqrt(2)),
    )

    # The compact coordinate has weight w drho = dz/[2(1-z)^2].
    # Replace only second derivatives by the two original equations.
    second = {
        s.diff(x, z, 2): ((mu + 8 * u) * x / (4 * (1 - z) ** 2) - s.diff(x, z)) / z,
        s.diff(u, z, 2): (x**2 / (1 - z) ** 2 - s.diff(u, z)) / z,
        s.diff(R, z, 2): (mu * R / (4 * (1 - z) ** 2) - s.diff(R, z)) / z,
    }
    V = x + s.sqrt(2) * u
    equal("V_inhomogeneous_identity", (L(V) - 4 * s.sqrt(2) * x * V - mu * x).subs(second))
    Wr = 2 * z * (R * s.diff(x, z) - s.diff(R, z) * x)  # w(R chi' - R' chi)
    equal("Wronskian_gamma_identity", s.diff(Wr, z).subs(second) - 4 * R * u * x / (1 - z) ** 2)

    mp.mp.dps = 70
    rt = mp.sqrt(2)
    psi_sum = lambda a: mp.digamma(1 + a) + mp.digamma(1 - a)
    K = lambda a: 1 + 2 * mp.digamma(1) - psi_sum(a)
    sigma_slope = (psi_sum(rt) - psi_sum(1j)) / 3
    gamma_slope = rt * (mp.log(4) - (K(1j) + 2 * K(rt)) / 3)
    assert abs(mp.im(sigma_slope)) < mp.mpf("1e-65")
    assert abs(mp.im(gamma_slope)) < mp.mpf("1e-65")

    # Check the full hypergeometric linear response at interior z values using
    # differentiated special functions, without any numerical branch input.
    C = lambda a: mp.sin(mp.pi * a) / (mp.pi * a)
    H = lambda a, t: mp.hyp2f1(a, -a, 1, t) / C(a)
    pf = lambda t: (H(1j, t) - H(rt, t)) / (12 * rt)
    vf = lambda t: (2 * H(1j, t) + H(rt, t) - 3) / 24
    Lm = lambda fn, t: 4 * (1 - t) ** 2 * (t * mp.diff(fn, t, 2) + mp.diff(fn, t))
    linear_residual = mp.mpf(0)
    for zz in map(mp.mpf, ["0.001", "0.2", "0.6", "0.9", "0.999"]):
        r1 = Lm(pf, zz) + 4 * (1 - zz) * pf(zz) - 4 * rt * (1 - zz) * vf(zz) - (1 - zz) / rt
        r2 = Lm(vf, zz) - 4 * rt * (1 - zz) * pf(zz)
        linear_residual = max(linear_residual, abs(r1), abs(r2))
    assert linear_residual < mp.mpf("1e-60")

    # At b=1 the Green and Wronskian formulae can be tested on the known exact
    # profile; its amplitude is a benchmark only for this check.
    chi_exact = lambda rr: mp.sech(rr) ** 2 / rt
    u_exact = lambda rr: -mp.sech(rr) ** 2 / 2
    weight = lambda rr: mp.sinh(rr) * mp.cosh(rr)
    green_errors = []
    for rr in map(mp.mpf, ["0.1", "0.6", "1.7", "4.0"]):
        left = mp.log(mp.tanh(rr)) * mp.quad(lambda t: weight(t) * chi_exact(t) ** 2, [0, rr])
        right = mp.quad(lambda t: weight(t) * chi_exact(t) ** 2 * mp.log(mp.tanh(t)), [rr, mp.inf])
        green_errors.append(abs(4 * (left + right) - u_exact(rr)))
    gamma_from_integral = -16 * mp.quad(
        lambda rr: weight(rr) * u_exact(rr) * chi_exact(rr), [0, mp.inf]
    )
    assert max(green_errors) < mp.mpf("1e-60")
    assert abs(gamma_from_integral - 2 * rt) < mp.mpf("1e-60")

    result = {
        "symbolic_checks": checks,
        "passed_symbolic_count": len(checks),
        "sigma_prime_at_one": mp.nstr(mp.re(sigma_slope), 62),
        "gamma_prime_at_one": mp.nstr(mp.re(gamma_slope), 62),
        "linear_response_max_abs_residual": mp.nstr(linear_residual, 8),
        "green_exact_b1_max_abs_error": mp.nstr(max(green_errors), 8),
        "gamma_integral_exact_b1": mp.nstr(gamma_from_integral, 62),
    }
    Path(__file__).with_name("analytic_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

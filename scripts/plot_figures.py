#!/usr/bin/env python3
"""Render Figures 1–4 from the CSV files, without rerunning the solvers.

Requires NumPy, SciPy and pdfLaTeX with standalone and PGFPlots >= 1.17.
If Poppler's pdftoppm is available, also render white-background PNGs.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

TEMPLATES = Path(__file__).resolve().parent / "plots"


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def save(path, header, *columns):
    values = np.column_stack(columns)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Empty or nonfinite plot data for {path.name}")
    np.savetxt(path, values, header=header, comments="", fmt="%.15g")


def interpolate(rows, field, rho):
    spline = CubicHermiteSpline(rows["rho"], rows[field], rows[field + "_prime"],
                                extrapolate=False)
    return spline(rho)


def profiles(data, work):
    """Figure 1. Continuous curves use the smooth fields and their derivatives."""
    root = data / "raw/generic_b"
    collocation = read(root / "collocation/profiles.csv")
    rho = np.linspace(0, 2.5, 201)
    exact = 1 / np.cosh(rho)**2
    save(work / "profile1.dat", "rho chi depth", rho, exact, exact / 2)
    for b in (1.25, 2.5, 3.7, 10):
        p = collocation[collocation["b"] == b]
        save(work / f"profile{b:g}.dat", "rho chi depth", rho,
             interpolate(p, "chi1", rho) / p["chi1"][0], -interpolate(p, "U", rho))
        # Each solver has its own central amplitude. Show every 43rd shooting
        # sample in the interior for clarity, as in the paper.
        shot = read(root / f"shooting/profile_b{b:g}.csv")
        q = shot[(shot["rho"] > .1) & (shot["rho"] < 2.3)][::43]
        save(work / f"shot{b:g}.dat", "rho chi depth", q["rho"],
             q["chi1"] / shot["chi1"][0], -q["U"])


def continuation(data, work):
    """Figures 2 and 4. Curves use all 32 samples, with selected points marked."""
    curves = read(data / "curves.csv")
    selected = read(data / "table1.csv")
    # Zero-based indices in order of increasing b, from the entropy plot.
    markers = curves[[7, 14, 19, 23, 27, 29, 30, 31]]
    for name, rows in [("curve", curves), ("table", selected[1:]),
                       ("exact", selected[:1]), ("markers", markers)]:
        save(work / (name + ".dat"), "b zeta gamma eta", rows["b"], rows["zeta"],
             rows["gamma"], rows["eta"])


def large_b(data, work):
    """Figure 3. Solve the half-density condition for the finite b=50 profile."""
    root = data / "raw/large_b"
    branch = read(root / "branch_coefficients.csv")
    b = 50
    eta = branch["sigma"][branch["b"] == b].item()
    rows = read(root / "profiles.csv")
    p = rows[rows["b"] == b]
    rho = p["rho"]
    w = np.cosh(rho) * np.sinh(rho)
    flux = CubicHermiteSpline(rho, w * p["U_prime"], 4 * w * p["chi"]**2)
    half = brentq(lambda x: flux(x) - eta / 2, 0, rho[-1])
    scale = np.sqrt(eta)
    r = np.linspace(0, 2.75, 221)
    save(work / "large.dat", "r chi U", r, interpolate(p, "chi", r / scale),
         interpolate(p, "U", r / scale))
    save(work / "half.dat", "r chi U", scale * half, interpolate(p, "chi", half),
         interpolate(p, "U", half))
    (work / "scales.tex").write_text(
        rf"\def\halfRadius{{{scale * half:.12f}}}" + "\n" +
        rf"\def\threshold{{{-(b**2 - 1) / 8:g}}}" + "\n"
    )


def render(work, output, png):
    for number in range(1, 5):
        stem = f"figure{number}"
        process = subprocess.run(
            ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
             "-halt-on-error", stem + ".tex"], cwd=work, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors="replace")
        if process.returncode:
            raise SystemExit(f"Could not render {stem}\n{process.stdout[-2000:]}")
        pdf = output / (stem + ".pdf")
        shutil.copyfile(work / pdf.name, pdf)
        print(pdf, flush=True)
        if png:
            subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", "240",
                            str(pdf), str(output / stem)], check=True)
            print(output / (stem + ".png"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("build/figures"))
    parser.add_argument("--no-png", action="store_true", help="Generate the PDFs only")
    args = parser.parse_args()
    if not shutil.which("pdflatex"):
        parser.error("Install pdfLaTeX, standalone and PGFPlots to render the figures.")
    png = not args.no_png and shutil.which("pdftoppm") is not None
    if not png and not args.no_png:
        print("Rendering PDFs only. Install Poppler (pdftoppm) for PNG previews.")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for template in TEMPLATES.glob("*.tex"):
            shutil.copyfile(template, work / template.name)
        profiles(args.data, work)
        continuation(args.data, work)
        large_b(args.data, work)
        render(work, args.output, png)


if __name__ == "__main__":
    main()

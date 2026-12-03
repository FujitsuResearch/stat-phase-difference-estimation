# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Draw Figs. 5-8 from the plot data in data/."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data")
import argparse

from plotlib import plot_fig05, plot_fig06, plot_fig07, plot_fig08

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
for n in (5, 6, 7, 8):
    ap.add_argument(f"--fig0{n}", default=os.path.join(DATA, f"fig0{n}_plotdata.npz"),
                    help=f"plot data of Fig. {n}")
ap.add_argument("--only", nargs="+", choices=["5", "6", "7", "8"],
                default=["5", "6", "7", "8"], help="figures to redraw")
ap.add_argument("--outdir", default=os.path.join(ROOT, "figures"), help="output directory")
ap.add_argument("--prefix", default="", help="prefix of the output file names")
ap.add_argument("--ext", default="png", help="png / pdf / eps")
a = ap.parse_args()


def _have(path: str, n: str) -> bool:
    if os.path.exists(path):
        return True
    print(f"[skip] Fig. {n}: {path} not found")
    return False


os.makedirs(a.outdir, exist_ok=True)
out = lambda name: os.path.join(a.outdir, f"{a.prefix}{name}.{a.ext}")

if "5" in a.only and _have(a.fig05, "5"):
    plot_fig05(a.fig05, filename=out("fig05"))
if "6" in a.only and _have(a.fig06, "6"):
    plot_fig06(a.fig06, filename=out("fig06"))
if "7" in a.only and _have(a.fig07, "7"):
    plot_fig07(a.fig07, filename=out("fig07"))
if "8" in a.only and _have(a.fig08, "8"):
    plot_fig08(a.fig08,                              # n_wire=(30, 30) by default
               filename_a=out("fig08a30"), filename_b=out("fig08b"))

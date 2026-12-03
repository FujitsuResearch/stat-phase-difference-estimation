# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Plotting of Figs. 5-8 from the plot data."""
from __future__ import annotations

import ast
from typing import Dict, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from paperstyle import COLORS, FONTSIZE, BOX_ASPECT, paper_style, save

SERIES = ("ours_h", "ours_u", "spe_base", "spe_h", "spe_u")

SYM_TAU_E = r"\tau_{\rm E}"
SYM_C_JOINT = r"\tilde{C}_{\rm joint}"
SYM_TAU_OURS = r"\tau_{\rm ours}"
SYM_TAU_SPE = r"\tau_{\rm SPE}"
SYM_D_OURS = r"d_{\rm ours}"
SYM_D_SPE = r"d_{\rm SPE}"


def _meta(z) -> Dict:
    return ast.literal_eval(str(z["meta"]))


def _tex_num(x, sig: int = 2) -> str:
    """Format a number for mathtext (without $)."""
    x = float(x)
    if x == 0.0:
        return "0"
    k = int(np.floor(np.log10(abs(x))))
    mant = x / 10.0 ** k
    if k != 0 and np.isclose(abs(mant), 1.0, rtol=1e-9, atol=0.0):
        return ("-" if x < 0 else "") + f"10^{{{k}}}"
    if 1e-2 <= abs(x) < 1e4:
        return f"{x:.{sig}g}"
    mant_s = f"{mant:.{max(sig - 1, 0)}f}"
    if abs(float(mant_s)) >= 10.0:          # carry, e.g. 9.96 -> 10.0
        k += 1
        mant_s = f"{mant / 10.0:.{max(sig - 1, 0)}f}"
    return rf"{mant_s}\times10^{{{k}}}"


# ===========================================================================
# Fig. 5 -- comparison of ACDF / UDF
# ===========================================================================
def plot_fig05(npz: str = "fig05_plotdata.npz",
               filename: Optional[str] = None,
               xlim=(-1.5, 1.5), inset_rows: Sequence[int] = (0,),
               figsize=(13.0, 9.0),
               inset_bbox=(0.10, 0.50, 0.205, 0.42),
               legend_top=0.945, legend_ncol=3):
    """One shared legend on top; no per-panel legend boxes."""
    z = np.load(npz)
    m = _meta(z)
    x = z["x_main"]
    fs = FONTSIZE["fig05"]

    rows = (("acdf", "cumulative distribution function", (-0.15, 1.35)),
            ("udf", "unnormalized distribution function", (-0.4, 1.2)))
    tags = [["(a)", "(b)"], ["(c)", "(d)"]]

    with paper_style():
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        for r, (row, ylab, ylim) in enumerate(rows):
            for c, panel in enumerate(("h", "u")):
                ax = axes[r][c]
                keys = (f"ours_{panel}", "spe_base", f"spe_{panel}")
                cols = (COLORS["ours"], COLORS["spe"], COLORS["spe_shifted"])
                lss = ("-", "--", ":")
                lws = (1.8, 2.6, 1.1)
                zos = (4, 2, 3)
                labs = ("our method",
                        r"SPE $H(\lambda)$",
                        r"SPE $H(\lambda+\delta\lambda)$")

                ys = [z[f"{row}_main_{k}"] for k in keys]
                if row == "udf":                       # UDF normalized to its maximum
                    ys[0] = ys[0] / np.abs(ys[0]).max()
                    s = max(np.abs(ys[1]).max(), np.abs(ys[2]).max())
                    ys[1], ys[2] = ys[1] / s, ys[2] / s

                for y, col, ls, lw, zo, lab in zip(ys, cols, lss, lws, zos, labs):
                    ax.plot(x, y, ls, color=col, lw=lw, zorder=zo, label=lab)

                ax.axvline(-m[f"tau_{panel}"] * m[f"exact_{panel}"],
                           color=COLORS["exact"], lw=0.8, ls="-.")
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
                ax.set_xlabel(rf"${SYM_TAU_SPE}E$  or  $-{SYM_TAU_OURS}\Delta E$",
                              fontsize=fs["label"] * 0.5)
                ax.set_ylabel(ylab, fontsize=fs["label"] * 0.5)
                ax.tick_params(labelsize=fs["tick"] * 0.5)
                ax.set_title(tags[r][c] +
                             (r"   $\Delta E_h$" if panel == "h" else r"   $\Delta E_U$") +
                             rf"   (${SYM_D_OURS}={m[f'ours_{panel}_d']}$"
                             rf" vs ${SYM_D_SPE}={m['spe_base_d']}$)",
                             fontsize=fs["title"])
                if r == 0 and c == 0:                 # shared legend, drawn below
                    handles, labels = ax.get_legend_handles_labels()

                if r in inset_rows:
                    xi = z[f"x_ins_{panel}"]
                    axi = inset_axes(ax, width="100%", height="100%",
                                     bbox_to_anchor=inset_bbox,
                                     bbox_transform=ax.transAxes, borderpad=0)
                    axi.set_facecolor("white")
                    axi.patch.set_alpha(1.0)
                    axi.set_zorder(5)
                    for k, col, ls, lw, zo in zip(keys[1:], cols[1:], lss[1:], lws[1:], zos[1:]):
                        axi.plot(xi, z[f"{row}_ins{panel}_{k}"], ls, color=col, lw=lw, zorder=zo)
                    axi.set_xlim(xi[0], xi[-1])
                    if row == "acdf":
                        axi.set_yticks([0.0, 0.5, 1.0])
                    axi.tick_params(labelsize=fs["legend"] * 0.55)
                    axi.set_title(
                        rf"SPE, ${SYM_TAU_SPE}|\Delta E|="
                        rf"{_tex_num(abs(m['tau_spe'] * m[f'exact_{panel}']))}$",
                        fontsize=fs["legend"] * 0.65)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, legend_top))
        fig.legend(handles, labels, loc="upper center", ncol=legend_ncol,
                   frameon=False, fontsize=fs["legend"],
                   bbox_to_anchor=(0.5, 1.0), borderaxespad=0.4)
        if filename:
            save(fig, filename)
    return fig


# ===========================================================================
# Fig. 6 -- scaling of the truncation order and of the number of samples
# ===========================================================================
def plot_fig06(npz: str = "fig06_plotdata.npz",
               filename: Optional[str] = None, figsize=(11.0, 8.0),
               legend_anchor=(0.02, 0.88)):
    """legend_anchor = upper-left corner of the legend, in axes fraction."""
    z = np.load(npz)
    fs = FONTSIZE["fig06"]
    dl = z["delta"]
    tags = ["(a)", "(b)", "(c)", "(d)"]
    lab = {"h": r"\delta h", "u": r"\delta U"}

    with paper_style():
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        i = 0
        for panel in ("h", "u"):
            for what, ylab in (("d", "required truncation order $d$"),
                               ("n", r"$N_{\rm sample}$")):
                ax = axes[i // 2][i % 2]
                y_ours = z[f"{what}_{panel}"]
                y_spe = (z["d_spe"] if what == "d" else z["n_spe"])
                ax.plot(dl, np.full_like(dl, float(y_spe)), "--",
                        marker="D", ms=6, color=COLORS["spe"],
                        label="2-step SPE")
                ax.plot(dl, y_ours, "-", marker="o", ms=6,
                        color=COLORS["ours"], label="our method")
                ax.set_xscale("log")
                ax.set_yscale("log")
                lo, hi = ax.get_ylim()
                if np.floor(np.log10(hi)) - np.ceil(np.log10(lo)) + 1 < 2:
                    ax.set_ylim(bottom=10.0 ** (np.ceil(np.log10(lo)) - 1))
                ax.set_xlabel(rf"${lab[panel]}$", fontsize=fs["label"])
                ax.set_ylabel(ylab, fontsize=fs["label"])
                ax.tick_params(labelsize=fs["tick"])
                ax.set_box_aspect(BOX_ASPECT)
                ax.set_title(
                    tags[i] +
                    (r"   $\Delta E_h$" if panel == "h" else r"   $\Delta E_U$"),
                    fontsize=fs["title"])
                ax.legend(fontsize=fs["legend"], loc="upper left",
                          bbox_to_anchor=legend_anchor, framealpha=0.9)
                i += 1
        fig.tight_layout()
        if filename:
            save(fig, filename)
    return fig


# ===========================================================================
# Fig. 7 -- estimates compared with exact diagonalization
# ===========================================================================
def plot_fig07(npz: str = "fig07_plotdata.npz",
               filename: Optional[str] = None, figsize=(12.0, 4.6)):
    z = np.load(npz)
    fs = FONTSIZE["fig07"]
    ylabs = {"h": r"$\partial E_0/\partial h$",
             "u": r"$\partial E_0/\partial U$"}
    tags = {"h": "(a)", "u": "(b)"}

    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        for ax, panel in zip(axes, ("h", "u")):
            ax.plot(z[f"curve_U_{panel}"], z[f"curve_y_{panel}"], "-.",
                    color=COLORS["exact_fig07"], lw=0.9, zorder=2, label="exact value")
            ax.errorbar(z[f"U_{panel}"], z[f"y_mean_{panel}"],
                        yerr=z[f"y_err_{panel}"], fmt="o", ms=9, capsize=3,
                        mec="white", mew=1.0, zorder=3,
                        color=COLORS["ours"], label="our method")
            ax.set_xlabel("$U$", fontsize=fs["label"])
            ax.set_ylabel(ylabs[panel], fontsize=fs["label"])
            ax.tick_params(labelsize=fs["tick"])
            ax.set_box_aspect(BOX_ASPECT)
            ax.set_title(
                tags[panel] +
                (r"   $\Delta E_h$" if panel == "h" else r"   $\Delta E_U$") +
                rf"   $\delta {'h' if panel=='h' else 'U'}={z[f'delta_{panel}']:g}$, "
                rf"$\tau={z[f'tau_{panel}']:g}$",
                fontsize=fs["title"])
            ax.legend(fontsize=fs["legend"], loc="best")
        fig.tight_layout()
        if filename:
            save(fig, filename)
    return fig


# ===========================================================================
# Fig. 8 -- 2D-ACDF ((a) wireframe / (b) heat map)
# ===========================================================================
def plot_fig08(npz: str = "fig08_plotdata.npz",
               filename_a: Optional[str] = None,
               filename_b: Optional[str] = None,
               n_wire=(30, 30), lw: float = 0.6, kind: str = "wireframe",
               coarse: int = 1, guide_lw: float = 2.0,
               rasterize_3d: bool = False, figsize=(7.0, 5.6),
               panel_tags: Sequence[str] = ("", "")):
    """Panel (a) wireframe / panel (b) heatmap of the 2D-ACDF."""
    z = np.load(npz)
    fs = FONTSIZE["fig08"]
    X, Y, Z = z["X"], z["Y"], z["Z"]
    gx, gy = float(z["guide_x"]), float(z["guide_y"])
    XX, YY = np.meshgrid(X, Y, indexing="ij")

    xlab = r"$-\tau\,\Delta E$"
    ylab = rf"${SYM_TAU_E}\,E$"
    tag_a, tag_b = panel_tags

    figs = []
    with paper_style():
        # --- (a) wireframe -----------------------------------------------
        fig_a = plt.figure(figsize=figsize)
        ax = fig_a.add_subplot(projection="3d")
        if coarse > 1:
            b = int(coarse)
            nx, ny = (len(X) // b) * b, (len(Y) // b) * b
            Xp = X[:nx].reshape(-1, b).mean(1)
            Yp = Y[:ny].reshape(-1, b).mean(1)
            Zp = Z[:nx, :ny].reshape(len(Xp), b, len(Yp), b).mean((1, 3))
        else:
            Xp, Yp, Zp = X, Y, Z
        XXp, YYp = np.meshgrid(Xp, Yp, indexing="ij")
        nwx, nwy = n_wire
        if kind == "surface":
            ax.plot_surface(XXp, YYp, Zp, cmap="cool", rstride=1, cstride=1,
                            linewidth=0, antialiased=True, shade=True)
        else:
            wf = ax.plot_wireframe(XXp, YYp, Zp,
                                   rstride=max(1, len(Xp) // nwx),
                                   cstride=max(1, len(Yp) // nwy),
                                   color=COLORS["ours"], lw=lw)
            if rasterize_3d:
                wf.set_rasterized(True)
        ax.plot([gx, gx], [Y[0], Y[-1]], [0, 0], "-.", color=COLORS["exact"], lw=guide_lw)
        ax.plot([X[0], X[-1]], [gy, gy], [0, 0], "-.", color=COLORS["exact"], lw=guide_lw)
        ax.set_xlim(X[-1], X[0])                 # displayed as -tau*Delta E
        ax.set_xlabel(xlab, fontsize=fs["label"] * 0.8)
        ax.set_ylabel(ylab, fontsize=fs["label"] * 0.8)
        ax.tick_params(labelsize=fs["tick"] * 0.7)
        if tag_a:
            ax.set_title(tag_a, fontsize=fs["title"])
        fig_a.tight_layout()
        if filename_a:
            save(fig_a, filename_a)
        figs.append(fig_a)

        # --- (b) heat map ------------------------------------------------
        fig_b, axb = plt.subplots(figsize=figsize)
        im = axb.pcolormesh(XX, YY, Z, shading="auto", cmap="cool", rasterized=True)
        axb.axvline(gx, ls="-.", color=COLORS["exact"], lw=1.0)
        axb.axhline(gy, ls="-.", color=COLORS["exact"], lw=1.0)
        axb.set_xlim(X[-1], X[0])
        axb.yaxis.set_major_locator(MultipleLocator(0.5))
        axb.set_xlabel(xlab, fontsize=fs["label"])
        axb.set_ylabel(ylab, fontsize=fs["label"])
        axb.tick_params(labelsize=fs["tick"])
        if tag_b:
            axb.set_title(tag_b, fontsize=fs["title"])
        cb = fig_b.colorbar(im, ax=axb)
        cb.set_label(rf"${SYM_C_JOINT}(-\tau\Delta E,\ {SYM_TAU_E}E)$",
                     fontsize=fs["label"] * 0.9)
        cb.ax.tick_params(labelsize=fs["tick"] * 0.9)
        fig_b.tight_layout()
        if filename_b:
            save(fig_b, filename_b)
        figs.append(fig_b)
    return figs


# ===========================================================================
def summary(npz: str) -> None:
    """List the scalars stored in an npz file."""
    z = np.load(npz)
    for k in sorted(z.files):
        v = z[k]
        if v.ndim == 0:
            print(f"  {k:24s} = {v}")
        elif v.size <= 8:
            print(f"  {k:24s} = {np.array2string(v, precision=5)}")
        else:
            print(f"  {k:24s} : shape {v.shape}")

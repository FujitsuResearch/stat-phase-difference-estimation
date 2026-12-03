# Copyright (c) 2026 Fujitsu Limited
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Matplotlib style of the figures."""
from __future__ import annotations

import contextlib
from typing import Iterator

import matplotlib as mpl

# --- Okabe-Ito palette ------------------------------------------------------
OKABE_ITO = {
    "sky_blue":        "#56B4E9",
    "orange":          "#E69F00",
    "bluish_green":    "#009E73",
    "yellow":          "#F0E442",
    "blue":            "#0072B2",
    "vermillion":      "#D55E00",
    "reddish_purple":  "#CC79A7",
    "grey":            "#999999",
}

COLORS = {
    "ours":        "#2BB5A0",                   # proposed method
    "spe":         OKABE_ITO["orange"],         # SPE
    "spe_shifted": OKABE_ITO["sky_blue"],       # SPE, H(lambda+delta lambda)
    "exact":       "black",                     # exact-diagonalization reference
    "exact_fig07": "#666666",                   # exact curves of Fig. 7
}

FONTSIZE = {
    "fig05": dict(label=30, tick=30, legend=15, title=12),
    "fig06": dict(label=18, tick=18, legend=18, title=14.4),
    "fig07": dict(label=18, tick=18, legend=18, title=14.4),
    "fig08": dict(label=18, tick=18, legend=15, title=14.4),
}

#: aspect ratio of the axes in Figs. 6 and 7
BOX_ASPECT = 5.0 / 7.0

_BASE_RC = {
    "font.family":       "Times New Roman",
    "mathtext.fontset":  "stix",
    "figure.figsize":    (7.0, 5.0),
    "savefig.bbox":      None,     # tight_layout() is called explicitly
    "ps.fonttype":       42,
    "pdf.fonttype":      42,
}


mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["pdf.fonttype"] = 42


def font_available(name: str = "Times New Roman") -> bool:
    from matplotlib import font_manager
    return any(f.name == name for f in font_manager.fontManager.ttflist)


@contextlib.contextmanager
def paper_style(warn_missing_font: bool = True) -> Iterator[None]:
    """Context manager that applies the style of the paper."""
    if warn_missing_font and not font_available():
        import warnings
        warnings.warn(
            "'Times New Roman' was not found; matplotlib substitutes another font, "
            "so the figures differ from those in the paper. "
            "macOS: the font is installed by default (delete ~/.cache/matplotlib). "
            "Debian/Ubuntu: install ttf-mscorefonts-installer and then "
            "delete ~/.cache/matplotlib.",
            stacklevel=2)
    with mpl.rc_context(_BASE_RC):
        yield


def save(fig, path, dpi: int = 600) -> None:
    """Save as EPS / PDF / PNG with the same style."""
    fig.savefig(path, dpi=dpi, transparent=False)
    print(f"saved: {path}")

#!/usr/bin/env python3
"""Compact, three-step version of the publication schematic (180 x 58 mm)."""
from __future__ import annotations

# Resolve dataset/result locations while keeping saved provenance unchanged.
from pathlib import Path as _TEPath
import sys as _te_sys
_TE_REPO = next(p for p in _TEPath(__file__).resolve().parents if (p / 'AGENTS.md').is_file())
if str(_TE_REPO) not in _te_sys.path:
    _te_sys.path.insert(0, str(_TE_REPO))
from src.te_evolution.paths import resolve as _te_path, pair_input as _te_input


import json
import xml.etree.ElementTree as ET

import build_spacing_evolution_schematic as s
from matplotlib.patches import Circle


def main():
    human, bonobo = s.read_example()
    s.W, s.H = 180, 58
    s.fig.set_size_inches(s.W / 25.4, s.H / 25.4)
    s.ax.set_xlim(0, s.W)
    s.ax.set_ylim(s.H, 0)
    s.texts.clear()
    base = s.BASE + "_compact"

    s.label(4, 5, "Evolution of p53–coregulator motif spacing", 11, bold=True)
    s.motif(130, 5, 4, 2.5, s.BLUE)
    s.label(134, 5, "p53", 7.4)
    s.motif(147, 5, 4, 2.5, s.ORANGE)
    s.label(151, 5, "Coregulator", 7.4)

    for x, title in [(4, "1  Compare orthologous TEs"),
                     (65, "2  Measure motif spacing"),
                     (124, "3  Reconstruct and test")]:
        s.label(x, 14.5, title, 8.1, bold=True)
        s.line(x, 18, x+51, 18, s.LINE, .6)

    # Same insertion in three species; only Pan forms the sister group.
    s.line(5, 34, 8, 34, s.MUTED)
    s.line(8, 26, 8, 39.5, s.MUTED)
    s.line(8, 26, 13, 26, s.MUTED)
    s.line(8, 39.5, 10.5, 39.5, s.MUTED)
    s.line(10.5, 35, 10.5, 44, s.MUTED)
    for yy in (35, 44):
        s.line(10.5, yy, 13, yy, s.MUTED)
    for name, yy, d in [("Human", 26, 82), ("Chimp", 35, 82), ("Bonobo", 44, 78)]:
        s.label(15, yy, name, 7.2)
        s.line(30, yy, 54, yy, s.MUTED, .7)
        s.rect(32, yy-2, 20, 4, s.TE)
        for xx in (30, 52.7):
            s.rect(xx, yy-.5, 1.3, 1, s.MUTED)
        s.motif(36, yy, 3, 2.5, s.BLUE)
        s.motif(36+d*.14, yy, 2.7, 2.5, s.ORANGE)
    s.label(4, 53, "Same insertion across species", 7.1, s.MUTED)
    s.arrow(57, 35, 62, 35)

    # Retain the real example, without ancillary method text.
    px, scale = 85, .25
    s.label(px, 22, "p53", 7, s.BLUE, ha="center")
    s.label(px+82*scale, 22, "TEAD", 7, s.ORANGE, ha="center")
    for name, yy, row in [("Human", 28, human), ("Bonobo", 42, bonobo)]:
        d = float(row["signed_spacing_bp"])
        cx = px + d*scale
        s.label(65, yy, name, 7.2)
        s.rect(81, yy-2, 31, 4, s.TE)
        s.motif(px, yy, 21*scale, 2.8, s.BLUE)
        s.motif(cx, yy, 19*scale, 2.8, s.ORANGE)
        for xx in (px, cx):
            s.line(xx, yy+1.8, xx, yy+5.5, s.MUTED, .5)
        s.arrow(px, yy+4.8, cx, yy+4.8, s.MUTED, .5, both=True)
        mid = (px+cx)/2
        s.rect(mid-5, yy+3.1, 10, 3.5, s.WHITE, zorder=7)
        s.label(mid, yy+4.8, f"{d:g} bp", 7.2, ha="center", zorder=8)
    s.label(65, 53, "Same motifs; 4-bp spacer difference", 7.1, s.MUTED)
    s.arrow(116.5, 35, 121.5, 35)

    # Conceptual branch outcomes, not inferred events or estimated frequencies.
    s.line(125, 35, 129, 35, s.PURPLE, .7, dash=True)
    s.line(129, 26, 129, 44, s.PURPLE, .7, dash=True)
    s.ax.add_patch(Circle((125, 35), .85, facecolor=s.WHITE, edgecolor=s.PURPLE, lw=.7))
    for yy, name, shift, lost in [(26, "Retained", 0, False),
                                  (35, "Shifted", 3, False),
                                  (44, "Motif loss", 0, True)]:
        s.line(129, yy, 133, yy, s.PURPLE, .7, dash=True)
        s.rect(133, yy-2, 19, 4, s.TE)
        s.motif(137, yy, 3.4, 2.5, s.BLUE)
        s.motif(145+shift, yy, 3, 2.5, s.ORANGE, lost=lost)
        s.label(155, yy, name, 7.2)
    s.label(124, 53, "Ancestry + neutral model (proposed)", 7.1, s.MUTED)

    checks = s.validate_layout()
    metadata = {"Title": "Evolution of p53–coregulator motif spacing",
                "Creator": "Matplotlib; editable compact vector schematic"}
    s.fig.savefig(s.OUT / f"{base}.svg", metadata=metadata)
    s.fig.savefig(s.OUT / f"{base}.pdf", metadata=metadata)
    s.fig.savefig(s.OUT / f"{base}.png", dpi=600)
    s.fig.savefig(s.OUT / f"{base}_preview.png", dpi=200)
    root = ET.parse(s.OUT / f"{base}.svg")
    ns = {"s": "http://www.w3.org/2000/svg"}
    checks.update({"size_mm": [s.W, s.H], "png_dpi": 600,
                   "area_reduction_percent": round(100*(1-58/218), 1),
                   "svg_text_elements": len(root.findall(".//s:text", ns)),
                   "embedded_images": len(root.findall(".//s:image", ns)),
                   "source_example_checked": "LTR10C_0038: human 82 bp, bonobo 78 bp"})
    (s.OUT / "compact_validation.json").write_text(json.dumps(checks, indent=2)+"\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Editable publication schematic; only panel c contains measured data.

Run from any directory with the project's .venv/bin/python. Outputs are isolated
from analysis results. The real example is read from the retained pair table.
"""
from __future__ import annotations

# Resolve dataset/result locations while keeping saved provenance unchanged.
from pathlib import Path as _TEPath
import sys as _te_sys
_TE_REPO = next(p for p in _TEPath(__file__).resolve().parents if (p / 'AGENTS.md').is_file())
if str(_TE_REPO) not in _te_sys.path:
    _te_sys.path.insert(0, str(_TE_REPO))
from src.te_evolution.paths import resolve as _te_path, pair_input as _te_input


import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyArrowPatch

ROOT = _TE_REPO
OUT = _te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/figures/spacing_evolution_schematic')
SOURCE = _te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/example_pair_states.tsv')
BASE = "p53_coregulator_TE_spacing_evolution"
W, H = 180, 218
INK, MUTED = "#243442", "#56616B"
BLUE, ORANGE = "#267BA5", "#C77E25"
TEAL, PURPLE = "#287F74", "#84699B"
LINE, TE, PALE = "#C8CFD4", "#E8ECEF", "#F4F6F7"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.unicode_minus": False, "savefig.facecolor": "white",
})
fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=160)
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
ax.axis("off")
texts = []


def label(x, y, s, size=7.5, color=INK, bold=False, ha="left", va="center", **kw):
    t = ax.text(x, y, s, fontsize=size, color=color,
                weight="bold" if bold else "normal", ha=ha, va=va,
                linespacing=1.35, clip_on=False, **kw)
    texts.append(t)
    return t


def line(x1, y1, x2, y2, color=LINE, lw=.7, dash=False, zorder=1):
    return ax.plot([x1, x2], [y1, y2], color=color, lw=lw,
                   ls=(0, (2, 2)) if dash else "-", solid_capstyle="round",
                   zorder=zorder)[0]


def rect(x, y, w, h, fill=TE, edge=None, lw=.7, dash=False, zorder=1):
    p = Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge,
                  lw=lw, linestyle=(0, (2, 2)) if dash else "-", zorder=zorder)
    ax.add_patch(p)
    return p


def arrow(x1, y1, x2, y2, color=MUTED, lw=.8, both=False, dash=False):
    p = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="<->" if both else "-|>",
                        mutation_scale=7, lw=lw, color=color, shrinkA=0, shrinkB=0,
                        linestyle=(0, (2, 2)) if dash else "-")
    ax.add_patch(p)
    return p


def motif(cx, cy, width=7, height=3.3, color=BLUE, direction=1, lost=False):
    left, right = cx - width / 2, cx + width / 2
    tip = min(1.2, width / 3)
    pts = [(left, cy-height/2), (right-tip, cy-height/2),
           (right, cy), (right-tip, cy+height/2), (left, cy+height/2)]
    if direction < 0:
        pts = [(2*cx-x, y) for x, y in pts]
    p = Polygon(pts, closed=True, facecolor=WHITE if lost else color,
                edgecolor=color, lw=.7, linestyle=(0, (2, 1.4)) if lost else "-", zorder=4)
    ax.add_patch(p)
    if lost:
        line(left, cy+height*.65, right, cy-height*.65, MUTED, .8, zorder=5)


def panel(letter, title, x, y, proposed=False):
    label(x, y, letter, 10.5, bold=True)
    label(x+6, y, title, 8.5, bold=True)
    line(x, y+4, x+79, y+4, LINE, .65, dash=proposed)


def dna(x1, x2, y, p53=None, partner=None, flank=False):
    line(x1, y, x2, y, MUTED, .8)
    rect(x1+6 if flank else x1, y-2.9, x2-x1-(12 if flank else 0), 5.8, TE)
    if flank:
        rect(x1, y-1, 4, 2, MUTED)
        rect(x2-4, y-1, 4, 2, MUTED)
    if p53 is not None:
        motif(p53, y)
    if partner is not None:
        motif(partner, y, 5.5, color=ORANGE)


def tree(x, y, labels, spacing=6, branch_color=MUTED, inferred=False):
    """Three tips: first two are sisters; no temporal scale is implied."""
    ys = [y, y+spacing, y+2*spacing]
    root_y = (ys[0]+ys[-1])/2
    sister_y = (ys[0]+ys[1])/2
    line(x, root_y, x+3, root_y, branch_color)
    line(x+3, sister_y, x+3, ys[2], branch_color)
    line(x+3, sister_y, x+7, sister_y, branch_color)
    line(x+7, ys[0], x+7, ys[1], branch_color)
    for sx, yy in [(x+7, ys[0]), (x+7, ys[1]), (x+3, ys[2])]:
        line(sx, yy, x+12, yy, branch_color)
    if inferred:
        ax.add_patch(Circle((x+3, root_y), .9, facecolor=WHITE, edgecolor=PURPLE, lw=.8, zorder=5))
    for yy, s in zip(ys, labels):
        label(x+14, yy, s, 7.1)


def read_example():
    with SOURCE.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    wanted = {r["assembly"]: r for r in rows
              if r["site_id"] == "LTR10C_0038_5dca4d808ffb7364"}
    human, bonobo = wanted["hg38"], wanted["panPan2"]
    assert all(float(r["p53_pass"]) == float(r["partner_pass"]) == 1 for r in (human, bonobo))
    assert (float(human["signed_spacing_bp"]), float(bonobo["signed_spacing_bp"])) == (82, 78)
    assert (float(human["spacing_in_window"]), float(bonobo["spacing_in_window"])) == (1, 0)
    return human, bonobo


def build():
    human, bonobo = read_example()
    label(6, 6.7, "p53–coregulator spacing through TE evolution", 13, bold=True)
    label(6, 13, "Comparative framework for transposable-element regulatory architecture", 8, MUTED)
    motif(9, 21, 6, 3, BLUE)
    label(14, 21, "p53 motif", 7.4)
    motif(46, 21, 6, 3, ORANGE)
    label(51, 21, "Coregulator motif", 7.4)
    rect(87, 19.5, 7, 3, TE, LINE)
    label(97, 21, "TE sequence", 7.4)
    label(174, 21, "Arrows: motif orientation", 7.1, MUTED, ha="right")

    # a: inputs. Rows are conceptual; they do not constitute inferred ancestry.
    panel("a", "Assemble comparative inputs", 6, 31)
    label(6, 41, "Assemblies + TE annotations + species tree", 7.5)
    for yy, name, pp, cc in [(49, "Species 1", 45, 66), (58, "Species 2", 44, 68), (67, "Species 3", 47, 62)]:
        label(6, yy, name, 7.3, MUTED)
        dna(29, 81, yy, pp, cc, flank=True)
    label(6, 76, "Freeze motif models, orientation and spacing windows", 7.2)
    label(6, 81, "Record TE family, subfamily and assembly version", 7.2, MUTED)

    # b: orthology is established by flanks, independently of motif presence.
    panel("b", "Establish insertion orthology", 95, 31)
    label(95, 41, "Reciprocal flanks identify the same genomic locus", 7.3)
    for yy, state in [(50, "Present"), (61, "Empty site"), (72, "Unresolved")]:
        label(143, yy, state, 7.3, MUTED)
        for xx in (98, 132):
            rect(xx, yy-1, 5, 2, MUTED)
        if state == "Present":
            dna(104, 131, yy, 111, 123)
        elif state == "Empty site":
            line(103, yy, 132, yy, MUTED, .8)
            line(115, yy-1.4, 119, yy+1.4, MUTED, .8)
        else:
            line(103, yy, 112, yy, MUTED, .8)
            line(124, yy, 132, yy, MUTED, .8)
            label(118, yy, "?", 9, MUTED, ha="center")
    for xx in (100.5, 134.5):
        line(xx, 46, xx, 76, LINE, .6, dash=True)
    label(95, 81, "Keep partial loci and missing sequence explicitly", 7.2, MUTED)
    arrow(87.3, 57, 92.7, 57)

    # c: the only quantitative panel, read from retained evidence.
    panel("c", "Track homologous motif pairs", 6, 93)
    label(6, 102, "LTR10C_0038  ·  p53–TEAD example", 7.5)
    px, scale = 32.5, .44
    label(px, 109, "p53", 7.2, BLUE, ha="center")
    label(px+82*scale, 109, "TEAD", 7.2, ORANGE, ha="center")
    for row, yy, name in [(human, 117, "Human"), (bonobo, 133, "Bonobo")]:
        d = float(row["signed_spacing_bp"])
        cx = px + d*scale
        label(6, yy, name, 7.4)
        rect(26, yy-2.5, 52, 5, TE)
        motif(px, yy, 21*scale, 3.6, BLUE)
        motif(cx, yy, 19*scale, 3.6, ORANGE)
        for xx in (px, cx):
            line(xx, yy+2.3, xx, yy+6.5, MUTED, .55)
        arrow(px, yy+5.7, cx, yy+5.7, MUTED, .55, both=True)
        rect((px+cx)/2-7, yy+3.7, 14, 4.1, WHITE, zorder=7)
        label((px+cx)/2, yy+5.7, f"{d:g} bp", 7.3, ha="center", zorder=8)
    label(6, 145, "Δd = −4 bp; both motifs remain above threshold", 7.2, TEAL)
    label(6, 150, "Signed center distance; frozen window: 80–85 bp", 7.1, MUTED)

    # d: symbols communicate changes independently of color.
    panel("d", "Distinguish sequence outcomes", 95, 93)
    outcomes = [(105, "Retained pair", "same"), (114, "Spacing shift", "shift"),
                (123, "Motif disruption", "loss"), (132, "Alternative pair", "alternate"),
                (141, "Unresolved", "unknown")]
    for yy, name, kind in outcomes:
        rect(97, yy-2.3, 33, 4.6, TE)
        label(135, yy, name, 7.3)
        if kind == "unknown":
            line(105, yy, 123, yy, MUTED, .7, dash=True)
            rect(111, yy-2.3, 8, 4.6, WHITE, zorder=3)
            label(115, yy, "?", 8, MUTED, ha="center", zorder=5)
            continue
        motif(104, yy, 5.5, 3, BLUE)
        motif(124 if kind == "shift" else 119, yy, 4.8, 3, ORANGE,
              lost=kind in ("loss", "alternate"))
        if kind == "alternate":
            motif(127, yy, 3.6, 3, ORANGE)
        if kind == "shift":
            line(113, yy-3.4, 117, yy-3.4, PURPLE, 1.7)
    label(95, 150, "Link shared changes; retain site-pair identity", 7.2, MUTED)
    arrow(87.3, 123, 92.7, 123)

    # e and f are explicitly prospective. Trees are schematic, unscaled.
    panel("e", "Reconstruct evolutionary histories", 6, 162, proposed=True)
    label(6, 172, "Within one insertion", 7.3, bold=True)
    label(47, 172, "Across TE insertions", 7.3, bold=True)
    tree(7, 181, ["Chimp", "Bonobo", "Human"], spacing=5.5, inferred=True)
    tree(48, 181, ["Locus 1", "Locus 2", "Locus 3"], spacing=5.5, branch_color=PURPLE, inferred=True)
    label(6, 199, "Species tree", 7.2, MUTED)
    label(47, 199, "Ancestral TE-copy tree", 7.1, MUTED)
    label(6, 206, "Infer bases + indels; propagate ancestry uncertainty", 7.1)

    panel("f", "Test spacing-specific retention", 95, 162, proposed=True)
    rect(95, 170, 79, 12, PALE)
    label(134.5, 173.7, "Spacing retained, given both motifs survive", 7.3, bold=True, ha="center")
    label(134.5, 178.5, "Observed retention ↔ calibrated sequence simulations", 7.0, MUTED, ha="center")
    arrow(134.5, 184, 134.5, 188)
    for xx, name in [(95, "Motif survival"), (122.5, "Spacing"), (150, "Joint grammar")]:
        rect(xx, 190, 24, 7, WHITE, LINE, .65)
        label(xx+12, 193.5, name, 7.1, ha="center")
    label(95, 201, "Match context; simulate substitutions + indels", 7.1)
    label(95, 206, "Account for shared loci, ascertainment and multiplicity", 7.0, MUTED)
    arrow(87.3, 187, 92.7, 187, PURPLE, dash=True)

    line(6, 211, 174, 211, LINE, .6)
    label(6, 214.5, "Workflow schematic. Panel c: observed data. Panels e–f: proposed inference; no selection result is shown.", 7.0, MUTED)


def validate_layout():
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(t, t.get_window_extent(renderer=renderer)) for t in texts]
    canvas = fig.bbox
    clipped, overlaps = [], []
    for t, b in boxes:
        if b.x0 < canvas.x0 or b.y0 < canvas.y0 or b.x1 > canvas.x1 or b.y1 > canvas.y1:
            clipped.append(t.get_text())
    for i, (t1, b1) in enumerate(boxes):
        for t2, b2 in boxes[i+1:]:
            ix = min(b1.x1, b2.x1)-max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1)-max(b1.y0, b2.y0)
            if ix > .6 and iy > .6:
                overlaps.append([t1.get_text(), t2.get_text()])
    if clipped or overlaps:
        raise RuntimeError(json.dumps({"clipped": clipped, "text_overlaps": overlaps}, indent=2))
    return {"text_objects": len(texts), "clipped_labels": clipped,
            "text_overlaps": overlaps, "min_font_pt": min(t.get_fontsize() for t in texts)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    build()
    checks = validate_layout()
    metadata = {"Title": "p53–coregulator spacing through TE evolution",
                "Creator": "Matplotlib; editable vector schematic",
                "Description": "Six-panel comparative workflow. Only panel c shows measured values. Panels e–f are proposed inference."}
    fig.savefig(_te_path(_TE_REPO / 'te_evolution/results/figures/spacing_evolution_schematic' / (f"{BASE}.svg")), metadata=metadata)
    fig.savefig(_te_path(_TE_REPO / 'te_evolution/results/figures/spacing_evolution_schematic' / (f"{BASE}.pdf")), metadata={k:v for k,v in metadata.items() if k != "Description"})
    fig.savefig(_te_path(_TE_REPO / 'te_evolution/results/figures/spacing_evolution_schematic' / (f"{BASE}.png")), dpi=600)
    fig.savefig(_te_path(_TE_REPO / 'te_evolution/results/figures/spacing_evolution_schematic' / (f"{BASE}_preview.png")), dpi=200)
    svg = ET.parse(_te_path(_TE_REPO / 'te_evolution/results/figures/spacing_evolution_schematic' / (f"{BASE}.svg")))
    ns = {"s": "http://www.w3.org/2000/svg"}
    checks.update({"physical_size_mm": [W, H], "png_dpi": 600,
                   "svg_live_text_elements": len(svg.findall(".//s:text", ns)),
                   "svg_embedded_images": len(svg.findall(".//s:image", ns)),
                   "source": str(SOURCE.relative_to(_TE_REPO)),
                   "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   "observed_example": {"locus": "LTR10C_0038", "feature": "U00832",
                                        "human_bp": 82, "bonobo_bp": 78, "window_bp": [80, 85]},
                   "all_other_graphics": "Schematic; tree branch lengths and outcomes are not estimates."})
    assert checks["svg_live_text_elements"] > 50
    assert checks["svg_embedded_images"] == 0
    (_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/figures/spacing_evolution_schematic/validation.json')).write_text(json.dumps(checks, indent=2)+"\n")
    print(json.dumps({"output_dir": str(OUT), "validation": checks}, indent=2))


if __name__ == "__main__":
    main()

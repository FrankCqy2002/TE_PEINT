#!/usr/bin/env python3
"""Validate and plot paired FOSB mutation preferences in a fixed small panel.

Each observation compares complete, equally long endpoints, scored using their
own causal prefixes. No descendant generation, population weighting, pooled
confidence interval, or significance test is performed here. Every plotted
contrast is paired within the same original sequence and the same FOSB word.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_fosb_paired_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import yaml


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
GEOMETRIES = ("native", "move_60", "move_90", "sham_60", "sham_90")
STATES = ("on", "off1", "off2", "sham1", "sham2")
FAMILIES = ("motif_weakening", "all_mutations", "motif_preserving_or_strengthening")
COMPONENTS = {
    "total": "penalty_bits",
    "dna": "dna_penalty_bits",
    "end": "end_penalty_bits",
    "changed_base": "mutated_base_penalty_bits",
    "downstream_dna": "downstream_dna_penalty_bits",
}
COLORS = {60: "#167e9a", 90: "#b95826"}
MARKERS = {"training_exposed": "o", "validation_unmatched": "^", "test_unmatched": "s"}
PROTOCOL = {
    "schema": "paired_endpoint_mutation_analysis_v1",
    "endpoint_score": "log2 P(target DNA, END | fixed context source, distance); each target uses its own causal prefix",
    "mutation_penalty": "C = log2 P(unchanged target | source,d) - log2 P(single-FOSB-mutant target | same source,d)",
    "primary_mutation_family": "all single-base FOSB mutations with PWM delta strictly below zero, selected without model scores",
    "sensitivity_families": ["all 33 single-base mutations", "PWM delta >= 0 (preserving or strengthening PWM score)"],
    "within_context_summary": "equal mean over the same mutation IDs; no sequence length normalization",
    "p53_effect": "D = C(on) - mean(C(off1), C(off2))",
    "edit_control_effect": "N = C(on) - mean(C(sham1), C(sham2))",
    "adjusted_p53_effect": "A = D-N = mean(C(sham1), C(sham2)) - mean(C(off1), C(off2))",
    "primary_spacing_contrast": "A(native) - A(move_s), separately for s=60 and s=90",
    "background_swap_sensitivity": "A(sham_s) - A(move_s); sham_s keeps FOSB at its native spacing",
    "unadjusted_spacing_sensitivity": "D(native) - D(move_s)",
    "distance_sensitivity": "each contrast minus its value at the smallest evaluated positive distance; this is not d=0",
    "decomposition": "changed target base, downstream DNA, and terminal END contributions; their sum equals complete endpoint contrast",
    "aggregation": "show every selected background; descriptive counts and medians only; no group weighting, pooled mean, confidence intervals, or p-values",
    "exposure": "retain training exposure labels; absence of an exact/RC match does not establish independence from training",
    "interpretation": "positive adjusted spacing contrast means stronger p53-specific mutation penalty at native spacing in the model; not marginal retention, selection, or independent biological replication",
    "limits": "block swaps change local DNA context; p53 shams are matched edits, not established biologically neutral mutations; related backgrounds remain related",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No output rows for {path.name}")
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def retained(mutation: dict, family: str) -> bool:
    delta = float(mutation["pwm_delta"])
    return family == "all_mutations" or (delta < 0 if family == "motif_weakening" else delta >= 0)


@dataclass
class Background:
    """Original source metadata plus a complete, controlled context factorial."""

    meta: dict
    contexts: dict

    @property
    def sample_id(self) -> str:
        return self.meta["sample_id"]

    @property
    def label(self) -> str:
        name = self.meta.get("panel_id", self.sample_id)
        return f"{name} · {self.meta['source_species']}"

    @property
    def marker(self) -> str:
        return MARKERS[self.meta["exposure_stratum"]]

    def annotation(self) -> dict:
        return {key: self.meta.get(key, "") for key in (
            "sample_id", "panel_id", "source_id", "source_group", "aggregation_group",
            "source_species", "source_subfamily", "exposure_stratum", "fold")}


class PairedConstraintPlotter:
    """Audit matched endpoint scores and render per-background effects."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path.resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        self.results = ROOT / self.config["output"]
        self.figures = HERE / "figures"
        self.figures.mkdir(parents=True, exist_ok=True)
        self.manifest_path = ROOT / self.config["selection"]
        manifest = [json.loads(line) for line in self.manifest_path.read_text().splitlines() if line.strip()]
        if not manifest or len({r["sample_id"] for r in manifest}) != len(manifest):
            raise ValueError("Panel must contain distinct, nonempty background IDs")
        self.backgrounds = []
        for record in manifest:
            contexts = {(c["geometry"], c["p53_state"]): c for c in record["contexts"]}
            if set(contexts) != {(g, s) for g in GEOMETRIES for s in STATES}:
                raise ValueError(f"Incomplete context factorial: {record['sample_id']}")
            self.backgrounds.append(Background(record, contexts))
        self.distances = [float(d) for d in self.config["distances"]["values"]]
        if not all(d > 0 for d in self.distances) or not np.all(np.diff(self.distances) > 0):
            raise ValueError("Distances must be strictly increasing and positive")
        self.table_path = self.results / "per_mutation_scores.tsv"
        self.raw = self.read_and_check()
        self.context_rows, self.context_values = self.summarize_contexts()
        self.effect_rows, self.effects = self.compute_effects()
        self.contrast_rows = self.compute_contrasts()
        plt.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
            "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white",
            "pdf.fonttype": 42,
        })

    def read_and_check(self) -> dict:
        """Reject missing pairs, changed mutation sets, and inconsistent arithmetic."""
        summary = json.loads((self.results / "inference_summary.json").read_text())
        if summary["status"] != "completed":
            raise ValueError("Refusing to plot an incomplete inference run")
        if summary["scores_sha256"] != digest(self.table_path):
            raise ValueError("Mutation score table changed after inference")
        for key, path in (("selection_sha256", self.manifest_path), ("config_sha256", self.config_path)):
            if summary["fingerprint"][key] != digest(path):
                raise ValueError(f"Inference provenance does not match the plotted panel: {key}")
        with self.table_path.open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        data = {}
        required_numeric = ["distance", "pwm_delta", "reference_log2p", "mutant_log2p", *COMPONENTS.values(),
                            "reference_dna_log2p", "mutant_dna_log2p", "reference_end_log2p", "mutant_end_log2p"]
        arithmetic_errors = []
        for row in rows:
            for name in required_numeric:
                row[name] = float(row[name])
                if not np.isfinite(row[name]):
                    raise ValueError(f"Nonfinite endpoint score: {name}")
            key = (row["sample_id"], row["context_id"], row["mutation_id"], row["distance"])
            if key in data:
                raise ValueError(f"Duplicate mutation score: {key}")
            data[key] = row
            arithmetic_errors.extend([
                abs(row["penalty_bits"] - (row["reference_log2p"] - row["mutant_log2p"])),
                abs(row["dna_penalty_bits"] - (row["reference_dna_log2p"] - row["mutant_dna_log2p"])),
                abs(row["end_penalty_bits"] - (row["reference_end_log2p"] - row["mutant_end_log2p"])),
                abs(row["penalty_bits"] - row["dna_penalty_bits"] - row["end_penalty_bits"]),
                abs(row["dna_penalty_bits"] - row["mutated_base_penalty_bits"] - row["downstream_dna_penalty_bits"]),
            ])
        if not rows or max(arithmetic_errors) > 1e-8:
            raise AssertionError("Complete endpoint penalty decomposition is inconsistent")
        expected = set()
        for background in self.backgrounds:
            native = background.contexts[("native", "on")]
            mutation_definition = {m["mutation_id"]: (m["ref"], m["alt"], float(m["pwm_delta"]))
                                   for m in native["mutations"]}
            if len(mutation_definition) != 33:
                raise AssertionError("Expected all 11 x 3 FOSB substitutions")
            for (geometry, state), context in background.contexts.items():
                current = {m["mutation_id"]: (m["ref"], m["alt"], float(m["pwm_delta"]))
                           for m in context["mutations"]}
                if current != mutation_definition:
                    raise AssertionError("Different mutations were compared across contexts")
                for distance in self.distances:
                    references = []
                    for mutation in context["mutations"]:
                        key = (background.sample_id, context["context_id"], mutation["mutation_id"], distance)
                        expected.add(key)
                        if key not in data:
                            raise AssertionError(f"Missing controlled mutation: {key}")
                        row = data[key]
                        if row["geometry"] != geometry or row["p53_state"] != state:
                            raise AssertionError("Geometry/state does not match the frozen panel")
                        if row["pwm_delta"] != float(mutation["pwm_delta"]):
                            raise AssertionError("PWM delta changed after panel construction")
                        if int(row["spacing_bp"]) != int(context["spacing_bp"]):
                            raise AssertionError("Scored motif spacing changed")
                        references.append(row["reference_log2p"])
                    if np.ptp(references) > 1e-10:
                        raise AssertionError("Mutants were scored against different reference endpoints")
        if set(data) != expected:
            raise AssertionError("Unexpected score rows outside the selected factorial")
        self.audit = {"passed": True, "mutation_distance_rows": len(rows),
                      "maximum_arithmetic_error_bits": max(arithmetic_errors),
                      "complete_factorial": True, "identical_mutation_sets_across_contexts": True,
                      "endpoint_decomposition_verified": True}
        return data

    def summarize_contexts(self) -> tuple[list[dict], dict]:
        """Average mutations within context, never collapse sequence backgrounds."""
        rows, lookup = [], {}
        for background in self.backgrounds:
            for (geometry, state), context in background.contexts.items():
                for family in FAMILIES:
                    mutations = [m for m in context["mutations"] if retained(m, family)]
                    if not mutations:
                        continue
                    for distance in self.distances:
                        scores = [self.raw[(background.sample_id, context["context_id"], m["mutation_id"], distance)]
                                  for m in mutations]
                        row = dict(background.annotation(), context_id=context["context_id"], geometry=geometry,
                                   spacing_bp=context["spacing_bp"], p53_state=state,
                                   mutation_family=family, mutation_count=len(mutations), distance=distance)
                        for component, column in COMPONENTS.items():
                            row[f"{component}_penalty_bits"] = float(np.mean([r[column] for r in scores]))
                        rows.append(row)
                        lookup[(background.sample_id, geometry, state, family, distance)] = row
        return rows, lookup

    def compute_effects(self) -> tuple[list[dict], dict]:
        """Separate p53 disruption, matched edits, and their difference."""
        rows, lookup = [], {}
        for background in self.backgrounds:
            for geometry in GEOMETRIES:
                for family in FAMILIES:
                    for distance in self.distances:
                        keys = [(background.sample_id, geometry, state, family, distance) for state in STATES]
                        if not all(key in self.context_values for key in keys):
                            continue
                        contexts = {state: self.context_values[key] for state, key in zip(STATES, keys)}
                        row = dict(background.annotation(), geometry=geometry,
                                   spacing_bp=contexts["on"]["spacing_bp"], mutation_family=family,
                                   mutation_count=contexts["on"]["mutation_count"], distance=distance)
                        for component in COMPONENTS:
                            column = f"{component}_penalty_bits"
                            on = contexts["on"][column]
                            off = np.mean([contexts[state][column] for state in ("off1", "off2")])
                            sham = np.mean([contexts[state][column] for state in ("sham1", "sham2")])
                            row[f"{component}_p53_effect_bits"] = float(on-off)
                            row[f"{component}_edit_control_effect_bits"] = float(on-sham)
                            row[f"{component}_adjusted_effect_bits"] = float(sham-off)
                        rows.append(row)
                        lookup[(background.sample_id, geometry, family, distance)] = row
        return rows, lookup

    def compute_contrasts(self) -> list[dict]:
        """Compare paired spacings, including a matched background-swap check."""
        rows = []
        for background in self.backgrounds:
            for family in FAMILIES:
                for offset in (60, 90):
                    for distance in self.distances:
                        key = (background.sample_id, "native", family, distance)
                        if key not in self.effects:
                            continue
                        native = self.effects[key]
                        moved = self.effects[(background.sample_id, f"move_{offset}", family, distance)]
                        sham = self.effects[(background.sample_id, f"sham_{offset}", family, distance)]
                        row = dict(background.annotation(), mutation_family=family,
                                   mutation_count=native["mutation_count"], native_spacing_bp=native["spacing_bp"],
                                   alternative_spacing_bp=offset, distance=distance)
                        for component in COMPONENTS:
                            for name, reference, effect in (
                                ("adjusted", native, "adjusted_effect_bits"),
                                ("unadjusted", native, "p53_effect_bits"),
                                ("background_swap_sensitivity", sham, "adjusted_effect_bits"),
                            ):
                                col = f"{component}_{effect}"
                                row[f"{component}_{name}_spacing_contrast_bits"] = float(reference[col]-moved[col])
                        rows.append(row)
        reference_rows = {(r["sample_id"], r["mutation_family"], r["alternative_spacing_bp"]): r
                          for r in rows if r["distance"] == self.distances[0]}
        for row in rows:
            baseline = reference_rows[(row["sample_id"], row["mutation_family"], row["alternative_spacing_bp"])]
            for column in list(row):
                if column.endswith("_spacing_contrast_bits"):
                    row[column.replace("_bits", "_change_from_low_distance_bits")] = row[column]-baseline[column]
        return rows

    def save_figure(self, figure: plt.Figure, name: str) -> None:
        for extension in ("png", "pdf"):
            figure.savefig(self.figures/f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(figure)

    def selected_contrasts(self, background: Background, offset: int) -> list[dict]:
        return sorted([r for r in self.contrast_rows if r["sample_id"] == background.sample_id
                       and r["mutation_family"] == "motif_weakening" and r["alternative_spacing_bp"] == offset],
                      key=lambda r: r["distance"])

    def plot_high_distance(self) -> None:
        """One point per background: raw counts never become weighted replicates."""
        height = max(5.5, 0.47*len(self.backgrounds)+2.0)
        figure, axes = plt.subplots(1, 2, figsize=(12.0, height), sharey=True)
        for axis, offset in zip(axes, (60, 90)):
            for index, background in enumerate(self.backgrounds):
                row = self.selected_contrasts(background, offset)[-1]
                primary = row["total_adjusted_spacing_contrast_bits"]
                sensitivity = row["total_background_swap_sensitivity_spacing_contrast_bits"]
                axis.plot([primary, sensitivity], [index, index], color=COLORS[offset], alpha=.5, lw=1)
                axis.scatter(primary, index, color=COLORS[offset], marker=background.marker, s=47, zorder=3)
                axis.scatter(sensitivity, index, facecolors="white", edgecolors=COLORS[offset], marker="D", s=27, zorder=3)
            axis.axvline(0, color="0.35", lw=.9, ls="--")
            axis.set_title(f"Native +34–38 versus +{offset} bp")
            axis.set_xlabel("p53-dependent mutation penalty difference (bits)")
            axis.grid(axis="x", alpha=.15)
            axis.set_yticks(range(len(self.backgrounds)), [b.label for b in self.backgrounds])
        axes[0].invert_yaxis()
        handles = [Line2D([], [], color="0.25", marker="D", markerfacecolor="white", linestyle="none",
                          label="Background-swap sensitivity")]
        labels = {"training_exposed": "Training-exposed", "validation_unmatched": "Validation, no exact/RC match",
                  "test_unmatched": "Test, no exact/RC match"}
        handles.extend(Line2D([], [], color="0.25", marker=MARKERS[key], linestyle="none", label=labels[key])
                       for key in MARKERS if any(b.meta["exposure_stratum"] == key for b in self.backgrounds))
        figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
        figure.suptitle("Controlled FOSB mutation test: every background shown", fontsize=14, y=.98)
        figure.text(.5, .925, f"PWM-weakening SNPs · d = {self.distances[-1]:.5f} · matched p53-edit adjustment\n"
                    "Positive values favor the native spacing; points are model contrasts, not biological replicates.",
                    ha="center", va="top", fontsize=10)
        figure.tight_layout(rect=[0, .11, 1, .88])
        self.save_figure(figure, "paired_spacing_high_distance")

    def plot_distance_curves(self) -> None:
        columns, rows = 2, math.ceil(len(self.backgrounds)/2)
        figure, axes = plt.subplots(rows, columns, figsize=(12, max(4.2, 2.55*rows)), squeeze=False, sharex=True)
        for axis, background in zip(axes.flat, self.backgrounds):
            for offset in (60, 90):
                values = self.selected_contrasts(background, offset)
                x = [v["distance"] for v in values]
                axis.plot(x, [v["total_adjusted_spacing_contrast_bits"] for v in values],
                          color=COLORS[offset], marker="o", ms=3, lw=1.5)
                axis.plot(x, [v["total_background_swap_sensitivity_spacing_contrast_bits"] for v in values],
                          color=COLORS[offset], ls=":", lw=1.3)
            axis.set_xscale("log")
            axis.axhline(0, color=".4", lw=.7)
            axis.set_title(background.label, fontsize=9.5, loc="left")
            axis.grid(alpha=.13)
        for axis in list(axes.flat)[len(self.backgrounds):]:
            axis.set_visible(False)
        figure.supxlabel("Evolutionary distance (estimated substitutions per base)", y=.055)
        figure.supylabel("Native minus alternative: adjusted p53-dependent penalty (bits)", x=.008)
        figure.suptitle("Distance response within each background · PWM-weakening FOSB mutations", fontsize=13, y=.995)
        handles = [Line2D([], [], color=COLORS[offset], lw=1.5, label=f"Native versus +{offset}") for offset in (60, 90)]
        handles.append(Line2D([], [], color=".3", lw=1.3, ls=":", label="Background-swap sensitivity"))
        figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
        figure.tight_layout(rect=[.025, .085, 1, .97])
        self.save_figure(figure, "paired_spacing_distance_curves")

    def plot_state_readouts(self) -> None:
        columns, rows = 2, math.ceil(len(self.backgrounds)/2)
        figure, axes = plt.subplots(rows, columns, figsize=(12, max(4.2, 2.6*rows)), squeeze=False)
        settings = [("on", ("on",), "#38548d", "o", -.12),
                    ("p53 disrupted", ("off1", "off2"), "#b04836", "s", 0),
                    ("matched p53-edit control", ("sham1", "sham2"), "#686868", "^", .12)]
        for axis, background in zip(axes.flat, self.backgrounds):
            for label, states, color, marker, offset in settings:
                for index, geometry in enumerate(("native", "move_60", "move_90")):
                    values = [self.context_values[(background.sample_id, geometry, state, "motif_weakening", self.distances[-1])]
                              ["total_penalty_bits"] for state in states]
                    mean = float(np.mean(values))
                    axis.plot([index+offset]*2, [min(values), max(values)], color=color, lw=1.5)
                    axis.scatter([index+offset]*len(values), values, color=color, marker="_", s=30, alpha=.6)
                    axis.scatter(index+offset, mean, color=color, marker=marker, s=28, zorder=3)
            axis.set_xticks(range(3), ["Native", "+60", "+90"])
            axis.set_title(background.label, fontsize=9.5, loc="left")
            axis.grid(axis="y", alpha=.15)
            axis.axhline(0, color=".5", lw=.6)
        for axis in list(axes.flat)[len(self.backgrounds):]:
            axis.set_visible(False)
        figure.supylabel("Mean endpoint mutation penalty (bits)", x=.008)
        figure.supxlabel("FOSB center spacing relative to p53 (bp)", y=.055)
        figure.suptitle(f"On, disrupted, and matched-edit contexts at d = {self.distances[-1]:.5f}", fontsize=13, y=.995)
        handles = [Line2D([], [], color=color, marker=marker, linestyle="none", label=label)
                   for label, _, color, marker, _ in settings]
        figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
        figure.text(.5, .945, "PWM-weakening mutations; bars span the two edit designs, not confidence intervals.", ha="center", fontsize=9)
        figure.tight_layout(rect=[.025, .085, 1, .93])
        self.save_figure(figure, "paired_context_penalties")

    def summary(self) -> dict:
        descriptive = []
        for family in FAMILIES:
            for offset in (60, 90):
                rows = [r for r in self.contrast_rows if r["mutation_family"] == family
                        and r["alternative_spacing_bp"] == offset and r["distance"] == self.distances[-1]]
                if not rows:
                    continue
                values = {column: np.array([r[column] for r in rows]) for column in (
                    "total_adjusted_spacing_contrast_bits", "total_unadjusted_spacing_contrast_bits",
                    "total_background_swap_sensitivity_spacing_contrast_bits",
                    "total_adjusted_spacing_contrast_change_from_low_distance_bits")}
                descriptive.append({"mutation_family": family, "alternative_spacing_bp": offset,
                    "distance": self.distances[-1], "background_count": len(rows),
                    "values": {key: {"positive_count": int((v > 0).sum()), "negative_count": int((v < 0).sum()),
                                     "median_bits": float(np.median(v)), "minimum_bits": float(v.min()),
                                     "maximum_bits": float(v.max())} for key, v in values.items()}})
        primary = [r for r in self.contrast_rows if r["mutation_family"] == "motif_weakening"
                   and r["distance"] == self.distances[-1]]
        return {"status": "completed", "protocol": PROTOCOL, "audit": self.audit,
                "backgrounds": len(self.backgrounds), "exposure_counts": dict(Counter(b.meta["exposure_stratum"] for b in self.backgrounds)),
                "source_groups": len({b.meta["source_group"] for b in self.backgrounds}),
                "distances": self.distances, "descriptive_panel_summaries": descriptive,
                "per_background_primary_high_distance": primary,
                "maximum_absolute_end_spacing_contrast_bits": max(abs(r["end_adjusted_spacing_contrast_bits"]) for r in primary),
                "provenance": {"config_sha256": digest(self.config_path), "manifest_sha256": digest(self.manifest_path),
                               "mutation_scores_sha256": digest(self.table_path), "plot_script_sha256": digest(Path(__file__))},
                "interpretation": "Results characterize this selected panel only; no population estimate, phylogenetic independence, or significance claim."}

    def run(self) -> None:
        save_tsv(self.results/"context_mutation_penalties.tsv", self.context_rows)
        save_tsv(self.results/"p53_effects_by_background.tsv", self.effect_rows)
        save_tsv(self.results/"spacing_contrasts_by_background.tsv", self.contrast_rows)
        save_json(self.results/"plot_summary.json", self.summary())
        self.plot_high_distance()
        self.plot_distance_curves()
        self.plot_state_readouts()
        print(json.dumps({"status": "completed", "backgrounds": len(self.backgrounds),
                          "figures": str(self.figures), "audit": self.audit}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config/pilot.yaml")
    parser.add_argument("--write-protocol", action="store_true", help="Freeze analysis definitions without reading model scores")
    args = parser.parse_args()
    if args.write_protocol:
        config = yaml.safe_load(args.config.read_text())
        save_json(ROOT/config["output"]/"plot_protocol.json", {
            "protocol": PROTOCOL, "plot_script_sha256": digest(Path(__file__)),
            "config_sha256": digest(args.config), "scores_read": False,
        })
    else:
        PairedConstraintPlotter(args.config).run()

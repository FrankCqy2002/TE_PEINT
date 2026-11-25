#!/usr/bin/env python3
"""Audit and plot matched p53-motif-negative / TEAD-intact source controls.

Each condition supplies its own DNA to BOTH the source encoder and decoder
reference. The readout is conditional local TEAD support, not a probability of
motif survival. Three matched edits are design replicates within each source;
they are averaged before any source-level summary and are not biological
replicates. This script uses CPU only and never loads the trained model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_negative_control_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
P53 = "P53.H14CORE.0.P.B"
TEAD = "TEAD1.H14CORE.0.PSM.A"
KINDS = ("wild_type", "p53_negative", "p53_retaining_edit")
COLORS = {"wild_type": "#303945", "p53_negative": "#9649a4", "p53_retaining_edit": "#b17a28"}
LABELS = {"wild_type": "Original source", "p53_negative": "p53-motif-negative edits",
          "p53_retaining_edit": "p53-motif-retaining edits"}
FOLD_NAMES = {"train": "Training", "test": "Test", "validation": "Validation"}
PLOT_PROTOCOL = {
    "primary_contrast": "TEAD support for retaining edit minus its matched negative edit",
    "sign": "Positive: the p53-motif-negative edit has lower local TEAD support",
    "within_source_aggregation": "Match by replicate ID, subtract, then average the three paired designs",
    "between_source_aggregation": "Equal weight per original source, with fold composition explicit",
    "reference": "Each condition uses its own edited source as its decoder reference",
    "motif_definition": "Frozen p53 PWM and strict score > threshold on both strands across the entire observed source",
    "support": "Local TEAD PWM weighted by ACGT probabilities conditional on next token being DNA",
    "replication": "Three design replicates per source are not independent biological samples",
    "uncertainty": "Show individual sources/designs; no confidence intervals or significance tests",
    "interpretation": "No claims of absent p53 binding, motif survival probability, or evolutionary selection",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_tsv(path, rows):
    with Path(path).open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class FrozenMotifAudit:
    """Independently recheck both-strand motif scores and preservation claims."""

    def __init__(self, models_path):
        self.path = Path(models_path)
        self.models = json.loads(self.path.read_text())

    def scan(self, sequence, name):
        model = self.models[name]
        weights = np.asarray(model["pwm"], dtype=float)
        width = weights.shape[1]
        if set(sequence) - set("ACGT") or len(sequence) < width:
            raise ValueError("The control audit requires complete known DNA")
        encoded = np.array(["ACGT".index(base) for base in sequence])
        windows = np.lib.stride_tricks.sliding_window_view(encoded, width)
        scored, hits = [], []
        for strand, oriented in (("+", windows), ("-", 3 - windows[:, ::-1])):
            scores = weights[oriented, np.arange(width)].sum(axis=1)
            scored.append(scores)
            for start in np.flatnonzero(scores > float(model["threshold"])):
                hits.append((int(start), strand, float(scores[start])))
        return {"maximum_score": float(np.max(scored)), "hits": sorted(hits),
                "hit_count": len(hits), "threshold": float(model["threshold"])}

    def focal_score(self, sequence, hit, name):
        word = sequence[hit["start"]:hit["end"]]
        if hit["strand"] == "-":
            word = word.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        weights = self.models[name]["pwm"]
        return sum(float(weights["ACGT".index(base)][index]) for index, base in enumerate(word))

    def validate_condition(self, record, condition, reference_tead):
        original, edited = record["source"], condition["sequence"]
        hit = record["source_tead"]
        changed = [index for index, (a, b) in enumerate(zip(original, edited)) if a != b]
        p53 = self.scan(edited, P53)
        tead = self.scan(edited, TEAD)
        kind = condition["kind"]
        if len(original) != len(edited) or Counter(original) != Counter(edited):
            raise AssertionError("An edit changed sequence length or nucleotide composition")
        if edited[hit["start"]:hit["end"]] != original[hit["start"]:hit["end"]]:
            raise AssertionError("Focal TEAD letters changed")
        if tead["hits"] != reference_tead["hits"]:
            raise AssertionError("Full-source primary TEAD hit set or hit scores changed")
        if sorted(condition["changed_positions"]) != changed:
            raise AssertionError("Recorded changes do not match edited DNA")
        focal = self.focal_score(edited, record["source_p53"], P53)
        if not np.isclose(focal, condition["p53_focal_score"], atol=1e-9, rtol=0):
            raise AssertionError("Recorded focal p53 score differs from DNA")
        if p53["hit_count"] != condition["p53_hit_count"]:
            raise AssertionError("Recorded full-source p53 hit count differs from DNA")
        if kind == "wild_type":
            if edited != original or p53["hit_count"] != 1:
                raise AssertionError("Original condition is not a single-p53 source")
        else:
            if len(changed) != 2:
                raise AssertionError("Expected exactly two changed positions")
            left, right = changed
            footprint = record["source_p53"]
            if not footprint["start"] <= left < right < footprint["end"]:
                raise AssertionError("An edit lies outside the focal p53 footprint")
            if edited[left] != original[right] or edited[right] != original[left]:
                raise AssertionError("The edit is not an exact two-base swap")
            if abs(right - left) != condition["gap"]:
                raise AssertionError("Recorded edit-position gap is incorrect")
            if kind == "p53_negative" and p53["hit_count"] != 0:
                raise AssertionError("A negative condition still contains a p53 motif call")
            if kind == "p53_retaining_edit":
                expected = (footprint["start"], footprint["strand"])
                if [(h[0], h[1]) for h in p53["hits"]] != [expected]:
                    raise AssertionError("Retaining edit must preserve only the original focal p53 call")
        return {
            "sample_id": record["sample_id"], "fold": record["fold"],
            "source_subfamily": record["source_subfamily"], "condition_id": condition["condition_id"],
            "kind": kind, "replicate": int(condition["replicate"]),
            "changed_bases": len(changed), "changed_positions": ",".join(map(str, changed)),
            "nucleotide_composition_unchanged": True, "focal_TEAD_word_unchanged": True,
            "full_primary_TEAD_hits_unchanged": True, "p53_hit_count": p53["hit_count"],
            "p53_maximum_full_source_score": p53["maximum_score"],
            "p53_focal_score": focal, "p53_threshold": p53["threshold"],
        }


@dataclass
class MatchedSource:
    """One original source and its three paired edit designs."""

    meta: dict
    arrays: dict
    path: Path
    audit_rows: list

    @classmethod
    def read(cls, path, record, auditor):
        meta = json.loads(path.read_text())
        for key in ("sample_id", "source", "source_id", "fold", "conditions", "source_p53", "source_tead"):
            if meta[key] != record[key]:
                raise ValueError(f"Map changed manifest field {key}")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as handle:
            arrays = {key: handle[key] for key in handle.files}
        reference_tead = auditor.scan(record["source"], TEAD)
        rows = [auditor.validate_condition(record, c, reference_tead) for c in record["conditions"]]
        result = cls(meta, arrays, path, rows)
        result.validate(auditor)
        return result

    def indices(self, kind):
        indices = np.flatnonzero(self.arrays["condition_kind"] == kind)
        return indices[np.argsort(self.arrays["replicate"][indices])]

    def validate(self, auditor):
        a, conditions = self.arrays, self.meta["conditions"]
        if len(conditions) != 7 or a["q_tead"].shape != (7, 5, 13, 5):
            raise AssertionError("Expected original plus three paired edits at five distances")
        for key, field in (("condition_kind", "kind"), ("condition_id", "condition_id"), ("replicate", "replicate")):
            if list(a[key]) != [c[field] for c in conditions]:
                raise AssertionError(f"NPZ {key} does not match condition order")
        if list(self.indices("wild_type")) != [0]:
            raise AssertionError("Original condition must be unique and first")
        negative, retaining = self.indices("p53_negative"), self.indices("p53_retaining_edit")
        if len(negative) != 3 or len(retaining) != 3:
            raise AssertionError("Expected three design replicates of each edit kind")
        if not np.array_equal(a["replicate"][negative], a["replicate"][retaining]):
            raise AssertionError("Negative and retaining edits are not matched by replicate")
        if len(set(a["replicate"][negative])) != 3:
            raise AssertionError("Repeated design replicate IDs")
        # Check the actual swapped nucleotide identities, without assuming that
        # the JSON's convenient swapped_bases string has a particular order.
        for n, r in zip(negative, retaining):
            nc, rc = conditions[n], conditions[r]
            nb = sorted(self.meta["source"][i] for i in nc["changed_positions"])
            rb = sorted(self.meta["source"][i] for i in rc["changed_positions"])
            if nb != rb or nc["gap"] != rc["gap"]:
                raise AssertionError("This pilot requires matching swap identities and positional gap")
        q = a["q_tead"]
        if not np.isfinite(q).all() or np.any(q < 0) or np.any(q > 1):
            raise AssertionError("Invalid probability array")
        if not np.allclose(q.sum(axis=-1), 1, atol=1e-10, rtol=0):
            raise AssertionError("Five-way probabilities do not normalize")
        distances = a["distances"]
        if distances.shape != (5,) or np.any(distances <= 0) or np.any(np.diff(distances) <= 0):
            raise AssertionError("Invalid distance grid")
        for key in ("score", "observed_word_bpb", "end_mean", "end_max"):
            if a[key].shape != (7, 5) or not np.isfinite(a[key]).all():
                raise AssertionError(f"Invalid saved readout {key}")
        dna = q[..., :4] / q[..., :4].sum(axis=-1, keepdims=True)
        pwm = np.asarray(auditor.models[TEAD]["pwm"]).T
        if self.meta["source_tead"]["strand"] == "-":
            dna = np.take(dna[..., ::-1, :], [3, 2, 1, 0], axis=-1)
        reconstructed = np.sum(dna * pwm, axis=(-2, -1))
        if not np.allclose(reconstructed, a["score"], atol=1e-7, rtol=0):
            raise AssertionError("Saved TEAD score disagrees with probabilities and frozen PWM")
        hit = self.meta["source_tead"]
        word = self.meta["source"][hit["start"]:hit["end"]]
        observed = np.stack([q[..., i, "ACGT".index(base)] for i, base in enumerate(word)], axis=-1)
        if not np.allclose(-np.log2(observed).mean(axis=-1), a["observed_word_bpb"], atol=1e-9, rtol=0):
            raise AssertionError("Saved observed-word score disagrees with original five-way probabilities")
        if not np.allclose(q[..., 4].mean(axis=-1), a["end_mean"], atol=1e-10, rtol=0):
            raise AssertionError("Saved END mean disagrees with probabilities")
        if not np.allclose(q[..., 4].max(axis=-1), a["end_max"], atol=1e-10, rtol=0):
            raise AssertionError("Saved END maximum disagrees with probabilities")

    def curves(self, readout="score"):
        return {kind: self.arrays[readout][self.indices(kind)] for kind in KINDS}

    def paired_differences(self):
        curves = self.curves()
        return curves["p53_retaining_edit"] - curves["p53_negative"]


class NegativeControlPlotter:
    """Keep original sources, edit designs, and fold composition visible."""

    def __init__(self, results, figures):
        self.results, self.figures = Path(results), Path(figures)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.results / "control_manifest.jsonl"
        records = [json.loads(line) for line in self.manifest_path.read_text().splitlines() if line.strip()]
        self.auditor = FrozenMotifAudit(REPO / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json")
        self.sources = [MatchedSource.read(self.results / "maps" / f"{r['sample_id']}.json", r, self.auditor) for r in records]
        if len(self.sources) != 7 or Counter(s.meta["fold"] for s in self.sources) != {"train": 1, "test": 6}:
            raise AssertionError("Expected seven selected sources: one training and six test")
        self.distances = self.sources[0].arrays["distances"]
        if any(not np.array_equal(s.arrays["distances"], self.distances) for s in self.sources):
            raise AssertionError("Distance grids differ")
        self.audit_rows = [row for source in self.sources for row in source.audit_rows]
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "figure.facecolor": "white", "savefig.facecolor": "white",
                             "pdf.fonttype": 42, "ps.fonttype": 42})

    def save(self, figure, stem):
        figure.savefig(self.figures / f"{stem}.png", dpi=180, bbox_inches="tight")
        figure.savefig(self.figures / f"{stem}.pdf", bbox_inches="tight")
        plt.close(figure)

    def distance_axis(self, ax):
        ax.set_xscale("log")
        ax.set_xticks(self.distances)
        ax.set_xticklabels([f"{d:.3g}" for d in self.distances], rotation=30, ha="right", fontsize=8)
        ax.set_xlabel("Evolutionary distance d", fontsize=9)

    def source_title(self, source):
        meta = source.meta
        return f"{meta['sample_id']} · {FOLD_NAMES[meta['fold']]}\n{meta['source_subfamily']}, spacing {meta['spacing_bp']:+g} bp"

    def overview(self):
        fig, axes = plt.subplots(2, 4, figsize=(15, 8.0), sharey=True)
        for ax, source in zip(axes.flat, self.sources):
            for kind, curves in source.curves().items():
                if kind != "wild_type":
                    for curve in curves:
                        ax.plot(self.distances, curve, color=COLORS[kind], alpha=.3, linewidth=.8)
                ax.plot(self.distances, curves.mean(axis=0), color=COLORS[kind], linewidth=1.8,
                        marker="o" if kind == "wild_type" else None,
                        linestyle="--" if kind == "p53_retaining_edit" else "-")
            self.distance_axis(ax)
            ax.set_title(self.source_title(source), loc="left", fontsize=10, weight="bold")
        axes[0, 0].set_ylabel("TEAD support (local PWM score)")
        axes[1, 0].set_ylabel("TEAD support (local PWM score)")
        legend_ax = axes.flat[-1]
        legend_ax.axis("off")
        handles = [Line2D([0], [0], color=COLORS[k], linewidth=2,
                          linestyle="--" if k == "p53_retaining_edit" else "-", label=LABELS[k]) for k in KINDS]
        legend_ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=10)
        legend_ax.text(.03, .63, "Thick edited lines: mean of three designs.\nFaint lines: individual edited designs.\nThe same y scale is used in every panel.\n\nBoth edit kinds swap two DNA bases.\nTEAD letters and total A/C/G/T counts\nare unchanged.", va="top", transform=legend_ax.transAxes, fontsize=9, linespacing=1.5)
        fig.suptitle("Matched p53-motif-negative controls: all seven sources", x=.055, ha="left", y=.99, fontsize=18, weight="bold")
        fig.text(.055, .925, "Each condition supplies its own DNA to both the source encoder and decoder reference. The original p53 site is not supplied to negative rows.", fontsize=9, color="#485160")
        fig.text(.055, .025, "Negative means no p53 motif call anywhere in the observed sequence under the frozen PWM threshold; it does not establish absence of p53 binding.\nThese are local conditional TEAD scores, not motif survival probabilities. Three edit designs per source are not biological replicates.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.065, right=.985, bottom=.15, top=.83, wspace=.25, hspace=.5)
        self.save(fig, "negative_control_overview")

    def paired_contrasts(self):
        fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.5))
        panels = [("Training: 1 source", [s for s in self.sources if s.meta["fold"] == "train"]),
                  ("Test: 6 sources", [s for s in self.sources if s.meta["fold"] == "test"]),
                  ("All 7: 1 training + 6 test", self.sources)]
        palette = plt.get_cmap("tab10")
        colors = {s.meta["sample_id"]: palette(index) for index, s in enumerate(self.sources)}
        for ax, (title, sources) in zip(axes, panels):
            means = []
            for source in sources:
                diffs = source.paired_differences()
                mean = diffs.mean(axis=0)
                means.append(mean)
                color = colors[source.meta["sample_id"]]
                if len(sources) == 1:
                    for values in diffs:
                        ax.plot(self.distances, values, color=color, alpha=.3, linewidth=.8)
                ax.plot(self.distances, mean, color=color, alpha=.85, linewidth=1.1,
                        label=f"{source.meta['sample_id']} ({source.meta['fold']})")
            ax.plot(self.distances, np.mean(means, axis=0), color="#162c3c", marker="o", linewidth=2.3,
                    label="Equal-source mean" if len(sources) > 1 else "Three-design mean")
            ax.axhline(0, color="#7a858d", linewidth=.7)
            self.distance_axis(ax)
            ax.set_title(title, loc="left", weight="bold", fontsize=11)
            ax.legend(fontsize=7.5, loc="best")
        axes[0].set_ylabel("TEAD support: retaining edit − negative edit")
        fig.suptitle("Does the negative edit lower TEAD support more?", x=.065, ha="left", y=.985, fontsize=17, weight="bold")
        fig.text(.065, .91, "Positive means lower support after removing the p53 motif call. Pair by edit replicate, average three designs per source, then average sources equally.", fontsize=9, color="#485160")
        fig.text(.065, .025, "Source and decoder-reference DNA both change with the edit. Test-only and mixed-fold summaries are labeled separately.\nIndividual source curves show the spread; no confidence interval or significance test is reported for this exploratory panel.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.08, right=.985, bottom=.25, top=.79, wspace=.27)
        self.save(fig, "paired_negative_contrast")

    def motif_audit(self):
        fig, (ax, table_ax) = plt.subplots(1, 2, figsize=(14.6, 5.3), gridspec_kw={"width_ratios": [1.25, 1]})
        markers = {"wild_type": "o", "p53_negative": "x", "p53_retaining_edit": "^"}
        offsets = {"wild_type": -.18, "p53_negative": 0, "p53_retaining_edit": .18}
        for row, source in enumerate(self.sources):
            for kind in KINDS:
                values = [r["p53_maximum_full_source_score"] for r in source.audit_rows if r["kind"] == kind]
                ax.scatter(values, np.full(len(values), row + offsets[kind]), color=COLORS[kind], marker=markers[kind], s=38,
                           alpha=.9, label=LABELS[kind] if row == 0 else None)
        threshold = float(self.auditor.models[P53]["threshold"])
        ax.axvline(threshold, color="#6f7b84", linestyle=":", label=f"Frozen threshold = {threshold:.5g}")
        ax.set_yticks(np.arange(len(self.sources)))
        ax.set_yticklabels([f"{s.meta['sample_id']} ({s.meta['fold']})" for s in self.sources])
        ax.invert_yaxis()
        ax.set_xlabel("Maximum p53 PWM score anywhere in observed source")
        ax.legend(fontsize=8, loc="best")
        table_ax.axis("off")
        cells = []
        for source in self.sources:
            by = {k: [r["p53_hit_count"] for r in source.audit_rows if r["kind"] == k] for k in KINDS}
            cells.append([source.meta["sample_id"], "/".join(str(by[k][0]) for k in KINDS), "2 / 2", "Yes", "Yes"])
        table = table_ax.table(cellText=cells, colLabels=["Source", "p53 calls\nWT / neg / retain", "Changed bases\nneg / retain", "TEAD\nunchanged", "A/C/G/T\ncounts same"],
                               cellLoc="center", loc="center", colWidths=[.24, .24, .19, .16, .18])
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.75)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#d6dce1")
            if row == 0:
                cell.set_facecolor("#edf1f4")
                cell.set_text_props(weight="bold")
        fig.suptitle("Verify the negative-control DNA before interpreting scores", x=.065, ha="left", y=.985, fontsize=17, weight="bold")
        fig.text(.065, .91, "Independent whole-source, both-strand PWM rescans; all three edited designs satisfy the displayed counts and preservation checks.", fontsize=9, color="#485160")
        fig.text(.065, .025, "A motif call requires score > threshold. Negative edits have zero calls; retaining edits preserve only the original focal p53 call.\nUnchanged TEAD includes the focal DNA word and the full primary TEAD hit set. Motif negativity is a sequence definition, not a binding assay.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.14, right=.98, top=.81, bottom=.22, wspace=.22)
        self.save(fig, "negative_motif_audit")

    def end_diagnostic(self):
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9))
        for ax, fold in zip(axes, ("train", "test")):
            sources = [s for s in self.sources if s.meta["fold"] == fold]
            for kind in KINDS:
                per_source = np.array([s.curves("end_mean")[kind].mean(axis=0) for s in sources])
                for values in per_source:
                    ax.plot(self.distances, values, color=COLORS[kind], alpha=.2, linewidth=.8)
                ax.plot(self.distances, per_source.mean(axis=0), color=COLORS[kind], linewidth=1.7, label=LABELS[kind],
                        linestyle="--" if kind == "p53_retaining_edit" else "-")
            ax.set_yscale("log")
            self.distance_axis(ax)
            ax.set_title(f"{FOLD_NAMES[fold]}: {len(sources)} source{'s' if len(sources) != 1 else ''}", loc="left", weight="bold")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Mean END probability at 13 TEAD positions\n(log scale)")
        fig.suptitle("Separate END-probability diagnostic", x=.065, ha="left", y=.985, fontsize=17, weight="bold")
        fig.text(.065, .025, "Original five-way END probabilities, averaged over TEAD positions, edit designs, then sources.\nThese local probabilities do not measure whether a generated sequence reaches or retains TEAD.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.095, right=.985, top=.83, bottom=.25, wspace=.2)
        self.save(fig, "negative_end_diagnostic")

    def summarize(self):
        rows, source_summaries = [], []
        for source in self.sources:
            curves = source.curves()
            paired = source.paired_differences()
            source_summaries.append({
                "sample_id": source.meta["sample_id"], "fold": source.meta["fold"],
                "subfamily": source.meta["source_subfamily"], "spacing_bp": source.meta["spacing_bp"],
                "p53_before_tead_in_reference": source.meta["p53_before_tead_in_reference"],
                "condition_support_means": {kind: values.mean(axis=0).tolist() for kind, values in curves.items()},
                "paired_retaining_minus_negative_designs": paired.tolist(),
                "paired_retaining_minus_negative_mean": paired.mean(axis=0).tolist(),
                "paired_retaining_minus_negative_median": np.median(paired, axis=0).tolist(),
                "positive_design_count_by_distance": (paired > 0).sum(axis=0).tolist(),
                "maximum_END_probability_all_conditions": float(source.arrays["end_max"].max()),
            })
            for ci, condition in enumerate(source.meta["conditions"]):
                for di, distance in enumerate(self.distances):
                    rows.append({"sample_id": source.meta["sample_id"], "fold": source.meta["fold"],
                                 "source_subfamily": source.meta["source_subfamily"],
                                 "condition_id": condition["condition_id"], "kind": condition["kind"],
                                 "replicate": int(condition["replicate"]), "distance": float(distance),
                                 **{key: float(source.arrays[key][ci, di]) for key in ("score", "observed_word_bpb", "end_mean", "end_max")}})
        groups = {}
        for name, subset in (("train", [s for s in self.sources if s.meta["fold"] == "train"]),
                             ("test", [s for s in self.sources if s.meta["fold"] == "test"]), ("all_1_train_6_test", self.sources)):
            means = np.array([s.paired_differences().mean(axis=0) for s in subset])
            groups[name] = {"source_count": len(subset), "designs_per_source": 3,
                            "source_ids": [s.meta["sample_id"] for s in subset],
                            "paired_retaining_minus_negative_mean": means.mean(axis=0).tolist(),
                            "paired_retaining_minus_negative_median": np.median(means, axis=0).tolist(),
                            "positive_sources_by_distance": (means > 0).sum(axis=0).tolist(),
                            "condition_support_means": {kind: np.array([s.curves()[kind].mean(axis=0) for s in subset]).mean(axis=0).tolist() for kind in KINDS}}
        negative = [r for r in self.audit_rows if r["kind"] == "p53_negative"]
        summary = {"status": "completed", "protocol": PLOT_PROTOCOL, "distances": self.distances.tolist(),
                   "source_count": len(self.sources), "condition_count": len(self.audit_rows),
                   "audit": {"all_checks_passed": True, "negative_conditions": len(negative),
                             "negative_full_source_p53_calls": sum(r["p53_hit_count"] for r in negative),
                             "negative_maximum_p53_score": max(r["p53_maximum_full_source_score"] for r in negative),
                             "p53_threshold": float(self.auditor.models[P53]["threshold"]),
                             "all_retaining_only_original_p53": True, "all_TEAD_hits_unchanged": True,
                             "all_base_counts_unchanged": True, "all_paired_swap_bases_and_gaps_match": True,
                             "all_saved_probability_readouts_reconstructed": True},
                   "groups": groups, "sources": source_summaries,
                   "input_sha256": {str(p): sha256(p) for p in [self.manifest_path, self.auditor.path,
                                     *[p for s in self.sources for p in (s.path, s.path.with_suffix('.npz'))]]},
                   "script_sha256": sha256(__file__), "numpy": np.__version__, "matplotlib": matplotlib.__version__}
        write_tsv(self.results / "plot_condition_curves.tsv", rows)
        write_tsv(self.results / "plot_motif_audit.tsv", self.audit_rows)
        write_json(self.results / "plot_summary.json", summary)
        print(json.dumps({"status": summary["status"], "audit": summary["audit"], "groups": groups}, indent=2, allow_nan=False))

    def run(self):
        self.overview()
        self.paired_contrasts()
        self.motif_audit()
        self.end_diagnostic()
        self.summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=EXPERIMENT / "results")
    parser.add_argument("--figures", type=Path, default=EXPERIMENT / "figures")
    parser.add_argument("--write-protocol-only", action="store_true")
    args = parser.parse_args()
    if args.write_protocol_only:
        args.results.mkdir(parents=True, exist_ok=True)
        write_json(args.results / "plot_protocol.json", PLOT_PROTOCOL)
    else:
        NegativeControlPlotter(args.results, args.figures).run()

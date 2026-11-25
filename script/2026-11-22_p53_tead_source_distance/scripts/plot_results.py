#!/usr/bin/env python3
"""Plot the exploratory source-only p53/TEAD distance readout.

Every score is evaluated along the original unmodified source's decoder prefix.
The figures describe local probability-weighted motif support, never a generated
motif's survival probability. Training, validation and test sources remain
separate in all summary curves. Missing mirror controls remain missing.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_source_distance_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
FOLDS = ("train", "validation", "test")
FOLD_NAMES = {"train": "Training", "validation": "Validation", "test": "Test"}
FOLD_COLORS = {"train": "#347fa0", "validation": "#8662a5", "test": "#bc7b36"}
TEAD_MODEL = "TEAD1.H14CORE.0.PSM.A"
PLOT_PROTOCOL = {
    "fold_aggregation": "Equal source weight within each fold; no pooled curve across folds",
    "source_effect_sign": "Reference local TEAD support minus mutant-source local TEAD support",
    "primary_p53_effect": "Average over source-p53 single substitutions with negative change in frozen p53 PWM score",
    "secondary_p53_effect": "Average over source-p53 single substitutions with nonnegative p53 PWM score change",
    "mirror_control": "Average single substitutions in the selected 21-bp mirror window, if available",
    "paired_control_comparison": "Restrict p53 and mirror curves to the same control-eligible sources within each fold",
    "decoder_reference": "Original unmodified source prefixes under every source substitution and distance",
    "distance_axis": "Recorded five positive distances on a logarithmic axis; not calendar time",
    "heatmap": "Per-source reference score minus that source's reference score at the lowest positive distance",
    "heatmap_normalization": "No row scaling or z scoring; one symmetric raw-score color scale",
    "examples": "First manifest source in each fold, selected without model results",
    "base_probability_display": "A/C/G/T conditional on next token being DNA; TEAD motif orientation for display only",
    "END_display": "Separate original five-way END probabilities at observed TEAD positions; not motif survival",
    "uncertainty": "Individual source curves shown; no confidence intervals or significance tests",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_ready(value):
    """Represent missing comparison groups as JSON null, never numeric zero."""
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_ready(value), indent=2, allow_nan=False) + "\n")


def write_tsv(path, rows):
    if not rows:
        return
    with Path(path).open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean_or_missing(values, axis=0):
    values = np.asarray(values)
    if values.size == 0:
        return np.full(values.shape[1:], np.nan)
    valid = np.isfinite(values)
    count = valid.sum(axis=axis)
    return np.divide(np.where(valid, values, 0).sum(axis=axis), count,
                     out=np.full(np.shape(count), np.nan, dtype=float), where=count > 0)


@dataclass
class SourceReadout:
    """One source's distance and mutation readouts, retaining fold identity."""

    meta: dict
    arrays: dict
    path: Path

    @classmethod
    def read(cls, path, manifest_record, pwm):
        meta = json.loads(path.read_text())
        for key in ("sample_id", "source_id", "source", "fold"):
            if meta[key] != manifest_record[key]:
                raise ValueError(f"Map changed manifest field {key}: {path}")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as handle:
            arrays = {key: handle[key] for key in handle.files}
        result = cls(meta, arrays, path)
        result.validate(pwm)
        return result

    def validate(self, pwm):
        a = self.arrays
        distances = a["distances"]
        q = a["q_tead"]
        if distances.ndim != 1 or len(distances) != 5 or np.any(distances <= 0) or np.any(np.diff(distances) <= 0):
            raise ValueError("Expected the five ordered positive distances")
        expected = (len(a["variant_group"]), len(distances), 13, 5)
        if q.shape != expected or not np.isfinite(q).all() or np.any(q < 0) or np.any(q > 1):
            raise ValueError(f"Invalid five-way TEAD probabilities: {self.path}")
        if not np.allclose(q.sum(axis=-1), 1, atol=1e-10):
            raise ValueError("Five-way probabilities do not normalize")
        if a["variant_group"][0] != 0 or np.sum(a["variant_group"] == 0) != 1:
            raise ValueError("Reference variant must be unique and first")
        if np.sum(a["variant_group"] == 1) != 63:
            raise ValueError("Expected three substitutions at all21 source-p53 positions")
        for key in ("score", "observed_word_bpb", "end_mean", "end_max"):
            if a[key].shape != expected[:2] or not np.isfinite(a[key]).all():
                raise ValueError(f"Malformed {key}")
        if self.meta["fold"] not in FOLDS:
            raise ValueError("Unknown source fold")
        # Independently reconstruct the probability-weighted score. The neural
        # probabilities stay in original TE orientation; only this readout is
        # reverse-complemented when the TEAD PWM occurs on the reverse strand.
        oriented = self.oriented_dna_probabilities()
        reconstructed = np.sum(oriented * pwm.T[None, None], axis=(-2, -1))
        if not np.allclose(reconstructed, a["score"], atol=1e-7, rtol=0):
            raise AssertionError("Saved score differs from oriented conditional-DNA PWM readout")
        if not np.allclose(q[..., 4].mean(axis=-1), a["end_mean"], atol=1e-10):
            raise AssertionError("END mean differs from probabilities")
        if not np.allclose(q[..., 4].max(axis=-1), a["end_max"], atol=1e-10):
            raise AssertionError("END maximum differs from probabilities")

    def oriented_dna_probabilities(self):
        dna = self.arrays["q_tead"][..., :4]
        mass = dna.sum(axis=-1, keepdims=True)
        if np.any(mass <= 0):
            raise ValueError("Cannot condition on DNA with zero DNA probability")
        probabilities = dna / mass
        if self.meta["source_tead"]["strand"] == "-":
            probabilities = np.take(probabilities[..., ::-1, :], [3, 2, 1, 0], axis=-1)
        return probabilities

    def motif_word(self):
        hit = self.meta["source_tead"]
        word = self.meta["source"][hit["start"]:hit["end"]]
        if hit["strand"] == "-":
            word = word.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        return word

    def curves(self):
        a = self.arrays
        delta = a["score"][0][None] - a["score"]
        masks = {
            "p53_lowering": (a["variant_group"] == 1) & (a["p53_pwm_delta"] < 0),
            "p53_preserving": (a["variant_group"] == 1) & (a["p53_pwm_delta"] >= 0),
            "control": a["variant_group"] == 2,
        }
        result = {"reference": a["score"][0], "observed_word_bpb": a["observed_word_bpb"][0],
                  "end_mean": a["end_mean"][0], "end_max": a["end_max"][0]}
        result.update({key: mean_or_missing(delta[mask]) for key, mask in masks.items()})
        return result, {key: int(mask.sum()) for key, mask in masks.items()}


class SourceDistancePlotter:
    """Create fold-labeled pilot figures and an auditable score summary."""

    def __init__(self, results, figures):
        self.results, self.figures = Path(results), Path(figures)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.results / "source_manifest.jsonl"
        self.manifest = [json.loads(line) for line in self.manifest_path.read_text().splitlines() if line.strip()]
        models_path = REPO / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json"
        self.models_path = models_path
        model = json.loads(models_path.read_text())[TEAD_MODEL]
        self.pwm = np.asarray(model["pwm"], dtype=float)
        if self.pwm.shape != (4, 13):
            raise ValueError("Expected the fixed13-base TEAD1 PWM")
        self.sources = []
        for record in self.manifest:
            path = self.results / "maps" / f"{record['sample_id']}.json"
            if not path.is_file() or not path.with_suffix(".npz").is_file():
                raise ValueError(f"Inference is incomplete: {record['sample_id']}")
            self.sources.append(SourceReadout.read(path, record, self.pwm))
        if len(self.sources) != 24 or any(sum(s.meta["fold"] == f for s in self.sources) != 8 for f in FOLDS):
            raise ValueError("Expected24 sources,8 in each fold")
        self.distances = self.sources[0].arrays["distances"]
        if any(not np.array_equal(s.arrays["distances"], self.distances) for s in self.sources):
            raise ValueError("Distance grid differs among sources")
        self.curves = {s.meta["sample_id"]: s.curves()[0] for s in self.sources}
        self.counts = {s.meta["sample_id"]: s.curves()[1] for s in self.sources}
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "figure.facecolor": "white", "savefig.facecolor": "white",
                             "pdf.fonttype": 42, "ps.fonttype": 42})

    def subset(self, fold):
        return [source for source in self.sources if source.meta["fold"] == fold]

    def values(self, fold, key):
        return np.array([self.curves[s.meta["sample_id"]][key] for s in self.subset(fold)])

    def save(self, fig, stem):
        fig.savefig(self.figures / f"{stem}.png", dpi=180, bbox_inches="tight")
        fig.savefig(self.figures / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)

    def distance_axis(self, ax):
        ax.set_xscale("log")
        ax.set_xticks(self.distances)
        ax.set_xticklabels([f"{value:.3g}" for value in self.distances], rotation=25, ha="right")
        ax.set_xlabel("Evolutionary distance d")

    def overview(self):
        fig, axes = plt.subplots(2, 3, figsize=(15.3, 8.3), sharex="col")
        for col, fold in enumerate(FOLDS):
            color = FOLD_COLORS[fold]
            reference = self.values(fold, "reference")
            for values in reference:
                axes[0, col].plot(self.distances, values, color=color, alpha=.28, linewidth=.9)
            axes[0, col].plot(self.distances, reference.mean(axis=0), color=color, marker="o", linewidth=2.0)
            families = sorted({s.meta["source_subfamily"] for s in self.subset(fold)})
            family_labels = ", ".join(family.removeprefix("LTR10") for family in families)
            axes[0, col].set_title(f"{FOLD_NAMES[fold]} (8 sources)\nLTR10 subfamilies: {family_labels}",
                                   loc="left", weight="bold", fontsize=10)
            for key, effect_color, label, style in (
                ("p53_lowering", "#753da0", "p53-score-lowering substitutions", "-"),
                ("control", "#b78135", "Mirror-window substitutions", "-"),
                ("p53_preserving", "#65818f", "p53-score-preserving/increasing", ":")):
                values = self.values(fold, key)
                n = int(np.isfinite(values).any(axis=1).sum())
                if n == 0:
                    continue
                if key == "p53_lowering":
                    for curve in values:
                        axes[1, col].plot(self.distances, curve, color=effect_color, alpha=.17, linewidth=.8)
                axes[1, col].plot(self.distances, mean_or_missing(values), color=effect_color,
                                  linestyle=style, marker="o" if style == "-" else None,
                                  linewidth=1.7, label=f"{label} (n={n})")
            axes[1, col].axhline(0, color="#7f8995", linewidth=.65)
            axes[1, col].legend(fontsize=7.6, loc="best")
            self.distance_axis(axes[1, col])
        axes[0, 0].set_ylabel("TEAD support\n(local PWM score)")
        axes[1, 0].set_ylabel("Original-source minus mutant-source\nTEAD support")
        fig.suptitle("Source-only distance pilot: local TEAD support", x=.065, ha="left", y=.99, fontsize=18, weight="bold")
        fig.text(.065, .922, "Faint lines: individual sources. Bold lines: equal-source means within each fold. Same distance grid and motif definition for every source.", fontsize=9, color="#485160")
        fig.text(.065, .025, "All predictions use the original unmodified source prefix. Positive effects mean source substitutions lower local TEAD support.\nMirror curves use subsets; see the paired-control figure for comparisons using the same sources.\nThese conditional readouts are not sequence generation, motif survival probabilities, or evidence of evolutionary selection.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.075, right=.98, top=.825, bottom=.18, hspace=.3, wspace=.19)
        self.save(fig, "source_distance_overview")

    def change_heatmap(self):
        ordered = [s for fold in FOLDS for s in self.subset(fold)]
        values = np.array([self.curves[s.meta["sample_id"]]["reference"] for s in ordered])
        delta = values - values[:, :1]
        vmax = max(float(np.max(np.abs(delta))), 1e-6)
        fig, ax = plt.subplots(figsize=(11.4, 11.0))
        image = ax.imshow(delta, aspect="auto", interpolation="none", cmap="RdBu_r",
                          norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
        labels = []
        for source in ordered:
            meta = source.meta
            order = "p53 before TEAD" if meta["p53_before_tead_in_reference"] else "p53 after TEAD"
            labels.append(f"{meta['sample_id']}  |  {meta['source_subfamily']}  |  {meta['spacing_bp']:+g} bp  |  {order}")
        ax.set_yticks(np.arange(len(ordered))); ax.set_yticklabels(labels, fontsize=8.4)
        ax.set_xticks(np.arange(len(self.distances))); ax.set_xticklabels([f"{d:.5g}" for d in self.distances])
        ax.set_xlabel("Evolutionary distance d (discrete evaluated settings)")
        for boundary in (7.5, 15.5):
            ax.axhline(boundary, color="black", linewidth=1.2)
        for index, fold in enumerate(FOLDS):
            ax.text(4.65, index * 8 + 3.5, FOLD_NAMES[fold], rotation=-90, ha="center", va="center",
                    color=FOLD_COLORS[fold], weight="bold", fontsize=11)
        colorbar = fig.colorbar(image, ax=ax, fraction=.045, pad=.11)
        colorbar.set_label("Change in local TEAD support\nrelative to lowest positive distance")
        fig.suptitle("How each source changes with distance", x=.035, ha="left", y=.985, fontsize=18, weight="bold")
        fig.text(.035, .94, "No row normalization. Red = higher support; blue = lower support than the same source at the lowest evaluated distance.", fontsize=9, color="#485160")
        fig.text(.035, .025, "Spacing is signed relative to p53 orientation. Before/after uses the unchanged decoder reference order.\nThe zero column is the lowest positive distance, not zero evolutionary distance. Fold labels identify model exposure.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.48, right=.89, top=.90, bottom=.10)
        self.save(fig, "source_distance_heatmap")

    def probability_examples(self):
        examples = [self.subset(fold)[0] for fold in FOLDS]
        fig, axes = plt.subplots(3, len(self.distances), figsize=(17, 7.1))
        for row, source in enumerate(examples):
            q = source.oriented_dna_probabilities()[0]
            for col, distance in enumerate(self.distances):
                ax = axes[row, col]
                rendered = ax.imshow(q[col].T, aspect="auto", interpolation="none", cmap="viridis", vmin=0, vmax=1)
                ax.set_yticks(range(4)); ax.set_yticklabels(list("ACGT"))
                ax.set_xticks(range(13)); ax.set_xticklabels(list(source.motif_word()), fontsize=8)
                if row == 0:
                    ax.set_title(f"d = {distance:.4g}", fontsize=11)
                if col == 0:
                    meta = source.meta
                    ax.set_ylabel(f"{FOLD_NAMES[meta['fold']]}: {meta['sample_id']}\n{meta['source_subfamily']}, spacing {meta['spacing_bp']:+g} bp", fontsize=9)
                if row == 2:
                    ax.set_xlabel("Original TEAD letters")
        color_ax = fig.add_axes([.94, .18, .012, .61])
        fig.colorbar(rendered, cax=color_ax).set_label("DNA-base probability given next token is DNA")
        fig.suptitle("TEAD-position probabilities for one source per fold", x=.08, ha="left", y=.985, fontsize=18, weight="bold")
        fig.text(.08, .92, "First manifest source in each fold; chosen before seeing results. Positions and letters are displayed in TEAD-motif orientation.", fontsize=10, color="#485160")
        fig.text(.08, .025, "Original source/reference held fixed; only distance varies. These are local conditional probabilities, not generated DNA.\nEND is excluded by renormalizing A/C/G/T here and is reported separately in the END diagnostic.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.13, right=.915, top=.83, bottom=.16, hspace=.45, wspace=.25)
        self.save(fig, "tead_base_probabilities")
        return [s.meta["sample_id"] for s in examples]

    def end_diagnostics(self):
        fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9))
        for ax, fold in zip(axes, FOLDS):
            means = self.values(fold, "end_mean")
            maxima = self.values(fold, "end_max")
            for values in means:
                ax.plot(self.distances, values, color=FOLD_COLORS[fold], alpha=.28, linewidth=.9)
            ax.plot(self.distances, means.mean(axis=0), marker="o", color=FOLD_COLORS[fold], linewidth=1.8,
                    label="Mean across 13 TEAD positions")
            ax.plot(self.distances, maxima.mean(axis=0), linestyle="--", color="#626b76", linewidth=1.4,
                    label="Within-source maximum, averaged")
            ax.set_yscale("log", nonpositive="mask")
            self.distance_axis(ax)
            ax.set_title(f"{FOLD_NAMES[fold]} (8 sources)", loc="left", weight="bold")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("END probability at TEAD positions\n(log scale)")
        fig.suptitle("END diagnostic for the unchanged-source reference", x=.065, ha="left", y=.985, fontsize=17, weight="bold")
        fig.text(.065, .025, "These are original five-way END probabilities at fixed observed positions. They do not measure whole-motif survival\nor the probability that a generated sequence reaches TEAD. Individual-source means are shown faintly.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.075, right=.98, top=.83, bottom=.25, wspace=.2)
        self.save(fig, "end_diagnostics")

    def word_bpb(self):
        fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9))
        for ax, fold in zip(axes, FOLDS):
            values = self.values(fold, "observed_word_bpb")
            for curve in values:
                ax.plot(self.distances, curve, color=FOLD_COLORS[fold], alpha=.28, linewidth=.9)
            ax.plot(self.distances, values.mean(axis=0), color=FOLD_COLORS[fold], marker="o", linewidth=1.8)
            self.distance_axis(ax)
            ax.set_title(f"{FOLD_NAMES[fold]} (8 sources)", loc="left", weight="bold")
        axes[0].set_ylabel("Original observed TEAD word\nnegative log probability (bits/base)")
        fig.suptitle("Secondary readout: support for the original TEAD letters", x=.065, ha="left", y=.985, fontsize=17, weight="bold")
        fig.text(.065, .025, "Lower values mean the model better predicts the original 13 TEAD letters, given their fixed preceding reference bases.\nThis readout uses the original five-way probabilities; END competes with the observed base at each position.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.075, right=.98, top=.83, bottom=.25, wspace=.2)
        self.save(fig, "observed_word_bpb")

    def paired_controls(self):
        fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.2))
        for ax, fold in zip(axes, FOLDS):
            lowering = self.values(fold, "p53_lowering")
            controls = self.values(fold, "control")
            eligible = np.isfinite(lowering).all(axis=1) & np.isfinite(controls).all(axis=1)
            n = int(eligible.sum())
            if n:
                for row in lowering[eligible] - controls[eligible]:
                    ax.plot(self.distances, row, color="#707d85", alpha=.23, linewidth=.8)
                ax.plot(self.distances, lowering[eligible].mean(axis=0), color="#753da0", marker="o", linewidth=1.6,
                        label="p53-score-lowering substitutions")
                ax.plot(self.distances, controls[eligible].mean(axis=0), color="#b78135", marker="o", linewidth=1.6,
                        label="Mirror-window substitutions")
                ax.plot(self.distances, (lowering[eligible] - controls[eligible]).mean(axis=0), color="#286c75", marker="s", linewidth=1.6,
                        label="Paired difference: p53 minus mirror")
            else:
                ax.text(.5, .5, "No eligible mirror controls", ha="center", va="center", transform=ax.transAxes)
            ax.axhline(0, color="#737f88", linewidth=.7)
            self.distance_axis(ax)
            ax.set_title(f"{FOLD_NAMES[fold]}: same {n} sources", loc="left", weight="bold")
            if n:
                ax.legend(fontsize=7.6)
        axes[0].set_ylabel("Original minus substituted-source\nTEAD support (local PWM score)")
        fig.suptitle("Paired mirror-window comparison", x=.065, ha="left", y=.985, fontsize=17, weight="bold")
        fig.text(.065, .025, "Both perturbation means use exactly the same control-eligible sources. Faint curves show individual paired differences.\nMirror windows match position relative to TEAD, not necessarily DNA composition; these remain descriptive conditional effects.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.075, right=.98, top=.83, bottom=.25, wspace=.2)
        self.save(fig, "paired_mirror_controls")

    def summary(self, examples):
        rows = []
        fold_summaries = {}
        for fold in FOLDS:
            sources = self.subset(fold)
            reference = self.values(fold, "reference")
            control_sources = sum(self.counts[s.meta["sample_id"]]["control"] > 0 for s in sources)
            lowering = self.values(fold, "p53_lowering")
            controls = self.values(fold, "control")
            paired = np.isfinite(lowering).all(axis=1) & np.isfinite(controls).all(axis=1)
            lowering_counts = [self.counts[s.meta["sample_id"]]["p53_lowering"] for s in sources]
            paired_differences = (lowering - controls)[paired]
            fold_summaries[fold] = {
                "source_count": len(sources), "subfamilies": sorted({s.meta["source_subfamily"] for s in sources}),
                "control_sources": control_sources,
                "p53_before_tead_sources": sum(bool(s.meta["p53_before_tead_in_reference"]) for s in sources),
                "training_exact_match_sources": sum(bool(s.meta.get("training_exact_match", False)) for s in sources),
                "training_rc_match_sources": sum(bool(s.meta.get("training_rc_match", False)) for s in sources),
                "reference_support_mean_by_distance": reference.mean(axis=0).tolist(),
                "mean_change_highest_minus_lowest_distance": float((reference[:, -1] - reference[:, 0]).mean()),
                "sources_with_lower_support_at_highest_distance": int(np.sum(reference[:, -1] < reference[:, 0])),
                "sources_with_monotonically_nonincreasing_reference_support": int(np.sum(np.all(np.diff(reference, axis=1) <= 0, axis=1))),
                "p53_lowering_effect_mean_by_distance": mean_or_missing(self.values(fold, "p53_lowering")).tolist(),
                "p53_lowering_effect_median_by_distance": np.median(lowering, axis=0).tolist(),
                "p53_lowering_effect_positive_sources_by_distance": (lowering > 0).sum(axis=0).tolist(),
                "p53_lowering_substitutions_total": sum(lowering_counts),
                "p53_lowering_substitutions_per_source_range": [min(lowering_counts), max(lowering_counts)],
                "p53_preserving_effect_mean_by_distance": mean_or_missing(self.values(fold, "p53_preserving")).tolist(),
                "control_effect_mean_by_distance": (mean_or_missing(self.values(fold, "control")).tolist() if control_sources else None),
                "paired_control_source_count": int(paired.sum()),
                "p53_lowering_control_eligible_mean_by_distance": mean_or_missing(lowering[paired]).tolist(),
                "p53_lowering_minus_control_paired_mean_by_distance": mean_or_missing(paired_differences).tolist(),
                "p53_lowering_minus_control_paired_median_by_distance": (np.median(paired_differences, axis=0).tolist() if paired.any() else None),
                "p53_lowering_minus_control_paired_positive_sources_by_distance": (paired_differences > 0).sum(axis=0).tolist(),
                "original_END_mean_by_distance": self.values(fold, "end_mean").mean(axis=0).tolist(),
                "original_END_maximum_over_sources_and_positions": float(self.values(fold, "end_max").max()),
            }
            for source in sources:
                sample_id = source.meta["sample_id"]
                for index, distance in enumerate(self.distances):
                    row = {"sample_id": sample_id, "fold": fold, "source_id": source.meta["source_id"],
                           "source_subfamily": source.meta["source_subfamily"], "distance": float(distance),
                           "spacing_bp": source.meta["spacing_bp"], "relative_strand": source.meta["relative_strand"],
                           "p53_before_tead_in_reference": source.meta["p53_before_tead_in_reference"],
                           **{f"{key}_substitutions": value for key, value in self.counts[sample_id].items()}}
                    row.update({key: (float(value[index]) if np.isfinite(value[index]) else "")
                                for key, value in self.curves[sample_id].items()})
                    rows.append(row)
        write_tsv(self.results / "plot_source_curves.tsv", rows)
        result = {"status": "completed", "protocol": PLOT_PROTOCOL, "sources": len(self.sources),
                  "distances": self.distances.tolist(), "examples": examples, "folds": fold_summaries,
                  "independent_score_reconstruction": "passed for all reference/mutation/distance combinations",
                  "source_hashes": {str(path): sha256(path) for path in
                                    [self.manifest_path, self.models_path, *[p for s in self.sources
                                     for p in (s.path, s.path.with_suffix('.npz'))]]},
                  "script_sha256": sha256(__file__), "numpy": np.__version__, "matplotlib": matplotlib.__version__}
        write_json(self.results / "plot_summary.json", result)
        print(json.dumps(json_ready({k: v for k, v in result.items() if k not in ("source_hashes", "protocol")}), indent=2, allow_nan=False))

    def run(self):
        self.overview()
        self.change_heatmap()
        examples = self.probability_examples()
        self.end_diagnostics()
        self.word_bpb()
        self.paired_controls()
        self.summary(examples)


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
        SourceDistancePlotter(args.results, args.figures).run()

#!/usr/bin/env python3
"""Compare local DNA-letter support for p53-relative spacing features.

All comparisons pair the focal and comparator feature within the same observed
source. Source means are formed within the frozen related-sequence groups, then
groups receive equal weight. The bootstrap resamples these groups, preserving
the paired contrast. It is descriptive uncertainty for this selected panel,
not evidence that individual bases, copies, or spacing states are independent.

The primary readout is in bits per observed DNA base and is comparable across
motif widths. Raw PWM scores are shown only for comparisons using the SAME PWM.
No generation, motif survival, spacing retention, or selection is estimated.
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

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_spacing_comparison_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
FOCAL = "focal_80_85"
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 17
COMPARISONS = (
    {"id": "native_63", "cohort": "native_63", "control": "tead_63",
     "title": "TEAD at +63 bp", "status": "primary", "color": "#b57b29"},
    {"id": "znf516", "cohort": "validation_triples", "control": "znf516_198_204",
     "title": "ZNF516 at +198–204 bp", "status": "primary", "color": "#338978"},
    {"id": "overlapping_tead", "cohort": "validation_triples", "control": "tead_89_93",
     "title": "Overlapping TEAD at +89–93 bp", "status": "overlap_diagnostic", "color": "#a05284"},
)
PLOT_PROTOCOL = {
    "primary_base_readout": "B(d) = minus mean log2 five-way probability of each original DNA letter at the fixed feature positions",
    "distance_change": "Delta B(d) = B(d) minus B(lowest evaluated positive distance)",
    "paired_advantage": "Delta B_comparator minus Delta B_focal; positive means focal original letters lose less model support",
    "conditioning": "Unchanged natural source serves as both source and decoder reference; only evolutionary distance changes",
    "pairing": "Focal and comparator are measured in the same source, with the same distance and unchanged reference",
    "group_weighting": "Average sources within source_group, then average the source groups equally",
    "bootstrap": {"unit": "source_group", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                  "interval": "pointwise 2.5 and 97.5 percentiles; descriptive for selected panel; omitted for one group"},
    "overlap_diagnostic": "The nearby TEAD feature shares bases with the focal feature and is not an independent control",
    "cross_motif_readout": "Use per-base letter-support changes; never compare raw PWM scores from different motif models",
    "secondary_same_PWM_readout": "Local probability-weighted PWM score loss relative to the lowest evaluated positive distance",
    "interpretation": "Relative conditional DNA-letter support; no direct gap retention, motif survival, binding, or selection inference",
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


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


@dataclass
class SourceFeatures:
    """Original-source probabilities and independently reconstructed features."""

    meta: dict
    arrays: dict
    path: Path
    features: dict

    @classmethod
    def read(cls, path, record, models):
        metadata = json.loads(path.read_text())
        for key in ("sample_id", "source", "source_group", "fold", "cohorts", "features"):
            if metadata[key] != record[key]:
                raise AssertionError(f"Map changed manifest field {key}")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as handle:
            arrays = {key: handle[key] for key in handle.files}
        result = cls(metadata, arrays, path, {})
        result.reconstruct(models)
        return result

    def reconstruct(self, models):
        """Recompute both original-letter likelihood and oriented motif score."""
        source = self.meta["source"]
        distances, q = self.arrays["distances"], self.arrays["q_reference"]
        if distances.shape != (5,) or np.any(distances <= 0) or np.any(np.diff(distances) <= 0):
            raise AssertionError("Expected five ordered positive distances")
        if q.shape != (len(distances), len(source), 5):
            raise AssertionError("Expected full-source five-way probabilities at each distance")
        if set(source) - set("ACGT") or not np.isfinite(q).all() or np.any(q < 0) or np.any(q > 1):
            raise AssertionError("Invalid DNA or probability array")
        if not np.allclose(q.sum(axis=-1), 1, atol=1e-10, rtol=0):
            raise AssertionError("Five-way probabilities do not normalize")
        for feature in self.meta["features"]:
            name = feature["name"]
            if name in self.features:
                raise AssertionError("A feature name occurs twice in one source")
            start, end = int(feature["start"]), int(feature["end"])
            pwm = np.asarray(models[feature["model"]]["pwm"], dtype=float).T
            if not 0 <= start < end <= len(source) or pwm.shape != (end - start, 4):
                raise AssertionError("Feature coordinates and PWM width disagree")
            word = source[start:end]
            values = q[:, start:end]
            observed = values[:, np.arange(end - start), ["ACGT".index(base) for base in word]]
            if np.any(observed <= 0):
                raise AssertionError("An observed-letter probability is zero")
            bpb = -np.log2(observed).mean(axis=-1)
            dna = values[..., :4] / values[..., :4].sum(axis=-1, keepdims=True)
            if feature["strand"] == "-":
                dna = np.take(dna[:, ::-1], [3, 2, 1, 0], axis=-1)
                motif_word = reverse_complement(word)
            elif feature["strand"] == "+":
                motif_word = word
            else:
                raise AssertionError("Unknown motif strand")
            score = np.sum(dna * pwm[None], axis=(-2, -1))
            raw_score = sum(float(pwm[i, "ACGT".index(base)]) for i, base in enumerate(motif_word))
            if not np.isclose(raw_score, feature["score"], atol=1e-9, rtol=0):
                raise AssertionError("Recorded native motif score differs from original DNA")
            self.features[name] = {"meta": feature, "width": end - start, "word_bpb": bpb,
                                   "delta_bpb": bpb - bpb[0], "score": score,
                                   "score_loss": score[0] - score, "endmean": values[..., 4].mean(axis=-1),
                                   "raw_word_score": raw_score}


class PairedGroupComparison:
    """Pair features first, then apply group weighting and paired bootstrap."""

    def __init__(self, definition, all_sources):
        self.definition = definition
        self.sources = [s for s in all_sources if definition["cohort"] in s.meta["cohorts"]]
        if not self.sources or any(FOCAL not in s.features or definition["control"] not in s.features for s in self.sources):
            raise AssertionError("A cohort is empty or lacks a required paired feature")
        self.groups = sorted({str(s.meta["source_group"]) for s in self.sources})
        self.group_sources = {group: [s for s in self.sources if str(s.meta["source_group"]) == group] for group in self.groups}
        self.boot_indices = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(self.groups), size=(BOOTSTRAP_DRAWS, len(self.groups)))

    def source_values(self, key, role):
        feature = FOCAL if role == "focal" else self.definition["control"]
        return np.asarray([s.features[feature][key] for s in self.sources])

    def grouped(self, key, role):
        feature = FOCAL if role == "focal" else self.definition["control"]
        return np.asarray([np.mean([s.features[feature][key] for s in self.group_sources[group]], axis=0) for group in self.groups])

    def interval(self, group_values):
        if len(self.groups) < 2:
            return None
        draws = group_values[self.boot_indices].mean(axis=1)
        return np.quantile(draws, [.025, .975], axis=0)

    def overview(self):
        """A concise definition of the sources and comparison's limitations."""
        focal = [s.features[FOCAL] for s in self.sources]
        control = [s.features[self.definition["control"]] for s in self.sources]
        overlaps = [max(0, min(f["meta"]["end"], c["meta"]["end"]) - max(f["meta"]["start"], c["meta"]["start"])) for f, c in zip(focal, control)]
        return {
            "comparison": self.definition["id"], "status": self.definition["status"],
            "cohort": self.definition["cohort"], "source_count": len(self.sources), "group_count": len(self.groups),
            "fold_counts": dict(Counter(s.meta["fold"] for s in self.sources)),
            "subfamily_counts": dict(Counter(s.meta["source_subfamily"] for s in self.sources)),
            "source_ids": [s.meta["sample_id"] for s in self.sources], "group_ids": self.groups,
            "group_sizes": {g: len(s) for g, s in self.group_sources.items()},
            "focal_models": sorted({f["meta"]["model"] for f in focal}),
            "control_models": sorted({f["meta"]["model"] for f in control}),
            "focal_widths": sorted({f["width"] for f in focal}), "control_widths": sorted({f["width"] for f in control}),
            "focal_spacing_range": [min(f["meta"]["spacing_bp"] for f in focal), max(f["meta"]["spacing_bp"] for f in focal)],
            "control_spacing_range": [min(f["meta"]["spacing_bp"] for f in control), max(f["meta"]["spacing_bp"] for f in control)],
            "shared_base_count_range": [min(overlaps), max(overlaps)],
            "sources_with_shared_bases": sum(value > 0 for value in overlaps),
            "training_exact_match_sources": sum(bool(s.meta.get("training_exact_match", False)) for s in self.sources),
            "training_rc_match_sources": sum(bool(s.meta.get("training_rc_match", False)) for s in self.sources),
            "independent_replication_warning": "Only one frozen related-sequence group; no group confidence interval" if len(self.groups) == 1 else None,
        }

    def statistics(self, key="delta_bpb"):
        focal, control = self.grouped(key, "focal"), self.grouped(key, "control")
        advantage = control - focal
        interval = self.interval(advantage)
        source_advantage = self.source_values(key, "control") - self.source_values(key, "focal")
        fold_summaries = {}
        for fold in sorted({s.meta["fold"] for s in self.sources}):
            selected = [s for s in self.sources if s.meta["fold"] == fold]
            groups = sorted({str(s.meta["source_group"]) for s in selected})
            vals = np.array([np.mean([s.features[self.definition["control"]][key] - s.features[FOCAL][key]
                                     for s in selected if str(s.meta["source_group"]) == g], axis=0) for g in groups])
            fold_summaries[fold] = {"source_count": len(selected), "group_count": len(groups), "group_equal_advantage_mean": vals.mean(axis=0).tolist()}
        return {"focal_group_equal_mean": focal.mean(axis=0).tolist(),
                "control_group_equal_mean": control.mean(axis=0).tolist(),
                "advantage_group_equal_mean": advantage.mean(axis=0).tolist(),
                "advantage_group_median": np.median(advantage, axis=0).tolist(),
                "advantage_group_values": advantage.tolist(),
                "advantage_source_values": source_advantage.tolist(),
                "positive_group_counts_by_distance": (advantage > 0).sum(axis=0).tolist(),
                "positive_source_counts_by_distance": (source_advantage > 0).sum(axis=0).tolist(),
                "advantage_pointwise_group_bootstrap_95_interval": interval.tolist() if interval is not None else None,
                "fold_stratified": fold_summaries}


class ComparativeSpacingPlotter:
    """Render scientific figures, audit tables, and reproducible summaries."""

    def __init__(self, results, figures):
        self.results, self.figures = Path(results), Path(figures)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.results / "source_manifest.jsonl"
        records = [json.loads(line) for line in self.manifest_path.read_text().splitlines() if line.strip()]
        if len({r["sample_id"] for r in records}) != len(records):
            raise AssertionError("Duplicate sample IDs in manifest")
        self.models_path = REPO / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json"
        models = json.loads(self.models_path.read_text())
        self.sources = [SourceFeatures.read(self.results / "maps" / f"{r['sample_id']}.json", r, models) for r in records]
        self.distances = self.sources[0].arrays["distances"]
        if any(not np.array_equal(s.arrays["distances"], self.distances) for s in self.sources):
            raise AssertionError("Distance grids differ among maps")
        self.comparisons = [PairedGroupComparison(definition, self.sources) for definition in COMPARISONS]
        self.check_saved_feature_table()
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "figure.facecolor": "white", "savefig.facecolor": "white",
                             "pdf.fonttype": 42, "ps.fonttype": 42})

    def check_saved_feature_table(self):
        """Cross-check the engine's feature table against full-source arrays."""
        path = self.results / "feature_curves.tsv"
        with path.open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        expected = {(s.meta["sample_id"], name, float(distance)): f for s in self.sources
                    for name, f in s.features.items() for distance in self.distances}
        actual = set()
        for row in rows:
            key = (row["sample_id"], row["feature_name"], float(row["distance"]))
            if key not in expected or key in actual:
                raise AssertionError("Unknown or duplicate saved feature curve row")
            actual.add(key)
            di = int(np.flatnonzero(self.distances == key[2])[0])
            feature = expected[key]
            for name in ("word_bpb", "score", "endmean", "raw_word_score"):
                value = feature[name] if name == "raw_word_score" else feature[name][di]
                engine_name = "end_mean" if name == "endmean" else name
                if not np.isclose(float(row[engine_name]), value, atol=1e-7, rtol=0):
                    raise AssertionError(f"Engine {name} differs from full-source reconstruction: {key}")
        if actual != set(expected):
            raise AssertionError("The engine's feature table is incomplete")

    def save(self, figure, name):
        figure.savefig(self.figures / f"{name}.png", dpi=180, bbox_inches="tight")
        figure.savefig(self.figures / f"{name}.pdf", bbox_inches="tight")
        plt.close(figure)

    def distance_axis(self, ax):
        ax.set_xscale("log")
        ax.set_xticks(self.distances)
        ax.set_xticklabels([f"d={d:.3g}" for d in self.distances], rotation=25, ha="right", fontsize=8)
        ax.set_xlabel("Evolutionary distance", fontsize=9)

    def panel_title(self, comparison):
        meta = comparison.overview()
        folds = ", ".join(f"{count} {fold}" for fold, count in meta["fold_counts"].items())
        label = comparison.definition["title"]
        if comparison.definition["status"] == "overlap_diagnostic":
            overlap = meta["shared_base_count_range"]
            label += f"\nOverlap diagnostic: {overlap[0]} shared bases" if overlap[0] == overlap[1] else f"\nOverlap diagnostic: {overlap[0]}–{overlap[1]} shared bases"
        group_label = "group" if meta["group_count"] == 1 else "groups"
        return f"{label}\n{meta['source_count']} sources · {meta['group_count']} {group_label} ({folds})"

    def support_curves(self):
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.9))
        for ax, comparison in zip(axes, self.comparisons):
            meta = comparison.overview()
            for role, color, label in (("focal", "#256c9d", "Focal TEAD +80–85 bp"),
                                       ("control", comparison.definition["color"], comparison.definition["title"])):
                values = comparison.grouped("delta_bpb", role)
                for curve in values:
                    ax.plot(self.distances, curve, color=color, linewidth=.8, alpha=.22)
                widths = meta[f"{role}_widths"]
                ax.plot(self.distances, values.mean(axis=0), color=color, linewidth=2.0, marker="o",
                        label=f"{label} ({'/'.join(map(str, widths))} bases)")
                interval = comparison.interval(values)
                if interval is not None:
                    ax.fill_between(self.distances, *interval, color=color, alpha=.12, linewidth=0)
            ax.axhline(0, color="#7c8790", linewidth=.65)
            ax.set_title(self.panel_title(comparison), loc="left", fontsize=10, weight="bold")
            self.distance_axis(ax)
            ax.legend(fontsize=7.6, loc="best")
            if len(comparison.groups) == 1:
                ax.text(.03, .93, "One group; no independent replication\nand no group confidence interval", transform=ax.transAxes, va="top", fontsize=8, color="#6a4b24")
        axes[0].set_ylabel("Loss of original-letter support ΔB\n(bits/base above the lowest distance)")
        fig.suptitle("Compare motif-letter support at different p53 spacings", x=.06, ha="left", y=.99, fontsize=17, weight="bold")
        fig.text(.06, .916, "Focal and comparator are scored in the same source. First average sources within each related group, then give every group equal weight.", fontsize=9, color="#485160")
        fig.text(.06, .025, "Lower ΔB means less loss of conditional support for the original DNA letters. Faint lines are group means; bands are descriptive pointwise group-bootstrap intervals.\nNearby overlapping TEAD shares bases with the focal feature. These are conditional predictions with original prefixes, not direct measurements of gap retention.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.075, right=.985, top=.74, bottom=.25, wspace=.27)
        self.save(fig, "spacing_support_comparison")

    def advantage_curves(self):
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8))
        for ax, comparison in zip(axes, self.comparisons):
            advantage = comparison.grouped("delta_bpb", "control") - comparison.grouped("delta_bpb", "focal")
            for i, curve in enumerate(advantage):
                ax.plot(self.distances, curve, linewidth=1.0, alpha=.6, color=plt.get_cmap("tab10")(i % 10))
            ax.plot(self.distances, advantage.mean(axis=0), color="#182c3f", linewidth=2.3, marker="o", label="Equal-group mean")
            interval = comparison.interval(advantage)
            if interval is not None:
                ax.fill_between(self.distances, *interval, color="#426d8a", alpha=.18, linewidth=0, label="95% descriptive group interval")
            ax.axhline(0, color="#65727d", linewidth=.85)
            ax.set_title(self.panel_title(comparison), loc="left", fontsize=10, weight="bold")
            self.distance_axis(ax)
            ax.legend(fontsize=7.5, loc="best")
            if len(comparison.groups) == 1:
                ax.text(.03, .93, "One group: no group interval", transform=ax.transAxes, fontsize=8, va="top", color="#6a4b24")
        axes[0].set_ylabel("Focal advantage: ΔB comparator − ΔB focal\n(bits/base; positive favors focal letters)")
        fig.suptitle("Does focal TEAD lose less support than the comparison feature?", x=.06, ha="left", y=.99, fontsize=17, weight="bold")
        fig.text(.06, .916, "Subtract within each source before averaging. Colored lines show related-group averages; the black curve gives equal weight to each group.", fontsize=9, color="#485160")
        fig.text(.06, .025, "Positive values favor the focal DNA letters; negative values favor the comparator. The lowest-distance contrast is zero by definition.\nDifferences can reflect motif identity, local sequence and the decoder prefix. Comparators are not assumed neutral; this does not establish a preferred spacing.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.075, right=.985, top=.74, bottom=.25, wspace=.27)
        self.save(fig, "spacing_paired_advantage")

    def same_pwm_secondary(self):
        comparisons = [c for c in self.comparisons if all(s.features[FOCAL]["meta"]["model"] == s.features[c.definition["control"]]["meta"]["model"] for s in c.sources)]
        if not comparisons:
            return
        fig, axes = plt.subplots(1, len(comparisons), figsize=(5.5 * len(comparisons), 5.7), squeeze=False)
        for ax, comparison in zip(axes.flat, comparisons):
            for role, color, label in (("focal", "#256c9d", "Focal TEAD +80–85 bp"),
                                       ("control", comparison.definition["color"], comparison.definition["title"])):
                values = comparison.grouped("score_loss", role)
                for curve in values:
                    ax.plot(self.distances, curve, linewidth=.8, alpha=.2, color=color)
                ax.plot(self.distances, values.mean(axis=0), linewidth=2, color=color, marker="o", label=label)
                interval = comparison.interval(values)
                if interval is not None:
                    ax.fill_between(self.distances, *interval, color=color, alpha=.12, linewidth=0)
            ax.axhline(0, color="#7c8790", linewidth=.65)
            ax.set_title(self.panel_title(comparison), loc="left", fontsize=10, weight="bold")
            self.distance_axis(ax)
            ax.legend(fontsize=8)
        axes.flat[0].set_ylabel("Local PWM support loss\nscore(lowest distance) − score(d)")
        fig.suptitle("Secondary comparison using the same TEAD motif model", x=.065, ha="left", y=.99, fontsize=16, weight="bold")
        fig.text(.065, .025, "Both features use the identical TEAD PWM. Raw PWM scores are not compared with ZNF516.\nScores use probabilities conditional on next token being DNA; the primary letter-support readout includes END competition.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.095, right=.985, top=.75, bottom=.25, wspace=.25)
        self.save(fig, "spacing_same_pwm_secondary")

    def summarize(self):
        summaries, feature_rows, contrast_rows = [], [], []
        for source in self.sources:
            for name, feature in source.features.items():
                for index, distance in enumerate(self.distances):
                    feature_rows.append({"sample_id": source.meta["sample_id"], "fold": source.meta["fold"],
                                         "source_group": source.meta["source_group"], "feature": name,
                                         "model": feature["meta"]["model"], "width": feature["width"],
                                         "spacing_bp": feature["meta"]["spacing_bp"], "distance": float(distance),
                                         **{k: float(feature[k][index]) for k in ("word_bpb", "delta_bpb", "score", "score_loss", "endmean")},
                                         "raw_word_score": feature["raw_word_score"]})
        for comparison in self.comparisons:
            info, statistics = comparison.overview(), comparison.statistics()
            mean = statistics["advantage_group_equal_mean"]
            if mean[-1] > 0:
                finding = "Focal original letters lose less model support at the largest evaluated distance"
            elif mean[-1] < 0:
                finding = "Comparator original letters lose less model support at the largest evaluated distance"
            else:
                finding = "No mean difference at the largest evaluated distance"
            info.update(primary=statistics, descriptive_direction_at_largest_distance=finding)
            if all(s.features[FOCAL]["meta"]["model"] == s.features[comparison.definition["control"]]["meta"]["model"] for s in comparison.sources):
                info["secondary_same_PWM_score_loss"] = comparison.statistics("score_loss")
            summaries.append(info)
            differences = comparison.source_values("delta_bpb", "control") - comparison.source_values("delta_bpb", "focal")
            for source, values in zip(comparison.sources, differences):
                for index, distance in enumerate(self.distances):
                    contrast_rows.append({"comparison": comparison.definition["id"], "status": comparison.definition["status"],
                                          "sample_id": source.meta["sample_id"], "fold": source.meta["fold"],
                                          "source_group": source.meta["source_group"], "distance": float(distance),
                                          "focal_advantage_bits_per_base": float(values[index])})
        summary = {"status": "completed", "protocol": PLOT_PROTOCOL, "distances": self.distances.tolist(),
                   "unique_sources": len(self.sources), "comparisons": summaries,
                   "checks": {"probabilities_normalize": True, "native_PWM_scores_reconstructed": True,
                              "all_engine_feature_readouts_match_full_source_arrays": True},
                   "source_sha256": {str(path): sha256(path) for path in [self.manifest_path, self.models_path,
                                      self.results / "feature_curves.tsv", *[p for s in self.sources for p in (s.path, s.path.with_suffix('.npz'))]]},
                   "script_sha256": sha256(__file__), "numpy": np.__version__, "matplotlib": matplotlib.__version__}
        write_tsv(self.results / "plot_feature_readouts.tsv", feature_rows)
        write_tsv(self.results / "plot_source_contrasts.tsv", contrast_rows)
        write_json(self.results / "plot_summary.json", summary)
        print(json.dumps({"status": "completed", "comparisons": summaries}, indent=2, allow_nan=False))

    def run(self):
        self.support_curves()
        self.advantage_curves()
        self.same_pwm_secondary()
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
        ComparativeSpacingPlotter(args.results, args.figures).run()

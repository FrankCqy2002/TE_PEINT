"""Measure the DNA retained by column-coverage cutoffs in the existing alignment.

This is a descriptive analysis of a saved alignment, not a new alignment or tree
inference. All source data and existing trees are read-only. Percentages count
copies equally, matching the tree pipeline, rather than weighting species.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_coverage_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from Bio import SeqIO
from matplotlib.ticker import StrMethodFormatter

REPO = Path(__file__).resolve().parents[3]


def sha256(path):
    """Fingerprint an input without loading the entire file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_tsv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


class AlignmentCoverageDiagnostic:
    """Audit the tradeoff between shared columns and evidence for each copy."""

    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        self.paths = {k: REPO / v for k, v in self.config["paths"].items()}
        self.settings = self.config["diagnostic"]
        self.output = self.paths["output"]
        self.output.mkdir(parents=True, exist_ok=True)
        self.thresholds = np.array(sorted(set(range(101)) | set(
            self.settings["extra_threshold_percentages"]
        )), dtype=float)

    def load_alignment(self):
        """Check membership and native DNA before counting known bases."""
        with self.paths["metadata"].open() as handle:
            metadata_rows = list(csv.DictReader(handle, delimiter="\t"))
        metadata = {r["tip"]: r for r in metadata_rows}
        if len(metadata) != len(metadata_rows):
            raise ValueError("Duplicate metadata identifier")
        n = self.settings["expected_sequences"]
        width = self.settings["expected_columns"]
        if len(metadata) != n:
            raise ValueError("Unexpected metadata size")
        self.known = np.zeros((n, width), dtype=bool)
        self.rows = []
        seen = set()
        for i, record in enumerate(SeqIO.parse(self.paths["alignment"], "fasta")):
            if i >= n or record.id in seen or record.id not in metadata:
                raise ValueError("Alignment membership mismatch")
            sequence = str(record.seq).upper()
            if len(sequence) != width or set(sequence) - set("ACGT-"):
                raise ValueError("Unexpected alignment alphabet or width")
            row = metadata[record.id]
            native = sequence.replace("-", "")
            if (len(native) != int(row["length"]) or
                hashlib.sha256(native.encode()).hexdigest() != row["sequence_sha256"]):
                raise ValueError(f"Native DNA changed: {record.id}")
            # Alphabet validation above means every non-gap is known DNA.
            self.known[i] = np.frombuffer(sequence.encode(), dtype=np.uint8) != ord("-")
            self.rows.append(row)
            seen.add(record.id)
        if seen != set(metadata):
            raise ValueError("Alignment is missing metadata records")
        self.column_counts = self.known.sum(axis=0)
        self.lengths = self.known.sum(axis=1)
        # Exact rational arithmetic avoids boundary errors at decimal cutoffs.
        self.required_counts = np.array([
            math.ceil(Fraction(str(float(p))) * n / 100) for p in self.thresholds
        ])

    def summarize(self):
        """Count retained columns and DNA per sequence at every cutoff."""
        # A column survives every threshold up to the bucket assigned here.
        # Histograms avoid rescanning the full alignment for every threshold.
        buckets = np.searchsorted(self.required_counts, self.column_counts, side="right") - 1
        self.retained = np.empty((len(self.rows), len(self.thresholds)), dtype=np.int32)
        for i, row in enumerate(self.known):
            histogram = np.bincount(buckets[row], minlength=len(self.thresholds))
            self.retained[i] = np.cumsum(histogram[::-1])[::-1]
        self.summaries = []
        total_bases = int(self.lengths.sum())
        for j, threshold in enumerate(self.thresholds):
            mask = self.column_counts >= self.required_counts[j]
            counts = self.retained[:, j]
            fractions = 100 * counts / self.lengths
            self.summaries.append({
                "minimum_column_coverage_percent": float(threshold),
                "minimum_sequences_per_column": int(self.required_counts[j]),
                "retained_columns": int(mask.sum()),
                "retained_columns_percent": float(100 * mask.mean()),
                "retained_observed_bases": int(counts.sum()),
                "retained_observed_bases_percent": float(100 * counts.sum() / total_bases),
                "minimum_bases_per_sequence": int(counts.min()),
                "p05_bases_per_sequence": float(np.quantile(counts, .05)),
                "median_bases_per_sequence": float(np.median(counts)),
                "maximum_bases_per_sequence": int(counts.max()),
                "p05_native_bases_retained_percent": float(np.quantile(fractions, .05)),
                "median_native_bases_retained_percent": float(np.median(fractions)),
                "sequences_below_100_bases": int((counts < self.settings["low_information_bases"]).sum()),
                "sequences_without_bases": int((counts == 0).sum()),
            })
        write_tsv(self.output / "coverage_thresholds.tsv", self.summaries)
        write_tsv(self.output / "column_coverage.tsv", [
            {"alignment_column_zero_based": i, "sequences_with_known_base": int(v),
             "known_base_coverage_percent": float(100 * v / len(self.rows))}
            for i, v in enumerate(self.column_counts)
        ])
        chosen = self.settings["existing_tree_threshold_percentages"]
        detailed = []
        for i, row in enumerate(self.rows):
            result = dict(row)
            for p in chosen:
                j = int(np.flatnonzero(self.thresholds == p)[0])
                result[f"bases_at_{p}_percent"] = int(self.retained[i, j])
            detailed.append(result)
        write_tsv(self.output / "sequence_coverage_at_tree_thresholds.tsv", detailed)

    def verify(self):
        """Cross-check against saved tree masks and independently saved tip counts."""
        if not np.array_equal(self.retained[:, 0], self.lengths):
            raise ValueError("The no-filter baseline must preserve every base")
        if np.any(np.diff(self.retained, axis=1) > 0):
            raise ValueError("A stricter cutoff increased retained DNA")
        if np.any(np.diff([r["retained_columns"] for r in self.summaries]) > 0):
            raise ValueError("A stricter cutoff increased retained columns")
        for j, r in enumerate(self.summaries):
            mask = self.column_counts >= self.required_counts[j]
            if r["retained_observed_bases"] != int(self.column_counts[mask].sum()):
                raise ValueError("Column and sequence totals disagree")
        checks = []
        for p in self.settings["existing_tree_threshold_percentages"]:
            j = int(np.flatnonzero(self.thresholds == p)[0])
            prefix = self.paths["tree_directory"] / f"joint_occ{p}"
            columns = json.loads(prefix.with_suffix(".columns.json").read_text())["columns_zero_based"]
            actual = np.flatnonzero(self.column_counts >= self.required_counts[j]).tolist()
            if columns != actual:
                raise ValueError(f"Saved column mask differs at {p}%")
            with prefix.with_suffix(".known_bases.tsv").open() as handle:
                expected = {r["tip"]: int(r["known_bases"]) for r in csv.DictReader(handle, delimiter="\t")}
            if set(expected) != {r["tip"] for r in self.rows}:
                raise ValueError("Saved count membership mismatch")
            for i, row in enumerate(self.rows):
                if self.retained[i, j] != expected[row["tip"]]:
                    raise ValueError(f"Saved per-sequence count differs for {row['tip']}")
            # A direct boolean slice also independently checks the histogram path.
            if not np.array_equal(self.retained[:, j], self.known[:, actual].sum(axis=1)):
                raise ValueError("Direct counts differ from histogram counts")
            checks.append({"coverage_percent": p, "columns": len(actual), "all_sequence_counts_match": True})
        return checks

    def plot(self):
        """Provide a full-scale view and a close-up without hiding the sparse tail."""
        plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                             "axes.spines.right": False, "pdf.fonttype": 42})
        x = self.thresholds
        y = np.array([r["retained_columns"] for r in self.summaries])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={"width_ratios": [1, 1.35]})
        for ax in axes:
            ax.plot(x, y, color="#176b87", linewidth=2)
            ax.set_xlabel("Minimum sequences covering a column (%)")
            ax.set_ylabel("Retained alignment columns")
            ax.grid(axis="y", alpha=.2)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axes[0].set(title="A  Full range", xlim=(0, 100), ylim=(0, 16500))
        axes[0].annotate("No filter: 15,058", (0, y[0]), xytext=(12, 14600),
                         arrowprops={"arrowstyle": "-", "color": ".4"})
        axes[1].set(title="B  Close-up from 1% coverage", xlim=(1, 100), ylim=(0, 1380))
        for p in [1, 20, 50, 80]:
            value = y[x == p][0]
            axes[1].scatter([p], [value], color="#176b87", s=30, zorder=4)
            offset = (8, -7) if p == 1 else (6, 8)
            axes[1].annotate(f"{p}%: {value:,}", (p, value), xytext=offset,
                             textcoords="offset points", fontsize=9)
        fig.suptitle("LTR10 alignment: how many columns survive each coverage cutoff?", fontsize=13)
        fig.text(.5, .015, "15,474 sequences · Coverage counts known A/C/G/T, not matching letters · All copies remain included",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .045, 1, .95))
        self.save_figure(fig, "coverage_vs_columns")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
        for key, label, color in [
            ("median_bases_per_sequence", "Median sequence", "#176b87"),
            ("p05_bases_per_sequence", "5th percentile", "#b66b19"),
            ("minimum_bases_per_sequence", "Least-covered sequence", "#775c94"),
        ]:
            axes[0].plot(x, [r[key] for r in self.summaries], label=label, color=color, linewidth=2)
        axes[0].set(title="A  DNA remaining for individual sequences", ylabel="Known bases retained per sequence")
        axes[0].legend(frameon=False, fontsize=9)
        n = len(self.rows)
        axes[1].plot(x, [100*r["sequences_below_100_bases"]/n for r in self.summaries],
                     label="Fewer than 100 bases", color="#b66b19", linewidth=2)
        axes[1].plot(x, [100*r["sequences_without_bases"]/n for r in self.summaries],
                     label="No remaining bases", color="#775c94", linestyle="--", linewidth=2)
        axes[1].set(title="B  Sequences with little remaining DNA", ylabel="Sequences (%)", ylim=(0, 103))
        axes[1].legend(frameon=False, fontsize=9)
        for ax in axes:
            ax.set_xlabel("Minimum sequences covering a column (%)")
            ax.set_xlim(0, 100)
            ax.grid(axis="y", alpha=.2)
            for p in self.settings["existing_tree_threshold_percentages"]:
                ax.axvline(p, color=".7", linestyle=":", linewidth=.8)
        fig.suptitle("Stricter column filtering leaves less DNA to place each LTR10 copy", fontsize=13)
        fig.text(.5, .015, "100 bases is a descriptive flag, not a validated reliability cutoff · Dotted lines: 20%, 50%, 80%",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .045, 1, .95))
        self.save_figure(fig, "coverage_vs_sequence_evidence")

    def save_figure(self, fig, stem):
        for extension in ["png", "pdf"]:
            fig.savefig(self.output / f"{stem}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    def run(self):
        directory = self.paths["tree_directory"]
        protected = [self.paths["alignment"], self.paths["metadata"], directory / "selected_tree.nwk"]
        for p in self.settings["existing_tree_threshold_percentages"]:
            protected.extend(directory / f"joint_occ{p}.{suffix}" for suffix in ["columns.json", "known_bases.tsv", "nwk"])
        before = {str(p.relative_to(REPO)): sha256(p) for p in protected}
        self.load_alignment()
        self.summarize()
        checks = self.verify()
        self.plot()
        if any(sha256(REPO / p) != digest for p, digest in before.items()):
            raise ValueError("An input or existing tree changed during the diagnostic")
        result = {
            "status": "passed",
            "sequences": len(self.rows), "alignment_columns": len(self.column_counts),
            "observed_bases": int(self.lengths.sum()), "thresholds_evaluated": len(self.thresholds),
            "definition": "Known A/C/G/T copies per column divided by all 15474 copies; gaps are missing.",
            "weighting": "Each copy counts equally, matching existing trees; species are not reweighted.",
            "all_native_sequences_match_metadata_hashes": True,
            "monotonicity_and_base_totals_passed": True,
            "existing_tree_checks": checks, "inputs_and_existing_trees_unchanged": True,
            "optimal_cutoff_selected": False, "new_trees_or_training_run": False,
            "limitations": "Counts measure available DNA, not correct alignment or correct tree placement; no automatic elbow or threshold selection.",
            "selected_rows": [r for r in self.summaries if r["minimum_column_coverage_percent"] in self.settings["displayed_threshold_percentages"]],
            "versions": {"python": platform.python_version(), **{
                p: importlib.metadata.version(p) for p in ["numpy", "biopython", "matplotlib", "PyYAML"]}},
            "input_sha256": before,
            "config_sha256": sha256(self.config_path), "script_sha256": sha256(Path(__file__)),
            "output_sha256": {p.name: sha256(p) for p in sorted(self.output.iterdir()) if p.suffix in [".tsv", ".png", ".pdf"]},
        }
        (self.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ["status", "sequences", "alignment_columns", "thresholds_evaluated", "existing_tree_checks", "selected_rows"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    AlignmentCoverageDiagnostic(parser.parse_args().config).run()

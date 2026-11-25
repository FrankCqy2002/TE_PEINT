"""Rebuild and check the joint LTR10 tree after unknown/alternative exclusions.

Reuse the completed pipeline's alignment, inference and plotting implementations,
but write all artifacts under the new configuration's paths. No neural training,
pair admission or new data collection takes place in this run.
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import itertools
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from Bio import Phylo, SeqIO
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "tests/2026-11-14_ltr10_fragment_model/scripts"))
from common import Config, import_file, read_tsv, save_json, sha256, write_tsv

PREPARATION = (
    REPO
    / "data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/prepare.py"
)
SELECTION = PREPARATION.with_name("select_tree.py")
prepare = import_file("revised_tree_preparation", PREPARATION)
selection = import_file("revised_tree_selection", SELECTION)
TreeIndex = selection.audit.TreeIndex


class RevisedJointTree:
    """Check source provenance, run new inference, and report its actual limits."""

    def __init__(self, path):
        self.config = Config(path)
        self.data = self.config.output
        self.results = self.config.path_for("results")
        self.data.mkdir(parents=True, exist_ok=True)
        self.results.mkdir(parents=True, exist_ok=True)
        self.settings = self.config.values["processing"]

    def preflight(self):
        """Reject stale source records; preserve receipts for both old and new data."""
        source = self.config.path_for("input")
        receipt = json.loads((source / "receipt.json").read_text())
        for name, expected in receipt["outputs"].items():
            if sha256(source / name) != expected:
                raise ValueError(f"Source dataset differs from its receipt: {name}")
        rows = self.config.copies()
        if len(rows) != self.settings["expected_copies"]:
            raise ValueError("Unexpected revised cohort size")
        if len({r["species"] for r in rows}) != self.settings["expected_species"]:
            raise ValueError("Unexpected species membership")
        if any(
            set(r["sequence"]) - set("ACGT")
            or r["chromosome"].endswith("_alt")
            or r["length"] < self.settings["minimum_length"]
            for r in rows
        ):
            raise ValueError("Excluded unknown/alternative/short records remain")
        protected = [source / "receipt.json", *[source / n for n in receipt["outputs"]]]
        previous = self.config.path_for("previous")
        protected += [
            previous / n
            for n in (
                "selected_tree.nwk",
                "selected_tree_copy_names.nwk",
                "joint_alignment.fa",
                "tips.tsv",
                "tree_integrity.json",
                "train_pairs.tsv",
                "validation_pairs.tsv",
                "test_pairs.tsv",
            )
        ]
        code = [
            Path(__file__),
            PREPARATION,
            SELECTION,
            REPO / "tests/2026-11-14_ltr10_fragment_model/scripts/common.py",
            REPO / "tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py",
        ]
        signature = {
            "config_sha256": sha256(self.config.path),
            "source_sha256": {str(p.relative_to(REPO)): sha256(p) for p in code},
            "protected_artifacts": {
                str(p.relative_to(REPO)): sha256(p) for p in protected
            },
        }
        path = self.data / "preparation_receipt.json"
        if path.exists() and json.loads(path.read_text()) != signature:
            raise ValueError("Changed inputs/code require a new preparation version")
        save_json(path, signature)
        versions = {
            p: importlib.metadata.version(p)
            for p in ("biopython", "numpy", "scipy", "PyYAML", "matplotlib")
        }
        versions["python"] = platform.python_version()
        for key, flag in (("mafft", "--version"), ("fasttree", "-help")):
            result = subprocess.run(
                [str(self.config.path_for(key)), flag],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
            )
            versions[key] = result.stdout.strip().splitlines()[0]
        save_json(self.data / "software_versions.json", versions)
        return signature

    def check_and_name(self):
        """Reconstruct masked columns and ungapped sequences independently of inference."""
        metadata = {r["tip"]: r for r in read_tsv(self.data / "tips.tsv")}
        copies = {r["copy_id"]: r for r in self.config.copies()}
        full = {
            r.id: str(r.seq).upper()
            for r in SeqIO.parse(self.data / "joint_alignment.fa", "fasta")
        }
        if len(metadata) != len(copies) or set(full) != set(metadata):
            raise ValueError("Alignment/metadata membership differs from source data")
        if {r["copy_id"] for r in metadata.values()} != set(copies):
            raise ValueError("Copy identifiers changed")
        if any(
            full[t].replace("-", "") != copies[r["copy_id"]]["sequence"]
            for t, r in metadata.items()
        ):
            raise ValueError("Alignment changed observed DNA")
        selection.JointFragmentTree.verify_external_receipt(
            self.data / "joint_alignment.receipt.json"
        )
        indexes, summaries = {}, []
        for threshold in self.settings["occupancy_sensitivity"]:
            tag = f"joint_occ{int(100 * threshold)}"
            masked = {
                r.id: str(r.seq).upper()
                for r in SeqIO.parse(self.data / f"{tag}.fa", "fasta")
            }
            columns = json.loads((self.data / f"{tag}.columns.json").read_text())[
                "columns_zero_based"
            ]
            if set(masked) != set(metadata) or any(
                "".join(full[n][i] for i in columns) != masked[n] for n in full
            ):
                raise ValueError("Tree columns differ from the recorded alignment mask")
            selection.JointFragmentTree.verify_external_receipt(
                self.data / f"{tag}.receipt.json"
            )
            tree = Phylo.read(self.data / f"{tag}.nwk", "newick")
            selection.JointFragmentTree.check_tree(tree, metadata)
            indexes[tag] = TreeIndex(tree)
            coverage = {n: sum(c in "ACGT" for c in s) for n, s in masked.items()}
            supports = [
                n.confidence
                for n in tree.get_nonterminals()
                if n is not tree.root and n.confidence is not None
            ]
            summaries.append(
                {
                    "tree": tag,
                    "tips": len(metadata),
                    "columns": len(columns),
                    "minimum_observed_bases": min(coverage.values()),
                    "tips_without_observed_bases": sum(
                        v == 0 for v in coverage.values()
                    ),
                    "tips_below_100_observed_bases": sum(
                        v < 100 for v in coverage.values()
                    ),
                    "local_support_ge_095_fraction": sum(v >= 0.95 for v in supports)
                    / len(supports),
                    "median_local_support": float(np.median(supports)),
                }
            )
            if threshold == self.settings["selected_tree_occupancy"]:
                if min(coverage.values()) == 0:
                    raise ValueError(
                        "Selected tree contains a tip without observed DNA"
                    )
                chosen = tag
                write_tsv(
                    self.results / "selected_tip_coverage.tsv",
                    [
                        dict(metadata[n], observed_bases_in_tree=coverage[n])
                        for n in sorted(metadata)
                    ],
                )

        shutil.copyfile(self.data / f"{chosen}.nwk", self.data / "selected_tree.nwk")
        named = copy.deepcopy(indexes[chosen].tree)
        for tip in named.get_terminals():
            tip.name = (
                metadata[tip.name]["species"] + "|" + metadata[tip.name]["copy_id"]
            )
        Phylo.write(
            named,
            self.data / "selected_tree_copy_names.nwk",
            "newick",
            format_branch_length="%.12g",
            format_confidence="%.12g",
        )
        selected_summary = next(s for s in summaries if s["tree"] == chosen)
        selection.JointFragmentTree(self.config).plot(
            indexes[chosen].tree,
            metadata,
            selected_summary["columns"],
            self.settings["selected_tree_occupancy"],
        )
        return metadata, indexes, summaries, chosen, len(next(iter(full.values())))

    def sensitivity(self, metadata, indexes, chosen):
        """Compare coverage masks and the prior tree on retained copy IDs only."""
        names = sorted(metadata)
        rng = np.random.default_rng(self.settings["seed"])
        pairs = set()
        while len(pairs) < self.settings["diagnostic_sample_pairs"]:
            i, j = sorted(rng.choice(len(names), 2, replace=False).tolist())
            pairs.add((names[i], names[j]))
        pairs = sorted(pairs)
        previous = self.config.path_for("previous")
        old_metadata = {r["tip"]: r for r in read_tsv(previous / "tips.tsv")}
        current_names = {r["copy_id"]: n for n, r in metadata.items()}
        old = Phylo.read(previous / "selected_tree.nwk", "newick")
        for tip in old.get_terminals():
            tip.name = current_names.get(
                old_metadata[tip.name]["copy_id"], "excluded_" + tip.name
            )
        # Restrict split comparisons to retained IDs; this does not rebuild or
        # prune the previous tree, nor use it to initialize the new inference.
        indexes["previous_tree_retained_tips"] = TreeIndex(old, names=names)
        distances = {
            key: np.array([tree.distance(a, b) for a, b in pairs])
            for key, tree in indexes.items()
        }
        comparisons = []
        comparisons_to_run = list(
            itertools.combinations([s for s in indexes if s.startswith("joint_")], 2)
        )
        comparisons_to_run.append((chosen, "previous_tree_retained_tips"))
        for a, b in comparisons_to_run:
            comparisons.append(
                {
                    "left": a,
                    "right": b,
                    **indexes[a].compare(indexes[b]),
                    "sampled_pairs": len(pairs),
                    "distance_spearman": float(
                        spearmanr(distances[a], distances[b]).statistic
                    ),
                    "median_absolute_distance_difference": float(
                        np.median(abs(distances[a] - distances[b]))
                    ),
                }
            )
        write_tsv(
            self.results / "sampled_pair_distances.tsv",
            [
                {
                    "source_id": metadata[a]["copy_id"],
                    "target_id": metadata[b]["copy_id"],
                    **{key: float(value[i]) for key, value in distances.items()},
                }
                for i, (a, b) in enumerate(pairs)
            ],
        )
        save_json(
            self.results / "tree_sensitivity.json",
            {
                "status": "diagnostic_only",
                "comparisons": comparisons,
                "independent_alignment_or_IQ_TREE_repeated": False,
                "biological_ground_truth_validated": False,
                "notes": "Mask comparisons share one alignment. Earlier independent-panel uncertainty is not resolved by this rebuild.",
            },
        )
        return comparisons

    def run(self):
        started = time.monotonic()
        provenance = self.preflight()
        prepare.Inventory(self.config).run()
        prepare.JointTreeBuilder(self.config).run()
        metadata, indexes, summaries, chosen, width = self.check_and_name()
        comparisons = self.sensitivity(metadata, indexes, chosen)
        for relative, expected in provenance["protected_artifacts"].items():
            if sha256(REPO / relative) != expected:
                raise ValueError(f"Protected historical artifact changed: {relative}")
        result = {
            "status": "passed",
            "scope": "sequence_and_tree_integrity_with_sensitivity_diagnostics",
            "copies": len(metadata),
            "species": dict(Counter(r["species"] for r in metadata.values())),
            "full_alignment_columns": width,
            "selected_tree": chosen,
            "tree_summaries": summaries,
            "distance_comparisons": comparisons,
            "sequence_preservation": True,
            "finite_nonnegative_branches": True,
            "all_revised_dataset_tips_present_once": True,
            "unknown_and_alt_sequences_present": False,
            "root_is_ancestral": False,
            "biological_ground_truth_validated": False,
            "historical_artifacts_unchanged": True,
            "future_evaluation_sequences_used_in_tree": True,
            "new_training_started": False,
            "model": "FastTree GTR CAT20 topology with Gamma20 branch-length rescaling",
            "elapsed_seconds": time.monotonic() - started,
            "provenance": provenance,
            "artifact_sha256": {
                str(p.relative_to(REPO)): sha256(p)
                for p in [
                    self.data / "selected_tree.nwk",
                    self.data / "selected_tree_copy_names.nwk",
                    self.data / "joint_alignment.fa",
                    self.data / "tips.tsv",
                    self.results / "selected_joint_tree.png",
                    self.results / "selected_joint_tree.pdf",
                    self.results / "selected_tip_coverage.tsv",
                    self.results / "sampled_pair_distances.tsv",
                    self.results / "tree_sensitivity.json",
                ]
            },
        }
        save_json(self.data / "tree_integrity.json", result)
        save_json(self.results / "tree_report.json", result)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "status",
                        "copies",
                        "full_alignment_columns",
                        "selected_tree",
                        "tree_summaries",
                        "elapsed_seconds",
                    )
                },
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    RevisedJointTree(args.config).run()

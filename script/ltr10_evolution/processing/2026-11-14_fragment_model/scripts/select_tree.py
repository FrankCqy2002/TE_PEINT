"""Select the joint fragment tree, checking file integrity and reporting uncertainty.

The user accepted a joint tree with fragments on 2026-11-15. This stage does not
claim to establish a true evolutionary tree or overwrite the earlier sensitivity
results. It reuses a reproducible inference rather than rerunning the same job.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from Bio import Phylo, SeqIO

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "tests/2026-11-14_ltr10_fragment_model/scripts"))
from common import Config, import_file, read_tsv, save_json, sha256, text_hash

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_selected_tree_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch

audit = import_file(
    "fragment_selected_tree_index",
    REPO / "tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py",
)


class JointFragmentTree:
    """Validate preserved observations and select one existing all-copy tree."""

    policy = "joint_fragment_tree_with_reported_uncertainty"

    def __init__(self, config):
        self.config = config
        self.output = config.output
        self.results = config.path_for("results")

    @staticmethod
    def verify_external_receipt(path):
        receipt = json.loads(path.read_text())
        for key in ["inputs", "outputs"]:
            items = receipt["signature"][key] if key == "inputs" else receipt[key]
            if not items:
                raise ValueError("Empty external provenance")
            for name, digest in items.items():
                if sha256(name) != digest:
                    raise ValueError(f"Changed external {key}: {name}")
        return receipt

    @staticmethod
    def check_tree(tree, expected):
        """A fragment may have a weak placement, but cannot silently disappear."""
        tips = tree.get_terminals()
        if len(tips) != len(expected) or {t.name for t in tips} != set(expected):
            raise ValueError("Tree tips differ from the complete input cohort")
        for node in tree.find_clades():
            if node is tree.root:
                continue
            if (
                node.branch_length is None
                or not np.isfinite(node.branch_length)
                or node.branch_length < 0
            ):
                raise ValueError("Invalid branch length")

    def plot(self, tree, metadata, column_count, occupancy):
        """Draw all tips; species colors are annotations added after inference."""
        tree = copy.deepcopy(tree)
        # Move the display root to a balanced edge. This changes only drawing
        # orientation, never pair distances or the selected Newick artifact.
        sizes = {}
        for node in tree.find_clades(order="postorder"):
            sizes[node] = (
                1 if node.is_terminal() else sum(sizes[c] for c in node.clades)
            )
        edge = min(
            (n for n in sizes if n is not tree.root),
            key=lambda n: abs(sizes[n] - len(metadata) / 2),
        )
        tree.root_with_outgroup(edge, outgroup_branch_length=edge.branch_length / 2)
        tree.ladderize()
        index = audit.TreeIndex(tree)
        tips = tree.get_terminals()
        angles = {node: 2 * np.pi * i / len(tips) for i, node in enumerate(tips)}
        for node in tree.get_nonterminals(order="postorder"):
            angles[node] = (
                min(angles[c] for c in node.clades)
                + max(angles[c] for c in node.clades)
            ) / 2

        def xy(radius, angle):
            return (radius * np.cos(angle), radius * np.sin(angle))

        segments, colors = [], []
        for node in tree.find_clades():
            if node is not tree.root:
                parent = index.parent[node]
                segments.append(
                    [
                        xy(index.depth[parent], angles[node]),
                        xy(index.depth[node], angles[node]),
                    ]
                )
                colors.append(
                    "#34495e" if (node.confidence or 0) >= 0.95 else "#bdc3c7"
                )
            if node.clades:
                arc = np.linspace(
                    min(angles[c] for c in node.clades),
                    max(angles[c] for c in node.clades),
                    12,
                )
                points = [xy(index.depth[node], a) for a in arc]
                segments.extend(itertools.pairwise(points))
                colors.extend(["#bdc3c7"] * (len(points) - 1))
        species = sorted({r["species"] for r in metadata.values()})
        palette = dict(zip(species, plt.get_cmap("tab10").colors))
        ring = max(index.depth.values()) * 1.04
        ring_segments = [
            [xy(ring, angles[t]), xy(ring * 1.025, angles[t])] for t in tips
        ]
        fig, ax = plt.subplots(figsize=(12, 12))
        ax.add_collection(
            LineCollection(segments, colors=colors, linewidths=0.3, rasterized=True)
        )
        ax.add_collection(
            LineCollection(
                ring_segments,
                colors=[palette[metadata[t.name]["species"]] for t in tips],
                linewidths=0.7,
                rasterized=True,
            )
        )
        ax.set(
            xlim=(-ring * 1.1, ring * 1.1),
            ylim=(-ring * 1.1, ring * 1.1),
            aspect="equal",
        )
        ax.axis("off")
        ax.set_title(
            f"Joint LTR10 tree: {len(tips):,} observed copies, nine primates\n"
            "Fragments retained; branch lengths in substitutions per base",
            fontsize=15,
        )
        ax.legend(
            handles=[
                Patch(color=palette[s], label=s.replace("_", " ")) for s in species
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.07),
            ncol=3,
            frameon=False,
        )
        x, y = -ring * 0.95, -ring * 0.92
        ax.plot([x, x + 0.1], [y, y], color="black", lw=2)
        ax.text(
            x + 0.05, y - ring * 0.04, "0.1 substitutions/base", ha="center", fontsize=9
        )
        fig.text(
            0.5,
            0.01,
            "Display root is arbitrary. Dark internal edges: local support ≥0.95 (not bootstrap).\n"
            f"{column_count:,} columns with known DNA in ≥{occupancy:.0%} of copies; placement uncertainty remains.",
            ha="center",
            fontsize=9,
        )
        for extension in ["png", "pdf"]:
            fig.savefig(
                self.results / f"selected_joint_tree.{extension}",
                dpi=180,
                bbox_inches="tight",
            )
        plt.close(fig)

    def run(self):
        if self.config.values["decisions"].get("tree_policy") != self.policy:
            raise ValueError("Joint fragment tree policy has not been selected")
        occupancy = self.config.values["processing"]["selected_tree_occupancy"]
        tag = f"joint_occ{int(occupancy * 100)}"
        tree_path = self.output / f"{tag}.nwk"
        tree_receipt = self.verify_external_receipt(self.output / f"{tag}.receipt.json")
        self.verify_external_receipt(self.output / "joint_alignment.receipt.json")
        rows = read_tsv(self.output / "tips.tsv")
        metadata = {r["tip"]: r for r in rows}
        copies = {r["copy_id"]: r for r in self.config.copies()}
        if len(metadata) != len(rows) or len(copies) != len(rows):
            raise ValueError("Duplicate or missing metadata entries")
        if {r["copy_id"] for r in rows} != set(copies):
            raise ValueError("Tip metadata does not match the database")
        full = {
            r.id: str(r.seq).upper()
            for r in SeqIO.parse(self.output / "joint_alignment.fa", "fasta")
        }
        masked = {
            r.id: str(r.seq).upper()
            for r in SeqIO.parse(self.output / f"{tag}.fa", "fasta")
        }
        columns = json.loads((self.output / f"{tag}.columns.json").read_text())[
            "columns_zero_based"
        ]
        if set(full) != set(metadata) or set(masked) != set(metadata):
            raise ValueError("Alignment tips differ from the database")
        coverage = []
        for name, row in metadata.items():
            original = copies[row["copy_id"]]["sequence"]
            if (
                full[name].replace("-", "") != original
                or text_hash(original) != row["sequence_sha256"]
            ):
                raise ValueError("Alignment changed an observed sequence")
            if "".join(full[name][i] for i in columns) != masked[name]:
                raise ValueError("Tree alignment differs from the recorded column mask")
            coverage.append(sum(c in "ACGT" for c in masked[name]))
        if min(coverage) == 0:
            raise ValueError("A tree tip has no observed DNA in the selected alignment")
        tree = Phylo.read(tree_path, "newick")
        self.check_tree(tree, metadata)
        self.results.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tree_path, self.output / "selected_tree.nwk")
        labelled = copy.deepcopy(tree)
        for tip in labelled.get_terminals():
            tip.name = (
                metadata[tip.name]["species"] + "|" + metadata[tip.name]["copy_id"]
            )
        # Keep exact branch-length precision from FastTree when adding readable names.
        Phylo.write(
            labelled,
            self.output / "selected_tree_copy_names.nwk",
            "newick",
            format_branch_length="%.12g",
            format_confidence="%.12g",
        )
        self.plot(tree, metadata, len(columns), occupancy)
        supports = [
            n.confidence for n in tree.get_nonterminals() if n.confidence is not None
        ]
        artifacts = [
            tree_path,
            self.output / "selected_tree.nwk",
            self.output / "selected_tree_copy_names.nwk",
            self.output / "joint_alignment.fa",
            self.output / f"{tag}.fa",
            self.output / f"{tag}.columns.json",
            self.output / "tips.tsv",
            self.config.path_for("input") / "copies.jsonl",
        ]
        result = {
            "status": "passed",
            "scope": "artifact_integrity_and_user_accepted_joint_tree_policy",
            "config_sha256": sha256(self.config.path),
            "policy": self.policy,
            "source_sha256": {
                str(Path(__file__).resolve().relative_to(REPO)): sha256(__file__),
                str(
                    (
                        REPO / "tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py"
                    ).relative_to(REPO)
                ): sha256(
                    REPO / "tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py"
                ),
            },
            "artifact_sha256": {str(p.relative_to(REPO)): sha256(p) for p in artifacts},
            "tree": str(tree_path.relative_to(REPO)),
            "copies": len(metadata),
            "species": dict(Counter(r["species"] for r in rows)),
            "alignment_columns": len(columns),
            "column_occupancy": occupancy,
            "copies_removed": 0,
            "minimum_observed_bases_per_tip": min(coverage),
            "tips_with_fewer_than_100_observed_bases": sum(c < 100 for c in coverage),
            "local_support_ge_095_fraction": sum(s >= 0.95 for s in supports)
            / len(supports),
            "model": "FastTree GTR CAT20 topology, Gamma20 branch-length rescaling",
            "external_command": tree_receipt["signature"]["command"],
            "original_inference_seconds": tree_receipt["elapsed_seconds"],
            "missing_fragment_ends": "missing_data_not_a_fifth_nucleotide",
            "sequence_preservation": True,
            "finite_nonnegative_branches": True,
            "biological_ground_truth_validated": False,
            "sensitivity_is_a_training_blocker": False,
            "full_cohort_tree_includes_future_held_out_sequences": True,
            "earlier_diagnostics": "independent_tree_diagnostics.json",
            "earlier_failed_biological_validation_preserved": "tree_validation.json",
            "training_started": False,
        }
        save_json(self.output / "tree_integrity.json", result)
        save_json(self.results / "selected_tree_report.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    JointFragmentTree(Config(args.config)).run()

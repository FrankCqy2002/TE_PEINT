"""Freeze grouped folds and observed-region pairs before model fitting.

Candidates are generated afresh inside each fold. Tree distances come from the
accepted joint tree; its sensitivity is reported, not used as an admission gate.
All database records remain available even when this bounded search finds no pair.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from Bio import Phylo, SeqIO

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "tests/2026-11-14_ltr10_fragment_model/scripts"))
from common import (
    Config,
    import_file,
    read_tsv,
    save_json,
    sha256,
    text_hash,
    write_tsv,
)
from regions import SpeciesGroupWeighting

split_module = import_file(
    "freeze_grouped_split", Path(__file__).with_name("split_diagnostics.py")
)
validation = import_file(
    "freeze_observed_regions", Path(__file__).with_name("validate.py")
)


class FrozenPairWorkflow:
    """Create one immutable common benchmark with explicit exclusions and provenance."""

    def __init__(self, config):
        self.config, self.output = config, config.output
        self.settings = config.values["processing"]

    def run(self):
        if (self.output / "pair_audit.json").exists():
            old = json.loads((self.output / "pair_audit.json").read_text())
            if old["config_sha256"] != sha256(self.config.path):
                raise RuntimeError(
                    "Frozen pairs exist under another configuration; do not silently replace them"
                )
            for name, digest in old["artifact_sha256"].items():
                if sha256(REPO / name) != digest:
                    raise ValueError("Frozen pair artifact changed")
            print("Verified existing frozen pairs", flush=True)
            return old
        copies = {r["copy_id"]: r for r in self.config.copies()}
        metadata = {r["tip"]: r for r in read_tsv(self.output / "tips.tsv")}
        by_copy = {r["copy_id"]: tip for tip, r in metadata.items()}
        threshold = self.settings["selected_containment_identity"]
        groups_path = self.output / f"groups_identity_{int(100 * threshold)}.tsv"
        grouping = {r["copy_id"]: r["group"] for r in read_tsv(groups_path)}
        if set(grouping) != set(copies):
            raise ValueError("Grouping does not cover the complete database")
        assignment = split_module.SplitDiagnostics(self.config).assign(copies, grouping)
        edges = read_tsv(self.output / "containment_edges.tsv")
        known_edges = read_tsv(self.output / "known_grouping_edges.tsv")
        if any(assignment[r["left"]] != assignment[r["right"]] for r in known_edges):
            raise ValueError("Known grouping edge crosses folds")
        cross = [
            r
            for r in edges
            if float(r["identity_upper_bound"]) >= threshold - 1e-12
            and assignment[r["left"]] != assignment[r["right"]]
        ]
        if cross:
            raise ValueError("Near-identical retrieved fragment crosses folds")
        split_rows = [
            {
                "copy_id": cid,
                "tip": by_copy[cid],
                "related_group": grouping[cid],
                "species": copies[cid]["species"],
                "fold": assignment[cid],
            }
            for cid in sorted(copies)
        ]
        write_tsv(self.output / "splits.tsv", split_rows)
        tree_path = self.output / "selected_tree.nwk"
        tree = validation.TreeIndex(Phylo.read(tree_path, "newick"))
        alignment = {
            r.id: validation.AlignmentRow(str(r.seq).upper())
            for r in SeqIO.parse(self.output / "joint_alignment.fa", "fasta")
        }
        all_names = [tip.name for tip in tree.tree.get_terminals()]
        rng = np.random.default_rng(self.settings["seed"])
        fold_summaries, exclusions, paths, coverage_rows = {}, [], [], []
        count = self.settings["candidates_per_source"]
        for fold in ["train", "validation", "test"]:
            names = [n for n in all_names if assignment[metadata[n]["copy_id"]] == fold]
            pairs = set()
            for i, name in enumerate(names):
                # Half local in leaf order, half uniformly sampled. Leaf order
                # is not claimed to be a nearest-neighbor search or exhaustive.
                local = list(
                    range(max(0, i - count // 4), min(len(names), i + count // 4 + 1))
                )
                random = rng.choice(
                    len(names), size=min(count // 2, len(names)), replace=False
                )
                for j in [*local, *random]:
                    if i != j:
                        pairs.add(tuple(sorted((name, names[j]))))
            rows, rejected = [], Counter()
            for a, b in sorted(pairs):
                left, right = metadata[a]["copy_id"], metadata[b]["copy_id"]
                region = alignment[a].compare(alignment[b])
                distance = tree.distance(a, b)
                reason = None
                if (
                    region["shared_known_bases"]
                    < self.settings["selected_min_shared_bases"]
                ):
                    reason = "insufficient_shared_known_bases"
                elif not np.isfinite(distance) or distance < 0:
                    raise ValueError("Invalid tree distance")
                elif distance == 0 and not region["identical_observed_strings"]:
                    # The normalized baseline cannot give positive probability
                    # to differing observed strings at exactly zero distance.
                    reason = "zero_distance_different_observed_regions"
                elif fold != "train" and (alignment[a].unknown or alignment[b].unknown):
                    reason = "unknown_DNA_outside_primary_evaluation"
                if reason:
                    rejected[reason] += 1
                    exclusions.append(
                        {"fold": fold, "left": left, "right": right, "reason": reason}
                    )
                    continue
                unordered_id = text_hash(left + "\n" + right)[:24]
                for reverse in [False, True]:
                    source, target = (right, left) if reverse else (left, right)
                    sx, sy = ("target", "source") if reverse else ("source", "target")
                    target_seq = copies[target]["sequence"][
                        region[sy + "_start"] : region[sy + "_end"]
                    ]
                    rows.append(
                        {
                            "pair_id": unordered_id,
                            "direction": int(reverse),
                            "fold": fold,
                            "source_id": source,
                            "target_id": target,
                            "source_group": grouping[source],
                            "target_group": grouping[target],
                            "source_species": copies[source]["species"],
                            "target_species": copies[target]["species"],
                            "source_subfamily": copies[source]["subfamily"],
                            "target_subfamily": copies[target]["subfamily"],
                            "source_start": region[sx + "_start"],
                            "source_end": region[sx + "_end"],
                            "target_start": region[sy + "_start"],
                            "target_end": region[sy + "_end"],
                            "target_length": len(target_seq),
                            "target_known_bases": len(target_seq)
                            - target_seq.count("N"),
                            "distance": distance,
                            "shared_known_bases": region["shared_known_bases"],
                            "aligned_identity": region["identity"],
                            "internal_gap_bases": region["internal_gap_bases"],
                            "source_unknown_bases": copies[source]["sequence"].count(
                                "N"
                            ),
                            "target_unknown_bases": target_seq.count("N"),
                            "identical_observed_regions": region[
                                "identical_observed_strings"
                            ],
                        }
                    )
            if not rows:
                raise ValueError(f"Empty frozen fold: {fold}")
            for row, weight in zip(rows, SpeciesGroupWeighting.weights(rows)):
                row["evaluation_weight"] = weight
            covered = {r["target_id"] for r in rows}
            for name in names:
                cid = metadata[name]["copy_id"]
                coverage_rows.append(
                    {
                        "copy_id": cid,
                        "fold": fold,
                        "has_qualifying_candidate": cid in covered,
                        "database_record_retained": True,
                    }
                )
            path = self.output / f"{fold}_pairs.tsv"
            write_tsv(path, rows)
            paths.append(path)
            fold_summaries[fold] = {
                "copies": len(names),
                "related_groups": len(
                    {grouping[metadata[n]["copy_id"]] for n in names}
                ),
                "candidate_unordered_pairs": len(pairs),
                "directed_pairs": len(rows),
                "covered_copies": len(covered),
                "copies_without_qualifying_candidate": len(names) - len(covered),
                "covered_groups": len({grouping[n] for n in covered}),
                "covered_species": dict(Counter(copies[n]["species"] for n in covered)),
                "rejections": dict(rejected),
                "weight_sum": sum(r["evaluation_weight"] for r in rows),
            }
            print(json.dumps({fold: fold_summaries[fold]}), flush=True)
        write_tsv(self.output / "pair_exclusions.tsv", exclusions)
        write_tsv(self.output / "partner_coverage.tsv", coverage_rows)
        paths += [
            self.output / "splits.tsv",
            self.output / "pair_exclusions.tsv",
            self.output / "partner_coverage.tsv",
            tree_path,
            self.output / "joint_alignment.fa",
            groups_path,
            self.config.path_for("input") / "copies.jsonl",
        ]
        source_paths = [
            Path(__file__),
            Path(__file__).with_name("split_diagnostics.py"),
            Path(__file__).with_name("validate.py"),
            REPO / "tests/2026-11-14_ltr10_fragment_model/scripts/regions.py",
        ]
        receipt = {
            "status": "passed",
            "frozen": True,
            "config_sha256": sha256(self.config.path),
            "artifact_sha256": {str(p.relative_to(REPO)): sha256(p) for p in paths},
            "source_sha256": {
                str(p.relative_to(REPO)): sha256(p) for p in source_paths
            },
            "folds": fold_summaries,
            "cross_fold_known_edges": 0,
            "cross_fold_selected_near_identity_edges": 0,
            "copies_removed_from_database": 0,
            "subfamilies_used_for_pair_admission": False,
            "distance_sensitivity_filters_pairs": False,
            "no_epsilon_distance_replacement": True,
            "search_is_exhaustive": False,
            "train_and_evaluation_weighting": "equal_species_group_copy_partner",
            "tree_preprocessing_uses_all_folds": True,
            "no_model_outcomes_used": True,
        }
        save_json(self.output / "split_audit.json", receipt)
        save_json(self.output / "pair_audit.json", receipt)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    FrozenPairWorkflow(Config(args.config)).run()

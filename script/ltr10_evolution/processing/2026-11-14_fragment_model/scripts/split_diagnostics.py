"""Compare grouped split feasibility without choosing or freezing a split."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "tests/2026-11-14_ltr10_fragment_model/scripts"))
from common import Config, read_tsv, save_json, sha256, write_tsv


class SplitDiagnostics:
    """Keep connected copies together; show the coverage cost of each policy.

    Greedy placement balances species counts and related-group counts against
    the inherited 80/10/10 proportions. Seeded tie ordering prevents labels or
    model results from influencing placement. These are previews only: final
    pairs must be generated within the approved frozen folds.
    """

    folds = ("train", "validation", "test")

    def __init__(self, config):
        self.config, self.output = config, config.output
        self.settings = config.values["processing"]

    def assign(self, copies, grouping):
        species = sorted({r["species"] for r in copies.values()})
        groups = defaultdict(list)
        for name, group in grouping.items():
            groups[group].append(name)
        fractions = np.array(self.settings["split_fractions"])
        vectors = {
            group: np.array(
                [sum(copies[n]["species"] == s for n in members) for s in species]
                + [1.0]
            )
            for group, members in groups.items()
        }
        total = sum(vectors.values())
        target = fractions[:, None] * total[None, :]
        counts = np.zeros_like(target)
        rng = np.random.default_rng(self.settings["seed"])
        tie = {group: rng.random() for group in sorted(groups)}
        assignments = {}
        for group in sorted(groups, key=lambda g: (-len(groups[g]), tie[g])):
            vector = vectors[group]
            # Change in squared proportional allocation error. Largest groups
            # enter first so a giant related group cannot be split for balance.
            delta = (
                ((counts + vector - target) ** 2 - (counts - target) ** 2)
                / np.maximum(target, 1)
            ).sum(axis=1)
            fold = int(delta.argmin())
            counts[fold] += vector
            assignments.update({name: self.folds[fold] for name in groups[group]})
        return assignments

    def run(self):
        copies = {r["copy_id"]: r for r in self.config.copies()}
        candidates = read_tsv(self.output / "diagnostic_pairs.tsv")
        near_edges = read_tsv(self.output / "containment_edges.tsv")
        known_edges = read_tsv(self.output / "known_grouping_edges.tsv")
        summaries = []
        for threshold in self.settings["containment_identity_sensitivity"]:
            grouping = {
                r["copy_id"]: r["group"]
                for r in read_tsv(
                    self.output / f"groups_identity_{int(100 * threshold)}.tsv"
                )
            }
            assignment = self.assign(copies, grouping)
            if any(
                assignment[e["left"]] != assignment[e["right"]] for e in known_edges
            ):
                raise AssertionError("Historical or exact-copy link crossed folds")
            crossing = [
                e for e in near_edges if assignment[e["left"]] != assignment[e["right"]]
            ]
            if any(
                float(e["identity_upper_bound"]) >= threshold - 1e-12 for e in crossing
            ):
                raise AssertionError("Selected grouping edge crossed folds")
            write_tsv(
                self.output / f"split_preview_{int(100 * threshold)}.tsv",
                [
                    {
                        "copy_id": name,
                        "related_group": grouping[name],
                        "fold": assignment[name],
                    }
                    for name in sorted(copies)
                ],
            )
            folds = {}
            for fold in self.folds:
                names = {name for name in copies if assignment[name] == fold}
                members = [
                    r
                    for r in candidates
                    if r["source_id"] in names and r["target_id"] in names
                ]
                sensitivity = []
                for bases in self.settings["pair_shared_base_sensitivity"]:
                    for spread in self.settings[
                        "pair_distance_relative_spread_sensitivity"
                    ]:
                        valid = [
                            r
                            for r in members
                            if r["both_complete_observations_ACGT"] == "True"
                            and int(r["shared_known_bases"]) >= bases
                            and r["relative_distance_spread"]
                            and float(r["relative_distance_spread"]) <= spread
                            and r["zero_distance_conflict"] == "False"
                        ]
                        covered = {
                            r[key] for r in valid for key in ("source_id", "target_id")
                        }
                        sensitivity.append(
                            {
                                "min_shared_bases": bases,
                                "max_relative_distance_spread": spread,
                                "candidate_pairs": len(valid),
                                "covered_copies": len(covered),
                                "covered_related_groups": len(
                                    {grouping[n] for n in covered}
                                ),
                                "copies_without_qualifying_candidate": len(names)
                                - len(covered),
                                "covered_species": dict(
                                    Counter(copies[n]["species"] for n in covered)
                                ),
                            }
                        )
                folds[fold] = {
                    "copies": len(names),
                    "related_groups": len({grouping[n] for n in names}),
                    "species": dict(Counter(copies[n]["species"] for n in names)),
                    "sensitivity": sensitivity,
                }
            summaries.append(
                {
                    "identity": threshold,
                    "folds": folds,
                    "cross_fold_retrieved_edges_at_95_percent": len(crossing),
                    "cross_fold_edges_at_selected_threshold": 0,
                }
            )
        result = {
            "status": "diagnostic_only",
            "frozen": False,
            "sensitivity": summaries,
            "coverage_is_lower_bound_from_preexisting_candidate_search": True,
            "no_cross_fold_pair_used": True,
            "subfamily_labels_used": False,
            "zero_retrieved_edges_is_not_proof_of_no_leakage": True,
            "configuration_sha256": sha256(self.config.path),
        }
        save_json(self.output / "split_diagnostics.json", result)
        print(
            json.dumps(
                [
                    {
                        "identity": r["identity"],
                        "fold_sizes": {f: x["copies"] for f, x in r["folds"].items()},
                        "cross_fold_edges_at_95": r[
                            "cross_fold_retrieved_edges_at_95_percent"
                        ],
                    }
                    for r in summaries
                ]
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    SplitDiagnostics(Config(args.config)).run()

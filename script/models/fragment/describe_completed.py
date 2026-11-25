"""Describe completed fixed-test scores and samples without fitting any model.

These secondary summaries never change the primary average, test pairs, model
settings or checkpoints. Quantiles describe the fixed test inputs. Edit paths
describe sequence differences, not uniquely identifiable evolutionary events.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict

import numpy as np
from Bio.Align import PairwiseAligner
from common import Config, read_tsv, save_json, sha256, write_tsv
from regions import SpeciesGroupWeighting
from runtime_budget import Deadline


def edit_distance_and_path_count(query, reference):
    """Unit-cost global edit distance and optimal path count, capped at two.

    Two means at least two equally good edit alignments. It does not assert
    biological ambiguity is absent when the mathematical optimum is unique.
    Biopython's independent alignment implementation counts optimal paths
    without materializing them. Empty strings have exactly one edit path.
    """
    if not len(query) or not len(reference):
        return len(query) + len(reference), 1
    aligner = PairwiseAligner(
        mode="global",
        match_score=0,
        mismatch_score=-1,
        open_gap_score=-1,
        extend_gap_score=-1,
    )
    paths = aligner.align(
        bytes(query).decode("ascii"), bytes(reference).decode("ascii")
    )
    try:
        count = min(2, len(paths))
    except OverflowError:
        # More paths than the implementation's integer range is certainly >1.
        count = 2
    return int(-paths.score), count


class EditPathDescription:
    """Map saved edlib paths to observed coordinates and count equally good paths."""

    @staticmethod
    def describe(query, reference, saved):
        encoded = [
            np.frombuffer(x.encode("ascii"), dtype=np.uint8) for x in (query, reference)
        ]
        distance, count = edit_distance_and_path_count(*encoded)
        if distance != saved["edit_distance"]:
            raise AssertionError(
                "Independent edit distance differs from saved alignment"
            )
        qpos, rpos, cost = 0, 0, 0
        events = []
        cigar = saved["alignment_cigar"]
        parts = re.findall(r"(\d+)([=XID])", cigar)
        if "".join(length + kind for length, kind in parts) != cigar:
            raise ValueError("Unrecognized edit CIGAR")
        for text_length, kind in parts:
            length = int(text_length)
            qend = qpos + (0 if kind == "D" else length)
            rend = rpos + (0 if kind == "I" else length)
            if kind in "ID":
                events.append(
                    {
                        "kind": "insertion" if kind == "I" else "deletion",
                        "bases": length,
                        "query_start": qpos,
                        "query_end": qend,
                        "reference_start": rpos,
                        "reference_end": rend,
                        "reference_fraction": rpos / len(reference),
                    }
                )
            elif kind == "=" and query[qpos:qend] != reference[rpos:rend]:
                raise AssertionError("Saved matching path does not match the DNA")
            elif kind == "X" and any(
                a == b for a, b in zip(query[qpos:qend], reference[rpos:rend])
            ):
                raise AssertionError("Saved mismatch path contains matching DNA")
            if kind != "=":
                cost += length
            qpos, rpos = qend, rend
        if (qpos, rpos, cost) != (len(query), len(reference), distance):
            raise AssertionError("Saved path does not consume both observed strings")
        return {
            "edit_distance": int(distance),
            "multiple_optimal_edit_alignments": bool(count > 1),
            "optimal_path_count_capped_at_two": int(count),
            "events_on_one_optimal_path": events,
            "biological_event_history_inferred": False,
        }


class CompletedDescriptions:
    """Secondary stratification and indel diagnostics for an immutable benchmark."""

    def __init__(self, config):
        self.config = config
        self.output = config.path_for("results") / "benchmark"
        self.copies = {r["copy_id"]: r for r in config.copies()}
        ledger = json.loads(
            (config.path_for("results") / "campaign_budget.json").read_text()
        )
        self.deadline = Deadline(ledger["deadline_unix"])

    def recorded_orthology(self):
        """Preserve sparse historical evidence; absence never means paralogy."""
        links = defaultdict(set)
        path = self.config.path_for("historical") / "candidates.jsonl"
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                groups = set(row.get("orthology_groups", []))
                if row.get("orthology_group"):
                    groups.add(row["orthology_group"])
                for original in row.get("original_ids", [row["copy_id"]]):
                    links[original].update(groups)
        return {
            name: set().union(*(links[x] for x in row["original_ids"]))
            for name, row in self.copies.items()
        }

    def stratify(self, rows, scores):
        targets = [
            self.copies[r["target_id"]]["sequence"][
                int(r["target_start"]) : int(r["target_end"])
            ]
            for r in rows
        ]
        variables = {
            "observed_target_length": np.array([len(x) for x in targets]),
            "target_CpG_per_dinucleotide": np.array(
                [x.count("CG") / max(1, len(x) - 1) for x in targets]
            ),
            "alignment_internal_gap_fraction": np.array(
                [
                    int(r["internal_gap_bases"])
                    / (len(x) + int(r["source_end"]) - int(r["source_start"]))
                    for r, x in zip(rows, targets)
                ]
            ),
        }
        definitions, strata = {}, []
        for name, values in variables.items():
            # Repeated boundaries are collapsed, so all-zero variables remain
            # one stratum rather than creating empty or misleading quartiles.
            edges = np.unique(np.quantile(values, [0.25, 0.5, 0.75]))
            labels = np.searchsorted(edges, values, side="right")
            definitions[name] = {
                "quantile_cutpoints": edges.tolist(),
                "ties_go_to_upper_bin": True,
            }
            for label in np.unique(labels):
                indices = np.flatnonzero(labels == label)
                strata.append((name, str(label + 1), indices))
        links = self.recorded_orthology()
        labels = np.array(
            [
                "shared_recorded_orthology_link"
                if links[r["source_id"]] & links[r["target_id"]]
                else "no_recorded_shared_link_not_proven_paralogous"
                for r in rows
            ]
        )
        for value in np.unique(labels):
            strata.append(
                ("orthology_evidence", value, np.flatnonzero(labels == value))
            )
        output = []
        for name, label, indices in strata:
            subset = [rows[i] for i in indices]
            weights = SpeciesGroupWeighting.weights(subset)
            output.append(
                {
                    "stratum": name,
                    "value": label,
                    "pairs": len(indices),
                    "target_copies": len({r["target_id"] for r in subset}),
                    "target_groups": len({r["target_group"] for r in subset}),
                    **{
                        model: float(np.dot(weights, values[indices]))
                        for model, values in scores.items()
                    },
                }
            )
        # This is a secondary descriptive average. The primary score continues
        # to use equal species and then related groups across all LTR10.
        family_scores = defaultdict(list)
        for family in sorted({r["target_subfamily"] for r in rows}):
            indices = np.array(
                [i for i, r in enumerate(rows) if r["target_subfamily"] == family]
            )
            weights = SpeciesGroupWeighting.weights([rows[i] for i in indices])
            for model, values in scores.items():
                family_scores[model].append(float(np.dot(weights, values[indices])))
        return (
            output,
            definitions,
            {k: float(np.mean(v)) for k, v in family_scores.items()},
        )

    def run(self):
        start = time.time()
        self.deadline.check()
        report_path = self.output / "report.json"
        report = json.loads(report_path.read_text())
        if report["status"] != "completed" or len(report["neural_runs"]) != 6:
            raise ValueError("Complete the six-run shared benchmark first")
        rows = read_tsv(self.config.output / "test_pairs.tsv")
        keys = [(r["pair_id"], r["direction"]) for r in rows]
        scores, neural = {}, defaultdict(list)
        paths = [("classical", self.output / "baseline_test_scores.tsv")]
        paths += [
            (r["model"], self.output / f"{r['model']}_seed{r['seed']}_test_scores.tsv")
            for r in report["neural_runs"]
        ]
        for model, path in paths:
            values = read_tsv(path)
            if [(r["pair_id"], r["direction"]) for r in values] != keys:
                raise AssertionError(
                    "Score tables do not match the frozen test manifest"
                )
            vector = np.array([float(r["bits_per_base"]) for r in values])
            if not np.isfinite(vector).all():
                raise ValueError("Nonfinite completed score")
            if model == "classical":
                scores[model] = vector
            else:
                neural[model].append(vector)
        scores.update({k: np.mean(v, axis=0) for k, v in neural.items()})
        strata, definitions, equal_subfamily = self.stratify(rows, scores)
        write_tsv(self.output / "additional_stratified_scores.tsv", strata)
        self.deadline.check()
        descriptions, summaries = [], []
        for run in report["neural_runs"]:
            label = f"{run['model']}_seed{run['seed']}"
            samples = json.loads((self.output / f"{label}_samples.json").read_text())
            kinds = defaultdict(list)
            for sample in samples:
                self.deadline.check()
                for kind, query, reference in [
                    (
                        "generated_vs_source",
                        sample["generated_sequence"],
                        sample["source_observed_region"],
                    ),
                    (
                        "observed_target_vs_source",
                        sample["observed_target_region"],
                        sample["source_observed_region"],
                    ),
                    (
                        "generated_vs_observed_target",
                        sample["generated_sequence"],
                        sample["observed_target_region"],
                    ),
                ]:
                    result = EditPathDescription.describe(
                        query, reference, sample[kind]
                    )
                    descriptions.append(
                        {
                            "run": label,
                            "pair_id": sample["pair_id"],
                            "direction": sample["direction"],
                            "sample": sample["sample"],
                            "comparison": kind,
                            **result,
                        }
                    )
                    kinds[kind].append(
                        (sample[kind], result, max(len(query), len(reference)))
                    )
            for kind, values in kinds.items():
                summaries.append(
                    {
                        "run": label,
                        "comparison": kind,
                        "alignments": len(values),
                        "fraction_with_multiple_optimal_alignments": float(
                            np.mean(
                                [
                                    r[1]["multiple_optimal_edit_alignments"]
                                    for r in values
                                ]
                            )
                        ),
                        **{
                            f"mean_{key}_per_max_sequence_length": float(
                                np.mean([r[0][key] / r[2] for r in values])
                            )
                            for key in [
                                "substitution_bases",
                                "insertion_bases",
                                "deletion_bases",
                            ]
                        },
                        "insertion_run_lengths": [
                            length
                            for r in values
                            for length in r[0]["insertion_run_lengths"]
                        ],
                        "deletion_run_lengths": [
                            length
                            for r in values
                            for length in r[0]["deletion_run_lengths"]
                        ],
                    }
                )
        save_json(self.output / "generation_edit_paths.json", descriptions)
        save_json(self.output / "generation_edit_summary.json", summaries)
        self.deadline.check()
        result = {
            "status": "completed",
            "start_unix": start,
            "end_unix": time.time(),
            "benchmark_report_sha256": sha256(report_path),
            "diagnostic_source_sha256": sha256(__file__),
            "test_manifest_sha256": sha256(self.config.output / "test_pairs.tsv"),
            "score_sources_sha256": {str(path): sha256(path) for _, path in paths},
            "diagnostic_artifacts_sha256": {
                name: sha256(self.output / name)
                for name in [
                    "additional_stratified_scores.tsv",
                    "generation_edit_paths.json",
                    "generation_edit_summary.json",
                ]
            },
            "stratum_definitions": definitions,
            "secondary_equal_subfamily_bits_per_base": equal_subfamily,
            "generation_comparisons": len(descriptions),
            "notes": [
                "Descriptive secondary results; no model, checkpoint, primary average or test-pair selection changed.",
                "Indel coordinates and lengths describe one optimal unit-cost edit path; equally optimal alternatives are explicitly flagged.",
                "A unique edit path does not identify a biological event history.",
                "Observed targets repeat across generation replicates and training seeds; summary rows are not independent observations.",
                "CpG density stratifies sequence-level prediction loss, not calibrated site-specific mutation rates.",
                "Historical orthology links are incomplete; absence is not evidence of paralogy.",
            ],
        }
        if not all(math.isfinite(v) for v in equal_subfamily.values()):
            raise ValueError("Invalid secondary average")
        save_json(self.output / "additional_diagnostics.json", result)
        print(
            json.dumps(
                {"status": "completed", "generation_comparisons": len(descriptions)}
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    CompletedDescriptions(Config(args.config)).run()

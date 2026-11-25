#!/usr/bin/env python3
"""Select an exploratory distance-stratified panel before model interpretation.

The panel contains existing held-out evolutionary pairs with corresponding p53
motif footprints. Twenty-four unordered pairs are sampled without replacement,
six from each of four equal-count distance-rank strata. Both recorded model
directions are retained, but receive one shared pair label and dependency block.
No model output, motif sensitivity, or TEAD annotation influences selection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
HERE = Path(__file__).resolve().parents[1]
PREVIOUS_SCRIPT = ROOT / "tests/2026-11-20_p53_categorical_jacobian/scripts/select_pairs.py"
sys.path.insert(0, str(PREVIOUS_SCRIPT.parent))
from select_pairs import HeldOutPanelSelector, P53, sha256, tsv


def jsonl(path, records):
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def write_table(path, records):
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


class DependencyBlocks:
    """Connected related-sequence groups, defined on the full eligible cohort.

    Some evolutionary pairs join different existing sequence groups. Joining
    those groups before resampling prevents either endpoint from being assigned
    to nominally independent uncertainty blocks. This is a dependence safeguard,
    not a claim that distinct resulting blocks are biologically independent.
    """

    def __init__(self, pairs):
        self.parent = {}
        for pair in pairs:
            left, right = pair["source_group"], pair["target_group"]
            for item in (left, right):
                self.parent.setdefault(item, item)
            lroot, rroot = self.find(left), self.find(right)
            if lroot != rroot:
                self.parent[max(lroot, rroot)] = min(lroot, rroot)
        components = defaultdict(list)
        for group in sorted(self.parent):
            components[self.find(group)].append(group)
        self.group_to_block, self.blocks = {}, {}
        for members in components.values():
            digest = hashlib.sha256("\n".join(members).encode()).hexdigest()[:12]
            block_id = f"block_{digest}"
            self.blocks[block_id] = {"groups": members, "eligible_pair_ids": []}
            for group in members:
                self.group_to_block[group] = block_id
        for pair in pairs:
            block_id = self.group_to_block[pair["source_group"]]
            if block_id != self.group_to_block[pair["target_group"]]:
                raise AssertionError("A pair crosses dependency blocks")
            self.blocks[block_id]["eligible_pair_ids"].append(pair["pair_id"])

    def find(self, item):
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]


class AggregationPanelPreparer(HeldOutPanelSelector):
    """Reuse the frozen motif scanner, provenance checks, and genomic maps."""

    def __init__(self, output, count=24, strata=4, seed=17):
        super().__init__(output, count=count)
        self.strata, self.seed = strata, seed
        if strata < 1 or count < strata or count % strata:
            raise ValueError("Panel count must be a positive multiple of the number of strata")

    def load_test(self):
        self.verify_inputs()
        rows = tsv(self.split / "test_pairs.tsv")
        test_ids = {r[f"{role}_id"] for r in rows for role in ("source", "target")}
        development = {r[f"{role}_id"] for fold in ("train", "validation")
                       for r in tsv(self.split / f"{fold}_pairs.tsv") for role in ("source", "target")}
        if test_ids & development:
            raise ValueError("Test IDs overlap development")
        copies = {}
        with self.copies_path.open() as handle:
            for line in handle:
                copy = json.loads(line)
                if copy["copy_id"] in test_ids:
                    copies[copy["copy_id"]] = copy
        alignments = self.load_alignment(test_ids, copies)
        cache = {}
        for row in rows:
            for role in ("source", "target"):
                key = (row[f"{role}_id"], int(row[f"{role}_start"]), int(row[f"{role}_end"]))
                if key not in cache:
                    copy_id, start, end = key
                    sequence = copies[copy_id]["sequence"][start:end]
                    columns = alignments[copy_id][start:end]
                    cache[key] = {"sequence": sequence, "columns": columns,
                                  "p53_hits": self.scanner.scan(sequence, P53, columns)}
        return rows, cache

    @staticmethod
    def entry(cache, row, role):
        return cache[(row[f"{role}_id"], int(row[f"{role}_start"]), int(row[f"{role}_end"]))]

    def record(self, row, index, cache, anchors):
        record = {"test_row_index": index, "pair_id": row["pair_id"], "direction": int(row["direction"]),
                  "fold": "test", "distance": float(row["distance"]), "aligned_identity": float(row["aligned_identity"]),
                  "internal_gap_bases": int(row["internal_gap_bases"]), "manifest_row": row}
        for role, anchor in zip(("source", "target"), anchors):
            entry = self.entry(cache, row, role)
            for key in ("id", "species", "subfamily", "group"):
                record[f"{role}_{key}"] = row[f"{role}_{key}"]
            for key in ("start", "end"):
                record[f"{role}_{key}"] = int(row[f"{role}_{key}"])
            record[role] = entry["sequence"]
            record[f"{role}_alignment_columns"] = entry["columns"].astype(int).tolist()
            record[f"{role}_p53"] = anchor
            record[f"{role}_p53_hits"] = entry["p53_hits"]
            record[f"{role}_partner_hits"] = [hit for name in sorted(self.scanner.models)
                if name.startswith("TEAD1.") for hit in self.scanner.scan(
                    entry["sequence"], name, entry["columns"])]
        return record

    def collect_eligible(self, rows, cache):
        grouped = defaultdict(list)
        for index, row in enumerate(rows):
            grouped[row["pair_id"]].append((index, row))
        eligible, audit, matching, zero_distance = [], [], 0, 0
        for pair_id, row_group in grouped.items():
            if len(row_group) != 2:
                raise ValueError(f"Expected two frozen directions for {pair_id}")
            row_group.sort(key=lambda item: item[0])
            (index, row), (reverse_index, reverse_row) = row_group
            for first, second in (("source", "target"), ("target", "source")):
                for field in ("id", "start", "end"):
                    if row[f"{first}_{field}"] != reverse_row[f"{second}_{field}"]:
                        raise ValueError(f"Reverse pair has different {field} or observed crop")
            if row["distance"] != reverse_row["distance"]:
                raise ValueError("Reverse pairs have inconsistent tree distances")
            left, right = self.entry(cache, row, "source"), self.entry(cache, row, "target")
            anchors = self.matched_anchor(left["p53_hits"], right["p53_hits"])
            distance = float(row["distance"])
            audit.append({"pair_id": pair_id, "canonical_test_row_index": index,
                          "reverse_test_row_index": reverse_index, "distance": distance,
                          "source_p53_hits": len(left["p53_hits"]), "target_p53_hits": len(right["p53_hits"]),
                          "corresponding_anchor": anchors is not None,
                          "eligible": anchors is not None and distance > 0})
            if anchors is None:
                continue
            matching += 1
            if distance <= 0:
                zero_distance += 1
                continue
            # The reverse direction must retain the SAME biological anchor;
            # choosing the best hit afresh could change it in a tie.
            forward = self.record(row, index, cache, anchors)
            reverse = self.record(reverse_row, reverse_index, cache, anchors[::-1])
            for role, other in (("source", "target"), ("target", "source")):
                assert forward[role] == reverse[other]
                assert forward[f"{role}_p53"] == reverse[f"{other}_p53"]
            forward["reverse_record"] = reverse
            eligible.append(forward)
        return sorted(eligible, key=lambda p: (p["distance"], p["pair_id"])), audit, matching, zero_distance

    def run(self):
        rows, cache = self.load_test()
        eligible, audit, matching, zero_distance = self.collect_eligible(rows, cache)
        if len(eligible) < self.count:
            raise ValueError("Insufficient eligible pairs; motif criteria are not relaxed")
        blocks = DependencyBlocks(eligible)
        rng = np.random.default_rng(self.seed)
        chunks = np.array_split(np.arange(len(eligible)), self.strata)
        selected_indices, stratum_records = [], []
        for ordinal, indices in enumerate(chunks, start=1):
            if len(indices) < self.count // self.strata:
                raise ValueError("Insufficient pairs in a distance stratum")
            selected = sorted(rng.choice(indices, size=self.count // self.strata, replace=False).tolist())
            selected_indices.extend(selected)
            bounds = [eligible[int(indices[0])]["distance"], eligible[int(indices[-1])]["distance"]]
            stratum_records.append({"distance_stratum": ordinal, "label": f"Q{ordinal}",
                                    "eligible_pairs": len(indices), "selected_pairs": len(selected),
                                    "distance_min": bounds[0], "distance_max": bounds[1],
                                    "rank_start_0based": int(indices[0]), "rank_end_inclusive_0based": int(indices[-1])})
            for index in indices:
                pair = eligible[int(index)]
                pair["distance_stratum"] = ordinal
                pair["distance_stratum_label"] = f"Q{ordinal}"
        selected_ids = {eligible[i]["pair_id"] for i in selected_indices}
        selected_rows, eligible_rows, table_rows = [], [], []
        chosen_ordinal = 0
        for pair in eligible:
            reverse = pair.pop("reverse_record")
            block_id = blocks.group_to_block[pair["source_group"]]
            block = blocks.blocks[block_id]
            if pair["pair_id"] in selected_ids:
                chosen_ordinal += 1
                pair_label = f"pair_{chosen_ordinal:03d}"
            else:
                pair_label = None
            for record in (pair, reverse):
                record.update(distance_stratum=pair["distance_stratum"],
                              distance_stratum_label=pair["distance_stratum_label"], block_id=block_id,
                              block_group_count=len(block["groups"]), block_eligible_pair_count=len(block["eligible_pair_ids"]))
                eligible_rows.append(record.copy())
                if pair_label is not None:
                    record.update(pair_label=pair_label, label=pair_label,
                                  sample_id=f"{pair_label}_d{record['direction']}")
                    selected_rows.append(record)
                    table_rows.append({"sample_id": record["sample_id"], "pair_id": record["pair_id"],
                                       "direction": record["direction"], "test_row_index": record["test_row_index"],
                                       "source_species": record["source_species"], "target_species": record["target_species"],
                                       "source_subfamily": record["source_subfamily"], "target_subfamily": record["target_subfamily"],
                                       "source_length": len(record["source"]), "target_length": len(record["target"]),
                                       "distance": record["distance"], "distance_stratum": record["distance_stratum"],
                                       "source_p53_score": record["source_p53"]["score"],
                                       "target_p53_score": record["target_p53"]["score"],
                                       "source_p53_strand": record["source_p53"]["strand"], "block_id": block_id})
        assert len(selected_rows) == 2 * self.count
        assert len({r["source_id"] for r in selected_rows}) == 2 * self.count, "Repeated source copy in paired panel"
        self.output.mkdir(parents=True, exist_ok=True)
        jsonl(self.output / "selected_pairs.jsonl", selected_rows)
        jsonl(self.output / "eligible_pairs.jsonl", eligible_rows)
        write_table(self.output / "panel_pairs.tsv", table_rows)
        write_table(self.output / "eligibility_audit.tsv", audit)
        selected_blocks = Counter(r["block_id"] for r in selected_rows[::2])
        species = Counter(r["source_species"] for r in selected_rows)
        all_species = {r["source_species"] for r in eligible_rows}
        family_pairs = Counter(" / ".join(sorted((r["source_subfamily"], r["target_subfamily"]))) for r in selected_rows[::2])
        eligible_family_pairs = Counter(" / ".join(sorted((r["source_subfamily"], r["target_subfamily"]))) for r in eligible_rows[::2])
        source_intervals = []
        for r in selected_rows:
            sign = -1 if r["source_p53"]["strand"] == "-" else 1
            bounds = sorted((sign * -r["source_p53"]["center"],
                             sign * (len(r["source"]) - 1 - r["source_p53"]["center"])))
            source_intervals.append(bounds)
        receipt = {
            "status": "exploratory_pilot_panel_fixed_before_inference",
            "test_directed_rows": len(rows), "test_unordered_pairs": len(audit),
            "sequence_crops_scanned": len(cache), "sequence_crops_with_p53": sum(bool(v["p53_hits"]) for v in cache.values()),
            "unordered_pairs_with_corresponding_p53": matching,
            "matching_zero_distance_pairs_excluded": zero_distance,
            "eligible_unordered_pairs": len(eligible), "eligible_directed_rows": len(eligible_rows),
            "selected_unordered_pairs": self.count, "selected_directed_rows": len(selected_rows),
            "seed": self.seed, "strata": stratum_records,
            "selection": f"Sort eligible unordered pairs by (distance,pair_id), split ranks into {self.strata} equal-count chunks, sample {self.count // self.strata} without replacement per chunk using NumPy default_rng(seed={self.seed})",
            "distance_stratum_boundary_ties": [stratum_records[i]["distance_max"] == stratum_records[i + 1]["distance_min"]
                                               for i in range(len(stratum_records) - 1)],
            "selected_source_species_counts": dict(sorted(species.items())),
            "eligible_species_missing_from_selected_panel": sorted(all_species - set(species)),
            "selected_unordered_subfamily_pairs": dict(sorted(family_pairs.items())),
            "eligible_unordered_subfamily_pairs": dict(sorted(eligible_family_pairs.items())),
            "selected_p53_strands": dict(Counter(r["source_p53"]["strand"] for r in selected_rows)),
            "source_length_min_max": [min(len(r["source"]) for r in selected_rows), max(len(r["source"]) for r in selected_rows)],
            "source_relative_coordinate_union_min_max": [min(x[0] for x in source_intervals), max(x[1] for x in source_intervals)],
            "source_relative_coordinate_intersection_min_max": [max(x[0] for x in source_intervals), min(x[1] for x in source_intervals)],
            "planned_source_substitutions": sum(3 * len(r["source"]) for r in selected_rows),
            "dependency_blocks": {
                "definition": "Connected components of existing source_group/target_group edges over the complete positive-distance p53-eligible cohort; both directions and all selected pairs in a component stay together",
                "eligible_groups": len(blocks.parent), "eligible_blocks": len(blocks.blocks),
                "selected_blocks": len(selected_blocks), "selected_pairs_per_block": dict(sorted(selected_blocks.items())),
                "all_blocks": blocks.blocks,
                "limitation": "These blocks preserve known related-group links but do not establish independence of all primate evolutionary histories"},
            "p53_model": P53, "p53_score_threshold_strictly_greater_than": self.scanner.models[P53]["threshold"],
            "p53_anchor_rule": "Highest minimum source/target PWM score among identical full 21-column alignment footprints and equal orientation; tie-break sum score, source start, strand",
            "reverse_anchor_rule": "Exact canonical source/target anchors swapped; never reselect the best hit in reverse",
            "partner_models": [name for name in sorted(self.scanner.models) if name.startswith("TEAD1.")],
            "partner_annotation": "Predicted matches using each frozen model's original threshold; not used for panel selection",
            "model_inputs": "Unchanged held-out observed sequence crops in TE orientation, without new genomic context or fixed-length transformation",
            "input_sha256": self.hashes | {str(PREVIOUS_SCRIPT.relative_to(ROOT)): sha256(PREVIOUS_SCRIPT)},
            "script_sha256": sha256(__file__),
            "software": {"python": platform.python_version(), "numpy": np.__version__},
            "command": " ".join(sys.argv),
            "output_sha256": {name: sha256(self.output / name) for name in ("selected_pairs.jsonl", "eligible_pairs.jsonl", "panel_pairs.tsv", "eligibility_audit.tsv")},
            "limitations": ["Exploratory settings are not a final test protocol", "Both p53 anchors are required; this cohort does not quantify p53 motif losses", "Strata are based on distance ranks, not fitted effects", "No species balancing or post-draw replacement was performed"]}
        (self.output / "panel_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: receipt[k] for k in ("eligible_unordered_pairs", "selected_unordered_pairs", "selected_directed_rows",
                                                "strata", "selected_source_species_counts", "eligible_species_missing_from_selected_panel",
                                                "selected_unordered_subfamily_pairs", "planned_source_substitutions")}, indent=2))
        print(json.dumps({"eligible_blocks": len(blocks.blocks), "selected_blocks": len(selected_blocks),
                          "selected_pairs_per_block": dict(sorted(selected_blocks.items()))}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--strata", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    AggregationPanelPreparer(args.output, args.count, args.strata, args.seed).run()

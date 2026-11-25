"""Reconstruct the completed benchmark's selection funnel without changing it.

This is a descriptive audit of stored decisions, not a new admission rule.
In particular, surviving an earlier gate does not certify a biological end.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path
from typing import ClassVar


def digest(path: Path) -> str:
    """Hash inputs so the audit identifies the exact historical decisions."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class SelectionAudit:
    """Separate sequence QC, orthology, coverage, review eligibility and admission."""

    sequence_failures: ClassVar[set[str]] = {
        "assembly_unknown_bases",
        "length_outside_predeclared_range",
        "missing_sequence",
        "not_allowlisted_terminal_LTR",
        "alternative_haplotype",
        "duplicate_annotation",
    }
    alignment_failures: ClassVar[set[str]] = {
        "partial_consensus_coverage_unresolved_end",
        "weak_consensus_homology",
    }
    columns: ClassVar[list[str]] = [
        "subfamily",
        "input",
        "sequence_qc",
        "resolved_orthology",
        "consensus_gate",
        "annotation_ends_within_2bp",
        "four_eligible_copies_per_locus",
        "review_completed",
        "accepted",
    ]

    def __init__(self, source: Path, output: Path):
        self.source, self.output = source, output

    def run(self) -> dict:
        with (self.source / "boundary_candidates.tsv").open() as handle:
            proposals = {
                r["copy_id"]: r for r in csv.DictReader(handle, delimiter="\t")
            }
        counts = defaultdict(Counter)
        eligible_groups = defaultdict(Counter)
        reasons = defaultdict(Counter)
        accepted_ids, seen = set(), set()
        for line in (self.source / "candidates.jsonl").open():
            row = json.loads(line)
            cid, family = row["copy_id"], row["subfamily"]
            if cid in seen:
                raise ValueError(f"Duplicate candidate: {cid}")
            seen.add(cid)
            flags = set(row["exclusion_reasons"])
            count = counts[family]
            count["input"] += 1
            reasons[family].update(flags)
            if not flags:
                count["accepted"] += 1
                accepted_ids.add(cid)
            # A recorded review can fail. Count review completion separately
            # from acceptance and from eligibility inferred below.
            count["review_completed"] += bool(row.get("boundary_review"))
            if flags & self.sequence_failures:
                continue
            count["sequence_qc"] += 1
            if "orthology_unresolved" in flags:
                continue
            count["resolved_orthology"] += 1
            if flags & self.alignment_failures:
                continue
            count["consensus_gate"] += 1
            proposal = proposals[cid]
            if (
                max(
                    int(proposal["annotation_5prime_missing"]),
                    int(proposal["annotation_3prime_missing"]),
                )
                > 2
            ):
                continue
            count["annotation_ends_within_2bp"] += 1
            eligible_groups[family][row["orthology_group"]] += 1

        for family, groups in eligible_groups.items():
            counts[family]["four_eligible_copies_per_locus"] = sum(
                n for n in groups.values() if n >= 4
            )
        # Reconcile against independently stored accepted records and audit.
        stored_ids = {
            json.loads(line)["copy_id"]
            for line in (self.source / "copies.jsonl").open()
        }
        recorded = json.loads((self.source / "data_audit.json").read_text())
        if accepted_ids != stored_ids or len(seen) != recorded["candidate_copies"]:
            raise ValueError("Candidate decisions disagree with stored dataset")
        if len(accepted_ids) != recorded["accepted_copies"]:
            raise ValueError("Accepted count disagrees with stored audit")

        rows = [
            {"subfamily": family, **{k: count[k] for k in self.columns[1:]}}
            for family, count in sorted(counts.items())
        ]
        totals = {k: sum(r[k] for r in rows) for k in self.columns[1:]}
        rows.append({"subfamily": "TOTAL", **totals})
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / "selection_funnel.tsv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.columns, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        receipt = {
            "status": "audit_only_no_readmission_or_retraining",
            "python": platform.python_version(),
            "source": str(self.source.resolve()),
            "totals": totals,
            "overlapping_exclusions_by_family": dict(reasons),
            "input_sha256": {
                name: digest(self.source / name)
                for name in [
                    "candidates.jsonl",
                    "copies.jsonl",
                    "boundary_candidates.tsv",
                    "data_audit.json",
                ]
            },
            "script_sha256": digest(Path(__file__)),
            "findings": [
                "Orthology is required before consensus/boundary inspection.",
                "Coverage counts aligned reference bases; internal deletions lower it.",
                "Automated review requires annotation ends within two consensus bases.",
                "Review requires at least four already-eligible copies per locus.",
                "Unreviewed is not equivalent to a confirmed biological defect.",
                "Earlier-stage survivors are not automatically valid training targets.",
            ],
        }
        (self.output / "selection_audit.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(SelectionAudit(args.source, args.output).run(), indent=2))

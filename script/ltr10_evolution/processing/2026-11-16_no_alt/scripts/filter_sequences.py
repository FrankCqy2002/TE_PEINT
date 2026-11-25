"""Exclude alternative-assembly LTR10 records from the known-base collection.

The representative policy is to retain non-alt assembly records. It does not
claim that every removed sequence has a matched, identical primary copy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

# Reuse the completed run's read-only integrity and output helpers. Pin this
# implementation in our receipt so an upstream code edit cannot go unnoticed.
HELPERS = (
    Path(__file__).resolve().parents[2]
    / "2026-11-16_acgt_only/scripts/filter_sequences.py"
)
spec = importlib.util.spec_from_file_location("ltr10_known_base_curation", HELPERS)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


class NonAlternativeCurator(helpers.KnownBaseCurator):
    """Filter whole records by assembly label, preserving other sequence variation."""

    def run(self) -> dict:
        provenance = self.verify_parent()
        policy = self.settings["policy"]
        if policy != {
            "excluded_chromosome_suffix": "_alt",
            "allowed_bases": "ACGT",
            "minimum_length": 200,
            "retain_other_contigs": True,
            "preserve_retained_records": True,
            "merge_or_sequence_deduplicate": False,
            "rebuild_tree_splits_pairs_or_train": False,
        }:
            raise ValueError("This run implements only the documented no-alt policy")
        signature = {
            "configuration_sha256": helpers.digest(self.path),
            "script_sha256": helpers.digest(Path(__file__)),
            "helper_sha256": helpers.digest(HELPERS),
            "parent_receipt_sha256": provenance["receipt_sha256"],
        }
        receipt_path = self.output / "receipt.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["signature"] != signature:
                raise ValueError("Changed inputs/code require a new processing version")
            for name, expected in receipt["outputs"].items():
                if helpers.digest(self.output / name) != expected:
                    raise ValueError(f"Output differs from receipt: {name}")
            return receipt["qc"]
        if self.output.exists() and any(self.output.iterdir()):
            raise ValueError("Refusing to overwrite unfinished output")

        lines = (self.source / "copies.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        if len({r["copy_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate copy identifiers")
        kept, excluded = [], []
        for line, row in zip(lines, rows):
            dna = row["sequence"]
            if set(dna) - set("ACGT") or row["unknown_base_count"]:
                raise ValueError("Parent must already contain only known DNA")
            if len(dna) != row["length"] or len(dna) < 200:
                raise ValueError("Unexpected sequence length")
            if hashlib.sha256(dna.encode()).hexdigest() != row["sequence_sha256"]:
                raise ValueError("Unexpected sequence content")
            if row["chromosome"].endswith(policy["excluded_chromosome_suffix"]):
                excluded.append(
                    {
                        key: row[key]
                        for key in ("copy_id", "species", "chromosome", "length")
                    }
                    | {"reason": "alternative_assembly_representation_excluded"}
                )
            else:
                kept.append((line, row))

        retained_ids = {r["copy_id"] for _, r in kept}
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "copies.jsonl").write_text(
            "".join(line + "\n" for line, _ in kept)
        )
        (self.output / "sequences.fa").write_text(
            "".join(f">{r['copy_id']}\n{r['sequence']}\n" for _, r in kept)
        )
        for name in ("segments.tsv", "exact_sequence_groups.tsv"):
            with (self.source / name).open() as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                fields = reader.fieldnames
                records = [r for r in reader if r["copy_id"] in retained_ids]
            if name == "exact_sequence_groups.tsv":
                sizes = Counter(r["sequence_group"] for r in records)
                for row in records:
                    row["group_size"] = sizes[row["sequence_group"]]
            helpers.save_table(self.output / name, records, fields)
        helpers.save_table(
            self.output / "exclusions.tsv",
            excluded,
            ["copy_id", "species", "chromosome", "length", "reason"],
        )
        before, after = (
            Counter(r["species"] for r in rows),
            Counter(r["species"] for _, r in kept),
        )
        helpers.save_table(
            self.output / "counts_by_species.tsv",
            [
                {
                    "species": s,
                    "parent_segments": before[s],
                    "excluded_alt_segments": before[s] - after[s],
                    "retained_segments": after[s],
                }
                for s in sorted(before)
            ],
            [
                "species",
                "parent_segments",
                "excluded_alt_segments",
                "retained_segments",
            ],
        )
        helpers.save_json(
            self.output / "source_manifest.json",
            {
                "parent_curation": provenance,
                "parent_source_manifest": str(self.source / "source_manifest.json"),
                "new_downloads": False,
                "genome_verification": "inherited unchanged strings from genome-verified ancestor collection",
            },
        )
        contract = json.loads((self.source / "training_contract.json").read_text())
        contract["alternative_regions"] = (
            "exclude_chromosome_names_ending_in_alt_keep_all_other_records"
        )
        contract["selection_is_matched_locus_deduplication"] = False
        helpers.save_json(self.output / "training_contract.json", contract)
        qc = {
            "parent_segments": len(rows),
            "excluded_alt_segments": len(excluded),
            "retained_segments": len(kept),
            "retained_species": len(after),
            "retained_non_ACGT_bases": 0,
            "retained_alt_segments": 0,
            "retained_sequence_and_metadata_unchanged": True,
            "matched_primary_counterparts_verified": False,
            "other_contigs_retained": True,
            "historical_artifacts_modified": False,
            "downstream_rebuilt": False,
        }
        helpers.save_json(self.output / "qc.json", qc)
        if self.verify_parent() != provenance:
            raise ValueError("Parent collection changed during filtering")
        helpers.save_json(
            receipt_path,
            {
                "status": "complete",
                "created_utc": datetime.now(UTC).isoformat(),
                "signature": signature,
                "qc": qc,
                "outputs": {
                    p.name: helpers.digest(p)
                    for p in sorted(self.output.iterdir())
                    if p.is_file()
                },
                "command": [sys.executable, *sys.argv],
                "software": {
                    "python": platform.python_version(),
                    "PyYAML": importlib.metadata.version("PyYAML"),
                },
            },
        )
        return qc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(NonAlternativeCurator(args.config).run(), indent=2))

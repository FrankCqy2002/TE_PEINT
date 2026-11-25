"""Version the curated LTR10 collection after excluding unknown-base records.

Run from the repository root. This is a strict subset of the independently
genome-verified parent collection: retained sequences and metadata are unchanged.
Completed tree, split, pair, feature and training artifacts remain historical.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import yaml


def digest(path: Path) -> str:
    """Fingerprint a file without loading the full file into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_table(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


class KnownBaseCurator:
    """Remove whole ambiguous records, preserving all retained DNA and locations."""

    def __init__(self, configuration: str):
        self.path = Path(configuration).resolve()
        self.settings = yaml.safe_load(self.path.read_text())
        self.source = Path(self.settings["input"])
        self.output = Path(self.settings["output"])

    def verify_parent(self) -> dict:
        """Verify the parent curation receipt before inheriting its provenance."""
        receipt = json.loads((self.source / "receipt.json").read_text())
        for name, expected in receipt["outputs"].items():
            if digest(self.source / name) != expected:
                raise ValueError(f"Parent artifact differs from receipt: {name}")
        return {
            "directory": str(self.source),
            "receipt_sha256": digest(self.source / "receipt.json"),
            "artifact_sha256": receipt["outputs"],
        }

    def run(self) -> dict:
        provenance = self.verify_parent()
        signature = {
            "configuration_sha256": digest(self.path),
            "script_sha256": digest(Path(__file__)),
            "parent_receipt_sha256": provenance["receipt_sha256"],
        }
        # Re-running verifies the finished dataset, rather than silently replacing it.
        receipt_path = self.output / "receipt.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["signature"] != signature:
                raise ValueError("Changed inputs or code require a new run directory")
            for name, expected in receipt["outputs"].items():
                if digest(self.output / name) != expected:
                    raise ValueError(f"Filtered artifact differs: {name}")
            return receipt["qc"]
        if self.output.exists() and any(self.output.iterdir()):
            raise ValueError("Refusing to overwrite an unfinished output directory")

        policy = self.settings["policy"]
        if policy != {
            "allowed_bases": "ACGT",
            "exclude_entire_record_with_unknown_base": True,
            "minimum_length": 200,
            "retain_alternative_regions": True,
            "preserve_coordinates_and_sequences": True,
            "merge_or_deduplicate_records": False,
            "rebuild_tree_splits_pairs_or_train": False,
        }:
            raise ValueError("This script implements only the recorded subset policy")
        lines = (self.source / "copies.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        if len({row["copy_id"] for row in rows}) != len(rows):
            raise ValueError("Parent collection contains duplicate identifiers")
        kept, excluded = [], []
        for line, row in zip(lines, rows):
            sequence = row["sequence"]
            if len(sequence) != row["length"] or len(sequence) < 200:
                raise ValueError("Unexpected parent sequence length")
            if hashlib.sha256(sequence.encode()).hexdigest() != row["sequence_sha256"]:
                raise ValueError("Parent sequence fingerprint mismatch")
            unknown = Counter(base for base in sequence if base not in "ACGT")
            if sum(unknown.values()) != row["unknown_base_count"]:
                raise ValueError("Parent unknown-base metadata mismatch")
            if unknown:
                excluded.append(
                    {
                        "copy_id": row["copy_id"],
                        "species": row["species"],
                        "length": len(sequence),
                        "unknown_bases": sum(unknown.values()),
                        "unknown_symbols": "".join(sorted(unknown)),
                        "reason": "observed_segment_contains_non_ACGT",
                    }
                )
            else:
                kept.append((line, row))

        retained_ids = {row["copy_id"] for _, row in kept}
        self.output.mkdir(parents=True, exist_ok=True)
        # Preserve JSON record bytes as well as sequence contents and coordinates.
        (self.output / "copies.jsonl").write_text(
            "".join(line + "\n" for line, _ in kept)
        )
        (self.output / "sequences.fa").write_text(
            "".join(f">{row['copy_id']}\n{row['sequence']}\n" for _, row in kept)
        )
        for name in ("segments.tsv", "exact_sequence_groups.tsv"):
            with (self.source / name).open() as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                fields = reader.fieldnames
                records = [row for row in reader if row["copy_id"] in retained_ids]
            if name == "exact_sequence_groups.tsv":
                sizes = Counter(row["sequence_group"] for row in records)
                for row in records:
                    row["group_size"] = sizes[row["sequence_group"]]
            save_table(self.output / name, records, fields)
        save_table(
            self.output / "exclusions.tsv",
            excluded,
            [
                "copy_id",
                "species",
                "length",
                "unknown_bases",
                "unknown_symbols",
                "reason",
            ],
        )
        before = Counter(row["species"] for row in rows)
        after = Counter(row["species"] for _, row in kept)
        save_table(
            self.output / "counts_by_species.tsv",
            [
                {
                    "species": name,
                    "parent_segments": before[name],
                    "excluded_unknown_segments": before[name] - after[name],
                    "retained_segments": after[name],
                }
                for name in sorted(before)
            ],
            [
                "species",
                "parent_segments",
                "excluded_unknown_segments",
                "retained_segments",
            ],
        )
        save_json(
            self.output / "source_manifest.json",
            {
                "parent_curation": provenance,
                "genome_download_manifest": str(self.source / "source_manifest.json"),
                "new_downloads": False,
                "genome_verification": "inherited unchanged strings from verified parent",
            },
        )
        save_json(
            self.output / "training_contract.json",
            {
                "sequence_unit": "original_annotated_segment_at_least_200_bases",
                "allowed_bases": "ACGT",
                "prediction_objective": "observed_region_given_source_interval_distance_and_target_length",
                "biological_ends_are_known": False,
                "native_genomic_flanks_used": False,
                "alternative_regions": "retained_with_original_flags",
                "status": "curated_subset_only_no_new_tree_splits_pairs_or_training",
                "next_preparation": "version downstream artifacts against this cohort before another fit",
                "historical_artifacts": "remain attached to their original 15615-record dataset",
            },
        )
        alternate = sum(
            "alternative_or_patch_contig" in row["flags"] for _, row in kept
        )
        qc = {
            "parent_segments": len(rows),
            "excluded_segments": len(excluded),
            "retained_segments": len(kept),
            "retained_species": len(after),
            "retained_non_ACGT_bases": 0,
            "retained_alternative_or_patch_segments": alternate,
            "removed_unknown_bases": sum(row["unknown_bases"] for row in excluded),
            "retained_sequence_and_metadata_unchanged": True,
            "historical_artifacts_modified": False,
            "downstream_rebuilt": False,
        }
        save_json(self.output / "qc.json", qc)
        # Parent read-back guards against accidentally changing historical inputs.
        if self.verify_parent() != provenance:
            raise ValueError("Parent curation changed during filtering")
        outputs = {
            p.name: digest(p) for p in sorted(self.output.iterdir()) if p.is_file()
        }
        save_json(
            receipt_path,
            {
                "status": "complete",
                "created_utc": datetime.now(UTC).isoformat(),
                "signature": signature,
                "outputs": outputs,
                "qc": qc,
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
    print(json.dumps(KnownBaseCurator(args.config).run(), indent=2))

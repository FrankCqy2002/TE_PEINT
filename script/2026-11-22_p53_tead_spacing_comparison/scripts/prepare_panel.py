#!/usr/bin/env python3
"""Prepare natural source DNA for two exploratory spacing comparisons.

The model reference is the unchanged source itself (y=x). No observed paired
target, alignment, pair distance, or neural-model output determines eligibility.
Training target strings are read only to audit previous exposure to the DNA.

The first cohort includes every eligible, previously unmatched validation
LTR10C source carrying three frozen catalogue features around the same p53
anchor. The second includes every available natural +63-bp TEAD example around
an anchor that also supports the focal +80..85-bp TEAD feature. The +63 spacing
is a prespecified follow-up to the annotation-only feasibility inventory; it is
not a newly discovered feature or an established neutral control.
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
SCANNER_SCRIPT = ROOT / "tests/2026-11-20_p53_categorical_jacobian/scripts/select_pairs.py"
sys.path.insert(0, str(SCANNER_SCRIPT.parent))
from select_pairs import MotifScanner, P53, sha256, tsv

TEAD = "TEAD1.H14CORE.2.S.C"
ZNF516 = "ZN516.H14CORE.0.S.C"
FEATURES = {
    "focal_80_85": {"feature_id": "U00832", "model": TEAD, "low": 80, "high": 85},
    "tead_89_93": {"feature_id": "U00833", "model": TEAD, "low": 89, "high": 93},
    "znf516_198_204": {"feature_id": "U01579", "model": ZNF516, "low": 198, "high": 204},
    "tead_63": {"feature_id": None, "model": TEAD, "low": 63, "high": 63},
}
COHORT_FEATURES = {
    "validation_triples": ("focal_80_85", "tead_89_93", "znf516_198_204"),
    "native_63": ("focal_80_85", "tead_63"),
}


def dna_hash(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def overlap_bp(first, second):
    return max(0, min(first["end"], second["end"]) - max(first["start"], second["start"]))


class ComparativePanelPreparer:
    """Audit frozen inputs and select all qualifying natural source contexts."""

    def __init__(self, output):
        self.output = Path(output)
        self.split = ROOT / "data/ltr10_evolution/processed/2026-11-16_branch_split"
        self.copies_path = ROOT / "data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl"
        self.models_path = ROOT / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json"
        self.features_path = self.models_path.with_name("features.tsv")
        self.scanner = MotifScanner(self.models_path)
        self.hashes, self.scan_cache = {}, {}

    def load_inputs(self):
        """Verify original crop inputs and the reused feature definitions."""
        receipt_path = self.split / "split_receipt.json"
        receipt = json.loads(receipt_path.read_text())
        expected = receipt["input_sha256"] | receipt["output_sha256"]
        paths = [self.copies_path, self.models_path, self.features_path,
                 SCANNER_SCRIPT, receipt_path,
                 *(self.split / f"{fold}_pairs.tsv" for fold in ("train", "validation", "test"))]
        for path in paths:
            key, digest = str(path.relative_to(ROOT)), sha256(path)
            if key in expected and expected[key] != digest:
                raise ValueError(f"Frozen input has changed: {path}")
            self.hashes[key] = digest
        catalogue = {r["feature_id"]: r for r in tsv(self.features_path)}
        for definition in FEATURES.values():
            if definition["feature_id"] is None:
                continue
            original = catalogue[definition["feature_id"]]
            assert original["motif_name"] == definition["model"]
            assert original["orientation"] == "direct"
            assert int(original["window_start_bp"]) == definition["low"]
            assert int(original["window_end_bp"]) == definition["high"]
        self.copies = {r["copy_id"]: r for r in map(json.loads, self.copies_path.read_text().splitlines())}
        self.rows = {fold: tsv(self.split / f"{fold}_pairs.tsv") for fold in ("train", "validation", "test")}
        self.training_hashes = {role: Counter() for role in ("source", "target")}
        for row in self.rows["train"]:
            for role in self.training_hashes:
                self.training_hashes[role][dna_hash(self.crop(row, role))] += 1

    def crop(self, row, role="source"):
        """Recover exactly the original model crop, with no added flanks."""
        sequence = self.copies[row[f"{role}_id"]]["sequence"]
        start, end = int(row[f"{role}_start"]), int(row[f"{role}_end"])
        if not 0 <= start < end <= len(sequence):
            raise ValueError("Invalid frozen crop coordinates")
        result = sequence[start:end]
        if set(result) - set("ACGT"):
            raise ValueError("Frozen source crop contains unknown bases")
        return result

    def annotate(self, sequence):
        """Enumerate anchors using only frozen PWM scores and coordinates.

        Direct partner orientation means its hit has the same strand as p53.
        Saved model center offsets determine spacing; geometric midpoints are
        unsuitable for the even-width, 10-base ZNF516 model.
        """
        digest = dna_hash(sequence)
        if digest in self.scan_cache:
            return self.scan_cache[digest]
        hits = {P53: self.scanner.scan(sequence, P53)}
        if hits[P53]:
            hits.update({name: self.scanner.scan(sequence, name) for name in (TEAD, ZNF516)})
        anchors, native63_overlap_only = [], False
        for p53 in hits[P53]:
            sign = 1 if p53["strand"] == "+" else -1
            available = {}
            for name, definition in FEATURES.items():
                passing = []
                for hit in hits[definition["model"]]:
                    distance = sign * (hit["center"] - p53["center"])
                    if (hit["strand"] == p53["strand"] and not overlap_bp(p53, hit)
                            and definition["low"] <= distance <= definition["high"]):
                        passing.append({**hit, "name": name, "feature_id": definition["feature_id"],
                                        "spacing_bp": distance, "source_pwm_score": hit["score"],
                                        "p53overlap": False, "relative_strand": "+"})
                if passing:
                    available[name] = passing
            # Jointly select focal/native63 hits: a center difference of17 or18
            # would still overlap two 19-base footprints. Do not silently use
            # those as a nonoverlapping comparison.
            native_pairs = [(f, t) for f in available.get("focal_80_85", [])
                            for t in available.get("tead_63", []) if not overlap_bp(f, t)]
            if "focal_80_85" in available and "tead_63" in available and not native_pairs:
                native63_overlap_only = True
            for requested, required in COHORT_FEATURES.items():
                if not all(name in available for name in required):
                    continue
                if requested == "native_63" and not native_pairs:
                    continue
                # Position, not the model's response, resolves partner ties.
                by_feature = {name: min(hits_for_feature, key=lambda h: (h["start"], h["end"], h["strand"]))
                              for name, hits_for_feature in available.items()}
                if requested == "native_63":
                    focal, native = min(native_pairs, key=lambda pair: (pair[0]["start"], pair[1]["start"],
                                                                        pair[0]["strand"], pair[1]["strand"]))
                    by_feature["focal_80_85"], by_feature["tead_63"] = focal, native
                elif "tead_63" in by_feature and overlap_bp(by_feature["focal_80_85"], by_feature["tead_63"]):
                    del by_feature["tead_63"]
                qualifying = [cohort for cohort, names in COHORT_FEATURES.items()
                              if all(name in by_feature for name in names)]
                anchors.append({"source_p53": p53, "features": by_feature, "qualifying": qualifying})
        self.scan_cache[digest] = {"anchors": anchors, "hits": hits,
                                   "native63_overlap_only_anchor_present": native63_overlap_only}
        return self.scan_cache[digest]

    @staticmethod
    def anchor_order(anchor):
        """Strongest eligible p53, then partner positions, then p53 position."""
        partners = tuple(anchor["features"][name]["start"] if name in anchor["features"] else float("inf")
                         for name in FEATURES)
        p53 = anchor["source_p53"]
        return (-p53["score"], partners, p53["start"], p53["strand"])

    def candidates(self):
        """Retain all source provenance rows before global deduplication."""
        candidates = {cohort: [] for cohort in COHORT_FEATURES}
        for fold, rows in self.rows.items():
            for index, row in enumerate(rows):
                if row["source_subfamily"] != "LTR10C":
                    continue
                source = self.crop(row)
                annotation = self.annotate(source)
                if not annotation["anchors"]:
                    continue
                digest, rc_digest = dna_hash(source), dna_hash(reverse_complement(source))
                exact = {role: counts[digest] for role, counts in self.training_hashes.items()}
                rc = {role: counts[rc_digest] for role, counts in self.training_hashes.items()}
                metadata = {
                    "fold": fold, "origin_row_index": index,
                    "source_id": row["source_id"], "source_start": int(row["source_start"]),
                    "source_end": int(row["source_end"]), "source_group": row["source_group"],
                    "source_species": row["source_species"], "source_subfamily": row["source_subfamily"],
                    "source": source, "sequence_sha256": digest, "reverse_complement_sha256": rc_digest,
                    "training_exact_match": sum(exact.values()) > 0,
                    "training_rc_match": sum(rc.values()) > 0,
                    "training_exact_match_counts_by_role": exact, "training_rc_match_counts_by_role": rc,
                }
                for cohort in candidates:
                    if cohort == "validation_triples" and (fold != "validation" or sum(exact.values()) or sum(rc.values())):
                        continue
                    eligible = [a for a in annotation["anchors"] if cohort in a["qualifying"]]
                    if eligible:
                        chosen = min(eligible, key=self.anchor_order)
                        candidates[cohort].append({**metadata, "source_p53": chosen["source_p53"],
                                                  "features": list(chosen["features"].values()),
                                                  "anchor_qualifying_cohorts": chosen["qualifying"],
                                                  "source_p53_hits": annotation["hits"][P53]})
        return candidates

    @staticmethod
    def provenance_order(record):
        """Prefer unmatched validation, then training, then exposed validation."""
        unmatched = not record["training_exact_match"] and not record["training_rc_match"]
        rank = 0 if record["fold"] == "validation" and unmatched else {
            "train": 1, "validation": 2, "test": 3}[record["fold"]]
        return (rank, record["origin_row_index"], record["source_id"], record["sequence_sha256"])

    @staticmethod
    def compact_provenance(record):
        return {key: record[key] for key in ("fold", "origin_row_index", "source_id", "source_start", "source_end",
                                           "source_group", "source_species", "training_exact_match", "training_rc_match")}

    def select(self, candidates):
        """Include both complete cohorts while preventing repeated DNA/copies."""
        selected, by_dna, by_copy, duplicates = [], {}, {}, []
        # Preserve every main-cohort example first. A duplicate second-cohort
        # context can be merged only when its retained anchor supports it.
        for cohort in COHORT_FEATURES:
            for candidate in sorted(candidates[cohort], key=self.provenance_order):
                digest, copy_id = candidate["sequence_sha256"], candidate["source_id"]
                if digest in by_dna:
                    retained = by_dna[digest]
                    anchor_ok = cohort in retained["anchor_qualifying_cohorts"]
                    if anchor_ok and cohort not in retained["cohorts"]:
                        retained["cohorts"].append(cohort)
                    provenance = self.compact_provenance(candidate)
                    if provenance not in retained["equivalent_source_provenance"]:
                        retained["equivalent_source_provenance"].append(provenance)
                    duplicates.append({"cohort": cohort, "reason": "exact_DNA_duplicate" if anchor_ok else "same_DNA_anchor_conflict",
                                       "retained_sample_id": retained["sample_id"], **provenance})
                    continue
                if copy_id in by_copy:
                    duplicates.append({"cohort": cohort, "reason": "same_copy_different_crop",
                                       "retained_sample_id": by_copy[copy_id]["sample_id"], **self.compact_provenance(candidate)})
                    continue
                record = {**candidate, "sample_id": f"cmp_{len(selected) + 1:03d}", "cohorts": [cohort],
                          "equivalent_source_provenance": [self.compact_provenance(candidate)]}
                named = {f["name"]: f for f in record["features"]}
                record["feature_overlap_bp"] = {
                    first + "__" + second: overlap_bp(named[first], named[second])
                    for i, first in enumerate(named) for second in list(named)[i + 1:]}
                selected.append(record)
                by_dna[digest], by_copy[copy_id] = record, record
        return selected, duplicates

    @staticmethod
    def describe(records):
        """Describe counts without equating related sources with replicates."""
        return {
            "sources": len(records), "unique_DNA": len({r["sequence_sha256"] for r in records}),
            "unique_copy_ids": len({r["source_id"] for r in records}),
            "source_groups": len({r["source_group"] for r in records}),
            "group_counts": dict(Counter(r["source_group"] for r in records)),
            "fold_counts": dict(Counter(r["fold"] for r in records)),
            "species_counts": dict(Counter(r["source_species"] for r in records)),
            "exact_training_matches": sum(r["training_exact_match"] for r in records),
            "RC_training_matches": sum(r["training_rc_match"] for r in records),
            "length_range": [min(len(r["source"]) for r in records), max(len(r["source"]) for r in records)] if records else None,
        }

    def validate(self, records):
        """Check original DNA, fixed geometry, and exact motif score witnesses."""
        assert len(records) == len({r["sequence_sha256"] for r in records})
        assert len(records) == len({r["source_id"] for r in records})
        for record in records:
            assert record["source"] == self.crop(self.rows[record["fold"]][record["origin_row_index"]])
            p53 = record["source_p53"]
            assert record["source"][p53["start"]:p53["end"]] == p53["word"]
            named = {f["name"]: f for f in record["features"]}
            for cohort in record["cohorts"]:
                assert all(name in named for name in COHORT_FEATURES[cohort])
            if "validation_triples" in record["cohorts"]:
                assert record["fold"] == "validation"
                assert not record["training_exact_match"] and not record["training_rc_match"]
            if "native_63" in record["cohorts"]:
                assert overlap_bp(named["focal_80_85"], named["tead_63"]) == 0
            for feature in named.values():
                assert feature["strand"] == p53["strand"]
                assert not overlap_bp(p53, feature)
                assert record["source"][feature["start"]:feature["end"]] == feature["word"]
                assert feature["score"] > feature["threshold"]
                expected = (feature["center"] - p53["center"]) * (1 if p53["strand"] == "+" else -1)
                assert feature["spacing_bp"] == expected

    def run(self):
        self.load_inputs()
        candidates = self.candidates()
        selected, duplicates = self.select(candidates)
        self.validate(selected)
        self.output.mkdir(parents=True, exist_ok=True)
        manifest = self.output / "source_manifest.jsonl"
        with manifest.open("w") as handle:
            for record in selected:
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        flat = []
        for record in selected:
            for feature in record["features"]:
                flat.append({key: record[key] for key in ("sample_id", "fold", "origin_row_index", "source_id",
                            "source_start", "source_end", "source_species", "source_subfamily", "source_group",
                            "training_exact_match", "training_rc_match")} |
                            {"cohorts": ",".join(record["cohorts"]), "source_length": len(record["source"]),
                             "p53_start": record["source_p53"]["start"], "p53_end": record["source_p53"]["end"],
                             "p53_center": record["source_p53"]["center"], "p53_score": record["source_p53"]["score"]} |
                            {key: feature[key] for key in ("name", "feature_id", "model", "start", "end", "center",
                                                          "strand", "word", "score", "threshold", "spacing_bp", "p53overlap")})
        with (self.output / "source_features.tsv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(flat)
        receipt = {
            "status": "source_only_comparative_panel_prepared_before_neural_outputs",
            "reference_sequence": "Unchanged natural source itself, y=x",
            "observed_paired_target_used_for_eligibility_or_reference": False,
            "alignment_or_pair_distance_used_for_selection": False,
            "training_target_crops_read_for_exposure_audit_only": True,
            "selection_randomness": "None; all qualifying sources included after explicit global DNA/copy deduplication",
            "anchor_rule": "Strongest p53 score among anchors satisfying the cohort, then feature-start tuple in definition order, p53 start, p53 strand",
            "partner_rule": "Smallest original-source start, end, strand among passing same-strand hits in each fixed inclusive spacing window",
            "source_provenance_priority": ["validation_without_exact_or_RC_training_match", "train", "exposed_validation", "test"],
            "main_cohort_priority": "validation_triples first; shared DNA enters native_63 only if the same frozen anchor supports it",
            "feature_definitions": FEATURES,
            "motif_models": {name: {key: self.scanner.models[name][key] for key in ("width", "center", "threshold")}
                             for name in (P53, TEAD, ZNF516)},
            "motif_threshold_comparison": "strictly_greater_than",
            "coordinates": "0-based half-open, relative to original frozen source crop; signed center spacing follows p53 strand",
            "before_deduplication": {cohort: self.describe(rows) for cohort, rows in candidates.items()},
            "selected": self.describe(selected),
            "selected_cohorts": {cohort: self.describe([r for r in selected if cohort in r["cohorts"]]) for cohort in COHORT_FEATURES},
            "feature_counts": dict(Counter(f["name"] for r in selected for f in r["features"])),
            "feature_overlap_bp_counts": {key: dict(Counter(r["feature_overlap_bp"][key] for r in selected if key in r["feature_overlap_bp"]))
                                          for key in sorted({k for r in selected for k in r["feature_overlap_bp"]})},
            "duplicate_reason_counts": dict(Counter(r["reason"] for r in duplicates)),
            "duplicate_exclusions_or_merged_provenance": duplicates,
            "unique_scanned_DNA_with_native63_anchor_excluded_for_footprint_overlap": sum(
                a["native63_overlap_only_anchor_present"] for a in self.scan_cache.values()),
            "input_sha256": self.hashes, "script_sha256": sha256(__file__),
            "software": {"python": platform.python_version(), "numpy": np.__version__},
            "command": " ".join(sys.argv),
            "output_sha256": {name: sha256(self.output / name) for name in ("source_manifest.jsonl", "source_features.tsv")},
            "limitations": [
                "This is annotation-defined exploratory comparison, not evidence that any alternative is neutral",
                "U00832 and U00833 can be overlapping calls at the same local DNA; overlap is recorded explicitly",
                "ZNF516 has a 10-base footprint whereas TEAD has 19; score comparisons must account for width",
                "Natural +63-bp examples were identified in an annotation-only inventory and are not a frozen discovery-catalogue feature",
                "Absence of exact/RC training matches does not remove close relatives or shared sequence ancestry",
                "Related source groups and repeated species are not independent biological replicates",
                "Original LTR10C feature discovery used human data; this panel retains that ascertainment",
                "All coordinates remain observed cropped coordinates; no complete biological LTR endpoint is inferred",
            ],
        }
        (self.output / "panel_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"selected": receipt["selected"], "cohorts": receipt["selected_cohorts"],
                          "duplicate_reasons": receipt["duplicate_reason_counts"],
                          "manifest_sha256": receipt["output_sha256"]["source_manifest.jsonl"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    ComparativePanelPreparer(args.output).run()

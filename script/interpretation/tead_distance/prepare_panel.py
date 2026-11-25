#!/usr/bin/env python3
"""Prepare natural SOURCE-ONLY p53/TEAD sequences for a distance-response pilot.

The inference reference is the source itself (y=x). No observed paired target,
alignment, or recorded pair distance enters eligibility or panel selection.
Training-target crops are read ONLY to audit prior exposure to the selected DNA.
All motif thresholds and source crops are reused without fitting or extension.
"""
from __future__ import annotations

import argparse
from collections import Counter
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

TEAD = "TEAD1.H14CORE.0.PSM.A"
SECONDARY_TEAD = "TEAD1.H14CORE.2.S.C"


def dna_hash(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def disjoint(first, second):
    return first["end"] <= second["start"] or second["end"] <= first["start"]


class SourcePanelPreparer:
    """Select fixed natural inputs, then audit their training exposure."""

    def __init__(self, output, seed=17, per_fold=8):
        self.output, self.seed, self.per_fold = Path(output), int(seed), int(per_fold)
        if per_fold < 1:
            raise ValueError("per_fold must be positive")
        self.split = ROOT / "data/ltr10_evolution/processed/2026-11-16_branch_split"
        self.copies_path = ROOT / "data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl"
        self.models_path = ROOT / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json"
        self.scanner = MotifScanner(self.models_path)
        self.rng = np.random.default_rng(seed)
        self.hashes, self.scan_cache = {}, {}

    def load_inputs(self):
        """Verify frozen copies/pair manifests using their original receipt."""
        receipt_path = self.split / "split_receipt.json"
        receipt = json.loads(receipt_path.read_text())
        expected = receipt["input_sha256"] | receipt["output_sha256"]
        paths = [self.copies_path, self.models_path, receipt_path, SCANNER_SCRIPT,
                 *(self.split / f"{fold}_pairs.tsv" for fold in ("train", "validation", "test"))]
        for path in paths:
            key, digest = str(path.relative_to(ROOT)), sha256(path)
            if key in expected and expected[key] != digest:
                raise ValueError(f"Frozen input has changed: {path}")
            self.hashes[key] = digest
        self.copies = {r["copy_id"]: r for r in map(json.loads, self.copies_path.read_text().splitlines())}
        self.rows = {fold: tsv(self.split / f"{fold}_pairs.tsv") for fold in ("train", "validation", "test")}
        # These hashes are an exposure audit only; no training target is saved
        # in the source manifest or used to choose a motif/reference endpoint.
        self.training_hashes = {role: Counter() for role in ("source", "target")}
        for row in self.rows["train"]:
            for role in self.training_hashes:
                self.training_hashes[role][dna_hash(self.crop(row, role))] += 1

    def crop(self, row, role="source"):
        sequence = self.copies[row[f"{role}_id"]]["sequence"]
        start, end = int(row[f"{role}_start"]), int(row[f"{role}_end"])
        if not 0 <= start < end <= len(sequence):
            raise ValueError("Invalid frozen observed crop")
        result = sequence[start:end]
        if set(result) - set("ACGT"):
            raise ValueError("Expected the frozen known-DNA dataset")
        return result

    def annotate(self, sequence):
        """Fix a source p53 and a uniformly chosen TEAD before selecting rows.

        A per-DNA seed makes duplicate DNA receive the same focal motif choice,
        independent of its fold, copy label, or number of repeated rows.
        """
        digest = dna_hash(sequence)
        if digest not in self.scan_cache:
            p53_hits = self.scanner.scan(sequence, P53)
            tead_hits = self.scanner.scan(sequence, TEAD)
            permitting = [p for p in p53_hits if any(disjoint(p, t) for t in tead_hits)]
            if not permitting:
                self.scan_cache[digest] = None
            else:
                # Scanner order is descending score, then start and strand.
                p53 = permitting[0]
                partners = [t for t in tead_hits if disjoint(p53, t)]
                sequence_seed = int.from_bytes(hashlib.sha256(f"{self.seed}:{digest}".encode()).digest()[:8], "big")
                rng = np.random.default_rng(sequence_seed)
                partner_index = int(rng.integers(len(partners)))
                tead = partners[partner_index]
                secondary_hits = self.scanner.scan(sequence, SECONDARY_TEAD)
                # The mirrored 21-bp window is equally far from TEAD as p53,
                # but on its other side. It may be unavailable in a fragment.
                center = 2 * tead["center"] - p53["center"]
                control = {"start": center - 10, "end": center + 11, "center": center}
                reason = None
                if control["start"] < 0 or control["end"] > len(sequence):
                    reason = "outside_observed_source"
                elif any(not disjoint(control, hit) for hit in p53_hits):
                    reason = "overlaps_predicted_p53_hit"
                elif any(not disjoint(control, hit) for hit in tead_hits + secondary_hits):
                    reason = "overlaps_predicted_TEAD_hit"
                sign = 1 if p53["strand"] == "+" else -1
                self.scan_cache[digest] = {
                    "source_p53": p53, "source_tead": tead,
                    "source_p53_hits": p53_hits, "source_tead_hits": tead_hits,
                    "source_secondary_tead_hits": secondary_hits,
                    "spacing_bp": sign * (tead["center"] - p53["center"]),
                    "relative_strand": "+" if tead["strand"] == p53["strand"] else "-",
                    "p53_before_tead_in_reference": p53["center"] < tead["center"],
                    "tead_choice_eligible_hits": len(partners), "tead_choice_index": partner_index,
                    "tead_choice_seed": sequence_seed,
                    "control_window": control if reason is None else None,
                    "control_unavailable_reason": reason,
                }
        return self.scan_cache[digest]

    def candidates(self, fold):
        candidates, seen, eligible_row_count = [], set(), 0
        for index, row in enumerate(self.rows[fold]):
            sequence = self.crop(row)
            annotation = self.annotate(sequence)
            if annotation is None:
                continue
            eligible_row_count += 1
            digest = dna_hash(sequence)
            if digest in seen:
                continue
            seen.add(digest)
            rc_digest = dna_hash(reverse_complement(sequence))
            exact_counts = {role: values[digest] for role, values in self.training_hashes.items()}
            rc_counts = {role: values[rc_digest] for role, values in self.training_hashes.items()}
            record = {
                "fold": fold, "source_id": row["source_id"], "source": sequence,
                "source_start": int(row["source_start"]), "source_end": int(row["source_end"]),
                "origin_row_index": index, "source_species": row["source_species"],
                "source_subfamily": row["source_subfamily"], "source_group": row["source_group"],
                "sequence_sha256": digest, "reverse_complement_sha256": rc_digest,
                "training_exact_match": sum(exact_counts.values()) > 0,
                "training_rc_match": sum(rc_counts.values()) > 0,
                "training_exact_match_counts_by_role": exact_counts,
                "training_rc_match_counts_by_role": rc_counts,
                **annotation,
            }
            candidates.append(record)
        return candidates, eligible_row_count

    def diverse_sample(self, candidates, forced):
        """Balance four signed-spacing rank strata without looking at outputs."""
        ordered = sorted(candidates, key=lambda r: (r["spacing_bp"], r["sequence_sha256"]))
        chunks = np.array_split(np.arange(len(ordered)), min(4, self.per_fold))
        strata, lookup = [], {}
        for ordinal, indices in enumerate(chunks, 1):
            records = [ordered[int(i)] for i in indices]
            for record in records:
                lookup[record["sequence_sha256"]] = ordinal
            strata.append({"stratum": ordinal, "records": records,
                           "spacing_min": min(r["spacing_bp"] for r in records),
                           "spacing_max": max(r["spacing_bp"] for r in records)})
        selected = list(forced)
        used_hashes = {r["sequence_sha256"] for r in selected}
        used_ids = {r["source_id"] for r in selected}
        while len(selected) < self.per_fold:
            counts = Counter(lookup[r["sequence_sha256"]] for r in selected)
            found = False
            for stratum in sorted(strata, key=lambda s: (counts[s["stratum"]], s["stratum"])):
                available = [r for r in stratum["records"] if r["sequence_sha256"] not in used_hashes and r["source_id"] not in used_ids]
                if not available:
                    continue
                choice = available[int(self.rng.integers(len(available)))]
                selected.append(choice)
                used_hashes.add(choice["sequence_sha256"])
                used_ids.add(choice["source_id"])
                found = True
                break
            if not found:
                raise ValueError("Not enough distinct source copies/DNA to fill the panel")
        for record in selected:
            record["selection_stratum"] = lookup[record["sequence_sha256"]]
            record["forced_LTR10F_training_example"] = record in forced and record["fold"] == "train"
        summary = [{"stratum": s["stratum"], "eligible_sources": len(s["records"]),
                    "spacing_min": s["spacing_min"], "spacing_max": s["spacing_max"],
                    "selected_sources": sum(lookup[r["sequence_sha256"]] == s["stratum"] for r in selected)} for s in strata]
        return sorted(selected, key=lambda r: (r["spacing_bp"], r["sequence_sha256"])), summary

    def run(self):
        self.load_inputs()
        selected, summaries, eligible_all = [], {}, {}
        used_hashes, used_ids = set(), set()
        for fold in ("train", "validation", "test"):
            candidates, eligible_rows = self.candidates(fold)
            eligible_all[fold] = candidates
            available = [r for r in candidates if r["sequence_sha256"] not in used_hashes and r["source_id"] not in used_ids]
            unseen = [r for r in available if not r["training_exact_match"] and not r["training_rc_match"]]
            forced, fallback = [], False
            if fold == "train":
                f_candidates = [r for r in available if r["source_subfamily"] == "LTR10F"]
                if len(f_candidates) <= 2:
                    forced = f_candidates
                else:
                    forced = [f_candidates[int(i)] for i in self.rng.choice(len(f_candidates), 2, replace=False)]
            if fold == "validation":
                if len(unseen) >= self.per_fold:
                    pool = unseen
                else:
                    # Report fallback explicitly rather than quietly exhausting
                    # the unmatched pool or pretending these are novel sequences.
                    pool, forced, fallback = available, unseen, True
            else:
                pool = available
            if len(pool) < self.per_fold:
                raise ValueError(f"Only {len(pool)} eligible distinct {fold} sources")
            chosen, strata = self.diverse_sample(pool, forced)
            for record in chosen:
                record["sample_id"] = f"source_{len(selected) + 1:03d}"
                selected.append(record)
                used_hashes.add(record["sequence_sha256"])
                used_ids.add(record["source_id"])
            summaries[fold] = {
                "frozen_source_rows": len(self.rows[fold]), "eligible_source_rows_before_DNA_deduplication": eligible_rows,
                "eligible_unique_source_DNA": len(candidates),
                "eligible_unique_source_DNA_subfamilies": dict(Counter(r["source_subfamily"] for r in candidates)),
                "available_after_cross_panel_copy_and_DNA_exclusions": len(available),
                "available_without_exact_or_RC_training_match": len(unseen),
                "selection_pool_size": len(pool), "validation_training_match_fallback_required": fallback,
                "selection_spacing_strata": strata,
                "selected_count": len(chosen),
                "selected_subfamilies": dict(Counter(r["source_subfamily"] for r in chosen)),
                "selected_exact_training_matches": sum(r["training_exact_match"] for r in chosen),
                "selected_RC_training_matches": sum(r["training_rc_match"] for r in chosen),
                "selected_mirrored_controls_available": sum(r["control_window"] is not None for r in chosen),
            }
        if len(selected) != 3 * self.per_fold or len(used_hashes) != len(selected) or len(used_ids) != len(selected):
            raise AssertionError("Panel is not unique by DNA and source copy ID")
        for record in selected:
            assert record["source"] == self.crop(self.rows[record["fold"]][record["origin_row_index"]])
            assert disjoint(record["source_p53"], record["source_tead"])
            for key in ("source_p53", "source_tead"):
                h = record[key]
                assert record["source"][h["start"]:h["end"]] == h["word"]
        self.output.mkdir(parents=True, exist_ok=True)
        manifest = self.output / "source_manifest.jsonl"
        with manifest.open("w") as handle:
            for record in selected:
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        import csv
        flat = []
        for record in selected:
            flat.append({key: record[key] for key in ("sample_id", "fold", "source_id", "origin_row_index", "source_species",
                         "source_subfamily", "source_start", "source_end", "spacing_bp", "relative_strand",
                         "p53_before_tead_in_reference", "training_exact_match", "training_rc_match", "selection_stratum")} |
                        {"source_length": len(record["source"]), "p53_score": record["source_p53"]["score"],
                         "tead_score": record["source_tead"]["score"], "control_available": record["control_window"] is not None})
        with (self.output / "source_panel.tsv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(flat)
        receipt = {
            "status": "source_only_exploratory_panel_prepared_before_model_outputs",
            "reference_sequence": "y=x; natural source DNA itself",
            "observed_paired_target_used_for_eligibility_or_model_reference": False,
            "pair_distance_or_alignment_used_for_selection": False,
            "training_target_crops_read_for_exposure_audit_only": True,
            "seed": self.seed, "sources_per_fold": self.per_fold, "total_selected_sources": len(selected),
            "focal_p53_rule": "Strongest source p53 hit permitting a nonoverlapping primary TEAD1 hit; ties use scanner start/strand order",
            "focal_TEAD_rule": "Uniform among nonoverlapping source hits, with deterministic per-DNA seed derived from seed17 and DNA SHA256, fixed before cohort selection",
            "panel_selection": "Unique DNA per fold keeps first frozen source row; reserve up to two eligible LTR10F training sources; prefer validation DNA without exact/RC training exposure; balance four signed-spacing rank strata without altering sequences",
            "cross_panel_uniqueness": "Exact DNA SHA256 and source copy ID; RC exposure is audited separately",
            "validation_preference": "Use only no-exact/no-RC-training-match candidates when at least eight are available; any fallback is explicit",
            "mirrored_control_rule": "21bp centered at 2*TEADcenter-p53center; require inside observed source and no overlap with ANY above-threshold p53, primaryTEAD1, or secondaryTEAD1 hit; otherwise null",
            "motif_models": {name: {key: self.scanner.models[name][key] for key in ("width", "center", "threshold")}
                             for name in (P53, TEAD, SECONDARY_TEAD)},
            "motif_threshold_comparison": "strictly_greater_than",
            "folds": summaries,
            "selected_species_counts": dict(Counter(r["source_species"] for r in selected)),
            "selected_p53_strands": dict(Counter(r["source_p53"]["strand"] for r in selected)),
            "selected_relative_motif_strands": dict(Counter(r["relative_strand"] for r in selected)),
            "selected_control_unavailable_reasons": dict(Counter(r["control_unavailable_reason"] for r in selected if r["control_window"] is None)),
            "input_sha256": self.hashes,
            "script_sha256": sha256(__file__),
            "software": {"python": platform.python_version(), "numpy": np.__version__},
            "command": " ".join(sys.argv),
            "output_sha256": {name: sha256(self.output / name) for name in ("source_manifest.jsonl", "source_panel.tsv")},
            "limitations": ["Fold labels are inherited source-provenance labels, not independent repetitions of the same biological context",
                            "Exact/RC audit does not exclude near-identical DNA or shared evolutionary ancestry",
                            "Spacing diversity and training-LTR10F inclusion make this an illustrative panel, not a prevalence estimate",
                            "PWM matches are predictions, not experimental TF binding"]}
        (self.output / "panel_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"folds": summaries, "source_manifest_sha256": receipt["output_sha256"]["source_manifest.jsonl"],
                          "selected_control_unavailable_reasons": receipt["selected_control_unavailable_reasons"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--per-fold", type=int, default=8)
    args = parser.parse_args()
    SourcePanelPreparer(args.output, args.seed, args.per_fold).run()

#!/usr/bin/env python3
"""Prepare composition-preserving p53-negative and matched retaining edits.

Only natural inputs with one full-sequence p53 PWM hit are considered. Each
edit swaps two different bases inside that fixed p53 footprint: length and
mononucleotide composition are unchanged, and exactly two positions differ.
Negative and retaining edits are matched by the unordered swapped nucleotide
pair and, whenever possible, the distance between the two changed positions.
No model predictions or observed paired target enter design or selection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
HERE = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "tests/2026-11-22_p53_tead_source_distance/results/source_manifest.jsonl"
SOURCE_RECEIPT = SOURCE_MANIFEST.parent / "panel_receipt.json"
SCANNER_SCRIPT = ROOT / "tests/2026-11-20_p53_categorical_jacobian/scripts/select_pairs.py"
MODELS_PATH = ROOT / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json"
sys.path.insert(0, str(SCANNER_SCRIPT.parent))
from select_pairs import MotifScanner, P53, sha256

TEAD = "TEAD1.H14CORE.0.PSM.A"


def sequence_hash(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def hit_signature(hits):
    """Every primary-TEAD location, orientation, and exact PWM score matters."""
    return sorted((h["start"], h["end"], h["strand"], h["score"]) for h in hits)


class NegativeControlPreparer:
    """Enumerate all allowed swaps and select outcome-blind matched controls."""

    def __init__(self, output, seed=17, replicates=3):
        self.output, self.seed, self.replicates = Path(output), int(seed), int(replicates)
        if replicates < 1:
            raise ValueError("At least one matched replicate is required")
        self.scanner = MotifScanner(MODELS_PATH)
        self.pwm = np.asarray(self.scanner.models[P53]["pwm"], dtype=np.float64)
        self.width = int(self.scanner.models[P53]["width"])
        self.threshold = float(self.scanner.models[P53]["threshold"])

    def full_scan_max(self, sequence):
        """Report the strongest score even when no window exceeds threshold."""
        encoded = np.fromiter(("ACGT".index(b) for b in sequence), dtype=np.int64)
        windows = np.lib.stride_tricks.sliding_window_view(encoded, self.width)
        scores = [self.pwm[oriented, np.arange(self.width)].sum(axis=1)
                  for oriented in (windows, 3 - windows[:, ::-1])]
        return float(max(values.max() for values in scores))

    def focal_score(self, sequence, focal):
        word = sequence[focal["start"]:focal["end"]]
        if focal["strand"] == "-":
            word = word.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        return float(sum(self.pwm["ACGT".index(base), j] for j, base in enumerate(word)))

    def enumerate_swaps(self, original, focal, tead, original_tead_hits):
        negatives, positives, audit = [], [], Counter()
        original_signature = hit_signature(original_tead_hits)
        focal_identity = (focal["start"], focal["end"], focal["strand"])
        focal_tead_word = original[tead["start"]:tead["end"]]
        seen = set()
        for first in range(focal["start"], focal["end"]):
            for second in range(first + 1, focal["end"]):
                if original[first] == original[second]:
                    continue
                audit["distinct_base_swaps_enumerated"] += 1
                letters = list(original)
                letters[first], letters[second] = letters[second], letters[first]
                sequence = "".join(letters)
                digest = sequence_hash(sequence)
                if digest in seen:
                    audit["duplicate_edited_DNA"] += 1
                    continue
                seen.add(digest)
                if sequence[tead["start"]:tead["end"]] != focal_tead_word:
                    audit["focal_TEAD_word_changed"] += 1
                    continue
                new_tead_hits = self.scanner.scan(sequence, TEAD)
                if hit_signature(new_tead_hits) != original_signature:
                    audit["primary_TEAD_signature_changed"] += 1
                    continue
                p53_hits = self.scanner.scan(sequence, P53)
                if not p53_hits:
                    kind = "p53_negative"
                elif len(p53_hits) == 1 and (p53_hits[0]["start"], p53_hits[0]["end"], p53_hits[0]["strand"]) == focal_identity:
                    kind = "p53_retaining_edit"
                else:
                    audit["other_or_multiple_p53_hits"] += 1
                    continue
                item = {"kind": kind, "sequence": sequence, "sequence_sha256": digest,
                        "changed_positions": [first, second],
                        "swapped_bases": sorted([original[first], original[second]]),
                        "gap": second - first,
                        "p53_focal_score": self.focal_score(sequence, focal),
                        "p53_full_scan_max_score": self.full_scan_max(sequence),
                        "p53_hit_count": len(p53_hits), "tead_unchanged": True,
                        "primary_tead_hit_count": len(new_tead_hits)}
                (negatives if kind == "p53_negative" else positives).append(item)
                audit[kind] += 1
        return negatives, positives, dict(audit)

    def match(self, negatives, positives, source_hash):
        """Take exact base-pair/gap matches first, then explicitly flag fallback.

        Within each base-pair/gap group the candidate matching graph is complete
        bipartite, so greedily taking unused randomized edges does not discard
        a possible exact match. Each edited DNA is used at most once.
        """
        local_seed = int.from_bytes(hashlib.sha256(f"{self.seed}:{source_hash}".encode()).digest()[:8], "big")
        rng = np.random.default_rng(local_seed)
        edges = [(i, j) for i, n in enumerate(negatives) for j, p in enumerate(positives)
                 if n["swapped_bases"] == p["swapped_bases"]]
        exact = [(i, j) for i, j in edges if negatives[i]["gap"] == positives[j]["gap"]]
        fallback = [(i, j) for i, j in edges if negatives[i]["gap"] != positives[j]["gap"]]
        picked, used_negatives, used_positives = [], set(), set()
        for pool in (exact, fallback):
            for index in rng.permutation(len(pool)):
                i, j = pool[int(index)]
                if i in used_negatives or j in used_positives:
                    continue
                picked.append((negatives[i], positives[j]))
                used_negatives.add(i)
                used_positives.add(j)
                if len(picked) == self.replicates:
                    break
            if len(picked) == self.replicates:
                break
        exact_neg = {i for i, _ in exact}
        exact_pos = {j for _, j in exact}
        summary = {"selection_seed": local_seed, "base_pair_matched_edges": len(edges),
                   "exact_base_pair_and_gap_matched_edges": len(exact),
                   "negative_candidates_with_exact_match": len(exact_neg),
                   "positive_candidates_with_exact_match": len(exact_pos),
                   "selected_matched_replicates": len(picked),
                   "selected_exact_gap_matches": sum(n["gap"] == p["gap"] for n, p in picked),
                   "selected_gap_fallbacks": sum(n["gap"] != p["gap"] for n, p in picked)}
        return picked, summary

    def verify_condition(self, record, condition, original_tead_signature):
        """Independently recheck every saved edited string and motif constraint."""
        original, sequence = record["source"], condition["sequence"]
        assert len(original) == len(sequence) and Counter(original) == Counter(sequence)
        changed = [i for i, (a, b) in enumerate(zip(original, sequence)) if a != b]
        assert changed == condition["changed_positions"]
        p53 = record["source_p53"]
        tead = record["source_tead"]
        if condition["kind"] != "wild_type":
            assert len(changed) == 2 and all(p53["start"] <= i < p53["end"] for i in changed)
            assert sequence[changed[0]] == original[changed[1]] and sequence[changed[1]] == original[changed[0]]
            assert condition["swapped_bases"] == sorted(original[i] for i in changed)
        else:
            assert not changed and sequence == original
        assert sequence[tead["start"]:tead["end"]] == original[tead["start"]:tead["end"]]
        assert hit_signature(self.scanner.scan(sequence, TEAD)) == original_tead_signature
        hits = self.scanner.scan(sequence, P53)
        assert len(hits) == condition["p53_hit_count"]
        if condition["kind"] == "p53_negative":
            assert not hits and condition["p53_full_scan_max_score"] <= self.threshold
        else:
            assert len(hits) == 1
            assert (hits[0]["start"], hits[0]["end"], hits[0]["strand"]) == (p53["start"], p53["end"], p53["strand"])

    def run(self):
        source_receipt = json.loads(SOURCE_RECEIPT.read_text())
        source_hash = sha256(SOURCE_MANIFEST)
        if source_hash != source_receipt["output_sha256"]["source_manifest.jsonl"]:
            raise ValueError("Original source panel changed")
        inputs = [json.loads(line) for line in SOURCE_MANIFEST.read_text().splitlines()]
        prepared, sources_audit = [], []
        for original_record in inputs:
            record = dict(original_record)
            source, focal, tead = record["source"], record["source_p53"], record["source_tead"]
            original_hits = self.scanner.scan(source, P53)
            source_audit = {"sample_id": record["sample_id"], "fold": record["fold"],
                            "original_p53_hit_count": len(original_hits)}
            if len(original_hits) != 1:
                source_audit["status"] = "excluded_not_single_original_p53_hit"
                sources_audit.append(source_audit)
                continue
            if (original_hits[0]["start"], original_hits[0]["end"], original_hits[0]["strand"]) != (focal["start"], focal["end"], focal["strand"]):
                raise AssertionError("Selected focal p53 differs from the only original hit")
            original_tead_hits = self.scanner.scan(source, TEAD)
            negatives, positives, enumeration = self.enumerate_swaps(source, focal, tead, original_tead_hits)
            paired, matching = self.match(negatives, positives, sequence_hash(source))
            source_audit.update(enumeration=enumeration, matching=matching,
                                status="prepared" if paired else "excluded_no_matched_edits")
            sources_audit.append(source_audit)
            if not paired:
                continue
            sample_id = record["sample_id"]
            conditions = [{"condition_id": f"{sample_id}_wild_type", "kind": "wild_type", "sequence": source,
                           "sequence_sha256": sequence_hash(source), "replicate": 0,
                           "changed_positions": [], "swapped_bases": [], "gap": None,
                           "p53_focal_score": self.focal_score(source, focal),
                           "p53_full_scan_max_score": self.full_scan_max(source), "p53_hit_count": 1,
                           "tead_unchanged": True, "primary_tead_hit_count": len(original_tead_hits),
                           "match_gap": None, "match_base_pair": None, "paired_condition_id": None}]
            for replicate, (negative, positive) in enumerate(paired, 1):
                negative_id = f"{sample_id}_p53_negative_r{replicate}"
                positive_id = f"{sample_id}_p53_retaining_r{replicate}"
                same_gap = negative["gap"] == positive["gap"]
                for item, identifier, matched_id in ((negative, negative_id, positive_id), (positive, positive_id, negative_id)):
                    conditions.append(dict(item, condition_id=identifier, replicate=replicate,
                                           match_gap=same_gap, match_base_pair=True, paired_condition_id=matched_id))
            assert len({c["sequence_sha256"] for c in conditions}) == len(conditions)
            for condition in conditions:
                self.verify_condition(record, condition, hit_signature(original_tead_hits))
            record.update(conditions=conditions, requested_matched_replicates=self.replicates,
                          actual_matched_replicates=len(paired), original_p53_hit_count=1,
                          control_reference="Each condition uses its own edited source DNA as y=x",
                          design_enumeration=enumeration, design_matching=matching)
            prepared.append(record)
        self.output.mkdir(parents=True, exist_ok=True)
        manifest = self.output / "control_manifest.jsonl"
        with manifest.open("w") as handle:
            for record in prepared:
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        conditions = [condition for record in prepared for condition in record["conditions"]]
        receipt = {
            "status": "negative_control_inputs_prepared_before_neural_scoring",
            "seed": self.seed, "requested_matched_replicates_per_source": self.replicates,
            "input_source_count": len(inputs), "single_p53_eligible_sources": sum(a["original_p53_hit_count"] == 1 for a in sources_audit),
            "prepared_source_count": len(prepared), "condition_count": len(conditions),
            "prepared_sample_ids": [r["sample_id"] for r in prepared],
            "prepared_folds": dict(Counter(r["fold"] for r in prepared)),
            "condition_kinds": dict(Counter(c["kind"] for c in conditions)),
            "negative_definition": "Full-sequence scan on both strands yields zero above-threshold frozen p53 hits",
            "retaining_definition": "Full-sequence scan yields exactly the original single p53 start/end/strand; score may change",
            "edit_definition": "One swap of two different bases inside the original 21bp p53 footprint; exactly two changed positions, preserved sequence length and A/C/G/T counts",
            "match_definition": "Same unordered nucleotide pair; prioritize exactly equal coordinate distance between changed positions; any fallback recorded explicitly",
            "gap_definition": "second_changed_position minus first_changed_position, not count of intervening bases",
            "TEAD_constraint": "All primary-model above-threshold hit start/end/strand/score signatures exactly unchanged; focal 13bp TEAD word identical",
            "selection": "Uniform randomized matching edge order using per-source SHA256-derived seed; exact-gap matching before fallback; unique edited DNA per source",
            "neural_predictions_used_in_selection": False,
            "observed_paired_target_used": False,
            "reference": "Each scored condition uses its own sequence as both source and teacher-forced reference",
            "p53_model": P53, "p53_threshold_strictly_greater_than": self.threshold,
            "primary_TEAD_model": TEAD, "primary_TEAD_threshold_strictly_greater_than": self.scanner.models[TEAD]["threshold"],
            "selected_gap_fallbacks": sum(r["design_matching"]["selected_gap_fallbacks"] for r in prepared),
            "sources_audit": sources_audit,
            "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (SOURCE_MANIFEST, SOURCE_RECEIPT, SCANNER_SCRIPT, MODELS_PATH)},
            "script_sha256": sha256(__file__),
            "output_sha256": {"control_manifest.jsonl": sha256(manifest)},
            "software": {"python": platform.python_version(), "numpy": np.__version__}, "command": " ".join(sys.argv),
            "verification": "All saved conditions rescanned; coordinates, exactly-two-base swaps, composition, focal TEAD identity, complete primary TEAD signature, and negative/retaining p53 definitions verified",
            "limitations": ["p53-negative means negative under this PWM and threshold, not experimentally absent binding",
                            "Two edits preserve mononucleotide composition but can alter other unmeasured motifs and dinucleotide context",
                            "Matching base identities and edit spacing does not make the surrounding sequence contexts identical",
                            "Sources were selected for a unique original p53 hit and feasible matched edits; results are exploratory"]}
        (self.output / "preparation_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        print(json.dumps({key: receipt[key] for key in ("single_p53_eligible_sources", "prepared_source_count", "condition_count",
                                                      "prepared_sample_ids", "prepared_folds", "condition_kinds", "selected_gap_fallbacks", "output_sha256")}, indent=2), flush=True)
        for record in prepared:
            print(json.dumps({"sample_id": record["sample_id"], "enumeration": record["design_enumeration"],
                              "matching": record["design_matching"],
                              "negative_max_scores": [c["p53_full_scan_max_score"] for c in record["conditions"] if c["kind"] == "p53_negative"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--replicates", type=int, default=3)
    args = parser.parse_args()
    NegativeControlPreparer(args.output, args.seed, args.replicates).run()

#!/usr/bin/env python3
"""Select a small held-out p53 panel before inspecting any model sensitivities.

Use the frozen motif PWM and threshold from the existing LTR10 analysis. Source
and target DNA remain in their original TE orientation and original model crop.
Corresponding anchors require exactly the same complete motif footprint in the
frozen joint alignment; no new alignment or motif threshold fitting is done.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
HERE = Path(__file__).resolve().parents[1]
P53 = "P53.H14CORE.0.P.B"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tsv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class MotifScanner:
    """Direct PWM scoring equivalent to the existing saved scoring function."""

    def __init__(self, models_path):
        self.models = json.loads(Path(models_path).read_text())

    def scan(self, sequence, name, columns=None):
        model = self.models[name]
        pwm = np.asarray(model["pwm"], dtype=np.float64)
        width = int(model["width"])
        if len(sequence) < width:
            return []
        if set(sequence) - set("ACGT"):
            raise ValueError("The frozen known-DNA dataset must contain A/C/G/T only")
        encoded = np.fromiter(("ACGT".index(c) for c in sequence), dtype=np.int64)
        windows = np.lib.stride_tricks.sliding_window_view(encoded, width)
        hits = []
        for strand in ("+", "-"):
            # Reverse-complement the motif footprint, never the model input.
            oriented = windows if strand == "+" else 3 - windows[:, ::-1]
            scores = pwm[oriented, np.arange(width)].sum(axis=1)
            for start in np.flatnonzero(scores > float(model["threshold"])):
                start = int(start)
                offset = int(model["center"]) if strand == "+" else width - 1 - int(model["center"])
                hit = {"model": name, "start": start, "end": start + width,
                       "center": start + offset, "strand": strand,
                       "score": float(scores[start]), "threshold": float(model["threshold"]),
                       "word": sequence[start:start + width]}
                if columns is not None:
                    hit["alignment_columns"] = [int(c) for c in columns[start:start + width]]
                # Independent scalar check catches indexing/strand mistakes.
                word = hit["word"]
                if strand == "-":
                    word = word.translate(str.maketrans("ACGT", "TGCA"))[::-1]
                scalar = sum(float(pwm["ACGT".index(base), k]) for k, base in enumerate(word))
                if abs(scalar - hit["score"]) > 1e-10:
                    raise AssertionError("Vectorized PWM differs from direct footprint score")
                hits.append(hit)
        return sorted(hits, key=lambda h: (-h["score"], h["start"], h["strand"]))


class HeldOutPanelSelector:
    """Audit the frozen split, scan only held-out DNA, and select distinct pairs."""

    def __init__(self, output, count=3):
        self.output, self.count = Path(output), count
        self.split = ROOT / "data/ltr10_evolution/processed/2026-11-16_branch_split"
        self.copies_path = ROOT / "data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl"
        self.alignment_path = ROOT / "data/ltr10_evolution/processed/2026-11-16_joint_tree/joint_alignment.fa"
        self.tips_path = self.alignment_path.parent / "tips.tsv"
        self.models_path = ROOT / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json"
        self.scanner = MotifScanner(self.models_path)
        self.hashes = {}

    def verify_inputs(self):
        receipt_path = self.split / "split_receipt.json"
        receipt = json.loads(receipt_path.read_text())
        expected = receipt["input_sha256"] | receipt["output_sha256"]
        paths = [self.copies_path, self.alignment_path, self.tips_path, self.models_path,
                 receipt_path, *(self.split / f"{fold}_pairs.tsv" for fold in ("train", "validation", "test"))]
        for path in paths:
            key = str(path.relative_to(ROOT))
            value = sha256(path)
            if key in expected and expected[key] != value:
                raise ValueError(f"Frozen input changed: {path}")
            self.hashes[key] = value

    def load_alignment(self, ids, copies):
        """Read only needed FASTA records, preserving original MSA coordinates."""
        tip_to_id = {r["tip"]: r["copy_id"] for r in tsv(self.tips_path) if r["copy_id"] in ids}
        found, current, pieces = {}, None, []

        def finish():
            if current in tip_to_id:
                aligned = "".join(pieces).upper()
                copy_id = tip_to_id[current]
                columns = np.flatnonzero(np.frombuffer(aligned.encode(), dtype="S1") != b"-")
                if aligned.replace("-", "") != copies[copy_id]["sequence"]:
                    raise ValueError(f"Alignment sequence differs from frozen copy: {copy_id}")
                found[copy_id] = columns

        with self.alignment_path.open() as handle:
            for line in handle:
                if line.startswith(">"):
                    finish()
                    current, pieces = line[1:].split()[0], []
                elif current in tip_to_id:
                    pieces.append(line.strip())
            finish()
        if set(found) != ids:
            raise ValueError("Some test sequences are missing from the joint alignment")
        return found

    @staticmethod
    def matched_anchor(source_hits, target_hits):
        # A shared start/end alone is insufficient: all motif columns must match.
        target = {(h["strand"], tuple(h["alignment_columns"])): h for h in target_hits}
        matches = [(s, target[(s["strand"], tuple(s["alignment_columns"]))])
                   for s in source_hits if (s["strand"], tuple(s["alignment_columns"])) in target]
        if not matches:
            return None
        return min(matches, key=lambda pair: (-min(pair[0]["score"], pair[1]["score"]),
                                             -(pair[0]["score"] + pair[1]["score"]),
                                             pair[0]["start"], pair[0]["strand"]))

    def run(self):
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
                value = json.loads(line)
                if value["copy_id"] in test_ids:
                    copies[value["copy_id"]] = value
        alignments = self.load_alignment(test_ids, copies)
        cache = {}
        for r in rows:
            for role in ("source", "target"):
                copy_id, start, end = r[f"{role}_id"], int(r[f"{role}_start"]), int(r[f"{role}_end"])
                key = (copy_id, start, end)
                if key not in cache:
                    sequence = copies[copy_id]["sequence"][start:end]
                    columns = alignments[copy_id][start:end]
                    cache[key] = (sequence, columns, self.scanner.scan(sequence, P53, columns))
        eligible, row_audit = [], []
        for index, r in enumerate(rows):
            entries = [cache[(r[f"{role}_id"], int(r[f"{role}_start"]), int(r[f"{role}_end"]))]
                       for role in ("source", "target")]
            source, target = entries
            anchor = self.matched_anchor(source[2], target[2])
            row_audit.append({"test_row_index": index, "pair_id": r["pair_id"], "direction": int(r["direction"]),
                              "source_species": r["source_species"], "target_species": r["target_species"],
                              "distance": float(r["distance"]), "source_p53_hits": len(source[2]),
                              "target_p53_hits": len(target[2]), "corresponding_anchor": anchor is not None,
                              "minimum_anchor_score": min(h["score"] for h in anchor) if anchor else None})
            if anchor is None:
                continue
            candidate = {"test_row_index": index, "pair_id": r["pair_id"], "direction": int(r["direction"]),
                         "fold": "test", "distance": float(r["distance"]),
                         "aligned_identity": float(r["aligned_identity"]),
                         "internal_gap_bases": int(r["internal_gap_bases"]), "manifest_row": r}
            for role, entry, hit in zip(("source", "target"), entries, anchor):
                for key in ("id", "species", "subfamily", "group"):
                    candidate[f"{role}_{key}"] = r[f"{role}_{key}"]
                for key in ("start", "end"):
                    candidate[f"{role}_{key}"] = int(r[f"{role}_{key}"])
                candidate[role] = entry[0]
                candidate[f"{role}_alignment_columns"] = entry[1].astype(int).tolist()
                candidate[f"{role}_p53"] = hit
                candidate[f"{role}_p53_hits"] = entry[2]
            eligible.append(candidate)
        # Retain the canonical manifest direction, preventing reverse-pair reuse.
        canonical = {p["pair_id"]: p for p in reversed(eligible)}
        # Positive-distance pairs make this an evolutionary-conditioning pilot;
        # exact zero-distance copies remain in the eligibility audit only.
        candidates = sorted((p for p in canonical.values() if p["distance"] > 0), key=lambda p: (-min(p["source_p53"]["score"], p["target_p53"]["score"]),
                                                              p["test_row_index"]))
        selected, used_ids, used_species, used_groups = [], set(), set(), set()
        # Prefer stronger shared motif evidence, breaking score ties by coverage
        # of new species and groups. No trained-model output enters selection.
        while candidates and len(selected) < self.count:
            def ranking(p):
                species = {p["source_species"], p["target_species"]}
                groups = {p["source_group"], p["target_group"]}
                return (-min(p["source_p53"]["score"], p["target_p53"]["score"]),
                        -len(species - used_species), -len(groups - used_groups), p["test_row_index"])
            candidates.sort(key=ranking)
            candidate = candidates.pop(0)
            if {candidate["source_id"], candidate["target_id"]} & used_ids:
                continue
            candidate["label"] = f"pair_{len(selected) + 1:02d}"
            # TEAD is an explicitly nominated partner from the earlier p53
            # spacing question. Scan its two existing models for annotation only.
            for role in ("source", "target"):
                candidate[f"{role}_partner_hits"] = [hit for name in sorted(self.scanner.models)
                    if name.startswith("TEAD1.") for hit in self.scanner.scan(
                        candidate[role], name, candidate[f"{role}_alignment_columns"])]
            selected.append(candidate)
            used_ids.update((candidate["source_id"], candidate["target_id"]))
            used_species.update((candidate["source_species"], candidate["target_species"]))
            used_groups.update((candidate["source_group"], candidate["target_group"]))
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / "selection_candidates.tsv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row_audit[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(row_audit)
        with (self.output / "selected_pairs.jsonl").open("w") as handle:
            for record in selected:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        receipt = {"test_rows": len(rows), "test_unordered_pairs": len({r["pair_id"] for r in rows}),
                   "test_sequence_crops_scanned": len(cache),
                   "sequence_crops_with_p53": sum(bool(v[2]) for v in cache.values()),
                   "rows_with_p53_in_both_sequences": sum(r["source_p53_hits"] > 0 and r["target_p53_hits"] > 0 for r in row_audit),
                   "rows_with_corresponding_p53": len(eligible), "unordered_pairs_with_corresponding_p53": len(canonical),
                   "positive_distance_unordered_pairs_with_corresponding_p53": sum(p["distance"] > 0 for p in canonical.values()),
                   "selected_count": len(selected), "requested_count": self.count,
                   "selected_species": sorted(used_species), "selected_groups": sorted(used_groups),
                   "p53_model": P53, "p53_threshold_strictly_greater_than": self.scanner.models[P53]["threshold"],
                   "alignment_matching": "Identical full 21-base MSA footprint and same motif orientation",
                   "anchor_choice": "Highest minimum source/target PWM score among matching footprints; ties sum score, start, strand",
                   "pair_selection": "Positive distance only; one canonical manifest direction per pair; greedy minimum anchor score descending, then new species count, then new sequence-group count, then test row index; no sequence ID reused",
                   "partner_annotation": "Both existing TEAD1 PWMs on both strands; above their frozen thresholds; did not affect pair selection",
                   "model_inputs": "Original frozen source/target crops in TE orientation; no reverse complement or sequence padding added by selection",
                   "limitations": ["Motif hits are sequence predictions, not confirmed binding", "This is a motif-enriched illustrative pilot, not a representative test sample"],
                   "input_sha256": self.hashes, "script_sha256": sha256(__file__),
                   "software": {"python": platform.python_version(), "numpy": np.__version__},
                   "command": " ".join(sys.argv)}
        receipt["selected_pairs_sha256"] = sha256(self.output / "selected_pairs.jsonl")
        (self.output / "selection_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({k: v for k, v in receipt.items() if k not in ("input_sha256", "software")}, indent=2))
        for p in selected:
            print(p["label"], p["source_species"], "->", p["target_species"],
                  len(p["source"]), len(p["target"]), p["distance"],
                  p["source_p53"]["score"], p["target_p53"]["score"], flush=True)
        if len(selected) < self.count:
            raise RuntimeError(f"Only {len(selected)} eligible non-reused held-out pairs; no threshold was relaxed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    HeldOutPanelSelector(args.output, args.count).run()

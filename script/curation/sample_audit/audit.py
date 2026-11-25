"""Read-only audit of the exact samples consumed by the stopped Evo 2 run.

This script never creates model weights, connects to W&B, or launches training.
It verifies frozen provenance, independently reconstructs every candidate pair's
alignment coordinates, and exercises the production data loader on the CPU.
Only this exploration's result files are written.
"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from Bio import Phylo

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
RUN = REPO / "tests/2026-11-18_ltr10_evo2_shuffled"
SPLIT = REPO / "data/ltr10_evolution/processed/2026-11-16_branch_split"
TREE = SPLIT.parent / "2026-11-16_joint_tree"

# Import only data/configuration helpers, not training launchers or model code.
sys.path.insert(0, str(RUN / "scripts"))
import bootstrap  # noqa: E402,F401
from common import Config, read_tsv, save_json, sha256, write_tsv  # noqa: E402
from dataset import BranchDataset  # noqa: E402
from sampling import ShuffledSampler  # noqa: E402


class SampleConstructionAudit:
    """Recompute construction decisions and compare them with actual batches."""

    def __init__(self):
        torch.set_num_threads(2)
        self.results = EXPERIMENT / "results"
        self.results.mkdir(parents=True, exist_ok=True)
        self.config = Config(RUN / "config/convergence.yaml")
        self.protocol = json.loads((RUN / "results/convergence/frozen_protocol.json").read_text())
        self.receipt = json.loads((RUN / "results/convergence/runs/full/receipt.json").read_text())
        self.split_receipt = json.loads((SPLIT / "split_receipt.json").read_text())
        self.expected_hashes = {}
        for mapping in [self.protocol["source_sha256"], self.protocol["input_sha256"],
                        self.receipt["input_sha256"], self.split_receipt["input_sha256"],
                        self.split_receipt["output_sha256"], self.split_receipt["source_sha256"]]:
            for path, digest in mapping.items():
                assert path not in self.expected_hashes or self.expected_hashes[path] == digest
                self.expected_hashes[path] = digest
        self.expected_hashes[str(self.config.path.relative_to(REPO))] = self.receipt["config_sha256"]
        for stage in ["2026-11-14_annotation_min200", "2026-11-16_acgt_only", "2026-11-16_no_alt"]:
            directory = SPLIT.parent / stage
            receipt = json.loads((directory / "receipt.json").read_text())
            for name in ["copies.jsonl", "qc.json", "exclusions.tsv"]:
                self.expected_hashes[str((directory / name).relative_to(REPO))] = receipt["outputs"][name]
        self.verify_hashes()
        # JSON provenance converts integer YAML mapping keys (widths) to strings.
        normalized_settings = json.loads(json.dumps(self.config.values))
        assert normalized_settings == self.protocol["settings"] == self.receipt["settings"]
        self.dataset = BranchDataset(self.config)
        self.copies = self.dataset.copies
        self.membership = {r["copy_id"]: r for r in read_tsv(SPLIT / "splits.tsv")}
        self.by_tip = {r["tip"]: r["copy_id"] for r in self.membership.values()}
        self.cherries = read_tsv(SPLIT / "cherry_pairs.tsv")
        self.manifest = {(r["source_id"], r["target_id"]): r
                         for rows in self.dataset.rows.values() for r in rows}
        assert len(self.manifest) == sum(map(len, self.dataset.rows.values()))

    def verify_hashes(self):
        """Guard historical input/code files both before and after the audit."""
        for path, digest in self.expected_hashes.items():
            assert sha256(REPO / path) == digest, f"Frozen artifact changed: {path}"

    def alignment_columns(self):
        """Store native-base column indices, preserving every original DNA base."""
        columns, tip, parts = {}, None, []

        def finish():
            if tip is None:
                return
            seq = "".join(parts).upper()  # MAFFT output is lowercase.
            cid = self.by_tip[tip]
            assert seq.replace("-", "") == self.copies[cid]["sequence"]
            columns[cid] = np.flatnonzero(np.frombuffer(seq.encode(), dtype="S1") != b"-")

        with (TREE / "joint_alignment.fa").open() as handle:
            for line in handle:
                if line.startswith(">"):
                    finish()
                    tip, parts = line[1:].strip().split()[0], []
                else:
                    parts.append(line.strip())
            finish()
        assert set(columns) == set(self.copies)
        return columns

    def lineage(self):
        """Verify record-level filtering against historical extraction outputs.

        Genome extraction is not rerun. Its original genome-verification receipt
        is historical evidence, distinct from the checks performed by this audit.
        """
        stages = {}
        for name in ["2026-11-14_annotation_min200", "2026-11-16_acgt_only", "2026-11-16_no_alt"]:
            with (SPLIT.parent / name / "copies.jsonl").open() as handle:
                stages[name] = {r["copy_id"]: r for r in map(json.loads, handle)}
        original, acgt, primary = (stages[k] for k in stages)
        assert set(acgt) == {cid for cid, r in original.items() if set(r["sequence"]) <= set("ACGT")}
        assert set(primary) == {cid for cid, r in acgt.items() if not r["chromosome"].endswith("_alt")}
        for subset in [acgt, primary]:
            for cid, record in subset.items():
                assert record == original[cid], "Retained sequence or metadata changed"
        assert primary == self.copies
        assert all(len(r["sequence"]) == r["length"] == r["end"]-r["start"] >= 200 for r in primary.values())
        original_qc = json.loads((SPLIT.parent / "2026-11-14_annotation_min200/qc.json").read_text())
        return {"historical_extraction_qc": original_qc,
                "extracted_records": len(original), "removed_unknown_base_records": len(original)-len(acgt),
                "removed_alt_records": len(acgt)-len(primary), "retained_records": len(primary),
                "retained_record_contents_unchanged": True, "genome_extraction_rerun_in_this_audit": False}

    def tree_pairs(self):
        """Independently check the cut, recursive pairing, and ALL distances."""
        tree = Phylo.read(TREE / "selected_tree.nwk", "newick")
        parents, depth, distance, descendants, tips = {}, {}, {}, {}, {}
        ordered_names = sorted(self.by_tip)
        bit = {name: 1 << i for i, name in enumerate(ordered_names)}
        full = (1 << len(bit)) - 1
        stack = [(tree.root, None, 0, 0.0)]
        while stack:
            node, parent, level, dist = stack.pop()
            parents[node], depth[node], distance[node] = parent, level, dist
            if node.is_terminal():
                tips[node.name] = node
            for child in node.clades:
                stack.append((child, node, level + 1, dist + (child.branch_length or 0.0)))
        candidates = []
        for node in tree.find_clades(order="postorder"):
            descendants[node] = bit[node.name] if node.is_terminal() else sum(descendants[c] for c in node.clades)
            if node is not tree.root:
                a = descendants[node]
                if 1 < a.bit_count() < len(bit) - 1:
                    candidates.append(min(a, full ^ a))
        best = min(candidates, key=lambda a: (abs(min(a.bit_count(), len(bit)-a.bit_count()) - .2*len(bit)), a))
        chosen = sum(bit[r["tip"]] for r in self.membership.values() if r["outer_fold"] == "test")
        assert min(chosen, full ^ chosen) == best

        def path_distance(a, b):
            u, v = tips[a], tips[b]
            while depth[u] > depth[v]:
                u = parents[u]
            while depth[v] > depth[u]:
                v = parents[v]
            while u is not v:
                u, v = parents[u], parents[v]
            return distance[tips[a]] + distance[tips[b]] - 2 * distance[u]

        for row in self.cherries:
            a, b = self.membership[row["left"]]["tip"], self.membership[row["right"]]["tip"]
            assert math.isclose(path_distance(a, b), float(row["distance"]), abs_tol=1e-10)
        for fold in ["development", "test"]:
            subtree = Phylo.read(SPLIT / f"{fold}_tree.nwk", "newick")
            waiting, expected = {}, []
            for node in subtree.find_clades(order="postorder"):
                if node.is_terminal():
                    waiting[node] = self.by_tip[node.name]
                    continue
                pending = [waiting[c] for c in node.clades if waiting[c] is not None]
                expected.extend((pending[i], pending[i+1]) for i in range(0, len(pending)-1, 2))
                waiting[node] = pending[-1] if len(pending) % 2 else None
            assert expected == [(r["left"], r["right"]) for r in self.cherries if r["outer_fold"] == fold]
        return {"all_candidate_distances_verified": len(self.cherries),
                "selected_edge_recomputed": True, "recursive_pair_order_recomputed": True}

    def verify_regions(self):
        """Rebuild pair windows using alignment coordinates, not the pair helper."""
        columns = self.alignment_columns()
        rejected = Counter()
        for row in self.cherries:
            a, b = row["left"], row["right"]
            xcols, ycols = columns[a], columns[b]
            shared = np.intersect1d(xcols, ycols, assume_unique=True)
            assert len(shared) == int(row["shared_known_bases"])
            if len(shared):
                left, end = shared[0], shared[-1] + 1
                x0, x1 = map(int, np.searchsorted(xcols, [left, end]))
                y0, y1 = map(int, np.searchsorted(ycols, [left, end]))
                x = self.copies[a]["sequence"][x0:x1]
                y = self.copies[b]["sequence"][y0:y1]
            reason = "fewer_than_150_shared_known_bases" if len(shared) < 150 else ""
            if not reason and float(row["distance"]) == 0 and x != y:
                reason = "zero_distance_different_observed_regions"
            assert reason == row["exclusion_reason"]
            assert (row["eligible"] == "True") == (not reason)
            if reason:
                rejected[row["outer_fold"], reason] += 1
                assert (a, b) not in self.manifest and (b, a) not in self.manifest
                continue
            # All bases are known, so unequal native-column sets are internal gaps.
            gap_bases = len(np.setxor1d(xcols[x0:x1], ycols[y0:y1], assume_unique=True))
            xshared, yshared = np.searchsorted(xcols, shared), np.searchsorted(ycols, shared)
            matches = sum(self.copies[a]["sequence"][i] == self.copies[b]["sequence"][j]
                          for i, j in zip(xshared, yshared))
            for source, target, coords in [(a, b, (x0, x1, y0, y1)), (b, a, (y0, y1, x0, x1))]:
                actual = self.manifest[source, target]
                assert tuple(actual[k] for k in ["source_start", "source_end", "target_start", "target_end"]) == coords
                assert actual["target_length"] == coords[3] - coords[2]
                assert actual["internal_gap_bases"] == gap_bases
                assert math.isclose(actual["aligned_identity"], matches / len(shared), abs_tol=1e-12)
        return {"candidate_pair_regions_verified": len(self.cherries),
                "rejections_by_outer_fold": {f"{fold}/{reason}": count for (fold, reason), count in rejected.items()}}

    def split_and_batch_checks(self):
        """Reproduce the validation draw and inspect production CPU batches."""
        eligible = [r for r in self.cherries if r["eligible"] == "True" and r["outer_fold"] == "development"]
        ordered = [(r["left"], r["right"]) if direction == 0 else (r["right"], r["left"])
                   for r in eligible for direction in [0, 1]]
        train_fraction = 1 - .15
        train, validation = torch.utils.data.random_split(ordered, [train_fraction, 1-train_fraction],
                                                         generator=torch.Generator().manual_seed(20261114))
        for fold, expected in [("train", train), ("validation", validation)]:
            assert list(expected) == [(r["source_id"], r["target_id"]) for r in self.dataset.rows[fold]]
        batch_checks = Counter()
        for fold, rows in self.dataset.rows.items():
            for start in range(0, len(rows), 16):
                indices = list(range(start, min(start+16, len(rows))))
                batch = self.dataset.batch(fold, indices, "cpu")
                assert set(batch) == {"source", "target", "region", "distance"}
                for j, i in enumerate(indices):
                    row = rows[i]
                    x = self.copies[row["source_id"]]["sequence"]
                    y = self.copies[row["target_id"]]["sequence"][row["target_start"]:row["target_end"]]
                    assert batch["source"][j, :len(x)].tolist() == ["ACGT".index(c) for c in x]
                    assert batch["target"][j, :len(y)].tolist() == ["ACGT".index(c) for c in y]
                    assert (batch["source"][j, len(x):] == 4).all()
                    assert (batch["target"][j, len(y):] == 4).all()
                    expected_region = torch.zeros_like(batch["region"][j])
                    expected_region[row["source_start"]:row["source_end"]] = 1
                    assert torch.equal(expected_region, batch["region"][j])
                    assert float(batch["distance"][j]) == float(np.float32(row["distance"]))
                    batch_checks[fold] += 1
        sampler = ShuffledSampler(self.dataset, 17, 16, None)
        epochs = []
        for _ in range(2):
            draws, sizes = [], []
            while len(draws) < len(self.dataset.rows["train"]):
                indices = sampler.next()
                draws.extend(indices)
                sizes.append(len(indices))
            assert sorted(draws) == list(range(len(self.dataset.rows["train"])))
            epochs.append({"rows": len(draws), "batches": len(sizes), "batch_sizes": dict(Counter(sizes)),
                           "order_sha256": hashlib.sha256(np.asarray(draws, dtype="<i8").tobytes()).hexdigest()})
        assert epochs[0]["order_sha256"] != epochs[1]["order_sha256"]
        return {"validation_assignment_reproduced": True, "actual_cpu_batch_rows_verified": dict(batch_checks),
                "shuffled_epochs_checked": epochs}

    def summarize(self):
        """Expose all crop sizes and distinguish sequence identity from copy IDs."""
        crops, summaries = [], {}
        roles = {fold: {r[key] for r in rows for key in ["source_id", "target_id"]}
                 for fold, rows in self.dataset.rows.items()}
        for fold, rows in self.dataset.rows.items():
            counts = Counter()
            for i, r in enumerate(rows):
                n = self.copies[r["target_id"]]["length"]
                left, right = r["target_start"], n-r["target_end"]
                kind = "both_ends" if left and right else "left_only" if left else "right_only" if right else "uncropped"
                counts[kind] += 1
                crops.append({"fold": fold, "manifest_line": i+2, "pair_id": r["pair_id"],
                              "source_id": r["source_id"], "target_id": r["target_id"],
                              "source_full_length": self.copies[r["source_id"]]["length"],
                              "source_region_start": r["source_start"], "source_region_end": r["source_end"],
                              "target_full_length": n, "target_start": r["target_start"], "target_end": r["target_end"],
                              "target_length": r["target_length"], "left_bases_omitted": left,
                              "right_bases_omitted": right, "cropping": kind})
            these = [r for r in crops if r["fold"] == fold]
            lengths = [r["target_length"] for r in rows]
            total_original = sum(r["target_full_length"] for r in these)
            target_bases = sum(lengths)
            summaries[fold] = {"rows": len(rows), "unique_target_copies": len({r["target_id"] for r in rows}),
                               "unique_source_or_target_copies": len(roles[fold]),
                               "unordered_pairs": len({r["pair_id"] for r in rows}), "crops": dict(counts),
                               "target_bases": target_bases, "original_target_bases": total_original,
                               "target_bases_omitted": total_original-target_bases,
                               "target_bases_omitted_fraction": (total_original-target_bases)/total_original,
                               "target_length_range": [min(lengths), max(lengths)],
                               "target_length_under_200": sum(n < 200 for n in lengths),
                               "maximum_bases_omitted": max(r["left_bases_omitted"]+r["right_bases_omitted"] for r in these),
                               "same_species_pairs": sum(r["source_species"] == r["target_species"] for r in rows),
                               "different_subfamily_label_pairs": sum(r["source_subfamily"] != r["target_subfamily"] for r in rows),
                               "zero_distance_rows": sum(r["distance"] == 0 for r in rows),
                               "target_species": dict(Counter(r["target_species"] for r in rows))}
        train_rows, val_rows = self.dataset.rows["train"], self.dataset.rows["validation"]
        train_directions = {(r["source_id"], r["target_id"]) for r in train_rows}
        train_targets = {e.target for e in self.dataset.examples["train"]}
        val_overlap = {"same_directed_copy_pair": sum((r["source_id"], r["target_id"]) in train_directions for r in val_rows),
                       "reverse_copy_pair_in_training": sum((r["target_id"], r["source_id"]) in train_directions for r in val_rows),
                       "exact_scored_target_DNA_in_training_targets": sum(e.target in train_targets for e in self.dataset.examples["validation"]),
                       "shared_copy_ids_either_role": len(roles["train"] & roles["validation"])}
        assert not roles["test"] & (roles["train"] | roles["validation"])
        write_tsv(self.results / "all_target_crops.tsv", crops)
        rejected = Counter((r["outer_fold"], r["exclusion_reason"]) for r in self.cherries if r["eligible"] != "True")
        candidates = {fold: {"copies": sum(r["outer_fold"] == fold for r in self.membership.values()),
                             "candidate_unordered_pairs": sum(r["outer_fold"] == fold for r in self.cherries),
                             "eligible_unordered_pairs": sum(r["outer_fold"] == fold and r["eligible"] == "True" for r in self.cherries),
                             "rejections": {reason: n for (f, reason), n in rejected.items() if f == fold}}
                      for fold in ["development", "test"]}
        return {"database_copies": len(self.copies), "boundary_status": dict(Counter(r["boundary_status"] for r in self.copies.values())),
                "candidate_counts": candidates, "folds": summaries, "validation_overlap": val_overlap,
                "test_copy_ids_disjoint": True,
                "test_target_subfamilies": dict(Counter(r["target_subfamily"] for r in self.dataset.rows["test"]))}

    def run(self):
        report = {"created_utc": datetime.now(timezone.utc).isoformat(),
                  "scope": "sample construction audit; no training, model loading, or input changes",
                  "frozen_artifacts_checked": len(self.expected_hashes),
                  "run_status": self.receipt["status"], "run_steps": self.receipt["steps"]}
        report["lineage_checks"] = self.lineage()
        report["tree_checks"] = self.tree_pairs()
        print("All tree pairs and distances verified.", flush=True)
        report["region_checks"] = self.verify_regions()
        print("All candidate-pair regions and eligibility decisions verified.", flush=True)
        report["runtime_data_checks"] = self.split_and_batch_checks()
        report["summary"] = self.summarize()
        self.verify_hashes()
        report.update(status="passed", frozen_inputs_unchanged=True)
        save_json(self.results / "audit.json", report)
        save_json(self.results / "provenance.json", {"read_only_input_sha256": self.expected_hashes,
                                                   "audit_script_sha256": sha256(Path(__file__)),
                                                   "python": sys.version, "torch": torch.__version__,
                                                   "command": [sys.executable, *sys.argv]})
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    SampleConstructionAudit().run()

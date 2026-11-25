"""Verify and consume the existing branch/cherry split without resplitting it."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch

from common import REPO, read_tsv, sha256, save_json, write_tsv, import_file

Weighting = import_file("ltr17_weighting", REPO / "tests/2026-11-14_ltr10_fragment_model/scripts/regions.py").SpeciesGroupWeighting
PAD = 4


@dataclass(frozen=True)
class Example:
    source: str
    target: str
    source_start: int
    source_end: int
    distance: float

    @property
    def baseline_source(self):
        return self.source[self.source_start:self.source_end]


class BranchDataset:
    """Keep target masks, source windows, metadata and weights in manifest order."""
    def __init__(self, config, verify=True):
        self.config = config
        root = config.path_for("split")
        receipt = json.loads((root / "split_receipt.json").read_text())
        required = [config.path_for("copies"), *(root / f"{fold}_pairs.tsv" for fold in ["train", "validation", "test"])]
        known = receipt["input_sha256"] | receipt["output_sha256"]
        self.hashes = {}
        for path in required:
            key = str(path.relative_to(REPO))
            digest = sha256(path)
            if verify and known.get(key) != digest:
                raise ValueError(f"Input differs from the frozen split receipt: {key}")
            self.hashes[key] = digest
        copies = [json.loads(line) for line in config.path_for("copies").read_text().splitlines()]
        self.copies = {row["copy_id"]: row for row in copies}
        if len(copies) != len(self.copies) or any(set(row["sequence"]) - set("ACGT") for row in copies):
            raise ValueError("Duplicate copy IDs or unknown DNA in corrected database")
        self.rows, self.examples, self.weights = {}, {}, {}
        self._aligned_columns = None
        self.tokens = {key: self.encode(row["sequence"]) for key, row in self.copies.items()}
        for fold in ["train", "validation", "test"]:
            rows = read_tsv(root / f"{fold}_pairs.tsv")
            examples = []
            for row in rows:
                for key in ["source_start", "source_end", "target_start", "target_end", "target_length", "shared_known_bases", "internal_gap_bases"]:
                    row[key] = int(row[key])
                for key in ["distance", "aligned_identity", "evaluation_weight"]:
                    row[key] = float(row[key])
                source = self.copies[row["source_id"]]["sequence"]
                target_full = self.copies[row["target_id"]]["sequence"]
                target = target_full[row["target_start"]:row["target_end"]]
                if not (0 <= row["source_start"] < row["source_end"] <= len(source)):
                    raise ValueError("Source interval is outside its observed record")
                if not (0 <= row["target_start"] < row["target_end"] <= len(target_full)) or len(target) != row["target_length"]:
                    raise ValueError("Incorrect target interval")
                if row["distance"] < 0 or not np.isfinite(row["distance"]):
                    raise ValueError("Invalid tree distance")
                examples.append(Example(source, target, row["source_start"], row["source_end"], row["distance"]))
            weights = np.array(Weighting.weights(rows))
            if not np.allclose(weights, [r["evaluation_weight"] for r in rows], rtol=1e-8, atol=1e-12):
                raise ValueError("Manifest weights differ from the approved hierarchy")
            self.rows[fold], self.examples[fold], self.weights[fold] = rows, examples, weights
        development_ids = {r[k] for fold in ["train", "validation"] for r in self.rows[fold] for k in ["source_id", "target_id"]}
        test_ids = {r[k] for r in self.rows["test"] for k in ["source_id", "target_id"]}
        if development_ids & test_ids:
            raise ValueError("A test copy entered development")

    @staticmethod
    def encode(sequence):
        return torch.tensor(["ACGT".index(b) for b in sequence], dtype=torch.long)

    def batch(self, fold, indices, device):
        examples = [self.examples[fold][int(i)] for i in indices]
        x = torch.full((len(indices), max(len(e.source) for e in examples)), PAD, dtype=torch.long)
        y = torch.full((len(indices), max(len(e.target) for e in examples)), PAD, dtype=torch.long)
        region = torch.zeros_like(x)
        for j, (idx, e) in enumerate(zip(indices, examples)):
            row = self.rows[fold][int(idx)]
            x[j, :len(e.source)] = self.tokens[row["source_id"]]
            y[j, :len(e.target)] = self.tokens[row["target_id"]][row["target_start"]:row["target_end"]]
            region[j, e.source_start:e.source_end] = 1
        return {"source": x.to(device), "target": y.to(device), "region": region.to(device),
                "distance": torch.tensor([e.distance for e in examples], dtype=torch.float32, device=device)}

    def evaluation_batches(self, fold, batch_size, indices=None):
        indices = range(len(self.rows[fold])) if indices is None else indices
        ordered = sorted(indices, key=lambda i: max(len(self.examples[fold][i].source), len(self.examples[fold][i].target)))
        return [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]

    def base_categories(self, fold, index):
        """Classify target positions from the frozen MSA, for prediction diagnostics.

        0 = same aligned base, 1 = different aligned base, 2 = target insertion.
        This does not infer an ancestor or a direction of evolutionary change.
        Deletions have no target base and therefore no per-base target loss.
        """
        if self._aligned_columns is None:
            root = self.config.path_for("split").parent / "2026-11-16_joint_tree"
            receipt = json.loads((self.config.path_for("split") / "split_receipt.json").read_text())
            for name in ["joint_alignment.fa", "tips.tsv"]:
                path = root / name
                if sha256(path) != receipt["input_sha256"][str(path.relative_to(REPO))]:
                    raise ValueError("Frozen alignment provenance changed")
            names = {r["tip"]: r["copy_id"] for r in read_tsv(root / "tips.tsv")}
            self._aligned_columns = {}
            def consume(tip, pieces):
                if tip is None:
                    return
                # MAFFT emits lowercase DNA; case has no biological meaning.
                array = np.frombuffer("".join(pieces).upper().encode(), dtype=np.uint8)
                columns = np.flatnonzero(array != ord("-"))
                copy_id = names[tip]
                if bytes(array[columns]).decode() != self.copies[copy_id]["sequence"]:
                    raise ValueError("Aligned and observed DNA disagree")
                self._aligned_columns[copy_id] = columns
            tip, pieces = None, []
            with (root / "joint_alignment.fa").open() as handle:
                for line in handle:
                    if line.startswith(">"):
                        consume(tip, pieces)
                        tip, pieces = line[1:].strip().split()[0], []
                    else:
                        pieces.append(line.strip())
                consume(tip, pieces)
        row = self.rows[fold][index]
        xcolumns = self._aligned_columns[row["source_id"]]
        ycolumns = self._aligned_columns[row["target_id"]][row["target_start"]:row["target_end"]]
        positions = np.searchsorted(xcolumns, ycolumns)
        safe = positions.clip(max=len(xcolumns) - 1)
        shared = (positions < len(xcolumns)) & (xcolumns[safe] == ycolumns)
        source = np.frombuffer(self.copies[row["source_id"]]["sequence"].encode(), dtype=np.uint8)
        target = np.frombuffer(self.examples[fold][index].target.encode(), dtype=np.uint8)
        return np.where(shared, (source[safe] != target).astype(int), 2)

    def prepare(self):
        """Freeze the mutation panel before model outcomes are available."""
        config = self.config
        groups = defaultdict(list)
        for idx, row in enumerate(self.rows["test"]):
            key = f'{config.values["mutations"]["selection_seed"]}:{row["pair_id"]}:{row["direction"]}'
            groups[row["target_species"]].append((hashlib.sha256(key.encode()).hexdigest(), idx))
        for values in groups.values():
            values.sort(reverse=True)
        chosen, seen = [], set()
        while len(chosen) < config.values["mutations"]["panel_size"]:
            progress = False
            for species in sorted(groups):
                while groups[species]:
                    _, idx = groups[species].pop()
                    row = self.rows["test"][idx]
                    if row["pair_id"] not in seen:
                        chosen.append({"test_row_index": idx, **row})
                        seen.add(row["pair_id"])
                        progress = True
                        break
                if len(chosen) == config.values["mutations"]["panel_size"]:
                    break
            if not progress:
                break
        write_tsv(config.results / "mutation_panel.tsv", chosen)
        receipt = {"input_sha256": self.hashes, "copies": len(self.copies),
                   "directed_pairs": {fold: len(rows) for fold, rows in self.rows.items()},
                   "mutation_panel_sha256": sha256(config.results / "mutation_panel.tsv"),
                   "mutation_panel_selection_uses_model_scores": False,
                   "scope": config.values["scope"]}
        save_json(config.results / "preparation.json", receipt)
        return receipt


class BalancedSampler:
    """Weighted sampling with replacement, then length bucketing within each draw.

    Every draw is consumed once; bucketing changes order, not inclusion weights.
    Counts describe actual examples used, including repeated weighted draws.
    """
    def __init__(self, dataset, seed, batch_size, bucket_size=64):
        self.dataset, self.batch_size = dataset, batch_size
        self.bucket_size = bucket_size
        self.rng = np.random.default_rng(seed)
        self.queue = []
        self.counts = np.zeros(len(dataset.rows["train"]), dtype=np.int64)

    def next(self):
        if not self.queue:
            pool = self.rng.choice(len(self.counts), self.bucket_size, p=self.dataset.weights["train"])
            batches = self.dataset.evaluation_batches("train", self.batch_size, pool.tolist())
            self.rng.shuffle(batches)
            self.queue = batches
        indices = self.queue.pop()
        np.add.at(self.counts, indices, 1)
        return indices

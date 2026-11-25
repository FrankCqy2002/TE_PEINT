"""Read frozen pairs, crop both partners, and construct causal target prefixes."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import torch
from torch.utils.data import Dataset, DataLoader

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
sys.path.insert(0, str(EXPERIMENT / "model"))
from network import BOS, END, PAD


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class RegionPair:
    """One existing directed example, retaining its exact manifest identity."""

    pair_id: str
    direction: int
    source_id: str
    target_id: str
    source: str
    target: str
    distance: float
    evaluation_weight: float


class RegionDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        return self.pairs[index]


class RegionCollator:
    """PAD is tensor bookkeeping; no target-length feature enters the model."""

    @staticmethod
    def letters(sequence):
        return torch.tensor(["ACGT".index(base) for base in sequence], dtype=torch.long)

    def __call__(self, examples):
        if not examples:
            raise ValueError("Cannot collate an empty batch")
        batch = len(examples)
        source = torch.full((batch, max(len(e.source) for e in examples)), PAD, dtype=torch.long)
        target_inputs = torch.full((batch, max(len(e.target) for e in examples) + 1), PAD, dtype=torch.long)
        labels = torch.full_like(target_inputs, PAD)
        for row, example in enumerate(examples):
            x, y = self.letters(example.source), self.letters(example.target)
            source[row, :len(x)] = x
            target_inputs[row, 0] = BOS
            target_inputs[row, 1:len(y) + 1] = y
            labels[row, :len(y)] = y
            labels[row, len(y)] = END
        return {"source": source, "target_inputs": target_inputs, "target_labels": labels,
                "distance": torch.tensor([e.distance for e in examples], dtype=torch.float32)}


class FrozenRegionPairs:
    """Verify split provenance before reading; never re-pair or re-split copies."""

    def __init__(self, config):
        self.config = config
        root = REPO / config["paths"]["split"]
        copies_path = REPO / config["paths"]["copies"]
        receipt_path = root / "split_receipt.json"
        receipt = json.loads(receipt_path.read_text())
        expected = receipt["input_sha256"] | receipt["output_sha256"]
        self.input_hashes = {}
        for path in [copies_path, *(root / f"{fold}_pairs.tsv" for fold in ("train", "validation", "test"))]:
            key = str(path.relative_to(REPO))
            self.input_hashes[key] = sha256(path)
            if self.input_hashes[key] != expected[key]:
                raise ValueError(f"Frozen split input has changed: {key}")
        self.input_hashes[str(receipt_path.relative_to(REPO))] = sha256(receipt_path)
        copies = [json.loads(line) for line in copies_path.read_text().splitlines()]
        self.copies = {r["copy_id"]: r["sequence"] for r in copies}
        if len(copies) != len(self.copies) or any(set(s) - set("ACGT") for s in self.copies.values()):
            raise ValueError("Expected unique known-DNA records")
        self.rows, self.folds = {}, {}
        for fold in ("train", "validation", "test"):
            with (root / f"{fold}_pairs.tsv").open() as handle:
                self.rows[fold] = list(csv.DictReader(handle, delimiter="\t"))
            pairs = []
            for row in self.rows[fold]:
                selected = []
                for role in ("source", "target"):
                    sequence = self.copies[row[f"{role}_id"]]
                    start, end = int(row[f"{role}_start"]), int(row[f"{role}_end"])
                    if not 0 <= start < end <= len(sequence):
                        raise ValueError(f"Invalid {role} interval")
                    selected.append(sequence[start:end])
                if len(selected[1]) != int(row["target_length"]):
                    raise ValueError("Target length differs from the frozen manifest")
                distance, weight = float(row["distance"]), float(row["evaluation_weight"])
                if not math.isfinite(distance) or distance < 0 or not math.isfinite(weight) or weight <= 0:
                    raise ValueError("Invalid distance or evaluation weight")
                pairs.append(RegionPair(row["pair_id"], int(row["direction"]), row["source_id"], row["target_id"],
                                        *selected, distance, weight))
            if not math.isclose(sum(p.evaluation_weight for p in pairs), 1, abs_tol=1e-8):
                raise ValueError("Evaluation weights do not sum to one")
            self.folds[fold] = RegionDataset(pairs)
        development = {i for f in ("train", "validation") for p in self.folds[f].pairs for i in (p.source_id, p.target_id)}
        test = {i for p in self.folds["test"].pairs for i in (p.source_id, p.target_id)}
        if development & test:
            raise ValueError("A test sequence entered development")
        median = statistics.median(p.distance for p in self.folds["train"].pairs)
        if not math.isclose(median, config["model"]["distance_reference_median"], rel_tol=1e-12):
            raise ValueError("Distance scaling differs from the training-only median")

    def loader(self, fold, seed=None):
        """Ordinary shuffled training loader: every fixed pair once per epoch."""
        if fold not in self.folds:
            raise KeyError(fold)
        proposal = self.config["training_proposal"]
        generator = torch.Generator().manual_seed(proposal["seed"] if seed is None else seed)
        return DataLoader(self.folds[fold], batch_size=proposal["batch_size"], shuffle=fold == "train",
                          drop_last=False, generator=generator, num_workers=0, collate_fn=RegionCollator())

    def verify_unchanged(self):
        for path, digest in self.input_hashes.items():
            if sha256(REPO / path) != digest:
                raise ValueError(f"Input changed during checks: {path}")

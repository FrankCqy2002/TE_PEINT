"""Frozen evolutionary pairs and source-only masked-pretraining data.

The evolutionary manifests stay unchanged. Pretraining exposes only the source
role from existing training rows and a separately documented source-validation
view; it never adds training targets or test sequences to its corpus.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch
from torch.utils.data import DataLoader, Dataset

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
# Keep data preparation independent of importing a neural model or checkpoint.
# The model uses the same A/C/G/T=0..3, END=4, PAD=5, BOS=6 convention.
END, PAD, BOS = 4, 5, 6


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sequence_hash(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


@dataclass(frozen=True)
class RegionPair:
    """One unchanged directed example with both partners already cropped."""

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
    """Shift the target once; target length determines padding, not a feature."""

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
    """Verify existing pair provenance, preserving all rows and their order."""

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
                raise ValueError("Recorded evaluation weights do not sum to one")
            self.folds[fold] = RegionDataset(pairs)
        development = {i for f in ("train", "validation") for p in self.folds[f].pairs for i in (p.source_id, p.target_id)}
        test = {i for p in self.folds["test"].pairs for i in (p.source_id, p.target_id)}
        if development & test:
            raise ValueError("A test sequence ID entered development")
        median = statistics.median(p.distance for p in self.folds["train"].pairs)
        if not math.isclose(median, config["model"]["distance_reference_median"], rel_tol=1e-12):
            raise ValueError("Distance scaling differs from the training-only median")

    def loader(self, fold, seed=None):
        settings = self.config["training"]
        generator = torch.Generator().manual_seed(settings["seed"] if seed is None else seed)
        return DataLoader(self.folds[fold], batch_size=settings["batch_size"], shuffle=fold == "train",
                          drop_last=False, generator=generator, num_workers=0, collate_fn=RegionCollator())

    def verify_unchanged(self):
        for path, digest in self.input_hashes.items():
            if sha256(REPO / path) != digest:
                raise ValueError(f"Input changed during preparation: {path}")


@dataclass(frozen=True)
class SourceExample:
    """Source-only view: no partner DNA, distance, or evolutionary target labels."""

    copy_id: str
    source_start: int
    source_end: int
    sequence: str
    original_row_index: int
    fold: str


class SourceDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class MaskedSourceCollator:
    """Fresh training masks or reproducible per-example validation masks.

    The validation seed includes copy identity, interval and DNA digest. A local
    generator makes the mask independent of batch/order and of global RNG state.
    Returned source IDs are reconstruction labels; the model must replace hidden
    letters with its MASK representation BEFORE embedding/convolution.
    """

    def __init__(self, mask_probability=0.15, *, fixed=False, seed=17):
        self.mask_probability = float(mask_probability)
        if not 0 <= self.mask_probability <= 1:
            raise ValueError("Mask probability must be in [0,1]")
        self.fixed, self.seed = bool(fixed), int(seed)

    def mask_for(self, example):
        generator = None
        if self.fixed:
            identity = json.dumps([self.seed, example.copy_id, example.source_start,
                                   example.source_end, sequence_hash(example.sequence)], separators=(",", ":"))
            local_seed = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest()[:8], "big")
            generator = torch.Generator().manual_seed(local_seed)
        return torch.rand(len(example.sequence), generator=generator) < self.mask_probability

    def __call__(self, examples):
        if not examples:
            raise ValueError("Cannot collate an empty source batch")
        source = torch.full((len(examples), max(len(e.sequence) for e in examples)), PAD, dtype=torch.long)
        hidden = torch.zeros_like(source, dtype=torch.bool)
        for row, example in enumerate(examples):
            source[row, :len(example.sequence)] = RegionCollator.letters(example.sequence)
            hidden[row, :len(example.sequence)] = self.mask_for(example)
        return {"source": source, "hidden": hidden}


class PretrainingSources:
    """Retain all original training sources; filter only the MLM validation view."""

    def __init__(self, data, config):
        settings = config["pretraining"]
        if settings["include_training_target_role"] or settings["deduplicate_training_sequences"] or settings["use_test_sequences"]:
            raise ValueError("This protocol requires original training-source rows only, without deduplication")
        if settings["validation_match_orientations"] != "exact_and_reverse_complement":
            raise ValueError("Validation matching must check both DNA orientations")
        self.config = config
        self.input_hashes = dict(data.input_hashes)
        self.phase2_validation_rows = len(data.folds["validation"])

        def sources(fold):
            return [SourceExample(pair.source_id, int(row["source_start"]), int(row["source_end"]),
                                  pair.source, i, fold)
                    for i, (pair, row) in enumerate(zip(data.folds[fold].pairs, data.rows[fold]))]

        train = sources("train")
        training_rows_by_sequence = {}
        for item in train:
            training_rows_by_sequence.setdefault(item.sequence, []).append(item.original_row_index)
        self.training_distinct_DNA = len(training_rows_by_sequence)
        self.exclusions, validation = [], []
        for item in sources("validation"):
            matches = training_rows_by_sequence.get(item.sequence)
            reason = "exact_training_source_DNA_match" if matches is not None else None
            if matches is None:
                matches = training_rows_by_sequence.get(reverse_complement(item.sequence))
                if matches is not None:
                    reason = "reverse_complement_training_source_DNA_match"
            if matches is not None and settings["validation_exclude_training_sequence_matches"]:
                self.exclusions.append({"validation_row_index": item.original_row_index, "source_id": item.copy_id,
                                        "source_start": item.source_start, "source_end": item.source_end,
                                        "source_length": len(item.sequence), "sequence_sha256": sequence_hash(item.sequence),
                                        "exclusion_reason": reason, "matching_training_source_rows": len(matches),
                                        "first_matching_training_source_row": matches[0]})
            else:
                validation.append(item)
        # Do not retain `data`: the pretrainer gets source-only records and has
        # no route through this object to evolutionary targets or the test fold.
        self.folds = {"train": SourceDataset(train), "validation": SourceDataset(validation)}

    def collator(self, fold):
        if fold not in self.folds:
            raise KeyError("Pretraining has training/validation sources only, never a test loader")
        settings = self.config["pretraining"]
        return MaskedSourceCollator(settings["mask_probability"], fixed=fold == "validation",
                                    seed=settings["validation_mask_seed"])

    def loader(self, fold, seed=None):
        collator = self.collator(fold)
        settings = self.config["training"]
        generator = torch.Generator().manual_seed(settings["seed"] if seed is None else seed)
        return DataLoader(self.folds[fold], batch_size=settings["batch_size"], shuffle=fold == "train",
                          drop_last=False, generator=generator, num_workers=0, collate_fn=collator)

    def verify_unchanged(self):
        for path, digest in self.input_hashes.items():
            if sha256(REPO / path) != digest:
                raise ValueError(f"Input changed during preparation: {path}")

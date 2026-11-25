"""Explicit paths, atomic receipts, and immutable imports for the fragment study."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def read_tsv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Config:
    """Resolve repository paths independently of the caller's working directory."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.values = yaml.safe_load(self.path.read_text())

    def path_for(self, name):
        value = Path(self.values["paths"][name])
        return value if value.is_absolute() else REPO / value

    @property
    def output(self):
        return self.path_for("processed")

    def copies(self):
        with (self.path_for("input") / "copies.jsonl").open() as handle:
            return [json.loads(line) for line in handle]


class UnionFind:
    """Connected components; unknown metadata must never become a shared key."""

    def __init__(self, names):
        self.parent = {name: name for name in names}

    def find(self, name):
        root = name
        while root != self.parent[root]:
            root = self.parent[root]
        while name != root:
            name, self.parent[name] = self.parent[name], root
        return root

    def join(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

"""Local paths, atomic receipts, and explicitly named legacy imports."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import yaml

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]


def import_file(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_tsv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an ambiguous empty table")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


class Config:
    def __init__(self, path=None):
        self.path = Path(path or EXPERIMENT / "config/workflow.yaml").resolve()
        self.values = yaml.safe_load(self.path.read_text())

    def path_for(self, key):
        return REPO / self.values["paths"][key]

    @property
    def results(self):
        return self.path_for("results")


class Deadline:
    """Cooperative checks complement the parent's hard process-group timeout."""
    def __init__(self):
        self.end = float(os.environ.get("LTR_DEADLINE_UNIX", "inf"))

    def check(self, reserve=30):
        if time.time() + reserve >= self.end:
            raise TimeoutError("Campaign/stage deadline reached; no further work authorized")


def tracker(config):
    module = import_file("ltr17_online_tracking", REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py")
    return module.WandbTracker(config.values["wandb"], config.results / "tracking")

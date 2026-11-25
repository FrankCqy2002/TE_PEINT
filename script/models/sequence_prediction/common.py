"""Small, explicit I/O and provenance helpers shared by CLI stages."""

from __future__ import annotations
import csv
import gzip
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seqhash(seq: str) -> str:
    return hashlib.sha256(seq.encode()).hexdigest()


def read_table(path: Path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_table(path: Path, rows: list[dict], fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


class WorkflowConfig:
    """Resolve all paths relative to the experiment root, never shell cwd."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self.values = yaml.safe_load(self.path.read_text())

    def path_for(self, key: str) -> Path:
        value = Path(self.values["paths"][key])
        return value if value.is_absolute() else (ROOT / value).resolve()

    @property
    def output(self):
        return self.path_for("processed")


def reverse_complement(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]

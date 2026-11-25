"""Independently read back DNA, masks, names and distances from saved tree files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from Bio import Phylo, SeqIO

sys.setrecursionlimit(30000)
REPO = Path(__file__).resolve().parents[5]


class TreeReadbackAudit:
    """Check saved outputs without calling the inference or indexing implementation."""

    def __init__(self, path):
        self.config_path = Path(path).resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        self.data = REPO / self.config["paths"]["processed"]
        self.results = REPO / self.config["paths"]["results"]

    @staticmethod
    def fasta(path):
        records = list(SeqIO.parse(path, "fasta"))
        output = {r.id: str(r.seq).upper() for r in records}
        if len(records) != len(output):
            raise ValueError("Duplicate FASTA identifiers")
        return output

    @staticmethod
    def verify_hashes(items):
        for name, expected in items.items():
            with (REPO / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum changed: {name}")

    def run(self):
        source = REPO / self.config["paths"]["input"]
        copies = [json.loads(line) for line in (source / "copies.jsonl").open()]
        with (self.data / "tips.tsv").open() as handle:
            tips = {r["tip"]: r for r in csv.DictReader(handle, delimiter="\t")}
        by_copy = {r["copy_id"]: r for r in copies}
        aligned = self.fasta(self.data / "joint_alignment.fa")
        assert len(tips) == len(copies) == len(by_copy) == 15474
        assert set(aligned) == set(tips)
        assert {r["copy_id"] for r in tips.values()} == set(by_copy)
        assert all(
            aligned[n].replace("-", "") == by_copy[r["copy_id"]]["sequence"]
            for n, r in tips.items()
        )
        assert all(
            not set(r["sequence"]) - set("ACGT")
            and not r["chromosome"].endswith("_alt")
            for r in copies
        )
        names = list(aligned)
        matrix = np.stack(
            [np.frombuffer(aligned[n].encode(), dtype="S1") for n in names]
        )
        observed = matrix != b"-"
        coverage = observed.mean(axis=0)
        for threshold in self.config["processing"]["occupancy_sensitivity"]:
            tag = f"joint_occ{int(threshold * 100)}"
            columns = json.loads((self.data / f"{tag}.columns.json").read_text())[
                "columns_zero_based"
            ]
            assert columns == np.flatnonzero(coverage >= threshold).tolist()
            masked = self.fasta(self.data / f"{tag}.fa")
            assert set(masked) == set(names)
            assert all(
                masked[n] == "".join(aligned[n][i] for i in columns) for n in names
            )
        chosen = f"joint_occ{int(100 * self.config['processing']['selected_tree_occupancy'])}"
        assert (self.data / "selected_tree.nwk").read_bytes() == (
            self.data / f"{chosen}.nwk"
        ).read_bytes()
        tree = Phylo.read(self.data / "selected_tree.nwk", "newick")
        assert len(tree.get_terminals()) == len(tips)
        assert {n.name for n in tree.get_terminals()} == set(tips)
        assert all(
            n.branch_length is not None
            and np.isfinite(n.branch_length)
            and n.branch_length >= 0
            for n in tree.find_clades()
            if n is not tree.root
        )
        labelled = Phylo.read(self.data / "selected_tree_copy_names.nwk", "newick")
        assert {n.name for n in labelled.get_terminals()} == {
            r["species"] + "|" + r["copy_id"] for r in tips.values()
        }
        assert len(labelled.get_terminals()) == len(tips)
        id_to_tip = {r["copy_id"]: n for n, r in tips.items()}
        with (self.results / "sampled_pair_distances.tsv").open() as handle:
            pairs = list(csv.DictReader(handle, delimiter="\t"))
        # Direct BioPython path summation is independent of the build script's TreeIndex.
        checked = np.linspace(0, len(pairs) - 1, 24, dtype=int)
        for i in checked:
            row = pairs[i]
            a, b = id_to_tip[row["source_id"]], id_to_tip[row["target_id"]]
            expected = float(row[chosen])
            assert np.isclose(tree.distance(a, b), expected, atol=1e-10, rtol=1e-10)
            x, y = (tips[n]["species"] + "|" + tips[n]["copy_id"] for n in (a, b))
            assert np.isclose(labelled.distance(x, y), expected, atol=1e-10, rtol=1e-10)
        report = json.loads((self.results / "tree_report.json").read_text())
        for items in (
            report["artifact_sha256"],
            report["provenance"]["source_sha256"],
            report["provenance"]["protected_artifacts"],
        ):
            self.verify_hashes(items)
        result = {
            "status": "passed",
            "copies": len(copies),
            "original_DNA_preserved": True,
            "all_coverage_masks_recomputed": True,
            "selected_tree_and_readable_names_verified": True,
            "independent_distance_checks": len(checked),
            "historical_artifact_checksums_passed": True,
            "biological_ground_truth_validated": False,
        }
        (self.results / "verification.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    TreeReadbackAudit(args.config).run()

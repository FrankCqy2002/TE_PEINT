"""Verify a completed benchmark's rows, aggregate, probability and provenance."""
from __future__ import annotations

import csv
import json
import math

import yaml

from classical import joint_negative_log_probability, Transducer
from dataset import EXPERIMENT, REPO, FrozenRegionPairs, sha256


class BaselineResultAudit:
    def run(self):
        config = yaml.safe_load((EXPERIMENT / "config/workflow.yaml").read_text())
        settings = yaml.safe_load((EXPERIMENT / "config/baseline.yaml").read_text())
        data = FrozenRegionPairs(config)
        output = REPO / settings["output"]
        fit = json.loads((output / "fit.json").read_text())
        summary = json.loads((output / "summary.json").read_text())
        status = json.loads((output / "status.json").read_text())
        assert fit["optimizer_success"] and fit["fit_fold"] == "train"
        assert fit["all_training_rows_used"] and fit["training_rows"] == len(data.folds["train"])
        assert not fit["test_used_for_fitting"] and not fit["target_length_conditioning"]
        assert status["status"] == summary["status"] == "complete"
        for path, digest in fit["source_hashes"].items():
            assert sha256(REPO / path) == digest, path
        assert summary["fit_sha256"] == sha256(output / "fit.json")
        assert summary["test_scores_sha256"] == sha256(output / "test_scores.tsv")
        assert summary["input_hashes"] == fit["input_hashes"] == data.input_hashes
        with (output / "test_scores.tsv").open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        pairs = data.folds["test"].pairs
        assert len(rows) == len(pairs) == summary["pairs"]
        for i, (row, pair) in enumerate(zip(rows, pairs)):
            assert int(row["row_index"]) == i
            for key in ["pair_id", "source_id", "target_id"]:
                assert row[key] == getattr(pair, key)
            assert int(row["direction"]) == pair.direction
            assert int(row["target_length"]) == len(pair.target)
            assert int(row["source_length"]) == len(pair.source)
            assert float(row["distance"]) == pair.distance
            assert math.isclose(float(row["joint_bits"]), float(row["negative_log_probability"]) / math.log(2), rel_tol=1e-13, abs_tol=1e-13)
        bits = math.fsum(float(r["joint_bits"]) for r in rows)
        bases = sum(len(p.target) for p in pairs)
        assert bases == summary["target_DNA_bases"]
        assert math.isclose(bits / bases, summary["joint_bpb"], rel_tol=1e-13)
        # One ordinary row, the longest target, and a zero-distance row (if any).
        # These are numerical checks only; no fit or architecture selection occurs.
        selected = {0, max(range(len(pairs)), key=lambda i: len(pairs[i].target))}
        zero_distance = next((i for i, p in enumerate(pairs) if p.distance == 0), None)
        if zero_distance is not None:
            selected.add(zero_distance)
        for i in sorted(selected):
            p = pairs[i]
            nll = joint_negative_log_probability(p.source, p.target, p.distance, fit["rates"])
            assert math.isclose(nll, float(rows[i]["negative_log_probability"]), abs_tol=1e-10, rel_tol=1e-12)
            model = Transducer(*fit["rates"])
            conditional = model.log_probability(p.source, p.target, p.distance)
            length = model.log_length_probability(len(p.source), len(p.target), p.distance)
            assert math.isclose(-nll, conditional + length, abs_tol=1e-10)
        data.verify_unchanged()
        report = {"status": "passed", "training_rows": len(data.folds["train"]),
                  "test_rows_verified": len(rows), "target_DNA_bases": bases,
                  "joint_bpb": bits / bases, "numerically_recomputed_test_rows": sorted(selected),
                  "probability": "joint_sequence_including_termination",
                  "source_script_sha256": sha256(__file__), "test_scores_sha256": summary["test_scores_sha256"],
                  "summary_sha256": sha256(output / "summary.json")}
        (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    BaselineResultAudit().run()

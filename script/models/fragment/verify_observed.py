"""Check revised likelihood software on real cached LTR inputs without training."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from common import EXPERIMENT, REPO, Config, import_file, save_json, sha256, text_hash

observed = import_file("verified_observed_model", EXPERIMENT / "model/observed.py")
baseline = import_file("verified_observed_baseline", EXPERIMENT / "model/baseline.py")
features = import_file("observed_feature_checks", EXPERIMENT / "scripts/features.py")


class VerifiedFeatureStore:
    """Validate provenance and each used source payload before expanding its taps."""

    def __init__(self, config):
        self.root = config.output / "features"
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.validation = json.loads((self.root / "validation.json").read_text())
        self.provenance = features.FeatureWorkflow(config).provenance()
        if (
            self.validation["status"] != "passed"
            or self.validation["provenance"] != self.provenance
        ):
            raise ValueError("No current verification for source-only CNN features")
        if sha256(self.root / "manifest.json") != self.validation["manifest_sha256"]:
            raise ValueError("The feature manifest changed after validation")
        if (
            sha256(config.path_for("input") / "copies.jsonl")
            != self.validation["input_sha256"]
        ):
            raise ValueError("The observed cohort changed after feature validation")

    def get(self, row):
        item = self.manifest[row["copy_id"]]
        sequence_hash = text_hash(row["sequence"])
        key = text_hash(
            json.dumps(
                dict(self.provenance, sequence_sha256=sequence_hash), sort_keys=True
            )
        )
        path = Path(item["file"])
        if (
            item["sequence_sha256"] != sequence_hash
            or item["key"] != key
            or path != self.root / (key + ".npz")
        ):
            raise ValueError("Feature cache does not belong to this source sequence")
        if sha256(path) != item["sha256"]:
            raise ValueError("Source feature checksum failed")
        with np.load(path, allow_pickle=False) as arrays:
            value = features.Encoder.expand(arrays)
        if value.shape != (len(row["sequence"]), 3712) or not np.isfinite(value).all():
            raise ValueError("Invalid source-coordinate features")
        return value


class ObservedObjectiveVerification:
    """Software checks are not a pilot, parameter fitting or predictive evidence."""

    def __init__(self, config):
        self.config = config
        self.results = config.path_for("results")
        self.results.mkdir(parents=True, exist_ok=True)

    def cases(self):
        copies = {r["copy_id"]: r for r in self.config.copies()}
        chosen = {}
        with (self.config.output / "diagnostic_pairs.tsv").open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if not row["source_start"] or float(row["distance_occ50"]) <= 0:
                    continue
                source = copies[row["source_id"]]
                target = copies[row["target_id"]]
                y = target["sequence"][
                    int(row["target_start"]) : int(row["target_end"])
                ]
                if not y or "N" in y:
                    continue
                item = (row, source, y)
                if "short_target" not in chosen or len(y) < len(
                    chosen["short_target"][2]
                ):
                    chosen["short_target"] = item
                if "long_source" not in chosen or len(source["sequence"]) > len(
                    chosen["long_source"][1]["sequence"]
                ):
                    chosen["long_source"] = item
                if int(row["internal_gap_bases"]) > 0:
                    chosen.setdefault("internal_indel", item)
                if "N" in source["sequence"]:
                    chosen.setdefault("source_unknown", item)
        if set(chosen) != {
            "short_target",
            "long_source",
            "internal_indel",
            "source_unknown",
        }:
            raise ValueError("Required real-sequence verification cases were not found")
        return chosen

    def run(self):
        if self.config.values["decisions"]["window_length_conditioning"] != "approved":
            raise ValueError("Observed-length objective has not been selected")
        command = [sys.executable, "-m", "pytest", "-q", str(EXPERIMENT / "checks")]
        result = subprocess.run(
            command, cwd=REPO, capture_output=True, text=True, check=False
        )
        (self.results / "observed_objective_tests.log").write_text(
            result.stdout + result.stderr
        )
        if result.returncode:
            raise RuntimeError(
                "Observed objective tests failed; see the recorded test log"
            )
        store = VerifiedFeatureStore(self.config)
        cases = self.cases()
        metadata = {}
        counts = {}
        model_settings = self.config.values["model"]
        transducer = baseline.ObservedLengthTransducer()
        for use_features in [False, True]:
            torch.manual_seed(self.config.values["processing"]["seed"])
            model = observed.ObservedRegionModel(model_settings, use_features).eval()
            before = {
                name: value.detach().clone() for name, value in model.named_parameters()
            }
            label = "with_CNN" if use_features else "without_CNN"
            counts[label] = model.parameter_counts()
            for name, (row, source, target) in cases.items():
                example = observed.ObservedExample(
                    source["sequence"],
                    target,
                    int(row["source_start"]),
                    int(row["source_end"]),
                    float(row["distance_occ50"]),
                )
                arrays = [store.get(source)] if use_features else None
                inputs, labels = observed.ObservedBatch.build([example], arrays)
                with torch.no_grad():
                    logits = model(**inputs)
                    scores = observed.ObservedRegionLoss.per_example(
                        logits, labels, require_known_targets=True
                    )
                if (
                    not torch.isfinite(scores["nll_nats"]).all()
                    or logits.shape[-1] != 4
                ):
                    raise AssertionError("Real-sequence forward check failed")
                if not np.isfinite(transducer.score(example)):
                    raise AssertionError(
                        "Real-sequence conditional baseline check failed"
                    )
                metadata[name] = {
                    "source_id": row["source_id"],
                    "target_id": row["target_id"],
                    "full_source_bases": len(example.source),
                    "target_observed_bases": len(target),
                    "source_interval": [example.source_start, example.source_end],
                    "unknown_source_bases": example.source.count("N"),
                    "CNN_source_hash": source["sequence_sha256"],
                    "distance_used_for_software_check_only": example.distance,
                }
            for name, value in model.named_parameters():
                torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        paths = [
            EXPERIMENT / "model/observed.py",
            EXPERIMENT / "model/baseline.py",
            EXPERIMENT / "scripts/verify_observed.py",
            EXPERIMENT / "scripts/common.py",
            EXPERIMENT / "scripts/features.py",
            EXPERIMENT / "scripts/regions.py",
            EXPERIMENT / "scripts/training_data.py",
            EXPERIMENT / "scripts/feature_store.py",
            EXPERIMENT / "scripts/batch_staging.py",
            EXPERIMENT / "scripts/device_staging.py",
            EXPERIMENT / "scripts/runtime_budget.py",
            EXPERIMENT / "scripts/run_training.py",
            EXPERIMENT / "scripts/readiness.py",
            observed.ATTENTION_SOURCE,
            *sorted((EXPERIMENT / "checks").glob("*.py")),
        ]
        receipt = {
            "status": "passed",
            "scope": "software_normalization_causality_and_real_input_forward_only",
            "config_sha256": sha256(self.config.path),
            "training_started": False,
            "optimizer_steps": 0,
            "baseline_fitted": False,
            "real_cases": metadata,
            "parameter_counts": counts,
            "frozen_cached_CNN_parameters": 28458400,
            "likelihood": "p(target_observed_region | full_source_LTR, source_interval, distance, observed_target_length)",
            "biological_EOS": False,
            "unknown_target_loss_is_exact_missing_sequence_marginal": False,
            "primary_evaluation_requires_known_DNA": True,
            "source_sha256": {str(p.relative_to(REPO)): sha256(p) for p in paths},
            "test_command": command,
            "test_log_sha256": sha256(self.results / "observed_objective_tests.log"),
            "upstream_preparation_receipt_sha256": sha256(
                self.results / "preparation_receipt.json"
            ),
            "data_inputs": {
                str(p.relative_to(REPO)): sha256(p)
                for p in [
                    self.config.path_for("input") / "copies.jsonl",
                    self.config.output / "diagnostic_pairs.tsv",
                    self.config.output / "features/validation.json",
                ]
            },
        }
        save_json(self.config.output / "model_verification.json", receipt)
        save_json(self.results / "observed_objective_verification.json", receipt)
        print(
            json.dumps(
                {
                    "status": receipt["status"],
                    "parameter_counts": counts,
                    "real_cases": metadata,
                    "optimizer_steps": 0,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    ObservedObjectiveVerification(Config(args.config)).run()

"""Time unchanged CPU batch assembly on real inputs without touching training."""

from __future__ import annotations

import argparse
import csv
import statistics
import time

import torch
from batch_staging import HostBatchBuilder, observed
from common import Config, save_json, sha256
from feature_store import CompactFeatureStore


class BatchStagingMeasurement:
    """Compare host implementations on fixed real cached DNA and CNN arrays."""

    def __init__(self, config):
        self.config = config

    def run(self):
        copies = {r["copy_id"]: r for r in self.config.copies()}
        rows = []
        with (self.config.output / "train_pairs.tsv").open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if 400 <= len(copies[row["source_id"]]["sequence"]) <= 600:
                    rows.append(row)
                    if len(rows) == self.config.values["train"]["batch_size"]:
                        break
        examples = [
            observed.ObservedExample(
                copies[r["source_id"]]["sequence"],
                copies[r["target_id"]]["sequence"][
                    int(r["target_start"]) : int(r["target_end"])
                ],
                int(r["source_start"]),
                int(r["source_end"]),
                float(r["distance"]),
            )
            for r in rows
        ]
        store = CompactFeatureStore(self.config)
        features = [store.get(copies[r["source_id"]]) for r in rows]
        # Explicitly use the observed live setting for both implementations.
        torch.set_num_threads(self.config.values["processing"]["threads"])
        reference, targets = observed.ObservedBatch.build(examples, features)
        measurements = {"torch_host": [], "numpy_host": []}
        for repeat in range(12):
            builders = [
                ("torch_host", observed.ObservedBatch),
                ("numpy_host", HostBatchBuilder),
            ]
            if repeat % 2:
                builders.reverse()
            for name, builder in builders:
                start = time.perf_counter()
                inputs, labels = builder.build(examples, features)
                elapsed = time.perf_counter() - start
                # Check each actual batch, outside the timed interval.
                assert set(inputs) == set(reference)
                assert torch.equal(labels, targets)
                for key in inputs:
                    assert inputs[key].dtype == reference[key].dtype
                    assert torch.equal(inputs[key], reference[key])
                if repeat >= 2:
                    measurements[name].append(elapsed)
        report = {
            "status": "passed",
            "scope": "CPU input assembly only; no model or optimizer updates",
            "exact_equal_tensors_every_measured_batch": True,
            "actual_CPU_threads": torch.get_num_threads(),
            "batch_size": len(rows),
            "source_ids": [r["source_id"] for r in rows],
            "target_bases": sum(len(x.target) for x in examples),
            "seconds_per_batch": {
                name: {
                    "median": statistics.median(values),
                    "min": min(values),
                    "max": max(values),
                }
                for name, values in measurements.items()
            },
            "implementation_source_sha256": sha256(
                __file__.replace("measure_batch_staging.py", "batch_staging.py")
            ),
            "measurement_source_sha256": sha256(__file__),
            "live_training_process_changed": False,
        }
        save_json(
            self.config.path_for("results") / "batch_staging_measurement.json", report
        )
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    BatchStagingMeasurement(Config(args.config)).run()

"""Measure warm compact-cache forward/backward speed without optimizer updates."""

from __future__ import annotations

import argparse
import csv
import itertools
import time

import numpy as np
import torch
from common import Config, save_json, sha256
from feature_store import CompactFeatureStore
from training_data import observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = Config(args.config)
    torch.set_num_threads(config.values["train"]["cpu_threads"])
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required to estimate GPU training speed")
    copies = {r["copy_id"]: r for r in config.copies()}
    with (config.output / "train_pairs.tsv").open() as handle:
        # Fixed manifest rows, chosen without seeing losses or model outcomes.
        rows = list(itertools.islice(csv.DictReader(handle, delimiter="\t"), 16))[1::4]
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
    store = CompactFeatureStore(config)
    for row in rows:
        store.get(copies[row["source_id"]])
    measurements = []
    for use_features in [False, True]:
        torch.manual_seed(17)
        model = (
            observed.ObservedRegionModel(config.values["model"], use_features)
            .cuda()
            .train()
        )
        before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        seconds = []
        for iteration in range(60):
            torch.cuda.synchronize()
            start = time.monotonic()
            # Re-expanding compact arrays models a miss in the expanded-map LRU.
            arrays = (
                [store.get(copies[r["source_id"]]) for r in rows]
                if use_features
                else None
            )
            inputs, labels = observed.ObservedBatch.build(examples, arrays)
            inputs = {k: v.cuda() for k, v in inputs.items()}
            model.zero_grad(set_to_none=True)
            loss = observed.ObservedRegionLoss.per_example(
                model(**inputs), labels.cuda()
            )["bits_per_known_base"].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.values["train"]["clip_norm"],
                error_if_nonfinite=True,
            )
            torch.cuda.synchronize()
            if iteration >= 10:
                seconds.append(time.monotonic() - start)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value.cpu(), before[key], rtol=0, atol=0)
        tokens = sum(len(e.target) for e in examples)
        measurements.append(
            {
                "model": "with_CNN" if use_features else "without_CNN",
                "tokens_per_batch": tokens,
                "mean_batch_seconds": float(np.mean(seconds)),
                "tokens_per_second": tokens / float(np.mean(seconds)),
                "source_lengths": [len(e.source) for e in examples],
                "target_lengths": [len(e.target) for e in examples],
                "optimizer_steps": 0,
                "parameters_unchanged": True,
            }
        )
        del model
        torch.cuda.empty_cache()
    projected = sum(
        config.values["train"]["target_token_budget"] / r["tokens_per_second"]
        for r in measurements
    ) * len(config.values["train"]["seeds"])
    report = {
        "status": "passed",
        "config_sha256": sha256(config.path),
        "measurements": measurements,
        "projected_full_forward_backward_hours": projected / 3600,
        "excludes_optimizer_step_validation_cold_feature_reads_baseline_and_test": True,
        "fixed_batch_estimate_not_a_guarantee": True,
        "compact_cache": store.statistics(),
    }
    save_json(config.path_for("results") / "cached_runtime_measurement.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()

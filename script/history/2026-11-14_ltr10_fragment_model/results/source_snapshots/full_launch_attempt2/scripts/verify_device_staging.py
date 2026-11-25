"""Verify exact real inputs and model gradients, then time device feature staging.

No optimizer is constructed and no trained checkpoint is changed. Timing uses
real training pairs and the actual model architecture, independently of the
live training worker. This is implementation verification, not a new pilot.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
from batch_staging import observed
from common import Config, save_json, sha256
from device_staging import DeviceBatchBuilder, DeviceFeatureCache
from feature_store import CompactFeatureStore


class DeviceStagingVerification:
    """Compare legacy and new storage paths before allowing their use in training."""

    def __init__(self, config):
        self.config = config
        torch.set_num_threads(config.values["train"]["cpu_threads"])
        self.device = torch.device("cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError("This verification requires the real CUDA device")
        self.copies = config.copies()
        self.store = CompactFeatureStore(config)
        self.cache = DeviceFeatureCache(self.store, self.device)

    def build(self, name, examples, rows, arrays):
        if name == "device_compact":
            return DeviceBatchBuilder.build(
                examples, rows, self.store, self.device, self.cache
            )
        inputs, labels = observed.ObservedBatch.build(examples, arrays)
        return {key: value.to(self.device) for key, value in inputs.items()}, labels.to(
            self.device
        )

    def run(self):
        ordered = sorted(self.copies, key=lambda r: len(r["sequence"]))
        cases = [
            ordered[0],
            ordered[-1],
            next(r for r in ordered if "N" in r["sequence"]),
            next(r for r in ordered if r["strand"] == "-" and len(r["sequence"]) % 2),
        ]
        examples = [
            observed.ObservedExample(
                r["sequence"], "ACGNTACGT", 1, len(r["sequence"]) - 1, 0.2
            )
            for r in cases
        ]
        arrays = [self.store.get(r) for r in cases]
        old_inputs, old_target = self.build("host_expanded", examples, cases, arrays)
        new_inputs, new_target = self.build("device_compact", examples, cases, arrays)
        assert set(old_inputs) == set(new_inputs)
        assert torch.equal(old_target, new_target)
        for key in old_inputs:
            assert old_inputs[key].dtype == new_inputs[key].dtype
            assert torch.equal(old_inputs[key], new_inputs[key]), key
        torch.manual_seed(17)
        model = observed.ObservedRegionModel(self.config.values["model"], True).to(
            self.device
        )
        before = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        model.train()
        torch.cuda.manual_seed_all(1234)
        first = model(**old_inputs)
        observed.ObservedRegionLoss.per_example(first, old_target)[
            "bits_per_known_base"
        ].mean().backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        model.zero_grad(set_to_none=True)
        torch.cuda.manual_seed_all(1234)
        second = model(**new_inputs)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        observed.ObservedRegionLoss.per_example(second, new_target)[
            "bits_per_known_base"
        ].mean().backward()
        new_gradients = {}
        gradient_error = 0.0
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                gradient_error = max(
                    gradient_error,
                    float((parameter.grad - gradients[name]).abs().max()),
                )
                new_gradients[name] = parameter.grad.detach().clone()
        # CUDA reductions can vary at float32 roundoff even for identical
        # inputs. Measure the original path twice to distinguish that existing
        # variation from an implementation error in the new storage path.
        model.zero_grad(set_to_none=True)
        torch.cuda.manual_seed_all(1234)
        repeated = model(**old_inputs)
        torch.testing.assert_close(first, repeated, rtol=0, atol=0)
        observed.ObservedRegionLoss.per_example(repeated, old_target)[
            "bits_per_known_base"
        ].mean().backward()
        reference_repeat_error = max(
            float((parameter.grad - gradients[name]).abs().max())
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        )
        for name, value in new_gradients.items():
            torch.testing.assert_close(value, gradients[name], rtol=2e-6, atol=1e-7)
        assert gradient_error <= 10 * reference_repeat_error + 1e-7
        del first, second, repeated, old_inputs, new_inputs, gradients, new_gradients
        # Typical training lengths for timings; the edge cases above test shapes.
        by_id = {r["copy_id"]: r for r in self.copies}
        pairs = []
        with (self.config.output / "train_pairs.tsv").open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if 400 <= len(by_id[row["source_id"]]["sequence"]) <= 600:
                    pairs.append(row)
                    if len(pairs) == 4:
                        break
        rows = [by_id[r["source_id"]] for r in pairs]
        examples = [
            observed.ObservedExample(
                by_id[r["source_id"]]["sequence"],
                by_id[r["target_id"]]["sequence"][
                    int(r["target_start"]) : int(r["target_end"])
                ],
                int(r["source_start"]),
                int(r["source_end"]),
                float(r["distance"]),
            )
            for r in pairs
        ]
        arrays = [self.store.get(r) for r in rows]
        timings = {"host_expanded": [], "device_compact": []}
        for repeat in range(14):
            order = list(timings)
            if repeat % 2:
                order.reverse()
            for name in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                inputs, labels = self.build(name, examples, rows, arrays)
                model.zero_grad(set_to_none=True)
                prediction = model(**inputs)
                observed.ObservedRegionLoss.per_example(prediction, labels)[
                    "bits_per_known_base"
                ].mean().backward()
                torch.cuda.synchronize()
                if repeat >= 4:
                    timings[name].append(time.perf_counter() - start)
        for name, value in model.state_dict().items():
            assert torch.equal(before[name], value)
        tokens = sum(len(r.target) for r in examples)
        report = {
            "status": "passed",
            "scope": "exact real inputs and forward outputs; backward agreement within measured float32 reduction variation; no optimizer updates",
            "config_sha256": sha256(self.config.path),
            "real_edge_case_ids": [r["copy_id"] for r in cases],
            "exact_input_equality": True,
            "exact_training_logits_equality": True,
            "maximum_absolute_gradient_error": gradient_error,
            "maximum_absolute_original_repeat_gradient_error": reference_repeat_error,
            "gradient_comparison_rtol": 2e-6,
            "gradient_comparison_atol": 1e-7,
            "float32_reduction_variation_measured_with_identical_original_inputs": True,
            "all_model_parameters_unchanged": True,
            "actual_CPU_threads": torch.get_num_threads(),
            "device_cache": self.cache.statistics(),
            "fixed_batch_target_bases": tokens,
            "timings": {
                name: {
                    "median_seconds": statistics.median(values),
                    "target_bases_per_second": tokens / statistics.median(values),
                }
                for name, values in timings.items()
            },
            "timing_excludes_optimizer_validation_and_cold_cache_load": True,
            "source_sha256": {
                str(Path(__file__).with_name(name)): sha256(
                    Path(__file__).with_name(name)
                )
                for name in [
                    "verify_device_staging.py",
                    "device_staging.py",
                    "batch_staging.py",
                    "feature_store.py",
                    "training_data.py",
                ]
            },
        }
        save_json(
            self.config.path_for("results") / "device_staging_verification.json", report
        )
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    DeviceStagingVerification(Config(args.config)).run()

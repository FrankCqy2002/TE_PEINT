"""Score a stratified exploratory panel with the unchanged evolution model.

Reuse the checked Nov20 loader and numerical controls. Compute each exact
single-source substitution once. Only compact per-position maps are retained;
there is no training, generation, motif relocation, or final-protocol selection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
PREVIOUS = REPO / "tests/2026-11-20_p53_categorical_jacobian/scripts"
sys.path.insert(0, str(PREVIOUS))
from run_pilot import CategoricalJacobianPilot, sha256, write_json


class AggregationPilotInference(CategoricalJacobianPilot):
    """Share the verified loader/checks while saving a lean, resumable panel."""

    def __init__(self, config_path):
        super().__init__(config_path)
        self.results = EXPERIMENT / "results"
        self.adapter_sha256 = sha256(PREVIOUS / "run_pilot.py")
        self.script_sha256 = sha256(__file__)
        self.config_sha256 = sha256(config_path)

    def run_pair(self, record, ordinal):
        self.predictor.verify_selection(record)
        sample_id = record["sample_id"]
        metadata_path = self.output / f"{sample_id}.json"
        array_path = self.output / f"{sample_id}.npz"
        fingerprint = {"inference_script_sha256": self.script_sha256,
                       "adapter_sha256": self.adapter_sha256,
                       "config_sha256": self.config_sha256,
                       "checkpoint_sha256": self.predictor.receipt["checkpoint_sha256"]}
        if metadata_path.exists() and array_path.exists():
            existing = json.loads(metadata_path.read_text())
            if existing.get("fingerprint") != fingerprint:
                raise ValueError(f"Existing result has different code/model/config: {sample_id}")
            for key in ("source", "target", "distance", "test_row_index", "source_p53", "target_p53"):
                if existing[key] != record[key]:
                    raise ValueError(f"Existing result has different input {key}")
            print(json.dumps({"event": "reuse_completed_map", "sample_id": sample_id}), flush=True)
            return existing

        started = time.monotonic()
        source, target, distance = record["source"], record["target"], record["distance"]
        n, m = len(source), len(target)
        original = self.predictor.tokens(source)
        reference = self.predictor.predict(original[None], target, distance)[0]
        checks = self.numerical_checks(record, original, reference)
        base_probabilities = reference.exp().numpy()
        labels = self.predictor.tokens(target).numpy()
        log_reference = reference.numpy()[np.arange(m), labels]
        # The three alternative letters stay adjacent in this list; accumulate
        # each mutation's L2 separately, before averaging its source column.
        variants = [(j, a) for j, base in enumerate(original.tolist()) for a in range(4) if a != base]
        sensitivity = np.zeros((m + 1, n), dtype=np.float64)
        signed = np.zeros((m, n), dtype=np.float64)
        end_probability_change = np.zeros(n, dtype=np.float64)
        print(json.dumps({"event": "map_start", "sample_id": sample_id,
                          "ordinal": ordinal + 1, "shape": [m, n], "mutations": 3 * n}), flush=True)
        for offset in range(0, len(variants), self.batch_size):
            selected = variants[offset:offset + self.batch_size]
            mutants = original[None].repeat(len(selected), 1)
            for k, (j, alternative) in enumerate(selected):
                mutants[k, j] = alternative
            log_probs = self.predictor.predict(mutants, target, distance).numpy()
            delta = np.exp(log_probs) - base_probabilities[None]
            distances = np.linalg.norm(delta, axis=-1)
            signed_changes = (log_reference[None] - log_probs[:, np.arange(m), labels]) / math.log(2)
            for k, (j, _) in enumerate(selected):
                sensitivity[:, j] += distances[k] / 3
                signed[:, j] += signed_changes[k] / 3
                end_probability_change[j] += delta[k, m, 4] / 3

        assert np.isfinite(sensitivity).all() and np.isfinite(signed).all()
        assert sensitivity.min() >= 0 and sensitivity.max() <= math.sqrt(2) + 1e-9
        assert np.max(np.abs(base_probabilities.sum(axis=1) - 1)) < 1e-12
        p53 = record["source_p53"]
        interval = slice(p53["start"], p53["end"])
        metadata = dict(record, source_length=n, target_length=m, mutation_count=3 * n,
                        seconds=time.monotonic() - started, numerical_checks=checks,
                        reference_joint_bpb=float((-log_reference.sum() - reference[m, 4].item()) / math.log(2) / m),
                        maximum_sensitivity=float(sensitivity.max()),
                        fingerprint=fingerprint, array_file=array_path.name)
        # Keep full precision for aggregate arithmetic: a panel is small enough
        # that preserving two float64 matrices avoids unnecessary rounding.
        np.savez_compressed(array_path, sensitivity=sensitivity[:m], signed_observed_bits=signed,
                            p53_effect_profile=sensitivity[:m, interval].mean(axis=1),
                            p53_signed_profile=signed[:, interval].mean(axis=1),
                            base_probabilities=base_probabilities, end_effect=sensitivity[m],
                            end_probability_change=end_probability_change)
        write_json(metadata_path, metadata)
        print(json.dumps({"event": "map_complete", "sample_id": sample_id,
                          "seconds": round(metadata["seconds"], 2), "checks_passed": True}), flush=True)
        return metadata

    def run(self, limit=None):
        started = time.monotonic()
        selection_path = REPO / self.settings["selection"]
        records = [json.loads(line) for line in selection_path.read_text().splitlines() if line.strip()]
        if limit is not None:
            records = records[:limit]
        if len({r["sample_id"] for r in records}) != len(records):
            raise ValueError("Sample identifiers must be unique")
        summary = {"status": "running", "analysis": "exploratory_not_final_test_protocol",
                   "started_utc": datetime.now(timezone.utc).isoformat(),
                   "config": self.settings, "provenance": self.predictor.receipt,
                   "config_sha256": self.config_sha256, "script_sha256": self.script_sha256,
                   "adapter_sha256": self.adapter_sha256, "selection_sha256": sha256(selection_path),
                   "expected_maps": len(records), "samples": []}
        summary_path = self.results / "inference_summary.json"
        for ordinal, record in enumerate(records):
            summary["samples"].append(self.run_pair(record, ordinal))
            summary.update(completed_maps=len(summary["samples"]), wall_seconds=time.monotonic() - started)
            write_json(summary_path, summary)
        self.predictor.data.verify_unchanged()
        summary.update(status="completed" if limit is None else "partial_pilot",
                       finished_utc=datetime.now(timezone.utc).isoformat(),
                       total_mutations=sum(r["mutation_count"] for r in summary["samples"]),
                       total_map_seconds=sum(r["seconds"] for r in summary["samples"]),
                       wall_seconds=time.monotonic() - started,
                       peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 1024 ** 2)
        write_json(summary_path, summary)
        print(json.dumps({"event": "completed", "maps": len(records),
                          "seconds": summary["wall_seconds"], "mutations": summary["total_mutations"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/pilot.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Optional initial software/runtime check")
    args = parser.parse_args()
    AggregationPilotInference(args.config).run(args.limit)

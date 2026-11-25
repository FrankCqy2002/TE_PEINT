"""Verify worker serialization, fitted likelihoods, edit direction and paired summaries.

Tiny artificial DNA tests software integration only. They are never mixed into
the biological dataset, training runs or performance report.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from baseline_fit import BaselineFitter, baseline
from benchmark import GenerationDiagnostics, PairUncertainty
from common import Config, save_json, sha256
from runtime_budget import CampaignBudget, Deadline
from training_data import observed


class TinyDataset:
    def __init__(self):
        self.examples = [
            observed.ObservedExample("ACGTACGT", target, 0, 8, 0.2)
            for target in ["ACGTACGT", "ACGTACGA", "ACGTAGT", "ACGTTACGT"]
        ]
        self.rows = [
            {
                "pair_id": str(i),
                "direction": "0",
                "source_id": "source",
                "target_id": str(i),
                "target_known_bases": len(e.target),
            }
            for i, e in enumerate(self.examples)
        ]
        self.weights = np.full(4, 0.25)

    def __len__(self):
        return len(self.rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    original = Config(args.config)
    with tempfile.TemporaryDirectory(prefix="ltr10_benchmark_check_") as directory:
        config = Config(args.config)
        config.values["paths"]["results"] = directory
        config.values["paths"]["processed"] = directory
        config.values["processing"]["threads"] = 2
        config.values["train"]["baseline_fit_pairs"] = 16
        config.values["train"]["baseline_fit_maxiter"] = 3
        (Path(directory) / "train_pairs.tsv").write_text("software_fixture_only\n")
        budget = CampaignBudget(config)
        command = [sys.executable, "-c", "pass"]
        assert budget.run(command, "pilot", Path(directory) / "worker.log") == 0
        first = budget.load_or_start()
        assert budget.run(command, "pilot", Path(directory) / "worker.log") == 0
        assert (
            budget.load_or_start()["pilot_deadline_unix"]
            == first["pilot_deadline_unix"]
        )
        dataset = TinyDataset()
        fitter = BaselineFitter(config, Deadline(first["deadline_unix"]))
        fit = fitter.fit(dataset)
        assert (
            fit["best_training_bits_per_base"] <= fit["initial_training_bits_per_base"]
        )
        rows = fitter.score(dataset, fit)
        reference = baseline.ObservedLengthTransducer(
            fit["insertion_rate"], fit["deletion_rate"], fit["pi"]
        )
        np.testing.assert_allclose(
            [r["nll_nats"] for r in rows],
            [-reference.score(e) for e in dataset.examples],
            rtol=1e-12,
        )
        assert GenerationDiagnostics.edits("AAAACC", "AACC")["insertion_bases"] == 2
        assert GenerationDiagnostics.edits("AACC", "AAAACC")["deletion_bases"] == 2
        pairs = [
            {
                "source_group": str(i),
                "target_group": str((i + 1) % 40),
                "target_species": str(i % 2),
                "target_id": str(i),
            }
            for i in range(40)
        ]
        contrast = PairUncertainty.contrast(
            pairs, np.ones(40), np.full(40, 0.8), seed=17
        )
        np.testing.assert_allclose(
            contrast["approximate_group_multiplier_95_interval"], [0.2, 0.2], atol=1e-12
        )
        save_json(
            original.path_for("results") / "benchmark_software_verification.json",
            {
                "status": "passed",
                "scope": "artificial_software_checks_not_biological_performance",
                "parallel_baseline_matches_reference": True,
                "fit_improves_training_objective": True,
                "pilot_retry_preserves_original_deadline": True,
                "edit_direction_checked": True,
                "paired_constant_contrast_checked": True,
                "source_sha256": {
                    str(p): sha256(p)
                    for p in [
                        Path(__file__),
                        Path(__file__).with_name("benchmark.py"),
                        Path(__file__).with_name("baseline_fit.py"),
                        Path(__file__).with_name("runtime_budget.py"),
                    ]
                },
            },
        )
    print("Benchmark software checks passed", flush=True)


if __name__ == "__main__":
    main()

"""Scheduled test measurements with no connection to optimization decisions.

An epoch-equivalent is N sampled training pairs, where N is the number of rows
in the fixed training manifest. Every row is visited once per shuffled epoch.
Measurements use the current model after exactly 10N, 20N, ... training draws.
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch

import bootstrap
from common import save_json, write_tsv


class EvaluationState:
    """Restore all RNG streams and every module's mode, including on failure.

The evaluator has no optimizer, sampler, scheduler, or checkpoint-selection
reference. Inference disables autograd. Preserving RNG also protects future
source corruption and dropout if evaluation code later uses randomness.
"""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.python_rng = random.getstate()
        self.numpy_rng = np.random.get_state()
        self.cpu_rng = torch.get_rng_state()
        self.cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        self.modes = [(module, module.training) for module in self.model.modules()]
        self.model.eval()
        self.inference = torch.inference_mode()
        self.inference.__enter__()
        return self

    def __exit__(self, *exc):
        self.inference.__exit__(*exc)
        # Direct assignment exactly restores mixed frozen/eval and train modes.
        for module, mode in self.modes:
            module.training = mode
        random.setstate(self.python_rng)
        np.random.set_state(self.numpy_rng)
        torch.set_rng_state(self.cpu_rng)
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state_all(self.cuda_rng)


class PeriodicTestReporter:
    """Write test curves without exposing their values to the training loop."""

    def __init__(self, config, dataset, evaluator, output):
        settings = config.values["reporting"]
        if settings["test_used_for_training_decisions"] is not False:
            raise ValueError("Test scores must remain reporting-only")
        self.epoch_draws = len(dataset.rows["train"])
        self.interval = settings["test_interval_epoch_equivalents"] * self.epoch_draws
        if not isinstance(self.interval, int) or self.interval <= 0:
            raise ValueError("Test-report interval must be a positive integer number of draws")
        self.evaluator, self.output = evaluator, output / "test_reporting"

    def initialize(self, progress):
        progress.setdefault("examples_seen", 0)
        progress.setdefault("next_test_draw", self.interval)
        progress.setdefault("test_reports", [])

    def maybe_report(self, model, progress, log):
        """Return only whether a scheduled event occurred; never return scores."""
        self.initialize(progress)
        if progress["examples_seen"] < progress["next_test_draw"]:
            return False
        threshold = progress["next_test_draw"]
        step = progress["steps"]
        directory = self.output / f"step_{step:09d}"
        report = {"step": step, "training_pair_draws": progress["examples_seen"],
                  "epoch_equivalents": progress["examples_seen"] / self.epoch_draws,
                  "scheduled_epoch_equivalent": threshold / self.epoch_draws,
                  "target_bases_seen": progress["tokens"], "model": "current_training_weights",
                  "used_for_training_decisions": False, "source_masking": False}
        started = time.monotonic()
        try:
            with EvaluationState(model):
                rows, summary = self.evaluator.score(model, "test")
                write_tsv(directory / "pair_scores.tsv", rows)
                report.update(status="passed", metrics=summary)
                log.log({f"test_reporting/{key}": value for key, value in summary.items()} |
                        {"test_reporting/epoch_equivalents": report["epoch_equivalents"]}, step=step)
        except Exception as error:
            # Reporting failure is recorded, never a validation plateau or a
            # reason to change the optimizer. KeyboardInterrupt still propagates.
            report.update(status="failed", error_type=type(error).__name__, error=str(error))
        report["elapsed_seconds"] = time.monotonic() - started
        save_json(directory / "receipt.json", report)
        progress["test_reports"].append(report)
        progress["next_test_draw"] += self.interval
        save_json(self.output / "history.json", progress["test_reports"])
        return True

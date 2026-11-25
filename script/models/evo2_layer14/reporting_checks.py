"""Exercise report scheduling and prove the next optimizer update is unchanged.

These small synthetic checks validate software isolation, not biological model
performance. Actual test DNA is not used for the pilot or these checks.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import bootstrap
from bootstrap import EXPERIMENT
from common import Config, import_file, save_json, sha256
from test_reporting import PeriodicTestReporter

full = import_file("report_checks_full_training", EXPERIMENT / "scripts/full_training.py")


class RandomConsumingEvaluator:
    """Deliberately perturb RNGs to make the restoration check meaningful."""

    def __init__(self, device, fail=False):
        self.device, self.fail, self.calls = device, fail, 0

    def score(self, model, fold):
        assert fold == "test" and torch.is_inference_mode_enabled()
        assert all(not module.training for module in model.modules())
        self.calls += 1
        random.random()
        np.random.random(19)
        torch.rand(19)
        model(torch.rand(3, 4, device=self.device))
        if self.fail:
            raise RuntimeError("deliberate reporting failure")
        return [{"pair": "software_fixture", "bits_per_base": 999.0}], {"balanced_bits_per_base": 999.0}


class RandomConsumingLog:
    def log(self, values, step):
        assert step == 6372 and "test_reporting/balanced_bits_per_base" in values
        random.random()
        torch.rand(7)


class ReportingChecks:
    def __init__(self, config):
        self.config = config

    def trajectory(self, device, report, fail=False):
        random.seed(431)
        np.random.seed(431)
        torch.manual_seed(431)
        model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Dropout(.4), nn.Linear(8, 2)).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        sampler = np.random.default_rng(17)
        controller = full.restart.PlateauController(self.config.values["train"]["convergence"], .0003)

        def update():
            optimizer.zero_grad(set_to_none=True)
            x = torch.rand(3, 4, device=device) * (random.random() + np.random.random())
            loss = model(x).square().mean()
            loss.backward()
            optimizer.step()
            return float(loss.detach())

        update()
        controller.observe(.8)
        before_weights = copy.deepcopy(model.state_dict())
        before_optimizer = copy.deepcopy(optimizer.state_dict())
        before_controller = copy.deepcopy(controller.state_dict())
        before_sampler = copy.deepcopy(sampler.bit_generator.state)
        before_modes = [m.training for m in model.modules()]
        progress = {"steps": 6371, "tokens": 49000000, "examples_seen": 6371 * 16}
        if report:
            with tempfile.TemporaryDirectory(prefix="evo2-report-check-") as directory:
                evaluator = RandomConsumingEvaluator(device, fail)
                reporter = PeriodicTestReporter(self.config, SimpleNamespace(rows={"train": [None] * 10195}),
                                                evaluator, Path(directory))
                assert not reporter.maybe_report(model, progress, RandomConsumingLog())
                assert evaluator.calls == 0
                progress.update(steps=6372, examples_seen=6372 * 16)
                assert reporter.maybe_report(model, progress, RandomConsumingLog())
                assert evaluator.calls == 1
                assert progress["test_reports"][0]["status"] == ("failed" if fail else "passed")
                assert progress["next_test_draw"] == 203900
                # The restart state carries the next threshold. No duplicate
                # test evaluation occurs when resumed at the same draw count.
                resumed = copy.deepcopy(progress)
                assert not reporter.maybe_report(model, resumed, RandomConsumingLog())
                resumed.update(steps=12744, examples_seen=12744 * 16)
                assert resumed["examples_seen"] >= resumed["next_test_draw"]
        full.RestartChecks.equal(before_weights, model.state_dict())
        full.RestartChecks.equal(before_optimizer, optimizer.state_dict())
        full.RestartChecks.equal(before_controller, controller.state_dict())
        full.RestartChecks.equal(before_sampler, sampler.bit_generator.state)
        assert before_modes == [m.training for m in model.modules()]
        next_loss = update()
        controller.observe(.7)
        result = {"weights": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "controller": controller.state_dict(), "next_loss": next_loss,
                  "next_sampler_draw": sampler.integers(0, 10195, 16),
                  "cpu_rng": torch.get_rng_state(),
                  "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
                  "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}
        return copy.deepcopy(result)

    def run(self):
        torch.set_num_threads(4)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            control = self.trajectory(device, False)
            for failed in (False, True):
                reported = self.trajectory(device, True, failed)
                full.RestartChecks.equal(control, reported)
        result = {"status": "passed", "devices": devices, "test_DNA_used": False,
                  "first_report_draws": 101952, "first_report_step": 6372,
                  "next_update_exact_with_and_without_reporting": True,
                  "report_failure_leaves_next_update_unchanged": True,
                  "optimizer_sampler_controller_rng_modes_preserved": True,
                  "restart_does_not_duplicate_report": True,
                  "source_sha256": {str(p): sha256(p) for p in
                                    [*EXPERIMENT.glob("scripts/*.py"), self.config.path]}}
        save_json(self.config.results / "reporting_checks.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/convergence.yaml")
    args = parser.parse_args()
    print(ReportingChecks(Config(args.config)).run())

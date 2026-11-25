"""CPU-only training-mechanics checks; no biological fitting or production receipt.

The tiny optimizer exercise below verifies restart mechanics on random tensors.
Its state exists only in memory and cannot be loaded as a pretrained DNA model.
No W&B run, scientific checkpoint, or test-set performance is produced.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
import yaml

from dataset import EXPERIMENT, REPO, sha256
from train import (EpochSampler, MetricAccumulator, PlateauController,
                   capture_rng, preserve_evaluation_state, restore_rng)


class TrainingMechanicsChecks:
    """Exercise numerical accounting, stopping, evaluation isolation and resume."""

    def __init__(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        random.seed(17)
        self.checks = {}
        self.config = yaml.safe_load((EXPERIMENT / "config/workflow.yaml").read_text())

    def check_metrics(self):
        # Unequal batch sizes must not receive equal weighting. Boundary losses
        # are deliberately huge to catch accidental inclusion in masked bpb.
        source = MetricAccumulator("pretraining")
        source.update({"masked_nll": torch.tensor(6.0), "masked_bases": torch.tensor(3),
                       "boundary_nll": torch.tensor(400.0), "boundary_tokens": torch.tensor(4)}, 2, 2.0)
        source.update({"masked_nll": torch.tensor(2.0), "masked_bases": torch.tensor(1),
                       "boundary_nll": torch.tensor(200.0), "boundary_tokens": torch.tensor(2)}, 1, 5.0)
        summary = source.summary()
        assert math.isclose(summary["loss_mean"], 3.0, abs_tol=1e-12)
        assert math.isclose(summary["masked_bpb"], 2 / math.log(2), rel_tol=1e-12)
        target = MetricAccumulator("evolution")
        target.update({"joint_bits": torch.tensor([1.0, 2.0]), "bases": torch.tensor([1, 1])}, 2, 2.0)
        target.update({"joint_bits": torch.tensor([6.0]), "bases": torch.tensor([3])}, 1, 5.0)
        summary = target.summary()
        assert math.isclose(summary["loss_mean"], 3.0, abs_tol=1e-12)
        assert math.isclose(summary["joint_bpb"], 9 / 5, rel_tol=1e-12)
        self.checks["metrics_use_example_weighted_loss_and_total_bits_per_actual_base"] = True
        self.checks["masked_validation_excludes_boundary_losses"] = True

    def controller_settings(self):
        # User-approved revised rule. Make the fixture independent of the
        # trainer's implementation while recording actual config compatibility.
        return {"minimum_improvement_bits_per_base": 0.001,
                "lr_plateau_validations": 3, "lr_reduction_factor": 0.5,
                "minimum_learning_rate": 3e-6, "early_stopping_patience": 5,
                "require_minimum_learning_rate_before_stopping": False}

    def check_controller(self):
        actual = self.config["training"]["convergence"]
        assert all(actual[key] == value for key, value in self.controller_settings().items())
        controller = PlateauController(self.controller_settings(), 3e-4)
        controller.observe(1.0)
        assert not controller.converged
        # A series of small gains only counts when the cumulative improvement
        # exceeds 0.001 from the last meaningful anchor, not each preceding score.
        controller.observe(0.9996)
        controller.observe(0.9992)
        assert controller.stale == 2
        controller.observe(0.9988)
        assert controller.stale == 0 and not controller.converged
        for _ in range(3):
            controller.observe(0.9988)
        assert math.isclose(controller.learning_rate, 1.5e-4)
        assert controller.stale == 3 and not controller.converged
        restored = PlateauController(self.controller_settings(), 3e-4)
        restored.load_state_dict(copy.deepcopy(controller.state_dict()))
        for score in [0.9988, 0.9988]:
            assert restored.observe(score) == controller.observe(score)
        assert controller.converged and restored.converged
        assert controller.stale == 5
        assert controller.learning_rate > self.controller_settings()["minimum_learning_rate"]
        assert restored.state_dict() == controller.state_dict()
        for score in [float("nan"), float("inf"), -float("inf")]:
            bad = PlateauController(self.controller_settings(), 3e-4)
            try:
                bad.observe(score)
            except (ValueError, FloatingPointError):
                pass
            else:
                raise AssertionError("Nonfinite validation score reached convergence control")
        self.checks["stop_after_five_stale_validations_without_requiring_LR_floor"] = True
        self.checks["LR_reduction_does_not_reset_early_stopping_counter"] = True
        self.checks["controller_resume_preserves_improvement_anchor_and_patience"] = True

    def check_sampler(self):
        sampler = EpochSampler(19, 4, 17)
        used = []
        for _ in range(2):
            indices = sampler.next_indices()
            assert indices == sampler.next_indices(), "Fetching before commit consumed rows"
            used.extend(indices)
            sampler.commit(len(indices))
        restored = EpochSampler(19, 4, 999)
        restored.load_state_dict(copy.deepcopy(sampler.state_dict()))
        while True:
            a, b = sampler.next_indices(), restored.next_indices()
            assert a == b
            if a is None:
                break
            used.extend(a)
            sampler.commit(len(a))
            restored.commit(len(b))
        assert sorted(used) == list(range(19)) and len(set(used)) == 19
        sampler.start_next_epoch()
        restored.start_next_epoch()
        second_epoch = []
        while (a := sampler.next_indices()) is not None:
            b = restored.next_indices()
            assert a == b
            second_epoch.extend(a)
            sampler.commit(len(a))
            restored.commit(len(b))
        assert sorted(second_epoch) == list(range(19)) and second_epoch != used
        self.checks["shuffle_resume_preserves_remaining_rows_and_next_epoch_order"] = True
        self.checks["last_partial_batch_retained_with_no_replacement_sampling"] = True

    def check_evaluation_isolation(self):
        # Preserve mixed modes, not just root.training: frozen CNNs remain eval
        # while trainable Transformer dropout must resume in training mode.
        model = nn.Sequential(nn.Linear(3, 4), nn.Dropout(0.3), nn.Sequential(nn.Linear(4, 2)))
        model.train()
        model[0].eval()
        modes = [module.training for module in model.modules()]
        before = capture_rng()
        expected_torch, expected_python = torch.rand(13), [random.random() for _ in range(5)]
        restore_rng(before)
        with preserve_evaluation_state(model):
            assert not any(module.training for module in model.modules())
            torch.rand(71)
            [random.random() for _ in range(17)]
            model(torch.randn(4, 3))
        assert [module.training for module in model.modules()] == modes
        assert torch.equal(torch.rand(13), expected_torch)
        assert [random.random() for _ in range(5)] == expected_python
        before = capture_rng()
        expected = torch.rand(7)
        restore_rng(before)
        try:
            with preserve_evaluation_state(model):
                torch.rand(33)
                raise RuntimeError("intentional evaluation failure")
        except RuntimeError:
            pass
        assert torch.equal(torch.rand(7), expected)
        assert [module.training for module in model.modules()] == modes
        self.checks["evaluation_preserves_training_RNG_and_each_module_mode_even_on_error"] = True

    def check_optimizer_restart(self):
        # These are random-feature software fixtures, unrelated to DNA data.
        # No checkpoint file or positive-step pretraining receipt is created.
        model = nn.Sequential(nn.Linear(3, 5), nn.Dropout(0.25), nn.Linear(5, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)

        def step():
            optimizer.zero_grad(set_to_none=True)
            x, target = torch.randn(7, 3), torch.randn(7, 2)
            loss = (model(x) - target).square().mean()
            loss.backward()
            optimizer.step()
            return loss.detach().clone()

        for _ in range(2):
            step()
        state = {"weights": copy.deepcopy(model.state_dict()),
                 "optimizer": copy.deepcopy(optimizer.state_dict()), "rng": capture_rng()}
        expected_losses = [step() for _ in range(3)]
        expected_weights = copy.deepcopy(model.state_dict())
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        actual_losses = [step() for _ in range(3)]
        assert all(torch.equal(a, b) for a, b in zip(actual_losses, expected_losses))
        assert all(torch.equal(value, expected_weights[key]) for key, value in model.state_dict().items())
        self.checks["CPU_optimizer_and_dropout_resume_replays_exactly"] = True

    def run(self):
        start = time.monotonic()
        self.check_metrics()
        self.check_controller()
        self.check_sampler()
        self.check_evaluation_isolation()
        self.check_optimizer_restart()
        paths = [Path(__file__), Path(__file__).with_name("train.py"), EXPERIMENT / "config/workflow.yaml"]
        report = {"status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "device": "cpu", "elapsed_seconds": time.monotonic() - start,
                  "software_fixture_optimizer_steps": 8, "biological_training_steps": 0,
                  "production_checkpoint_created": False, "wandb_contacted": False,
                  "test_set_scored": False, "checks": self.checks,
                  "source_hashes": {str(path.resolve().relative_to(REPO)): sha256(path) for path in paths}}
        target = EXPERIMENT / "results/training_checks.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({key: report[key] for key in ["status", "elapsed_seconds", "checks"]}, indent=2))


if __name__ == "__main__":
    TrainingMechanicsChecks().run()

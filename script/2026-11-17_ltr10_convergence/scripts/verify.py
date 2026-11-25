"""Exercise plateau logic and exact GPU optimizer/sampler/RNG restoration."""
import copy
import json
import tempfile
from pathlib import Path

import bootstrap
import numpy as np
import torch

from common import save_json
from convergence import PlateauController, RestartState
from dataset import BalancedSampler
from training import Trainer, make_model


class ConvergenceChecks:
    def __init__(self, config, dataset):
        self.config, self.dataset = config, dataset

    def run(self):
        settings = self.config.values["train"]
        controller = PlateauController(settings["convergence"], settings["learning_rate"])
        # A flat validation trace must reduce LR seven times, then stop only
        # after ten additional evaluations at the minimum rate.
        assert controller.observe(0.3) == "improved"
        actions = [controller.observe(0.3) for _ in range(45)]
        assert actions.count("reduce_learning_rate") == 7
        assert actions[-1] == "validation_plateau" and "validation_plateau" not in actions[:-1]
        assert controller.learning_rate == 3e-6 and controller.converged
        improving = PlateauController(settings["convergence"], settings["learning_rate"])
        for score in [0.4 - i * 0.001 for i in range(80)]:
            assert improving.observe(score) == "improved"
        assert not improving.converged and improving.reductions == 0
        tiny = PlateauController(settings["convergence"], settings["learning_rate"])
        assert tiny.observe(0.3) == "improved"
        assert tiny.observe(0.29994) == "waiting"
        assert tiny.observe(0.29988) == "improved"

        model = make_model(self.config, settings["selected_width"], "full", settings["seed"])
        trainer = Trainer(self.config, self.dataset)
        optimizer = trainer.optimizer(model)
        sampler = BalancedSampler(self.dataset, settings["seed"], settings["batch_size"], settings["length_bucket_size"])
        controller = PlateauController(settings["convergence"], settings["learning_rate"])
        trainer.step(model, optimizer, self.dataset.batch("train", sampler.next(), "cuda"))
        controller.observe(0.4)
        state = RestartState.capture(model, optimizer, sampler, controller)
        # Exercise disk serialization and CPU->GPU optimizer restoration as well
        # as the in-memory capture. No test rows participate in this check.
        with tempfile.TemporaryDirectory(prefix="ltr10-restart-") as temporary:
            path = Path(temporary) / "restart.pt"
            RestartState.save(path, state)
            saved = torch.load(path, map_location="cpu", weights_only=False)
        indices = sampler.next()
        batch = self.dataset.batch("train", indices, "cuda")
        first_metrics = trainer.step(model, optimizer, batch)
        expected = RestartState.weights(model)
        expected_counts = sampler.counts.copy()
        expected_rng = torch.cuda.get_rng_state().clone()
        RestartState.restore(saved, model, optimizer, sampler, controller)
        replay_indices = sampler.next()
        assert indices == replay_indices
        replay_metrics = trainer.step(model, optimizer, self.dataset.batch("train", replay_indices, "cuda"))
        actual = RestartState.weights(model)
        maximum_error = max(float((expected[k] - actual[k]).abs().max()) for k in expected)
        assert maximum_error == 0.0, maximum_error
        assert first_metrics == replay_metrics
        assert np.array_equal(expected_counts, sampler.counts)
        assert torch.equal(expected_rng, torch.cuda.get_rng_state())
        result = {"status": "passed", "flat_trace_reductions": 7, "flat_trace_stop_checks_after_first": 45,
                  "improving_trace_not_stopped": True, "tiny_improvements_accumulate": True,
                  "restart_maximum_parameter_error": maximum_error,
                  "optimizer_rng_sampler_replay_identical": True, "test_data_used": False}
        save_json(self.config.results / "convergence_checks.json", result)
        del model, optimizer, state, saved, expected, actual
        torch.cuda.empty_cache()
        return result


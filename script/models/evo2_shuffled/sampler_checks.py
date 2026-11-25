"""CPU checks for complete shuffled epochs and exact sampling-state recovery."""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import numpy as np

import bootstrap
from bootstrap import EXPERIMENT
from common import Config, save_json, sha256
from dataset import BranchDataset
from sampling import ShuffledSampler


class SamplerChecks:
    def __init__(self, config):
        self.config = config

    @staticmethod
    def state(sampler):
        # These are exactly the sampler fields captured by RestartState. There
        # is no additional hidden epoch counter that could be lost on recovery.
        return {"rng": copy.deepcopy(sampler.rng.bit_generator.state),
                "queue": copy.deepcopy(sampler.queue), "counts": sampler.counts.copy()}

    @staticmethod
    def restore(sampler, state):
        sampler.rng.bit_generator.state = copy.deepcopy(state["rng"])
        sampler.queue = copy.deepcopy(state["queue"])
        sampler.counts = state["counts"].copy()

    def run(self):
        dataset = BranchDataset(self.config)
        settings = self.config.values["train"]
        n, batch = len(dataset.rows["train"]), settings["batch_size"]
        sampler = ShuffledSampler(dataset, settings["seed"], batch)
        epoch_batches = math.ceil(n / batch)
        orders = []
        test_report_steps = []
        for epoch in range(1, 21):
            batches = [sampler.next() for _ in range(epoch_batches)]
            order = [i for rows in batches for i in rows]
            assert sorted(order) == list(range(n)), "An epoch repeats or omits a row"
            assert all(len(rows) == batch for rows in batches[:-1])
            assert len(batches[-1]) == (n % batch or batch)
            assert (sampler.counts == epoch).all()
            assert sampler.completed_epochs == epoch and not sampler.queue
            if orders:
                assert order != orders[-1], "The next epoch was not reshuffled"
            orders.append(order)
            if int(sampler.counts.sum()) % (10 * n) == 0:
                test_report_steps.append(epoch * epoch_batches)
        assert test_report_steps == [6380, 12760]

        # Interrupt within a partial epoch and verify future draws through more
        # than two epoch boundaries, including each retained partial batch.
        original = ShuffledSampler(dataset, settings["seed"], batch)
        for _ in range(197):
            original.next()
        saved = self.state(original)
        restored = ShuffledSampler(dataset, 98765, batch)
        self.restore(restored, saved)
        for _ in range(epoch_batches * 2 + 9):
            assert original.next() == restored.next()
        assert np.array_equal(original.counts, restored.counts)

        # Even pathological legacy weights cannot change this uniform sampler.
        same_seed = ShuffledSampler(dataset, settings["seed"], batch)
        dataset.weights["train"] = np.zeros(n)
        dataset.weights["train"][0] = 1.0
        extreme_weights = ShuffledSampler(dataset, settings["seed"], batch)
        for _ in range(epoch_batches):
            assert same_seed.next() == extreme_weights.next()
        result = {"status": "passed", "GPU_used": False, "training_rows": n,
                  "epoch_batches": epoch_batches, "last_batch_size": n % batch or batch,
                  "checked_epochs": 20, "each_row_once_per_epoch": True,
                  "reshuffle_between_epochs": True, "legacy_weights_ignored": True,
                  "restart_across_epoch_boundaries_exact": True,
                  "first_two_test_report_steps": test_report_steps,
                  "input_sha256": dataset.hashes,
                  "sampler_sha256": sha256(EXPERIMENT / "scripts/sampling.py")}
        save_json(self.config.results / "sampler_checks.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/convergence.yaml")
    args = parser.parse_args()
    print(SamplerChecks(Config(args.config)).run())

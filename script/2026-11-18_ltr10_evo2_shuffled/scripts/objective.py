"""Clean-source target prediction for every optimizer path in the next Evo run."""
from __future__ import annotations

from contextlib import nullcontext

import torch

import bootstrap
from bootstrap import EXPERIMENT
from common import import_file
from training import Trainer as LegacyTrainer

network = import_file("clean_source_evo_network", EXPERIMENT / "model/network.py")


def verify_objective(config):
    """Reject contradictory settings before allocating the frozen backbone."""
    model, train = config.values["model"], config.values["train"]
    if (model["source_mask_probability"] != 0
            or train["objective"] != "mean_per_example_target_CE"
            or train["source_reconstruction"] is not False):
        raise ValueError("This experiment requires zero source masking and target-only loss")


class CleanSourceTrainer(LegacyTrainer):
    """Reuse optimizer/evaluation conventions, replacing the old joint-loss step.

    The production launchers still require CUDA. CPU execution of this small
    method is allowed for synthetic integration checks without Evo 2 weights.
    """

    def __init__(self, config, dataset):
        verify_objective(config)
        super().__init__(config, dataset)

    def step(self, model, optimizer, batch):
        self.deadline.check()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        context = (torch.autocast("cuda", dtype=torch.bfloat16)
                   if batch["source"].is_cuda else nullcontext())
        with context:
            outputs = model(batch, mask_source=False)
            loss, metrics = network.PredictionLoss.target_only(outputs, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite target-only training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            (p for p in model.parameters() if p.requires_grad),
            self.settings["clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        return {k: float(v.detach()) for k, v in metrics.items()} | {
            "loss": float(loss.detach()), "gradient_norm": float(norm),
            "target_bases": int((batch["target"] != 4).sum()),
            "masked_bases": 0, "source_reconstruction_enabled": False,
        }

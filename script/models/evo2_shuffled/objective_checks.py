"""Check the actual target-only optimizer path with small synthetic features.

No pretrained Evo 2 weights, biological training, or test-set scoring is needed
to prove which letters enter the encoder and which loss updates the decoder.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import bootstrap
from bootstrap import EXPERIMENT, PREVIOUS
from common import Config, import_file, save_json, sha256
from objective import CleanSourceTrainer, network, verify_objective


class AuditedFeatures(nn.Module):
    """Tiny frozen feature provider recording the exact encoder input."""
    feature_width = 8

    def __init__(self):
        super().__init__()
        self.encoder = nn.Embedding(5, self.feature_width)
        self.requires_grad_(False)
        self.eval()
        self.calls = []

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, source, hidden):
        assert not hidden.any(), "Training hid a source letter"
        self.calls.append(source.clone())
        return self.encoder(source) * (source != 4)[..., None]


class ObjectiveChecks:
    def __init__(self, config):
        self.config = config

    def run(self):
        verify_objective(self.config)
        torch.set_num_threads(4)
        torch.manual_seed(181118)
        # Dropout is disabled only in the manual-gradient comparison, making
        # unequal objectives visible rather than confounding them with RNGs.
        settings = copy.deepcopy(self.config.values["model"])
        settings["dropout"] = 0.0
        model = network.EvoObservedDNAModel(settings, None, features=AuditedFeatures())
        reference = network.EvoObservedDNAModel(settings, None, features=AuditedFeatures())
        reference.load_state_dict(model.state_dict())
        batch = {
            "source": torch.tensor([[0, 1, 2, 3, 0, 1], [3, 2, 1, 0, 4, 4]]),
            "region": torch.tensor([[1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 0, 0]]),
            "target": torch.tensor([[0, 1, 2, 3, 0], [3, 2, 1, 4, 4]]),
            "distance": torch.tensor([.015, .1]),
        }
        original_batch = {k: v.clone() for k, v in batch.items()}
        trainer = CleanSourceTrainer(self.config, None)
        optimizer, manual_optimizer = trainer.optimizer(model), trainer.optimizer(reference)
        frozen_before = copy.deepcopy(model.features.state_dict())
        projected_shapes = []
        hook = model.output.register_forward_hook(lambda _, args, out: projected_shapes.append(list(out.shape)))

        # Independently compute the target-only loss and one AdamW update.
        reference.train()
        logits = reference(batch, mask_source=False)[1]
        losses = F.cross_entropy(logits.transpose(1, 2), batch["target"], ignore_index=4, reduction="none")
        expected = (losses.sum(1) / (batch["target"] != 4).sum(1)).mean()
        expected.backward()
        torch.nn.utils.clip_grad_norm_((p for p in reference.parameters() if p.requires_grad),
                                       self.config.values["train"]["clip_norm"], error_if_nonfinite=True)
        manual_optimizer.step()
        metrics = trainer.step(model, optimizer, batch)
        hook.remove()
        assert metrics["loss"] == metrics["target_ce"] == float(expected.detach())
        assert metrics["masked_bases"] == 0 and metrics["source_reconstruction_enabled"] is False
        assert len(model.features.calls) == 1 and torch.equal(model.features.calls[0], batch["source"])
        assert projected_shapes == [[2, 5, 4]], "An unused source output projection was computed"
        for key, value in model.state_dict().items():
            assert torch.equal(value, reference.state_dict()[key]), key
        for key, value in batch.items():
            assert torch.equal(value, original_batch[key]), key
        assert not model.features.training and not model.features.encoder.training
        assert not any(p.grad is not None for p in model.features.parameters())
        assert all(torch.equal(v, model.features.state_dict()[k]) for k, v in frozen_before.items())

        # No source-mask RNG is consumed in evaluation, and causal attention
        # still hides each current/future target from its own prediction.
        model.eval()
        rng_before = torch.get_rng_state().clone()
        with torch.no_grad():
            outputs = model(batch)
            assert outputs[0] is None and not outputs[2].any()
            changed = {**batch, "target": batch["target"].clone()}
            changed["target"][0, 2:] = (changed["target"][0, 2:] + 1) % 4
            changed_logits = model(changed)[1]
            torch.testing.assert_close(outputs[1][0, :3], changed_logits[0, :3], rtol=0, atol=1e-6)
        assert torch.equal(rng_before, torch.get_rng_state())

        for kwargs in [{"mask_source": True}, {"hidden": torch.ones_like(batch["source"], dtype=torch.bool)}]:
            try:
                model(batch, **kwargs)
            except ValueError:
                pass
            else:
                raise AssertionError("Source corruption was accepted")
        invalid = copy.deepcopy(self.config)
        invalid.values["train"]["source_reconstruction"] = True
        try:
            verify_objective(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Contradictory objective configuration was accepted")

        # Check all entrypoints, including restart checks and timing pilots,
        # resolve the new trainer rather than silently importing the old one.
        for name in ["pilot", "full_training", "batch_benchmark", "convergence_loop"]:
            module = import_file(f"objective_check_{name}", EXPERIMENT / f"scripts/{name}.py")
            assert module.Trainer is CleanSourceTrainer, name
            if name == "convergence_loop":
                assert module.ConvergenceTrainer.step is CleanSourceTrainer.step
        sources = [*EXPERIMENT.glob("scripts/*.py"), *EXPERIMENT.glob("model/*.py"),
                   PREVIOUS / "scripts/training.py", PREVIOUS / "model/network.py", self.config.path]
        receipt = {
            "status": "passed", "device": "cpu", "synthetic_features_only": True,
            "biological_training": False, "test_scored": False,
            "encoder_calls_per_step": 1, "source_projection_calls_per_step": 0,
            "source_letters_unchanged": True, "raw_distances_unchanged": True,
            "target_only_loss_and_optimizer_update_exact": True,
            "frozen_weights_unchanged_and_gradients_absent": True,
            "source_mask_rng_absent": True, "target_causality_preserved": True,
            "masked_inputs_rejected": True, "all_training_entrypoints_updated": True,
            "step_metrics": metrics,
            "source_sha256": {str(p.resolve()): sha256(p) for p in sources},
        }
        save_json(self.config.results / "objective_checks.json", receipt)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/convergence.yaml")
    args = parser.parse_args()
    result = ObjectiveChecks(Config(args.config)).run()
    print({k: v for k, v in result.items() if k != "source_sha256"})

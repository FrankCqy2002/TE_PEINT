"""CPU software checks, including real data batches; no optimizer or training run."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
import yaml

from dataset import EXPERIMENT, REPO, FrozenRegionPairs, RegionCollator, RegionPair, sha256
from network import BOS, END, PAD, MaskedCNNModel, MaskedPredictionLoss


class ImplementationChecks:
    """Test scientific failure modes, not just the ability to run a forward pass."""

    def __init__(self, config_path):
        self.config_path = config_path.resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        torch.set_num_threads(4)
        torch.manual_seed(17)
        self.data = FrozenRegionPairs(self.config)
        self.model = MaskedCNNModel(self.config).cpu().eval()
        self.loss = MaskedPredictionLoss(self.config["loss"]["source_reconstruction_weight"])
        self.checks = {}

    def assert_close(self, name, a, b, atol=2e-6):
        torch.testing.assert_close(a, b, atol=atol, rtol=2e-5)
        self.checks[name] = {"passed": True, "max_absolute_difference": float((a - b).abs().max().detach())}

    @staticmethod
    def toy(source="ACGTACGTACGT", target="ACGTAC"):
        return RegionPair("synthetic", 0, "source", "target", source, target, 0.02, 1.0)

    def check_data(self):
        summary = {}
        reverse_lookup = {}
        for fold, dataset in self.data.folds.items():
            for pair in dataset.pairs:
                reverse_lookup[(pair.pair_id, pair.direction)] = pair
            summary[fold] = {"pairs": len(dataset), "target_bases": sum(len(p.target) for p in dataset.pairs),
                             "unequal_lengths": sum(len(p.source) != len(p.target) for p in dataset.pairs)}
        for pair in reverse_lookup.values():
            reverse = reverse_lookup[(pair.pair_id, 1 - pair.direction)]
            assert pair.source == reverse.target and pair.target == reverse.source
            assert pair.distance == reverse.distance
        # Reproduce the concrete example discussed with the user.
        example = next(p for p in self.data.folds["train"].pairs if p.pair_id == "2516ea066395e7013f66a8db" and p.direction == 1)
        assert len(example.source) == 484 and len(example.target) == 478
        self.checks["data_counts_and_reverse_regions"] = summary
        self.checks["discussed_example"] = {"source_bases": len(example.source), "target_bases": len(example.target)}
        loader = self.data.loader("train")
        first = list(loader.sampler)
        second = list(loader.sampler)
        assert sorted(first) == sorted(second) == list(range(len(self.data.folds["train"])))
        assert first != second and len(loader) == 638
        self.checks["shuffled_loader"] = {"rows_per_epoch": len(first), "batches_per_epoch": len(loader),
                                           "final_batch_size": len(first) % 16, "order_changes": True}

    def check_masking_and_causality(self):
        collate = RegionCollator()
        batch = collate([self.toy()])
        hidden = torch.zeros_like(batch["source"], dtype=torch.bool)
        hidden[:, [2, 5, 9]] = True
        with torch.no_grad():
            original = self.model(batch, hidden=hidden)
            altered = copy.deepcopy(batch)
            altered["source"][hidden] = (altered["source"][hidden] + 1) % 4
            masked = self.model(altered, hidden=hidden)
            self.assert_close("hidden_source_letters_cannot_leak_to_target", original["target_logits"], masked["target_logits"])
            self.assert_close("hidden_source_letters_cannot_leak_to_reconstruction", original["source_logits"], masked["source_logits"])
            future = copy.deepcopy(batch)
            future["target_inputs"][:, 4:] = (future["target_inputs"][:, 4:] + 1) % 4
            output = self.model(future, hidden=hidden)
            self.assert_close("future_target_letters_cannot_leak", original["target_logits"][:, :4], output["target_logits"][:, :4])
            wrong_labels = copy.deepcopy(batch)
            wrong_labels["target_labels"] = torch.zeros_like(batch["target_labels"])
            output = self.model(wrong_labels, hidden=hidden)
            self.assert_close("labels_are_not_model_inputs", original["target_logits"], output["target_logits"])
            short = collate([self.toy(target="AC")])
            output = self.model(short, hidden=hidden)
            self.assert_close("shared_prefix_independent_of_target_length", original["target_logits"][:, :3], output["target_logits"])
            padded = {key: (F.pad(value, (0, 17), value=PAD) if value.ndim == 2 else value)
                      for key, value in batch.items()}
            output = self.model(padded, hidden=F.pad(hidden, (0, 17)))
            self.assert_close("batch_padding_does_not_change_target", original["target_logits"], output["target_logits"][:, :batch["target_inputs"].shape[1]])
            self.assert_close("batch_padding_does_not_change_source", original["source_logits"], output["source_logits"][:, :batch["source"].shape[1]])
            self.assert_close("batch_padding_ignored_in_loss", self.loss(original, batch)[0], self.loss(output, padded)[0])
            clean = self.model(batch)
            assert not clean["hidden"].any() and clean["source_logits"] is None
            self.checks["eval_defaults_to_clean_source"] = True
            channels, _ = self.model.encoder.input_channels(batch["source"], hidden)
            assert (channels[..., :4][hidden] == 0).all() and (channels[..., 4][hidden] == 1).all()
            self.checks["MASK_is_distinct_from_DNA_and_PAD"] = True
        # Mask draws use all eligible positions and cannot include padding.
        self.model.train()
        with torch.no_grad():
            a, b = self.model(batch), self.model(batch)
            assert not torch.equal(a["hidden"], b["hidden"])
        self.model.eval()
        self.checks["training_redraws_masks"] = True

    def check_losses_and_gradients(self):
        collate = RegionCollator()
        batch = collate([self.toy(), self.toy(source="ACTGA", target="ACT")])
        hidden = torch.zeros_like(batch["source"], dtype=torch.bool)
        hidden[:, 1] = True
        outputs = self.model(batch, hidden=hidden)
        loss, parts = self.loss(outputs, batch)
        assert torch.isfinite(loss)
        loss.backward()
        groups = {"source_CNN": self.model.encoder.stem.weight, "source_adapter": self.model.encoder.projection.weight,
                  "decoder": self.model.decoder[0].self_attention.q.weight, "shared_output_head": self.model.output.weight}
        for name, parameter in groups.items():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0, name
        self.checks["joint_gradient_flow"] = {name: float(p.grad.norm()) for name, p in groups.items()}
        # Reconstruction may inspect true letters ONLY at deliberately hidden sites.
        reconstructed = outputs["source_logits"].detach().clone().requires_grad_()
        modified = dict(outputs, source_logits=reconstructed)
        self.loss(modified, batch)[1]["source_mlm_ce"].backward()
        assert (reconstructed.grad[~hidden] == 0).all() and reconstructed.grad[hidden].abs().sum() > 0
        self.checks["reconstruction_loss_only_at_masked_bases"] = True
        # An empty draw has a defined zero auxiliary loss, not NaN.
        clean = self.model(batch, mask_source=False)
        clean_loss, clean_parts = self.loss(clean, batch)
        assert clean_parts["source_mlm_ce"] == 0 and torch.isfinite(clean_loss)
        # Uniform logits have 2 bits/base conditional on continuation; a five-way
        # DNA-or-END prediction instead costs log2(5) bits for each emitted token.
        uniform = dict(clean, target_logits=torch.zeros_like(clean["target_logits"]))
        rows = self.loss.score_rows(uniform, batch)
        self.assert_close("four_base_metric_units", rows["dna_conditional_bits"] / rows["bases"], torch.full((2,), 2.0))
        self.assert_close("END_counted_once", rows["end_bits"], torch.full((2,), torch.log2(torch.tensor(5.0))))
        self.assert_close("joint_score_adds_DNA_and_END", rows["joint_bits"], rows["dna_five_way_bits"] + rows["end_bits"])
        self.checks["defined_zero_mask_loss"] = True
        self.model.zero_grad(set_to_none=True)

    def check_real_batch(self):
        # Structural data checks include all folds; neural checks use training
        # examples only. This is not a held-out performance evaluation.
        pairs = self.data.folds["train"].pairs
        selected = [pairs[0], pairs[29], min(pairs, key=lambda p: len(p.source)), max(pairs, key=lambda p: len(p.source))]
        batch = RegionCollator()(selected)
        with torch.no_grad():
            outputs = self.model(batch, mask_source=True)
            loss, parts = self.loss(outputs, batch)
            assert torch.isfinite(loss)
            assert outputs["target_logits"].shape == (*batch["target_labels"].shape, 5)
            assert (batch["target_labels"] == END).sum() == len(selected)
            assert not (outputs["hidden"] & (batch["source"] == PAD)).any()
        self.checks["real_training_batch"] = {"examples": len(selected), "source_tensor": list(batch["source"].shape),
                                               "target_logits": list(outputs["target_logits"].shape), "finite_loss": True}

    def run(self):
        start = time.monotonic()
        self.check_data()
        self.check_masking_and_causality()
        self.check_losses_and_gradients()
        self.check_real_batch()
        self.data.verify_unchanged()
        report = {"status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "elapsed_seconds": time.monotonic() - start, "device": "cpu", "optimizer_steps": 0,
                  "training_started": False, "wandb_contacted": False, "test_performance_evaluated": False,
                  "python": platform.python_version(), "torch": torch.__version__,
                  "parameters": self.model.parameter_counts(), "receptive_field": self.model.encoder.receptive_field,
                  "checks": self.checks, "input_hashes": self.data.input_hashes,
                  "source_hashes": {str(p.relative_to(REPO)): sha256(p) for p in
                                    [self.config_path, *sorted((EXPERIMENT / "model").glob("*.py")),
                                     *sorted((EXPERIMENT / "scripts").glob("*.py"))]}}
        result = REPO / self.config["paths"]["results"] / "implementation_checks.json"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"status": report["status"], "elapsed_seconds": report["elapsed_seconds"],
                          "parameters": report["parameters"], "report": str(result)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/workflow.yaml")
    ImplementationChecks(parser.parse_args().config).run()

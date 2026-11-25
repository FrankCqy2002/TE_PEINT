"""Two-stage software checks with random weights; no optimizer updates or fitting."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import math
import platform
import tempfile
import time
from unittest.mock import patch
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
import yaml

from dataset import EXPERIMENT, REPO, FrozenRegionPairs, PretrainingSources, RegionCollator, sha256

sys.path.insert(0, str(EXPERIMENT / "model"))
from network import BOS, END, PAD, MASK, pack_source, MaskedDNABackbone, MaskedPretrainingLoss, EvolutionModel, EvolutionLoss


class TwoStageChecks:
    def __init__(self):
        torch.set_num_threads(4)
        torch.manual_seed(17)
        self.config = yaml.safe_load((EXPERIMENT / "config/workflow.yaml").read_text())
        self.data = FrozenRegionPairs(self.config)
        self.sources = PretrainingSources(self.data, self.config)
        self.backbone = MaskedDNABackbone(self.config["model"])
        self.checks = {}

    def close(self, name, actual, expected):
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
        self.checks[name] = {"passed": True, "max_difference": float((actual - expected).abs().max().detach())}

    @staticmethod
    def toy_batch():
        return {"source": torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3], [3, 2, 1, 0, 3, PAD, PAD, PAD]]),
                "target_inputs": torch.tensor([[BOS, 0, 1, 2, 3, 0], [BOS, 1, 2, 3, PAD, PAD]]),
                "target_labels": torch.tensor([[0, 1, 2, 3, 0, END], [1, 2, 3, END, PAD, PAD]]),
                "distance": torch.tensor([0.015178321, 0.1])}

    def check_pretraining(self):
        batch = self.toy_batch()
        hidden = torch.zeros_like(batch["source"], dtype=torch.bool)
        hidden[:, 1] = True
        hidden[0, 4] = True  # Unequal counts distinguish per-example from pooled averaging.
        expected_tokens = torch.tensor([[BOS, 0, 1, 2, 3, 0, 1, 2, 3, END],
                                        [BOS, 3, 2, 1, 0, 3, END, PAD, PAD, PAD]])
        expected_targets = torch.full_like(expected_tokens, PAD)
        expected_targets[:, 0] = BOS
        expected_targets[:, 2] = batch["source"][:, 1]
        expected_targets[0, 5] = batch["source"][0, 4]
        expected_targets[0, 9] = expected_targets[1, 6] = END
        layout = pack_source(batch["source"], hidden)
        assert torch.equal(layout["source_tokens"], expected_tokens)
        assert torch.equal(layout["source_targets"], expected_targets)
        assert torch.equal(layout["source_valid"], expected_tokens != PAD)
        expected_hidden = F.pad(hidden, (1, 1))
        assert torch.equal(layout["source_hidden"], expected_hidden)
        assert not layout["source_hidden"][expected_tokens >= END].any()
        assert torch.equal((expected_targets != PAD).sum(1), hidden.sum(1) + 2)
        self.checks["source_boundaries_follow_each_true_length_before_padding"] = True
        # Inspect actual lookup IDs: masking must affect DNA only, while both
        # boundaries remain visible inputs even when they are supervised.
        looked_up = []
        hook = self.backbone.embedding.register_forward_pre_hook(
            lambda module, args: looked_up.append(args[0].detach().clone()))
        try:
            embedded, valid = self.backbone.input_embeddings(batch["source"], hidden)
        finally:
            hook.remove()
        assert len(looked_up) == 1
        assert torch.equal(looked_up[0], expected_tokens.masked_fill(expected_hidden, MASK))
        assert torch.equal(valid, expected_tokens != PAD)
        assert (embedded[~valid] == 0).all()
        # Isolate the input-table path from the tied output path: both native
        # boundary rows must receive gradients as visible source tokens.
        embedded[expected_tokens.eq(BOS) | expected_tokens.eq(END)].square().sum().backward()
        for boundary in (BOS, END):
            assert self.backbone.embedding.weight.grad[boundary].abs().sum() > 0
        self.backbone.zero_grad(set_to_none=True)
        self.checks["visible_boundary_input_rows_receive_gradients_and_are_never_masked"] = True
        outputs = self.backbone(batch["source"], hidden)
        altered = batch["source"].clone()
        altered[hidden] = (altered[hidden] + 1) % 4
        changed = self.backbone(altered, hidden)
        self.close("stage1_masked_letters_do_not_leak", outputs["source_logits"], changed["source_logits"])
        logits = self.backbone.head_logits(outputs["memory"])
        assert logits.shape == (*expected_tokens.shape, 8)
        assert self.backbone.embedding.weight.shape == (8, self.config["model"]["width"])
        assert self.backbone.head_bias.shape == (8,)
        tied = F.linear(self.backbone.transform_head(outputs["memory"]), self.backbone.embedding.weight, self.backbone.head_bias)
        self.close("stage1_all_eight_readout_rows_use_input_embedding_weights", logits, tied)
        objective = MaskedPretrainingLoss()
        loss, stats = objective(outputs, batch)
        per_token = F.cross_entropy(logits.transpose(1, 2), expected_targets, ignore_index=PAD, reduction="none")
        self.close("stage1_normalizes_each_example_by_masked_DNA_plus_two_boundaries", loss,
                   (per_token.sum(1) / (hidden.sum(1) + 2)).mean())
        assert stats["masked_bases"] == hidden.sum()
        assert stats["boundary_tokens"] == 2 * len(hidden)
        self.close("stage1_DNA_validation_stat_excludes_boundaries", stats["masked_nll"], per_token[expected_hidden].sum())
        self.close("stage1_boundary_stat_counts_START_and_END", stats["boundary_nll"],
                   per_token[expected_tokens.eq(BOS) | expected_tokens.eq(END)].sum())
        loss.backward()
        for p in [self.backbone.embedding.weight, self.backbone.stem.weight, self.backbone.head_dense.weight]:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for boundary in (BOS, END):
            assert self.backbone.embedding.weight.grad[boundary].abs().sum() > 0
        self.checks["stage1_embeddings_boundaries_CNN_and_head_receive_gradients"] = True
        self.backbone.zero_grad(set_to_none=True)
        # Unmasked DNA and PAD positions must never be source-loss labels.
        independent_logits = outputs["source_logits"].detach().requires_grad_()
        masked_loss, _ = objective(dict(outputs, source_logits=independent_logits), batch)
        masked_loss.backward()
        assert (independent_logits.grad[expected_targets.eq(PAD)] == 0).all()
        assert (independent_logits.grad[expected_targets.ne(PAD)].abs().sum(-1) > 0).all()
        empty = torch.zeros_like(hidden)
        boundary_outputs = self.backbone(batch["source"], empty)
        boundary_loss, boundary_stats = objective(boundary_outputs, batch)
        assert boundary_loss.item() > 0 and torch.isfinite(boundary_loss)
        assert (boundary_outputs["source_targets"].ne(PAD).sum(1) == 2).all()
        assert boundary_stats["masked_bases"] == 0 and boundary_stats["masked_nll"] == 0
        assert boundary_stats["boundary_tokens"] == 2 * len(hidden)
        boundary_loss.backward()
        # Negative bias gradients prove START/END are positive CE labels,
        # not merely alternative classes receiving negative supervision.
        for boundary in (BOS, END):
            assert self.backbone.head_bias.grad[boundary] < 0
            assert self.backbone.embedding.weight.grad[boundary].abs().sum() > 0
        self.backbone.zero_grad(set_to_none=True)
        self.checks["source_loss_ignores_unmasked_DNA_PAD_and_trains_both_boundaries_without_DNA_masks"] = True
        # No fake trained checkpoint is created. Test the guard with zero steps.
        with tempfile.TemporaryDirectory(prefix="ltr10_pretrain_check_") as tmp:
            checkpoint = Path(tmp) / "zero_step.pt"
            torch.save({"model_state_dict": self.backbone.state_dict(), "model_settings": self.backbone.settings,
                        "pretraining_receipt": {"stage": "masked_source_pretraining", "optimizer_steps": 0}}, checkpoint)
            try:
                MaskedDNABackbone.from_pretrained(checkpoint, self.config["model"])
            except ValueError:
                pass
            else:
                raise AssertionError("A zero-step checkpoint was accepted as pretrained")
        try:
            EvolutionModel(self.backbone, self.config)
        except ValueError:
            pass
        else:
            raise AssertionError("Production construction accepted random weights")
        self.checks["untrained_backbones_rejected_for_production"] = True
        # Old DNA-only checkpoints have incompatible vocabulary tensors and
        # architecture metadata. Check rejection without inventing training.
        legacy_keys = ("width", "cnn_channels", "first_kernel", "convolution_kernel", "dilations")
        legacy_settings = {key: self.backbone.settings[key] for key in legacy_keys}
        assert legacy_settings != self.backbone.settings
        legacy_state = {key: value.clone() for key, value in self.backbone.state_dict().items()}
        legacy_state["embedding.weight"] = legacy_state["embedding.weight"][:5]
        legacy_state["head_bias"] = legacy_state["head_bias"][:4]
        try:
            MaskedDNABackbone(self.config["model"]).load_state_dict(legacy_state, strict=True)
        except RuntimeError as error:
            assert "size mismatch" in str(error)
        else:
            raise AssertionError("Legacy DNA-only weights were accepted by the boundary-aware backbone")
        self.checks["legacy_DNA_only_vocabulary_and_architecture_are_incompatible"] = True

    def check_transfer_and_gradients(self):
        # This object is explicitly software-check-only. All tensors are random;
        # no actual pretrained checkpoint or measured prediction result is implied.
        self.model = EvolutionModel(self.backbone, self.config, allow_untrained=True).eval()
        before = {key: value.clone() for key, value in self.model.backbone.state_dict().items()}
        self.model.train()
        assert not self.model.backbone.training
        assert all(not p.requires_grad for p in self.model.backbone.parameters())
        self.model.eval()
        letters = torch.tensor([[BOS, 0, 1, 2, 3]])
        embeddings, _ = self.model.target_embeddings(letters)
        self.close("stage2_target_START_is_the_frozen_native_embedding", embeddings[0, 0], self.backbone.embedding.weight[BOS])
        self.close("stage2_target_DNA_embeddings_are_transferred_exactly", embeddings[0, 1:], self.backbone.embedding.weight[:4])
        assert not hasattr(self.model, "start") and not hasattr(self.model, "end_head")
        assert not any(name.startswith(("start", "end_head")) for name, _ in self.model.named_parameters())
        self.checks["stage2_has_no_new_START_or_END_parameters"] = True
        batch = self.toy_batch()
        hidden = torch.zeros_like(batch["source"], dtype=torch.bool)
        hidden[:, 1] = True
        target_states = []
        hook = self.model.target_norm.register_forward_hook(
            lambda module, args, output: target_states.append(output.detach().clone()))
        try:
            outputs = self.model(batch, hidden=hidden)
        finally:
            hook.remove()
        assert len(target_states) == 1
        native_logits = self.backbone.head_logits(target_states[0])
        assert outputs["target_logits"].shape[-1] == 5
        self.close("stage2_target_readout_is_native_DNA_and_END_rows_only", outputs["target_logits"], native_logits[..., :5])
        self.close("stage2_END_logit_uses_pretrained_frozen_native_END_row", outputs["target_logits"][..., END], native_logits[..., END])
        _, terms = EvolutionLoss()(outputs, batch)
        terms["source_mlm_ce"].backward()
        for block in self.model.source_encoders:
            assert block.attention.q.weight.grad is not None and block.attention.q.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in self.model.decoders.parameters())
        assert all(p.grad is None for p in self.model.backbone.parameters())
        self.checks["stage2_reconstruction_trains_all_source_Transformers_through_frozen_head"] = len(self.model.source_encoders)
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(batch, hidden=hidden)
        EvolutionLoss(source_weight=0)(outputs, batch)[0].backward()
        for p in [layer.self_attention.q.weight for layer in self.model.decoders]:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        assert all(p.grad is None for p in self.model.backbone.parameters())
        for key, value in self.model.backbone.state_dict().items():
            assert torch.equal(value, before[key]), key
        self.checks["stage2_target_gradient_flow_and_frozen_weights_unchanged"] = True
        self.model.zero_grad(set_to_none=True)
        # END is a real target label even for the shorter padded example.
        # Its loss must train the decoder through the frozen nonlinear head.
        outputs = self.model(batch, mask_source=False)
        end_positions = batch["target_labels"].eq(END)
        assert end_positions.sum() == batch["source"].shape[0]
        end_logits = outputs["target_logits"][end_positions]
        F.cross_entropy(end_logits, torch.full((len(end_logits),), END, dtype=torch.long)).backward()
        for block in self.model.decoders:
            gradient = block.self_attention.q.weight.grad
            assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        assert all(p.grad is None for p in self.model.backbone.parameters())
        for key, value in self.model.backbone.state_dict().items():
            assert torch.equal(value, before[key]), key
        self.checks["END_only_target_loss_trains_decoder_through_frozen_head"] = True
        self.model.zero_grad(set_to_none=True)
        # An explicit all-false DNA mask still requests boundary reconstruction;
        # this path is distinct from clean evaluation with no auxiliary head.
        outputs = self.model(batch, hidden=torch.zeros_like(hidden))
        assert outputs["source_logits"] is not None and outputs["source_logits"].shape[-1] == 8
        _, terms = EvolutionLoss()(outputs, batch)
        assert terms["source_mlm_ce"] > 0
        terms["source_mlm_ce"].backward()
        for block in self.model.source_encoders:
            gradient = block.attention.q.weight.grad
            assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        assert all(p.grad is None for p in self.model.decoders.parameters())
        assert all(p.grad is None for p in self.model.backbone.parameters())
        self.checks["stage2_boundary_only_auxiliary_loss_trains_all_source_layers"] = len(self.model.source_encoders)
        self.model.zero_grad(set_to_none=True)
        with torch.no_grad():
            expected, _ = self.model.encode(batch["source"], hidden)
            observed = []
            hooks = [layer.register_forward_pre_hook(lambda module, args: observed.append(args[2].detach().clone()))
                     for layer in self.model.decoders]
            try:
                self.model(batch, hidden=hidden)
            finally:
                for hook in hooks:
                    hook.remove()
            depth = self.config["model"]["source_transformer_layers"]
            assert len(observed) == len(expected) == len(self.model.decoders) == depth
            for i in range(depth):
                self.close(f"decoder_{i+1}_reads_source_layer_{i+1}", observed[i], expected[i])
            for previous, current in zip(observed, observed[1:]):
                assert not torch.equal(previous, current)

    def check_stage2_automatic_masking(self):
        """Verify actual training-mode draws, not only explicitly supplied masks."""
        batch = self.toy_batch()
        source = batch["source"]
        draws = torch.linspace(0, 1, source.numel()).reshape_as(source)
        second = draws.flatten().roll(4).reshape_as(source)
        probability = self.config["masking"]["source_probability"]
        self.model.train()
        try:
            with torch.no_grad(), patch("torch.rand", side_effect=[draws, second]) as sampler:
                outputs1 = self.model(batch)
                outputs2 = self.model(batch)
            assert sampler.call_count == 2
            assert torch.equal(outputs1["hidden"], (draws < probability) & (source != PAD))
            assert torch.equal(outputs2["hidden"], (second < probability) & (source != PAD))
            assert not torch.equal(outputs1["hidden"], outputs2["hidden"])
            assert outputs1["source_logits"] is not None and outputs2["source_logits"] is not None
            assert EvolutionLoss()(outputs1, batch)[1]["source_mlm_ce"] > 0
            assert not self.model.backbone.training
            self.checks["stage2_training_redraws_source_masks_and_reconstructs"] = {
                "mask_probability": probability,
                "reconstruction_weight": self.config["loss"]["source_reconstruction_weight"],
                "source_transformer_layers": len(self.model.source_encoders),
                "decoder_layers": len(self.model.decoders)}
        finally:
            self.model.eval()

    def check_prediction_semantics(self):
        batch = self.toy_batch()
        hidden = torch.zeros_like(batch["source"], dtype=torch.bool)
        hidden[:, 1] = True
        with torch.no_grad():
            outputs = self.model(batch, hidden=hidden)
            changed = copy.deepcopy(batch)
            changed["source"][hidden] = (changed["source"][hidden] + 1) % 4
            alternative = self.model(changed, hidden=hidden)
            self.close("stage2_masked_source_letters_do_not_leak", outputs["target_logits"], alternative["target_logits"])
            changed = copy.deepcopy(batch)
            changed["target_inputs"][0, 3:] = (changed["target_inputs"][0, 3:] + 1) % 4
            alternative = self.model(changed, hidden=hidden)
            self.close("future_target_letters_cannot_leak", outputs["target_logits"][0, :3], alternative["target_logits"][0, :3])
            shorter = {k: v[:1].clone() for k, v in batch.items()}
            shorter["target_inputs"] = shorter["target_inputs"][:, :3]
            shorter["target_labels"] = shorter["target_labels"][:, :3]
            alternative = self.model(shorter, hidden=hidden[:1])
            self.close("prefix_predictions_do_not_depend_on_final_length", outputs["target_logits"][:1, :3], alternative["target_logits"])
            padded = {k: F.pad(v, (0, 11), value=PAD) if v.ndim == 2 else v for k, v in batch.items()}
            alternative = self.model(padded, hidden=F.pad(hidden, (0, 11)))
            self.close("extra_padding_does_not_change_predictions", outputs["target_logits"], alternative["target_logits"][:, :batch["target_inputs"].shape[1]])
            self.close("extra_padding_does_not_change_loss", EvolutionLoss()(outputs, batch)[0], EvolutionLoss()(alternative, padded)[0])
            clean = self.model(batch)
            assert not clean["hidden"].any() and clean["source_logits"] is None
            self.checks["evolution_evaluation_defaults_to_clean_source"] = True
            uniform = dict(clean, target_logits=torch.zeros_like(clean["target_logits"]))
            rows = EvolutionLoss.score_rows(uniform, batch)
            assert set(rows) == {"joint_bits", "bases"}
            self.close("single_joint_metric_includes_END_once", rows["joint_bits"], (rows["bases"] + 1) * math.log2(5))

    def check_data_views(self):
        train = self.sources.folds["train"].items
        validation = self.sources.folds["validation"].items
        assert len(train) == 10195 and len(validation) == 1675 and len(self.data.folds["validation"]) == 1799
        for item in train:
            original = self.data.folds["train"].pairs[item.original_row_index]
            assert item.sequence == original.source and item.copy_id == original.source_id
        train_collator = self.sources.collator("train")
        valid_collator = self.sources.collator("validation")
        assert set(train_collator(train[:4])) == {"source", "hidden"}
        for item in validation[:8]:
            direct = valid_collator([item])["hidden"][0, :len(item.sequence)]
            torch.rand(19)  # Fixed validation masks must not consume global RNG.
            in_batch = valid_collator([validation[-1], item])["hidden"][1, :len(item.sequence)]
            assert torch.equal(direct, in_batch)
        self.checks["pretraining_source_only_and_stable_validation_masks"] = True
        source_batch = train_collator(train[:4])
        # Use a fresh random backbone because the earlier one was frozen for
        # phase 2. These checks perform forwards/backwards only, never fitting.
        native = MaskedDNABackbone(self.config["model"])
        loss, _ = MaskedPretrainingLoss()(native(source_batch["source"], source_batch["hidden"]), source_batch)
        assert torch.isfinite(loss)
        pair_batch = RegionCollator()(self.data.folds["train"].pairs[:4])
        with torch.no_grad():
            prediction = self.model(pair_batch, mask_source=True)
            assert torch.isfinite(EvolutionLoss()(prediction, pair_batch)[0])
        self.checks["real_training_rows_run_in_both_stages"] = True

    def run(self):
        start = time.monotonic()
        self.check_pretraining()
        self.check_transfer_and_gradients()
        self.check_stage2_automatic_masking()
        self.check_prediction_semantics()
        self.check_data_views()
        self.data.verify_unchanged()
        result = {"status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "device": "cpu", "python": platform.python_version(), "torch": torch.__version__,
                  "optimizer_steps": 0, "trained_checkpoint_created": False, "wandb_contacted": False,
                  "test_performance_evaluated": False, "elapsed_seconds": time.monotonic() - start,
                  "stage1_parameters": MaskedDNABackbone(self.config["model"]).parameter_counts(),
                  "stage2_parameters": self.model.parameter_counts(), "CNN_receptive_field": self.backbone.receptive_field,
                  "checks": self.checks, "input_hashes": self.data.input_hashes,
                  "source_hashes": {str(p.relative_to(REPO)): sha256(p) for p in
                                    [*sorted((EXPERIMENT / "config").glob("*.yaml")),
                                     *sorted((EXPERIMENT / "model").glob("*.py")), *sorted((EXPERIMENT / "scripts").glob("*.py"))]}}
        target = EXPERIMENT / "results/implementation_checks.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: result[k] for k in ["status", "elapsed_seconds", "stage1_parameters", "stage2_parameters"]}, indent=2))


if __name__ == "__main__":
    TwoStageChecks().run()

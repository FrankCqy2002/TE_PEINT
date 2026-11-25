"""Numerical and interface checks before fitting any Evo 2 adapter weights."""
from __future__ import annotations

import importlib.metadata
import json
import time

import numpy as np
import torch

import bootstrap
from bootstrap import EXPERIMENT, REPO
from common import import_file, save_json, sha256
from dataset import BranchDataset
from training import setup

network = import_file("ltr10_evo2_network", EXPERIMENT / "model/network.py")


class EvoImplementationChecks:
    """Use official forward references, plus source-mask and decoder checks."""

    def __init__(self, config):
        self.config = config

    def run(self):
        start = time.monotonic()
        config = self.config
        paths = [*EXPERIMENT.glob("scripts/*.py"), *EXPERIMENT.glob("model/*.py"), config.path]
        sources = {str(p): sha256(p) for p in paths}
        checkpoint = config.path_for("checkpoint")
        if sha256(checkpoint) != config.values["model"]["evo2"]["checkpoint_sha256"]:
            raise ValueError("Evo 2 checkpoint checksum mismatch")
        setup(config, config.values["train"]["seed"])
        torch.cuda.reset_peak_memory_stats()
        features = network.encoder.FrozenEvo2Features(config.values["model"]["evo2"], checkpoint).cuda()

        # The upstream script prints failures without returning a nonzero status.
        # Enforce its documented tolerance here so a failed model cannot train.
        from evo2.test.test_evo2 import read_prompts, test_forward_pass
        prompts = read_prompts(str(REPO / "data/evo2/raw/source/evo2/evo2/test/data/prompts.csv"))
        accuracies, losses = test_forward_pass(model=features.runtime, sequences=prompts)
        mean_loss = float(np.mean(losses))
        error = abs(mean_loss - 0.3520508)
        save_json(config.results / "upstream_forward_check.json", {
            "observed_mean_loss": mean_loss, "expected_mean_loss": 0.3520508,
            "absolute_tolerance": 0.001, "absolute_error": error,
            "mean_accuracy": float(np.mean(accuracies)), "losses": losses,
            "status": "passed" if error < 0.001 else "failed"})
        if error >= 0.001:
            raise AssertionError(f"Official Evo 2 forward reference failed: error {error}")

        dataset = BranchDataset(config)
        batch = dataset.batch("train", [0, 1], "cuda")
        source = batch["source"][:, :128].clone()
        hidden = torch.zeros_like(source, dtype=torch.bool)
        hidden[:, 7] = True
        changed = source.clone()
        changed[:, 7] = (changed[:, 7] + 1) % 4
        assert torch.equal(features.token_ids(source, hidden), features.token_ids(changed, hidden))
        assert (features.token_ids(source, hidden)[:, 7] == 78).all()
        empty = torch.zeros_like(hidden)
        with torch.no_grad():
            original = features(source, empty)
            repeated = features(source, empty)
            assert torch.equal(original, repeated), "Identical sources must produce identical features"
            altered = features(changed, empty)
            masked = features(source, hidden)
            masked_changed = features(changed, hidden)
            # This is the leakage condition the masked-source objective needs:
            # the identity of a hidden source letter must have no effect anywhere.
            assert torch.equal(masked, masked_changed), "Hidden source identity leaked into encoder features"
            padded = torch.nn.functional.pad(source, (0, 64), value=4)
            padded_features = features(padded, torch.zeros_like(padded, dtype=torch.bool))
            relative_padding_error = float((original - padded_features[:, :128]).float().square().mean().sqrt()
                                           / original.float().square().mean().sqrt().clamp(min=1e-8))
            # Both modes trim redundant all-padding columns. This checks buffer
            # padding invariance; a separate mixed-length benchmark measures
            # differences when a longer real sequence joins the batch.
            assert relative_padding_error == 0, relative_padding_error
            assert not padded_features[:, 128:].any()
            prefix_error = float((original[:, :7] - altered[:, :7]).abs().max())
            prefix_relative_error = float((original[:, :7] - altered[:, :7]).float().square().mean().sqrt()
                                          / original[:, :7].float().square().mean().sqrt().clamp(min=1e-8))
            # Record numerical deviations from mathematical source causality.
            # The BF16/FFT implementation is not bitwise prefix-invariant. This
            # encoder may observe the entire source, followed by bidirectional
            # source Transformers, so source-prefix invariance is not a leakage
            # requirement. Target causality below remains a mandatory check.
            assert not torch.equal(original[:, 7], altered[:, 7]), "Current-base information is absent"
            assert original.shape == (2, 128, 4096)

        model = network.EvoObservedDNAModel(config.values["model"], checkpoint, features=features).cuda().eval()
        short = {"source": source, "region": torch.ones_like(source),
                 "target": batch["target"][:, :32], "distance": batch["distance"]}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            memories, valid, _ = model.encode(short)
            original_target = model.decode(short["target"], memories, valid, short["distance"])
            future = short["target"].clone()
            future[:, 8:] = (future[:, 8:] + 1) % 4
            altered_target = model.decode(future, memories, valid, short["distance"])
            target_causal_error = float((original_target[:, :9] - altered_target[:, :9]).abs().max())
            assert target_causal_error < 1e-5
            assert original_target.shape == (2, 32, 4)
        model.train()
        assert not features.training and not features.encoder.training
        assert not any(p.requires_grad for p in features.parameters())
        if sources != {str(p): sha256(p) for p in paths}:
            raise RuntimeError("Implementation changed during verification; rerun checks")
        result = {"status": "passed", "elapsed_seconds": time.monotonic() - start,
                  "source_sha256": sources,
                  "checkpoint_sha256": config.values["model"]["evo2"]["checkpoint_sha256"],
                  "input_sha256": dataset.hashes, "official_reference_loss": mean_loss,
                  "official_reference_error": error, "source_feature_shape": list(original.shape),
                  "relative_padding_error": relative_padding_error,
                  "padding_mode": features.padding_mode,
                  "feature_execution": features.feature_execution,
                  "source_future_change_prefix_error": prefix_error,
                  "source_future_change_prefix_relative_rms": prefix_relative_error,
                  "source_prefix_invariance_required": False,
                  "target_future_change_prefix_error": target_causal_error,
                  "mask_applied_before_encoder": True, "hidden_identity_feature_invariance": True,
                  "identical_source_features_reproducible": True, "encoder_frozen_and_eval": True,
                  "parameter_counts": model.parameter_counts(),
                  "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                  "versions": {k: importlib.metadata.version(k) for k in ["torch", "evo2", "vtx", "flash-attn", "wandb"]}}
        save_json(config.results / "implementation_checks.json", result)
        return result

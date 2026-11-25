"""Implementation checks, distinct from the deferred biological reliability study."""
from __future__ import annotations

import itertools
import math

import torch

from common import EXPERIMENT, REPO, import_file, save_json

network = import_file("ltr17_network", EXPERIMENT / "model/network.py")


class ImplementationChecks:
    def __init__(self, config):
        self.config = config

    def random_control(self, device="cuda"):
        """Randomize the CNN without changing either trainable or CUDA RNG state."""
        torch.manual_seed(17)
        # Loading the shared tower consumes the same CPU draws in both variants.
        ordinary = network.FrozenLTRFeatures(self.config.path_for("checkpoint"))
        after_ordinary = torch.random.get_rng_state().clone()
        del ordinary
        torch.manual_seed(17)
        before_cuda = torch.cuda.get_rng_state().clone() if device == "cuda" else None
        randomized = network.FrozenLTRFeatures(self.config.path_for("checkpoint"), random_weights=True, seed=17)
        assert torch.equal(torch.random.get_rng_state(), after_ordinary), "Random control changes trainable initialization RNG"
        if before_cuda is not None:
            assert torch.equal(torch.cuda.get_rng_state(), before_cuda), "Random control changes CUDA training RNG"
        for bn in randomized.tower.normalizations:
            assert not bn.running_mean.any() and torch.equal(bn.running_var, torch.ones_like(bn.running_var))
            assert not bn.bias.any() and torch.equal(bn.weight, torch.ones_like(bn.weight))
        result = {"status": "passed", "device": device, "CPU_initialization_stream_preserved": True,
                  "CUDA_training_stream_preserved": before_cuda is not None, "all_BN_pretraining_removed": True}
        save_json(self.config.results / "random_control_checks.json", result)
        return result

    def run(self, device="cpu"):
        torch.set_num_threads(self.config.values["train"]["cpu_threads"])
        torch.manual_seed(17)
        model = network.ObservedDNAModel(self.config.values["model"], self.config.path_for("checkpoint")).to(device).eval()
        source = torch.tensor([[0, 1, 2, 3, 4]], device=device)
        hidden = torch.tensor([[False, True, False, False, False]], device=device)
        masked = model.features.input_array(source, hidden)
        changed = source.clone()
        changed[0, 1] = 3
        assert torch.equal(masked, model.features.input_array(changed, hidden)), "Masked base identity leaks into CNN"
        pad = model.features.padding
        assert pad == 384 and torch.equal(masked[0, pad + 1], torch.full((4,), 0.25, device=device))
        assert not masked[0, :pad].any() and not masked[0, pad + 4:].any()
        model.train()
        assert not model.features.training and all(not p.requires_grad for p in model.features.parameters())
        assert all(not bn.training for bn in model.features.tower.normalizations)
        model.eval()
        target = torch.tensor([[0, 1, 2, 3] * 4], device=device)
        memories = [torch.randn(1, 20, 128, device=device) for _ in range(2)]
        valid = torch.ones(1, 20, device=device, dtype=torch.bool)
        d = torch.tensor([0.02], device=device)
        with torch.no_grad():
            original = model.decode(target, memories, valid, d)
            future = target.clone()
            future[:, 8:] = (future[:, 8:] + 1) % 4
            perturbed = model.decode(future, memories, valid, d)
            causal_error = (original[:, :9] - perturbed[:, :9]).abs().max().item()
            assert causal_error < 1e-5, "Future target DNA affects an earlier prediction"
            padded = torch.nn.functional.pad(target, (0, 4), value=4)
            padding_error = (original - model.decode(padded, memories, valid, d)[:, :16]).abs().max().item()
            assert padding_error < 1e-5
            altered_memory = [memories[0] + torch.randn_like(memories[0]), memories[1]]
            assert not torch.allclose(original, model.decode(target, altered_memory, valid, d)), "First encoder memory is ignored"
            model.variant = "no_distance"
            a = model.decode(target, memories, valid, d)
            b = model.decode(target, memories, valid, d * 10)
            assert torch.equal(a, b), "No-distance control still consumes distance"
            assert torch.allclose(a.softmax(-1).sum(-1), torch.ones_like(a[..., 0]), atol=1e-6)
            model.variant = "full"
            # BF16 is used in real training. This catches RoPE Q/K/V dtype bugs.
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    assert torch.isfinite(model.decode(target, memories, valid, d)).all()
                batch = {"source": torch.tensor([[0, 1, 2, 3] * 52], device=device),
                         "region": torch.ones(1, 208, dtype=torch.long, device=device),
                         "target": target, "distance": d}
                # An extra zero-padded tensor margin must not change observed
                # convolution cells, even when another batch row is longer.
                raw = model.features(batch["source"], torch.zeros_like(batch["source"], dtype=torch.bool))
                padded_x = torch.nn.functional.pad(batch["source"], (0, 64), value=4)
                extended = model.features(padded_x, torch.zeros_like(padded_x, dtype=torch.bool))[:, :208]
                conv_padding_error = (raw - extended).abs().max().item()
                assert torch.allclose(raw, extended, atol=2e-5, rtol=2e-5), "CNN boundary changes with batch padding"
            else:
                conv_padding_error = None
        baseline = import_file("ltr17_baseline_model", REPO / "tests/2026-11-14_ltr10_fragment_model/model/baseline.py").ObservedLengthTransducer()
        total = sum(math.exp(baseline.log_probability("AC", "".join(y), 0.1)) for y in itertools.product("ACGT", repeat=3))
        assert abs(total - 1) < 1e-10, "Classical comparator is not normalized at fixed length"
        from deferred_analysis import ScopeGate
        for stage in ["interactions_and_sequence_organization", "reliability_and_biological_relevance", "calibrated_constraint"]:
            try:
                ScopeGate(self.config).require(stage)
            except PermissionError:
                pass
            else:
                raise AssertionError(f"Deferred analysis unexpectedly enabled: {stage}")
        result = {"status": "passed", "device": device, "causal_max_error": causal_error,
                  "target_padding_max_error": padding_error, "convolution_padding_max_error": conv_padding_error,
                  "tiny_baseline_probability_sum": total, "parameter_counts_width128": model.parameter_counts(),
                  "checks": ["mask_before_convolutions", "zero_observation_padding", "frozen_CNN_and_BN", "causal_target", "paired_layer_memories", "no_distance_control", "four_base_probabilities", "length_conditioned_baseline", "deferred_analysis_gates"]}
        save_json(self.config.results / f"implementation_checks_{device}.json", result)
        return result

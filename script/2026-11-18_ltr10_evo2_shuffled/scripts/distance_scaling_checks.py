"""CPU integration checks for distance scaling, without loading Evo 2 weights.

Use the real training manifest only for calibration, and synthetic DNA/features
for model checks. These checks establish software behavior, not better accuracy.
"""
from __future__ import annotations

import argparse
import copy
import io
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import bootstrap
from bootstrap import EXPERIMENT, PREVIOUS
from common import Config, import_file, save_json, sha256
from distance_scaling import DistanceCalibration

network = import_file("distance_scaling_checked_network", EXPERIMENT / "model/network.py")


class FixtureFeatures(nn.Module):
    """Small, deterministic frozen features for exercising the actual decoder."""
    feature_width = 8

    def forward(self, source, hidden):
        valid = source != 4
        letters = F.one_hot(source.clamp(max=3), 4).float() * valid[..., None]
        letters = letters.masked_fill(hidden[..., None], 0)
        return torch.cat([letters, letters], dim=-1)


class DistanceScalingChecks:
    def __init__(self, config):
        self.config = config

    def run(self):
        torch.set_num_threads(4)
        torch.manual_seed(181118)
        calibration = DistanceCalibration(self.config).verify()
        settings = self.config.values["model"]
        scaled = network.EvoObservedDNAModel(settings, None, features=FixtureFeatures()).eval()
        unscaled_settings = copy.deepcopy(settings)
        unscaled_settings.pop("distance_scaling")
        unscaled = network.EvoObservedDNAModel(unscaled_settings, None, features=FixtureFeatures()).eval()
        shared_state = {k: v for k, v in scaled.state_dict().items() if k != "distance_scale"}
        missing = unscaled.load_state_dict(shared_state, strict=False)
        assert missing.missing_keys == ["distance_scale"] and not missing.unexpected_keys
        assert unscaled.distance_scale.item() == 1.0

        raw = torch.tensor([0, calibration["reference_median"], .65], dtype=torch.float32)
        assert torch.equal(unscaled.distance_embedding(raw),
                           network.old.ObservedDNAModel.distance_embedding(unscaled, raw))
        assert torch.equal(scaled.distance_embedding(raw[:1]), unscaled.distance_embedding(raw[:1]))
        normalized = raw * scaled.distance_scale
        torch.testing.assert_close(normalized[1], torch.tensor(1.0))
        assert (normalized[1:] > normalized[:-1]).all()
        original_raw = raw.clone()

        # The complete paired Transformer must agree with manual rescaling in
        # an otherwise identical unscaled model. This catches double scaling or
        # applying the transform in the wrong part of the forward path.
        source = torch.tensor([[0, 1, 2, 3, 0, 1, 4], [1, 2, 3, 0, 1, 4, 4],
                               [2, 3, 0, 1, 2, 3, 0]])
        target = torch.tensor([[1, 2, 3, 0, 1], [2, 3, 0, 1, 4], [3, 0, 1, 2, 3]])
        batch = {"source": source, "region": (source != 4).long(),
                 "target": target, "distance": raw}
        manual = {**batch, "distance": normalized}
        errors = {}
        for precision in [torch.float32, torch.bfloat16]:
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16,
                                                  enabled=precision == torch.bfloat16):
                expected = unscaled(manual)[1]
                actual = scaled(batch)[1]
            assert torch.equal(actual, expected)
            errors[str(precision)] = float((actual - expected).abs().max())
        assert torch.equal(batch["distance"], original_raw)

        # Autograd must still reach the distance input and trainable decoder.
        differentiable_raw = raw.clone().requires_grad_()
        logits = scaled({**batch, "distance": differentiable_raw})[1]
        sums, lengths, _ = network.PredictionLoss.target_rows(logits, target)
        (sums / lengths).mean().backward()
        gradient = differentiable_raw.grad
        assert torch.isfinite(gradient).all() and (gradient.abs() > 0).any()
        assert not scaled.distance_scale.requires_grad and scaled.distance_scale.grad is None
        assert all(torch.isfinite(p.grad).all() for p in scaled.parameters() if p.grad is not None)

        # Verify an actual serialization round trip restores the scale along
        # with the weights, rather than silently reverting to scale 1.
        checkpoint = io.BytesIO()
        torch.save(scaled.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = network.EvoObservedDNAModel(unscaled_settings, None, features=FixtureFeatures()).eval()
        restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        with torch.no_grad():
            assert torch.equal(restored(batch)[1], scaled(batch)[1])
        assert torch.equal(restored.distance_scale, scaled.distance_scale)

        stale = copy.deepcopy(self.config)
        stale.values["model"]["distance_scaling"]["training_pairs_sha256"] = "stale"
        try:
            DistanceCalibration(stale).verify()
        except ValueError:
            pass
        else:
            raise AssertionError("A calibration for different input data was accepted")
        assert DistanceCalibration(self.config).verify() == calibration

        with torch.no_grad():
            zero = scaled.distance_embedding(raw[:1])
            old_rms = float((unscaled.distance_embedding(raw[1:2]) - zero).square().mean().sqrt())
            new_rms = float((scaled.distance_embedding(raw[1:2]) - zero).square().mean().sqrt())
        sources = [Path(__file__), EXPERIMENT / "scripts/distance_scaling.py",
                   EXPERIMENT / "model/network.py", PREVIOUS / "model/network.py", self.config.path]
        result = {
            "status": "passed", "device": "cpu", "biological_performance_measured": False,
            "Evo2_weights_loaded": False, "calibration": calibration,
            "zero_preserved": True, "raw_input_unchanged": True,
            "scale_one_matches_legacy_embedding": True,
            "manual_rescaling_full_forward_max_abs_error": errors,
            "checkpoint_scale_roundtrip_exact": True, "stale_calibration_rejected": True,
            "finite_nonzero_distance_gradient": gradient.tolist(),
            "median_vs_zero_embedding_rms_before": old_rms,
            "median_vs_zero_embedding_rms_after": new_rms,
            "source_sha256": {str(p.resolve()): sha256(p) for p in sources},
        }
        save_json(self.config.results / "distance_scaling_checks.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/convergence.yaml")
    args = parser.parse_args()
    print(DistanceScalingChecks(Config(args.config)).run())

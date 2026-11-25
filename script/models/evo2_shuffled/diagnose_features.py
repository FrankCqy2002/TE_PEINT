"""Measure reproducibility and future-base effects in frozen Evo 2 features."""
import json

import torch

import bootstrap
from bootstrap import EXPERIMENT
from common import Config, import_file, save_json
from dataset import BranchDataset
from training import setup


class FeatureDiagnostics:
    """Separate absolute feature scale from relative numerical differences."""

    @staticmethod
    def difference(first, second):
        first, second = first.float(), second.float()
        delta = first - second
        scale = first.square().mean().sqrt().clamp(min=1e-8)
        return {"max_absolute": delta.abs().max().item(),
                "relative_rms": (delta.square().mean().sqrt() / scale).item(),
                "reference_rms": scale.item()}

    def run(self):
        config = Config(EXPERIMENT / "config/workflow.yaml")
        setup(config, config.values["train"]["seed"])
        encoder = import_file("evo2_diagnostic_encoder", EXPERIMENT / "model/evo2_encoder.py")
        features = encoder.FrozenEvo2Features(config.values["model"]["evo2"], config.path_for("checkpoint")).cuda()
        source = BranchDataset(config).batch("train", [0, 1], "cuda")["source"][:, :128].clone()
        hidden = torch.zeros_like(source, dtype=torch.bool)
        changed = source.clone()
        changed[:, 7] = (changed[:, 7] + 1) % 4
        original = features(source, hidden)
        repeated = features(source, hidden)
        altered = features(changed, hidden)
        hidden[:, 7] = True
        masked = features(source, hidden)
        masked_changed = features(changed, hidden)
        result = {"same_input": self.difference(original, repeated),
                  "before_changed_base": self.difference(original[:, :7], altered[:, :7]),
                  "at_changed_base": self.difference(original[:, 7], altered[:, 7]),
                  "masked_identity_change": self.difference(masked, masked_changed),
                  "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
        save_json(config.results / "feature_diagnostics.json", result)
        return result


if __name__ == "__main__":
    print(json.dumps(FeatureDiagnostics().run(), indent=2))

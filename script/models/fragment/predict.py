"""Generate observed LTR10 regions from a completed, verified model checkpoint.

The target length and corresponding source interval are supplied observations.
This command does not infer complete biological LTR lengths or evolutionary time.
Source DNA comes from the curated database; CNN features must match its hash.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from common import Config, save_json, sha256
from feature_store import CompactFeatureStore
from training_data import observed


class ObservedRegionPredictor:
    """Load a completed local fit, verify it, and expose explicit model conditions."""

    def __init__(self, config, checkpoint, device):
        self.config, self.checkpoint = config, Path(checkpoint).resolve()
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        result = json.loads((self.checkpoint.parent / "result.json").read_text())
        if result["status"] != "passed" or result["settings"]["pilot"]:
            raise ValueError("Choose a completed full-training checkpoint")
        if sha256(self.checkpoint) != result["checkpoint_sha256"]:
            raise ValueError("Checkpoint differs from the completed run")
        if result["settings"]["config_sha256"] != sha256(config.path):
            raise ValueError(
                "Configuration differs from this checkpoint's training configuration"
            )
        self.name = result["settings"]["model"]
        self.model = observed.ObservedRegionModel(
            config.values["model"], self.name == "with_CNN"
        ).to(self.device)
        # Only this workflow's checksum-verified local checkpoint is accepted.
        saved = torch.load(
            self.checkpoint, map_location=self.device, weights_only=False
        )
        if saved["settings"] != result["settings"]:
            raise ValueError("Serialized model settings differ from the run record")
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.copies = {r["copy_id"]: r for r in config.copies()}
        self.store = CompactFeatureStore(config) if self.name == "with_CNN" else None
        self.training_result = result

    def generate(
        self,
        copy_id,
        source_start,
        source_end,
        distance,
        target_length,
        samples=1,
        seed=17,
    ):
        if copy_id not in self.copies:
            raise ValueError("Source copy is absent from the curated database")
        row = self.copies[copy_id]
        sequence = row["sequence"]
        source_end = len(sequence) if source_end is None else source_end
        if not 0 <= source_start < source_end <= len(sequence):
            raise ValueError("Source interval must lie within the observed LTR")
        if (
            not math.isfinite(distance)
            or distance < 0
            or target_length <= 0
            or samples <= 0
        ):
            raise ValueError(
                "Distance must be finite and nonnegative; lengths/counts must be positive"
            )
        inputs = {
            "source": torch.tensor(
                [observed.ObservedTokenizer.encode(sequence)], device=self.device
            ),
            "source_region": torch.zeros(
                (1, len(sequence)), dtype=torch.bool, device=self.device
            ),
            "distance": torch.tensor(
                [distance], dtype=torch.float32, device=self.device
            ),
            "target_lengths": torch.tensor(
                [target_length], dtype=torch.long, device=self.device
            ),
        }
        inputs["source_region"][:, source_start:source_end] = True
        if self.store is not None:
            inputs["features"] = (
                torch.from_numpy(self.store.get(row)).unsqueeze(0).to(self.device)
            )
        generator = torch.Generator(device=self.device).manual_seed(seed)
        sequences = []
        for _ in range(samples):
            tokens = (
                self.model.generate(**inputs, generator=generator)[0].cpu().tolist()
            )
            value = observed.ObservedTokenizer.decode(tokens)
            if len(value) != target_length:
                raise AssertionError(
                    "Generated length differs from the supplied observation"
                )
            sequences.append(value)
        return {
            "model": self.name,
            "training_seed": self.training_result["settings"]["seed"],
            "checkpoint_sha256": self.training_result["checkpoint_sha256"],
            "source_id": copy_id,
            "source_sequence_sha256": row["sequence_sha256"],
            "source_interval": [source_start, source_end],
            "distance": distance,
            "provided_target_length": target_length,
            "sampling_seed": seed,
            "complete_biological_length_predicted": False,
            "generated_sequences": sequences,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--source-start", type=int, default=0)
    parser.add_argument("--source-end", type=int)
    parser.add_argument("--distance", type=float, required=True)
    parser.add_argument("--target-length", type=int, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Explicit device; there is no silent CPU fallback",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = Config(args.config)
    torch.set_num_threads(config.values["train"]["cpu_threads"])
    predictor = ObservedRegionPredictor(config, args.checkpoint, args.device)
    result = predictor.generate(
        args.source_id,
        args.source_start,
        args.source_end,
        args.distance,
        args.target_length,
        args.samples,
        args.seed,
    )
    save_json(args.output, result)
    print(
        json.dumps(
            {
                "output": args.output,
                "model": result["model"],
                "samples": len(result["generated_sequences"]),
                "provided_target_length": args.target_length,
            }
        )
    )

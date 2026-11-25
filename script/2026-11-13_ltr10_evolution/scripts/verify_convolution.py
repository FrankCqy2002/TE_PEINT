"""Validate the frozen CNN conversion against TensorFlow before caching features."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO, ROOT, sha256, write_json
from model.borzoi_convolution import FrozenBorzoiConvolution
from model.conditional import BOS, ConditionalSequenceModel


class ConvolutionVerifier:
    """Check numerical agreement, real coordinates, freezing and decoder interface."""

    def run(self, output):
        config = yaml.safe_load((ROOT / "config/revision_convolution.yaml").read_text())
        checkpoint = ROOT / config["borzoi"]["checkpoint"]
        expected_hash = config["borzoi"]["checkpoint_sha256"]
        if sha256(checkpoint) != expected_hash:
            raise ValueError("Checkpoint differs from pinned model")
        reference_path = output / "tensorflow_reference.npz"
        reference_receipt = json.loads(
            (output / "tensorflow_reference.json").read_text()
        )
        if (
            reference_receipt["checkpoint_sha256"] != expected_hash
            or sha256(reference_path) != reference_receipt["reference_sha256"]
        ):
            raise ValueError("TensorFlow reference provenance mismatch")
        torch.set_num_threads(4)
        model = FrozenBorzoiConvolution(checkpoint)
        model.train()
        if any(module.training for module in model.modules()):
            raise AssertionError("Frozen model entered training mode")
        if any(param.requires_grad for param in model.parameters()):
            raise AssertionError("Frozen weights allow gradients")
        before = {name: value.clone() for name, value in model.named_buffers()}
        errors, real_mapping_shapes, integration = {}, {}, None
        with np.load(reference_path, allow_pickle=False) as data:
            for key in data.files:
                if not key.startswith("input__"):
                    continue
                case = key.split("__", 1)[1]
                actual = model(torch.from_numpy(data[key]))
                for tap in model.taps:
                    expected = data[f"{tap}__{case}"]
                    np.testing.assert_allclose(
                        actual[tap].numpy(), expected, atol=5e-5, rtol=5e-5
                    )
                    errors[f"{tap}__{case}"] = float(
                        np.max(np.abs(actual[tap].numpy() - expected))
                    )
                if case not in reference_receipt["real_cases"]:
                    continue
                ctx = reference_receipt["real_cases"][case]
                start, length = ctx["source_offset"], ctx["source_length"]
                mapped = model.source_map(actual, start, length, data[key].shape[1])
                # Independently crop the TensorFlow cells at each native stride.
                expected = np.concatenate(
                    [
                        data[f"{tap}__{case}"][
                            :, np.arange(start, start + length) // spec["stride"]
                        ]
                        for tap, spec in model.taps.items()
                    ],
                    axis=-1,
                )
                np.testing.assert_allclose(
                    mapped.numpy(), expected, atol=5e-5, rtol=5e-5
                )
                real_mapping_shapes[case] = list(mapped.shape)
                integration = (
                    torch.from_numpy(data[key][:, start : start + length]).argmax(-1),
                    mapped,
                )
        for name, value in model.named_buffers():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        if len(real_mapping_shapes) < 4:
            raise ValueError("Require four real native contexts")
        decoder_config = yaml.safe_load((ROOT / "config/benchmark.yaml").read_text())[
            "model"
        ]
        decoder_config["feature_channels"] = model.feature_channels
        decoder = ConditionalSequenceModel(decoder_config, True).eval()
        source, mapped = integration
        target_prefix = torch.cat([torch.full((1, 1), BOS), source[:, :16]], dim=1)
        with torch.no_grad():
            logits = decoder(source, target_prefix, torch.tensor([0.1]), mapped)
        if not torch.isfinite(logits).all() or logits.shape != (1, 17, 5):
            raise AssertionError("Decoder interface failed")
        receipt = {
            "status": "encoder_verified_no_training_run",
            "checkpoint_sha256": expected_hash,
            "tensorflow_reference_sha256": sha256(reference_path),
            "torch_version": torch.__version__,
            "atol": 5e-5,
            "rtol": 5e-5,
            "max_abs_errors": errors,
            "real_source_mapping_shapes": real_mapping_shapes,
            "taps": model.taps,
            "feature_channels": model.feature_channels,
            "frozen_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": decoder.parameter_counts()["trainable"],
            "normalization_stayed_frozen": True,
            "decoder_forward_finite": True,
            "source_sha256": {
                str(path.relative_to(REPO)): sha256(path)
                for path in [
                    Path(__file__),
                    ROOT / "model/borzoi_convolution.py",
                    ROOT / "config/revision_convolution.yaml",
                ]
            },
        }
        write_json(output / "verification.json", receipt)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(ConvolutionVerifier().run(args.output), indent=2))

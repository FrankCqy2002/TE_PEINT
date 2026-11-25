"""Create independent TensorFlow references for the complete frozen CNN tower.

Run in the separate TensorFlow environment. Contexts must be real, TE-oriented
native DNA; random fixtures test odd/even lengths and both orientations only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf


class TensorFlowConvolutionReference:
    """Reconstruct inference from the actual saved checkpoint's ordered graph."""

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.operations = []
        with h5py.File(checkpoint) as handle:
            layers = json.loads(handle.attrs["model_config"])["config"]["layers"]
            started = False
            for layer in layers:
                config, kind = layer["config"], layer["class_name"]
                name = config["name"]
                started |= name == "conv1d"
                if not started:
                    continue
                if kind not in {
                    "Conv1D",
                    "SyncBatchNormalization",
                    "TFOpLambda",
                    "MaxPooling1D",
                }:
                    raise ValueError(
                        f"Unexpected operation before last convolution: {kind}"
                    )
                weights = {}
                if kind in {"Conv1D", "SyncBatchNormalization"}:
                    weights = {
                        key: np.asarray(value)
                        for key, value in handle["model_weights"][name][name].items()
                    }
                if kind == "TFOpLambda":
                    if config["function"] != "nn.gelu":
                        raise ValueError("Unexpected activation")
                    config = dict(
                        config, approximate=layer["inbound_nodes"][0][3]["approximate"]
                    )
                self.operations.append((kind, config, weights))
                if name == "conv1d_6":
                    break
        if self.operations[-1][1]["name"] != "conv1d_6":
            raise ValueError("Incomplete convolutional tower")

    def __call__(self, x):
        results = {}
        for kind, config, weights in self.operations:
            if kind == "Conv1D":
                x = (
                    tf.nn.conv1d(
                        x,
                        weights["kernel:0"],
                        stride=config["strides"][0],
                        padding=config["padding"].upper(),
                    )
                    + weights["bias:0"]
                )
            elif kind == "SyncBatchNormalization":
                x = tf.nn.batch_normalization(
                    x,
                    weights["moving_mean:0"],
                    weights["moving_variance:0"],
                    weights["beta:0"],
                    weights["gamma:0"],
                    variance_epsilon=config["epsilon"],
                )
            elif kind == "TFOpLambda":
                x = tf.nn.gelu(x, approximate=config["approximate"])
            elif kind == "MaxPooling1D":
                x = tf.nn.max_pool1d(
                    x,
                    config["pool_size"][0],
                    config["strides"][0],
                    padding=config["padding"].upper(),
                )
            if config["name"] in {"conv1d_3", "conv1d_5", "conv1d_6"}:
                results[config["name"]] = x.numpy()
        return results

    def export(self, output, contexts):
        output.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(20261113)
        cases = {}
        for length in [1024, 1089]:
            x = np.eye(4, dtype=np.float32)[rng.integers(0, 4, size=(2, length))]
            x[1] = x[0, ::-1, ::-1]
            cases[f"random_{length}"] = x
        real_cases = {}
        for i, (cid, record) in enumerate(
            sorted(json.loads(contexts.read_text()).items())
        ):
            sequence = record["sequence"].upper()
            if set(sequence) - set("ACGT"):
                raise ValueError("Unknown bases in reference context")
            key = f"real_{i}"
            cases[key] = np.eye(4, dtype=np.float32)[
                ["ACGT".index(b) for b in sequence]
            ][None]
            real_cases[key] = {k: v for k, v in record.items() if k != "sequence"}
            real_cases[key]["copy_id"] = cid
        arrays = {}
        for key, value in cases.items():
            arrays[f"input__{key}"] = value
            arrays.update(
                {f"{name}__{key}": result for name, result in self(value).items()}
            )
        np.savez_compressed(output / "tensorflow_reference.npz", **arrays)
        receipt = {
            "tensorflow": tf.__version__,
            "real_cases": real_cases,
            "checkpoint_sha256": hashlib.sha256(
                self.checkpoint.read_bytes()
            ).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "context_sha256": hashlib.sha256(contexts.read_bytes()).hexdigest(),
            "reference_sha256": hashlib.sha256(
                (output / "tensorflow_reference.npz").read_bytes()
            ).hexdigest(),
        }
        (output / "tensorflow_reference.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    TensorFlowConvolutionReference(args.checkpoint).export(args.output, args.contexts)

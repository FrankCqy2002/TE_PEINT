"""Separate TensorFlow environment: export real H5 prefix + independent reference cases.

Example: python extract_prefix_tf.py --checkpoint model0_best.h5 --output model/
Only HDF5 numeric arrays are read; no checkpoint-supplied executable objects.
"""

import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import tensorflow as tf


class ReferencePrefixExporter:
    """Extract the uniquely shaped first convolution and verify native TF operations."""

    def run(self, checkpoint: Path, output: Path, contexts: Path | None = None):
        digest = hashlib.sha256()
        with checkpoint.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        with h5py.File(checkpoint, "r") as h:
            matches = []
            h.visititems(
                lambda name, obj: (
                    matches.append(name)
                    if isinstance(obj, h5py.Dataset) and obj.shape == (15, 4, 512)
                    else None
                )
            )
            if len(matches) != 1:
                raise ValueError(
                    f"Expected exactly one early DNA kernel, found {matches}"
                )
            kernel_path = matches[0]
            parent = h[kernel_path].parent
            biases = [
                name
                for name, obj in parent.items()
                if isinstance(obj, h5py.Dataset) and obj.shape == (512,)
            ]
            if len(biases) != 1:
                raise ValueError("Cannot uniquely identify conv_dna bias")
            kernel = np.asarray(h[kernel_path], dtype=np.float32)
            bias = np.asarray(parent[biases[0]], dtype=np.float32)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / "borzoi_prefix.npz", kernel=kernel, bias=bias)
        rng = np.random.default_rng(20261113)
        tests = {}
        for length in [63, 64, 129, 640]:
            x = np.eye(4, dtype=np.float32)[rng.integers(0, 4, size=(2, length))]
            x[1] = x[0, ::-1, ::-1]  # independent reverse-complement mapping case
            y = tf.nn.conv1d(x, kernel, stride=1, padding="SAME") + bias
            y = tf.nn.max_pool1d(y, ksize=2, strides=2, padding="SAME").numpy()
            tests[f"input_{length}"] = x
            tests[f"output_{length}"] = y
        real_ids = []
        if contexts is not None:
            records = json.loads(contexts.read_text())
            for strand in ["+", "-"]:
                ids = sorted(
                    cid for cid, r in records.items() if r["strand"] == strand
                )[:2]
                for cid in ids:
                    seq = records[cid]["sequence"].upper()
                    x = np.eye(4, dtype=np.float32)[["ACGT".index(b) for b in seq]][
                        None
                    ]
                    y = tf.nn.max_pool1d(
                        tf.nn.conv1d(x, kernel, stride=1, padding="SAME") + bias,
                        ksize=2,
                        strides=2,
                        padding="SAME",
                    ).numpy()
                    key = f"real_{len(real_ids)}"
                    tests[f"input_{key}"] = x
                    tests[f"output_{key}"] = y
                    real_ids.append(cid)
        np.savez_compressed(output / "borzoi_tf_reference.npz", **tests)
        receipt = dict(
            checkpoint=str(checkpoint.resolve()),
            checkpoint_sha256=digest.hexdigest(),
            kernel_dataset=kernel_path,
            reference_engine="TensorFlow " + tf.__version__,
            module="trunk[0].conv_dna Conv1D(linear)->MaxPool1D",
            channels=512,
            kernel=15,
            stride=2,
            receptive_field=16,
            center_phase=0.5,
            padding="conv SAME(7,7), pool SAME",
            activation="linear",
            normalization="none",
            dropout=0,
            torch_conversion_verified=False,
            real_context_copy_ids=real_ids,
            borzoi_commit="f10f8c799639dd2cfc0c1eb09499bfc47ab9cf8a",
            baskerville_commit="b06950be1be704ab09ab23ffb6f5102d9e2a63a0",
        )
        (output / "borzoi_extraction.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--contexts", type=Path)
    a = p.parse_args()
    ReferencePrefixExporter().run(a.checkpoint, a.output, a.contexts)

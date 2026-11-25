"""Numerically validate frozen prefix conversion and hash source-only feature caches."""

import json
import numpy as np
import torch
from model.borzoi import FrozenBorzoiPrefix
from common import sha256, seqhash, write_json
from grouping import load_copies


class FeatureCache:
    def __init__(self, config):
        self.config = config

    def verify(self):
        weights = self.config.path_for("borzoi_prefix")
        directory = weights.parent
        if not weights.exists():
            raise RuntimeError(f"Missing real Borzoi prefix: {weights}")
        prefix = FrozenBorzoiPrefix(weights)
        receipt = json.loads((directory / "borzoi_extraction.json").read_text())
        errors = {}
        with np.load(directory / "borzoi_tf_reference.npz", allow_pickle=False) as data:
            for key in data.files:
                if key.startswith("input_"):
                    expected = data[key.replace("input_", "output_")]
                    actual = prefix(torch.from_numpy(data[key])).numpy()
                    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
                    errors[key] = float(np.abs(actual - expected).max())
        receipt.update(
            torch_conversion_verified=True,
            prefix_sha256=sha256(weights),
            reference_sha256=sha256(directory / "borzoi_tf_reference.npz"),
            max_abs_errors=errors,
        )
        write_json(self.config.path_for("borzoi_verification"), receipt)
        return receipt

    def run(self):
        receipt = self.verify()
        contexts_path = self.config.path_for("context_sequences")
        if not contexts_path.exists():
            raise RuntimeError(f"Missing native source contexts: {contexts_path}")
        contexts = json.loads(contexts_path.read_text())
        copies = load_copies(self.config.output)
        prefix = FrozenBorzoiPrefix(self.config.path_for("borzoi_prefix"))
        output = self.config.path_for("features")
        output.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for row in copies:
            ctx = contexts[row["copy_id"]]
            sequence = ctx["sequence"].upper()
            start = int(ctx["source_offset"])
            if sequence[start : start + row["length"]] != row["sequence"]:
                raise ValueError("Context strand/coordinate or sequence hash mismatch")
            if set(sequence) - set("ACGT"):
                raise ValueError("Unknown native context is not silently zero padded")
            if ctx["assembly"] != row["assembly"] or ctx["strand"] != row["strand"]:
                raise ValueError("Context assembly/strand mismatch")
            onehot = np.eye(4, dtype=np.float32)[["ACGT".index(c) for c in sequence]]
            values = prefix.source_map(
                prefix(torch.from_numpy(onehot)[None]), start, row["length"]
            )[0].numpy()
            key = dict(
                copy_id=row["copy_id"],
                sequence_sha256=row["sequence_sha256"],
                assembly=row["assembly"],
                chromosome=row["chromosome"],
                start=row["start"],
                end=row["end"],
                strand=row["strand"],
                context_sha256=seqhash(sequence),
                context_offset=start,
                prefix_sha256=receipt["prefix_sha256"],
                checkpoint_sha256=receipt["checkpoint_sha256"],
                preprocessing="oriented_observed_context_pool_cell_assignment_v1",
            )
            identifier = seqhash(json.dumps(key, sort_keys=True))
            file = output / (identifier + ".npz")
            np.savez_compressed(file, features=values)
            manifest[row["copy_id"]] = dict(**key, file=str(file), sha256=sha256(file))
        write_json(output / "manifest.json", manifest)
        return dict(cached_sources=len(manifest), verified_real_checkpoint=True)

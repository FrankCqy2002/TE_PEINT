"""Verified full-convolution Borzoi features, stored at their native resolution."""

import json
import time

import numpy as np
import torch
from common import ROOT, read_table, seqhash, sha256, write_json
from grouping import load_copies
from model.borzoi_convolution import FrozenBorzoiConvolution


class ConvolutionFeatureCache:
    """Cache only source features; compact storage avoids repeated pooled cells."""

    def __init__(self, config):
        self.config = config

    def verify(self):
        receipt = json.loads(
            (ROOT / self.config.values["borzoi"]["verification"]).read_text()
        )
        weights = self.config.path_for("borzoi_prefix")
        if receipt["checkpoint_sha256"] != sha256(weights):
            raise ValueError("Checkpoint differs from TensorFlow-verified weights")
        source = ROOT / "model/borzoi_convolution.py"
        key = "test/2026-11-13_ltr10_evolution/model/borzoi_convolution.py"
        if sha256(source) != receipt["source_sha256"][key]:
            raise ValueError(
                "Convolution implementation changed since numerical verification"
            )
        if (
            not receipt["normalization_stayed_frozen"]
            or not receipt["decoder_forward_finite"]
        ):
            raise ValueError("Convolution verification incomplete")
        receipt.update(
            torch_conversion_verified=True,
            prefix_sha256=receipt["checkpoint_sha256"],
            storage="native_resolution_taps_float32_v3",
        )
        write_json(self.config.path_for("borzoi_verification"), receipt)
        return receipt

    def run(self):
        receipt = self.verify()
        torch.set_num_threads(self.config.values["train"]["cpu_threads"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder = FrozenBorzoiConvolution(self.config.path_for("borzoi_prefix")).to(
            device
        )
        copies = {r["copy_id"]: r for r in load_copies(self.config.output)}
        needed = {
            r["source_id"]
            for f in ["train", "validation", "test"]
            for r in read_table(self.config.output / f"{f}_pairs.tsv")
        }
        contexts = json.loads(self.config.path_for("context_sequences").read_text())
        output = self.config.path_for("features")
        output.mkdir(parents=True, exist_ok=True)
        manifest_path = output / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        )
        started = time.time()
        for i, cid in enumerate(sorted(needed), 1):
            row, ctx = copies[cid], contexts[cid]
            sequence, start = ctx["sequence"], ctx["source_offset"]
            if sequence[start : start + row["length"]] != row["sequence"] or set(
                sequence
            ) - set("ACGT"):
                raise ValueError("Native feature input mismatch or ambiguity")
            key = {
                "copy_id": cid,
                "sequence_sha256": row["sequence_sha256"],
                "assembly": row["assembly"],
                "chromosome": row["chromosome"],
                "start": row["start"],
                "end": row["end"],
                "strand": row["strand"],
                "context_sha256": seqhash(sequence),
                "context_offset": start,
                "prefix_sha256": receipt["prefix_sha256"],
                "checkpoint_sha256": receipt["checkpoint_sha256"],
                "preprocessing": "native_resolution_taps_float32_v3",
                "length": row["length"],
            }
            identifier = seqhash(json.dumps(key, sort_keys=True))
            path = output / (identifier + ".npz")
            if (
                cid in manifest
                and manifest[cid]["file"] == str(path)
                and path.exists()
                and sha256(path) == manifest[cid]["sha256"]
            ):
                continue
            onehot = np.eye(4, dtype=np.float32)[["ACGT".index(c) for c in sequence]]
            with torch.no_grad():
                features = encoder(torch.from_numpy(onehot)[None].to(device))
                # The mapping call enforces receptive-field/native-flank geometry.
                expected = (
                    encoder.source_map(features, start, row["length"], len(sequence))[0]
                    .cpu()
                    .numpy()
                )
            arrays = {}
            reconstructed = []
            for name, geometry in encoder.taps.items():
                indices = np.arange(start, start + row["length"]) // geometry["stride"]
                first, last = int(indices.min()), int(indices.max()) + 1
                arrays[name] = features[name][0, first:last].cpu().numpy()
                arrays[name + "_indices"] = (indices - first).astype(np.int32)
                reconstructed.append(arrays[name][arrays[name + "_indices"]])
            np.testing.assert_array_equal(
                np.concatenate(reconstructed, axis=1), expected
            )
            np.savez_compressed(path, **arrays)
            manifest[cid] = dict(
                **key,
                file=str(path),
                sha256=sha256(path),
                storage="compact_convolution_taps",
            )
            if i % 100 == 0 or i == len(needed):
                write_json(manifest_path, manifest)
                print(
                    f"CNN features {i}/{len(needed)}; {(time.time() - started):.1f}s; {device}",
                    flush=True,
                )
        write_json(manifest_path, manifest)
        result = {
            "cached_sources": len(needed),
            "verified_real_checkpoint": True,
            "device": str(device),
            "frozen_parameters": receipt["frozen_parameters"],
            "feature_channels": receipt["feature_channels"],
            "source_mapping_verified": True,
            "elapsed_seconds": time.time() - started,
            "manifest_sha256": sha256(manifest_path),
        }
        write_json(output / "receipt.json", result)
        return result

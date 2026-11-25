"""Verify and cache frozen LTR-only features; this performs no model training."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch
from common import EXPERIMENT, REPO, Config, import_file, save_json, sha256, text_hash

borzoi = import_file("ltr_fragment_borzoi", EXPERIMENT / "model/borzoi.py")
Encoder = borzoi.LTRConvolutionFeatures


class FeatureWorkflow:
    """Hash all inputs and reuse a cache only for the identical preprocessing."""

    def __init__(self, config):
        self.config = config
        self.output = config.output / "features"
        self.output.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(config.values["processing"]["threads"])

    def provenance(self):
        old = json.loads(self.config.path_for("convolution_verification").read_text())
        checkpoint_hash = sha256(self.config.path_for("checkpoint"))
        if old["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(
                "Pretrained checkpoint differs from independently verified checkpoint"
            )
        if old["source_sha256"][str(borzoi.LEGACY_PATH.relative_to(REPO))] != sha256(
            borzoi.LEGACY_PATH
        ):
            raise ValueError("Previously verified convolution code changed")
        return {
            "checkpoint_sha256": checkpoint_hash,
            "encoder_sha256": sha256(EXPERIMENT / "model/borzoi.py"),
            "tower_sha256": sha256(borzoi.LEGACY_PATH),
            "padding_bases": Encoder.padding_bases(),
            "padding": "zero_four_channel_vector",
            "unknown": "uniform_four_channel_vector",
            "native_genomic_context": False,
        }

    def verify(self):
        provenance = self.provenance()
        rows = sorted(self.config.copies(), key=lambda r: (r["length"], r["copy_id"]))
        selected = [
            rows[0],
            rows[-1],
            next(r for r in rows if "N" in r["sequence"]),
            next(r for r in rows if r["strand"] == "-" and r["length"] % 2),
        ]
        cases = {}
        descriptions = {}
        for i, row in enumerate(selected):
            name = f"real_{i}"
            cases[name], pad = Encoder.input_array(row["sequence"])
            descriptions[name] = {
                "copy_id": row["copy_id"],
                "sequence_sha256": row["sequence_sha256"],
                "length": row["length"],
                "padding": pad,
                "sequence": row["sequence"],
            }
        input_path = self.output / "verification_inputs.npz"
        reference_path = self.output / "tensorflow_reference.npz"
        np.savez_compressed(input_path, **cases)
        command = [
            str(REPO / "test/2026-11-13_ltr10_evolution/.venv-borzoi/bin/python"),
            str(EXPERIMENT / "scripts/tf_reference.py"),
            "--checkpoint",
            str(self.config.path_for("checkpoint")),
            "--inputs",
            str(input_path),
            "--output",
            str(reference_path),
        ]
        with (self.output / "tensorflow_verification.log").open("w") as log:
            subprocess.run(
                command,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": "",
                    "TF_NUM_INTRAOP_THREADS": "4",
                    "TF_NUM_INTEROP_THREADS": "2",
                    "TF_CPP_MIN_LOG_LEVEL": "2",
                },
            )
        encoder = Encoder(self.config.path_for("checkpoint"))
        encoder.train()
        if any(p.requires_grad for p in encoder.parameters()) or any(
            m.training for m in encoder.modules()
        ):
            raise AssertionError("Pretrained encoder is not frozen")
        before = {k: v.clone() for k, v in encoder.named_buffers()}
        errors = {}
        with np.load(reference_path, allow_pickle=False) as reference:
            for case, value in cases.items():
                actual = encoder.tower(torch.from_numpy(value))
                for tap in encoder.tower.taps:
                    expected = reference[case + "__" + tap]
                    np.testing.assert_allclose(
                        actual[tap].numpy(), expected, atol=5e-5, rtol=5e-5
                    )
                    errors[case + "__" + tap] = float(
                        np.max(np.abs(actual[tap].numpy() - expected))
                    )
                seq = descriptions[case]["sequence"]
                mapped = encoder(seq)[0].numpy()
                expanded = Encoder.expand(encoder.compact(seq))
                np.testing.assert_array_equal(mapped, expanded)
                # Extra all-zero padding preserves phase and must not alter the
                # source's feature values when receptive fields are contained.
                np.testing.assert_allclose(
                    mapped, encoder(seq, 64)[0].numpy(), atol=5e-5, rtol=5e-5
                )
        for name, value in encoder.named_buffers():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        for row in descriptions.values():
            row.pop("sequence")
        result = {
            "status": "passed",
            "provenance": provenance,
            "cases": descriptions,
            "errors": errors,
            "frozen_parameters": sum(p.numel() for p in encoder.parameters()),
            "tensorflow_command": command,
            "reference_sha256": sha256(reference_path),
            "input_sha256": sha256(input_path),
            "padding_invariance_verified": True,
            "no_training": True,
        }
        save_json(self.output / "verification.json", result)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in ["cases", "errors"]}
            ),
            flush=True,
        )
        return result

    def cache(self):
        provenance = self.provenance()
        verified = json.loads((self.output / "verification.json").read_text())
        if verified["status"] != "passed" or verified["provenance"] != provenance:
            raise ValueError("Verify the current LTR-only encoder before caching")
        encoder = Encoder(self.config.path_for("checkpoint"))
        manifest_path = self.output / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        )
        started = time.monotonic()
        unique = {}
        rows = self.config.copies()
        for i, row in enumerate(rows, 1):
            key = text_hash(
                json.dumps(
                    dict(provenance, sequence_sha256=row["sequence_sha256"]),
                    sort_keys=True,
                )
            )
            path = self.output / (key + ".npz")
            if key not in unique:
                old = manifest.get(row["copy_id"])
                if (
                    old
                    and old["key"] == key
                    and path.exists()
                    and sha256(path) == old["sha256"]
                ):
                    unique[key] = old["sha256"]
                else:
                    np.savez_compressed(path, **encoder.compact(row["sequence"]))
                    unique[key] = sha256(path)
            manifest[row["copy_id"]] = {
                "key": key,
                "file": str(path),
                "sha256": unique[key],
                "sequence_sha256": row["sequence_sha256"],
                "length": row["length"],
            }
            if i % 500 == 0 or i == len(rows):
                save_json(manifest_path, manifest)
                print(
                    f"Cached {i}/{len(rows)} records in {time.monotonic() - started:.1f}s",
                    flush=True,
                )
        save_json(
            self.output / "receipt.json",
            {
                "status": "passed",
                "copies": len(rows),
                "unique_files": len(unique),
                "elapsed_seconds": time.monotonic() - started,
                "device": "cpu",
                "provenance": provenance,
                "manifest_sha256": sha256(manifest_path),
                "no_training": True,
            },
        )

    def validate(self):
        """Re-read every referenced cache file and bind the receipt to this cohort."""
        manifest_path = self.output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        receipt = json.loads((self.output / "receipt.json").read_text())
        verification = json.loads((self.output / "verification.json").read_text())
        provenance = self.provenance()
        if (
            receipt["provenance"] != provenance
            or verification["provenance"] != provenance
        ):
            raise ValueError("Cache or verification belongs to different encoder code")
        if receipt["manifest_sha256"] != sha256(manifest_path):
            raise ValueError("Cache manifest changed after extraction")
        copies = {r["copy_id"]: r for r in self.config.copies()}
        if set(copies) != set(manifest):
            raise ValueError("Cache and current cohort contain different records")
        checked = set()
        for name, row in copies.items():
            item = manifest[name]
            expected = text_hash(
                json.dumps(
                    dict(provenance, sequence_sha256=row["sequence_sha256"]),
                    sort_keys=True,
                )
            )
            if (
                item["key"] != expected
                or item["length"] != row["length"]
                or item["sequence_sha256"] != row["sequence_sha256"]
            ):
                raise ValueError("Cache entry does not match the observed sequence")
            if item["file"] not in checked:
                if sha256(item["file"]) != item["sha256"]:
                    raise ValueError("Feature payload checksum failed")
                checked.add(item["file"])
        result = {
            "status": "passed",
            "copies": len(copies),
            "verified_payloads": len(checked),
            "manifest_sha256": sha256(manifest_path),
            "provenance": provenance,
            "input_sha256": sha256(self.config.path_for("input") / "copies.jsonl"),
            "cache_receipt_sha256": sha256(self.output / "receipt.json"),
            "numerical_verification_sha256": sha256(self.output / "verification.json"),
        }
        save_json(self.output / "validation.json", result)
        print(json.dumps(result), flush=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("stage", choices=["verify", "cache", "validate"])
    args = parser.parse_args()
    workflow = FeatureWorkflow(Config(args.config))
    getattr(workflow, args.stage)()

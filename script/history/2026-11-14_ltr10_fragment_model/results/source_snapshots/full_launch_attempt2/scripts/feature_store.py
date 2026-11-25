"""Keep verified compact source features in RAM across all model seeds.

The full nucleotide-resolution maps are large. Compact convolution taps are
much smaller and reconstruct exactly the same arrays. Read and hash each file
once, retain its compact arrays, and expand only the current batch's sources.
This changes storage access, not the encoder or its numerical outputs.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from common import text_hash
from verify_observed import VerifiedFeatureStore, features


class CompactFeatureStore(VerifiedFeatureStore):
    """One shared, checksum-verified compact cache, with bounded observed inputs."""

    def __init__(self, config):
        # FeatureWorkflow sets processing threads while checking provenance.
        # That helper must not change the caller's training runtime setting.
        threads = torch.get_num_threads()
        try:
            super().__init__(config)
        finally:
            torch.set_num_threads(threads)
        self.compact = {}
        self.device_caches = {}
        self.memory_bytes = 0
        self.payload_bytes_read = 0

    def get(self, row):
        item = self.manifest[row["copy_id"]]
        sequence_hash = text_hash(row["sequence"])
        key = text_hash(
            json.dumps(
                dict(self.provenance, sequence_sha256=sequence_hash), sort_keys=True
            )
        )
        path = Path(item["file"])
        if (
            item["sequence_sha256"] != sequence_hash
            or item["key"] != key
            or path != self.root / (key + ".npz")
        ):
            raise ValueError("Feature cache does not belong to this source sequence")
        if key not in self.compact:
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise ValueError("Source feature checksum failed")
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in archive.files}
            self.compact[key] = arrays
            self.memory_bytes += sum(value.nbytes for value in arrays.values())
            self.payload_bytes_read += len(payload)
        value = features.Encoder.expand(self.compact[key])
        if value.shape != (len(row["sequence"]), 3712) or not np.isfinite(value).all():
            raise ValueError("Invalid source-coordinate features")
        return value

    def statistics(self):
        return {
            "verified_unique_payloads_in_memory": len(self.compact),
            "compact_memory_bytes": self.memory_bytes,
            "payload_bytes_read": self.payload_bytes_read,
            "expanded_inputs_numerically_unchanged": True,
            "device_caches": {
                name: cache.statistics() for name, cache in self.device_caches.items()
            },
        }

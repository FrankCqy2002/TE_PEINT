"""Expand verified cached feature cells on the GPU without numerical arithmetic.

The frozen encoder has already assigned each nucleotide an index into each tap.
Index selection, concatenation and zero padding copy the identical float32
values used by the host implementation. The trainable model is unchanged.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
from batch_staging import HostBatchBuilder
from common import text_hash
from feature_store import features


class DeviceFeatureCache:
    """Bound compact GPU storage and validate each source before first upload."""

    def __init__(self, store, device):
        self.store, self.device = store, torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Device feature staging requires an explicit CUDA device")
        free, total = torch.cuda.mem_get_info(self.device)
        # A storage limit, not a model setting. Leave at least half currently
        # free memory for the model and other users of the shared device.
        self.limit_bytes = min(total // 4, free // 2)
        self.entries = OrderedDict()
        self.bytes = 0
        self.uploaded_bytes = 0

    def get(self, row):
        item = self.store.manifest[row["copy_id"]]
        if text_hash(row["sequence"]) != item["sequence_sha256"]:
            raise ValueError("Source DNA changed after feature extraction")
        key = item["key"]
        if key not in self.entries:
            # The existing loader checks provenance, payload SHA, indices,
            # native-coordinate shape and all expanded values for finiteness.
            self.store.get(row)
            compact = self.store.compact[key]
            size = sum(
                compact[name].nbytes + compact[name + "_indices"].size * 8
                for name in features.borzoi.Tower.taps
            )
            while self.entries and self.bytes + size > self.limit_bytes:
                _, (_, old_size) = self.entries.popitem(last=False)
                self.bytes -= old_size
            if size > self.limit_bytes:
                raise MemoryError("One compact source exceeds the device cache limit")
            arrays = {
                name: (
                    torch.from_numpy(compact[name]).to(self.device),
                    torch.as_tensor(
                        compact[name + "_indices"], dtype=torch.long, device=self.device
                    ),
                )
                for name in features.borzoi.Tower.taps
            }
            self.entries[key] = arrays, size
            self.bytes += size
            self.uploaded_bytes += size
        self.entries.move_to_end(key)
        return self.entries[key][0]

    def statistics(self):
        return {
            "compact_device_entries": len(self.entries),
            "compact_device_bytes": self.bytes,
            "compact_device_limit_bytes": self.limit_bytes,
            "compact_device_uploaded_bytes": self.uploaded_bytes,
        }


class DeviceBatchBuilder:
    """Move small sequence tensors and expand the exact cached feature map on GPU."""

    @staticmethod
    def build(examples, source_rows, store, device, cache):
        if cache.store is not store or cache.device != torch.device(device):
            raise ValueError("Device cache belongs to another source store or device")
        if len(examples) != len(source_rows):
            raise ValueError("One curated source record is required per example")
        inputs, labels = HostBatchBuilder.build(examples)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        shape = (*inputs["source"].shape, 3712)
        mapped = torch.zeros(shape, dtype=torch.float32, device=device)
        for i, (example, row) in enumerate(zip(examples, source_rows)):
            if example.source != row["sequence"]:
                raise ValueError("Feature source differs from the observed input")
            arrays = cache.get(row)
            values = torch.cat(
                [cells.index_select(0, indices) for cells, indices in arrays.values()],
                dim=-1,
            )
            if values.shape != (len(example.source), shape[-1]):
                raise ValueError("Expanded features do not match source coordinates")
            mapped[i, : len(example.source)] = values
        inputs["features"] = mapped
        return inputs, labels.to(device)

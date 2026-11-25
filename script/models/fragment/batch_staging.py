"""Assemble identical observed-region inputs without threaded CPU tensor kernels.

This implementation is for host-resident, already verified source CNN arrays.
It retains coordinate, shape and finiteness checks. It changes memory assembly
only; model operations, precision, sampling and loss remain unchanged.
"""

from __future__ import annotations

import numpy as np
import torch
from common import EXPERIMENT, import_file

observed = import_file("staging_observed_model", EXPERIMENT / "model/observed.py")


class HostBatchBuilder:
    """Prepare padded host arrays and expose their storage as PyTorch tensors."""

    @staticmethod
    def build(examples, features=None):
        if not examples:
            raise ValueError("Cannot construct an empty observation batch")
        n = len(examples)
        sx = max(len(r.source) for r in examples)
        sy = max(len(r.target) for r in examples)
        source = np.full((n, sx), observed.PAD, dtype=np.int64)
        target = np.full((n, sy), observed.PAD, dtype=np.int64)
        prefix = np.full((n, sy), observed.PAD, dtype=np.int64)
        region = np.zeros((n, sx), dtype=np.bool_)
        for i, row in enumerate(examples):
            x = observed.ObservedTokenizer.encode(row.source)
            y = observed.ObservedTokenizer.encode(row.target)
            source[i, : len(x)] = x
            target[i, : len(y)] = y
            prefix[i, : len(y)] = [observed.START] + y[:-1]
            region[i, row.source_start : row.source_end] = True
        inputs = {
            "source": torch.from_numpy(source),
            "decoder_input": torch.from_numpy(prefix),
            "source_region": torch.from_numpy(region),
            "distance": torch.from_numpy(
                np.asarray([r.distance for r in examples], dtype=np.float32)
            ),
            "target_lengths": torch.from_numpy(
                np.asarray([len(r.target) for r in examples], dtype=np.int64)
            ),
        }
        if features is not None:
            if len(features) != n:
                raise ValueError("One source feature array is required per example")
            channels = features[0].shape[-1]
            cached = np.zeros((n, sx, channels), dtype=np.float32)
            for i, (row, value) in enumerate(zip(examples, features)):
                if isinstance(value, torch.Tensor):
                    if value.device.type != "cpu":
                        raise ValueError("Host assembly requires CPU feature arrays")
                    value = value.detach().numpy()
                value = np.asarray(value, dtype=np.float32)
                if (
                    value.shape != (len(row.source), channels)
                    or not np.isfinite(value).all()
                ):
                    raise ValueError(
                        "Features do not map to full observed source coordinates"
                    )
                cached[i, : len(row.source)] = value
            inputs["features"] = torch.from_numpy(cached)
        return inputs, torch.from_numpy(target)

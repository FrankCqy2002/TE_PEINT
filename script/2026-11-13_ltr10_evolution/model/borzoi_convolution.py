"""Frozen pretrained Borzoi convolutional tower, without its attention blocks.

Read only numeric checkpoint arrays and JSON metadata. Preserve the checkpoint's
batch-normalization statistics and approximate GELU. Features are taken before
pooling at three depths; a separate nucleotide path supplies base resolution.
"""

from __future__ import annotations

import json
from typing import ClassVar

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FrozenBorzoiConvolution(nn.Module):
    """Seven pretrained convolutions; three source feature scales (3,712 channels)."""

    taps: ClassVar[dict] = {
        "conv1d_3": {"channels": 896, "stride": 8, "receptive_field": 78, "phase": 3.5},
        "conv1d_5": {
            "channels": 1280,
            "stride": 32,
            "receptive_field": 294,
            "phase": 15.5,
        },
        "conv1d_6": {
            "channels": 1536,
            "stride": 64,
            "receptive_field": 582,
            "phase": 31.5,
        },
    }
    feature_channels = 3712

    def __init__(self, checkpoint):
        super().__init__()
        self.convolutions = nn.ModuleList()
        self.normalizations = nn.ModuleList()
        self.names = []
        with h5py.File(checkpoint, "r") as handle:
            layers = json.loads(handle.attrs["model_config"])["config"]["layers"]
            by_name = {layer["config"]["name"]: layer for layer in layers}
            for i in range(7):
                name = "conv1d" if i == 0 else f"conv1d_{i}"
                config = by_name[name]["config"]
                if (
                    config["activation"] != "linear"
                    or config["padding"] != "same"
                    or config["strides"] != [1]
                    or config["dilation_rate"] != [1]
                    or config["groups"] != 1
                    or not config["use_bias"]
                ):
                    raise ValueError(f"Unsupported convolution configuration: {name}")
                group = handle["model_weights"][name][name]
                kernel = np.asarray(group["kernel:0"])
                bias = np.asarray(group["bias:0"])
                conv = nn.Conv1d(
                    kernel.shape[1],
                    kernel.shape[2],
                    kernel.shape[0],
                    padding=kernel.shape[0] // 2,
                )
                with torch.no_grad():
                    conv.weight.copy_(
                        torch.from_numpy(kernel.transpose(2, 1, 0).copy())
                    )
                    conv.bias.copy_(torch.from_numpy(bias))
                self.convolutions.append(conv)
                self.names.append(name)
                if i == 0:
                    continue
                suffix = "" if i == 1 else f"_{i - 1}"
                bn_name = "sync_batch_normalization" + suffix
                bn_config = by_name[bn_name]["config"]
                gelu_name = "tf.nn.gelu" + suffix
                if not by_name[gelu_name]["inbound_nodes"][0][3].get("approximate"):
                    raise ValueError("Expected checkpoint approximate GELU")
                norm = nn.BatchNorm1d(kernel.shape[1], eps=bn_config["epsilon"])
                weights = handle["model_weights"][bn_name][bn_name]
                with torch.no_grad():
                    for tensor, key in [
                        (norm.weight, "gamma:0"),
                        (norm.bias, "beta:0"),
                        (norm.running_mean, "moving_mean:0"),
                        (norm.running_var, "moving_variance:0"),
                    ]:
                        tensor.copy_(torch.from_numpy(np.asarray(weights[key])))
                self.normalizations.append(norm)
        if [conv.out_channels for conv in self.convolutions] != [
            512,
            608,
            736,
            896,
            1056,
            1280,
            1536,
        ]:
            raise ValueError("Unexpected Borzoi convolutional widths")
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        """Parent training must never update pretrained normalization statistics."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, onehot):
        if onehot.ndim != 3 or onehot.shape[-1] != 4:
            raise ValueError("Expected batch × context length × four DNA channels")
        x, outputs = onehot.transpose(1, 2), {}
        for i, (name, conv) in enumerate(zip(self.names, self.convolutions)):
            if i:
                x = F.gelu(self.normalizations[i - 1](x), approximate="tanh")
            x = conv(x)
            if name in self.taps:
                outputs[name] = x.transpose(1, 2)
            if i < len(self.convolutions) - 1:
                x = F.max_pool1d(x, 2, stride=2, ceil_mode=True)
        return outputs

    @classmethod
    def source_map(cls, features, start, length, context_length):
        """Map native feature cells to observed bases, rejecting padding exposure.

        Copying a cell to several base coordinates does not recover information
        lost by pooling. Exact spacing is supplied by nucleotide embeddings.
        """
        if start < 0 or length <= 0 or start + length > context_length:
            raise ValueError("Invalid observed source coordinates")
        mapped = []
        for name, geometry in cls.taps.items():
            value = features[name]
            stride, radius = geometry["stride"], (geometry["receptive_field"] - 1) / 2
            indices = torch.arange(start, start + length, device=value.device) // stride
            centers = indices * stride + geometry["phase"]
            if centers[0] - radius < 0 or centers[-1] + radius >= context_length:
                raise ValueError(
                    f"Insufficient native context for {name}; source would see padding"
                )
            mapped.append(value.index_select(1, indices))
        return torch.cat(mapped, dim=-1)

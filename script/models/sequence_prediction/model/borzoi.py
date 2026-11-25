"""Frozen Borzoi conv_dna prefix: linear 15-bp convolution then 2-bp max pooling."""

from __future__ import annotations
import numpy as np
import torch
from torch import nn


class FrozenBorzoiPrefix(nn.Module):
    """Only the official first convolution and pool, never the full Borzoi trunk.

    Receptive field 16 bp, stride 2, center phase 0.5 bp, conv SAME padding 7.
    There is no activation, normalization or dropout in this official prefix.
    Conversion must pass the independently saved TensorFlow reference tests.
    """

    def __init__(self, weights):
        super().__init__()
        self.conv = nn.Conv1d(4, 512, 15, padding=7, bias=True)
        self.pool = nn.MaxPool1d(2, stride=2, ceil_mode=True)
        with np.load(weights, allow_pickle=False) as data:
            kernel, bias = data["kernel"], data["bias"]
        if kernel.shape != (15, 4, 512) or bias.shape != (512,):
            raise ValueError("Checkpoint prefix has an unexpected architecture")
        with torch.no_grad():
            self.conv.weight.copy_(torch.from_numpy(kernel.transpose(2, 1, 0).copy()))
            self.conv.bias.copy_(torch.from_numpy(bias))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Keep every frozen child in eval mode even when the parent model trains.
        return super().train(False)

    def forward(self, onehot):
        with torch.no_grad():
            return self.pool(self.conv(onehot.transpose(1, 2))).transpose(1, 2)

    @staticmethod
    def source_map(pooled, start, length):
        if start < 8 or pooled.shape[1] * 2 - (start + length) < 8:
            raise ValueError(
                "At least eight observed context bases are required at each end"
            )
        # Native pool cell assignment preserves phase; repetition does not claim
        # to recover base-level detail, which comes from the nucleotide branch.
        indices = torch.arange(start, start + length, device=pooled.device) // 2
        return pooled.index_select(1, indices)

"""Frozen Borzoi features from observed LTR DNA, with no genomic flank access."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import REPO, import_file

LEGACY_PATH = REPO / "test/2026-11-13_ltr10_evolution/model/borzoi_convolution.py"
Tower = import_file("verified_ltr10_convolution", LEGACY_PATH).FrozenBorzoiConvolution


class LTRConvolutionFeatures(nn.Module):
    """Use zero vectors outside the record and ambiguity vectors for observed N.

    Padding is an observation boundary, never invented genomic DNA. Its width is
    derived from the largest receptive field plus one pooled-cell displacement,
    rounded to a multiple of the largest stride. This keeps coordinate phase
    fixed and every requested feature independent of the tensor's outer edge.
    """

    def __init__(self, checkpoint):
        super().__init__()
        self.tower = Tower(checkpoint)
        self.requires_grad_(False)
        self.eval()

    @classmethod
    def padding_bases(cls):
        stride = max(g["stride"] for g in Tower.taps.values())
        reach = max(
            (g["receptive_field"] - 1) / 2 + g["stride"] for g in Tower.taps.values()
        )
        return math.ceil(reach / stride) * stride

    @classmethod
    def input_array(cls, sequence, extra_padding=0):
        if not sequence or set(sequence) - set("ACGTN"):
            raise ValueError("Expected nonempty observed A/C/G/T/N DNA")
        stride = max(g["stride"] for g in Tower.taps.values())
        if extra_padding < 0 or extra_padding % stride:
            raise ValueError("Additional padding must preserve the convolution phase")
        pad = cls.padding_bases() + extra_padding
        value = np.zeros((1, len(sequence) + 2 * pad, 4), dtype=np.float32)
        for i, base in enumerate(sequence):
            if base == "N":
                value[0, pad + i] = 0.25
            else:
                value[0, pad + i, "ACGT".index(base)] = 1
        return value, pad

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, sequence, extra_padding=0):
        value, pad = self.input_array(sequence, extra_padding)
        device = next(self.parameters()).device
        taps = self.tower(torch.from_numpy(value).to(device))
        return self.tower.source_map(taps, pad, len(sequence), value.shape[1])

    @torch.no_grad()
    def compact(self, sequence):
        """Save native-resolution tap cells; avoid multi-gigabyte upsampling."""
        value, pad = self.input_array(sequence)
        taps = self.tower(torch.from_numpy(value).to(next(self.parameters()).device))
        arrays = {}
        for name, g in Tower.taps.items():
            indices = np.arange(pad, pad + len(sequence)) // g["stride"]
            first, last = int(indices.min()), int(indices.max()) + 1
            arrays[name] = taps[name][0, first:last].cpu().numpy()
            arrays[name + "_indices"] = (indices - first).astype(np.int32)
        return arrays

    @staticmethod
    def expand(arrays):
        return np.concatenate(
            [arrays[name][arrays[name + "_indices"]] for name in Tower.taps], axis=-1
        )

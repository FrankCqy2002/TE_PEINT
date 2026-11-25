"""Frozen Evo 2 features, paired Transformers, and explicit distance scaling."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bootstrap
from bootstrap import EXPERIMENT, PREVIOUS
from common import import_file

old = import_file("evo2_reused_dna_network", PREVIOUS / "model/network.py")
encoder = import_file("ltr10_frozen_evo2", EXPERIMENT / "model/evo2_encoder.py")


class EvoObservedDNAModel(old.ObservedDNAModel):
    """p(observed target | source, source region, tree distance, target length).

    Inherit the already checked encoding, decoding, causal attention, and loss
    interfaces. Distances are rescaled once, at the decoder embedding boundary;
    dataset distances retain their original units. Evo 2's original 512-token
    output head is not the DNA decoder head.
    """

    def __init__(self, config, checkpoint, width=256, features=None):
        nn.Module.__init__(self)
        self.variant, self.width = "full", width
        self.mask_probability = config["source_mask_probability"]
        if self.mask_probability != 0:
            raise ValueError("This run requires clean sources: source_mask_probability must be zero")
        self.features = features if features is not None else encoder.FrozenEvo2Features(config["evo2"], checkpoint)
        self.adapter = nn.Sequential(nn.Linear(self.features.feature_width, width), nn.GELU())
        self.region_embedding = nn.Embedding(2, width)
        args = (width, config["heads_by_width"][width], width * config["feedforward_multiplier"], config["dropout"])
        self.encoders = nn.ModuleList([old.EncoderBlock(*args) for _ in range(config["encoder_layers"])])
        self.decoders = nn.ModuleList([old.DecoderBlock(*args) for _ in range(config["decoder_layers"])])
        if len(self.encoders) != len(self.decoders):
            raise ValueError("Source and target Transformer depths must be paired")
        self.target_letters = nn.Linear(4, width, bias=False)
        self.start = nn.Parameter(torch.zeros(width))
        nn.init.normal_(self.start, std=0.02)
        self.length = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.source_norm, self.target_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.output = nn.Linear(width, 4)
        frequencies = torch.logspace(math.log10(config["distance_frequency_start"]),
                                    math.log10(config["distance_frequency_stop"]), width // 2)
        self.register_buffer("distance_frequencies", frequencies)
        scale = float(config.get("distance_scaling", {}).get("multiplier", 1.0))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Distance multiplier must be finite and positive")
        # A buffer travels with checkpoints/devices but is never optimized.
        # The protocol independently verifies its training-only calibration.
        self.register_buffer("distance_scale", torch.tensor(scale, dtype=torch.float32))

    def distance_embedding(self, distance):
        """Keep PEINT's sine/cosine formula; express raw d in training-median units.

        Scale in float32 before trigonometry, including under BF16 autocast.
        No clipping, centering, or logarithm changes the meaning of zero.
        """
        return super().distance_embedding(distance.float() * self.distance_scale.float())

    def encode(self, batch, hidden=None):
        """Encode clean source DNA once, without computing reconstruction logits.

        Preserve the three-item interface used by the evaluator. The third item
        is None because source-letter prediction is not part of this objective.
        Padding still controls source attention and is never a biological base.
        """
        source = batch["source"]
        valid = source != 4
        if hidden is None:
            hidden = torch.zeros_like(valid)
        elif hidden.shape != valid.shape or hidden.any():
            raise ValueError("Hidden source letters are disabled for the clean-source run")
        h = self.adapter(self.features(source, hidden)) + self.region_embedding(batch["region"])
        memories = []
        for layer in self.encoders:
            h = layer(h, valid)
            memories.append(self.source_norm(h))
        return memories, valid, None

    def forward(self, batch, mask_source=False, hidden=None):
        """Predict targets from observed sources; never draw random source masks."""
        if mask_source:
            raise ValueError("Source corruption is disabled; use mask_source=False")
        memories, valid, _ = self.encode(batch, hidden)
        logits = self.decode(batch["target"], memories, valid, batch["distance"])
        return None, logits, torch.zeros_like(valid)


class PredictionLoss(old.PredictionLoss):
    """Target-only cross-entropy, normalized per observed target then averaged."""

    @classmethod
    def target_only(cls, outputs, batch):
        _, logits, _ = outputs
        nll, lengths, _ = cls.target_rows(logits, batch["target"])
        loss = (nll / lengths).mean()
        return loss, {"target_ce": loss}

    @classmethod
    def joint(cls, outputs, batch):
        raise RuntimeError("Source reconstruction is disabled; use target_only loss")

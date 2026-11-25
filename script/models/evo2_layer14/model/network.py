"""Keep the paired Transformer/decoder objective; replace only source features."""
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
    interfaces. Only the frozen feature provider and its projection input width
    differ. Evo 2's original 512-token output head is not the DNA decoder head.
    """

    def __init__(self, config, checkpoint, width=256, features=None):
        nn.Module.__init__(self)
        self.variant, self.width = "full", width
        self.mask_probability = config["source_mask_probability"]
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


PredictionLoss = old.PredictionLoss

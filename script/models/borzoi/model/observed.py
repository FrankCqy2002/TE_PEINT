"""Predict observed DNA conditional on its length, without biological EOS labels.

The conditioning variables are the full observed source LTR, a shared source
interval, estimated distance and observed target-region length. Region endpoints
are supplied observation information; this is not complete-length prediction.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# The original experiment remains immutable; shared data utilities are reused.
BASE = Path(__file__).resolve().parents[2] / "2026-11-14_ltr10_fragment_model"
sys.path.insert(0, str(BASE / "scripts"))
from common import REPO, import_file

ATTENTION_SOURCE = REPO / "test/2026-11-13_ltr10_evolution/model/conditional.py"
attention = import_file("ltr_observed_attention", ATTENTION_SOURCE)
A, C, G, T, PAD, START, UNKNOWN = range(7)


class ObservedTokenizer:
    """Input N preserves an unknown position; outputs contain only four bases."""

    @staticmethod
    def encode(sequence):
        if not sequence or set(sequence) - set("ACGTN"):
            raise ValueError("Expected nonempty observed A/C/G/T/N sequence")
        return [UNKNOWN if base == "N" else "ACGT".index(base) for base in sequence]

    @staticmethod
    def decode(tokens):
        if any(int(token) not in range(4) for token in tokens):
            raise ValueError("Only A/C/G/T can be generated; no biological EOS exists")
        return "".join("ACGT"[int(token)] for token in tokens)


@dataclass(frozen=True)
class ObservedExample:
    """An observation record, not an inferred complete biological LTR.

    The target is a contiguous native sequence within its observed region.
    Source bounds index the full observed source, never padded CNN coordinates.
    """

    source: str
    target: str
    source_start: int
    source_end: int
    distance: float

    def __post_init__(self):
        ObservedTokenizer.encode(self.source)
        ObservedTokenizer.encode(self.target)
        if not 0 <= self.source_start < self.source_end <= len(self.source):
            raise ValueError("Shared source interval is outside observed source")
        if not math.isfinite(self.distance) or self.distance < 0:
            raise ValueError("Invalid estimated genetic distance")
        if not set(self.target) & set("ACGT"):
            raise ValueError("No observed target bases are available to score")

    @property
    def baseline_source(self):
        return self.source[self.source_start : self.source_end]


class ObservedBatch:
    """Shift only observed targets for teacher forcing; append no end token."""

    @staticmethod
    def build(examples, features=None):
        if not examples:
            raise ValueError("Cannot construct an empty observation batch")
        n = len(examples)
        sx = max(len(r.source) for r in examples)
        sy = max(len(r.target) for r in examples)
        source = torch.full((n, sx), PAD, dtype=torch.long)
        target = torch.full((n, sy), PAD, dtype=torch.long)
        prefix = torch.full((n, sy), PAD, dtype=torch.long)
        region = torch.zeros((n, sx), dtype=torch.bool)
        for i, row in enumerate(examples):
            x, y = (
                ObservedTokenizer.encode(row.source),
                ObservedTokenizer.encode(row.target),
            )
            source[i, : len(x)] = torch.tensor(x)
            target[i, : len(y)] = torch.tensor(y)
            prefix[i, : len(y)] = torch.tensor([START] + y[:-1])
            region[i, row.source_start : row.source_end] = True
        inputs = {
            "source": source,
            "decoder_input": prefix,
            "source_region": region,
            "distance": torch.tensor(
                [r.distance for r in examples], dtype=torch.float32
            ),
            "target_lengths": torch.tensor(
                [len(r.target) for r in examples], dtype=torch.long
            ),
        }
        if features is not None:
            if len(features) != n:
                raise ValueError("One source feature array is required per example")
            channels = features[0].shape[-1]
            cached = torch.zeros((n, sx, channels), dtype=torch.float32)
            for i, (row, value) in enumerate(zip(examples, features)):
                value = torch.as_tensor(value)
                if (
                    value.shape != (len(row.source), channels)
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError(
                        "Features do not map to full observed source coordinates"
                    )
                cached[i, : len(row.source)] = value
            inputs["features"] = cached
        return inputs, target


class ObservedRegionModel(nn.Module):
    """Small causal predictor with explicit length and source-region conditions.

    Borzoi features are the only source sequence representation. Source tokens
    supply validity masks but never embeddings. The target prefix still uses the
    original nucleotide embedding and causal decoder. No source Transformer or
    target-derived Borzoi feature is used.
    """

    def __init__(self, config, use_borzoi):
        super().__init__()
        if not use_borzoi or config["encoder_layers"] != 0:
            raise ValueError(
                "This comparator requires Borzoi and no source Transformer"
            )
        if config.get("source_nucleotide_embedding", True):
            raise ValueError("Raw source nucleotide embeddings must be disabled")
        self.use_borzoi = use_borzoi
        self.feature_channels = config["feature_channels"]
        width = config["d_model"]
        self.tokens = nn.Embedding(7, width, padding_idx=PAD)
        self.region = nn.Embedding(2, width)
        self.distance = nn.Sequential(
            nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.length = nn.Sequential(
            nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width)
        )
        args = (width, config["heads"], config["feedforward"], config["dropout"])
        self.encoder = nn.ModuleList(
            [attention.EncoderBlock(*args) for _ in range(config["encoder_layers"])]
        )
        self.decoder = nn.ModuleList(
            [attention.DecoderBlock(*args) for _ in range(config["decoder_layers"])]
        )
        self.source_norm, self.target_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.output = nn.Linear(width, 4)
        if use_borzoi:
            self.adapter = nn.Sequential(
                nn.Linear(self.feature_channels, width), nn.GELU()
            )
            self.gate = nn.Parameter(torch.tensor(config["feature_gate_initial_logit"]))
        if self.parameter_counts()["trainable"] >= config["max_trainable_parameters"]:
            raise ValueError("Trainable parameter budget exceeded")

    def parameter_counts(self):
        return {
            key: sum(p.numel() for p in self.parameters() if p.requires_grad == value)
            for key, value in [("trainable", True), ("frozen_in_module", False)]
        }

    def encode(self, source, source_region, distance, target_lengths, features=None):
        if (
            source.ndim != 2
            or source_region.shape != source.shape
            or source_region.dtype != torch.bool
        ):
            raise ValueError("Source and source-region mask dimensions differ")
        if ((source < 0) | (source > UNKNOWN) | (source == START)).any():
            raise ValueError("Invalid source input symbol")
        valid = source != PAD
        if (
            not valid.any(1).all()
            or not source_region.any(1).all()
            or (source_region & ~valid).any()
        ):
            raise ValueError("Every source requires a nonempty observed interval")
        if (
            distance.shape != (len(source),)
            or not torch.isfinite(distance).all()
            or (distance < 0).any()
        ):
            raise ValueError("Invalid distance vector")
        if (
            target_lengths.shape != (len(source),)
            or (target_lengths <= 0).any()
            or target_lengths.is_floating_point()
        ):
            raise ValueError("Observed lengths must be positive integers")
        condition = self.distance(
            torch.stack((distance, torch.log1p(distance)), dim=-1)
        )
        condition = condition + self.length(
            torch.log1p(target_lengths.to(distance.dtype))[:, None]
        )
        condition = condition[:, None]
        # Raw source identities are intentionally absent: DNA enters only through
        # the verified frozen features. Region/length/distance conditions are kept.
        x = self.region(source_region.long()) + condition
        if self.use_borzoi:
            if (
                features is None
                or features.shape != (*source.shape, self.feature_channels)
                or not torch.isfinite(features).all()
            ):
                raise ValueError(
                    "Verified, correctly mapped source CNN features are required"
                )
            x = x + self.gate.sigmoid() * self.adapter(features.detach())
        elif features is not None:
            raise ValueError(
                "The nucleotide-only comparison must not consume CNN features"
            )
        for block in self.encoder:
            x = block(x, valid)
        return self.source_norm(x), valid, condition

    def decode(self, decoder_input, source_memory, source_valid, condition):
        if (
            decoder_input.ndim != 2
            or ((decoder_input < 0) | (decoder_input > UNKNOWN)).any()
        ):
            raise ValueError("Invalid observed-prefix tokens")
        valid = decoder_input != PAD
        y = self.tokens(decoder_input) + condition
        for block in self.decoder:
            y = block(y, valid, source_memory, source_valid)
        return self.output(self.target_norm(y))

    def forward(
        self,
        source,
        decoder_input,
        source_region,
        distance,
        target_lengths,
        features=None,
    ):
        return self.decode(
            decoder_input,
            *self.encode(source, source_region, distance, target_lengths, features),
        )

    @torch.no_grad()
    def generate(
        self,
        source,
        source_region,
        distance,
        target_lengths,
        features=None,
        generator=None,
    ):
        """Sample exactly the supplied observed length; never infer biological ends."""
        if self.training:
            raise RuntimeError("Set eval mode before generation")
        encoded = self.encode(source, source_region, distance, target_lengths, features)
        prefix = torch.full(
            (len(source), 1), START, dtype=torch.long, device=source.device
        )
        output = []
        for position in range(int(target_lengths.max())):
            probabilities = self.decode(prefix, *encoded)[:, -1].softmax(-1)
            token = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
            token = torch.where(
                position < target_lengths, token, torch.full_like(token, PAD)
            )
            output.append(token)
            prefix = torch.cat((prefix, token[:, None]), dim=1)
        return torch.stack(output, dim=1)


class ObservedRegionLoss:
    """Known-target likelihood, or explicitly labelled masked loss with target N.

    N occupies its actual position and appears as UNKNOWN in later prefixes.
    Ignoring its loss is not marginalizing latent DNA through a causal decoder;
    ambiguous-target diagnostics must not be called complete-sequence likelihood.
    """

    @staticmethod
    def per_example(logits, targets, require_known_targets=False):
        if logits.shape != (*targets.shape, 4) or not torch.isfinite(logits).all():
            raise ValueError(
                "Expected finite four-base logits for every target position"
            )
        if not (
            (targets < 4) & (targets >= 0) | (targets == PAD) | (targets == UNKNOWN)
        ).all():
            raise ValueError(
                "Output labels may only be observed bases, unknown or padding"
            )
        if require_known_targets and (targets == UNKNOWN).any():
            raise ValueError("Primary likelihood evaluation requires known target DNA")
        known = (targets >= 0) & (targets < 4)
        counts = known.sum(1)
        if (counts == 0).any():
            raise ValueError("A target has no observed bases")
        labels = targets.masked_fill(~known, -100)
        nll = F.cross_entropy(
            logits.transpose(1, 2), labels, reduction="none", ignore_index=-100
        ).sum(1)
        return {
            "nll_nats": nll,
            "known_bases": counts,
            "bits_per_known_base": nll / (counts * math.log(2)),
            "unknown_bases": (targets == UNKNOWN).sum(1),
            "exact_known_sequence_likelihood": ~(targets == UNKNOWN).any(1),
        }

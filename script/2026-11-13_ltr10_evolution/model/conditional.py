"""Nucleotide-resolution encoder/causal decoder with RoPE and source-only features."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

A, C, G, T, EOS, PAD, BOS, UNK = range(8)


class DNATokenizer:
    """Output alphabet is A/C/G/T/EOS; PAD and BOS are separate input specials."""

    alphabet = "ACGT"

    def encode(self, sequence: str) -> list[int]:
        if not sequence or set(sequence) - set(self.alphabet):
            raise ValueError(
                "Only nonempty, fully observed A/C/G/T copies are admissible"
            )
        return [self.alphabet.index(base) for base in sequence]

    def decode(self, ids) -> str:
        result = []
        for token in ids:
            if int(token) == EOS:
                break
            if int(token) >= 4:
                raise ValueError("Input specials cannot be generated")
            result.append(self.alphabet[int(token)])
        return "".join(result)


class RotaryAttention(nn.Module):
    """Multihead attention whose rotary phases refer to actual base positions."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError("RoPE requires an even width per head")
        self.heads, self.dim, self.dropout = heads, width // heads, dropout
        self.q, self.k, self.v, self.out = [nn.Linear(width, width) for _ in range(4)]
        self.register_buffer(
            "inv_freq", 1 / (10000 ** (torch.arange(0, self.dim, 2).float() / self.dim))
        )

    def rotate(self, tensor):
        phase = torch.outer(
            torch.arange(tensor.shape[-2], device=tensor.device), self.inv_freq
        )
        cos, sin = phase.cos()[None, None], phase.sin()[None, None]
        even, odd = tensor[..., 0::2], tensor[..., 1::2]
        return torch.stack(
            (even * cos - odd * sin, even * sin + odd * cos), dim=-1
        ).flatten(-2)

    def forward(self, query, memory, memory_valid, causal=False):
        batch, length, width = query.shape

        def heads(x):
            return x.view(batch, -1, self.heads, self.dim).transpose(1, 2)

        q, k = self.rotate(heads(self.q(query))), self.rotate(heads(self.k(memory)))
        v = heads(self.v(memory))
        allowed = memory_valid[:, None, None, :].expand(batch, 1, length, -1)
        if causal:
            allowed = (
                allowed
                & torch.ones(
                    length, memory.shape[1], device=query.device, dtype=torch.bool
                ).tril()
            )
        value = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(value.transpose(1, 2).contiguous().view(batch, length, width))


class EncoderBlock(nn.Module):
    def __init__(self, width, heads, feedforward, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = RotaryAttention(width, heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(width, feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward, width),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        norm = self.norm1(x)
        x = x + self.drop(self.attn(norm, norm, valid))
        return x + self.drop(self.ff(self.norm2(x)))


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, feedforward, dropout):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = [nn.LayerNorm(width) for _ in range(3)]
        self.self_attn = RotaryAttention(width, heads, dropout)
        self.cross_attn = RotaryAttention(width, heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(width, feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward, width),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid, source, source_valid):
        norm = self.norm1(x)
        x = x + self.drop(self.self_attn(norm, norm, valid, causal=True))
        x = x + self.drop(self.cross_attn(self.norm2(x), source, source_valid))
        return x + self.drop(self.ff(self.norm3(x)))


class ConditionalSequenceModel(nn.Module):
    """M1/M2 share exactly this architecture; M3 disables the feature branch.

    Cached Borzoi features must already be mapped to source base coordinates.
    Their extraction is frozen and verified separately. The decoder never sees
    bidirectional target features, target lengths, or target-derived metadata.
    """

    def __init__(self, config: dict, use_borzoi: bool):
        super().__init__()
        width = config["d_model"]
        self.use_borzoi = use_borzoi
        self.tokens = nn.Embedding(8, width, padding_idx=PAD)
        self.distance = nn.Sequential(
            nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width)
        )
        args = (width, config["heads"], config["feedforward"], config["dropout"])
        self.encoder = nn.ModuleList(
            [EncoderBlock(*args) for _ in range(config["encoder_layers"])]
        )
        self.decoder = nn.ModuleList(
            [DecoderBlock(*args) for _ in range(config["decoder_layers"])]
        )
        self.source_norm, self.target_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.output = nn.Linear(width, 5)
        if use_borzoi:
            # The new GELU is part of the adapter, not the original linear conv.
            self.adapter = nn.Sequential(
                nn.Linear(config["feature_channels"], width), nn.GELU()
            )
            self.gate = nn.Parameter(torch.tensor(-2.0))
        if self.parameter_counts()["trainable"] >= config["max_trainable_parameters"]:
            raise ValueError("Trainable parameter budget exceeded")

    def parameter_counts(self):
        return {
            key: sum(p.numel() for p in self.parameters() if p.requires_grad == value)
            for key, value in [("trainable", True), ("frozen", False)]
        }

    def encode(self, source, distance, features=None):
        if not torch.isfinite(distance).all() or (distance < 0).any():
            raise ValueError("Invalid tree-path distance")
        dist = self.distance(torch.stack([distance, torch.log1p(distance)], dim=-1))[
            :, None
        ]
        valid_source = source != PAD
        x = self.tokens(source) + dist
        if self.use_borzoi:
            if features is None or features.shape[:2] != source.shape:
                raise ValueError(
                    "Verified source-coordinate Borzoi features are required"
                )
            x = x + self.gate.sigmoid() * self.adapter(features.detach())
        for block in self.encoder:
            x = block(x, valid_source)
        return self.source_norm(x), valid_source, dist

    def decode(self, decoder_input, source_memory, valid_source, dist):
        valid_target = decoder_input != PAD
        y = self.tokens(decoder_input) + dist
        for block in self.decoder:
            y = block(y, valid_target, source_memory, valid_source)
        return self.output(self.target_norm(y))

    def forward(self, source, decoder_input, distance, features=None):
        return self.decode(decoder_input, *self.encode(source, distance, features))


def conditional_nll(logits, targets):
    """Return per-row NLL, EOS NLL and observed base counts (EOS not in denominator)."""
    loss = F.cross_entropy(
        logits.transpose(1, 2), targets, ignore_index=PAD, reduction="none"
    )
    return loss.sum(1), (loss * (targets == EOS)).sum(1), (targets < EOS).sum(1)

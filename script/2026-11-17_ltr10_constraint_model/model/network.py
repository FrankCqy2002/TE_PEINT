"""Small PEINT-inspired observed-DNA model; no generation or raw-source bypass."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import REPO, import_file

Tower = import_file("ltr17_verified_borzoi", REPO / "test/2026-11-13_ltr10_evolution/model/borzoi_convolution.py").FrozenBorzoiConvolution
PAD = 4


class RotaryAttention(nn.Module):
    """RoPE self/cross attention; true mask entries identify observed positions."""
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dim, self.dropout = heads, width // heads, dropout
        if width % heads or self.dim % 2:
            raise ValueError("RoPE requires even head dimensions")
        self.q, self.k, self.v, self.out = [nn.Linear(width, width) for _ in range(4)]
        self.register_buffer("inv_freq", 1 / (10000 ** (torch.arange(0, self.dim, 2).float() / self.dim)))

    def rotate(self, tensor):
        phase = torch.outer(torch.arange(tensor.shape[-2], device=tensor.device).float(), self.inv_freq.float())
        # Keep Q/K/V in the same dtype under mixed precision; calculate phases
        # in float32 first so long positions do not lose their rotary precision.
        cos, sin = phase.cos().to(tensor.dtype)[None, None], phase.sin().to(tensor.dtype)[None, None]
        even, odd = tensor[..., 0::2], tensor[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, query, memory, memory_valid, causal=False):
        batch, length, width = query.shape
        def heads(x):
            return x.view(batch, -1, self.heads, self.dim).transpose(1, 2)
        q, k, v = self.rotate(heads(self.q(query))), self.rotate(heads(self.k(memory))), heads(self.v(memory))
        allowed = memory_valid[:, None, None, :].expand(batch, 1, length, -1)
        if causal:
            allowed = allowed & torch.ones(length, memory.shape[1], dtype=torch.bool, device=query.device).tril()
        value = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=self.dropout if self.training else 0.0)
        return self.out(value.transpose(1, 2).contiguous().view(batch, length, width))


class EncoderBlock(nn.Module):
    def __init__(self, width, heads, ff, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = RotaryAttention(width, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(width, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        norm = self.norm1(x)
        x = x + self.drop(self.attn(norm, norm, valid))
        return x + self.drop(self.ff(self.norm2(x)))


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, ff, dropout):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = [nn.LayerNorm(width) for _ in range(3)]
        self.self_attn, self.cross_attn = [RotaryAttention(width, heads, dropout) for _ in range(2)]
        self.ff = nn.Sequential(nn.Linear(width, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, y, valid, memory, memory_valid):
        norm = self.norm1(y)
        y = y + self.drop(self.self_attn(norm, norm, valid, causal=True))
        y = y + self.drop(self.cross_attn(self.norm2(y), memory, memory_valid))
        return y + self.drop(self.ff(self.norm3(y)))


class FrozenLTRFeatures(nn.Module):
    """Mask DNA BEFORE the frozen CNN; zero-pad only beyond observation edges."""
    def __init__(self, checkpoint, random_weights=False, seed=17):
        super().__init__()
        self.tower = Tower(checkpoint)
        if random_weights:
            # Reset every pretrained tensor, including BN statistics. Preserve
            # the RNG stream used to initialize the matched trainable adapter.
            with torch.random.fork_rng(devices=[]):
                # Only CPU weights are initialized here. torch.manual_seed()
                # also seeds CUDA and would escape this CPU-only RNG context.
                torch.random.default_generator.manual_seed(seed + 1009)
                for module in self.tower.modules():
                    if isinstance(module, (nn.Conv1d, nn.BatchNorm1d)):
                        module.reset_parameters()
        stride = max(g["stride"] for g in Tower.taps.values())
        reach = max((g["receptive_field"] - 1) / 2 + g["stride"] for g in Tower.taps.values())
        self.padding = math.ceil(reach / stride) * stride
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def input_array(self, source, hidden):
        valid = source != PAD
        if hidden.shape != source.shape or (hidden & ~valid).any():
            raise ValueError("Hidden positions must be observed source bases")
        dna = F.one_hot(source.clamp(max=3), 4).float() * valid[..., None]
        dna = torch.where(hidden[..., None], 0.25, dna)
        return F.pad(dna, (0, 0, self.padding, self.padding))

    @torch.no_grad()
    def forward(self, source, hidden):
        dna = self.input_array(source, hidden)
        taps = self.tower(dna)
        return self.tower.source_map(taps, self.padding, source.shape[1], dna.shape[1])


class ObservedDNAModel(nn.Module):
    """p(y | full observed x, source interval, observed target length, tree d).

    Two paired encoder/decoder layers follow PEINT's layer ordering. Borzoi
    contributes frozen source features only. The decoder sees previous target
    bases, never the current/future target. Source MLM and target prediction
    share a trainable four-base head because Borzoi has no DNA language head.
    """
    variants = ("full", "features_only", "random_features", "no_distance")

    def __init__(self, config, checkpoint, width=128, variant="full", seed=17):
        super().__init__()
        if variant not in self.variants:
            raise ValueError(f"Unknown variant: {variant}")
        self.variant, self.width = variant, width
        self.mask_probability = config["source_mask_probability"]
        self.features = FrozenLTRFeatures(checkpoint, variant == "random_features", seed)
        self.adapter = nn.Sequential(nn.Linear(Tower.feature_channels, width), nn.GELU())
        self.region_embedding = nn.Embedding(2, width)
        args = (width, config["heads_by_width"][width], width * config["feedforward_multiplier"], config["dropout"])
        self.encoders = nn.ModuleList([] if variant == "features_only" else [EncoderBlock(*args) for _ in range(config["encoder_layers"])])
        self.decoders = nn.ModuleList([DecoderBlock(*args) for _ in range(config["decoder_layers"])])
        if self.encoders and len(self.encoders) != len(self.decoders):
            raise ValueError("This implementation requires paired encoder/decoder depths")
        self.target_letters = nn.Linear(4, width, bias=False)
        self.start = nn.Parameter(torch.zeros(width))
        nn.init.normal_(self.start, std=0.02)
        self.length = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.source_norm, self.target_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.output = nn.Linear(width, 4)
        frequencies = torch.logspace(math.log10(config["distance_frequency_start"]), math.log10(config["distance_frequency_stop"]), width // 2)
        self.register_buffer("distance_frequencies", frequencies)

    def parameter_counts(self):
        return {key: sum(p.numel() for p in self.parameters() if p.requires_grad == value)
                for key, value in [("trainable", True), ("frozen", False)]}

    def distance_embedding(self, distance):
        if self.variant == "no_distance":
            return torch.zeros(len(distance), self.width, device=distance.device)
        phase = distance.float()[:, None] * self.distance_frequencies.float()[None]
        return torch.cat([phase.cos(), phase.sin()], dim=-1)

    def encode(self, batch, hidden=None):
        x = batch["source"]
        valid = x != PAD
        if hidden is None:
            hidden = torch.zeros_like(valid)
        h = self.adapter(self.features(x, hidden)) + self.region_embedding(batch["region"])
        memories = []
        for layer in self.encoders:
            h = layer(h, valid)
            memories.append(self.source_norm(h))
        if not memories:
            memories = [self.source_norm(h)] * len(self.decoders)
        return memories, valid, self.output(self.source_norm(h))

    def decode(self, target, memories, source_valid, distance):
        valid = target != PAD
        # Shift one-hot target bases by one; the first position uses START.
        previous = F.one_hot(target.clamp(max=3), 4).float() * valid[..., None]
        y = self.target_letters(F.pad(previous[:, :-1], (0, 0, 1, 0)))
        y[:, 0] = y[:, 0] + self.start
        length = torch.log1p(valid.sum(1).float())[:, None]
        y = y + self.length(length)[:, None] + self.distance_embedding(distance)[:, None]
        for layer, memory in zip(self.decoders, memories):
            y = layer(y, valid, memory, source_valid)
        return self.output(self.target_norm(y))

    def forward(self, batch, mask_source=False, hidden=None):
        if hidden is None:
            hidden = (torch.rand_like(batch["source"], dtype=torch.float32) < self.mask_probability) & (batch["source"] != PAD) if mask_source else torch.zeros_like(batch["source"], dtype=torch.bool)
        memories, valid, source_logits = self.encode(batch, hidden)
        target_logits = self.decode(batch["target"], memories, valid, batch["distance"])
        return source_logits, target_logits, hidden


class PredictionLoss:
    """Length-normalize each weighted-sampled example before averaging it."""
    @staticmethod
    def target_rows(logits, target):
        per_base = F.cross_entropy(logits.float().transpose(1, 2), target, reduction="none", ignore_index=PAD)
        return per_base.sum(1), (target != PAD).sum(1), per_base

    @classmethod
    def joint(cls, outputs, batch):
        source_logits, target_logits, hidden = outputs
        target_nll, lengths, _ = cls.target_rows(target_logits, batch["target"])
        source_loss = F.cross_entropy(source_logits.float().transpose(1, 2), batch["source"], reduction="none", ignore_index=PAD)
        count = hidden.sum(1)
        source_rows = (source_loss * hidden).sum(1) / count.clamp(min=1)
        # With >=200 bases, zero hidden positions is exceedingly rare; if it
        # occurs it contributes zero rather than an invented masked example.
        target = (target_nll / lengths).mean()
        source = source_rows.mean()
        return target + source, {"target_ce": target, "source_mlm_ce": source, "masked_bases": count.sum()}

"""Trainable dilated DNA CNN and causal conditional decoder.

The source convolution layout follows the ChromBPNet architecture, adapted to
preserve the edges of short observed regions. No ChromBPNet accessibility
weights or output heads are used. Attention follows the existing experiment's
RoPE/pre-norm design, without importing any foundation-model dependencies.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

# Input IDs and output classes are deliberately explicit. END is a label for
# the observed interval; PAD is never a label class and never a biological base.
END, PAD, BOS = 4, 5, 6


class DilatedDNAEncoder(nn.Module):
    """One vector per source base; masked letters are hidden before convolution."""

    def __init__(self, settings):
        super().__init__()
        channels = settings["cnn_channels"]
        first, kernel = settings["first_kernel"], settings["convolution_kernel"]
        dilations = settings["dilations"]
        if first % 2 != 1 or kernel % 2 != 1 or any(d < 1 for d in dilations):
            raise ValueError("Symmetric padding requires odd kernels and positive dilations")
        if settings["source_channels"] != 5:
            raise ValueError("Source representation requires A/C/G/T plus MASK")
        self.stem = nn.Conv1d(5, channels, first, padding=first // 2)
        self.blocks = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel, dilation=d,
                      padding=d * (kernel - 1) // 2) for d in dilations
        ])
        self.receptive_field = first + (kernel - 1) * sum(dilations)
        self.projection = nn.Linear(channels, settings["width"])
        self.norm = nn.LayerNorm(settings["width"])

    @staticmethod
    def input_channels(source, hidden):
        """A masked base has zero DNA channels and MASK=1; PAD is all zeros.

        This prevents the original letter leaking through the convolution's
        receptive field. A separate boolean valid mask distinguishes sequence
        boundaries from the deliberately hidden, still-present source bases.
        """
        valid = source != PAD
        if source.ndim != 2 or hidden.shape != source.shape or hidden.dtype != torch.bool:
            raise ValueError("Expected source IDs and an equally shaped boolean mask")
        if ((source < 0) | ((source > 3) & valid)).any() or (hidden & ~valid).any():
            raise ValueError("Only observed A/C/G/T positions may be hidden")
        if (~valid.any(dim=1)).any():
            raise ValueError("Empty source intervals are not supported")
        dna = F.one_hot(source.clamp(0, 3), 4).float()
        dna = dna * (valid & ~hidden).unsqueeze(-1)
        return torch.cat([dna, hidden.float().unsqueeze(-1)], dim=-1), valid

    def forward(self, source, hidden):
        channels, valid = self.input_channels(source, hidden)
        keep = valid[:, None, :]
        h = F.relu(self.stem(channels.transpose(1, 2))) * keep
        for convolution in self.blocks:
            # Zero invalid activations after EVERY layer. Otherwise biased
            # convolutions can let extra batch padding affect real edge bases.
            h = (h + F.relu(convolution(h))) * keep
        h = self.norm(self.projection(h.transpose(1, 2)))
        return h * valid.unsqueeze(-1), valid


class RotaryAttention(nn.Module):
    """Attention with explicit valid-key and optional causal masks."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dim, self.dropout = heads, width // heads, dropout
        if width % heads or self.dim % 2:
            raise ValueError("RoPE needs an even number of features per head")
        self.q, self.k, self.v, self.out = [nn.Linear(width, width) for _ in range(4)]
        self.register_buffer("inv_freq", 1 / (10000 ** (torch.arange(0, self.dim, 2).float() / self.dim)))

    def rotate(self, value):
        phase = torch.outer(torch.arange(value.shape[-2], device=value.device).float(), self.inv_freq.float())
        cos, sin = phase.cos().to(value.dtype)[None, None], phase.sin().to(value.dtype)[None, None]
        even, odd = value[..., 0::2], value[..., 1::2]
        return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)

    def forward(self, query, memory, memory_valid, causal=False):
        batch, length, width = query.shape

        def split(value):
            return value.view(batch, -1, self.heads, self.dim).transpose(1, 2)

        q, k = self.rotate(split(self.q(query))), self.rotate(split(self.k(memory)))
        v = split(self.v(memory))
        allowed = memory_valid[:, None, None, :].expand(batch, 1, length, -1)
        if causal:
            allowed = allowed & torch.ones(length, memory.shape[1], device=query.device, dtype=torch.bool).tril()
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                          dropout_p=self.dropout if self.training else 0.0)
        return self.out(h.transpose(1, 2).contiguous().view(batch, length, width))


class CausalDecoderBlock(nn.Module):
    """Earlier-target attention, source attention, then a feed-forward layer."""

    def __init__(self, width, heads, ff, dropout):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = [nn.LayerNorm(width) for _ in range(3)]
        self.self_attention, self.source_attention = [RotaryAttention(width, heads, dropout) for _ in range(2)]
        self.feedforward = nn.Sequential(nn.Linear(width, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, y, valid, memory, memory_valid):
        norm = self.norm1(y)
        y = y + self.dropout(self.self_attention(norm, norm, valid, causal=True))
        y = y + self.dropout(self.source_attention(self.norm2(y), memory, memory_valid))
        y = y + self.dropout(self.feedforward(self.norm3(y)))
        return y * valid.unsqueeze(-1)


class MaskedCNNModel(nn.Module):
    """Predict an observed target interval and END, without a length input.

    Training conditions on a corrupted source; clean-source likelihood scoring
    disables corruption. Source reconstruction is an auxiliary masked-base
    objective, not an extra factor in the target sequence probability.
    """

    def __init__(self, config):
        super().__init__()
        settings = config["model"]
        if settings["target_length_conditioning"] or settings["source_region_indicator"]:
            raise ValueError("This experiment has neither length nor region conditioning")
        if settings["added_source_transformers"] != 0:
            raise ValueError("The source encoder in this proposal is the CNN alone")
        self.mask_probability = float(config["masking"]["source_probability"])
        if not 0 <= self.mask_probability <= 1:
            raise ValueError("Mask probability must be in [0,1]")
        width = settings["width"]
        self.encoder = DilatedDNAEncoder(settings)
        self.target_letters = nn.Linear(4, width, bias=False)
        self.start = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.start, std=0.02)
        self.decoder = nn.ModuleList([
            CausalDecoderBlock(width, settings["heads"], width * settings["feedforward_multiplier"], settings["dropout"])
            for _ in range(settings["decoder_layers"])
        ])
        self.target_norm = nn.LayerNorm(width)
        # One trainable head: A/C/G/T rows shared with source reconstruction.
        self.output = nn.Linear(width, 5)
        reference = float(settings["distance_reference_median"])
        if reference <= 0 or not math.isfinite(reference) or width % 2:
            raise ValueError("Distance encoding needs a positive scale and even width")
        self.register_buffer("distance_scale", torch.tensor(1 / reference, dtype=torch.float32))
        self.register_buffer("distance_frequencies", torch.logspace(
            math.log10(settings["distance_frequency_start"]),
            math.log10(settings["distance_frequency_stop"]), width // 2))

    def distance_embedding(self, distance):
        if not torch.isfinite(distance).all() or (distance < 0).any():
            raise ValueError("Tree distances must be finite and nonnegative")
        phase = distance.float()[:, None] * self.distance_scale.float() * self.distance_frequencies.float()[None]
        return torch.cat([phase.cos(), phase.sin()], dim=-1)

    def forward(self, batch, mask_source=None, hidden=None):
        source = batch["source"]
        corrupt = self.training if mask_source is None else mask_source
        if hidden is None:
            hidden = ((torch.rand(source.shape, device=source.device) < self.mask_probability) & (source != PAD)
                      if corrupt else torch.zeros_like(source, dtype=torch.bool))
        memory, source_valid = self.encoder(source, hidden)
        inputs = batch["target_inputs"]
        valid = inputs != PAD
        if inputs.ndim != 2 or not torch.all(inputs[:, 0] == BOS):
            raise ValueError("Every target prefix must begin with BOS")
        if ((inputs[:, 1:] < 0) | ((inputs[:, 1:] > 3) & valid[:, 1:])).any():
            raise ValueError("Target prefixes contain DNA and trailing PAD only")
        dna = F.one_hot(inputs.clamp(0, 3), 4).float() * ((inputs >= 0) & (inputs < 4)).unsqueeze(-1)
        h = self.target_letters(dna) + (inputs == BOS).unsqueeze(-1) * self.start
        h = h + self.distance_embedding(batch["distance"]).to(h.dtype)[:, None]
        for block in self.decoder:
            h = block(h, valid, memory, source_valid)
        # Avoid computing an auxiliary source head during clean evaluation.
        reconstruction = F.linear(memory, self.output.weight[:4], self.output.bias[:4]) if hidden.any() else None
        return {"target_logits": self.output(self.target_norm(h)),
                "source_logits": reconstruction, "hidden": hidden}

    def parameter_counts(self):
        return {"trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "frozen": sum(p.numel() for p in self.parameters() if not p.requires_grad),
                "source_convolutions": sum(p.numel() for module in [self.encoder.stem, *self.encoder.blocks] for p in module.parameters())}


class MaskedPredictionLoss:
    """Separately normalize prediction and reconstruction before combining them."""

    def __init__(self, source_weight=1.0):
        if source_weight < 0 or not math.isfinite(source_weight):
            raise ValueError("Auxiliary weight must be finite and nonnegative")
        self.source_weight = source_weight

    def __call__(self, outputs, batch):
        labels = batch["target_labels"]
        ce = F.cross_entropy(outputs["target_logits"].float().transpose(1, 2), labels,
                             ignore_index=PAD, reduction="none")
        target = (ce.sum(1) / (labels != PAD).sum(1)).mean()
        hidden = outputs["hidden"]
        if outputs["source_logits"] is None:
            source = target.new_zeros(())
        else:
            # Original source letters are accessible to the loss ONLY. The CNN
            # received their masked representation, not these reconstruction labels.
            ce_source = F.cross_entropy(outputs["source_logits"].float().transpose(1, 2),
                                       batch["source"], ignore_index=PAD, reduction="none")
            count = hidden.sum(1)
            source = ((ce_source * hidden).sum(1) / count.clamp(min=1)).mean()
        return target + self.source_weight * source, {"target_ce": target, "source_mlm_ce": source,
                                                     "masked_bases": hidden.sum()}

    @staticmethod
    def score_rows(outputs, batch):
        """Keep continuation-conditional DNA, five-way DNA, and END scores distinct.

        Only five-way DNA plus END is the model's joint interval log score.
        Four-way DNA renormalization is a separate fixed-alphabet diagnostic;
        it must not be presented as a length-free sequence probability.
        """
        logits, labels = outputs["target_logits"].float(), batch["target_labels"]
        dna, end = labels < 4, labels == END
        selected = labels.clamp(max=END)
        all_nll = -F.log_softmax(logits, -1).gather(-1, selected.unsqueeze(-1)).squeeze(-1)
        dna_nll = -F.log_softmax(logits[..., :4], -1).gather(-1, labels.clamp(max=3).unsqueeze(-1)).squeeze(-1)
        scale = 1 / math.log(2)
        return {"bases": dna.sum(1), "dna_conditional_bits": (dna_nll * dna).sum(1) * scale,
                "dna_five_way_bits": (all_nll * dna).sum(1) * scale,
                "end_bits": (all_nll * end).sum(1) * scale,
                "joint_bits": (all_nll * (dna | end)).sum(1) * scale}

"""Masked DNA pretraining followed by a PEINT-style conditional evolution model.

Stage 1 learns one DNA embedding table, a shallow dilated CNN, and a nonlinear
masked-language head tied to that table. Stage 2 freezes all those components
and trains paired source/decoder Transformers. Visible START and END tokens
are reconstructed during pretraining, so their embeddings and readout are
pretrained and frozen together with the DNA components in stage 2.

RoPE and pre-norm attention follow the earlier LTR10 CNN implementation. This
module is standalone: importing it does not load a foundation model or dataset.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# Dataset sources remain DNA plus trailing PAD. Boundary packing is internal,
# and both model stages share this one vocabulary and tied input/output table.
END, PAD, BOS, MASK = 4, 5, 6, 7
MASK_EMBEDDING_ROW = MASK
VOCABULARY = ["A", "C", "G", "T", "END", "PAD", "START", "MASK"]


def _parameter_counts(module):
    """Count shared Parameters once, including the tied DNA input/output table."""
    return {"trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
            "frozen": sum(p.numel() for p in module.parameters() if not p.requires_grad),
            "total": sum(p.numel() for p in module.parameters())}


def _validate_source(source, hidden):
    if source.ndim != 2 or hidden.shape != source.shape or hidden.dtype != torch.bool:
        raise ValueError("Source IDs and a same-shaped boolean hidden mask are required")
    valid = source != PAD
    if ((source < 0) | ((source > 3) & valid)).any():
        raise ValueError("Clean source IDs must contain A/C/G/T and trailing PAD only")
    lengths = valid.sum(1)
    expected = torch.arange(source.shape[1], device=source.device)[None] < lengths[:, None]
    if (lengths == 0).any() or not torch.equal(valid, expected):
        raise ValueError("Source regions must be nonempty with trailing padding only")
    if (hidden & ~valid).any():
        raise ValueError("Padding cannot be selected for source reconstruction")
    return valid


def pack_source(source, hidden):
    """Pack visible boundaries around each raw source and build MLM labels.

    ``hidden`` still indexes only raw DNA positions. START is at column zero;
    END is immediately after each row's last observed base, before any PAD.
    Reconstruction scores hidden DNA plus the two *visible* boundary tokens.
    END denotes the end of this observed segment, not a biological full length.
    """
    raw_valid = _validate_source(source, hidden)
    batch, length = source.shape
    tokens = source.new_full((batch, length + 2), PAD)
    tokens[:, 0] = BOS
    tokens[:, 1:length + 1] = source
    tokens.scatter_(1, (raw_valid.sum(1) + 1)[:, None], END)
    source_hidden = torch.zeros_like(tokens, dtype=torch.bool)
    source_hidden[:, 1:length + 1] = hidden
    boundaries = (tokens == BOS) | (tokens == END)
    targets = torch.where(source_hidden | boundaries, tokens, PAD)
    return {"source_tokens": tokens, "source_valid": tokens != PAD,
            "source_hidden": source_hidden, "source_targets": targets}


class MaskedDNABackbone(nn.Module):
    """Learn native DNA embeddings, contextual CNN features and a tied DNA head.

    Both input embedding lookup and output DNA readout use `embedding.weight`.
    The output head has no independent DNA weight matrix to accidentally freeze
    at random initialization during transfer to the evolution stage.
    """

    architecture_keys = ("width", "cnn_channels", "first_kernel", "convolution_kernel", "dilations",
                         "vocabulary", "source_boundary_tokens", "source_boundary_supervision",
                         "head_output_vocabulary")

    def __init__(self, settings):
        super().__init__()
        self.settings = {key: list(settings[key]) if key in ("dilations", "vocabulary") else settings[key]
                         for key in self.architecture_keys}
        if self.settings["vocabulary"] != VOCABULARY:
            raise ValueError("The shared vocabulary must be A/C/G/T/END/PAD/START/MASK in that order")
        if (self.settings["source_boundary_tokens"] is not True
                or self.settings["source_boundary_supervision"] is not True
                or self.settings["head_output_vocabulary"] != "full8"):
            raise ValueError("Pretraining requires visible supervised source boundaries and the full8 native head")
        width, channels = settings["width"], settings["cnn_channels"]
        first, kernel = settings["first_kernel"], settings["convolution_kernel"]
        dilations = list(settings["dilations"])
        if width < 1 or channels < 1 or first < 1 or kernel < 1 or first % 2 != 1 or kernel % 2 != 1:
            raise ValueError("Positive channel counts and odd positive kernels are required")
        if not dilations or any(not isinstance(d, int) or d < 1 for d in dilations):
            raise ValueError("Dilations must be positive integers")
        self.width = width
        self.receptive_field = first + (kernel - 1) * sum(dilations)
        self.embedding = nn.Embedding(len(VOCABULARY), width)
        # Small initial token vectors keep the tied output logits well scaled.
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.stem = nn.Conv1d(width, channels, first, padding=first // 2)
        self.blocks = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel, dilation=d, padding=d * (kernel - 1) // 2)
            for d in dilations
        ])
        self.projection = nn.Linear(channels, width)
        self.source_norm = nn.LayerNorm(width)
        # A native nonlinear language head, analogous in layout to the
        # pretrained head PEINT reuses. Its readout covers the entire vocabulary.
        self.head_dense = nn.Linear(width, width)
        self.head_norm = nn.LayerNorm(width)
        self.head_bias = nn.Parameter(torch.zeros(len(VOCABULARY)))
        self.pretrained = False
        self.pretraining_receipt = None
        self._frozen_for_evolution = False

    def input_embeddings(self, source, hidden):
        """Pack boundaries and replace hidden DNA before lookup; PAD is zero."""
        return self._packed_embeddings(pack_source(source, hidden))

    def _packed_embeddings(self, layout):
        valid = layout["source_valid"]
        ids = torch.where(layout["source_hidden"], MASK, layout["source_tokens"])
        return self.embedding(ids) * valid.unsqueeze(-1), valid

    def encode(self, source, hidden):
        """Return contextual features and validity for the packed L+2 source."""
        return self._encode_packed(pack_source(source, hidden))

    def _encode_packed(self, layout):
        embedded, valid = self._packed_embeddings(layout)
        keep = valid[:, None, :]
        h = F.relu(self.stem(embedded.transpose(1, 2))) * keep
        for convolution in self.blocks:
            # Clearing every layer's PAD activations prevents a longer batch
            # companion from altering the actual sequence-edge representations.
            h = (h + F.relu(convolution(h))) * keep
        h = self.source_norm(self.projection(h.transpose(1, 2)))
        return h * valid.unsqueeze(-1), valid

    def transform_head(self, hidden):
        """Retain gradients with respect to hidden even when weights are frozen."""
        return self.head_norm(F.gelu(self.head_dense(hidden)))

    def head_logits(self, hidden, *, transformed=False, allowed_tokens=None):
        """Apply the tied native head, optionally restricting its output classes.

        Source reconstruction uses all eight rows. Evolution target likelihood
        uses rows 0..4 (DNA and END), so START, MASK and PAD cannot be emitted.
        The restriction happens before softmax; it is not an eight-way score
        with unwanted classes simply omitted from the reported probability.
        """
        h = hidden if transformed else self.transform_head(hidden)
        weight, bias = self.embedding.weight, self.head_bias
        if allowed_tokens is not None:
            weight, bias = weight[allowed_tokens], bias[allowed_tokens]
        return F.linear(h, weight, bias)

    def dna_logits(self, hidden, *, transformed=False):
        """Compatibility helper for a four-letter-only native readout."""
        return self.head_logits(hidden, transformed=transformed, allowed_tokens=slice(0, 4))

    def forward(self, source, hidden):
        layout = pack_source(source, hidden)
        memory, _ = self._encode_packed(layout)
        return {"source_logits": self.head_logits(memory), "hidden": hidden,
                "memory": memory, **layout}

    def freeze_for_evolution(self):
        self._frozen_for_evolution = True
        self.requires_grad_(False)
        self.zero_grad(set_to_none=True)
        self.eval()
        return self

    def train(self, mode=True):
        # Parent EvolutionModel.train() must not reactivate the frozen backbone.
        return super().train(False if self._frozen_for_evolution else mode)

    @classmethod
    def from_pretrained(cls, checkpoint_path, settings):
        """Load actual stage-1 weights; a random/zero-step checkpoint is rejected.

        Dataset/split provenance must additionally be checked by the training
        workflow before use. This method verifies the stage and architecture,
        loads weights strictly, and records positive-step pretraining evidence.
        """
        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        receipt = checkpoint.get("pretraining_receipt", {})
        steps = receipt.get("optimizer_steps", 0)
        if receipt.get("stage") != "masked_source_pretraining" or not isinstance(steps, int) or steps <= 0:
            raise ValueError("A positive-step masked-source pretraining receipt is required")
        backbone = cls(settings)
        if checkpoint.get("model_settings") != backbone.settings:
            raise ValueError("Pretrained CNN architecture differs from the requested settings")
        backbone.load_state_dict(checkpoint["model_state_dict"], strict=True)
        backbone.pretrained = True
        backbone.pretraining_receipt = dict(receipt)
        return backbone

    def parameter_counts(self):
        return _parameter_counts(self)


class MaskedPretrainingLoss:
    """Average hidden-DNA-plus-boundary CE within each source, then sources.

    The two visible boundary labels are always included in the source loss.
    DNA-only and boundary totals are reported separately so validation of
    masked DNA prediction cannot be improved just by recognizing boundaries.
    """

    def __call__(self, outputs, source):
        source = source["source"] if isinstance(source, dict) else source
        hidden = outputs["hidden"]
        expected = pack_source(source, hidden)
        for key in ("source_targets", "source_hidden"):
            if not torch.equal(outputs[key], expected[key]):
                raise ValueError(f"{key} does not match masked DNA plus visible START/END packing")
        targets, source_hidden = outputs["source_targets"], outputs["source_hidden"]
        logits = outputs["source_logits"]
        if logits.shape != (*targets.shape, len(VOCABULARY)):
            raise ValueError("Source reconstruction must use packed L+2 positions and all eight native classes")
        boundaries = (targets == BOS) | (targets == END)
        counts = (targets != PAD).sum(1)
        if not torch.equal(counts, hidden.sum(1) + 2):
            raise ValueError("Each source must score its masked DNA and exactly two boundary labels")
        ce = F.cross_entropy(logits.float().transpose(1, 2), targets,
                             ignore_index=PAD, reduction="none")
        loss = (ce.sum(1) / counts).mean()
        return loss, {"source_mlm_ce": loss, "masked_bases": source_hidden.sum(),
                      "masked_nll": (ce * source_hidden).sum(),
                      "boundary_tokens": boundaries.sum(), "boundary_nll": (ce * boundaries).sum()}


class RotaryAttention(nn.Module):
    """RoPE attention; true entries indicate permitted observed keys."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        if heads < 1 or width % heads or (width // heads) % 2:
            raise ValueError("RoPE requires an even number of features per head")
        self.heads, self.dim, self.dropout = heads, width // heads, dropout
        self.q, self.k, self.v, self.out = [nn.Linear(width, width) for _ in range(4)]
        self.register_buffer("inv_freq", 1 / (10000 ** (torch.arange(0, self.dim, 2).float() / self.dim)))

    def rotate(self, tensor):
        phase = torch.outer(torch.arange(tensor.shape[-2], device=tensor.device).float(), self.inv_freq.float())
        cos, sin = phase.cos().to(tensor.dtype)[None, None], phase.sin().to(tensor.dtype)[None, None]
        even, odd = tensor[..., 0::2], tensor[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)

    def forward(self, query, memory, memory_valid, causal=False):
        batch, length, width = query.shape

        def split(value):
            return value.view(batch, -1, self.heads, self.dim).transpose(1, 2)

        q, k, v = self.rotate(split(self.q(query))), self.rotate(split(self.k(memory))), split(self.v(memory))
        allowed = memory_valid[:, None, None, :].expand(batch, 1, length, -1)
        if causal:
            allowed = allowed & torch.ones(length, memory.shape[1], device=query.device, dtype=torch.bool).tril()
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                               dropout_p=self.dropout if self.training else 0.0)
        return self.out(output.transpose(1, 2).contiguous().view(batch, length, width))


class SourceEncoderBlock(nn.Module):
    """Global source self-attention followed by a feed-forward residual block."""

    def __init__(self, width, heads, ff, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = RotaryAttention(width, heads, dropout)
        self.feedforward = nn.Sequential(nn.Linear(width, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, valid):
        normalized = self.norm1(h)
        h = h + self.dropout(self.attention(normalized, normalized, valid))
        h = h + self.dropout(self.feedforward(self.norm2(h)))
        return h * valid.unsqueeze(-1)


class CausalDecoderBlock(nn.Module):
    """Causal target attention, paired source attention, then feed-forward."""

    def __init__(self, width, heads, ff, dropout):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = [nn.LayerNorm(width) for _ in range(3)]
        self.self_attention, self.source_attention = [RotaryAttention(width, heads, dropout) for _ in range(2)]
        self.feedforward = nn.Sequential(nn.Linear(width, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, valid, memory, memory_valid):
        normalized = self.norm1(h)
        h = h + self.dropout(self.self_attention(normalized, normalized, valid, causal=True))
        h = h + self.dropout(self.source_attention(self.norm2(h), memory, memory_valid))
        h = h + self.dropout(self.feedforward(self.norm3(h)))
        return h * valid.unsqueeze(-1)


class EvolutionModel(nn.Module):
    """Frozen pretrained DNA components and paired trainable Transformers.

    DNA embeddings/readout are genuinely shared with stage 1. The pretrained
    head remains differentiable with respect to its incoming hidden states;
    only its PARAMETERS are frozen, including the START and END parameters.
    """

    def __init__(self, backbone, config, *, allow_untrained=False):
        super().__init__()
        settings = config["model"]
        if not backbone.pretrained and not allow_untrained:
            raise ValueError("Load a pretrained backbone; allow_untrained is for software checks only")
        if settings["width"] != backbone.width:
            raise ValueError("Transformer width must match pretrained DNA embeddings and head")
        if settings.get("target_length_conditioning", False) or settings.get("source_region_indicator", False):
            raise ValueError("Target length and source-region features are not part of this model")
        depth = settings["source_transformer_layers"]
        if depth < 1 or depth != settings["decoder_layers"]:
            raise ValueError("Source and decoder Transformer depths must be positive and paired")
        self.backbone = backbone.freeze_for_evolution()
        self.software_check_only = not backbone.pretrained
        width = settings["width"]
        args = (width, settings["heads"], width * settings["feedforward_multiplier"], settings["dropout"])
        self.source_encoders = nn.ModuleList([SourceEncoderBlock(*args) for _ in range(depth)])
        self.decoders = nn.ModuleList([CausalDecoderBlock(*args) for _ in range(depth)])
        self.source_norm, self.target_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.mask_probability = float(config["masking"]["source_probability"])
        if not 0 <= self.mask_probability <= 1:
            raise ValueError("Source mask probability must lie in [0,1]")
        reference = float(settings["distance_reference_median"])
        if not math.isfinite(reference) or reference <= 0 or width % 2:
            raise ValueError("Distance embedding requires a positive reference and even width")
        self.register_buffer("distance_scale", torch.tensor(1 / reference, dtype=torch.float32))
        self.register_buffer("distance_frequencies", torch.logspace(
            math.log10(settings["distance_frequency_start"]),
            math.log10(settings["distance_frequency_stop"]), width // 2))

    def distance_embedding(self, distance):
        if not torch.isfinite(distance).all() or (distance < 0).any():
            raise ValueError("Raw tree distances must be finite and nonnegative")
        phase = distance.float()[:, None] * self.distance_scale.float() * self.distance_frequencies.float()[None]
        return torch.cat((phase.cos(), phase.sin()), dim=-1)

    def target_embeddings(self, inputs):
        """Look up pretrained A/C/G/T and START rows; zero all PAD positions."""
        if inputs.ndim != 2 or inputs.shape[1] == 0 or not torch.all(inputs[:, 0] == BOS):
            raise ValueError("Every target prefix must begin with START")
        valid = inputs != PAD
        if ((inputs[:, 1:] < 0) | ((inputs[:, 1:] > 3) & valid[:, 1:])).any():
            raise ValueError("Target prefixes contain DNA and trailing PAD only")
        expected = torch.arange(inputs.shape[1], device=inputs.device)[None] < valid.sum(1)[:, None]
        if not torch.equal(valid, expected):
            raise ValueError("Target padding must be trailing")
        return self.backbone.embedding(inputs) * valid.unsqueeze(-1), valid

    def encode(self, source, hidden):
        return self._encode_packed(pack_source(source, hidden))

    def _encode_packed(self, layout):
        # Only the already-frozen CNN path is no_grad. Added source blocks and
        # the native head used below must retain their activation gradients.
        with torch.no_grad():
            h, valid = self.backbone._encode_packed(layout)
        memories = []
        for layer in self.source_encoders:
            h = layer(h, valid)
            memories.append(self.source_norm(h) * valid.unsqueeze(-1))
        return memories, valid

    def forward(self, batch, mask_source=None, hidden=None):
        source = batch["source"]
        corrupt = self.training if mask_source is None else mask_source
        # Explicit masks request source reconstruction, including a zero-DNA-
        # mask case: the two visible boundaries still have supervised labels.
        reconstruct = bool(corrupt) or hidden is not None
        if hidden is None:
            hidden = ((torch.rand(source.shape, device=source.device) < self.mask_probability) & (source != PAD)
                      if corrupt else torch.zeros_like(source, dtype=torch.bool))
        layout = pack_source(source, hidden)
        memories, source_valid = self._encode_packed(layout)
        h, target_valid = self.target_embeddings(batch["target_inputs"])
        h = h + self.distance_embedding(batch["distance"]).to(h.dtype)[:, None]
        for layer, memory in zip(self.decoders, memories):
            h = layer(h, target_valid, memory, source_valid)
        # Frozen transforms are called WITH autograd, so target loss can train
        # decoder states through the pretrained DNA AND END readout. Target
        # normalization intentionally covers DNA/END only, unlike the full-
        # vocabulary source MLM; START, MASK and PAD are never target outputs.
        target_logits = self.backbone.head_logits(self.target_norm(h), allowed_tokens=slice(0, END + 1))
        reconstruction = self.backbone.head_logits(memories[-1]) if reconstruct else None
        return {"target_logits": target_logits, "source_logits": reconstruction,
                "hidden": hidden, **layout}

    def parameter_counts(self):
        return _parameter_counts(self)


class EvolutionLoss:
    """Target prediction plus masked-DNA/visible-boundary source reconstruction."""

    def __init__(self, source_weight=1.0):
        if not math.isfinite(source_weight) or source_weight < 0:
            raise ValueError("Source reconstruction weight must be finite and nonnegative")
        self.source_weight = source_weight
        self.reconstruction = MaskedPretrainingLoss()

    def __call__(self, outputs, batch):
        labels = batch["target_labels"]
        ce = F.cross_entropy(outputs["target_logits"].float().transpose(1, 2), labels,
                             ignore_index=PAD, reduction="none")
        count = (labels != PAD).sum(1)
        if (count == 0).any():
            raise ValueError("Targets must contain DNA and END labels")
        target = (ce.sum(1) / count).mean()
        if outputs["source_logits"] is None:
            source = target.new_zeros(())
            source_stats = {"source_mlm_ce": source, "masked_bases": outputs["hidden"].sum(),
                            "masked_nll": source, "boundary_tokens": outputs["hidden"].new_zeros((), dtype=torch.long),
                            "boundary_nll": source}
        else:
            source, source_stats = self.reconstruction(outputs, batch["source"])
        return target + self.source_weight * source, {"target_ce": target, **source_stats}

    @staticmethod
    def score_rows(outputs, batch):
        """Joint DNA-plus-END bits; PAD is ignored and END is not a DNA base."""
        labels = batch["target_labels"]
        ce = F.cross_entropy(outputs["target_logits"].float().transpose(1, 2), labels,
                             ignore_index=PAD, reduction="none")
        return {"joint_bits": ce.sum(1) / math.log(2), "bases": (labels < END).sum(1)}

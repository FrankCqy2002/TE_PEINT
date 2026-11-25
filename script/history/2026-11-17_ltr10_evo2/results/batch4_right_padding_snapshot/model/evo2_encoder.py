"""Frozen nucleotide-resolution Evo 2 features with masking before encoding."""
from __future__ import annotations

import torch
from torch import nn
from pathlib import Path
from common import import_file


class FrozenEvo2Features(nn.Module):
    """Expose one intermediate feature vector per observed source base.

    Evo 2 is causal. Padding is added only to the right for batching, and never
    supplies genomic context. Hidden A/C/G/T identities are replaced with N
    before the pretrained model runs; cached clean features cannot serve the
    masked-source objective without leaking the hidden source labels.
    """

    def __init__(self, settings, checkpoint):
        super().__init__()
        from evo2 import Evo2

        self.settings = settings
        self.padding_mode = settings.get("padding_mode", "true_length")
        if self.padding_mode not in {"true_length", "batch_right"}:
            raise ValueError("Unknown Evo 2 padding mode")
        self.offloaded = settings.get("execution_mode") == "sequential_cpu_offload"
        if self.offloaded:
            offload = import_file("evo2_frozen_offload", Path(__file__).with_name("offload.py"))
            self.runtime = offload.OffloadedEvoRuntime.build(settings, checkpoint)
        else:
            self.runtime = Evo2(settings["name"], local_path=str(checkpoint),
                                use_kernels=settings["use_kernels"])
        # Register the underlying nn.Module so freezing and parameter accounting
        # include the whole encoder; the public Evo2 wrapper is not an nn.Module.
        self.encoder = self.runtime.model
        self.layer = settings["feature_layer"]
        self.feature_width = settings["feature_width"]
        self.encoder.get_submodule(self.layer)
        tokenizer = self.runtime.tokenizer
        assert tokenizer.tokenize("ACGTN") == [65, 67, 71, 84, 78]
        assert tokenizer.pad_id == 1
        self.register_buffer("letter_ids", torch.tensor([65, 67, 71, 84, 1], dtype=torch.long))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        """Parent training must not change pretrained encoder behavior."""
        return super().train(False)

    def _apply(self, fn, recurse=True):
        if not getattr(self, "offloaded", False) or "encoder" not in self._modules:
            return super()._apply(fn, recurse=recurse)
        # Parent model.cuda() should move the adapter and token lookup only.
        # Offload hooks own the placement of the registered frozen backbone.
        encoder = self._modules.pop("encoder")
        try:
            super()._apply(fn, recurse=recurse)
        finally:
            self._modules["encoder"] = encoder
        return self

    def token_ids(self, source, hidden):
        if source.ndim != 2 or hidden.shape != source.shape:
            raise ValueError("Expected matching batch-by-position source/mask arrays")
        if source.shape[1] > self.settings["max_context"]:
            raise ValueError("Source exceeds the checkpoint context; no truncation allowed")
        if (source < 0).any() or (source > 4).any() or (hidden & (source == 4)).any():
            raise ValueError("Invalid base IDs or hidden padding positions")
        ids = self.letter_ids[source]
        return torch.where(hidden, 78, ids)

    @torch.no_grad()
    def forward(self, source, hidden):
        ids = self.token_ids(source, hidden)
        lengths = (source != 4).sum(1)
        expected_valid = torch.arange(source.shape[1], device=source.device)[None] < lengths[:, None]
        if not torch.equal(source != 4, expected_valid) or (lengths == 0).any():
            raise ValueError("Every observed source must be nonempty and only right-padded")
        features = torch.zeros(*source.shape, self.feature_width, device=source.device, dtype=torch.bfloat16)
        if self.padding_mode == "batch_right":
            # Match upstream evo2.scoring.prepare_batch: native pad token 1 on
            # the RIGHT, no BOS or positional shift, and one forward per batch.
            # Trim redundant all-padding columns so external buffer sizes do
            # not change the encoder's length. Different real batch companions
            # can still introduce small BF16/FFT rounding differences; the
            # padding benchmark measures these rather than claiming exactness.
            groups = [(torch.arange(source.shape[0], device=source.device), int(lengths.max()))]
        else:
            # Retain the verified original route for matched numerical and
            # speed comparisons. This path never sends pad tokens into Evo 2.
            groups = [(torch.nonzero(lengths == length, as_tuple=True)[0], length)
                      for length in lengths.unique().tolist()]
        for indices, length in groups:
            # Evo 2 already assigns BF16/FP32 to specific tensors; the adapter's
            # mixed precision must not change the verified upstream arithmetic.
            with torch.autocast("cuda", enabled=False):
                _, embeddings = self.runtime(ids[indices, :length], return_embeddings=True, layer_names=[self.layer])
            value = embeddings[self.layer]
            if tuple(value.shape) != (len(indices), length, self.feature_width):
                raise ValueError("Evo 2 did not return one feature vector per source base")
            features[indices, :length] = value
        # Padded positions may have nonzero native outputs. Remove them before
        # the trainable adapter; source attention and source loss also mask them.
        features.masked_fill_(~expected_valid[..., None], 0)
        expected = (*source.shape, self.feature_width)
        if tuple(features.shape) != expected or not torch.isfinite(features).all():
            raise FloatingPointError(f"Invalid Evo 2 features: {tuple(features.shape)}, expected {expected}")
        # Padded feature positions are excluded from source attention and loss.
        return features

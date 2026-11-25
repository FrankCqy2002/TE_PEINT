"""Frozen nucleotide-resolution Evo 2 features with masking before encoding."""
from __future__ import annotations

import torch
import re
from torch import nn
from pathlib import Path
from common import import_file


class _FeatureCaptured(Exception):
    """Private control signal: leave the frozen forward at the selected tensor."""

    def __init__(self, value, owner):
        super().__init__("Requested frozen feature is ready")
        self.value, self.owner = value, owner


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
        self.feature_execution = settings.get("feature_execution", "full_forward")
        if self.feature_execution not in {"full_forward", "stop_at_feature"}:
            raise ValueError("Unknown feature execution mode")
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
        # YAML selects a zero-based block, keeping the same MLP output location
        # across depth comparisons. The forward hook stops immediately here.
        match = re.fullmatch(r"blocks\.(\d+)\.mlp\.l3", self.layer)
        if match is None or not 0 <= int(match[1]) < len(self.encoder.blocks):
            raise ValueError("feature_layer must be blocks.<0..31>.mlp.l3 for this checkpoint")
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
    def selected_features(self, ids):
        """Run original operations up to the exact upstream embedding hook.

        Raising our private signal from the selected module's post-forward hook
        avoids copying Vortex's block arithmetic or changing its parameters. It
        skips the rest of this block, subsequent blocks, final norm, and DNA head.
        The official complete forward remains available for numerical checks.
        Always remove the temporary hook, including when another exception is
        raised. Existing offload hooks use always_call=True and can unwind too.
        This is an eager, single-caller execution path, not a compiled graph.
        """
        if self.feature_execution == "full_forward":
            _, embeddings = self.runtime(ids, return_embeddings=True, layer_names=[self.layer])
            return embeddings[self.layer]
        if self.feature_execution != "stop_at_feature":
            raise ValueError("Unknown feature execution mode")

        owner = object()

        def capture(module, args, output):
            # Match the public Evo2 embedding API's tuple handling and detach.
            value = output[0] if isinstance(output, tuple) else output
            raise _FeatureCaptured(value.detach(), owner)

        handle = self.encoder.get_submodule(self.layer).register_forward_hook(capture)
        try:
            self.encoder(ids)
        except _FeatureCaptured as captured:
            if captured.owner is not owner:
                raise
            return captured.value
        finally:
            handle.remove()
        raise RuntimeError("Requested feature module was not executed")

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
                value = self.selected_features(ids[indices, :length])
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

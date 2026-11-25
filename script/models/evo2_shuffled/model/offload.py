"""Run frozen Evo 2 blocks sequentially on one GPU, retaining CPU master weights.

No quantization, pruning, or arithmetic replacement is used. Every block runs
the original Vortex forward method. This path must pass the upstream numerical
reference before adapter training is allowed.
"""
from contextlib import nullcontext
import pkgutil
from unittest.mock import patch

import torch
import yaml


class FrozenBlockOffload:
    """Transfer one block's parameters/buffers and restore immutable CPU storage."""

    def __init__(self, block, device):
        self.device = device
        self.storage = [(tensor, tensor.detach()) for tensor in [*block.parameters(), *block.buffers()]]
        if any(cpu.device.type != "cpu" for _, cpu in self.storage):
            raise ValueError("CPU master tensors must exist before attaching offload hooks")
        self.handles = [block.register_forward_pre_hook(self.load),
                        block.register_forward_hook(self.release, always_call=True)]

    def load(self, module, args):
        with torch.no_grad():
            for tensor, cpu in self.storage:
                tensor.data = cpu.to(self.device)

    def release(self, module, args, output):
        # No frozen weight changed during inference, so restore its CPU storage
        # rather than copying the just-used GPU weights back across PCIe.
        with torch.no_grad():
            for tensor, cpu in self.storage:
                tensor.data = cpu


class OffloadedEvoRuntime:
    @staticmethod
    def build(settings, checkpoint):
        from evo2 import Evo2
        from evo2.utils import CONFIG_MAP
        from vortex.model.model import StripedHyena
        from vortex.model.tokenizer import CharLevelTokenizer
        from vortex.model.utils import dotdict, load_checkpoint

        config = dotdict(yaml.safe_load(pkgutil.get_data("evo2", CONFIG_MAP[settings["name"]])))
        # The officially supported 7B BF16 route uses no Transformer Engine.
        config.use_fp8_input_projections = False
        if settings["use_kernels"]:
            raise ValueError("The checked offload route uses standard Vortex kernels")
        # Vortex chooses CUDA automatically in its constructor, including nested
        # cuda.device contexts. Restrict this construction-only override to this
        # worker process; all actual inference uses the real CUDA functions.
        with patch("torch.cuda.is_available", return_value=False), patch("torch.cuda.device", lambda *a, **k: nullcontext()):
            model = StripedHyena(config)
        load_checkpoint(model, str(checkpoint))
        model.requires_grad_(False).eval()
        device = "cuda:0"
        model.embedding_layer.to(device)
        model.norm.to(device)
        model.block_idx_to_device = {i: device for i in range(len(model.blocks))}
        hooks = [FrozenBlockOffload(block, device) for block in model.blocks]
        runtime = Evo2.__new__(Evo2)
        runtime.model = model
        runtime.tokenizer = CharLevelTokenizer(512)
        runtime.offload_hooks = hooks
        return runtime

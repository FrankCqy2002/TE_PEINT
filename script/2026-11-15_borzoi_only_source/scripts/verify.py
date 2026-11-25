"""Check the new source architecture and pin every shared scientific input."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "2026-11-14_ltr10_fragment_model"
sys.path.insert(0, str(BASE / "scripts"))
from common import REPO, import_file, save_json, sha256
from feature_store import CompactFeatureStore
from training_data import FragmentDataset

model_module = import_file("borzoi_only_verified_model", ROOT / "model/observed.py")


def source_hashes():
    """Pin both the new code and the unchanged modules it imports."""
    paths = list((ROOT / "model").glob("*.py")) + [
        ROOT / "scripts/run_training.py",
        ROOT / "scripts/verify.py",
    ]
    paths += list((BASE / "scripts").glob("*.py")) + list((BASE / "model").glob("*.py"))
    paths += [
        REPO / "test/2026-11-13_ltr10_evolution/model/conditional.py",
        REPO / "test/2026-11-13_ltr10_evolution/model/borzoi_convolution.py",
        REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py",
    ]
    return {str(p.relative_to(REPO)): sha256(p) for p in sorted(set(paths))}


class TrainingReadiness:
    """Only a successful current verification can authorize optimizer updates."""

    def __init__(self, config):
        self.config = config
        self.path = config.path_for("results") / "verification.json"

    def require_ready(self):
        value = json.loads(self.path.read_text())
        if value["status"] != "passed" or value["config_sha256"] != sha256(
            self.config.path
        ):
            raise ValueError("Configuration lacks successful current verification")
        if value["source_sha256"] != source_hashes():
            raise ValueError("Code changed after verification; rerun the checks")
        for name, digest in value["input_sha256"].items():
            if sha256(REPO / name) != digest:
                raise ValueError(f"Pinned input changed: {name}")
        return value

    def run(self):
        """Use real training DNA; no optimization or test-set selection occurs."""
        if not torch.cuda.is_available():
            raise RuntimeError("GPU verification is required before training")
        torch.set_num_threads(self.config.values["train"]["cpu_threads"])
        torch.manual_seed(17)
        store = CompactFeatureStore(self.config)
        dataset = FragmentDataset(self.config, "train", True, store)
        # Two unequal real source/target lengths exercise both padding and masks.
        indices = [
            0,
            next(
                i
                for i, x in enumerate(dataset.examples)
                if len(x.source) != len(dataset.examples[0].source)
            ),
        ]
        inputs, targets = dataset.batch(indices, "cpu")
        model = model_module.ObservedRegionModel(
            self.config.values["model"], True
        ).eval()
        checks = {}

        def checked(name, condition):
            if not condition:
                raise AssertionError(name)
            checks[name] = True

        checked(
            "no_source_transformer_parameters",
            len(model.encoder) == 0
            and not any(n.startswith("encoder.") for n, _ in model.named_parameters()),
        )
        checked(
            "expected_trainable_parameters",
            model.parameter_counts()["trainable"] == 1040261,
        )
        with torch.no_grad():
            reference = model(**inputs)
            changed = dict(inputs)
            changed["source"] = torch.where(
                inputs["source"] == model_module.PAD,
                inputs["source"],
                (inputs["source"] + 1) % 4,
            )
            checked(
                "raw_source_identity_is_not_a_model_input",
                torch.equal(reference, model(**changed)),
            )
            changed = dict(inputs, features=torch.zeros_like(inputs["features"]))
            checked(
                "source_features_affect_predictions",
                not torch.allclose(reference, model(**changed), atol=1e-6),
            )
            cut = min(20, inputs["decoder_input"].shape[1] // 2)
            changed = dict(inputs)
            changed["decoder_input"] = inputs["decoder_input"].clone()
            changed["decoder_input"][:, cut:] = 0
            causal = model(**changed)
            checked(
                "future_target_prefix_does_not_leak",
                torch.allclose(
                    reference[:, :cut], causal[:, :cut], atol=1e-6, rtol=1e-6
                ),
            )
            changed = dict(inputs, distance=inputs["distance"] + 0.5)
            checked(
                "distance_condition_remains_active",
                not torch.allclose(reference, model(**changed), atol=1e-6),
            )
            changed = dict(inputs, target_lengths=inputs["target_lengths"] + 50)
            checked(
                "supplied_length_condition_remains_active",
                not torch.allclose(reference, model(**changed), atol=1e-6),
            )
            # Arbitrary values at padding positions must not affect source memory attention.
            padded = inputs["features"].clone()
            padded[inputs["source"] == model_module.PAD] = 100
            changed = dict(inputs, features=padded)
            checked(
                "padded_source_features_are_masked",
                torch.allclose(reference, model(**changed), atol=1e-6, rtol=1e-6),
            )
        inputs["features"].requires_grad_(True)
        loss = model_module.ObservedRegionLoss.per_example(model(**inputs), targets)
        loss["bits_per_known_base"].mean().backward()
        checked("cached_borzoi_features_detached", inputs["features"].grad is None)
        checked(
            "adapter_receives_gradient",
            model.adapter[0].weight.grad.abs().sum().item() > 0,
        )
        checked(
            "decoder_receives_gradient", model.output.weight.grad.abs().sum().item() > 0
        )
        checked(
            "all_gradients_finite",
            all(
                p.grad is None or torch.isfinite(p.grad).all()
                for p in model.parameters()
            ),
        )
        model.zero_grad(set_to_none=True)
        model.to("cuda:0")
        device_inputs, device_targets = dataset.batch(indices, "cuda:0")
        with torch.no_grad():
            gpu = model(**device_inputs).cpu()
        checked(
            "CPU_GPU_logits_agree", torch.allclose(reference, gpu, atol=5e-5, rtol=5e-5)
        )
        checked(
            "CPU_GPU_batches_identical",
            all(
                torch.equal(inputs[k].detach(), v.cpu())
                for k, v in device_inputs.items()
            ),
        )
        checked("CPU_GPU_labels_identical", torch.equal(targets, device_targets.cpu()))
        # The inherited decoder must still generate exactly the supplied observed length.
        short = dict(device_inputs)
        short.pop("decoder_input")
        short["target_lengths"] = torch.tensor([5, 7], device="cuda:0")
        sampled = model.generate(**short)
        checked(
            "generation_obeys_supplied_lengths",
            sampled.shape == (2, 7)
            and bool(((sampled[0, :5] >= 0) & (sampled[0, :5] < 4)).all())
            and bool((sampled[0, 5:] == model_module.PAD).all())
            and bool(((sampled[1] >= 0) & (sampled[1] < 4)).all()),
        )
        paths = [
            self.config.output / f"{fold}_pairs.tsv"
            for fold in ("train", "validation", "test")
        ]
        paths += [
            self.config.output / "pair_audit.json",
            self.config.output / "features/manifest.json",
            self.config.output / "features/validation.json",
            self.config.path_for("input") / "copies.jsonl",
            BASE / "config/workflow.yaml",
            BASE / "results/completion_delivery.json",
            BASE / "results/benchmark/report.json",
        ]
        receipt = {
            "status": "passed",
            "checks": checks,
            "check_count": len(checks),
            "config_sha256": sha256(self.config.path),
            "source_sha256": source_hashes(),
            "input_sha256": {str(p.relative_to(REPO)): sha256(p) for p in paths},
            "parameter_counts": model.parameter_counts(),
            "frozen_borzoi_parameters": 28458400,
            "real_training_pair_ids": [dataset.rows[i]["pair_id"] for i in indices],
            "max_CPU_GPU_logit_difference": float((reference - gpu).abs().max()),
            "torch_version": torch.__version__,
            "GPU": torch.cuda.get_device_name(0),
            "source_padding": "existing_verified_zero_padding_LTR_only",
            "target_features_used": False,
        }
        save_json(self.path, receipt)
        print(
            json.dumps(
                {
                    "verification": "passed",
                    "checks": len(checks),
                    "parameters": receipt["parameter_counts"],
                }
            ),
            flush=True,
        )
        return receipt

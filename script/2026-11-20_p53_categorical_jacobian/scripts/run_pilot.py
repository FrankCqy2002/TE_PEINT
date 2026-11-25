"""Finite source substitutions scored against fixed observed target prefixes.

This analysis reuses the trained evolutionary model without modifying its code,
weights, frozen data, or training configuration. The output is a conditional
probability sensitivity map, not a matrix of instantaneous evolutionary rates.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
TRAINING = REPO / "tests/2026-11-19_ltr10_cnn_pretraining"
sys.path.insert(0, str(TRAINING / "model"))
sys.path.insert(0, str(TRAINING / "scripts"))
from network import EvolutionModel, MaskedDNABackbone, END, PAD, BOS
from dataset import FrozenRegionPairs


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class FrozenEvolutionPredictor:
    """Load strict, provenance-checked weights and expose five-way predictions."""

    def __init__(self, settings):
        self.settings = settings
        cfg_path = REPO / settings["model_config"]
        self.config = yaml.safe_load(cfg_path.read_text())
        pretrained = REPO / settings["pretraining_checkpoint"]
        checkpoint_path = REPO / settings["evolution_checkpoint"]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["stage"] != "evolution" or checkpoint["steps"] <= 0:
            raise ValueError("Expected a genuinely trained evolution checkpoint")
        if checkpoint["config_sha256"] != sha256(cfg_path):
            raise ValueError("Training configuration has changed")
        if checkpoint["pretrained_sha256"] != sha256(pretrained):
            raise ValueError("Wrong pretraining checkpoint")
        for path, digest in checkpoint["source_hashes"].items():
            if sha256(REPO / path) != digest:
                raise ValueError(f"Training source changed: {path}")
        self.data = FrozenRegionPairs(self.config)
        if checkpoint["input_hashes"] != self.data.input_hashes:
            raise ValueError("Frozen dataset provenance differs from the checkpoint")
        self.device = torch.device(settings["inference"]["device"])
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested GPU is unavailable; do not silently run on CPU")
        backbone = MaskedDNABackbone.from_pretrained(pretrained, self.config["model"])
        self.model = EvolutionModel(backbone, self.config)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        dtype = torch.float64 if settings["inference"]["precision"] == "float64" else torch.float32
        self.model.to(device=self.device, dtype=dtype).eval().requires_grad_(False)
        self.receipt = {
            "checkpoint": str(checkpoint_path.relative_to(REPO)),
            "checkpoint_sha256": sha256(checkpoint_path),
            "pretraining_sha256": sha256(pretrained),
            "model_config_sha256": sha256(cfg_path),
            "checkpoint_epochs": checkpoint["completed_epochs"],
            "checkpoint_steps": checkpoint["steps"],
            "checkpoint_validation": checkpoint.get("validation"),
            "input_hashes": self.data.input_hashes,
            "source_hashes": checkpoint["source_hashes"],
            "device": str(self.device),
            "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "torch": str(torch.__version__), "numpy": np.__version__,
            "python": sys.version.split()[0],
        }

    def verify_selection(self, record):
        """Pilot examples must be exact rows from the unchanged held-out set."""
        p = self.data.folds["test"].pairs[record["test_row_index"]]
        for name in ("pair_id", "direction", "source_id", "target_id", "source", "target", "distance"):
            if getattr(p, name) != record[name]:
                raise ValueError(f"Selected pair differs from frozen test record: {name}")

    @staticmethod
    def tokens(sequence):
        return torch.tensor(["ACGT".index(letter) for letter in sequence], dtype=torch.long)

    @torch.inference_mode()
    def predict(self, sources, target, distance, *, trailing_padding=0):
        """Return log probabilities; target DNA is fixed for all source mutants.

        All target rows are computed together with the original causal decoder.
        Row i predicts y[i], receiving START followed by y[:i]. The final row
        predicts END given the entire observed target. Length is not a feature.
        """
        sources = sources.to(self.device)
        batch_size = sources.shape[0]
        y = self.tokens(target).to(self.device)
        target_inputs = torch.cat((y.new_tensor([BOS]), y))[None].expand(batch_size, -1)
        if trailing_padding:
            sources = torch.nn.functional.pad(sources, (0, trailing_padding), value=PAD)
            target_inputs = torch.nn.functional.pad(target_inputs, (0, trailing_padding), value=PAD)
        batch = {"source": sources, "target_inputs": target_inputs,
                 "distance": torch.full((batch_size,), distance, dtype=torch.float32, device=self.device)}
        out = self.model(batch, mask_source=False)
        if out["source_logits"] is not None or out["hidden"].any():
            raise AssertionError("Interpretation unexpectedly enabled masking/reconstruction")
        logits = out["target_logits"][:, :len(target) + 1]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite model prediction")
        return logits.log_softmax(-1).cpu()


class CategoricalJacobianPilot:
    """Compute exact substitution differences and preserve numerical controls."""

    def __init__(self, config_path):
        self.path = Path(config_path)
        self.settings = yaml.safe_load(self.path.read_text())
        inference = self.settings["inference"]
        if inference["precision"] not in ("float32", "float64") or inference["allow_tf32"]:
            raise ValueError("This pilot requires float32/float64 without TF32")
        torch.manual_seed(inference["seed"])
        torch.set_num_threads(inference["cpu_threads"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        if inference.get("attention_backend") == "math":
            # Fixed math attention avoids batch-dependent fused-kernel choices.
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        self.predictor = FrozenEvolutionPredictor(self.settings)
        self.output = REPO / self.settings["output"]
        self.output.mkdir(parents=True, exist_ok=True)
        self.batch_size = inference["batch_size"]

    def assert_bound(self, name, value, threshold):
        if not math.isfinite(value) or value > threshold:
            raise AssertionError(f"{name}: {value} exceeds {threshold}")

    def numerical_checks(self, record, original, reference):
        """Check deterministic, padding, batching, and target-causal behavior."""
        limits = self.settings["checks"]
        target, distance = record["target"], record["distance"]
        probs = reference.exp()
        repeated = self.predictor.predict(original[None], target, distance)[0]
        repeat_delta = (repeated.exp() - probs).abs().max().item()
        self.assert_bound("reference repeat", repeat_delta, limits["repeated_reference_probability_tolerance"])
        padded = self.predictor.predict(original[None], target, distance, trailing_padding=7)[0]
        pad_delta = (padded.exp() - probs).abs().max().item()
        self.assert_bound("padding", pad_delta, limits["padding_invariance_probability_tolerance"])

        # Change a future target letter: rows through that position cannot see it.
        position = len(target) // 2
        alternative = "ACGT"[("ACGT".index(target[position]) + 1) % 4]
        changed_target = target[:position] + alternative + target[position + 1:]
        causal = self.predictor.predict(original[None], changed_target, distance)[0]
        causal_delta = (causal[:position + 1].exp() - probs[:position + 1]).abs().max().item()
        self.assert_bound("target causality", causal_delta, limits["future_target_invariance_probability_tolerance"])

        chosen = sorted(set((0, len(original) // 2, len(original) - 1,
                             record["source_p53"]["start"], record["source_p53"]["end"] - 1)))
        # Exercise the actual production batch size, not just a smaller check batch.
        chosen = [chosen[i % len(chosen)] for i in range(self.batch_size)]
        variants = original[None].repeat(len(chosen), 1)
        for i, position in enumerate(chosen):
            variants[i, position] = (variants[i, position] + 1) % 4
        batched = self.predictor.predict(variants, target, distance)
        single = torch.cat([self.predictor.predict(v[None], target, distance) for v in variants])
        probability_delta = (batched.exp() - single.exp()).abs().max().item()
        log_delta = (batched - single).abs().max().item()
        self.assert_bound("batch probabilities", probability_delta, limits["maximum_probability_difference_batch_vs_single"])
        self.assert_bound("batch log probabilities", log_delta, limits["maximum_log_probability_difference_batch_vs_single"])
        return {"passed": True, "reference_repeat_max_abs_probability": repeat_delta,
                "padding_max_abs_probability": pad_delta, "target_future_max_abs_probability": causal_delta,
                "batch_vs_single_max_abs_probability": probability_delta,
                "batch_vs_single_max_abs_log_probability": log_delta, "checked_source_positions": chosen}

    def run_pair(self, record, ordinal):
        self.predictor.verify_selection(record)
        start = time.monotonic()
        source, target, distance = record["source"], record["target"], record["distance"]
        n, m = len(source), len(target)
        original = self.predictor.tokens(source)
        reference = self.predictor.predict(original[None], target, distance)[0]
        checks = self.numerical_checks(record, original, reference)
        base_prob = reference.exp().numpy()
        labels = self.predictor.tokens(target).numpy()
        observed_reference = reference.numpy()[np.arange(m), labels]
        alternatives = np.array([[a for a in range(4) if a != b] for b in original.tolist()], dtype=np.int64)
        variants = [(j, a) for j in range(n) for a in alternatives[j]]
        sensitivity_by_mutation = np.empty((3 * n, m + 1), dtype=np.float32)
        signed_by_mutation = np.empty((3 * n, m), dtype=np.float32)
        delta_mean = np.zeros((m + 1, n, 5), dtype=np.float32)
        sample_id = f"pair_{ordinal + 1:02d}"
        print(json.dumps({"event": "pair_start", "sample_id": sample_id, "source_length": n,
                          "target_length": m, "mutations": len(variants), "checks": checks}), flush=True)
        for offset in range(0, len(variants), self.batch_size):
            sub = variants[offset:offset + self.batch_size]
            mutant_sources = original[None].repeat(len(sub), 1)
            for k, (j, a) in enumerate(sub):
                mutant_sources[k, j] = int(a)
            log_probs = self.predictor.predict(mutant_sources, target, distance).numpy()
            delta = np.exp(log_probs) - base_prob[None]
            sensitivity_by_mutation[offset:offset + len(sub)] = np.linalg.norm(delta, axis=-1)
            observed_log_probs = log_probs[:, np.arange(m), labels]
            signed_by_mutation[offset:offset + len(sub)] = (observed_reference[None] - observed_log_probs) / math.log(2)
            for k, (j, _) in enumerate(sub):
                delta_mean[:, j, :] += delta[k] / 3
            if offset % (self.batch_size * 20) == 0:
                print(json.dumps({"event": "progress", "sample_id": sample_id,
                                  "mutations_completed": offset + len(sub), "total_mutations": 3 * n,
                                  "seconds": round(time.monotonic() - start, 2)}), flush=True)

        # Reshape source-position-major mutation batches into target-row matrices.
        all_sensitivity = sensitivity_by_mutation.reshape(n, 3, m + 1).mean(axis=1).T
        sensitivity = all_sensitivity[:m]
        signed = signed_by_mutation.reshape(n, 3, m).mean(axis=1).T
        p53 = record["source_p53"]
        motif_slice = slice(p53["start"], p53["end"])
        profile = sensitivity[:, motif_slice].mean(axis=1)
        signed_profile = signed[:, motif_slice].mean(axis=1)
        if not np.isfinite(sensitivity).all() or not np.isfinite(signed).all():
            raise FloatingPointError("Non-finite sensitivity")
        target_p53 = record["target_p53"]
        target_relative = np.arange(m) - target_p53["center"]
        outside_near_anchor = np.abs(target_relative) > 30
        top_positions = np.flatnonzero(outside_near_anchor)
        top_positions = sorted(top_positions, key=lambda i: float(profile[i]), reverse=True)[:10]
        # Reference likelihood includes the single observed END label, matching training evaluation.
        reference_joint_bits = float((-observed_reference.sum() - reference[m, END].item()) / math.log(2))
        metadata = dict(record, sample_id=sample_id, source_length=n, target_length=m,
                        mutation_count=3 * n, batch_size=self.batch_size, seconds=time.monotonic() - start,
                        numerical_checks=checks, reference_joint_bpb=reference_joint_bits / m,
                        maximum_sensitivity=float(sensitivity.max()), mean_sensitivity=float(sensitivity.mean()),
                        mean_p53_source_effect=float(profile.mean()),
                        p53_source_effect_on_target_p53=float(profile[target_p53["start"]:target_p53["end"]].mean()),
                        strongest_positions_over_30bp_from_target_p53=[{
                            "target_position": int(i), "relative_bp_TE_orientation": float(target_relative[i]),
                            "sensitivity": float(profile[i]), "signed_support_bits": float(signed_profile[i])}
                            for i in top_positions],
                        array_file=f"{sample_id}.npz", metadata_file=f"{sample_id}.json")
        np.savez_compressed(self.output / f"{sample_id}.npz", sensitivity=sensitivity,
                            signed_observed_bits=signed, p53_effect_profile=profile,
                            p53_signed_profile=signed_profile, base_probabilities=base_prob,
                            end_effect=all_sensitivity[m], mean_delta_probability=delta_mean,
                            alternatives=alternatives,
                            sensitivity_by_alternative=sensitivity_by_mutation.reshape(n, 3, m + 1).transpose(2, 0, 1),
                            signed_bits_by_alternative=signed_by_mutation.reshape(n, 3, m).transpose(2, 0, 1))
        write_json(self.output / f"{sample_id}.json", metadata)
        print(json.dumps({"event": "pair_complete", "sample_id": sample_id,
                          "seconds": round(metadata["seconds"], 2), "maximum_sensitivity": metadata["maximum_sensitivity"]}), flush=True)
        return metadata

    def run(self):
        start = time.monotonic()
        selection_path = REPO / self.settings["selection"]
        records = [json.loads(line) for line in selection_path.read_text().splitlines() if line.strip()]
        if not records:
            raise ValueError("No selected examples")
        summary = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                   "method": self.settings, "provenance": self.predictor.receipt,
                   "analysis_config_sha256": sha256(self.path), "analysis_script_sha256": sha256(__file__),
                   "selection_sha256": sha256(selection_path), "samples": []}
        for i, record in enumerate(records):
            summary["samples"].append(self.run_pair(record, i))
            write_json(self.output / "pilot_summary.json", summary)
        self.predictor.data.verify_unchanged()
        summary.update(status="completed", total_seconds=time.monotonic() - start,
                       finished_utc=datetime.now(timezone.utc).isoformat(),
                       peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 1024 ** 2)
        write_json(self.output / "pilot_summary.json", summary)
        print(json.dumps({"event": "completed", "pairs": len(records),
                          "seconds": summary["total_seconds"], "peak_gpu_memory_mib": summary["peak_gpu_memory_mib"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/pilot.yaml")
    args = parser.parse_args()
    CategoricalJacobianPilot(args.config).run()

"""Disposable Evo 2 adapter pilot, online tracking, and measured runtime report."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

import bootstrap
from bootstrap import EXPERIMENT, CONVERGENCE
from common import import_file, save_json, sha256, write_tsv
from dataset import BranchDataset
from distance_scaling import DistanceCalibration
from sampling import ShuffledSampler
from online_tracking import tracker
from training import Evaluator, setup
from objective import CleanSourceTrainer as Trainer, verify_objective

network = import_file("ltr10_evo2_network", EXPERIMENT / "model/network.py")


class EvoPilot:
    """Keep test DNA out of optimization, layer selection, and pilot evaluation."""

    def __init__(self, config):
        self.config = config

    @staticmethod
    def frozen_sample_digest(features):
        # A cheap additional mutation guard complements requires_grad=False and
        # exclusion of every frozen tensor from the optimizer.
        digest = hashlib.sha256()
        for name, tensor in features.named_parameters():
            digest.update(name.encode())
            digest.update(tensor.detach().flatten()[:64].float().cpu().numpy().tobytes())
        return digest.hexdigest()

    def run(self):
        started = time.monotonic()
        config = self.config
        verify_objective(config)
        DistanceCalibration(config).verify()
        objective_check = json.loads((config.results / "objective_checks.json").read_text())
        if objective_check["status"] != "passed":
            raise ValueError("Clean-source optimizer checks must pass before pilot training")
        for path, digest in objective_check["source_sha256"].items():
            if sha256(path) != digest:
                raise ValueError(f"Clean-source optimizer check is stale: {path}")
        checks = json.loads((config.results / "implementation_checks.json").read_text())
        if checks["status"] != "passed":
            raise ValueError("Numerical verification must pass before pilot training")
        for path, digest in checks["source_sha256"].items():
            if sha256(path) != digest:
                raise ValueError(f"Code/config changed since numerical verification: {path}")
        execution_receipt = None
        if config.values["model"]["evo2"].get("feature_execution") == "stop_at_feature":
            execution_receipt = config.results / "feature_execution_benchmark.json"
            execution = json.loads(execution_receipt.read_text())
            if execution["status"] != "passed":
                raise ValueError("Exact feature and gradient comparisons must pass before early-exit training")
            for path, digest in execution["source_sha256"].items():
                if sha256(path) != digest:
                    raise ValueError(f"Code/config changed since execution benchmark: {path}")
        padding_receipt = None
        if config.values["model"]["evo2"].get("padding_mode") == "batch_right":
            padding_receipt = config.results / "padding_benchmark.json"
            comparison = json.loads(padding_receipt.read_text())
            if comparison["status"] != "passed":
                raise ValueError("The padded execution regression check must pass before training")
            for path in [EXPERIMENT / "model/evo2_encoder.py", config.path]:
                if comparison["source_sha256"][str(path)] != sha256(path):
                    raise ValueError(f"Encoder/config changed since padding benchmark: {path}")
        log = tracker(config)
        preflight = log.preflight()
        if not preflight.get("online_verified"):
            raise RuntimeError("Online W&B write/read verification failed; pilot did not train")
        dataset = BranchDataset(config)
        if execution_receipt and execution["input_sha256"] != dataset.hashes:
            raise ValueError("Execution benchmark used different input data")
        if padding_receipt and comparison["input_sha256"] != dataset.hashes:
            raise ValueError("Padding benchmark used different input data")
        setup(config, config.values["train"]["seed"])
        model = network.EvoObservedDNAModel(config.values["model"], config.path_for("checkpoint")).cuda()
        trainer = Trainer(config, dataset)
        optimizer = trainer.optimizer(model)
        frozen = self.frozen_sample_digest(model.features)
        frozen_ids = {id(p) for p in model.features.parameters()}
        assert not any(id(p) in frozen_ids for g in optimizer.param_groups for p in g["params"])
        sampler = ShuffledSampler(dataset, config.values["train"]["seed"],
                                  config.values["train"]["batch_size"], config.values["train"]["length_bucket_size"])
        rng = np.random.default_rng(17)
        indices = rng.choice(len(dataset.rows["validation"]), config.values["pilot"]["validation_pairs"], replace=False).tolist()
        manifest = {"settings": config.values, "parameter_counts": model.parameter_counts(),
                    "input_sha256": dataset.hashes, "validation_indices": indices,
                    "padding_benchmark_sha256": sha256(padding_receipt) if padding_receipt else None,
                    "feature_execution_benchmark_sha256": sha256(execution_receipt) if execution_receipt else None,
                    "test_used": False, "pilot_weights_reused_for_full_training": False}
        save_json(config.results / "pilot_plan.json", manifest)
        mode = config.values["model"]["evo2"].get("padding_mode", "true_length")
        execution_mode = config.values["model"]["evo2"].get("feature_execution", "full_forward")
        run = log.start(f"evo2-7b-base-{mode}-batch{config.values['train']['batch_size']}-{execution_mode}-disposable-pilot", manifest)
        try:
            evaluator = Evaluator(config, dataset)
            _, initial = evaluator.score(model, "validation", indices)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            step_start = time.monotonic()
            trace, tokens = [], 0
            for step in range(config.values["pilot"]["steps"]):
                metrics = trainer.step(model, optimizer, dataset.batch("train", sampler.next(), "cuda"))
                tokens += metrics["target_bases"]
                trace.append({"step": step + 1, **metrics})
                if (step + 1) % 16 == 0:
                    torch.cuda.synchronize()
                    progress = {"step": step + 1, "training_seconds": time.monotonic() - step_start,
                                "target_bases_seen": tokens, **metrics}
                    print(json.dumps(progress), flush=True)
                    log.log({f"pilot/{k}": v for k, v in progress.items()}, step=step + 1)
                    save_json(config.results / "pilot_progress.json", progress)
            torch.cuda.synchronize()
            training_seconds = time.monotonic() - step_start
            evaluation_start = time.monotonic()
            validation_rows, final = evaluator.score(model, "validation", indices)
            evaluation_seconds = time.monotonic() - evaluation_start
            write_tsv(config.results / "pilot_validation_scores.tsv", validation_rows)
            write_tsv(config.results / "pilot_training_steps.tsv", trace)
            if final["balanced_bits_per_base"] >= initial["balanced_bits_per_base"]:
                raise AssertionError("Pilot validation loss did not improve")

            # Keep the existing four-example software check separate from the
            # shuffled training batch. It is excluded from throughput estimates
            # and scored only after the final pilot validation. No weights from
            # either phase are reused for full training.
            fixed_indices = list(range(config.values["pilot"].get("overfit_batch_size", 4)))
            fixed = dataset.batch("train", fixed_indices, "cuda")
            tiny_losses = [trainer.step(model, optimizer, fixed)["target_ce"]
                           for _ in range(config.values["pilot"]["overfit_steps"])]
            overfit_ratio = float(np.mean(tiny_losses[-16:]) / np.mean(tiny_losses[:16]))
            if overfit_ratio >= 0.85:
                raise AssertionError(f"Fixed-batch learning check failed: loss ratio {overfit_ratio}")
            assert self.frozen_sample_digest(model.features) == frozen
            assert not any(p.grad is not None for p in model.features.parameters())

            previous = json.loads((CONVERGENCE / "results/runs/full/receipt.json").read_text())
            reference_bases = previous["target_bases_seen"]
            full_validation_seconds = evaluation_seconds * len(dataset.rows["validation"]) / len(indices)
            expected_checks = reference_bases / config.values["train"]["validation_interval_tokens"]
            projected_seconds = reference_bases / (tokens / training_seconds) + expected_checks * full_validation_seconds
            result = {"status": "passed", **manifest, "run_url": run.url,
                      "initial_validation": initial, "final_validation": final,
                      "training_seconds": training_seconds, "target_bases_seen": tokens,
                      "target_bases_per_second": tokens / training_seconds,
                      "validation_subset_seconds": evaluation_seconds,
                      "estimated_full_validation_seconds": full_validation_seconds,
                      "fixed_training_batch_loss_ratio": overfit_ratio,
                      "fixed_training_batch_indices": fixed_indices,
                      "shuffled_training_batch_size": config.values["train"]["batch_size"],
                      "shuffled_training_steps": config.values["pilot"]["steps"],
                      "frozen_weights_unchanged": True,
                      "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                      "total_pilot_seconds": time.monotonic() - started,
                      "runtime_reference_target_bases": reference_bases,
                      "estimated_reference_workload_hours": projected_seconds / 3600,
                      "estimated_reference_workload_hours_with_margin": projected_seconds / 3600 * 1.5,
                      "runtime_caveat": "Borzoi exposure is a comparison workload, not evidence of Evo 2 convergence. Other GPU jobs may affect timing.",
                      "full_training_started": False,
                      "source_sha256": {str(p): sha256(p) for p in [*EXPERIMENT.glob("scripts/*.py"), *EXPERIMENT.glob("model/*.py"), config.path]}}
            save_json(config.results / "pilot.json", result)
            log.run.summary.update({"status": "passed", "initial_validation_bits": initial["balanced_bits_per_base"],
                                    "final_validation_bits": final["balanced_bits_per_base"],
                                    "target_bases_per_second": tokens / training_seconds,
                                    "estimated_reference_workload_hours": projected_seconds / 3600})
            return result
        finally:
            log.finish()

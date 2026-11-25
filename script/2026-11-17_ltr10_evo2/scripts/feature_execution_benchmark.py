"""Verify exact intermediate features, then time full versus shortened Evo 2.

Use one frozen backbone, identical training draws, masks, and initial adapter
weights. Interleave execution modes to reduce bias from this shared GPU. The
disposable timing models are never evaluated on test data or saved for training.
"""
from __future__ import annotations

import gc
import json
import time

import numpy as np
import torch

import bootstrap
from bootstrap import EXPERIMENT
from common import Deadline, import_file, save_json, sha256, write_tsv
from dataset import BranchDataset
from online_tracking import tracker
from training import setup

capacity = import_file("evo2_matched_capacity", EXPERIMENT / "scripts/batch_benchmark.py")
network = capacity.network


class FeatureExecutionBenchmark(capacity.BatchCapacityBenchmark):
    """Reuse the established timing loop; change only where frozen inference ends."""

    def __init__(self, config):
        self.config = config
        self.settings = config.values["feature_execution_benchmark"]
        self.deadline = Deadline()

    def check_execution(self, features, batch):
        """Trace entered modules, and verify temporary hooks survive exceptions."""
        selected = features.encoder.get_submodule(features.layer)
        initial_hooks = len(selected._forward_hooks)
        traces = {}
        for execution in ["full_forward", "stop_at_feature"]:
            entered, handles = [], []
            modules = {f"blocks.{i}": block for i, block in enumerate(features.encoder.blocks)}
            modules.update(norm=features.encoder.norm, unembed=features.encoder.unembed)
            for name, module in modules.items():
                handles.append(module.register_forward_pre_hook(
                    lambda module, args, name=name: entered.append(name)))
            try:
                features.feature_execution = execution
                features(batch["source"], torch.zeros_like(batch["source"], dtype=torch.bool))
            finally:
                for handle in handles:
                    handle.remove()
            traces[execution] = entered
            assert len(selected._forward_hooks) == initial_hooks
        block_index = int(features.layer.split(".")[1])
        assert traces["full_forward"] == [f"blocks.{i}" for i in range(len(features.encoder.blocks))] + ["norm", "unembed"]
        assert traces["stop_at_feature"] == [f"blocks.{i}" for i in range(block_index + 1)]

        def fail(module, args):
            raise RuntimeError("deliberate hook-cleanup check")

        handle = features.encoder.blocks[0].register_forward_pre_hook(fail)
        try:
            try:
                features(batch["source"], torch.zeros_like(batch["source"], dtype=torch.bool))
            except RuntimeError as error:
                assert str(error) == "deliberate hook-cleanup check"
            else:
                raise AssertionError("Unrelated error was suppressed")
        finally:
            handle.remove()
        assert len(selected._forward_hooks) == initial_hooks
        return {"entered_modules": traces, "temporary_hooks_removed": True,
                "unrelated_errors_propagated": True}

    def check_numerics(self, features, dataset, plan):
        """Require exact features/logits/loss; compare every trainable gradient."""
        assert self.settings["feature_equality"] == "bitwise"
        size = self.config.values["train"]["batch_size"]
        batches = [plan[0][i * size:(i + 1) * size] for i in range(self.settings["numerical_batches"])]
        examples = dataset.examples["train"]
        longest = max(range(len(examples)), key=lambda i: len(examples[i].source))
        longest_target = max(range(len(examples)), key=lambda i: len(examples[i].target))
        shortest = min(range(len(examples)), key=lambda i: len(examples[i].source))
        batches.extend([[longest, longest_target] * (size // 2), [longest, shortest] * (size // 2)])
        trace = self.check_execution(features, dataset.batch("train", batches[0], "cuda"))
        comparisons = []
        for i, rows in enumerate(batches):
            self.deadline.check()
            batch = dataset.batch("train", rows, "cuda")
            for masked in [False, True]:
                torch.manual_seed(self.settings["seed"] + i)
                hidden = (torch.rand_like(batch["source"], dtype=torch.float32) <
                          self.config.values["model"]["source_mask_probability"]) & (batch["source"] != 4)
                if not masked:
                    hidden.zero_()
                features.feature_execution = "full_forward"
                full = features(batch["source"], hidden)
                features.feature_execution = "stop_at_feature"
                short = features(batch["source"], hidden)
                assert torch.equal(full, short), f"Features differ on batch {i}, masked={masked}"
                assert not short[batch["source"] == 4].any()
                # Check hidden labels cannot influence any returned feature.
                if masked and i == 0:
                    changed = batch["source"].clone()
                    changed[hidden] = (changed[hidden] + 1) % 4
                    assert torch.equal(short, features(changed, hidden))
                comparisons.append({"batch": i, "masked": masked, "bitwise_equal": True,
                                    "shape": list(short.shape)})
                del full, short

        # Same model and RNG state: dropout and source corruption are identical.
        torch.manual_seed(self.settings["seed"])
        model = network.EvoObservedDNAModel(self.config.values["model"],
                    self.config.path_for("checkpoint"), features=features).cuda().train()
        batch = dataset.batch("train", batches[0], "cuda")
        hidden = (torch.rand_like(batch["source"], dtype=torch.float32) < model.mask_probability) & (batch["source"] != 4)
        outputs, losses, gradients = [], [], []
        for execution in ["full_forward", "stop_at_feature"]:
            features.feature_execution = execution
            model.zero_grad(set_to_none=True)
            torch.manual_seed(self.settings["seed"] + 100)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(batch, hidden=hidden)
                loss, _ = network.PredictionLoss.joint(output, batch)
            loss.backward()
            outputs.append([item.detach().cpu() for item in output])
            losses.append(float(loss.detach()))
            gradients.append({name: p.grad.detach().cpu().clone() for name, p in model.named_parameters()
                              if p.requires_grad and p.grad is not None})
            assert not any(p.grad is not None for p in features.parameters())
        assert all(torch.equal(a, b) for a, b in zip(*outputs)), "Training outputs differ"
        assert losses[0] == losses[1], "Training loss differs"
        assert gradients[0].keys() == gradients[1].keys()
        maximum_error = 0.0
        for name, reference in gradients[0].items():
            actual = gradients[1][name]
            torch.testing.assert_close(actual, reference,
                rtol=self.settings["gradient_relative_tolerance"], atol=self.settings["gradient_absolute_tolerance"])
            maximum_error = max(maximum_error, float((actual - reference).abs().max()))
        del model, output, loss, gradients, outputs
        gc.collect()
        torch.cuda.empty_cache()
        return {**trace, "train_indices_by_batch": batches, "feature_comparisons": comparisons,
                "training_logits_bitwise_equal": True, "training_loss_bitwise_equal": True,
                "gradient_max_absolute_error": maximum_error, "frozen_gradients_absent": True,
                "hidden_identity_invariance": True, "padding_features_zero": True}

    def run(self):
        started = time.monotonic()
        config, output = self.config, self.config.results
        receipt_path = output / "feature_execution_benchmark.json"
        if receipt_path.exists():
            raise RuntimeError("Completed feature benchmark exists; choose a new results directory")
        checks = json.loads((output / "implementation_checks.json").read_text())
        assert checks["status"] == "passed"
        for path, digest in checks["source_sha256"].items():
            assert sha256(path) == digest, f"Verified source changed: {path}"
        paths = [*EXPERIMENT.glob("scripts/*.py"), *EXPERIMENT.glob("model/*.py"), config.path]
        hashes = {str(path): sha256(path) for path in paths}
        log = tracker(config)
        if not log.preflight().get("online_verified"):
            raise RuntimeError("Online W&B must pass before timing optimizer steps")
        dataset = BranchDataset(config)
        assert dataset.hashes == checks["input_sha256"]
        setup(config, self.settings["seed"])
        gpu_before = self.gpu_state()
        features = network.encoder.FrozenEvo2Features(config.values["model"]["evo2"],
                                                     config.path_for("checkpoint")).cuda()
        plan = self.make_plan(dataset)
        numerics = self.check_numerics(features, dataset, plan)
        save_json(output / "feature_execution_numerics.json", numerics)
        print("Feature, execution-trace, loss, and gradient checks passed", flush=True)
        manifest = {"settings": config.values, "source_sha256": hashes, "input_sha256": dataset.hashes,
                    "train_indices_by_round": plan, "numerics": numerics, "gpu_before": gpu_before,
                    "validation_used": False, "test_used": False, "weights_saved": False,
                    "full_training_started": False}
        run = log.start("evo2-batch16-full-versus-early-exit", {k: v for k, v in manifest.items()
                        if k not in {"train_indices_by_round", "numerics"}})
        rows = []
        try:
            for round_index, indices in enumerate(plan):
                for phase in ["encoder", "training"][::1 if round_index % 2 == 0 else -1]:
                    order = ["full_forward", "stop_at_feature"][::1 if round_index % 2 == 0 else -1]
                    for execution in order:
                        features.feature_execution = execution
                        row = self.trial(features, dataset, indices, config.values["train"]["batch_size"],
                                         phase, "balanced", round_index)
                        row["execution"] = execution
                        rows.append(row)
                        save_json(output / "feature_execution_progress.json", rows)
                        print(json.dumps(row), flush=True)
                        assert row["status"] == "passed", row
                        log.log({f"{phase}/{execution}_target_bases_per_second": row["target_bases_per_second"]}, step=len(rows))
            # Repeated CUDA optimizer trajectories can differ slightly even
            # with the SAME encoder path and seed. Measure that control instead
            # of imposing bitwise multi-update reproducibility on BF16 training.
            # The strict paired feature/logit/loss/gradient checks above remain
            # the acceptance gate for this computation-only implementation.
            features.feature_execution = "full_forward"
            for repeat in range(2):
                row = self.trial(features, dataset, plan[-1], config.values["train"]["batch_size"],
                                 "training", "repeat_control", len(plan) - 1)
                row.update(execution="full_forward", repeat=repeat)
                rows.append(row)
                assert row["status"] == "passed", row
                save_json(output / "feature_execution_progress.json", rows)
                print(json.dumps(row), flush=True)
            summaries, speedups = [], {}
            for phase in ["encoder", "training"]:
                totals = {}
                for execution in ["full_forward", "stop_at_feature"]:
                    group = [r for r in rows if r["mode"] == phase and r["execution"] == execution
                             and r["kind"] == "balanced"]
                    seconds = sum(r["seconds"] for r in group)
                    totals[execution] = seconds
                    summaries.append({"mode": phase, "execution": execution, "batch_size": 16,
                        "examples": sum(r["examples"] for r in group), "seconds": seconds,
                        "target_bases_per_second": sum(r["target_bases"] for r in group) / seconds,
                        "peak_allocated_gib": max(r["peak_allocated_gib"] for r in group),
                        "peak_reserved_gib": max(r["peak_reserved_gib"] for r in group)})
                speedups[phase] = totals["full_forward"] / totals["stop_at_feature"]
            loss_errors = []
            for round_index in range(self.settings["rounds"]):
                pair = [r for r in rows if r["mode"] == "training" and r["round"] == round_index
                        and r["kind"] == "balanced"]
                error = abs(pair[0]["mean_disposable_training_loss"] - pair[1]["mean_disposable_training_loss"])
                loss_errors.append(error)
            repeat_losses = [r["mean_disposable_training_loss"] for r in rows
                             if r["mode"] == "training" and r["round"] == len(plan) - 1
                             and r["execution"] == "full_forward"]
            assert hashes == {str(path): sha256(path) for path in paths}
            result = {**manifest, "status": "passed", "run_url": run.url, "run_path": run.path,
                      "elapsed_seconds": time.monotonic() - started, "summaries": summaries,
                      "speedups": speedups, "rows": rows, "paired_mean_loss_errors": loss_errors,
                      "full_forward_repeat_losses": repeat_losses,
                      "full_forward_repeat_loss_span": max(repeat_losses) - min(repeat_losses),
                      "trajectory_note": "Multi-update BF16/CUDA reproducibility is diagnostic; exact paired features and outputs, plus fixed-state gradients, are the acceptance checks.",
                      "gpu_after": self.gpu_state(), "caveat": "Shared-GPU speed; not a convergence measurement."}
            write_tsv(output / "feature_execution_summary.tsv", summaries)
            save_json(receipt_path, result)
            log.run.summary.update({"status": "passed", "encoder_speedup": speedups["encoder"],
                                    "training_speedup": speedups["training"], "full_training_started": False})
            return result
        finally:
            features.feature_execution = config.values["model"]["evo2"]["feature_execution"]
            log.finish()

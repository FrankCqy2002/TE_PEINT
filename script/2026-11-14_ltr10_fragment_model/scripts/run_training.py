"""Run the online GPU pilot, then six complete observed-region training runs.

The parent process enforces the time limits independently of CUDA. The worker
keeps every checkpoint and metric local, sending only scalar metrics/configuration
to W&B. Full runs start fresh; pilot optimization is not part of their exposure.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from common import EXPERIMENT, REPO, Config, import_file, save_json, sha256
from feature_store import CompactFeatureStore
from readiness import TrainingReadiness
from runtime_budget import BudgetExceeded, CampaignBudget, Deadline
from training_data import BalancedSampler, Evaluator, FragmentDataset, observed

tracking = import_file(
    "fragment_training_tracker",
    REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py",
)


class Trainer:
    """Train the declared balanced likelihood and select checkpoints by validation."""

    def __init__(self, config, deadline):
        self.config, self.deadline = config, deadline
        self.settings = config.values["train"]
        self.results = config.path_for("results")
        self.device = torch.device("cuda:0")
        self.feature_store = None
        self.tracker = tracking.WandbTracker(
            {"mode": "online", "group": "ltr10-observed-regions-v1"}, config.output
        )

    def settings_report(self, name, seed, pilot):
        return {
            "model": name,
            "seed": seed,
            "pilot": pilot,
            "config": self.config.values,
            "config_sha256": sha256(self.config.path),
            "manifests": {
                f: sha256(self.config.output / f"{f}_pairs.tsv")
                for f in ["train", "validation", "test"]
            },
            "model_verification_sha256": sha256(
                self.config.output / "model_verification.json"
            ),
            "device_staging_verification_sha256": sha256(
                self.results / "device_staging_verification.json"
            ),
            "training_source_sha256": {
                str(p.relative_to(REPO)): sha256(p)
                for p in [
                    Path(__file__),
                    EXPERIMENT / "scripts/training_data.py",
                    EXPERIMENT / "scripts/runtime_budget.py",
                    EXPERIMENT / "scripts/feature_store.py",
                    EXPERIMENT / "scripts/batch_staging.py",
                    EXPERIMENT / "scripts/device_staging.py",
                ]
            },
            "torch_version": torch.__version__,
            "GPU": torch.cuda.get_device_name(0),
            "primary_metric": "equal_target_species_then_group_copy_partner_bits_per_known_base",
            "target_length_is_supplied": True,
            "biological_EOS": False,
            "autocast": False,
            "feature_storage": "verified_compact_host_and_bounded_GPU_cache_exact_device_index_expansion",
            "actual_CPU_threads": torch.get_num_threads(),
            "matmul_precision": torch.get_float32_matmul_precision(),
        }

    @staticmethod
    def checkpoint(path, model, optimizer, step, tokens, settings, metric):
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "target_tokens": tokens,
                "settings": settings,
                "validation": metric,
            },
            temporary,
        )
        temporary.replace(path)

    def optimize(self, model, optimizer, dataset, indices):
        self.deadline.check()
        model.train()
        inputs, labels = dataset.batch(indices, self.device)
        optimizer.zero_grad(set_to_none=True)
        scores = observed.ObservedRegionLoss.per_example(model(**inputs), labels)
        loss = scores["bits_per_known_base"].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite observed-region training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.settings["clip_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        return float(loss.detach()), float(norm), int(scores["known_bases"].sum())

    def overfit_check(self, model, dataset, indices):
        """A disposable copy must learn a real batch; this is not held-out evidence."""
        probe = observed.ObservedRegionModel(
            self.config.values["model"], model.use_borzoi
        ).to(self.device)
        probe.load_state_dict(model.state_dict())
        optimizer = torch.optim.AdamW(
            probe.parameters(),
            lr=self.settings["learning_rate"],
            weight_decay=self.settings["weight_decay"],
        )
        inputs, labels = dataset.batch(indices, self.device)

        def score():
            probe.eval()
            with torch.no_grad():
                return float(
                    observed.ObservedRegionLoss.per_example(probe(**inputs), labels)[
                        "bits_per_known_base"
                    ].mean()
                )

        before = score()
        for _ in range(self.settings["pilot_overfit_steps"]):
            self.optimize(probe, optimizer, dataset, indices)
        after = score()
        if not after < before:
            raise RuntimeError("Real-batch optimization did not improve likelihood")
        return {
            "before_bits_per_base": before,
            "after_bits_per_base": after,
            "steps": self.settings["pilot_overfit_steps"],
            "parameters_discarded": True,
        }

    def run(self, name, seed, pilot=False):
        self.deadline.check()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        settings = self.settings_report(name, seed, pilot)
        root = self.config.path_for("checkpoints")
        root.mkdir(parents=True, exist_ok=True)
        directory = root / f"{'pilot' if pilot else 'full'}_{name}_seed{seed}"
        if directory.exists():
            finished = directory / "result.json"
            if finished.exists():
                old = json.loads(finished.read_text())
                if (
                    old.get("status") == "passed"
                    and old["settings"] == settings
                    and old["checkpoint_sha256"] == sha256(directory / "best.pt")
                ):
                    return old
            # Failed attempts remain intact and consume the shared time budget.
            attempt = 2
            while directory.with_name(directory.name + f"_attempt{attempt}").exists():
                attempt += 1
            directory = directory.with_name(directory.name + f"_attempt{attempt}")
        directory.mkdir()
        save_json(directory / "settings.json", settings)
        print(
            json.dumps({"starting": str(directory), "settings": settings}), flush=True
        )
        use_features = name == "with_CNN"
        if use_features and self.feature_store is None:
            self.feature_store = CompactFeatureStore(self.config)
        train = FragmentDataset(self.config, "train", use_features, self.feature_store)
        valid = FragmentDataset(self.config, "validation", use_features, train.store)
        sampler = BalancedSampler(train, seed)
        model = observed.ObservedRegionModel(
            self.config.values["model"], use_features
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.settings["learning_rate"],
            weight_decay=self.settings["weight_decay"],
            foreach=True,
        )
        torch.cuda.reset_peak_memory_stats()
        self.tracker.require_verified()
        online = self.tracker.start(directory.name, settings)
        run_url, run_path = online.url, online.path
        start, optimizer_seconds, tokens, known_tokens, step = (
            time.monotonic(),
            0.0,
            0,
            0,
            0,
        )
        stale, best, best_step = 0, math.inf, 0
        limit = self.settings["pilot_validation_pairs"] if pilot else None
        reason = "pilot_step_limit" if pilot else "target_token_budget"
        trace = (directory / "trace.jsonl").open("w")
        latest = None
        try:
            _, initial = Evaluator.score(
                model, valid, self.device, self.deadline, limit
            )
            best, latest = initial["balanced_bits_per_base"], initial
            self.checkpoint(
                directory / "best.pt", model, optimizer, 0, 0, settings, initial
            )
            self.tracker.log(
                {"validation/bits_per_base": best, "train/target_tokens": 0}, 0
            )
            trace.write(
                json.dumps(
                    {"kind": "validation", "step": 0, "target_tokens": 0, **initial}
                )
                + "\n"
            )
            next_validation = self.settings["validation_interval_tokens"]
            last_validation_step = 0
            first_batch = None
            while True:
                if pilot and step >= self.settings["pilot_steps"]:
                    break
                remaining = self.settings["target_token_budget"] - tokens
                if (
                    remaining
                    < self.config.values["processing"]["selected_min_shared_bases"]
                ):
                    break
                indices = sampler.draw(self.settings["batch_size"])
                selected, cost = [], 0
                for index in indices:
                    length = train.rows[index]["target_length"]
                    if cost + length <= remaining:
                        selected.append(index)
                        cost += length
                if not selected:
                    break
                first_batch = first_batch or selected
                torch.cuda.synchronize()
                tick = time.monotonic()
                loss, norm, known = self.optimize(model, optimizer, train, selected)
                torch.cuda.synchronize()
                optimizer_seconds += time.monotonic() - tick
                step += 1
                tokens += cost
                known_tokens += known
                record = {
                    "kind": "train",
                    "step": step,
                    "target_tokens": tokens,
                    "loss_bits_per_base": loss,
                    "gradient_norm_before_clip": norm,
                    "optimizer_seconds": optimizer_seconds,
                    "elapsed_seconds": time.monotonic() - start,
                }
                if step % 25 == 0 or step == 1:
                    trace.write(json.dumps(record) + "\n")
                    trace.flush()
                    self.tracker.log(
                        {
                            "train/bits_per_base": loss,
                            "train/gradient_norm": norm,
                            "train/target_tokens": tokens,
                        },
                        step,
                    )
                validate = (pilot and step % 64 == 0) or (
                    not pilot and tokens >= next_validation
                )
                if validate:
                    _, latest = Evaluator.score(
                        model, valid, self.device, self.deadline, limit
                    )
                    current = latest["balanced_bits_per_base"]
                    improved = current < best
                    if improved:
                        best, best_step, stale = current, step, 0
                        self.checkpoint(
                            directory / "best.pt",
                            model,
                            optimizer,
                            step,
                            tokens,
                            settings,
                            latest,
                        )
                    else:
                        stale += 1
                    self.checkpoint(
                        directory / "last.pt",
                        model,
                        optimizer,
                        step,
                        tokens,
                        settings,
                        latest,
                    )
                    trace.write(
                        json.dumps(
                            {
                                "kind": "validation",
                                "step": step,
                                "target_tokens": tokens,
                                **latest,
                            }
                        )
                        + "\n"
                    )
                    trace.flush()
                    self.tracker.log(
                        {
                            "validation/bits_per_base": current,
                            "validation/best_bits_per_base": best,
                            "train/target_tokens": tokens,
                        },
                        step,
                    )
                    print(
                        json.dumps(
                            {
                                "model": name,
                                "seed": seed,
                                "step": step,
                                "tokens": tokens,
                                "validation_bits": current,
                                "best_bits": best,
                            }
                        ),
                        flush=True,
                    )
                    last_validation_step = step
                    next_validation += self.settings["validation_interval_tokens"]
                    if (
                        not pilot
                        and stale >= self.settings["early_stopping_validations"]
                    ):
                        reason = "validation_early_stopping"
                        break
            if last_validation_step != step:
                _, latest = Evaluator.score(
                    model, valid, self.device, self.deadline, limit
                )
                if latest["balanced_bits_per_base"] < best:
                    best, best_step = latest["balanced_bits_per_base"], step
                    self.checkpoint(
                        directory / "best.pt",
                        model,
                        optimizer,
                        step,
                        tokens,
                        settings,
                        latest,
                    )
            self.checkpoint(
                directory / "last.pt", model, optimizer, step, tokens, settings, latest
            )
            probe = self.overfit_check(model, train, first_batch) if pilot else None
            if pilot and (step != self.settings["pilot_steps"] or best_step == 0):
                raise RuntimeError(
                    "Pilot did not complete its steps and improve held-out validation"
                )
            sampled = list(sampler.counts)
            result = {
                "status": "passed",
                "settings": settings,
                "directory": str(directory),
                "steps": step,
                "processed_target_tokens": tokens,
                "known_target_tokens": known_tokens,
                "best_step": best_step,
                "initial_validation": initial,
                "last_validation": latest,
                "best_validation_bits_per_base": best,
                "stop_reason": reason,
                "optimizer_seconds": optimizer_seconds,
                "elapsed_seconds": time.monotonic() - start,
                "training_tokens_per_second": tokens / optimizer_seconds,
                "peak_GPU_memory_bytes": torch.cuda.max_memory_allocated(),
                "parameter_counts": model.parameter_counts(),
                "frozen_cached_CNN_parameters": 28458400 if use_features else 0,
                "unique_training_pairs": len(sampled),
                "unique_training_target_copies": len(
                    {train.rows[i]["target_id"] for i in sampled}
                ),
                "unique_training_target_groups": len(
                    {train.rows[i]["target_group"] for i in sampled}
                ),
                "real_batch_overfit_check": probe,
                "feature_store": self.feature_store.statistics()
                if use_features
                else None,
                "checkpoint_sha256": sha256(directory / "best.pt"),
                "wandb_url": run_url,
                "wandb_path": run_path,
            }
            online.summary.update(
                {
                    "status": "completed",
                    "best_validation_bits_per_base": best,
                    "processed_target_tokens": tokens,
                    "checkpoint_sha256": result["checkpoint_sha256"],
                }
            )
            self.tracker.finish()
            result["elapsed_seconds_including_wandb_finish"] = time.monotonic() - start
            save_json(directory / "result.json", result)
            return result
        except BaseException as exc:
            self.checkpoint(
                directory / "interrupted.pt",
                model,
                optimizer,
                step,
                tokens,
                settings,
                latest,
            )
            save_json(
                directory / "failure.json",
                {
                    "error_type": type(exc).__name__,
                    "reason": str(exc),
                    "step": step,
                    "target_tokens": tokens,
                    "settings": settings,
                    "wandb_url": run_url,
                },
            )
            raise
        finally:
            trace.close()
            self.tracker.finish()
            del train, valid, model, optimizer
            gc.collect()
            torch.cuda.empty_cache()


class TrainingSuite:
    """Require real pilot evidence before full training; never use test scores to tune."""

    def __init__(self, config, deadline):
        self.config, self.deadline = config, deadline
        self.results = config.path_for("results")
        self.trainer = Trainer(config, deadline)

    def pilot(self):
        runs = []
        for name in ["without_CNN", "with_CNN"]:
            runs.append(
                self.trainer.run(
                    name, self.config.values["train"]["seeds"][0], pilot=True
                )
            )
        estimate = sum(
            self.config.values["train"]["target_token_budget"]
            / r["training_tokens_per_second"]
            for r in runs
        ) * len(self.config.values["train"]["seeds"])
        report = {
            "status": "passed",
            "config_sha256": sha256(self.config.path),
            "runs": runs,
            "projected_full_optimizer_hours": estimate / 3600,
            "projection_excludes_full_validation_baseline_and_test": True,
            "remaining_campaign_seconds": json.loads(
                (self.results / "campaign_budget.json").read_text()
            )["deadline_unix"]
            - time.time(),
        }
        save_json(self.results / "pilot_report.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return report

    def full(self):
        report = json.loads((self.results / "pilot_report.json").read_text())
        if report["status"] != "passed" or report["config_sha256"] != sha256(
            self.config.path
        ):
            raise RuntimeError("A current real-data pilot is required")
        plan = {
            "config_sha256": sha256(self.config.path),
            "pilot_report_sha256": sha256(self.results / "pilot_report.json"),
            "runs": [
                self.trainer.settings_report(name, seed, False)
                for name in ["with_CNN", "without_CNN"]
                for seed in self.config.values["train"]["seeds"]
            ],
        }
        save_json(self.results / "full_training_plan.json", plan)
        print(json.dumps(plan, indent=2), flush=True)
        runs = []
        for settings in plan["runs"]:
            runs.append(self.trainer.run(settings["model"], settings["seed"]))
            save_json(self.results / "full_training_results.json", runs)
        return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("stage", choices=["pilot", "full", "benchmark"])
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    config = Config(args.config)
    if not args.worker:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            str(config.path),
            args.stage,
            "--worker",
        ]
        raise SystemExit(
            CampaignBudget(config).run(
                command,
                args.stage,
                config.path_for("results") / f"{args.stage}_training.log",
            )
        )
    deadline = Deadline(float(os.environ["LTR_DEADLINE_UNIX"]))

    def terminate(_signum, _frame):
        raise BudgetExceeded("Termination requested by time supervisor")

    signal.signal(signal.SIGTERM, terminate)
    torch.set_num_threads(config.values["train"]["cpu_threads"])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Exactly one available GPU is required; no CPU training fallback"
        )
    TrainingReadiness(config).require_ready()
    deadline.check()
    suite = TrainingSuite(config, deadline)
    if args.stage == "pilot":
        suite.pilot()
    elif args.stage == "full":
        suite.full()
    else:
        benchmark = import_file(
            "fragment_final_benchmark", EXPERIMENT / "scripts/benchmark.py"
        )
        benchmark.Benchmark(config, deadline).run()


if __name__ == "__main__":
    main()

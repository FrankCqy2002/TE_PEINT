"""Validation-driven optimization with exact, restartable training state.

No token count can declare completion. The only scientific stopping rule is a
validation plateau after learning-rate reductions; wall time is a safety limit.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import time

import bootstrap
import numpy as np
import torch

from common import save_json, sha256, write_tsv
from online_tracking import tracker
from sampling import ShuffledSampler
from training import make_model
from objective import CleanSourceTrainer as Trainer
from test_reporting import PeriodicTestReporter


class PlateauController:
    """Ignore tiny fluctuations, reduce LR, then require a plateau at its floor.

    Improvements smaller than min_delta accumulate against the last meaningful
    improvement. Checkpoint selection independently retains the absolute minimum.
    Each LR reduction resets patience so the new rate receives a full trial.
    """
    def __init__(self, settings, learning_rate):
        self.settings = settings
        self.learning_rate = learning_rate
        self.anchor = None
        self.stale = 0
        self.reductions = 0
        self.converged = False

    def observe(self, score):
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation loss")
        if self.anchor is None or score < self.anchor - self.settings["minimum_improvement_bits_per_base"]:
            self.anchor, self.stale = score, 0
            return "improved"
        self.stale += 1
        floor = self.settings["minimum_learning_rate"]
        if self.learning_rate > floor * (1 + 1e-10):
            if self.stale >= self.settings["lr_plateau_validations"]:
                self.learning_rate = max(floor, self.learning_rate * self.settings["lr_reduction_factor"])
                self.stale = 0
                self.reductions += 1
                return "reduce_learning_rate"
        elif self.stale >= self.settings["final_plateau_validations"]:
            self.converged = True
            return "validation_plateau"
        return "waiting"

    def state_dict(self):
        return dict(vars(self))

    def load_state_dict(self, state):
        self.__dict__.update(state)


class RestartState:
    """Capture optimizer, sampling queue, RNGs, and controller, not just weights."""
    @staticmethod
    def weights(model):
        # Frozen weights can be reconstructed exactly from the pinned checkpoint
        # or the random-control seed; retaining another copy is unnecessary.
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("features.")}

    @classmethod
    def capture(cls, model, optimizer, sampler, controller):
        return {"state_dict": cls.weights(model), "optimizer": copy.deepcopy(optimizer.state_dict()),
                "sampler_rng": copy.deepcopy(sampler.rng.bit_generator.state),
                "sampler_queue": copy.deepcopy(sampler.queue), "sampler_counts": sampler.counts.copy(),
                "controller": copy.deepcopy(controller.state_dict()),
                "torch_cpu_rng": torch.get_rng_state(), "torch_cuda_rng": torch.cuda.get_rng_state_all(),
                "numpy_rng": np.random.get_state()}

    @staticmethod
    def restore(state, model, optimizer, sampler, controller):
        missing, unexpected = model.load_state_dict(state["state_dict"], strict=False)
        if unexpected or any(not k.startswith("features.") for k in missing):
            raise ValueError("Restart checkpoint does not match the architecture")
        optimizer.load_state_dict(state["optimizer"])
        sampler.rng.bit_generator.state = state["sampler_rng"]
        sampler.queue = copy.deepcopy(state["sampler_queue"])
        sampler.counts = state["sampler_counts"].copy()
        controller.load_state_dict(state["controller"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_cpu_rng"])
        torch.cuda.set_rng_state_all(state["torch_cuda_rng"])

    @staticmethod
    def save(path, state):
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)


class ConvergenceTrainer(Trainer):
    """Train a comparator until its predeclared validation rule is satisfied."""
    def train_to_plateau(self, variant):
        config, settings = self.config, self.settings
        output = config.results / "runs" / variant
        output.mkdir(parents=True, exist_ok=True)
        receipt_path = output / "receipt.json"
        previous = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        if previous.get("status") == "complete":
            return previous
        checkpoint = config.path_for("checkpoints") / f"{variant}.pt"
        latest = config.path_for("checkpoints") / f"{variant}_last.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        width, seed = settings["selected_width"], settings["seed"]
        model = make_model(config, width, variant, seed)
        optimizer = self.optimizer(model)
        sampler = ShuffledSampler(self.dataset, seed, settings["batch_size"], settings["length_bucket_size"])
        controller = PlateauController(settings["convergence"], settings["learning_rate"])
        interval = settings["validation_interval_tokens"]
        progress = {"steps": 0, "tokens": 0, "best": None, "best_step": 0,
                    "next_validation": interval, "history": [], "elapsed_seconds": 0.0}
        if latest.exists():
            saved = torch.load(latest, map_location="cpu", weights_only=False)
            if saved["config_sha256"] != sha256(config.path) or saved["input_sha256"] != self.dataset.hashes:
                raise ValueError("Restart inputs or configuration changed")
            RestartState.restore(saved, model, optimizer, sampler, controller)
            progress = saved["progress"]
            # Reconcile the best-weight file with the same atomic restart state.
            # A crash between writing a new best and writing last.pt must not
            # leave selection metadata pointing at a different checkpoint.
            if saved.get("best_checkpoint") is not None:
                RestartState.save(checkpoint, saved["best_checkpoint"])
                (output / "best_validation_scores.tsv").write_text(saved["best_validation_tsv"])
            # Discard trace entries after the last atomic restart checkpoint;
            # those updates will be replayed with identical random state.
            trace_path = output / "training.jsonl"
            if trace_path.exists():
                keep = [line for line in trace_path.read_text().splitlines() if json.loads(line)["step"] <= progress["steps"]]
                trace_path.write_text("\n".join(keep) + ("\n" if keep else ""))
        elif previous:
            raise RuntimeError("Interrupted run has no restart checkpoint; refusing to overwrite")
        reporter = PeriodicTestReporter(config, self.dataset, self.evaluator, output)
        reporter.initialize(progress)
        # Restore the reporting index from the same atomic checkpoint as the
        # sampler and optimizer. Any later orphan files are not committed reports.
        save_json(output / "test_reporting/history.json", progress["test_reports"])
        log = tracker(config)
        log.require_verified()
        metadata = {"name": variant, "variant": variant, "width": width, "seed": seed,
                    "parameter_counts": model.parameter_counts(), "input_sha256": self.dataset.hashes,
                    "config_sha256": sha256(config.path), "settings": config.values,
                    "initialization": "fresh_same_seed_as_original_run", "fixed_token_ceiling": None}
        run = log.start(f"converge-{variant}", metadata)
        urls = previous.get("run_urls", []) + [run.url]
        start, already_elapsed = time.monotonic(), progress["elapsed_seconds"]
        training_deadline = float(os.environ.get("LTR_TRAIN_DEADLINE_UNIX", "inf"))
        stop_reason = "validation_plateau" if controller.converged else None

        def save_restart():
            progress["elapsed_seconds"] = already_elapsed + time.monotonic() - start
            state = RestartState.capture(model, optimizer, sampler, controller)
            state.update(progress=copy.deepcopy(progress), config_sha256=sha256(config.path), input_sha256=self.dataset.hashes)
            state["best_checkpoint"] = torch.load(checkpoint, map_location="cpu", weights_only=False) if progress["best"] is not None else None
            state["best_validation_tsv"] = (output / "best_validation_scores.tsv").read_text() if progress["best"] is not None else None
            RestartState.save(latest, state)
            np.save(output / "training_draw_counts.npy", sampler.counts)
            save_json(output / "validation_history.json", progress["history"])

        def receipt(status):
            return {"status": status, **metadata, "run_url": run.url, "run_urls": urls,
                    "target_bases_seen": progress["tokens"], "steps": progress["steps"],
                    "elapsed_seconds": already_elapsed + time.monotonic() - start,
                    "best_validation_bits_per_base": progress["best"], "best_step": progress["best_step"],
                    "stop_reason": stop_reason, "convergence_established": controller.converged,
                    "convergence_definition": "predeclared_validation_plateau_at_minimum_learning_rate",
                    "controller": controller.state_dict(), "checkpoint": str(checkpoint),
                    "checkpoint_sha256": sha256(checkpoint) if checkpoint.exists() else None,
                    "restart_checkpoint": str(latest),
                    "training_pair_draws": progress["examples_seen"],
                    "epoch_equivalents": progress["examples_seen"] / reporter.epoch_draws,
                    "test_reporting_events": len(progress["test_reports"]),
                    "test_used_for_training_decisions": False,
                    "unique_training_rows_used": int((sampler.counts > 0).sum()),
                    "maximum_row_repeats": int(sampler.counts.max())}

        save_json(receipt_path, receipt("running"))
        try:
            # The initial state permits recovery even before the first validation.
            if not latest.exists():
                save_restart()
            with (output / "training.jsonl").open("a") as trace:
                while not controller.converged:
                    if time.time() + 60 >= training_deadline:
                        stop_reason = "wall_clock_safety_limit"
                        break
                    indices = sampler.next()
                    metrics = self.step(model, optimizer, self.dataset.batch("train", indices, "cuda"))
                    progress["tokens"] += metrics["target_bases"]
                    progress["steps"] += 1
                    progress["examples_seen"] += len(indices)
                    step = progress["steps"]
                    if step == 1 or step % 100 == 0:
                        item = {"step": step, "target_bases_seen": progress["tokens"],
                                "learning_rate": controller.learning_rate,
                                "elapsed_seconds": already_elapsed + time.monotonic() - start, **metrics}
                        trace.write(json.dumps(item) + "\n")
                        trace.flush()
                        log.log({f"train/{k}": v for k, v in item.items()}, step=step)
                    # Only the event flag reaches training control flow. Scores
                    # cannot enter the validation controller or best selection.
                    if reporter.maybe_report(model, progress, log):
                        save_restart()
                        save_json(receipt_path, receipt("running"))
                    if progress["tokens"] < progress["next_validation"]:
                        continue
                    rows, summary = self.evaluator.score(model, "validation")
                    score = summary["balanced_bits_per_base"]
                    evaluated_lr = controller.learning_rate
                    action = controller.observe(score)
                    for group in optimizer.param_groups:
                        group["lr"] = controller.learning_rate
                    item = {"step": step, "target_bases_seen": progress["tokens"], **summary,
                            "learning_rate": evaluated_lr, "next_learning_rate": controller.learning_rate,
                            "controller_action": action, "stale_validations": controller.stale,
                            "lr_reductions": controller.reductions}
                    progress["history"].append(item)
                    if progress["best"] is None or score < progress["best"]:
                        progress["best"], progress["best_step"] = score, step
                        state = {"state_dict": RestartState.weights(model), "width": width, "variant": variant,
                                 "seed": seed, "step": step, "target_bases_seen": progress["tokens"],
                                 "validation": summary, "checkpoint_sha256": sha256(config.path_for("checkpoint")),
                                 "config": config.values}
                        RestartState.save(checkpoint, state)
                        write_tsv(output / "best_validation_scores.tsv", rows)
                    progress["next_validation"] += interval
                    if controller.converged:
                        stop_reason = "validation_plateau"
                    save_restart()
                    save_json(receipt_path, receipt("running"))
                    log.log({f"validation/{k}": v for k, v in summary.items()} |
                            {"learning_rate": controller.learning_rate, "best_validation_bits_per_base": progress["best"],
                             "lr_reductions": controller.reductions}, step=step)
                    print(json.dumps({"variant": variant, "tokens": progress["tokens"], "validation_bits": score,
                                      "best": progress["best"], "learning_rate": controller.learning_rate,
                                      "action": action, "stale": controller.stale,
                                      "elapsed_seconds": progress["elapsed_seconds"]}), flush=True)
            save_restart()
            result = receipt("complete" if controller.converged else "budget_limited")
            save_json(receipt_path, result)
            log.run.summary.update({"status": result["status"], "stop_reason": stop_reason,
                                    "best_validation_bits_per_base": progress["best"],
                                    "convergence_established": controller.converged})
            return result
        except BaseException:
            save_restart()
            save_json(receipt_path, receipt("interrupted"))
            raise
        finally:
            log.finish()
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()

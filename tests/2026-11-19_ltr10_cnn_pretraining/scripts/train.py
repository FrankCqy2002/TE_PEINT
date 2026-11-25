"""Train either approved CNN stage with online tracking and exact restart state.

The pilot uses the same scientific path with an explicit epoch/time limit. Full
runs stop on validation only; independent test scores never enter the controller.
No training is performed merely by importing this module.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import copy
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

import torch
import yaml

from dataset import EXPERIMENT, REPO, FrozenRegionPairs, PretrainingSources, RegionCollator, sha256
sys.path.insert(0, str(EXPERIMENT / "model"))
from network import MaskedDNABackbone, MaskedPretrainingLoss, EvolutionModel, EvolutionLoss


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def capture_rng():
    """Only standard Python/Torch RNGs are used; all CUDA devices are captured."""
    return {"python": random.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])


@contextmanager
def preserve_evaluation_state(model):
    """Evaluation must not change later masks, dropout draws, or module modes."""
    rng, modes = capture_rng(), [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode
        restore_rng(rng)


class PlateauController:
    """Stop after five meaningful-improvement-free validations at any LR.

    Learning-rate reduction has its own counter: reducing LR does not reset the
    early-stopping counter. Absolute best-checkpoint selection is separate.
    """
    def __init__(self, settings, learning_rate):
        self.settings = dict(settings)
        self.learning_rate = float(learning_rate)
        self.anchor = None
        self.stale = self.lr_stale = self.reductions = 0
        self.converged = False
        if self.settings.get("require_minimum_learning_rate_before_stopping", False):
            raise ValueError("This run uses the approved early stop at any learning rate")
        if self.settings["early_stopping_patience"] < 1 or self.settings["lr_plateau_validations"] < 1:
            raise ValueError("Positive validation patience is required")

    def observe(self, score):
        score = float(score)
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation score")
        if self.anchor is None or score < self.anchor - self.settings["minimum_improvement_bits_per_base"]:
            self.anchor, self.stale, self.lr_stale = score, 0, 0
            return "improved"
        self.stale += 1
        self.lr_stale += 1
        if self.stale >= self.settings["early_stopping_patience"]:
            self.converged = True
            return "validation_plateau"
        floor = self.settings["minimum_learning_rate"]
        if self.lr_stale >= self.settings["lr_plateau_validations"] and self.learning_rate > floor:
            self.learning_rate = max(floor, self.learning_rate * self.settings["lr_reduction_factor"])
            self.lr_stale = 0
            self.reductions += 1
            return "reduce_learning_rate"
        return "waiting"

    def state_dict(self):
        return copy.deepcopy(vars(self))

    def load_state_dict(self, state):
        if state["settings"] != self.settings:
            raise ValueError("Restart stopping policy changed")
        self.__dict__.update(copy.deepcopy(state))


class EpochSampler:
    """Ordinary shuffled rows, with a saved permutation and committed cursor."""
    def __init__(self, size, batch_size, seed):
        self.size, self.batch_size = int(size), int(batch_size)
        if self.size < 1 or self.batch_size < 1:
            raise ValueError("Positive dataset and batch sizes are required")
        self.generator = torch.Generator().manual_seed(int(seed))
        self.epoch, self.cursor = 0, 0
        self.permutation = torch.randperm(self.size, generator=self.generator).tolist()

    def next_indices(self):
        if self.cursor == self.size:
            return None
        return self.permutation[self.cursor:min(self.cursor + self.batch_size, self.size)]

    def commit(self, batch_size):
        expected = len(self.next_indices() or [])
        if batch_size != expected or expected == 0:
            raise ValueError("Only the current complete batch may advance the sampler")
        self.cursor += batch_size

    def start_next_epoch(self):
        if self.cursor != self.size:
            raise ValueError("Cannot reshuffle an unfinished epoch")
        self.epoch += 1
        self.cursor = 0
        self.permutation = torch.randperm(self.size, generator=self.generator).tolist()

    def state_dict(self):
        return {"size": self.size, "batch_size": self.batch_size, "epoch": self.epoch,
                "cursor": self.cursor, "permutation": list(self.permutation),
                "generator_state": self.generator.get_state()}

    def load_state_dict(self, state):
        if state["size"] != self.size or state["batch_size"] != self.batch_size:
            raise ValueError("Restart sampler dimensions changed")
        if sorted(state["permutation"]) != list(range(self.size)) or not 0 <= state["cursor"] <= self.size:
            raise ValueError("Corrupt restart permutation/cursor")
        self.epoch, self.cursor = state["epoch"], state["cursor"]
        self.permutation = list(state["permutation"])
        self.generator.set_state(state["generator_state"].cpu())


class MetricAccumulator:
    """Accumulate totals, preserving unequal batch lengths and DNA denominators."""
    def __init__(self, stage):
        if stage not in ("pretraining", "evolution"):
            raise ValueError("Unknown stage")
        self.stage = stage
        self.examples = 0
        self.weighted_loss = 0.0
        self.totals = {}

    def update(self, stats, batch_size, loss):
        loss = float(torch.as_tensor(loss).detach().cpu())
        if batch_size < 1 or not math.isfinite(loss):
            raise FloatingPointError("Invalid batch count/loss")
        keys = (("masked_nll", "masked_bases", "boundary_nll", "boundary_tokens")
                if self.stage == "pretraining" else ("joint_bits", "bases"))
        values = {key: float(torch.as_tensor(stats[key]).detach().double().sum().cpu()) for key in keys}
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise FloatingPointError("Invalid metric total")
        self.examples += batch_size
        self.weighted_loss += loss * batch_size
        for key, value in values.items():
            self.totals[key] = self.totals.get(key, 0.0) + value

    def summary(self):
        if not self.examples:
            return {"examples": 0}
        result = {"examples": self.examples, "loss_mean": self.weighted_loss / self.examples, **self.totals}
        if self.stage == "pretraining":
            if result["masked_bases"] <= 0:
                raise ValueError("Masked-DNA metric needs at least one masked DNA base")
            result["masked_bpb"] = result["masked_nll"] / (result["masked_bases"] * math.log(2))
            result["boundary_bits_per_token"] = result["boundary_nll"] / (result["boundary_tokens"] * math.log(2))
        else:
            if result["bases"] <= 0:
                raise ValueError("Joint metric needs observed target DNA bases")
            result["joint_bpb"] = result["joint_bits"] / result["bases"]
        return result

    def state_dict(self):
        return copy.deepcopy(vars(self))

    def load_state_dict(self, state):
        if state["stage"] != self.stage:
            raise ValueError("Metric stage changed")
        self.__dict__.update(copy.deepcopy(state))


class StopRequested(Exception):
    pass


class TimeLimitReached(Exception):
    pass


class StageTrainer:
    """One stage, one optimizer, one validation-only stopping controller."""
    def __init__(self, config_path, stage, output, *, pretrained=None, resume=None,
                 device="cuda", max_epochs=None, max_seconds=None):
        self.config_path = Path(config_path).resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        self.settings = self.config["training"]
        self.stage, self.output = stage, Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        if stage not in ("pretraining", "evolution"):
            raise ValueError("Unknown stage")
        if not self.settings[f"{stage}_run_authorized"]:
            raise RuntimeError(f"{stage} training is not authorized in configuration")
        if self.settings["sampling"] != "ordinary_shuffle_without_replacement" or self.settings.get("drop_last", False):
            raise ValueError("Expected ordinary shuffled complete epochs")
        self.resume_path = Path(resume).resolve() if resume else None
        if not resume and ((self.output / "last.pt").exists() or (self.output / "status.json").exists()):
            raise RuntimeError("Output already contains a run; use an explicit --resume or a new directory")
        self.max_epochs, self.max_seconds = max_epochs, max_seconds
        if max_epochs is not None and max_epochs < 1 or max_seconds is not None and max_seconds <= 0:
            raise ValueError("Pilot limits must be positive")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; refusing an unintended CPU training run")
        torch.set_num_threads(int(self.settings.get("cpu_threads", 4)))
        seed = int(self.settings["seed"])
        random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.data = FrozenRegionPairs(self.config)
        self.input_hashes = dict(self.data.input_hashes)
        self.sources = PretrainingSources(self.data, self.config) if stage == "pretraining" else None
        self.dataset = self.sources if self.sources is not None else self.data
        self.collate = self.sources.collator("train") if self.sources else RegionCollator()
        self.pretrained_path = Path(pretrained).resolve() if pretrained else None
        self.pretrained_sha256 = None
        if stage == "pretraining":
            if pretrained is not None:
                raise ValueError("Pretraining must initialize fresh, without a pretrained argument")
            self.model = MaskedDNABackbone(self.config["model"])
            self.objective = MaskedPretrainingLoss()
            learning = self.config["pretraining"]
        else:
            if not self.pretrained_path:
                raise ValueError("Evolution requires a genuine stage-1 --pretrained checkpoint")
            self.pretrained_sha256 = sha256(self.pretrained_path)
            checkpoint = torch.load(self.pretrained_path, map_location="cpu", weights_only=True)
            if checkpoint.get("input_hashes") != self.input_hashes:
                raise ValueError("Pretraining checkpoint has different dataset/split provenance")
            if checkpoint.get("config_sha256") != sha256(self.config_path):
                raise ValueError("Pretraining checkpoint configuration differs from this workflow")
            backbone = MaskedDNABackbone.from_pretrained(self.pretrained_path, self.config["model"])
            self.model = EvolutionModel(backbone, self.config)
            self.objective = EvolutionLoss(self.config["loss"]["source_reconstruction_weight"])
            learning = self.settings
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                          lr=learning["learning_rate"], weight_decay=learning["weight_decay"])
        self.controller = PlateauController(self.settings["convergence"], learning["learning_rate"])
        self.sampler = EpochSampler(len(self.dataset.folds["train"]), self.settings["batch_size"], seed)
        self.epoch_metrics = MetricAccumulator(stage)
        self.progress = {"steps": 0, "examples_seen": 0, "completed_epochs": 0,
                         "best_score": None, "best_epoch": None, "best_step": None,
                         "elapsed_seconds": 0.0, "validation_history": [], "test_history": [],
                         "event_index": 0, "initial_validation": None, "wandb_run_id": None, "run_url": None,
                         "epoch_training_seconds": 0.0, "pending_test": None}
        self.best_checkpoint = None
        self.source_hashes = {str(p.relative_to(REPO)): sha256(p) for p in
                              [Path(__file__).resolve(), EXPERIMENT / "model/network.py",
                               EXPERIMENT / "scripts/dataset.py", EXPERIMENT / "scripts/tracking.py",
                               REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py"]}
        if stage == "evolution" and checkpoint.get("source_hashes") != self.source_hashes:
            raise ValueError("Pretraining checkpoint code provenance differs from this workflow")
        self.config_sha256 = sha256(self.config_path)
        self.stop_requested = False
        self.started = None
        self.prior_elapsed = 0.0
        self.tracker = None
        self.resume_rng = None
        if self.resume_path:
            self._restore()

    def autocast(self):
        precision = self.settings.get("precision", "bfloat16")
        if precision not in ("bfloat16", "float32"):
            raise ValueError("Supported training precision is bfloat16 or float32")
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.device.type == "cuda" and precision == "bfloat16" else nullcontext()

    def _move(self, batch):
        return {k: v.to(self.device) for k, v in batch.items()}

    def _check_stop(self):
        if self.stop_requested:
            raise StopRequested("Signal requested a graceful checkpoint and stop")
        if self.max_seconds is not None and self.started is not None and time.monotonic() - self.started >= self.max_seconds:
            raise TimeLimitReached("Pilot wall-clock limit reached")

    def _weights(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def _base_checkpoint(self):
        result = {"schema": "ltr10_two_stage_training_v1", "stage": self.stage,
                  "model_state_dict": self._weights(), "model_settings": self.model.settings if self.stage == "pretraining" else self.config["model"],
                  "config_sha256": self.config_sha256, "input_hashes": self.input_hashes,
                  "source_hashes": self.source_hashes, "pretrained_sha256": self.pretrained_sha256,
                  "steps": self.progress["steps"], "completed_epochs": self.progress["completed_epochs"]}
        if self.stage == "pretraining":
            result["pretraining_receipt"] = {"stage": "masked_source_pretraining", "optimizer_steps": self.progress["steps"],
                                             "corpus": "original_training_source_intervals_only",
                                             "boundary_tokens_visible_and_supervised": True,
                                             "input_hashes": self.input_hashes, "config_sha256": self.config_sha256}
        return result

    def _elapsed(self):
        return self.prior_elapsed + (time.monotonic() - self.started if self.started is not None else 0)

    def save_restart(self):
        self.progress["elapsed_seconds"] = self._elapsed()
        checkpoint = self._base_checkpoint()
        checkpoint.update(optimizer_state_dict=copy.deepcopy(self.optimizer.state_dict()),
                          controller=self.controller.state_dict(), sampler=self.sampler.state_dict(),
                          epoch_metrics=self.epoch_metrics.state_dict(), progress=copy.deepcopy(self.progress),
                          rng=capture_rng(), best_checkpoint=self.best_checkpoint)
        atomic_checkpoint(self.output / "last.pt", checkpoint)

    def _restore(self):
        checkpoint = torch.load(self.resume_path, map_location="cpu", weights_only=True)
        for key, expected in [("stage", self.stage), ("config_sha256", self.config_sha256),
                              ("input_hashes", self.input_hashes), ("source_hashes", self.source_hashes),
                              ("pretrained_sha256", self.pretrained_sha256)]:
            if checkpoint.get(key) != expected:
                raise ValueError(f"Restart provenance mismatch: {key}")
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.controller.load_state_dict(checkpoint["controller"])
        self.sampler.load_state_dict(checkpoint["sampler"])
        self.epoch_metrics.load_state_dict(checkpoint["epoch_metrics"])
        self.progress = checkpoint["progress"]
        self.prior_elapsed = self.progress["elapsed_seconds"]
        self.best_checkpoint = checkpoint["best_checkpoint"]
        self.resume_rng = checkpoint["rng"]
        if self.best_checkpoint is not None:
            atomic_checkpoint(self.output / "best.pt", self.best_checkpoint)
        trace = self.output / "metrics.jsonl"
        if trace.exists():
            kept = [line for line in trace.read_text().splitlines()
                    if json.loads(line)["event_index"] <= self.progress["event_index"]]
            trace.write_text("\n".join(kept) + ("\n" if kept else ""))

    def status(self, state, reason=None):
        value = {"status": state, "stage": self.stage, "reason": reason,
                 "updated_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                 "steps": self.progress["steps"], "examples_seen": self.progress["examples_seen"],
                 "epoch_equivalents": self.progress["examples_seen"] / self.sampler.size,
                 "completed_epochs": self.progress["completed_epochs"], "elapsed_seconds": self._elapsed(),
                 "best_validation_score": self.progress["best_score"], "best_epoch": self.progress["best_epoch"],
                 "initial_validation": self.progress["initial_validation"], "controller": self.controller.state_dict(),
                 "latest_validation": self.progress["validation_history"][-1] if self.progress["validation_history"] else None,
                 "parameter_counts": self.model.parameter_counts(), "device": str(self.device),
                 "precision": self.settings.get("precision", "bfloat16") if self.device.type == "cuda" else "float32",
                 "run_url": self.progress["run_url"], "config_sha256": self.config_sha256,
                 "input_hashes": self.input_hashes, "source_hashes": self.source_hashes,
                 "pretrained_sha256": self.pretrained_sha256, "test_used_for_training_decisions": False,
                 "test_history": self.progress["test_history"], "convergence_established": self.controller.converged,
                 "pending_test": self.progress["pending_test"],
                 "last_checkpoint": str(self.output / "last.pt"), "best_checkpoint": str(self.output / "best.pt")}
        atomic_json(self.output / "status.json", value)
        return value

    def record(self, event, values):
        self.progress["event_index"] += 1
        row = {"event_index": self.progress["event_index"], "event": event,
               "step": self.progress["steps"], "epoch": self.progress["completed_epochs"],
               "elapsed_seconds": self._elapsed(), **values}
        with (self.output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        if self.tracker is not None:
            scalars = {f"{event}/{k}": v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            self.tracker.log(scalars, step=self.progress["steps"])
        print(json.dumps(row, allow_nan=False), flush=True)

    def evaluate(self, fold, *, scores_path=None):
        if fold == "test" and self.stage == "pretraining":
            raise ValueError("Pretraining must never evaluate test DNA")
        dataset = self.dataset.folds[fold]
        collate = self.sources.collator(fold) if self.sources else RegionCollator()
        totals, rows = MetricAccumulator(self.stage), []
        with preserve_evaluation_state(self.model), torch.inference_mode():
            for start in range(0, len(dataset), self.settings["batch_size"]):
                self._check_stop()
                examples = [dataset[i] for i in range(start, min(start + self.settings["batch_size"], len(dataset)))]
                batch = self._move(collate(examples))
                with self.autocast():
                    outputs = self.model(batch["source"], batch["hidden"]) if self.sources else self.model(batch, mask_source=False)
                    loss, stats = self.objective(outputs, batch)
                if not self.sources:
                    stats = EvolutionLoss.score_rows(outputs, batch)
                    if scores_path is not None:
                        bits, bases = stats["joint_bits"].cpu().tolist(), stats["bases"].cpu().tolist()
                        for example, nll, count in zip(examples, bits, bases):
                            rows.append({"pair_id": example.pair_id, "direction": example.direction,
                                         "source_id": example.source_id, "target_id": example.target_id,
                                         "distance": example.distance, "joint_bits": nll,
                                         "target_DNA_bases": count, "joint_bpb": nll / count})
                totals.update(stats, len(examples), loss)
        if scores_path is not None:
            path = Path(scores_path)
            temporary = path.with_suffix(path.suffix + ".tmp")
            with temporary.open("w") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(path)
        return totals.summary()

    def independent_test(self, final=False):
        """Record test results without passing their values to training decisions."""
        if self.stage != "evolution" or self.max_epochs is not None:
            return
        name = "test_best" if final else f"test_epoch_{self.progress['completed_epochs']:04d}"
        current = None
        finished = False
        # A signal during scoring must not silently drop a scheduled report on
        # resume. Scores themselves still never affect optimization decisions.
        self.progress["pending_test"] = {"final": final, "name": name}
        self.save_restart()
        try:
            if final:
                current = self._weights()
                self.model.load_state_dict(self.best_checkpoint["model_state_dict"], strict=True)
            result = self.evaluate("test", scores_path=self.output / f"{name}.tsv")
            result.update(status="passed", name=name, checkpoint="best_validation" if final else "current",
                          epoch=self.progress["completed_epochs"], step=self.progress["steps"],
                          selected_checkpoint_step=self.progress["best_step"] if final else self.progress["steps"],
                          test_used_for_training_decisions=False)
            atomic_json(self.output / f"{name}.json", result)
            self.progress["test_history"].append(result)
            self.record("independent_test", {"joint_bpb": result["joint_bpb"], "examples": result["examples"]})
            finished = True
        except (StopRequested, TimeLimitReached, KeyboardInterrupt):
            raise
        except Exception as exc:
            result = {"status": "failed", "name": name, "error_type": type(exc).__name__,
                      "epoch": self.progress["completed_epochs"], "test_used_for_training_decisions": False}
            atomic_json(self.output / f"{name}.json", result)
            self.progress["test_history"].append(result)
            finished = True
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        finally:
            if current is not None:
                self.model.load_state_dict(current, strict=True)
            if finished:
                self.progress["pending_test"] = None
                self.save_restart()

    def run(self):
        from tracking import TrainingTracker
        self.started = time.monotonic()
        self.tracker = TrainingTracker(self.config["wandb"], self.output / "tracking")
        self.tracker.require_verified()
        # Tracking initialization must not change the controlled training RNGs.
        rng = self.resume_rng or capture_rng()
        run = self.tracker.start(f"cnn-{self.output.parent.name}-{self.stage}",
                                 {"stage": self.stage, "settings": self.config, "config_sha256": self.config_sha256,
                                  "input_hashes": self.input_hashes, "source_hashes": self.source_hashes,
                                  "parameter_counts": self.model.parameter_counts(), "pilot": self.max_epochs is not None},
                                 resume_id=self.progress["wandb_run_id"])
        self.progress["wandb_run_id"], self.progress["run_url"] = run.id, run.url
        restore_rng(rng)
        prior_handlers = {}
        for signum in (signal.SIGTERM, signal.SIGINT):
            prior_handlers[signum] = signal.signal(signum, lambda *_: setattr(self, "stop_requested", True))
        self.model.train()
        self.status("running")
        self.save_restart()
        exit_code, terminal = 0, "running"
        try:
            if self.progress["initial_validation"] is None:
                initial = self.evaluate("validation")
                self.progress["initial_validation"] = initial
                self.record("initial_validation", initial)
                self.save_restart()
            if self.progress["pending_test"] is not None:
                self.independent_test(final=self.progress["pending_test"]["final"])
            while not self.controller.converged:
                self._check_stop()
                if self.max_epochs is not None and self.progress["completed_epochs"] >= self.max_epochs:
                    terminal = "pilot_complete"
                    break
                # A completed epoch is validated before any next permutation is
                # drawn. This makes a mid-validation interruption replayable.
                indices = self.sampler.next_indices()
                if indices is None:
                    validation = self.evaluate("validation")
                    score = validation["masked_bpb" if self.sources else "joint_bpb"]
                    action = self.controller.observe(score)
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.controller.learning_rate
                    self.progress["completed_epochs"] = self.sampler.epoch + 1
                    train_summary = self.epoch_metrics.summary()
                    self.progress["validation_history"].append({"epoch": self.progress["completed_epochs"],
                                                                 "step": self.progress["steps"], **validation, "action": action,
                                                                 "train_seconds": self.progress["epoch_training_seconds"]})
                    if self.progress["best_score"] is None or score < self.progress["best_score"]:
                        self.progress.update(best_score=score, best_epoch=self.progress["completed_epochs"], best_step=self.progress["steps"])
                        self.best_checkpoint = self._base_checkpoint()
                        self.best_checkpoint["validation"] = validation
                        atomic_checkpoint(self.output / "best.pt", self.best_checkpoint)
                    self.record("epoch_train", {**train_summary, "train_seconds": self.progress["epoch_training_seconds"]})
                    self.record("validation", {**validation, "learning_rate": self.controller.learning_rate,
                                               "stale_validations": self.controller.stale, "action": action})
                    self.sampler.start_next_epoch()
                    self.epoch_metrics = MetricAccumulator(self.stage)
                    self.progress["epoch_training_seconds"] = 0.0
                    self.save_restart()
                    self.status("running")
                    interval = self.config["evaluation"]["independent_test_interval_epochs"]
                    if self.stage == "evolution" and self.progress["completed_epochs"] % interval == 0:
                        self.independent_test()
                        self.save_restart()
                    continue
                batch_started = time.monotonic()
                examples = [self.dataset.folds["train"][i] for i in indices]
                batch = self._move(self.collate(examples))
                self.optimizer.zero_grad(set_to_none=True)
                with self.autocast():
                    outputs = self.model(batch["source"], batch["hidden"]) if self.sources else self.model(batch, mask_source=True)
                    loss, stats = self.objective(outputs, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], self.settings["clip_norm"], error_if_nonfinite=True)
                self.optimizer.step()
                self.sampler.commit(len(indices))
                self.progress["steps"] += 1
                self.progress["examples_seen"] += len(indices)
                if not self.sources:
                    with torch.no_grad():
                        stats = EvolutionLoss.score_rows(outputs, batch)
                self.epoch_metrics.update(stats, len(indices), loss)
                self.progress["epoch_training_seconds"] += time.monotonic() - batch_started
                if self.progress["steps"] == 1 or self.progress["steps"] % self.settings.get("progress_interval_steps", 100) == 0:
                    self.record("train", {**self.epoch_metrics.summary(), "gradient_norm": float(norm.detach().cpu()),
                                          "learning_rate": self.controller.learning_rate,
                                          "epoch_equivalents": self.progress["examples_seen"] / self.sampler.size})
                    self.status("running")
                if self.progress["steps"] % self.settings.get("checkpoint_interval_steps", 100) == 0:
                    self.save_restart()
            if self.controller.converged:
                terminal = "converged"
                completed_final = any(item.get("name") == "test_best" and item.get("status") == "passed"
                                      and item.get("selected_checkpoint_step") == self.progress["best_step"]
                                      for item in self.progress["test_history"])
                if not completed_final:
                    self.independent_test(final=True)
            self.data.verify_unchanged()
            self.save_restart()
            result = self.status(terminal)
            self.tracker.run.summary.update({"status": terminal, "best_validation_score": self.progress["best_score"],
                                             "epochs": self.progress["completed_epochs"], "convergence_established": self.controller.converged})
            return result
        except (StopRequested, KeyboardInterrupt):
            exit_code = 130
            self.save_restart()
            return self.status("interrupted", "explicit_stop_no_automatic_resume")
        except TimeLimitReached:
            exit_code = 2
            self.save_restart()
            return self.status("budget_limited", "pilot_wall_clock_limit")
        except BaseException as exc:
            exit_code = 1
            # Keep the most recent committed periodic checkpoint. A failed
            # optimizer kernel cannot safely be described as an atomic update.
            self.status("failed", type(exc).__name__)
            raise
        finally:
            for signum, handler in prior_handlers.items():
                signal.signal(signum, handler)
            self.tracker.finish(exit_code=exit_code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/workflow.yaml")
    parser.add_argument("--stage", choices=["pretraining", "evolution"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    trainer = StageTrainer(args.config, args.stage, args.output, pretrained=args.pretrained,
                           resume=args.resume, device=args.device, max_epochs=args.max_epochs,
                           max_seconds=args.max_seconds)
    result = trainer.run()
    print(json.dumps({k: result[k] for k in ["status", "stage", "steps", "completed_epochs", "best_validation_score", "run_url"]}), flush=True)
    return 0 if result["status"] in ("converged", "pilot_complete") else 130 if result["status"] == "interrupted" else 2


if __name__ == "__main__":
    raise SystemExit(main())

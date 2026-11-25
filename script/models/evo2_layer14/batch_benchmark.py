"""Measure larger physical batches without changing the training configuration.

Every batch size sees the same balanced training draws in each round. Buckets
still contain 64 draws, as in training; only their division into batches changes.
Both encoder-only inference and complete disposable optimizer steps are timed.
These timings do not compare learning quality or establish a convergence time.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

import bootstrap
from bootstrap import EXPERIMENT, REPO
from common import Config, Deadline, import_file, save_json, sha256, write_tsv
from dataset import BranchDataset
from online_tracking import tracker
from training import Trainer, setup

network = import_file("evo2_capacity_network", EXPERIMENT / "model/network.py")


class BatchCapacityBenchmark:
    """Keep architecture, data, precision, masking, and optimizer settings fixed."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.settings = yaml.safe_load(self.path.read_text())
        self.config = Config(REPO / self.settings["workflow"])
        self.original_results = self.config.results
        self.config.values = copy.deepcopy(self.config.values)
        self.config.values["paths"]["results"] = self.settings["results"]
        self.config.values["wandb"]["group"] = "ltr10-evo2-batch-capacity"
        self.deadline = Deadline()

    @staticmethod
    def gpu_state():
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=20)
        total, used, free, utilization = map(int, result.stdout.splitlines()[0].split(","))
        return dict(total_mib=total, used_mib=used, free_mib=free, utilization_percent=utilization)

    def verify_prerequisites(self):
        """Reuse the passed implementation only when its recorded files match."""
        for name in ["implementation_checks.json", "padding_benchmark.json"]:
            receipt = json.loads((self.original_results / name).read_text())
            if receipt["status"] != "passed":
                raise RuntimeError(f"Prerequisite did not pass: {name}")
            recorded = receipt["source_sha256"]
            # Padding was profiled before a pilot-only prerequisite guard was
            # added. Require its actual encoder/config/profiler to match; the
            # later implementation receipt checks every recorded source file.
            if name == "padding_benchmark.json":
                needed = [EXPERIMENT / "model/evo2_encoder.py", self.config.path,
                          EXPERIMENT / "scripts/padding_benchmark.py"]
                recorded = {str(path): recorded[str(path)] for path in needed}
            for path, digest in recorded.items():
                if sha256(path) != digest:
                    raise RuntimeError(f"Verified implementation changed: {path}")
        return {name: sha256(self.original_results / name)
                for name in ["implementation_checks.json", "padding_benchmark.json"]}

    def make_plan(self, dataset):
        """Choose inputs before timing, with no validation/test/model-score access."""
        rng = np.random.default_rng(self.settings["seed"])
        count = self.settings["examples_per_round"]
        bucket = self.config.values["train"]["length_bucket_size"]
        assert count % bucket == 0
        plan = []
        for _ in range(self.settings["rounds"]):
            indices = rng.choice(len(dataset.rows["train"]), count,
                                 p=dataset.weights["train"]).tolist()
            ordered = []
            for offset in range(0, count, bucket):
                ordered.extend(sorted(indices[offset:offset + bucket], key=lambda i: max(
                    len(dataset.examples["train"][i].source), len(dataset.examples["train"][i].target))))
            plan.append(ordered)
        return plan

    def trial(self, features, dataset, indices, batch_size, mode, kind, round_index):
        """Measure one candidate; release all temporary tensors even after OOM.

        Larger optimizer batches intentionally have fewer updates for the same
        number of examples. No candidate's disposable weights are saved/reused.
        Encoder-only masks are generated per example before batching, so a larger
        physical batch does not change which letters are hidden in that timing.
        """
        self.deadline.check()
        model = optimizer = batch = output = None
        try:
            torch.manual_seed(self.settings["seed"])
            if mode == "training":
                model = network.EvoObservedDNAModel(
                    self.config.values["model"], self.config.path_for("checkpoint"), features=features).cuda()
                trainer = Trainer(self.config, dataset)
                optimizer = trainer.optimizer(model)
                assert not any(p.requires_grad for p in features.parameters())
                frozen_ids = {id(p) for p in features.parameters()}
                assert not any(id(p) in frozen_ids for group in optimizer.param_groups for p in group["params"])

            batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
            # CPU mask plans are shared across batch sizes; right padding gets no mask.
            rng = np.random.default_rng(self.settings["seed"] + max(0, round_index))
            masks = [rng.random(len(dataset.examples["train"][i].source)) <
                     self.config.values["model"]["source_mask_probability"] for i in indices]

            def execute(rows, offset):
                batch = dataset.batch("train", rows, "cuda")
                if mode == "training":
                    metrics = trainer.step(model, optimizer, batch)
                    return metrics["loss"]
                hidden = torch.zeros_like(batch["source"], dtype=torch.bool)
                for j in range(len(rows)):
                    mask = masks[offset + j]
                    hidden[j, :len(mask)] = torch.as_tensor(mask, device="cuda")
                output = features(batch["source"], hidden)
                # Same wrapper as training: finite and padding exclusion checks
                # are already enforced by the verified feature implementation.
                return None

            for _ in range(self.settings["warmup_steps"]):
                execute(batches[0], 0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tick = time.monotonic()
            losses = []
            for i, rows in enumerate(batches):
                self.deadline.check()
                loss = execute(rows, i * batch_size)
                if loss is not None:
                    losses.append(loss)
            torch.cuda.synchronize()
            seconds = time.monotonic() - tick
            assert not any(p.grad is not None for p in features.parameters())
            source_bases = sum(len(dataset.examples["train"][i].source) for i in indices)
            target_bases = sum(len(dataset.examples["train"][i].target) for i in indices)
            padded = sum(len(rows) * max(len(dataset.examples["train"][i].source) for i in rows)
                         for rows in batches)
            return {"status": "passed", "mode": mode, "kind": kind, "round": round_index,
                    "batch_size": batch_size, "examples": len(indices), "steps": len(batches),
                    "seconds": seconds, "examples_per_second": len(indices) / seconds,
                    "source_bases": source_bases, "target_bases": target_bases,
                    "target_bases_per_second": target_bases / seconds,
                    "padded_source_bases": padded,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "mean_disposable_training_loss": float(np.mean(losses)) if losses else None}
        except torch.cuda.OutOfMemoryError:
            return {"status": "out_of_memory", "mode": mode, "kind": kind,
                    "round": round_index, "batch_size": batch_size}
        finally:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            del model, optimizer, batch, output
            gc.collect()
            torch.cuda.empty_cache()

    def run(self):
        started = time.monotonic()
        output = self.config.results
        if (output / "benchmark.json").exists():
            raise RuntimeError("Completed benchmark exists; use a new configured results directory")
        prerequisites = self.verify_prerequisites()
        paths = [*EXPERIMENT.glob("scripts/*.py"), *EXPERIMENT.glob("model/*.py"), self.path, self.config.path]
        hashes = {str(path): sha256(path) for path in paths}
        gpu_before = self.gpu_state()
        if gpu_before["free_mib"] < self.settings["minimum_free_mib_before_loading"]:
            raise RuntimeError("Insufficient free GPU memory for capacity benchmark")
        log = tracker(self.config)
        if not log.preflight().get("online_verified"):
            raise RuntimeError("Online W&B preflight failed before any optimizer step")
        dataset = BranchDataset(self.config)
        setup(self.config, self.settings["seed"])
        features = network.encoder.FrozenEvo2Features(
            self.config.values["model"]["evo2"], self.config.path_for("checkpoint")).cuda()
        plan = self.make_plan(dataset)
        sizes = self.settings["batch_sizes"]
        longest_source = max(range(len(dataset.examples["train"])), key=lambda i: len(dataset.examples["train"][i].source))
        longest_target = max(range(len(dataset.examples["train"])), key=lambda i: len(dataset.examples["train"][i].target))
        manifest = {"settings": self.settings, "workflow_settings": self.config.values,
                    "input_sha256": dataset.hashes, "source_sha256": hashes,
                    "prerequisite_sha256": prerequisites, "gpu_before": gpu_before,
                    "train_indices_by_round": plan, "stress_train_indices": [longest_source, longest_target],
                    "validation_used": False, "test_used": False, "full_training_started": False,
                    "training_batch_size_changed": False, "weights_saved": False}
        save_json(output / "plan.json", manifest)
        run = log.start("evo2-batch-capacity-disposable", {k: v for k, v in manifest.items()
                                                       if k not in {"train_indices_by_round", "stress_train_indices"}})
        rows, eligible = [], []
        try:
            # Probe the worst-length inputs first, ascending in size. Stop trying
            # larger batches after a failure; do not interrupt another GPU job.
            for size in sizes:
                indices = ([longest_source, longest_target] * ((size + 1) // 2))[:size]
                indices *= self.settings["stress_steps"]
                for mode in ["encoder", "training"]:
                    row = self.trial(features, dataset, indices, size, mode, "maximum_length", -1)
                    rows.append(row)
                    save_json(output / "progress.json", rows)
                    print(json.dumps(row), flush=True)
                    if row["status"] != "passed":
                        break
                if rows[-1]["status"] != "passed":
                    break
                eligible.append(size)
            for round_index, indices in enumerate(plan):
                # Randomized candidate order and alternating phase order reduce
                # temporal bias from other processes sharing this GPU.
                order = np.random.default_rng(self.settings["seed"] + round_index).permutation(eligible).tolist()
                modes = ["encoder", "training"][::1 if round_index % 2 == 0 else -1]
                for size in order:
                    for mode in modes:
                        row = self.trial(features, dataset, indices, size, mode, "balanced", round_index)
                        rows.append(row)
                        save_json(output / "progress.json", rows)
                        print(json.dumps(row), flush=True)
                        if row["status"] == "passed":
                            log.log({f"{mode}/batch_size": size, f"{mode}/round": round_index,
                                     f"{mode}/target_bases_per_second": row["target_bases_per_second"],
                                     f"{mode}/peak_allocated_gib": row["peak_allocated_gib"]}, step=len(rows))
            summaries = []
            for size in eligible:
                for mode in ["encoder", "training"]:
                    measured = [r for r in rows if r["batch_size"] == size and r["mode"] == mode
                                and r["kind"] == "balanced" and r["status"] == "passed"]
                    if len(measured) != self.settings["rounds"]:
                        continue
                    stress = next(r for r in rows if r["batch_size"] == size and r["mode"] == mode
                                  and r["kind"] == "maximum_length")
                    seconds = sum(r["seconds"] for r in measured)
                    summaries.append({"batch_size": size, "mode": mode, "seconds": seconds,
                                      "examples": sum(r["examples"] for r in measured),
                                      "target_bases_per_second": sum(r["target_bases"] for r in measured) / seconds,
                                      "source_padding_fraction": 1 - sum(r["source_bases"] for r in measured) /
                                          sum(r["padded_source_bases"] for r in measured),
                                      "peak_balanced_allocated_gib": max(r["peak_allocated_gib"] for r in measured),
                                      "peak_stress_allocated_gib": stress["peak_allocated_gib"],
                                      "peak_stress_reserved_gib": stress["peak_reserved_gib"]})
            assert hashes == {str(path): sha256(path) for path in paths}, "Implementation changed during profiling"
            result = {**manifest, "status": "complete", "run_url": run.url, "run_path": run.path,
                      "elapsed_seconds": time.monotonic() - started,
                      "eligible_batch_sizes": eligible, "summaries": summaries,
                      "gpu_after": self.gpu_state(), "rows": rows,
                      "caveat": "Shared-GPU timing and capacity; disposable optimizer steps measure speed, not convergence or accuracy."}
            save_json(output / "benchmark.json", result)
            write_tsv(output / "summary.tsv", summaries)
            log.run.summary.update({"status": "complete", "eligible_batch_sizes": eligible,
                                    "full_training_started": False, "training_batch_size_changed": False})
            return result
        finally:
            log.finish()

    def launch(self):
        """Bound the whole profiling worker, including online tracking, to 25 min."""
        output = self.config.results
        output.mkdir(parents=True, exist_ok=True)
        if (output / "benchmark.json").exists():
            raise RuntimeError("Completed benchmark exists; choose a new results directory")
        environment = os.environ.copy()
        deadline = time.time() + 60 * self.settings["watchdog_minutes"]
        environment.update(LTR_DEADLINE_UNIX=str(deadline), OMP_NUM_THREADS="4",
                           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
        command = [sys.executable, str(Path(__file__).resolve()), "--config", str(self.path), "--worker"]
        with (output / "benchmark.log").open("a") as handle:
            process = subprocess.Popen(command, cwd=REPO, env=environment, stdout=handle,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            receipt = {"status": "running", "pid": process.pid, "command": command, "deadline_unix": deadline}
            save_json(output / "stage.json", receipt)
            print(json.dumps(receipt), flush=True)
            try:
                process.wait(timeout=max(1, deadline - time.time() - 10))
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                receipt["timeout_or_interruption"] = True
            receipt.update(status="complete" if process.returncode == 0 else "failed", exit_code=process.returncode)
            save_json(output / "stage.json", receipt)
        return process.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/batch_benchmark.yaml")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    benchmark = BatchCapacityBenchmark(args.config)
    if args.worker:
        result = benchmark.run()
        print(json.dumps({k: result[k] for k in ["status", "elapsed_seconds", "eligible_batch_sizes", "summaries"]}), flush=True)
    else:
        raise SystemExit(benchmark.launch())

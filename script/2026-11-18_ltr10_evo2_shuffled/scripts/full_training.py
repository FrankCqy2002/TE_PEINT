"""Launch restartable frozen-Evo-2 training with the verified pilot settings.

The tested convergence loop, optimizer, sampler, and checkpoint format are
reused from the Borzoi experiment. Only its model factory is replaced, in this
process, with the already verified Evo 2 model. No original experiment is edited.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

import bootstrap
from bootstrap import CONVERGENCE, EXPERIMENT, PREVIOUS, REPO
from common import Config, import_file, save_json, sha256
from dataset import BranchDataset
from distance_scaling import DistanceCalibration
from sampling import ShuffledSampler
from online_tracking import tracker
from training import setup
from objective import CleanSourceTrainer as Trainer, verify_objective

network = import_file("evo2_full_training_network", EXPERIMENT / "model/network.py")
restart = import_file("evo2_trial_convergence", EXPERIMENT / "scripts/convergence_loop.py")
pilot_module = import_file("evo2_verified_pilot", EXPERIMENT / "scripts/pilot.py")


class TrainingProtocol:
    """Pin the successful pilot, inputs, software, and unchanged scientific choices."""

    def __init__(self, config):
        self.config = config
        self.path = config.results / "frozen_protocol.json"

    def checkpoint_signature(self):
        stat = self.config.path_for("checkpoint").stat()
        return {name: getattr(stat, name) for name in ["st_dev", "st_ino", "st_size", "st_mtime_ns"]}

    def verify(self):
        protocol = json.loads(self.path.read_text())
        for name, digest in protocol["source_sha256"].items():
            if sha256(REPO / name) != digest:
                raise RuntimeError(f"Frozen implementation/configuration changed: {name}")
        for package, version in protocol["versions"].items():
            if importlib.metadata.version(package) != version:
                raise RuntimeError(f"Verified package changed: {package}")
        assert self.checkpoint_signature() == protocol["checkpoint_file_signature"], "Pinned checkpoint changed"
        return protocol

    def freeze(self, dataset):
        if self.path.exists():
            protocol = self.verify()
            assert dataset.hashes == protocol["input_sha256"]
            return protocol
        config = self.config
        verify_objective(config)
        objective_check = json.loads((config.results / "objective_checks.json").read_text())
        assert objective_check["status"] == "passed"
        for path, digest in objective_check["source_sha256"].items():
            assert sha256(path) == digest, f"Clean-source objective check is stale: {path}"
        DistanceCalibration(config).verify()
        scaling_check = json.loads((config.results / "distance_scaling_checks.json").read_text())
        assert scaling_check["status"] == "passed"
        for path, digest in scaling_check["source_sha256"].items():
            assert sha256(path) == digest, f"Distance scaling check is stale: {path}"
        pilot_path = REPO / config.values["execution"]["verified_pilot"]
        pilot = json.loads(pilot_path.read_text())
        assert pilot["status"] == "passed" and pilot["frozen_weights_unchanged"]
        for name, digest in pilot["source_sha256"].items():
            if sha256(name) != digest:
                raise RuntimeError(f"Pilot-verified file changed: {name}")
        # Path/group/scope changes separate artifacts; scientific settings match.
        for key in ["model", "train"]:
            # YAML keeps integer keys in heads_by_width; JSON receipts encode
            # those same keys as strings. Compare their serialized meanings.
            assert json.loads(json.dumps(config.values[key])) == pilot["settings"][key], key
        assert dataset.hashes == pilot["input_sha256"]
        assert config.values["execution"]["variants"] == ["full"]
        assert config.values["scope"]["full_training_authorized"]
        assert config.values["train"]["sampling"] == "uniform_pairs_shuffled_without_replacement"
        assert config.values["train"]["length_bucket_size"] is None
        assert config.values["train"]["drop_last"] is False
        sampler_check = json.loads((config.results / "sampler_checks.json").read_text())
        assert sampler_check["status"] == "passed"
        assert sampler_check["training_rows"] == len(dataset.rows["train"])
        assert sampler_check["sampler_sha256"] == sha256(EXPERIMENT / "scripts/sampling.py")
        assert config.values["execution"]["automatic_test_scoring"]
        assert config.values["reporting"]["test_interval_epoch_equivalents"] == 10
        assert config.values["reporting"]["test_used_for_training_decisions"] is False
        assert config.values["model"]["evo2"]["feature_execution"] == "stop_at_feature"
        report_check = json.loads((config.results / "reporting_checks.json").read_text())
        assert report_check["status"] == "passed"
        for path, digest in report_check["source_sha256"].items():
            assert sha256(path) == digest
        assert config.values["budget"]["maximum_wall_hours"] is None
        assert config.values["train"]["convergence"]["fixed_token_ceiling"] is None
        signature = self.checkpoint_signature()
        checkpoint_hash = sha256(config.path_for("checkpoint"))
        assert signature == self.checkpoint_signature(), "Checkpoint changed during verification"
        assert checkpoint_hash == config.values["model"]["evo2"]["checkpoint_sha256"]
        for name in ["implementation_checks.json", "feature_execution_benchmark.json", "padding_benchmark.json"]:
            check = json.loads((pilot_path.parent / name).read_text())
            assert check["status"] == "passed" and check["input_sha256"] == dataset.hashes
        sources = [*EXPERIMENT.glob("scripts/*.py"), *EXPERIMENT.glob("model/*.py"),
                   *PREVIOUS.glob("scripts/*.py"), *PREVIOUS.glob("model/*.py"), config.path,
                   CONVERGENCE / "scripts/convergence.py", CONVERGENCE / "scripts/online_tracking.py",
                   REPO / "test/2026-11-13_ltr10_evolution/model/borzoi_convolution.py",
                   REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py",
                   REPO / "tests/2026-11-14_ltr10_fragment_model/scripts/regions.py"]
        protocol = {"created_unix": time.time(), "settings": config.values,
                    "source_sha256": {str(p.relative_to(REPO)): sha256(p) for p in sorted(set(sources))},
                    "input_sha256": dataset.hashes, "checkpoint_sha256": checkpoint_hash,
                    "checkpoint_file_signature": signature,
                    "pilot_receipt_sha256": sha256(pilot_path), "parameter_counts": pilot["parameter_counts"],
                    "versions": {p: importlib.metadata.version(p) for p in ["torch", "evo2", "vtx", "flash-attn", "wandb"]},
                    "initialization": "fresh; disposable pilot weights are not reused",
                    "layer_search": False, "new_split": False, "test_used_for_selection": False,
                    "test_reporting": config.values["reporting"],
                    "stopping_rule": config.values["train"]["convergence"],
                    "maximum_wall_hours": None, "fixed_training_token_ceiling": None,
                    "reference_workload_hours": pilot["estimated_reference_workload_hours"],
                    "reference_workload_is_not_convergence_time": True}
        save_json(self.path, protocol)
        return protocol


class EvoConvergenceTrainer(restart.ConvergenceTrainer):
    """Use the established plateau loop with our frozen encoder and DNA decoder."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.protocol = TrainingProtocol(config).verify()
        assert self.protocol["input_sha256"] == dataset.hashes
        self.steps_seen = self.bases_seen = self.draws_seen = 0
        latest = config.path_for("checkpoints") / "full_last.pt"
        if latest.exists():
            state = torch.load(latest, map_location="cpu", weights_only=False)
            self.steps_seen = state["progress"]["steps"]
            self.bases_seen = state["progress"]["tokens"]
            self.draws_seen = state["progress"]["examples_seen"]
            del state
        self.session_started = time.monotonic()
        # The imported module is private to this worker. This is dependency
        # injection into an unchanged, previously exercised training loop.
        restart.make_model = self.make_evo_model
        # The reused loop records the frozen checkpoint hash for every new
        # best model. Reuse its verified digest while checking file identity,
        # rather than re-reading 13 GB at every validation improvement.
        restart.sha256 = self.checkpoint_aware_sha256

    def checkpoint_aware_sha256(self, path):
        if Path(path).resolve() == self.config.path_for("checkpoint").resolve():
            assert TrainingProtocol(self.config).checkpoint_signature() == self.protocol["checkpoint_file_signature"]
            return self.protocol["checkpoint_sha256"]
        return sha256(path)

    def make_evo_model(self, config, width, variant, seed):
        assert variant == "full" and width == 256
        setup(config, seed)
        model = network.EvoObservedDNAModel(config.values["model"], config.path_for("checkpoint"), width).cuda()
        assert model.parameter_counts() == self.protocol["parameter_counts"]
        self.frozen_features = model.features
        self.initial_frozen_digest = pilot_module.EvoPilot.frozen_sample_digest(model.features)
        return model

    def optimizer(self, model):
        optimizer = super().optimizer(model)
        frozen_ids = {id(p) for p in model.features.parameters()}
        assert not any(p.requires_grad for p in model.features.parameters())
        assert not any(id(p) in frozen_ids for group in optimizer.param_groups for p in group["params"])
        return optimizer

    def step(self, model, optimizer, batch):
        metrics = super().step(model, optimizer, batch)
        self.steps_seen += 1
        self.bases_seen += metrics["target_bases"]
        self.draws_seen += len(batch["source"])
        if self.steps_seen == 1 or self.steps_seen % self.config.values["execution"]["progress_interval_steps"] == 0:
            assert not any(p.grad is not None for p in model.features.parameters())
            assert not model.features.training and not model.features.encoder.training
            save_json(self.config.results / "progress.json", {
                "status": "training", "pid": os.getpid(), "updated_unix": time.time(),
                "steps": self.steps_seen, "target_bases_seen": self.bases_seen,
                "training_pair_draws": self.draws_seen,
                "epochs": self.draws_seen / len(self.dataset.rows["train"]),
                "session_elapsed_seconds": time.monotonic() - self.session_started,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "frozen_gradients_absent": True, **metrics})
        return metrics

    def run(self):
        result = self.train_to_plateau("full")
        if hasattr(self, "frozen_features"):
            assert pilot_module.EvoPilot.frozen_sample_digest(self.frozen_features) == self.initial_frozen_digest
            assert not any(p.grad is not None for p in self.frozen_features.parameters())
            result["frozen_sample_unchanged"] = True
        result.update(protocol_sha256=sha256(self.config.results / "frozen_protocol.json"),
                      test_used_for_stopping=False, layer_search=False)
        save_json(self.config.results / "runs/full/receipt.json", result)
        save_json(self.config.results / "progress.json", {
            "status": result["status"], "updated_unix": time.time(), "steps": result["steps"],
            "target_bases_seen": result["target_bases_seen"], "run_url": result["run_url"],
            "training_pair_draws": result["training_pair_draws"], "epochs": result["epoch_equivalents"],
            "convergence_established": result["convergence_established"]})
        return result


class RestartChecks:
    """Exercise disk recovery on the actual Evo adapter, without reusing its fit."""

    def __init__(self, config, dataset):
        self.config, self.dataset = config, dataset

    @classmethod
    def equal(cls, left, right):
        if isinstance(left, torch.Tensor):
            assert torch.equal(left.cpu(), right.cpu())
        elif isinstance(left, np.ndarray):
            assert np.array_equal(left, right)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                cls.equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right)
            for a, b in zip(left, right):
                cls.equal(a, b)
        else:
            assert left == right

    def run(self):
        config, settings = self.config, self.config.values["train"]
        policy = settings["convergence"]
        plateau = restart.PlateauController(policy, settings["learning_rate"])
        assert plateau.observe(0.3) == "improved"
        actions = [plateau.observe(0.3) for _ in range(45)]
        assert actions.count("reduce_learning_rate") == 7 and actions[-1] == "validation_plateau"
        assert "validation_plateau" not in actions[:-1] and plateau.learning_rate == 3e-6
        improving = restart.PlateauController(policy, settings["learning_rate"])
        for i in range(80):
            assert improving.observe(0.4 - i * .001) == "improved"
        assert not improving.converged
        setup(config, settings["seed"])
        model = network.EvoObservedDNAModel(config.values["model"], config.path_for("checkpoint")).cuda()
        frozen_before = pilot_module.EvoPilot.frozen_sample_digest(model.features)
        trainer, sampler = Trainer(config, self.dataset), ShuffledSampler(
            self.dataset, settings["seed"], settings["batch_size"], settings["length_bucket_size"])
        optimizer = trainer.optimizer(model)
        controller = restart.PlateauController(policy, settings["learning_rate"])
        trainer.step(model, optimizer, self.dataset.batch("train", sampler.next(), "cuda"))
        controller.observe(0.4)
        state = restart.RestartState.capture(model, optimizer, sampler, controller)
        assert not any(name.startswith("features.") for name in state["state_dict"])
        with tempfile.TemporaryDirectory(prefix="evo2-restart-") as directory:
            path = Path(directory) / "state.pt"
            restart.RestartState.save(path, state)
            saved = torch.load(path, map_location="cpu", weights_only=False)
        trainer.step(model, optimizer, self.dataset.batch("train", sampler.next(), "cuda"))
        controller.observe(0.5)
        restart.RestartState.restore(saved, model, optimizer, sampler, controller)
        restored = restart.RestartState.capture(model, optimizer, sampler, controller)
        self.equal(state, restored)
        assert pilot_module.EvoPilot.frozen_sample_digest(model.features) == frozen_before
        assert not any(p.grad is not None for p in model.features.parameters())
        # Exact restoration of stored state does not promise bitwise-identical
        # future CUDA updates; the existing pilot measured that variability.
        result = {"status": "passed", "flat_trace_lr_reductions": 7,
                  "flat_trace_waiting_validations": 45, "improving_trace_not_stopped": True,
                  "weights_optimizer_rng_sampler_controller_restored_exactly": True,
                  "frozen_weights_excluded_from_restart": True, "frozen_sample_unchanged": True,
                  "test_used": False, "disposable_optimizer_steps": 2,
                  "protocol_sha256": sha256(config.results / "frozen_protocol.json")}
        save_json(config.results / "restart_checks.json", result)
        return result


class TrainingLauncher:
    """Keep one persistent worker; preserve all best and restart checkpoints."""

    def __init__(self, config):
        self.config = config
        config.results.mkdir(parents=True, exist_ok=True)

    def wait_for_gpu(self):
        limit = time.time() + self.config.values["execution"]["gpu_wait_minutes"] * 60
        while True:
            result = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, check=True, timeout=20)
            free = int(result.stdout.splitlines()[0])
            if free >= self.config.values["execution"]["minimum_free_gpu_mib"]:
                return
            if time.time() >= limit:
                raise TimeoutError("Shared GPU capacity unavailable; other jobs were left intact")
            print(json.dumps({"status": "waiting_for_gpu", "free_mib": free}), flush=True)
            time.sleep(30)

    def prepare(self):
        self.wait_for_gpu()
        dataset = BranchDataset(self.config)
        protocol = TrainingProtocol(self.config).freeze(dataset)
        log = tracker(self.config)
        for attempt in range(self.config.values["execution"]["preflight_attempts"]):
            if log.preflight().get("online_verified"):
                break
        else:
            raise RuntimeError("Online W&B write/read check did not pass; training has not started")
        path = self.config.results / "restart_checks.json"
        if path.exists():
            checks = json.loads(path.read_text())
            assert checks["status"] == "passed" and checks["protocol_sha256"] == sha256(TrainingProtocol(self.config).path)
            return checks
        return RestartChecks(self.config, dataset).run()

    def launch(self):
        TrainingProtocol(self.config).verify()
        checks = json.loads((self.config.results / "restart_checks.json").read_text())
        assert checks["status"] == "passed" and checks["protocol_sha256"] == sha256(TrainingProtocol(self.config).path)
        tracker(self.config).require_verified()
        receipt_path = self.config.results / "runs/full/receipt.json"
        if receipt_path.exists() and json.loads(receipt_path.read_text()).get("status") == "complete":
            raise RuntimeError("This run already converged; completed results are protected")
        # The child inherits this file description and retains the lock when
        # the short-lived launcher exits. A second launch cannot train twice.
        lock = (self.config.results / "training.lock").open("a+")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        environment = os.environ.copy()
        for key in ["LTR_DEADLINE_UNIX", "LTR_TRAIN_DEADLINE_UNIX"]:
            environment.pop(key, None)
        environment.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4",
                           PYTHONUNBUFFERED="1", MPLCONFIGDIR="/tmp/ltr10-evo2-matplotlib")
        command = [sys.executable, str(Path(__file__).resolve()), "worker", "--config", str(self.config.path),
                   "--lock-fd", str(lock.fileno())]
        with (self.config.results / "training.log").open("a") as handle:
            process = subprocess.Popen(command, cwd=REPO, env=environment, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock.fileno(),))
        lock.close()
        receipt = {"status": "launched", "pid": process.pid, "started_unix": time.time(),
                   "command": command, "config_sha256": sha256(self.config.path),
                   "log": str(self.config.results / "training.log"), "maximum_wall_hours": None,
                   "termination": "validation_plateau", "other_gpu_jobs_changed": False}
        save_json(self.config.results / "launch.json", receipt)
        return receipt

    def worker(self, lock_fd):
        if lock_fd is None:
            raise RuntimeError("Use launch so duplicate training is prevented")
        os.fstat(lock_fd)
        self.wait_for_gpu()
        TrainingProtocol(self.config).verify()
        tracker(self.config).require_verified()
        try:
            result = EvoConvergenceTrainer(self.config, BranchDataset(self.config)).run()
            save_json(self.config.results / "worker_exit.json", {
                "status": result["status"], "finished_unix": time.time(), "pid": os.getpid()})
            return result
        except BaseException as error:
            save_json(self.config.results / "worker_exit.json", {
                "status": "failed", "error_type": type(error).__name__,
                "finished_unix": time.time(), "pid": os.getpid()})
            save_json(self.config.results / "progress.json", {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "error_type": type(error).__name__, "pid": os.getpid(), "updated_unix": time.time(),
                "restart_checkpoint": str(self.config.path_for("checkpoints") / "full_last.pt")})
            raise
        finally:
            os.close(lock_fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "launch", "worker"])
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/convergence.yaml")
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args()
    launcher = TrainingLauncher(Config(args.config))
    if args.stage == "worker":
        result = launcher.worker(args.lock_fd)
    else:
        result = getattr(launcher, args.stage)()
    print(json.dumps(result, indent=2), flush=True)

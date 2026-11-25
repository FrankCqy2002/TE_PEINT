"""Score a fixed copy of the latest saved Evo 2 state on the full test set.

Reuse the frozen training model and evaluator without editing their sources.
Optimizer, sampler and stopping-controller state are never restored or updated
by this process. Checkpoint selection uses recency, not the test outcome.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
TRAINING = REPO / "tests/2026-11-18_ltr10_evo2_shuffled"
sys.path.insert(0, str(TRAINING / "scripts"))
import bootstrap
from common import Config, read_tsv, save_json, sha256, write_tsv
from dataset import BranchDataset
from full_training import TrainingProtocol, network
from online_tracking import RefreshedWandbTracker, tracker
from training import Evaluator, setup


class LatestCheckpointEvaluation:
    """Pin one restart checkpoint and apply the unchanged clean-test protocol."""

    def __init__(self, config_path):
        self.path = config_path.resolve()
        self.settings = yaml.safe_load(self.path.read_text())
        self.config = Config(REPO / self.settings["training_config"])
        self.run_id = str(time.time_ns())
        self.output = ROOT / "results" / self.run_id
        self.output.mkdir(parents=True, exist_ok=False)

    @staticmethod
    def decoder_digest(model):
        """Verify that scoring does not change any saved adapter/decoder tensor."""
        digest = hashlib.sha256()
        for name, tensor in model.state_dict().items():
            if not name.startswith("features."):
                digest.update(name.encode())
                digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def snapshot(self):
        source = self.config.path_for("checkpoints") / self.settings["checkpoint_name"]
        destination = ROOT / "model" / "snapshots" / f"{self.run_id}_full_last.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Open the source once: an atomic replacement by a live trainer cannot
        # change the file descriptor being copied. Detect in-place modification.
        with source.open("rb") as incoming, destination.open("xb") as outgoing:
            before = os.fstat(incoming.fileno())
            shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
            after = os.fstat(incoming.fileno())
        for key in ["st_dev", "st_ino", "st_size", "st_mtime_ns"]:
            if getattr(before, key) != getattr(after, key):
                raise RuntimeError("Source checkpoint changed in place while copying")
        if destination.stat().st_size != before.st_size:
            raise RuntimeError("Incomplete checkpoint snapshot")
        return destination, {"source": str(source), "source_mtime_ns": before.st_mtime_ns,
                             "bytes": before.st_size, "snapshot": str(destination),
                             "sha256": sha256(destination)}

    def run(self):
        started = time.monotonic()
        assert self.settings["checkpoint_selection"] == "latest_restart_checkpoint"
        assert self.settings["checkpoint_name"] == "full_last.pt" and self.settings["fold"] == "test"
        protocol = TrainingProtocol(self.config).verify()
        data = BranchDataset(self.config)
        assert data.hashes == protocol["input_sha256"]
        assert len(data.rows["test"]) == self.settings["expected_pairs"]
        snapshot, checkpoint = self.snapshot()
        # This is our own trusted training checkpoint; it contains RNG objects
        # as well as tensors. Only its prediction weights are loaded below.
        saved = torch.load(snapshot, map_location="cpu", weights_only=False)
        assert saved["config_sha256"] == sha256(self.config.path)
        assert saved["input_sha256"] == data.hashes
        progress = saved["progress"]
        checkpoint.update(step=progress["steps"], target_bases_seen=progress["tokens"],
                          training_pair_draws=progress["examples_seen"],
                          epochs=progress["examples_seen"] / len(data.rows["train"]),
                          latest_completed_validation=progress["history"][-1])
        save_json(self.output / "selection.json", checkpoint)
        print(json.dumps({"phase": "selected_latest_checkpoint", **checkpoint}), flush=True)

        # Compare with the existing fitted baseline on the identical manifest.
        baseline_path = REPO / self.settings["classical_summary"]
        classical = json.loads(baseline_path.read_text())
        assert classical["fit"]["input_sha256"] == data.hashes
        baseline_rows = read_tsv(baseline_path.with_name("classical_test_scores.tsv"))
        identity = lambda rows: [(r["pair_id"], r["direction"], r["source_id"], r["target_id"],
                                  int(r["target_length"])) for r in rows]
        assert identity(baseline_rows) == identity(data.rows["test"])

        free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"], text=True, timeout=20)
        if int(free.splitlines()[0]) < self.settings["minimum_free_gpu_mib"]:
            raise RuntimeError("Insufficient free GPU memory; other processes were left intact")
        # The training preflight remains valid for 24 hours. Refresh it if needed;
        # evaluation metrics go to their own run, never the training controller.
        verified_tracker = tracker(self.config)
        try:
            verified_tracker.require_verified()
        except RuntimeError:
            if not verified_tracker.preflight().get("online_verified"):
                raise RuntimeError("Online W&B verification did not pass")
        log = RefreshedWandbTracker({**self.config.values["wandb"], "group": self.settings["wandb_group"]},
                                   self.output / "tracking")
        metadata = {"purpose": "user_requested_latest_checkpoint_test", "checkpoint": checkpoint,
                    "input_sha256": data.hashes, "source_masking": False,
                    "distance_scaling": self.config.values["model"]["distance_scaling"],
                    "batch_size": self.config.values["train"]["batch_size"],
                    "test_used_for_training_decisions": False}
        run = log.start("clean-evo2-latest-checkpoint-test", metadata)
        try:
            setup(self.config, self.config.values["train"]["seed"])
            model = network.EvoObservedDNAModel(self.config.values["model"],
                                               self.config.path_for("checkpoint")).cuda()
            missing, unexpected = model.load_state_dict(saved["state_dict"], strict=False)
            if unexpected or any(not name.startswith("features.") for name in missing):
                raise ValueError("Checkpoint does not match the frozen prediction architecture")
            assert math.isclose(model.distance_scale.item(),
                                self.config.values["model"]["distance_scaling"]["multiplier"], rel_tol=1e-6)
            assert model.parameter_counts() == protocol["parameter_counts"]
            before = self.decoder_digest(model)
            model.eval()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            score_started = time.monotonic()
            rows, summary = Evaluator(self.config, data).score(model, "test")
            torch.cuda.synchronize()
            score_seconds = time.monotonic() - score_started
            assert summary["pairs"] == classical["pairs"] == self.settings["expected_pairs"]
            assert summary["target_bases"] == classical["target_bases"] == self.settings["expected_target_bases"]
            assert all(math.isfinite(r["bits_per_base"]) for r in rows)
            assert self.decoder_digest(model) == before
            assert all(p.grad is None for p in model.parameters())
            assert not model.features.training and not model.features.encoder.training
            assert sha256(snapshot) == checkpoint["sha256"]
            write_tsv(self.output / "test_scores.tsv", rows)
            result = {"status": "complete", **metadata, "metrics": summary,
                      "classical": {k: classical[k] for k in ["pairs", "target_bases",
                                    "balanced_bits_per_base", "token_weighted_bits_per_base"]},
                      "classical_summary_sha256": sha256(baseline_path),
                      "prediction_weights_unchanged": True, "all_gradients_absent": True,
                      "scoring_seconds": score_seconds, "total_seconds": time.monotonic() - started,
                      "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                      "run_url": run.url, "run_path": run.path,
                      "frozen_protocol_sha256": sha256(self.config.results / "frozen_protocol.json"),
                      "script_sha256": sha256(Path(__file__)), "evaluation_config_sha256": sha256(self.path),
                      "output_directory": str(self.output)}
            log.log({f"test/{k}": v for k, v in summary.items()}, step=0)
            run.summary.update({"status": "complete", "checkpoint_step": checkpoint["step"],
                                "balanced_bits_per_base": summary["balanced_bits_per_base"],
                                "token_weighted_bits_per_base": summary["token_weighted_bits_per_base"]})
            save_json(self.output / "receipt.json", result)
            save_json(ROOT / "results/latest.json", result)
            return result
        finally:
            log.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/evaluation.yaml")
    args = parser.parse_args()
    print(json.dumps(LatestCheckpointEvaluation(args.config).run(), indent=2), flush=True)

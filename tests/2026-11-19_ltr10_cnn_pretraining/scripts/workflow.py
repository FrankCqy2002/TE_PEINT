"""Run the bounded pilot or the authorized two-stage convergence workflow.

Stages are separate processes so GPU memory and optimizer state cannot leak
between them. Pilot weights are discarded before the full pretraining stage.
No interruption automatically resumes a run, and no test metric gates a stage.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import yaml

from dataset import EXPERIMENT, REPO, sha256
from tracking import TrainingTracker


def save_json(path, value):
    """Replace receipts atomically, so observers never read partial JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class TrainingWorkflow:
    """Supervise one pilot or one fresh full run, preserving every stage log."""

    def __init__(self, config, mode):
        self.config_path = Path(config).resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        self.mode = mode
        self.base = REPO / self.config["paths"]["results"]
        self.output = self.base / ("pilot" if mode == "pilot" else "convergence")
        self.child = None
        self.interrupted = False
        self.started = time.time()
        self.protocol = {"config_sha256": sha256(self.config_path),
                         "code_sha256": {str(p.relative_to(REPO)): sha256(p)
                                         for folder in ("scripts", "model")
                                         for p in sorted((EXPERIMENT / folder).glob("*.py"))}}
        legacy_tracker = REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py"
        self.protocol["code_sha256"][str(legacy_tracker.relative_to(REPO))] = sha256(legacy_tracker)

    def handle_signal(self, signum, frame):
        """Forward a requested stop once; never interpret it as a retry."""
        self.interrupted = True
        if self.child is not None and self.child.poll() is None:
            self.child.send_signal(signal.SIGTERM)

    def receipt(self, status, **values):
        result = {"status": status, "mode": self.mode, "pid": os.getpid(),
                  "started_unix": self.started, "updated_unix": time.time(),
                  "created_utc": datetime.now(timezone.utc).isoformat(),
                  "settings": self.config, "protocol": self.protocol,
                  "automatic_resume": False, "test_used_for_training_decisions": False,
                  **values}
        save_json(self.output / "workflow.json", result)
        return result

    def check_protocol(self):
        if sha256(self.config_path) != self.protocol["config_sha256"]:
            raise RuntimeError("Configuration changed after workflow launch")
        for path, expected in self.protocol["code_sha256"].items():
            if sha256(REPO / path) != expected:
                raise RuntimeError(f"Training source changed after launch: {path}")

    def run_stage(self, stage, pretrained=None, deadline=None):
        """Watch a stage subprocess; a wall limit is a pilot limit, not convergence."""
        if self.interrupted:
            raise InterruptedError("Workflow was stopped before starting the next stage")
        self.check_protocol()
        output = self.output / stage
        output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(EXPERIMENT / "scripts/train.py"),
                   "--stage", stage, "--config", str(self.config_path),
                   "--output", str(output), "--device", "cuda"]
        if pretrained is not None:
            command += ["--pretrained", str(pretrained)]
        if deadline is not None:
            remaining = deadline - time.time()
            if remaining < 60:
                raise TimeoutError("The combined pilot budget is exhausted")
            command += ["--max-epochs", str(self.config["pilot"][f"{stage}_epochs"]),
                        "--max-seconds", str(max(1, int(remaining - 30)))]
        save_json(output / "launch.json", {"command": command, "started_unix": time.time(),
                                         "parent_pid": os.getpid(), "protocol": self.protocol})
        with (output / "console.log").open("a", buffering=1) as console:
            self.child = subprocess.Popen(command, cwd=REPO, stdout=console,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            self.receipt("running", active_stage=stage, child_pid=self.child.pid)
            next_report = time.time() + 60 * self.config["execution"]["report_interval_minutes"]
            while self.child.poll() is None:
                if deadline is not None and time.time() >= deadline:
                    self.child.send_signal(signal.SIGTERM)
                    try:
                        self.child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        self.child.kill()
                        self.child.wait(timeout=10)
                    raise TimeoutError("Pilot reached its combined 25-minute deadline")
                if time.time() >= next_report:
                    status_path = output / "status.json"
                    observed = json.loads(status_path.read_text()) if status_path.exists() else {}
                    snapshot = {"observed_unix": time.time(), "stage": stage,
                                "child_pid": self.child.pid, "stage_status": observed}
                    with (self.output / "status_snapshots.jsonl").open("a") as handle:
                        handle.write(json.dumps(snapshot) + "\n")
                    print(json.dumps(snapshot), flush=True)
                    next_report += 60 * self.config["execution"]["report_interval_minutes"]
                time.sleep(1)
            exit_code = self.child.returncode
            self.child = None
        if self.interrupted:
            raise InterruptedError("Workflow stopped; explicit resumption is required")
        if exit_code:
            raise RuntimeError(f"{stage} exited with status {exit_code}; inspect its console.log")
        status = json.loads((output / "status.json").read_text())
        return status

    @staticmethod
    def learning_passed(status):
        """The pilot checks learning on validation, never on the test partition."""
        initial = status.get("initial_validation") or {}
        initial_score = initial.get("masked_bpb", initial.get("joint_bpb"))
        return (status.get("status") == "pilot_complete"
                and status.get("steps", 0) > 0
                and status.get("completed_epochs", 0) >= 1
                and status.get("best_validation_score") is not None
                and initial_score is not None
                and status["best_validation_score"] < initial_score)

    def run(self):
        if (self.output / "workflow.json").exists():
            raise FileExistsError("A workflow already exists here; refusing to overwrite or automatically resume")
        if not all(self.config["training"][f"{stage}_run_authorized"]
                   for stage in ("pretraining", "evolution")):
            raise RuntimeError("Both training stages must be authorized")
        self.output.mkdir(parents=True, exist_ok=True)
        save_json(self.output / "frozen_protocol.json", {"settings": self.config, **self.protocol})
        signal.signal(signal.SIGINT, self.handle_signal)
        signal.signal(signal.SIGTERM, self.handle_signal)
        try:
            tracker = TrainingTracker(self.config["wandb"], self.base / "tracking")
            tracker.require_verified()
            deadline = (self.started + 60 * self.config["pilot"]["combined_wall_minutes_max"]
                        if self.mode == "pilot" else None)
            if self.mode == "full":
                pilot = json.loads((self.base / "pilot/workflow.json").read_text())
                if pilot["status"] != "passed" or pilot["protocol"] != self.protocol:
                    raise RuntimeError("A passing pilot with the same configuration and code is required")
            pretraining = self.run_stage("pretraining", deadline=deadline)
            if self.mode == "pilot" and not self.learning_passed(pretraining):
                raise RuntimeError("Pretraining pilot did not show validation improvement")
            if self.mode == "full" and pretraining.get("status") != "converged":
                raise RuntimeError("Pretraining did not reach its declared stopping rule")
            # Reverify tracking before stage 2 if the initial receipt has expired.
            try:
                tracker.require_verified()
            except RuntimeError:
                tracker.preflight()
                tracker.require_verified()
            evolution = self.run_stage("evolution", self.output / "pretraining/best.pt", deadline)
            if self.mode == "pilot" and not self.learning_passed(evolution):
                raise RuntimeError("Evolution pilot did not show validation improvement")
            if self.mode == "full" and evolution.get("status") != "converged":
                raise RuntimeError("Evolution did not reach its declared stopping rule")
            result = self.receipt("passed" if self.mode == "pilot" else "complete",
                                  pretraining=pretraining, evolution=evolution,
                                  elapsed_seconds=time.time() - self.started)
            print(json.dumps({"status": result["status"], "output": str(self.output)}, indent=2), flush=True)
            return result
        except BaseException as exc:
            self.receipt("interrupted" if self.interrupted else "failed", error_type=type(exc).__name__,
                         reason=str(exc), elapsed_seconds=time.time() - self.started)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/workflow.yaml")
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    args = parser.parse_args()
    TrainingWorkflow(args.config, args.mode).run()

"""Run Evo 2 verification/pilot under an independent process-group watchdog."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import bootstrap
from bootstrap import EXPERIMENT, REPO
from common import Config, import_file, save_json


class PilotWorkflow:
    def __init__(self, config):
        self.config = config

    def worker(self, stage):
        if stage == "tracking":
            from online_tracking import tracker
            result = tracker(self.config).preflight()
            if not result.get("online_verified"):
                raise RuntimeError("Online W&B write/read verification did not pass")
            return result
        if stage == "verify":
            checks = import_file("evo2_interface_checks", EXPERIMENT / "scripts/checks.py")
            return checks.EvoImplementationChecks(self.config).run()
        if stage == "padding":
            benchmark = import_file("evo2_padding_benchmark", EXPERIMENT / "scripts/padding_benchmark.py")
            return benchmark.PaddingBenchmark(self.config).run()
        if stage == "early_exit":
            benchmark = import_file("evo2_feature_execution_benchmark", EXPERIMENT / "scripts/feature_execution_benchmark.py")
            return benchmark.FeatureExecutionBenchmark(self.config).run()
        pilot = import_file("evo2_training_pilot", EXPERIMENT / "scripts/pilot.py")
        return pilot.EvoPilot(self.config).run()

    def wait_for_gpu(self, stage):
        """Wait for shared GPU capacity without terminating any other job."""
        if stage == "tracking":
            return
        start = time.time()
        deadline = start + 30 * 60
        required = 6000 if self.config.values["model"]["evo2"].get("execution_mode") == "sequential_cpu_offload" else 19000
        while True:
            result = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, check=True, timeout=20)
            free_mib = int(result.stdout.splitlines()[0].strip())
            if free_mib >= required:
                save_json(self.config.results / f"{stage}_gpu_wait.json",
                          {"status": "available", "free_mib": free_mib,
                           "waited_seconds": time.time() - start, "other_jobs_changed": False})
                return
            receipt = {"status": "waiting_for_gpu_memory", "stage": stage,
                       "free_mib": free_mib, "required_free_mib": required,
                       "waited_seconds": time.time() - start, "other_jobs_changed": False}
            save_json(self.config.results / f"{stage}_gpu_wait.json", receipt)
            print(json.dumps(receipt), flush=True)
            if time.time() >= deadline:
                raise TimeoutError("GPU remained busy; no other job was interrupted")
            time.sleep(30)

    def run(self, stage):
        config = self.config
        config.results.mkdir(parents=True, exist_ok=True)
        self.wait_for_gpu(stage)
        minutes = 3 if stage == "tracking" else config.values["pilot"]["numerical_verification_minutes" if stage in {"verify", "padding", "early_exit"} else "watchdog_minutes"]
        deadline = time.time() + minutes * 60
        command = [sys.executable, str(EXPERIMENT / "scripts/workflow.py"), stage,
                   "--config", str(config.path), "--worker"]
        environment = os.environ.copy()
        environment.update(LTR_DEADLINE_UNIX=str(deadline), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                           MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1",
                           MPLCONFIGDIR="/tmp/ltr10-evo2-matplotlib")
        receipt = {"stage": stage, "status": "running", "started_unix": time.time(),
                   "deadline_unix": deadline, "command": command}
        receipt_path = config.results / f"{stage}_stage.json"
        with (config.results / f"{stage}.log").open("a") as log:
            process = subprocess.Popen(command, cwd=REPO, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            receipt["pid"] = process.pid
            save_json(receipt_path, receipt)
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
            receipt.update(status="complete" if process.returncode == 0 else "failed",
                           exit_code=process.returncode, finished_unix=time.time())
            save_json(receipt_path, receipt)
        if process.returncode:
            raise SystemExit(process.returncode)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tracking", "verify", "padding", "early_exit", "pilot"])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/workflow.yaml")
    args = parser.parse_args()
    workflow = PilotWorkflow(Config(args.config))
    result = workflow.worker(args.stage) if args.worker else workflow.run(args.stage)
    print(json.dumps(result, indent=2), flush=True)

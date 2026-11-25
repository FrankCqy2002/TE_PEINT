"""Stage CLI with persistent wall-clock limits and no deferred-stage entry points."""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time

from common import EXPERIMENT, REPO, Config, save_json, sha256


class Campaign:
    """Retries share the original deadline; a parent kills the whole child group."""
    def __init__(self, config):
        self.config = config
        self.path = config.results / "campaign.json"

    def ledger(self, start=False):
        if self.path.exists():
            return json.loads(self.path.read_text())
        if not start:
            raise RuntimeError("Start the timed pilot before planning/training")
        now = time.time()
        result = {"started_unix": now, "deadline_unix": now + self.config.values["budget"]["campaign_watchdog_hours"] * 3600,
                  "pilot_deadline_unix": now + self.config.values["pilot"]["watchdog_minutes"] * 60,
                  "scope": self.config.values["scope"], "stages": []}
        save_json(self.path, result)
        return result

    def run_stage(self, stage):
        ledger = self.ledger(start=stage == "pilot")
        deadline = min(ledger["deadline_unix"], ledger["pilot_deadline_unix"]) if stage == "pilot" else ledger["deadline_unix"]
        if time.time() >= deadline - 60:
            raise TimeoutError("The persistent stage/campaign deadline has expired")
        if stage in {"fit", "baseline", "score", "maps"}:
            protocol = json.loads((self.config.results / "frozen_protocol.json").read_text())
            for path, expected in protocol["source_sha256"].items():
                if sha256(REPO / path) != expected:
                    raise RuntimeError(f"Code/config changed after the pre-training report: {path}")
        command = [sys.executable, str(EXPERIMENT / "scripts/workflow.py"), stage, "--worker", "--config", str(self.config.path)]
        env = os.environ.copy()
        env.update(LTR_DEADLINE_UNIX=str(deadline), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
        log_path = self.config.results / f"{stage}.log"
        stage_receipt = {"stage": stage, "started_unix": time.time(), "command": command, "deadline_unix": deadline}
        with log_path.open("a") as handle:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            stage_receipt["pid"] = process.pid
            ledger["stages"].append(stage_receipt)
            save_json(self.path, ledger)
            print(json.dumps({"stage": stage, "pid": process.pid, "log": str(log_path)}), flush=True)
            try:
                process.wait(timeout=max(1, deadline - time.time() - 15))
                stage_receipt["exit_code"] = process.returncode
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                stage_receipt["exit_code"] = process.returncode
                stage_receipt["timeout_or_interruption"] = True
            finally:
                stage_receipt["finished_unix"] = time.time()
                save_json(self.path, ledger)
        if stage_receipt["exit_code"]:
            raise SystemExit(stage_receipt["exit_code"] or 1)

    def plan(self):
        pilot = json.loads((self.config.results / "pilot.json").read_text())
        if pilot["status"] != "passed":
            raise RuntimeError("A passed pilot is required")
        ledger = self.ledger()
        rates = [row["target_bases_per_second"] for row in pilot["widths"]]
        speed = min(rates)
        validation = max(row["validation_subset_seconds"] / row["validation_subset_pairs"] for row in pilot["widths"]) * 1799
        multiplier = self.config.values["budget"]["measured_runtime_multiplier"]
        interval = self.config.values["train"]["validation_interval_tokens"]
        seconds_per_token = multiplier * (1 / speed + validation / interval)
        screen_tokens = self.config.values["train"]["width_screen_target_tokens"]
        # Reserve 30 minutes for classical fitting and final scoring/maps, plus
        # another 30 minutes as a margin against slower full-population batches.
        reserve = 1800 + self.config.values["budget"]["safety_reserve_minutes"] * 60
        available = ledger["deadline_unix"] - time.time() - reserve - 2 * screen_tokens * seconds_per_token
        cap = min(self.config.values["train"]["target_token_budget"], math.floor(available / (4 * seconds_per_token) / interval) * interval)
        if cap < interval:
            raise RuntimeError("Insufficient measured compute allowance for matched full runs")
        protocol = {"pilot_status": "passed", "width_screen_tokens": screen_tokens, "tokens_per_full_run": cap,
                    "seed": self.config.values["train"]["seed"], "number_full_runs": 4,
                    "estimated_training_and_validation_hours": (4 * cap + 2 * screen_tokens) * seconds_per_token / 3600,
                    "reserved_hours": reserve / 3600, "runtime_multiplier": multiplier,
                    "measured_slowest_target_bases_per_second": speed, "estimated_full_validation_seconds": validation,
                    "selected_width": "pending_validation_only_screen", "test_used_for_selection": False,
                    "scope": self.config.values["scope"], "settings": self.config.values,
                    "borzoi_checkpoint_sha256": sha256(self.config.path_for("checkpoint")),
                    "created_unix": time.time(), "source_sha256": {}}
        sources = sorted([*EXPERIMENT.glob("scripts/*.py"), *EXPERIMENT.glob("model/*.py"), self.config.path,
                          REPO / "test/2026-11-13_ltr10_evolution/model/borzoi_convolution.py",
                          REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py",
                          REPO / "tests/2026-11-14_ltr10_fragment_model/model/baseline.py",
                          REPO / "tests/2026-11-14_ltr10_fragment_model/scripts/regions.py"])
        protocol["source_sha256"] = {str(path.relative_to(REPO)): sha256(path) for path in sources}
        save_json(self.config.results / "frozen_protocol.json", protocol)
        return {k: v for k, v in protocol.items() if k not in {"settings", "source_sha256"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "checks", "pilot", "plan", "fit", "baseline", "score", "maps", "report"])
    parser.add_argument("--config", default=str(EXPERIMENT / "config/workflow.yaml"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = Config(args.config)
    config.results.mkdir(parents=True, exist_ok=True)
    campaign = Campaign(config)
    if args.stage in {"pilot", "fit", "baseline", "score", "maps"} and not args.worker:
        campaign.run_stage(args.stage)
        return
    if args.stage == "plan":
        result = campaign.plan()
    elif args.stage == "checks":
        from checks import ImplementationChecks
        result = ImplementationChecks(config).run()
    elif args.stage == "report":
        from reporting import BenchmarkReport
        result = BenchmarkReport(config).run()
    else:
        from dataset import BranchDataset
        dataset = BranchDataset(config)
        if args.stage == "prepare":
            result = dataset.prepare()
        elif args.stage == "pilot":
            from training import Pilot
            result = Pilot(config, dataset).run()
        elif args.stage == "fit":
            from training import NeuralBenchmark
            result = NeuralBenchmark(config, dataset).fit(json.loads((config.results / "frozen_protocol.json").read_text()))
        elif args.stage == "baseline":
            from classical import ClassicalBenchmark
            result = ClassicalBenchmark(config, dataset).run()
        elif args.stage == "score":
            from training import NeuralBenchmark
            result = NeuralBenchmark(config, dataset).score()
        elif args.stage == "maps":
            from mutations import MutationWorkflow
            result = MutationWorkflow(config, dataset).run()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

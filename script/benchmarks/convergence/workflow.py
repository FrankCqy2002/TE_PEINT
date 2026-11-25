"""Run the convergence experiment under a persistent process-group watchdog."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import bootstrap
from bootstrap import EXPERIMENT, PREVIOUS, REPO
from common import Config, save_json, sha256


class ConvergenceCampaign:
    """Preserve old results, freeze policy before fits, account for prior compute."""
    def __init__(self, config):
        self.config = config
        self.path = config.results / "campaign.json"

    def ledger(self):
        if self.path.exists():
            return json.loads(self.path.read_text())
        prior_path = REPO / self.config.values["budget"]["prior_campaign"]
        prior = json.loads(prior_path.read_text())
        spent = prior["total_wall_seconds"]
        allowance = self.config.values["budget"]["campaign_watchdog_hours"] * 3600 - spent
        start = time.time()
        ledger = {"status": "running", "started_unix": start, "prior_campaign_wall_seconds": spent,
                  "prior_campaign_sha256": sha256(prior_path), "new_allowance_seconds": allowance,
                  "deadline_unix": start + allowance,
                  "training_deadline_unix": start + allowance - self.config.values["budget"]["reserve_for_scoring_minutes"] * 60,
                  "stages": [], "scope": self.config.values["scope"]}
        save_json(self.path, ledger)
        return ledger

    def freeze(self):
        path = self.config.results / "frozen_protocol.json"
        if path.exists():
            return self.verify_protocol()
        for name in ["pilot.json", "convergence_checks.json"]:
            if json.loads((self.config.results / name).read_text())["status"] != "passed":
                raise RuntimeError(f"Required pre-training check did not pass: {name}")
        if json.loads((PREVIOUS / "results/width_selection.json").read_text())["width"] != self.config.values["train"]["selected_width"]:
            raise ValueError("Selected width differs from the original validation decision")
        sources = [*EXPERIMENT.glob("scripts/*.py"), self.config.path,
                   *PREVIOUS.glob("scripts/*.py"), *PREVIOUS.glob("model/*.py"),
                   REPO / "test/2026-11-13_ltr10_evolution/model/borzoi_convolution.py",
                   REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py",
                   REPO / "tests/2026-11-14_ltr10_fragment_model/scripts/regions.py"]
        result = {"created_unix": time.time(), "settings": self.config.values,
                  "source_sha256": {str(p.relative_to(REPO)): sha256(p) for p in sorted(sources)},
                  "selected_width": 256, "selection_source": str(PREVIOUS / "results/width_selection.json"),
                  "width_selection_sha256": sha256(PREVIOUS / "results/width_selection.json"),
                  "previous_test_results_already_seen": True, "new_test_used_for_stopping": False,
                  "reason": "User rejected fixed-token termination and requested validation convergence",
                  "fresh_initialization_reason": "Previous checkpoints did not include optimizer or RNG state",
                  "stopping_rule": self.config.values["train"]["convergence"],
                  "variants": ["full", "features_only", "random_features", "no_distance"]}
        save_json(path, result)
        return result

    def verify_protocol(self):
        protocol = json.loads((self.config.results / "frozen_protocol.json").read_text())
        for name, digest in protocol["source_sha256"].items():
            if sha256(REPO / name) != digest:
                raise ValueError(f"Frozen source/config changed: {name}")
        return protocol

    def run_stage(self, stage):
        ledger = self.ledger()
        if ledger["status"] == "complete":
            return
        deadline = ledger["deadline_unix"]
        if stage == "pilot":
            deadline = min(deadline, time.time() + self.config.values["pilot"]["watchdog_minutes"] * 60)
        if time.time() > deadline - 60:
            raise TimeoutError("Compute safety limit reached")
        if stage != "pilot":
            self.verify_protocol()
        command = [sys.executable, str(EXPERIMENT / "scripts/workflow.py"), stage, "--worker", "--config", str(self.config.path)]
        env = os.environ.copy()
        env.update(LTR_DEADLINE_UNIX=str(deadline), LTR_TRAIN_DEADLINE_UNIX=str(ledger["training_deadline_unix"]),
                   OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1",
                   MPLCONFIGDIR="/tmp/ltr10-convergence-matplotlib")
        log_path = self.config.results / f"{stage}.log"
        entry = {"stage": stage, "started_unix": time.time(), "command": command}
        with log_path.open("a") as handle:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            entry["pid"] = process.pid
            ledger["stages"].append(entry)
            save_json(self.path, ledger)
            print(json.dumps({"stage": stage, "pid": process.pid, "log": str(log_path)}), flush=True)
            try:
                process.wait(timeout=max(1, deadline - time.time() - 15))
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                entry["timeout_or_interruption"] = True
            finally:
                entry.update(exit_code=process.returncode, finished_unix=time.time())
                save_json(self.path, ledger)
        if process.returncode:
            raise SystemExit(process.returncode)

    def worker(self, stage):
        from dataset import BranchDataset
        dataset = BranchDataset(self.config)
        if stage == "pilot":
            import training
            from online_tracking import tracker
            # Inject the refreshed read-back adapter into the reused pilot;
            # preserve the original experiment's source/provenance on disk.
            training.tracker = tracker
            from verify import ConvergenceChecks
            preparation = dataset.prepare()
            if preparation["mutation_panel_sha256"] != sha256(PREVIOUS / "results/mutation_panel.tsv"):
                raise ValueError("Mutation panel changed")
            # Online authentication and write/read verification precede all steps.
            pilot = training.Pilot(self.config, dataset).run()
            checks = ConvergenceChecks(self.config, dataset).run()
            return {"pilot": pilot, "convergence_checks": checks}
        self.verify_protocol()
        if stage == "fit":
            from convergence import ConvergenceTrainer
            trainer = ConvergenceTrainer(self.config, dataset)
            runs = []
            for variant in ["full", "features_only", "random_features", "no_distance"]:
                run = trainer.train_to_plateau(variant)
                runs.append(run)
                save_json(self.config.results / "neural_training.json", {"runs": runs, "width": 256})
                if not run["convergence_established"]:
                    break
            return runs
        if stage == "score":
            from training import NeuralBenchmark
            # Reuse the identical train-fitted classical baseline; this revision
            # changes only neural optimization, not its data or model assumptions.
            destination = self.config.results / "benchmark"
            destination.mkdir(parents=True, exist_ok=True)
            files = ["classical_summary.json", "classical_test_scores.tsv"]
            provenance = {}
            for name in files:
                source = PREVIOUS / "results/benchmark" / name
                shutil.copy2(source, destination / name)
                provenance[str(source.relative_to(REPO))] = sha256(source)
            save_json(destination / "classical_reuse.json", provenance)
            return NeuralBenchmark(self.config, dataset).score()
        if stage == "maps":
            from mutations import MutationWorkflow
            return MutationWorkflow(self.config, dataset).run()
        if stage == "report":
            from report import ConvergenceReport
            return ConvergenceReport(self.config).run()
        raise ValueError(stage)

    def complete(self):
        ledger = self.ledger()
        runs = json.loads((self.config.results / "neural_training.json").read_text())["runs"]
        ledger.update(status="complete" if len(runs) == 4 and all(r["convergence_established"] for r in runs) else "budget_limited",
                      completed_unix=time.time(), total_new_wall_seconds=time.time() - ledger["started_unix"],
                      combined_wall_seconds=ledger["prior_campaign_wall_seconds"] + time.time() - ledger["started_unix"],
                      deferred_stages_executed=False)
        save_json(self.path, ledger)
        return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "plan", "fit", "score", "maps", "report", "all"])
    parser.add_argument("--config", default=str(EXPERIMENT / "config/workflow.yaml"))
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    config = Config(args.config)
    config.results.mkdir(parents=True, exist_ok=True)
    campaign = ConvergenceCampaign(config)
    if args.worker:
        result = campaign.worker(args.stage)
    elif args.stage == "plan":
        result = campaign.freeze()
    elif args.stage == "all":
        campaign.run_stage("pilot")
        campaign.freeze()
        for stage in ["fit", "score", "maps", "report"]:
            campaign.run_stage(stage)
        result = campaign.complete()
    else:
        campaign.run_stage(args.stage)
        result = {"stage": args.stage, "status": "complete"}
        if args.stage == "report":
            result = campaign.complete()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

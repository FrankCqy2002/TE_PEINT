"""Plan or resume the nine full neural runs after data and pilot checks.

Run without --execute to write a concrete settings/input report. Completed
runs are reused only when their configuration, pair manifests and checkpoint
hash match. An interrupted partial run is preserved and reported for review.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

from common import ROOT, WorkflowConfig, sha256, write_json

sys.path.insert(0, str(ROOT))
from training import Trainer


class TrainingSuite:
    """Enforce the data → verified pilot → fixed full-training sequence."""

    def __init__(self, config):
        self.config = config
        self.trainer = Trainer(config)

    def plan(self):
        self.trainer.tracker.require_verified()
        manifests = {
            fold: sha256(self.config.output / f"{fold}_pairs.tsv")
            for fold in ["train", "validation", "test"]
        }
        audit = json.loads((self.config.output / "integrity_audit.json").read_text())
        if audit["status"] != "passed" or audit["manifest_sha256"] != manifests:
            raise ValueError("Audit does not cover the current frozen pair manifests")
        runs = []
        for name in ["M1", "M2", "M3"]:
            pilot = (
                self.config.path_for("checkpoints") / f"{name}_seed17_pilot/result.json"
            )
            if json.loads(pilot.read_text())["status"] != "passed":
                raise RuntimeError(f"{name} real-data pilot has not passed")
            for seed in self.config.values["train"]["seeds"]:
                runs.append(self.trainer.settings_report(name, seed))
        plan = dict(
            status="ready",
            runs=runs,
            manifest_sha256=manifests,
            input_audit=json.loads(
                (self.config.output / "data_audit.json").read_text()
            ),
            pair_audit=json.loads((self.config.output / "pair_audit.json").read_text()),
            integrity_audit=audit,
        )
        write_json(ROOT / "results/full_training_plan.json", plan)
        return plan

    def run(self):
        plan = self.plan()
        results = []
        for settings in plan["runs"]:
            name, seed = settings["model"], settings["seed"]
            directory = self.config.path_for("checkpoints") / f"{name}_seed{seed}"
            if directory.exists():
                path = directory / "result.json"
                if not path.exists():
                    raise RuntimeError(
                        f"Incomplete run preserved at {directory}; inspect before resuming"
                    )
                result = json.loads(path.read_text())
                if (
                    result["status"] != "passed"
                    or result["config_sha256"] != settings["config_sha256"]
                    or result["input_manifests"] != settings["input_manifests"]
                    or result["checkpoint_sha256"] != sha256(directory / "best.pt")
                ):
                    raise ValueError(
                        f"Existing run no longer matches the planned inputs: {directory}"
                    )
                print(f"Reusing completed {name}, seed {seed}", flush=True)
            else:
                print(f"Starting {name}, seed {seed}", flush=True)
                result = self.trainer.run(name, seed)
                print(json.dumps(result), flush=True)
            results.append(result)
            write_json(ROOT / "results/full_training_results.json", results)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/benchmark.yaml")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    suite = TrainingSuite(WorkflowConfig(args.config))
    result = suite.run() if args.execute else suite.plan()
    print(json.dumps(result, indent=2, allow_nan=False))

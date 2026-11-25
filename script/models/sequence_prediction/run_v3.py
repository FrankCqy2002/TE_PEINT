#!/usr/bin/env python3
"""Run the revised workflow in explicit, logged phases with pilot prerequisites."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, WorkflowConfig, sha256, write_json


class RevisedWorkflow:
    """Preserve phase logs and validate completed training runs before reuse."""

    def __init__(self, config):
        self.config = config
        self.logs = config.path_for("results") / "workflow"
        self.logs.mkdir(parents=True, exist_ok=True)

    def stage(self, stage, *arguments):
        label = "_".join([stage, *[x for x in arguments if not x.startswith("--")]])
        command = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/workflow.py"),
            stage,
            "--config",
            str(self.config.path),
            *arguments,
        ]
        started = time.time()
        print("Running " + " ".join([stage, *arguments]), flush=True)
        with (self.logs / f"{label}.log").open("a") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        receipt = {
            "command": command,
            "started_unix": started,
            "elapsed_seconds": time.time() - started,
            "returncode": result.returncode,
            "log": str(self.logs / f"{label}.log"),
        }
        with (self.logs / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(receipt) + "\n")
        if result.returncode:
            raise RuntimeError(f"{stage} failed; inspect {receipt['log']}")

    def completed(self, name, seed, pilot):
        label = f"{name}_seed{seed}" + ("_pilot" if pilot else "")
        directory = self.config.path_for("checkpoints") / label
        if not directory.exists():
            return False
        result_path = directory / "result.json"
        if not result_path.exists():
            raise RuntimeError(
                f"Incomplete run preserved at {directory}; inspect before restarting"
            )
        result = json.loads(result_path.read_text())
        if (
            result["status"] != "passed"
            or result["config_sha256"] != sha256(self.config.path)
            or result["checkpoint_sha256"] != sha256(directory / "best.pt")
        ):
            raise RuntimeError(f"Completed-run provenance mismatch at {directory}")
        if any(
            digest != sha256(self.config.output / f"{fold}_pairs.tsv")
            for fold, digest in result["input_manifests"].items()
        ):
            raise RuntimeError("Training pair manifest changed")
        return True

    def run(self, phase):
        if phase == "prepare":
            for stage in [
                "curate",
                "split",
                "tree",
                "pairs",
                "audit",
                "cache-features",
            ]:
                self.stage(stage)
        elif phase == "pilot":
            self.stage("wandb-check")
            seed = self.config.values["train"]["seeds"][0]
            for name in ["M1", "M2", "M3"]:
                if not self.completed(name, seed, True):
                    self.stage("train", "--pilot", "--model", name, "--seed", str(seed))
            self.settings_receipt()
        elif phase == "train":
            settings = self.config.path_for("results") / "full_training_settings.json"
            if not settings.exists() or json.loads(settings.read_text())[
                "config_sha256"
            ] != sha256(self.config.path):
                raise RuntimeError(
                    "Complete the pilot and inspect its settings report first"
                )
            self.stage("wandb-check")
            for seed in self.config.values["train"]["seeds"]:
                for name in ["M1", "M2", "M3"]:
                    if not self.completed(name, seed, False):
                        self.stage("train", "--model", name, "--seed", str(seed))
        elif phase == "benchmark":
            self.stage("wandb-check")
            if not (self.config.path_for("checkpoints") / "M0/result.json").exists():
                self.stage("baseline")
            self.stage("benchmark")

    def settings_receipt(self):
        # The CLI entry point lives under scripts/, while model is a sibling.
        sys.path.insert(0, str(ROOT))
        from training import Trainer

        seed = self.config.values["train"]["seeds"][0]
        settings = {
            name: Trainer(self.config).settings_report(name, seed)
            for name in ["M1", "M2", "M3"]
        }
        pilots = {
            name: json.loads(
                (
                    self.config.path_for("checkpoints")
                    / f"{name}_seed{seed}_pilot/result.json"
                ).read_text()
            )
            for name in settings
        }
        report = {
            "status": "pilots_passed_full_training_settings_ready",
            "config_sha256": sha256(self.config.path),
            "settings": settings,
            "pilots": pilots,
            "primary_comparison": "Equal processed-target-token budgets, M2 versus M1 on fixed LTR10C pairs; report focal exposure separately",
            "convergence_policy": "Fixed 2M-token ceiling, focal validation every 200k target tokens, select best validation checkpoint; convergence is assessed from the trace, never inferred from reaching the ceiling",
            "data_audit": json.loads(
                (self.config.output / "data_audit.json").read_text()
            ),
            "pair_audit": json.loads(
                (self.config.output / "pair_audit.json").read_text()
            ),
        }
        write_json(
            self.config.path_for("results") / "full_training_settings.json", report
        )
        lines = [
            "# Revised nine-species training settings",
            "",
            "All three online W&B pilots passed. This report precedes full training.",
            "",
            "| Model | Trainable parameters | Frozen CNN parameters | Pilot steps | Pilot validation bits/base |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for name, setting in settings.items():
            counts, pilot = setting["counts"], pilots[name]
            lines.append(
                f"| {name} | {counts['trainable']:,} | {counts['frozen_cached_prefix']:,} | {pilot['steps']} | {pilot['best_validation_bits_per_base']:.5f} |"
            )
        training = self.config.values["train"]
        lines += [
            "",
            (
                f"Seeds: {training['seeds']}; device: {settings['M2']['device']}. "
                f"AdamW, learning rate {training['learning_rate']}, weight decay {training['weight_decay']}, "
                f"batch size {training['batch_size']}, clipping {training['clip_norm']}."
            ),
            "",
            report["convergence_policy"],
            "",
            (
                "M1 uses LTR10C only; M2 pools all nine subfamilies; M3 pools them without Borzoi features. "
                "M1/M2 use the seven frozen pretrained convolution layers and source-only native context. "
                "The trainable model uses width 128, two encoder and two causal decoder blocks, four heads, "
                "feed-forward width 512, dropout 0.1, RoPE and a distance embedding."
            ),
            "",
            (
                "Sampling balances subfamily, connected target group and species. "
                "Focal token exposure and unique copies/groups are recorded separately. "
                "Validation/test aggregation uses the prespecified disjoint evaluation bundles. "
                "Pilots test execution and finite gradients; their losses are not a biological result."
            ),
            "",
            (
                "Full machine-readable settings, source/input hashes and pilot W&B links: "
                "[full_training_settings.json](full_training_settings.json)."
            ),
        ]
        (self.config.path_for("results") / "full_training_settings.md").write_text(
            "\n".join(lines) + "\n"
        )
        print(
            json.dumps({"status": report["status"], "pilots": pilots}, indent=2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "pilot", "train", "benchmark"])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/benchmark.v3.yaml"
    )
    args = parser.parse_args()
    RevisedWorkflow(WorkflowConfig(args.config)).run(args.phase)

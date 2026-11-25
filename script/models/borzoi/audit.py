"""Independently audit the added fits, shared test scoring and online receipts."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "2026-11-14_ltr10_fragment_model"
sys.path.insert(0, str(BASE / "scripts"))
from common import REPO, Config, import_file, read_tsv, save_json, sha256
from training_data import BalancedSampler, FragmentDataset
from validation_history import SavedValidationHistory

verification = import_file("borzoi_only_audit_verification", ROOT / "scripts/verify.py")
observed = import_file("borzoi_only_audit_model", ROOT / "model/observed.py")


class CompletionAudit:
    """Check original artifacts remain fixed and independently reconstruct metrics."""

    def __init__(self, config):
        self.config = config
        self.results = config.path_for("results")
        self.checks = {}

    def check(self, name, valid):
        if not bool(valid):
            raise AssertionError(name)
        self.checks[name] = True

    def run(self):
        torch.set_num_threads(self.config.values["train"]["cpu_threads"])
        verification.TrainingReadiness(self.config).require_ready()
        self.check("current_architecture_verification", True)
        ledger = json.loads((self.results / "campaign_budget.json").read_text())
        self.check(
            "original_completed_campaign_unchanged",
            ledger["reference_completion_sha256"]
            == sha256(BASE / "results/completion_delivery.json"),
        )
        self.check(
            "added_campaign_before_absolute_deadline",
            time.time() < ledger["deadline_unix"],
        )
        self.check(
            "combined_active_campaign_ceiling_below_12h",
            ledger["combined_campaign_active_hour_ceiling"] < 12,
        )
        for stage in ("pilot", "full", "benchmark"):
            receipt = json.loads((self.results / f"{stage}_process.json").read_text())
            self.check(
                f"{stage}_process_completed",
                receipt["status"] == "finished" and receipt["exit_code"] == 0,
            )
            self.check(
                f"{stage}_finished_before_watchdog",
                receipt["start_unix"] + receipt["elapsed_seconds"]
                < receipt["deadline_unix"],
            )
            if stage == "pilot":
                self.check("pilot_under_30_minutes", receipt["elapsed_seconds"] < 1800)
        original = Config(BASE / "config/workflow.yaml")
        self.check(
            "all_training_settings_match_reference",
            self.config.values["train"] == original.values["train"],
        )
        for key, value in original.values["model"].items():
            self.check(
                f"model_setting_{key}",
                self.config.values["model"][key]
                == (0 if key == "encoder_layers" else value),
            )
        for name in ("input", "processed", "checkpoint", "convolution_verification"):
            self.check(
                f"same_{name}_input",
                self.config.path_for(name) == original.path_for(name),
            )
        self.check(
            "source_nucleotide_path_disabled",
            self.config.values["model"]["source_nucleotide_embedding"] is False,
        )
        report = json.loads((self.results / "benchmark/report.json").read_text())
        plan = json.loads((self.results / "evaluation_plan.json").read_text())
        self.check("benchmark_completed", report["status"] == "completed")
        self.check(
            "benchmark_matches_frozen_plan",
            report["source_sha256"]
            == plan["benchmark_source_sha256"]
            == sha256(ROOT / "scripts/benchmark.py"),
        )
        self.check(
            "evaluation_plan_predates_new_test_scoring",
            plan["frozen_unix"]
            < json.loads((self.results / "benchmark_process.json").read_text())[
                "start_unix"
            ],
        )
        runs = json.loads((self.results / "full_training_results.json").read_text())
        self.check(
            "all_three_seeds_complete",
            len(runs) == 3 and {r["settings"]["seed"] for r in runs} == {17, 29, 43},
        )
        self.check("post_hoc_status_disclosed", report["post_hoc_comparator"] is True)
        self.check(
            "test_manifest_unchanged",
            report["test_manifest_sha256"]
            == sha256(self.config.output / "test_pairs.tsv"),
        )
        train = FragmentDataset(self.config, "train", False)
        test_rows = read_tsv(self.config.output / "test_pairs.tsv")
        keys = [(r["pair_id"], r["direction"]) for r in test_rows]
        weights = np.array([float(r["evaluation_weight"]) for r in test_rows])
        self.check("evaluation_weights_normalized", abs(weights.sum() - 1) < 1e-12)
        histories, coverage, model_metrics = {}, {}, []
        for run in sorted(runs, key=lambda r: r["settings"]["seed"]):
            seed = run["settings"]["seed"]
            self.check(f"seed{seed}_passed", run["status"] == "passed")
            self.check(
                f"seed{seed}_architecture",
                run["parameter_counts"]["trainable"] == 1040261
                and run["frozen_cached_CNN_parameters"] == 28458400,
            )
            history = SavedValidationHistory.read(run)
            histories[str(seed)] = history
            self.check(f"seed{seed}_validation_selected_checkpoint", True)
            self.check(
                f"seed{seed}_final_validation_recorded",
                not history["final_record_recovered_from_checkpoint"],
            )
            self.check(
                f"seed{seed}_under_token_ceiling",
                run["processed_target_tokens"]
                <= self.config.values["train"]["target_token_budget"],
            )
            checkpoint = torch.load(
                Path(run["directory"]) / "best.pt",
                map_location="cpu",
                weights_only=False,
            )
            model = observed.ObservedRegionModel(self.config.values["model"], True)
            model.load_state_dict(checkpoint["model"])
            self.check(
                f"seed{seed}_no_source_transformer",
                not any(n.startswith("encoder.") for n in checkpoint["model"]),
            )
            self.check(
                f"seed{seed}_finite_checkpoint",
                all(torch.isfinite(v).all() for v in checkpoint["model"].values()),
            )
            del model, checkpoint
            # Replay actual optimizer batches without running the model or using a GPU.
            sampler = BalancedSampler(train, seed)
            applied, tokens, known, presentations = set(), 0, 0, 0
            for _ in range(run["steps"]):
                remaining = self.config.values["train"]["target_token_budget"] - tokens
                cost, selected = 0, []
                for index in sampler.draw(self.config.values["train"]["batch_size"]):
                    row = train.rows[index]
                    if cost + row["target_length"] <= remaining:
                        selected.append(index)
                        cost += row["target_length"]
                self.check(f"seed{seed}_nonempty_applied_batch", bool(selected))
                applied.update(selected)
                presentations += len(selected)
                tokens += cost
                known += sum(train.rows[i]["target_known_bases"] for i in selected)
            targets = {train.rows[i]["target_id"] for i in applied}
            groups = {train.rows[i]["target_group"] for i in applied}
            self.check(
                f"seed{seed}_replayed_target_tokens",
                tokens == run["processed_target_tokens"],
            )
            self.check(
                f"seed{seed}_replayed_known_tokens", known == run["known_target_tokens"]
            )
            self.check(
                f"seed{seed}_replayed_pair_coverage",
                len(applied) == run["unique_training_pairs"],
            )
            self.check(
                f"seed{seed}_replayed_target_coverage",
                len(targets) == run["unique_training_target_copies"],
            )
            self.check(
                f"seed{seed}_replayed_group_coverage",
                len(groups) == run["unique_training_target_groups"],
            )
            self.check(
                f"seed{seed}_replayed_presentations",
                presentations == run["applied_training_pair_presentations"],
            )
            coverage[str(seed)] = {
                "applied_pairs": len(applied),
                "target_copies": len(targets),
                "target_groups": len(groups),
                "target_tokens": tokens,
                "known_tokens": known,
                "presentations": presentations,
            }
            scored = next(r for r in report["neural_runs"] if r["seed"] == seed)
            path = self.results / f"benchmark/borzoi_only_seed{seed}_test_scores.tsv"
            self.check(
                f"seed{seed}_scores_checksum", sha256(path) == scored["scores_sha256"]
            )
            rows = read_tsv(path)
            self.check(
                f"seed{seed}_same_ordered_test_pairs",
                [(r["pair_id"], r["direction"]) for r in rows] == keys,
            )
            bits = np.array([float(r["bits_per_base"]) for r in rows])
            nll = np.array([float(r["nll_nats"]) for r in rows])
            counts = np.array([int(r["scored_known_bases"]) for r in rows])
            self.check(
                f"seed{seed}_finite_positive_scores",
                np.isfinite(bits).all() and (bits >= 0).all(),
            )
            self.check(
                f"seed{seed}_NLL_units",
                np.allclose(bits, nll / (counts * math.log(2)), atol=1e-12),
            )
            self.check(
                f"seed{seed}_same_known_bases",
                np.array_equal(
                    counts, [int(r["target_known_bases"]) for r in test_rows]
                ),
            )
            metric = float(weights @ bits)
            self.check(
                f"seed{seed}_weighted_metric",
                abs(metric - scored["metrics"]["balanced_bits_per_base"]) < 1e-12,
            )
            model_metrics.append(metric)
            samples = json.loads(
                (
                    self.results / f"benchmark/borzoi_only_seed{seed}_samples.json"
                ).read_text()
            )
            old_samples = json.loads(
                (
                    BASE / f"results/benchmark/with_CNN_seed{seed}_samples.json"
                ).read_text()
            )
            self.check(
                f"seed{seed}_same_generation_conditions",
                [
                    (
                        r["pair_id"],
                        r["direction"],
                        r["sample"],
                        r["observed_target_length"],
                    )
                    for r in samples
                ]
                == [
                    (
                        r["pair_id"],
                        r["direction"],
                        r["sample"],
                        r["observed_target_length"],
                    )
                    for r in old_samples
                ],
            )
            self.check(
                f"seed{seed}_48_valid_generated_samples",
                len(samples) == 48
                and all(
                    len(r["generated_sequence"]) == r["observed_target_length"]
                    and not set(r["generated_sequence"]) - set("ACGT")
                    for r in samples
                ),
            )
        self.check(
            "three_seed_mean_reproduced",
            abs(np.mean(model_metrics) - report["primary_bits_per_base"]["borzoi_only"])
            < 1e-12,
        )
        for path, digest in report["reference_score_sha256"].items():
            self.check(
                f"unchanged_reference_{Path(path).name}", sha256(REPO / path) == digest
            )
        # Read back remote completion summaries, not just local W&B logs.
        import wandb

        preflight = json.loads((self.results / "wandb_preflight.json").read_text())
        api = wandb.Api(overrides={"base_url": preflight["base_url"]}, timeout=30)
        remote_runs = []
        for run in runs:
            remote = api.run(run["wandb_path"])
            seed = run["settings"]["seed"]
            self.check(
                f"seed{seed}_online_completed",
                remote.summary.get("status") == "completed",
            )
            self.check(
                f"seed{seed}_online_checkpoint_matches",
                remote.summary.get("checkpoint_sha256") == run["checkpoint_sha256"],
            )
            remote_runs.append(
                {
                    "path": run["wandb_path"],
                    "state": remote.state,
                    "checkpoint_sha256": run["checkpoint_sha256"],
                }
            )
        remote = api.run(report["wandb_path"])
        self.check(
            "benchmark_online_completed", remote.summary.get("status") == "completed"
        )
        self.check(
            "benchmark_online_metric_matches",
            abs(
                remote.summary["borzoi_only_test_bits_per_base"]
                - report["primary_bits_per_base"]["borzoi_only"]
            )
            < 1e-8,
        )
        save_json(
            self.results / "benchmark/verified_validation_histories.json", histories
        )
        save_json(self.results / "benchmark/applied_training_coverage.json", coverage)
        value = {
            "status": "passed",
            "checks": self.checks,
            "check_count": len(self.checks),
            "online_runs": remote_runs,
            "elapsed_campaign_hours": (time.time() - ledger["start_unix"]) / 3600,
            "combined_active_campaign_hours": ledger["previous_campaign_recorded_hours"]
            + (time.time() - ledger["start_unix"]) / 3600,
            "config_sha256": sha256(self.config.path),
            "benchmark_report_sha256": sha256(self.results / "benchmark/report.json"),
            "audit_source_sha256": sha256(Path(__file__)),
        }
        save_json(self.results / "completion_audit.json", value)
        print(
            json.dumps(
                {
                    "status": value["status"],
                    "checks": value["check_count"],
                    "combined_active_hours": value["combined_active_campaign_hours"],
                }
            ),
            flush=True,
        )
        return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    CompletionAudit(Config(args.config)).run()

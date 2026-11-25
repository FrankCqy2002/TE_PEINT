"""Independently audit the completed biological benchmark and online run summaries.

This command never starts training, chooses checkpoints or changes scores. It
requires all requested runs and tests to exist and checks their actual contents.
The training supervisor's completion flag alone is insufficient evidence.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import REPO, Config, import_file, read_tsv, save_json, sha256
from regions import SpeciesGroupWeighting
from validation_history import SavedValidationHistory


class CompletionAudit:
    """Check records, fits, predictions, budgets and W&B against fixed requirements."""

    def __init__(self, config):
        self.config = config
        self.results = config.path_for("results")
        self.evidence = {}

    def require(self, name, condition, detail):
        self.evidence[name] = {"passed": bool(condition), "detail": detail}
        if not condition:
            raise AssertionError(f"Incomplete or inconsistent evidence: {name}")

    def read(self, path):
        return json.loads(Path(path).read_text())

    def audit(self, online=True):
        copies = {r["copy_id"]: r for r in self.config.copies()}
        self.require(
            "nine_species_database",
            len(copies) == 15615 and len({r["species"] for r in copies.values()}) == 9,
            {
                "copies": len(copies),
                "known_bases": sum(
                    len(r["sequence"]) - r["sequence"].count("N")
                    for r in copies.values()
                ),
            },
        )
        split_rows = read_tsv(self.config.output / "splits.tsv")
        splits = {r["copy_id"]: r for r in split_rows}
        group_folds = defaultdict(set)
        for r in split_rows:
            group_folds[r["related_group"]].add(r["fold"])
        self.require(
            "complete_grouped_split",
            set(splits) == set(copies)
            and all(len(x) == 1 for x in group_folds.values()),
            {"groups": len(group_folds), "all_copies_retained": True},
        )
        for receipt_name in [
            "split_audit.json",
            "pair_audit.json",
            "tree_integrity.json",
        ]:
            receipt = self.read(self.config.output / receipt_name)
            self.require(
                receipt_name + ":status",
                receipt["status"] == "passed"
                and receipt["config_sha256"] == sha256(self.config.path),
                "current configuration",
            )
            for path, digest in receipt["artifact_sha256"].items():
                self.require(
                    receipt_name + ":" + path,
                    sha256(REPO / path) == digest,
                    "actual artifact checksum",
                )
        for fold in ["train", "validation", "test"]:
            rows = read_tsv(self.config.output / f"{fold}_pairs.tsv")
            directions = defaultdict(set)
            valid = True
            for row in rows:
                directions[row["pair_id"]].add(row["direction"])
                source, target = row["source_id"], row["target_id"]
                valid &= splits[source]["fold"] == splits[target]["fold"] == fold
                valid &= (
                    row["source_group"] == splits[source]["related_group"]
                    and row["target_group"] == splits[target]["related_group"]
                )
                x = copies[source]["sequence"]
                y = copies[target]["sequence"][
                    int(row["target_start"]) : int(row["target_end"])
                ]
                valid &= (
                    0 <= int(row["source_start"]) < int(row["source_end"]) <= len(x)
                )
                valid &= len(y) == int(row["target_length"]) and len(y) - y.count(
                    "N"
                ) == int(row["target_known_bases"])
                valid &= (
                    int(row["shared_known_bases"])
                    >= self.config.values["processing"]["selected_min_shared_bases"]
                )
                valid &= (
                    math.isfinite(float(row["distance"]))
                    and float(row["distance"]) >= 0
                )
                if fold != "train":
                    valid &= "N" not in x + y
            self.require(
                fold + ":pair_integrity",
                valid and all(x == {"0", "1"} for x in directions.values()),
                {"directed_pairs": len(rows), "unordered_pairs": len(directions)},
            )
            weights = SpeciesGroupWeighting.weights(rows)
            species_weights = defaultdict(float)
            for row, weight in zip(rows, weights):
                species_weights[row["target_species"]] += weight
            self.require(
                fold + ":species_weighting",
                len(species_weights) == 9
                and np.allclose(list(species_weights.values()), 1 / 9, rtol=1e-10),
                dict(species_weights),
            )
        pilot = self.read(self.results / "pilot_report.json")
        self.require(
            "bounded_successful_pilot",
            pilot["status"] == "passed"
            and pilot["total_wall_seconds_including_interrupted_attempt_and_startup"]
            < 1800,
            {
                "seconds_including_retries": pilot[
                    "total_wall_seconds_including_interrupted_attempt_and_startup"
                ],
                "runs": len(pilot["runs"]),
            },
        )
        runs = self.read(self.results / "full_training_results.json")
        expected = {
            (m, seed)
            for m in ["with_CNN", "without_CNN"]
            for seed in self.config.values["train"]["seeds"]
        }
        self.require(
            "six_complete_runs",
            len(runs) == 6
            and {(r["settings"]["model"], r["settings"]["seed"]) for r in runs}
            == expected,
            sorted(expected),
        )
        published_histories = self.read(
            self.results / "benchmark/complete_validation_histories.json"
        )
        for run in runs:
            name = f"{run['settings']['model']}_seed{run['settings']['seed']}"
            directory = Path(run["directory"])
            trace = [
                json.loads(line)
                for line in (directory / "trace.jsonl").read_text().splitlines()
            ]
            training = [r for r in trace if r["kind"] == "train"]
            history = SavedValidationHistory.read(run)
            self.require(
                name + ":complete_published_validation_history",
                published_histories[name] == history,
                {
                    "final_record_recovered_from_checkpoint": history[
                        "final_record_recovered_from_checkpoint"
                    ],
                    "original_trace_unchanged": True,
                },
            )
            validation = history["records"]
            selected = min(validation, key=lambda r: r["balanced_bits_per_base"])
            finite = all(
                math.isfinite(r["loss_bits_per_base"])
                and math.isfinite(r["gradient_norm_before_clip"])
                for r in training
            )
            self.require(
                name + ":actual_training",
                run["status"] == "passed"
                and run["steps"] > self.config.values["train"]["pilot_steps"]
                and finite,
                {
                    "steps": run["steps"],
                    "tokens": run["processed_target_tokens"],
                    "stop_reason": run["stop_reason"],
                },
            )
            self.require(
                name + ":improved_validation",
                run["best_step"] > 0
                and run["best_validation_bits_per_base"]
                < run["initial_validation"]["balanced_bits_per_base"],
                {
                    "initial": run["initial_validation"]["balanced_bits_per_base"],
                    "best": run["best_validation_bits_per_base"],
                },
            )
            self.require(
                name + ":validation_selection",
                selected["step"] == run["best_step"]
                and selected["balanced_bits_per_base"]
                == run["best_validation_bits_per_base"],
                {"selected_validation_step": selected["step"]},
            )
            self.require(
                name + ":budget",
                0
                < run["processed_target_tokens"]
                <= self.config.values["train"]["target_token_budget"]
                and run["stop_reason"]
                in {"target_token_budget", "validation_early_stopping"},
                "predeclared token ceiling or validation stopping",
            )
            self.require(
                name + ":checkpoint",
                sha256(directory / "best.pt") == run["checkpoint_sha256"],
                str(directory / "best.pt"),
            )
        report = self.read(self.results / "benchmark/report.json")
        self.require(
            "completed_benchmark",
            report["status"] == "completed" and len(report["neural_runs"]) == 6,
            {"report_sha256": sha256(self.results / "benchmark/report.json")},
        )
        manifest = read_tsv(self.config.output / "test_pairs.tsv")
        keys = [(r["pair_id"], r["direction"]) for r in manifest]
        weights = np.array(SpeciesGroupWeighting.weights(manifest))
        scores = {}
        immutable = [
            "source_id",
            "target_id",
            "source_start",
            "source_end",
            "target_start",
            "target_end",
            "source_group",
            "target_group",
            "target_species",
        ]
        files = [
            (
                "classical",
                self.results / "benchmark/baseline_test_scores.tsv",
                report["baseline"]["metrics"]["balanced_bits_per_base"],
            )
        ]
        files += [
            (
                f"{r['model']}_seed{r['seed']}",
                self.results
                / f"benchmark/{r['model']}_seed{r['seed']}_test_scores.tsv",
                r["metrics"]["balanced_bits_per_base"],
            )
            for r in report["neural_runs"]
        ]
        for label, path, metric in files:
            rows = read_tsv(path)
            valid = [(r["pair_id"], r["direction"]) for r in rows] == keys
            for expected_row, actual in zip(manifest, rows):
                valid &= all(expected_row[key] == actual[key] for key in immutable)
                valid &= float(expected_row["distance"]) == float(actual["distance"])
                valid &= int(actual["scored_known_bases"]) == int(
                    expected_row["target_known_bases"]
                )
                bits = float(actual["nll_nats"]) / (
                    math.log(2) * int(actual["scored_known_bases"])
                )
                valid &= (
                    math.isfinite(bits)
                    and abs(bits - float(actual["bits_per_base"])) < 1e-10
                )
            values = np.array([float(r["bits_per_base"]) for r in rows])
            scores[label] = float(np.dot(weights, values))
            self.require(
                label + ":shared_test_scores",
                valid and abs(scores[label] - metric) < 1e-10,
                {
                    "pairs": len(rows),
                    "recomputed_balanced_bits_per_base": scores[label],
                },
            )
        fit = report["baseline"]["fit"]
        fit_pairs = self.read(self.results / "baseline/fit_pairs.json")
        self.require(
            "training_only_baseline_fit",
            not fit["test_or_validation_used_for_fit"]
            and all(
                splits[r["source_id"]]["fold"]
                == splits[r["target_id"]]["fold"]
                == "train"
                for r in fit_pairs
            ),
            {
                "fit_pairs": len(fit_pairs),
                "optimizer_success": fit["optimizer_success"],
                "active_rate_bound": fit["rate_at_numerical_bound"],
            },
        )
        manifest_by_key = {(r["pair_id"], str(r["direction"])): r for r in manifest}
        generation_keys = None
        for run in report["neural_runs"]:
            label = f"{run['model']}_seed{run['seed']}"
            samples = self.read(self.results / f"benchmark/{label}_samples.json")
            valid = (
                len(samples)
                == self.config.values["train"]["generation_pairs"]
                * self.config.values["train"]["generation_samples_per_pair"]
            )
            valid &= all(
                len(r["generated_sequence"]) == r["observed_target_length"]
                and not set(r["generated_sequence"]) - set("ACGT")
                for r in samples
            )
            repetitions = defaultdict(list)
            for sample in samples:
                key = (sample["pair_id"], str(sample["direction"]))
                row = manifest_by_key[key]
                repetitions[key].append(sample["sample"])
                expected_source = copies[row["source_id"]]["sequence"][
                    int(row["source_start"]) : int(row["source_end"])
                ]
                expected_target = copies[row["target_id"]]["sequence"][
                    int(row["target_start"]) : int(row["target_end"])
                ]
                valid &= sample["source_id"] == row["source_id"]
                valid &= sample["target_id"] == row["target_id"]
                valid &= sample["source_observed_region"] == expected_source
                valid &= sample["observed_target_region"] == expected_target
                valid &= float(sample["distance"]) == float(row["distance"])
            if generation_keys is None:
                generation_keys = set(repetitions)
            valid &= set(repetitions) == generation_keys
            valid &= len(repetitions) == self.config.values["train"]["generation_pairs"]
            valid &= all(
                sorted(v)
                == list(
                    range(self.config.values["train"]["generation_samples_per_pair"])
                )
                for v in repetitions.values()
            )
            self.require(
                label + ":generation",
                valid,
                {"samples": len(samples), "biological_EOS": False},
            )
        ledger = self.read(self.results / "campaign_budget.json")
        finished = self.read(self.results / "benchmark_process.json")
        diagnostics = self.read(self.results / "benchmark/additional_diagnostics.json")
        self.require(
            "completed_secondary_diagnostics",
            diagnostics["status"] == "completed"
            and diagnostics["benchmark_report_sha256"]
            == sha256(self.results / "benchmark/report.json")
            and diagnostics["generation_comparisons"]
            == (
                len(runs)
                * self.config.values["train"]["generation_pairs"]
                * self.config.values["train"]["generation_samples_per_pair"]
                * 3
            ),
            {
                "generation_comparisons": diagnostics["generation_comparisons"],
                "secondary_equal_subfamily_bits_per_base": diagnostics[
                    "secondary_equal_subfamily_bits_per_base"
                ],
            },
        )
        for filename, digest in diagnostics["diagnostic_artifacts_sha256"].items():
            self.require(
                "secondary_diagnostic:" + filename,
                sha256(self.results / "benchmark" / filename) == digest,
                "actual artifact checksum",
            )
        rendered = self.read(self.results / "benchmark/report_artifacts.json")
        self.require(
            "completed_readable_reports",
            rendered["status"] == "completed"
            and rendered["benchmark_report_sha256"]
            == sha256(self.results / "benchmark/report.json")
            and rendered["additional_diagnostics_sha256"]
            == sha256(self.results / "benchmark/additional_diagnostics.json"),
            "Main report, companion diagnostics and exportable generation figure",
        )
        for path, digest in rendered["artifact_sha256"].items():
            self.require(
                "report_artifact:" + path,
                sha256(path) == digest,
                "actual artifact checksum",
            )
        applied = self.read(self.results / "benchmark/applied_training_coverage.json")
        for run in runs:
            name = f"{run['settings']['model']}_seed{run['settings']['seed']}"
            item = applied[name]
            self.require(
                name + ":reported_applied_training_coverage",
                item["run_result_sha256"]
                == sha256(Path(run["directory"]) / "result.json")
                and item["train_manifest_sha256"]
                == sha256(self.config.output / "train_pairs.tsv")
                and item["processed_target_tokens"] == run["processed_target_tokens"]
                and item["known_target_tokens"] == run["known_target_tokens"]
                and 0
                < item["applied_unique_directed_pairs"]
                <= run["unique_training_pairs"]
                and item["optimizer_updates_during_replay"] == 0,
                item,
            )
        prediction = self.read(self.results / "prediction_example.json")
        prediction_check = self.read(
            self.results / "prediction_example_verification.json"
        )
        self.require(
            "usable_completed_model_prediction",
            prediction_check["status"] == "passed"
            and prediction_check["prediction_output_sha256"]
            == sha256(self.results / "prediction_example.json")
            and prediction_check["checkpoint_sha256"]
            in {r["checkpoint_sha256"] for r in runs}
            and len(prediction["generated_sequences"])
            == prediction_check["generated_samples"]
            and all(
                len(s) == prediction_check["provided_target_length"]
                and set(s) <= set("ACGT")
                for s in prediction["generated_sequences"]
            ),
            "Completed checkpoint interface check; training-pair condition, not test evidence",
        )
        end = max(
            finished["start_unix"] + finished["elapsed_seconds"],
            diagnostics["end_unix"],
            rendered["end_unix"],
        )
        self.require(
            "total_time_limit",
            finished["status"] == "finished" and end < ledger["deadline_unix"],
            {
                "campaign_hours": (end - ledger["start_unix"]) / 3600,
                "exclusive_limit_hours": 12,
            },
        )
        seed_differences = [
            scores[f"without_CNN_seed{s}"] - scores[f"with_CNN_seed{s}"]
            for s in self.config.values["train"]["seeds"]
        ]
        comparison = {
            "paired_seed_improvements_from_CNN": dict(
                zip(map(str, self.config.values["train"]["seeds"]), seed_differences)
            ),
            "mean_improvement_bits_per_base": float(np.mean(seed_differences)),
            "sample_standard_deviation_across_seeds": float(
                np.std(seed_differences, ddof=1)
            ),
            "group_interval_conditions_on_the_observed_seed_average": True,
            "three_training_seeds_do_not_precisely_estimate_seed_uncertainty": True,
        }
        discarded = []
        for failure_path in sorted(
            self.config.path_for("checkpoints").glob("full_*/failure.json")
        ):
            failure = self.read(failure_path)
            discarded.append(
                {
                    "directory": str(failure_path.parent),
                    "steps": failure["step"],
                    "target_tokens": failure["target_tokens"],
                    "checkpoint_preserved": (
                        failure_path.parent / "interrupted.pt"
                    ).exists(),
                }
            )
        exposure = {
            "completed_full_run_target_tokens": sum(
                r["processed_target_tokens"] for r in runs
            ),
            "discarded_full_attempts": discarded,
            "total_full_optimizer_target_tokens_including_discarded_attempts": (
                sum(r["processed_target_tokens"] for r in runs)
                + sum(r["target_tokens"] for r in discarded)
            ),
            "pilot_and_disposable_overfit_exposure_reported_separately": True,
        }
        self.require(
            "reported_full_training_exposure",
            rendered["full_training_exposure"] == exposure,
            exposure,
        )
        save_json(self.results / "benchmark/seed_comparison.json", comparison)
        if online:
            tracking = import_file(
                "completion_wandb_settings",
                REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py",
            )
            tracker = tracking.WandbTracker({"mode": "online"}, self.config.output)
            import wandb

            api = wandb.Api(overrides={"base_url": tracker.base_url}, timeout=30)
            for run in runs:
                remote = api.run(run["wandb_path"])
                self.require(
                    run["wandb_path"] + ":online_summary",
                    remote.summary.get("status") == "completed"
                    and remote.summary.get("checkpoint_sha256")
                    == run["checkpoint_sha256"],
                    {"online_state": remote.state, "url": run["wandb_url"]},
                )
        result = {
            "status": "passed",
            "all_requirements_passed": True,
            "online_summaries_verified": online,
            "evidence": self.evidence,
            "seed_comparison": comparison,
            "full_training_exposure": exposure,
            "config_sha256": sha256(self.config.path),
            "audit_source_sha256": sha256(__file__),
        }
        save_json(self.results / "completion_audit.json", result)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "checks": len(self.evidence),
                    "seed_comparison": comparison,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--skip-online",
        action="store_true",
        help="Local review only; this cannot establish online completion",
    )
    args = parser.parse_args()
    audit = CompletionAudit(Config(args.config))
    try:
        audit.audit(online=not args.skip_online)
    except Exception as error:
        save_json(
            audit.results / "completion_audit.json",
            {
                "status": "incomplete",
                "error_type": type(error).__name__,
                "reason": str(error),
                "evidence": audit.evidence,
            },
        )
        raise

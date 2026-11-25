"""Summarize preparation and measured historical timing; never start training."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_fragment_matplotlib")
import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np
from Bio import Phylo
from common import EXPERIMENT, REPO, Config, import_file, read_tsv, save_json, sha256


class RuntimeEstimate:
    """Estimate from training-only intervals, excluding validation wait time.

    The old logger records a training timestamp BEFORE validation. Therefore
    the interval following a validation row includes validation overhead and
    cannot be interpreted as optimizer throughput. Estimates are provisional:
    revised objective, lengths, caching and validation population can alter speed.
    """

    def __init__(self, config):
        self.config = config

    def run(self):
        root = REPO / "test/2026-11-13_ltr10_evolution/model/checkpoints/v3"
        rows = []
        for model in ["M2", "M3"]:
            for seed in self.config.values["train"]["seeds"]:
                path = root / f"{model}_seed{seed}"
                result = json.loads((path / "result.json").read_text())
                trace = [
                    json.loads(s)
                    for s in (path / "trace.jsonl").read_text().splitlines()
                ]
                seconds = tokens = 0
                for previous, current in itertools.pairwise(trace):
                    if (
                        "validation_bits_per_base" not in previous
                        and "train_nll_nats_per_base" in current
                    ):
                        seconds += (
                            current["elapsed_seconds"] - previous["elapsed_seconds"]
                        )
                        tokens += (
                            current["processed_target_tokens"]
                            - previous["processed_target_tokens"]
                        )
                rate = tokens / seconds
                calls = sum("validation_bits_per_base" in r for r in trace)
                overhead = (
                    result["runtime_seconds"] - result["processed_target_tokens"] / rate
                ) / calls
                rows.append(
                    {
                        "model": model,
                        "seed": seed,
                        "estimated_tokens_per_second": rate,
                        "estimated_validation_checkpoint_overhead_seconds": overhead,
                        "observed_training_only_seconds": seconds,
                        "observed_training_only_tokens": tokens,
                        "trace": str(path / "trace.jsonl"),
                        "trace_sha256": sha256(path / "trace.jsonl"),
                    }
                )
        # The illustrative validation size comes from an unapproved preview,
        # so it cannot finalize a budget or a validation schedule.
        old_validation = read_tsv(
            self.config.path_for("historical") / "validation_pairs.tsv"
        )
        old_size = sum(r["subfamily"] == "LTR10C" for r in old_validation)
        previews = json.loads(
            (self.config.output / "split_diagnostics.json").read_text()
        )
        example = next(r for r in previews["sensitivity"] if r["identity"] == 0.95)
        example = next(
            r
            for r in example["folds"]["validation"]["sensitivity"]
            if r["min_shared_bases"] == 150 and r["max_relative_distance_spread"] == 0.2
        )
        proposed_size = 2 * example["candidate_pairs"]
        scenarios = []
        for target_tokens in [20_000_000, 100_000_000, 200_000_000]:
            training = sum(
                target_tokens / r["estimated_tokens_per_second"] for r in rows
            )
            overhead = (
                sum(r["estimated_validation_checkpoint_overhead_seconds"] for r in rows)
                * proposed_size
                / old_size
            )
            scenarios.append(
                {
                    "target_tokens_per_run": target_tokens,
                    "runs": len(rows),
                    "training_only_minutes": training / 60,
                    "with_10_validations_minutes": (training + 10 * overhead) / 60,
                    "with_20_validations_minutes": (training + 20 * overhead) / 60,
                }
            )
        result = {
            "status": "provisional_estimate_not_measurement_of_revised_model",
            "measurements": rows,
            "scenarios": scenarios,
            "illustrative_validation_directed_pairs": proposed_size,
            "timing_assumes_unchanged_batch_size_and_similar_lengths": True,
            "includes_new_pilot_baseline_fit_WandB_startup": False,
            "previous_token_ceiling_did_not_establish_convergence": True,
            "chosen_compute_budget_gpu_hours": self.config.values["decisions"][
                "compute_budget_gpu_hours"
            ],
            "chosen_compute_budget_wall_hours": self.config.values["decisions"].get(
                "compute_budget_wall_hours"
            ),
            "compute_budget_bound": self.config.values["decisions"].get(
                "compute_budget_bound"
            ),
            "compute_budget_scope": self.config.values["decisions"].get(
                "compute_budget_scope"
            ),
            "pilot_budget_minutes": self.config.values["decisions"].get(
                "pilot_budget_minutes"
            ),
            "pilot_budget_bound": self.config.values["decisions"].get(
                "pilot_budget_bound"
            ),
        }
        save_json(self.config.path_for("results") / "runtime_estimates.json", result)
        return result


class PreparationSummary:
    """Expose limitations in a figure and bind the preparation to source hashes."""

    def __init__(self, config):
        self.config = config
        self.results = config.path_for("results")
        self.results.mkdir(parents=True, exist_ok=True)

    def run(self):
        output = self.config.output
        tree = json.loads((output / "independent_tree_diagnostics.json").read_text())
        alignment = read_tsv(output / "independent_alignment_pairs.tsv")
        agreement = np.array(
            [
                float(r["coordinate_agreement"])
                for r in alignment
                if r["coordinate_agreement"]
            ]
        )
        splits = json.loads((output / "split_diagnostics.json").read_text())
        validation = import_file(
            "fragment_report_tree_index",
            REPO
            / "data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/validate.py",
        )
        first = validation.TreeIndex(Phylo.read(output / "joint_occ50.nwk", "newick"))
        second = validation.TreeIndex(
            Phylo.read(output / "subset_iqtree_informative.treefile", "newick")
        )
        distances = np.array(
            [
                [
                    first.distance(r["left"], r["right"]),
                    second.distance(r["left"], r["right"]),
                ]
                for r in alignment
            ]
        )
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
        axes[0].bar(
            [str(int(100 * r["identity"])) + "%" for r in splits["sensitivity"]],
            [
                r["cross_fold_retrieved_edges_at_95_percent"]
                for r in splits["sensitivity"]
            ],
            color="#4169A1",
        )
        axes[0].set(
            xlabel="Grouping threshold",
            ylabel="Retrieved 95% matches across folds",
            title="Conservative grouping limits overlap",
        )
        axes[1].hist(agreement * 100, bins=np.linspace(0, 100, 31), color="#408B7E")
        axes[1].axvline(
            np.median(agreement) * 100,
            color="black",
            linestyle="--",
            label=f"Median {np.median(agreement):.1%}",
        )
        axes[1].set(
            xlabel="Shared alignment links / union (%)",
            ylabel="Sequence pairs",
            title="Alignment sensitivity in diverse panel",
        )
        axes[1].legend(frameon=False)
        axes[2].hexbin(
            distances[:, 0],
            distances[:, 1],
            gridsize=45,
            mincnt=1,
            bins="log",
            cmap="magma",
        )
        axes[2].set(
            xlabel="Full-cohort FastTree distance",
            ylabel="Independent-panel IQ-TREE distance",
            title="Distances are not stable across methods",
        )
        fig.suptitle(
            "Preparation diagnostics — no predictive model has been trained",
            fontsize=13,
        )
        fig.savefig(self.results / "preparation_qc.png", dpi=170)
        plt.close(fig)
        # This records that review is still required. No arbitrary numeric pass
        # cutoff is retrospectively invented from the observed diagnostics.
        save_json(
            output / "tree_validation.json",
            {
                "status": "not_validated",
                "config_sha256": sha256(self.config.path),
                "reason": "Alignment and tree sensitivity must be resolved before distance labels are frozen",
                "independent_diagnostics_sha256": sha256(
                    output / "independent_tree_diagnostics.json"
                ),
                "median_panel_coordinate_agreement": tree[
                    "median_pair_alignment_coordinate_agreement"
                ],
            },
        )
        runtime = RuntimeEstimate(self.config).run()
        code = list(EXPERIMENT.rglob("*.py")) + list(
            (
                REPO
                / "data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts"
            ).glob("*.py")
        )
        dependencies = [
            REPO / "test/2026-11-13_ltr10_evolution/model/borzoi_convolution.py",
            REPO / "test/2026-11-13_ltr10_evolution/scripts/verify_convolution_tf.py",
            REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py",
            REPO / "tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py",
        ]
        artifacts = [
            "inventory.json",
            "containment_audit.json",
            "joint_tree_audit.json",
            "independent_tree_diagnostics.json",
            "pair_diagnostics.json",
            "split_diagnostics.json",
            "features/validation.json",
            "wandb_preflight.json",
            "software_versions.json",
        ]
        receipt = {
            "status": "preparation_completed_training_not_ready",
            "training_started": False,
            "config_sha256": sha256(self.config.path),
            "source_sha256": {
                str(p.relative_to(REPO)): sha256(p) for p in code + dependencies
            },
            "artifact_sha256": {name: sha256(output / name) for name in artifacts},
            "runtime_estimates": runtime["scenarios"],
        }
        save_json(self.results / "preparation_receipt.json", receipt)
        print(
            json.dumps(
                {
                    "status": receipt["status"],
                    "runtime_scenarios": runtime["scenarios"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    PreparationSummary(Config(args.config)).run()

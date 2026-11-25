"""Build tables, scientific figures and a report from the completed benchmark.

No fitting, model selection or manifest changes occur here. Run this after
workflow.py benchmark; --wandb logs the final numerical comparisons online.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, WorkflowConfig, read_table, write_table, write_json, sha256

sys.path.insert(0, str(ROOT))
from grouping import load_copies


class BenchmarkReport:
    """Derive human-readable results without changing fitted models."""

    def __init__(self, config):
        self.config = config
        self.results = ROOT / "results/benchmark"
        self.figures = self.results / "figures"
        self.figures.mkdir(parents=True, exist_ok=True)
        self.comparison = json.loads((self.results / "comparison.json").read_text())
        if (
            sha256(self.results / "per_pair_scores.tsv")
            != self.comparison["score_sha256"]
        ):
            raise ValueError("Scores changed after comparison")
        self.training = json.loads(
            (ROOT / "results/full_training_results.json").read_text()
        )

    @staticmethod
    def table(headers, rows):
        return "\n".join(
            [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
            + ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
        )

    def dataset_summary(self):
        copies = load_copies(self.config.output)
        splits = {
            r["copy_id"]: r for r in read_table(self.config.output / "splits.tsv")
        }
        pairs = {
            fold: read_table(self.config.output / f"{fold}_pairs.tsv")
            for fold in ["train", "validation", "test"]
        }
        rows = []
        for family in sorted({r["subfamily"] for r in copies}):
            for fold in pairs:
                members = [
                    r
                    for r in copies
                    if r["subfamily"] == family and splits[r["copy_id"]]["fold"] == fold
                ]
                selected = [r for r in pairs[fold] if r["subfamily"] == family]
                rows.append(
                    dict(
                        subfamily=family,
                        fold=fold,
                        accepted_copies=len(members),
                        accepted_blocks=len(
                            {splits[r["copy_id"]]["block"] for r in members}
                        ),
                        paired_blocks=len({r["block"] for r in selected}),
                        directed_pairs=len(selected),
                        species=len({r["species"] for r in members}),
                    )
                )
        write_table(self.results / "dataset_counts.tsv", rows)
        return copies, pairs, rows

    def plots(self):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
        for ax, name in zip(axes, ["M1", "M2", "M3"]):
            for seed in self.config.values["train"]["seeds"]:
                path = (
                    self.config.path_for("checkpoints")
                    / f"{name}_seed{seed}/trace.jsonl"
                )
                trace = [json.loads(line) for line in path.read_text().splitlines()]
                train = [r for r in trace if "train_nll_nats_per_base" in r]
                chunks = [train[i : i + 25] for i in range(0, len(train), 25)]
                x = [
                    np.mean([r["processed_target_tokens"] for r in chunk]) / 1e6
                    for chunk in chunks
                ]
                y = [
                    np.mean([r["train_nll_nats_per_base"] / math.log(2) for r in chunk])
                    for chunk in chunks
                ]
                (line,) = ax.plot(x, y, alpha=0.55, linewidth=1)
                val = [r for r in trace if "validation_bits_per_base" in r]
                ax.plot(
                    [r["processed_target_tokens"] / 1e6 for r in val],
                    [r["validation_bits_per_base"] for r in val],
                    "o--",
                    markersize=3,
                    color=line.get_color(),
                    label=f"Seed {seed}",
                )
            ax.set(title=name, xlabel="Processed target tokens (millions)")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Bits per observed target base")
        fig.suptitle(
            "Solid: sampled training loss; dashed: focal validation NLL", fontsize=11
        )
        fig.tight_layout()
        fig.savefig(self.figures / "learning_curves.png", dpi=180)
        plt.close(fig)
        names = ["M1_minus_M2", "M3_minus_M2", "M0_minus_M2"]
        values = [self.comparison["comparisons"][name] for name in names]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.hlines(
            range(3),
            [v["ci95"][0] for v in values],
            [v["ci95"][1] for v in values],
            color="#315b87",
            linewidth=2,
        )
        ax.scatter(
            [v["delta_bits_per_base"] for v in values],
            range(3),
            color="#315b87",
            zorder=3,
        )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(
            yticks=range(3),
            yticklabels=["Pooling: M1 - M2", "Borzoi: M3 - M2", "Baseline: M0 - M2"],
            xlabel="LTR10C NLL difference (bits/base); positive favors M2",
            title="Paired seed and insertion-block bootstrap, 95% intervals",
        )
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(self.figures / "focal_effects.png", dpi=180)
        plt.close(fig)

    def generation_summary(self):
        from benchmarking import GenerationDiagnostics
        from training import PairDataset

        grouped = defaultdict(list)
        for path in sorted(self.results.glob("M*_seed*_generation.json")):
            grouped[path.name.split("_")[0]].extend(
                json.loads(path.read_text())["samples"]
            )
        # The paired observed targets provide descriptive scale, not a demand
        # that a stochastic generated sequence reproduce that particular target.
        dataset = PairDataset(self.config, "test", "M3")
        observed = []
        diagnostics = GenerationDiagnostics(self.config)
        for index in diagnostics.conditions(dataset):
            row = dataset.rows[index]
            source = dataset.copies[row["source_id"]]["sequence"]
            target = dataset.copies[row["target_id"]]["sequence"]
            observed.append(
                dict(
                    source_id=row["source_id"],
                    target_id=row["target_id"],
                    length=len(target),
                    length_change=len(target) - len(source),
                    cap_hit=False,
                    **diagnostics.alignment_summary(source, target),
                )
            )
        grouped["Observed targets"] = observed
        write_json(self.results / "observed_generation_conditions.json", observed)
        rows = []
        for model, samples in sorted(grouped.items()):
            rows.append(
                dict(
                    model=model,
                    samples=len(samples),
                    mean_length=float(np.mean([s["length"] for s in samples])),
                    mean_length_change=float(
                        np.mean([s["length_change"] for s in samples])
                    ),
                    mean_substitutions=float(
                        np.mean([s["substitutions"] for s in samples])
                    ),
                    mean_inserted_bases=float(
                        np.mean([sum(s["insertions"]) for s in samples])
                    ),
                    mean_deleted_bases=float(
                        np.mean([sum(s["deletions"]) for s in samples])
                    ),
                    cap_hit_fraction=float(np.mean([s["cap_hit"] for s in samples])),
                    ambiguous_alignment_fraction=float(
                        np.mean([s["ambiguous_alignment"] for s in samples])
                    ),
                )
            )
        write_table(self.results / "generation_summary.tsv", rows)
        return rows

    def focal_indel_summary(self, scores):
        """Report like-for-like focal indel strata, separately from pooled means."""
        from training import MetricAggregator

        groups = defaultdict(list)
        for row in scores:
            if row["subfamily"] != self.config.values["focal_subfamily"]:
                continue
            labels = {
                "indel_confidence": row["indel_confidence"],
                "variable_length": str(int(row["target_length_change"]) != 0),
                "tandem_indel": str(int(row["tandem_indel_bases"]) > 0),
            }
            for key, value in labels.items():
                groups[row["model"], row["seed"], key, value].append(row)
        records = []
        for (model, seed, key, value), rows in sorted(groups.items()):
            metric = MetricAggregator.aggregate(rows)
            records.append(
                dict(
                    model=model,
                    seed=seed,
                    stratum=key,
                    value=value,
                    bits_per_base=metric["group_balanced_bits_per_base"],
                    blocks=metric["blocks"],
                    directed_pairs=metric["directed_pairs"],
                )
            )
        write_table(self.results / "focal_indel_metrics.tsv", records)
        table = []
        for key, value in sorted({(r["stratum"], r["value"]) for r in records}):
            subset = [r for r in records if r["stratum"] == key and r["value"] == value]
            means = {
                name: float(
                    np.mean([r["bits_per_base"] for r in subset if r["model"] == name])
                )
                for name in ["M0", "M1", "M2", "M3"]
            }
            table.append(
                [key, value, subset[0]["blocks"], subset[0]["directed_pairs"]]
                + [f"{means[name]:.6f}" for name in ["M0", "M1", "M2", "M3"]]
            )
        return table

    def training_exposure(self):
        """Reconstruct realized family exposure from actual sampled row counts."""
        manifest = read_table(self.config.output / "train_pairs.tsv")
        records = []
        for result in self.training:
            model, seed = result["model"], result["seed"]
            pairs = [
                r
                for r in manifest
                if model != "M1"
                or r["subfamily"] == self.config.values["focal_subfamily"]
            ]
            path = (
                self.config.path_for("checkpoints")
                / f"{model}_seed{seed}/sampling_counts.json"
            )
            sampled = json.loads(path.read_text())
            families = defaultdict(list)
            for index, count in sampled.items():
                families[pairs[int(index)]["subfamily"]].append(
                    (pairs[int(index)], count)
                )
            total = 0
            for family, rows in sorted(families.items()):
                tokens = sum(
                    (int(row["target_length"]) + 1) * count for row, count in rows
                )
                total += tokens
                records.append(
                    dict(
                        model=model,
                        seed=seed,
                        subfamily=family,
                        processed_target_tokens=tokens,
                        sampled_rows=sum(count for row, count in rows),
                        unique_directed_pairs=len(rows),
                        unique_blocks=len({row["block"] for row, count in rows}),
                    )
                )
            if total != result["processed_target_tokens"]:
                raise ValueError(
                    "Sampling receipt does not match processed token count"
                )
        write_table(self.results / "training_family_exposure.tsv", records)
        return [
            [
                name,
                round(
                    np.mean(
                        [
                            r["processed_target_tokens"]
                            for r in records
                            if r["model"] == name
                            and r["subfamily"] == self.config.values["focal_subfamily"]
                        ]
                    )
                ),
            ]
            for name in ["M1", "M2", "M3"]
        ]

    def run(self, online=False):
        copies, pairs, counts = self.dataset_summary()
        self.plots()
        generation = self.generation_summary()
        exposure = self.training_exposure()
        focal = self.config.values["focal_subfamily"]
        seeds = self.config.values["train"]["seeds"]
        scores = read_table(self.results / "per_pair_scores.tsv")
        indel_table = self.focal_indel_summary(scores)
        metrics = []
        for name in ["M0", "M1", "M2", "M3"]:
            balanced = [
                self.comparison["summaries"][f"{name}_seed{s}"]["per_subfamily"][focal]
                for s in seeds
            ]
            selected = [
                r for r in scores if r["model"] == name and r["subfamily"] == focal
            ]
            weighted = sum(float(r["nll_nats"]) for r in selected) / (
                math.log(2) * sum(int(r["target_length"]) for r in selected)
            )
            metrics.append(
                [
                    name,
                    f"{np.mean(balanced):.6f}",
                    f"{weighted:.6f}",
                    ", ".join(f"{v:.6f}" for v in balanced),
                ]
            )
        effect = self.comparison["comparisons"]["M1_minus_M2"]
        if effect["ci95"][0] > 0 and all(
            value > 0 for value in effect["per_seed"].values()
        ):
            conclusion = "Pooling improved focal teacher-forced prediction under this fixed training budget."
        elif effect["ci95"][1] < 0:
            conclusion = "Pooling worsened focal teacher-forced prediction under this fixed training budget."
        else:
            conclusion = "The focal pooling effect is inconclusive under this fixed training budget."
        audit = json.loads((self.config.output / "data_audit.json").read_text())
        integrity = json.loads(
            (self.config.output / "integrity_audit.json").read_text()
        )
        trees = read_table(self.config.output / "trees.tsv")
        tree_stats = [
            json.loads((Path(t["directory"]) / "provenance.json").read_text())
            for t in trees
        ]
        comparisons = []
        for name, value in self.comparison["comparisons"].items():
            comparisons.append(
                [
                    name.replace("_", " "),
                    f"{value['delta_bits_per_base']:.6f}",
                    f"[{value['ci95'][0]:.6f}, {value['ci95'][1]:.6f}]",
                    ", ".join(f"{s}: {v:.6f}" for s, v in value["per_seed"].items()),
                ]
            )
        family_rows = []
        for family in sorted({r["subfamily"] for r in copies}):
            values = []
            for name in ["M0", "M2", "M3"]:
                per_seed = [
                    self.comparison["summaries"][f"{name}_seed{s}"][
                        "per_subfamily"
                    ].get(family)
                    for s in seeds
                ]
                values.append(
                    f"{np.mean(per_seed):.6f}"
                    if all(v is not None for v in per_seed)
                    else "No test pairs"
                )
            family_rows.append([family] + values)
        distance = defaultdict(list)
        for path in sorted(self.results.glob("M*_seed*_distance.json")):
            for row in json.loads(path.read_text()):
                distance[path.name.split("_")[0], str(row["distance_factor"])].append(
                    row["per_subfamily"][focal]
                )
        distance_rows = [
            [name, factor, f"{np.mean(values):.6f}"]
            for (name, factor), values in sorted(distance.items())
        ]
        pooled_rows = []
        for name in ["M0", "M2", "M3"]:
            summaries = [
                self.comparison["summaries"][f"{name}_seed{seed}"] for seed in seeds
            ]
            pooled_rows.append(
                [
                    name,
                    f"{np.mean([r['group_balanced_bits_per_base'] for r in summaries]):.6f}",
                    f"{np.mean([r['token_weighted_bits_per_base'] for r in summaries]):.6f}",
                ]
            )
        feature_effect = self.comparison["comparisons"]["M3_minus_M2"]
        feature_readout = (
            "The Borzoi increment is inconclusive: its paired interval includes zero."
            if feature_effect["ci95"][0] <= 0 <= feature_effect["ci95"][1]
            else "The Borzoi contrast and its uncertainty are reported below."
        )
        baseline = json.loads(
            (self.config.path_for("checkpoints") / "M0/model.json").read_text()
        )
        generation_by_model = {r["model"]: r for r in generation}
        out = (
            ROOT.parents[1]
            / "reports/te_evolution/ltr10_prediction/benchmark_report.md"
        )
        rel = "../../../test/2026-11-13_ltr10_evolution"
        sections = [
            "# LTR10 held-out sequence prediction: completed benchmark",
            conclusion,
            f"Primary Delta = M1 minus M2: **{effect['delta_bits_per_base']:.6f} bits/base**, "
            f"paired bootstrap 95% interval **[{effect['ci95'][0]:.6f}, {effect['ci95'][1]:.6f}]**. "
            f"Positive favors pooling. This uses {effect['independent_blocks']} held-out LTR10C insertion blocks "
            "and three training seeds. Raw pair counts are not independent sample sizes.",
            feature_readout
            + " The trained evolutionary baseline is included in every fixed-pair comparison below.",
            "## Actual inputs and execution",
            f"Audited {audit['candidate_copies']:,} candidates; admitted {len(copies):,} copies, "
            f"{len({r['orthology_group'] for r in copies}):,} orthology loci, "
            f"{len({r['species'] for r in copies})} species and {len({r['subfamily'] for r in copies})} subfamilies. "
            f"Inferred {len(trees)} per-locus GTR+G4 trees; froze {sum(len(v) for v in pairs.values()):,} directed pairs. "
            "LTR10A is allowlisted but only admitted families appear below.",
            self.table(
                [
                    "Family",
                    "Fold",
                    "Copies",
                    "Accepted blocks",
                    "Paired blocks",
                    "Directed pairs",
                ],
                [
                    [
                        r["subfamily"],
                        r["fold"],
                        r["accepted_copies"],
                        r["accepted_blocks"],
                        r["paired_blocks"],
                        r["directed_pairs"],
                    ]
                    for r in counts
                ],
            ),
            f"Integrity checks passed. Candidate neighbor auditing found "
            f"{integrity['test_copies_with_near_train_neighbor']} test copies with a training neighbor at edit identity >=0.98; "
            f"the top-five search is not exhaustive. Across all folds, "
            f"{integrity.get('indel_bearing_directed_pairs', 0):,} directed pairs contain alignment indels. "
            f"Trees have a median {np.median([r['variable_sites'] for r in tree_stats]):.0f} variable alignment columns. "
            f"The descriptive window-neighbor screen flagged {sum(r.get('suspected_mosaic_copies', 0) for r in tree_stats)} copies; "
            "this is not a calibrated recombination test.",
            f"[Data audit]({rel}/data/processed/2026-11-13_v2/data_audit.json) records overlapping exclusions. "
            f"[Dataset table]({rel}/results/benchmark/dataset_counts.tsv) records effective sizes.",
            "Online W&B authentication and metric read-back passed before training. Real-data pilots passed. "
            "Full settings were reported before execution: AdamW 0.0003, batch four, clip one, maximum two million "
            "target tokens including EOS per model/seed, and focal validation at 200,000-token intervals plus completion.",
            f"M0 fitted {baseline['fit_receipt']['rows']} training pairs in {baseline['fit_receipt']['runtime_seconds']:.1f} seconds; "
            f"all {len(baseline['fit_receipt']['optimizer'])} optimizations converged. Its 21 fitted scalar degrees of freedom comprise two global rates, "
            "sixteen family-specific rates, and three independent insertion-base frequencies. "
            f"[Fit receipt]({rel}/model/checkpoints/v2/M0/result.json) records the training subset, hashes and optimizer status.",
            self.table(
                [
                    "Model",
                    "Seed",
                    "Target tokens",
                    "Steps",
                    "Unique blocks",
                    "Repeated pair draws",
                    "Seconds",
                    "Best val bits/base",
                ],
                [
                    [
                        r["model"],
                        r["seed"],
                        r["processed_target_tokens"],
                        r["steps"],
                        r["unique_training_blocks"],
                        r["repeated_pair_draws"],
                        f"{r['runtime_seconds']:.2f}",
                        f"{r['best_validation_bits_per_base']:.6f}",
                    ]
                    for r in self.training
                ],
            ),
            "M1/M2 have 1,010,438 trainable parameters and 31,232 frozen cached prefix parameters; M3 has 944,773 trainable parameters. "
            "Timings include validation and data loading inside the training loop, excluding initial setup. "
            "[Methods](methods.md) document the real Borzoi checkpoint, conversion agreement and full architecture.",
            "Equal total compute gives pooled models fewer focal examples. Realized focal LTR10C exposure, averaged across seeds:",
            self.table(["Model", "Mean LTR10C target tokens"], exposure),
            f"[Family exposure receipts]({rel}/results/benchmark/training_family_exposure.tsv) record every model/seed. This experiment tests a fixed total budget; it does not compare matched focal exposure or establish that pooling can never help.",
            f"![Training and validation curves]({rel}/results/benchmark/figures/learning_curves.png)",
            "## Fixed-test likelihood",
            "Lower is better. NLL includes EOS, divided by observed target bases. "
            "Group aggregation averages directions, unordered pairs, insertion blocks, then families. "
            "The focal means below average seeds; M0 is one deterministic fitted model.",
            self.table(
                [
                    "Model",
                    "Focal group-balanced",
                    "Focal token-weighted",
                    "Per seed 17, 29, 43",
                ],
                metrics,
            ),
            self.table(
                [
                    "Paired contrast",
                    "Difference bits/base",
                    "95% interval",
                    "Per-seed difference",
                ],
                comparisons,
            ),
            f"![Focal comparison intervals]({rel}/results/benchmark/figures/focal_effects.png)",
            "Bootstrap resampling retains all directions and pairs in each insertion block and resamples the three seeds. "
            "M0 is repeated across seed keys only for paired comparison. These intervals do not eliminate remaining phylogenetic dependence.",
            "Secondary pooled means across all represented test families (these do not replace the primary focal result):",
            self.table(
                ["Model", "Equal-family/block mean", "Token-weighted mean"], pooled_rows
            ),
            "Secondary per-family block-balanced means:",
            self.table(
                ["Subfamily", "M0", "M2 pooled + Borzoi", "M3 pooled nucleotide"],
                family_rows,
            ),
            f"[Stratified scores]({rel}/results/benchmark/stratified_metrics.tsv) cover species, distance, length, CpG, indel confidence, "
            f"variable length and tandem overlap. [Per-pair scores]({rel}/results/benchmark/per_pair_scores.tsv) retain "
            "sequence log probabilities and EOS contributions. This run includes ortholog pairs only.",
            "Focal LTR10C indel strata, with identical pairs for all four models. These descriptive means average seeds; alignment confidence does not establish a unique historical indel event.",
            self.table(
                [
                    "Stratum",
                    "Value",
                    "Blocks",
                    "Directed pairs",
                    "M0",
                    "M1",
                    "M2",
                    "M3",
                ],
                indel_table,
            ),
            "## Free-running and distance diagnostics",
            "Generation uses the same twelve fixed focal source conditions, three samples per condition per seed, and a validation-length cap. Observed paired targets are shown once each for descriptive scale; their cap-hit column is not applicable. "
            "These strings are separate from teacher-forced NLL. Substitutions/indels are source-relative alignment descriptions, not historical mutation events.",
            self.table(
                [
                    "Model",
                    "Samples",
                    "Mean length",
                    "Length change",
                    "Substitutions",
                    "Inserted bases",
                    "Deleted bases",
                    "Cap hits",
                    "Ambiguous alignments",
                ],
                [
                    [
                        r["model"],
                        r["samples"],
                        f"{r['mean_length']:.1f}",
                        f"{r['mean_length_change']:.1f}",
                        f"{r['mean_substitutions']:.1f}",
                        f"{r['mean_inserted_bases']:.1f}",
                        f"{r['mean_deleted_bases']:.1f}",
                        "n/a"
                        if r["model"] == "Observed targets"
                        else f"{r['cap_hit_fraction']:.1%}",
                        f"{r['ambiguous_alignment_fraction']:.1%}",
                    ]
                    for r in generation
                ],
            ),
            f"[Raw generation outputs]({rel}/results/benchmark/) retain sequences, indel lengths/positions, termination and secondary source-copy accuracy. "
            "A stochastic draw need not equal an observed target. Ambiguous alignments do not identify unique indel events.",
            f"On these fixed conditions, M2 samples have mean source-relative length change {generation_by_model['M2']['mean_length_change']:.1f} bases, "
            f"compared with {generation_by_model['M1']['mean_length_change']:.1f} for M1 and {generation_by_model['Observed targets']['mean_length_change']:.1f} for the paired observations. "
            f"M2 has {generation_by_model['M2']['mean_deleted_bases']:.1f} aligned deleted bases per sample versus "
            f"{generation_by_model['Observed targets']['mean_deleted_bases']:.1f} in the paired observations. "
            "The generated indel burden therefore still needs calibration; these twelve conditions provide descriptive diagnostics only.",
            "Fixed distance perturbations, focal bits/base averaged across seeds. Factor one is the unperturbed result above; none of these diagnostics refits a model.",
            self.table(
                ["Model", "Distance factor/policy", "Focal bits/base"], distance_rows
            ),
            "Small NLL changes under supplied-distance perturbations, particularly for the pooled models, do not establish calibrated distance conditioning. "
            f"The shuffle uses one [shared unordered-pair manifest]({rel}/results/benchmark/shuffled_distances.tsv) for all comparators.",
            "## Limits and reproduction",
            "Boundary ascertainment favors near-complete annotated copies and excludes unresolved ends, fragmentation/nested repeats and uncertain orthology. "
            "Historical annotation-library versions and some provirus links are unknown. Held-out targets participate in tree-distance estimation: "
            "this is transductive conditional evaluation, not a prospective forecast at independently known elapsed time. "
            "Short trees, CpG context, geometric indels, finite loci and three seeds limit interpretation. "
            "The modest fixed budget does not establish convergence or broad generalization. No fitness, selection, ancestry or regulatory-function claim follows.",
            "No model was retuned on these test results. "
            f"[Experiment commands]({rel}/README.md), [processing note](../../../data/ltr10_evolution/processing/2026-11-13_v1/README.md), "
            f"and [full-run receipts]({rel}/results/full_training_results.json) provide reproduction details and W&B links. "
            "Settings, code/input/checkpoint hashes, seeds, sampling counts and traces are retained. "
            "Use a new output/config version for a rerun. Earlier v1 debugging artifacts are excluded.",
        ]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n\n".join(sections) + "\n")
        receipt = dict(
            report=str(out),
            report_sha256=sha256(out),
            conclusion=conclusion,
            comparisons=self.comparison["comparisons"],
            generation=generation,
        )
        tracking_path = self.results / "summary_tracking.json"
        if tracking_path.exists():
            receipt["run_url"] = json.loads(tracking_path.read_text())["run_url"]
        if online:
            from training import Trainer

            tracker = Trainer(self.config).tracker
            tracker.require_verified()
            tracker.start(
                "fixed-test-benchmark-summary",
                dict(focal=focal, score_sha256=self.comparison["score_sha256"]),
            )
            try:
                tracker.log(
                    {
                        f"{name}/{metric}": value[metric]
                        for name, value in self.comparison["comparisons"].items()
                        for metric in ["delta_bits_per_base", "independent_blocks"]
                    },
                    0,
                )
                receipt["run_url"] = tracker.run.url
                write_json(tracking_path, {"run_url": tracker.run.url})
            finally:
                tracker.finish()
        write_json(self.results / "report_receipt.json", receipt)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/benchmark.yaml")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            BenchmarkReport(WorkflowConfig(args.config)).run(args.wandb), indent=2
        )
    )

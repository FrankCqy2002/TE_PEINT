"""Score frozen test pairs, sample observed regions, and write the final report.

Test data are read only after all six validation-selected runs are finished.
The baseline is fitted on training DNA only. Test pairs are never used to select
checkpoints, optimizer settings, distances, data masks, or generation examples.
"""

from __future__ import annotations

import base64
import gc
import html
import json
import os
import re
import time
from collections import defaultdict

import edlib
import numpy as np
import torch
from baseline_fit import BaselineFitter
from common import EXPERIMENT, REPO, import_file, save_json, sha256, write_tsv
from regions import SpeciesGroupWeighting
from training_data import Evaluator, FragmentDataset, observed

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_benchmark_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

tracking = import_file(
    "ltr_fragment_benchmark_tracker",
    REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py",
)


class PairUncertainty:
    """Descriptive resampling of both endpoint groups, preserving reverse pairs.

    Groups spanning species receive one shared multiplier. Edges between distinct
    groups receive the product; within-group edges receive that group only once.
    Species are renormalized separately. This is an approximate multiplier interval,
    not a claim that residual phylogenetic dependence has been eliminated.
    """

    @staticmethod
    def contrast(rows, left, right, seed, replicates=500):
        delta = np.asarray(left) - np.asarray(right)
        weights = np.asarray(SpeciesGroupWeighting.weights(rows))
        groups = {
            g: i
            for i, g in enumerate(
                sorted({r[k] for r in rows for k in ["source_group", "target_group"]})
            )
        }
        source = np.array([groups[r["source_group"]] for r in rows])
        target = np.array([groups[r["target_group"]] for r in rows])
        species = sorted({r["target_species"] for r in rows})
        masks = [np.array([r["target_species"] == s for r in rows]) for s in species]
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(replicates):
            multiplier = rng.poisson(1.0, size=len(groups))
            edge = multiplier[source] * np.where(
                source == target, 1, multiplier[target]
            )
            current = weights * edge
            if any(current[mask].sum() == 0 for mask in masks):
                continue
            draws.append(
                np.mean(
                    [
                        np.dot(current[mask], delta[mask]) / current[mask].sum()
                        for mask in masks
                    ]
                )
            )
        if len(draws) < replicates * 0.9:
            raise ValueError("Too few valid endpoint-group resampling draws")
        return {
            "mean_difference_bits_per_base": float(np.dot(weights, delta)),
            "approximate_group_multiplier_95_interval": np.quantile(
                draws, [0.025, 0.975]
            ).tolist(),
            "replicates": len(draws),
            "groups": len(groups),
            "positive_favors_right_model": True,
            "residual_phylogenetic_dependence_remains": True,
        }


class GenerationDiagnostics:
    """Global edit-alignment descriptions of fixed-length observed-region samples."""

    @staticmethod
    def edits(sequence, reference):
        result = edlib.align(sequence, reference, mode="NW", task="path")
        events = re.findall(r"(\d+)([=XID])", result["cigar"])
        totals = defaultdict(int)
        runs = defaultdict(list)
        for length, kind in events:
            totals[kind] += int(length)
            if kind in "ID":
                runs[kind].append(int(length))
        return {
            "edit_distance": result["editDistance"],
            "substitution_bases": totals["X"],
            "insertion_bases": totals["I"],
            "deletion_bases": totals["D"],
            "insertion_run_lengths": runs["I"],
            "deletion_run_lengths": runs["D"],
            "alignment_cigar": result["cigar"],
        }

    @classmethod
    def run(cls, model, dataset, seed, deadline, output):
        count = dataset.config.values["train"]["generation_pairs"]
        chosen = dataset.evaluation_indices(
            count, seed=dataset.config.values["processing"]["seed"]
        )
        generator = torch.Generator(device="cuda").manual_seed(seed)
        model.eval()
        records = []
        batch_size = dataset.config.values["train"]["batch_size"]
        for offset in range(0, len(chosen), batch_size):
            indices = chosen[offset : offset + batch_size]
            inputs, _ = dataset.batch(indices, "cuda:0")
            inputs.pop("decoder_input")
            for sample in range(
                dataset.config.values["train"]["generation_samples_per_pair"]
            ):
                deadline.check()
                generated = model.generate(**inputs, generator=generator).cpu().tolist()
                for index, tokens in zip(indices, generated):
                    example, row = dataset.examples[index], dataset.rows[index]
                    sequence = observed.ObservedTokenizer.decode(
                        tokens[: len(example.target)]
                    )
                    if len(sequence) != len(example.target):
                        raise ValueError(
                            "Generation did not preserve supplied observation length"
                        )
                    records.append(
                        {
                            "pair_id": row["pair_id"],
                            "direction": row["direction"],
                            "sample": sample,
                            "source_id": row["source_id"],
                            "target_id": row["target_id"],
                            "distance": example.distance,
                            "observed_target_length": len(example.target),
                            "generated_sequence": sequence,
                            "source_observed_region": example.baseline_source,
                            "observed_target_region": example.target,
                            "generated_vs_source": cls.edits(
                                sequence, example.baseline_source
                            ),
                            "observed_target_vs_source": cls.edits(
                                example.target, example.baseline_source
                            ),
                            "generated_vs_observed_target": cls.edits(
                                sequence, example.target
                            ),
                        }
                    )
        save_json(output, records)
        return {
            "samples": len(records),
            "pairs": len(chosen),
            "all_supplied_lengths_matched": True,
            "biological_length_or_termination_predicted": False,
            "mean_sample_edit_fraction_from_source": float(
                np.mean(
                    [
                        r["generated_vs_source"]["edit_distance"]
                        / max(
                            len(r["source_observed_region"]),
                            len(r["generated_sequence"]),
                        )
                        for r in records
                    ]
                )
            ),
            "mean_observed_edit_fraction_from_source": float(
                np.mean(
                    [
                        r["observed_target_vs_source"]["edit_distance"]
                        / max(
                            len(r["source_observed_region"]),
                            len(r["observed_target_region"]),
                        )
                        for r in records
                    ]
                )
            ),
            "global_alignment_ties_not_resolved_biologically": True,
        }


class Benchmark:
    """Produce real scores, diagnostics and uncertainty without changing training."""

    def __init__(self, config, deadline):
        self.config, self.deadline = config, deadline
        self.output = config.path_for("results") / "benchmark"
        self.output.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda:0")

    def run(self):
        start = time.monotonic()
        runs = json.loads(
            (self.config.path_for("results") / "full_training_results.json").read_text()
        )
        expected = {
            (m, seed)
            for m in ["with_CNN", "without_CNN"]
            for seed in self.config.values["train"]["seeds"]
        }
        actual = {(r["settings"]["model"], r["settings"]["seed"]) for r in runs}
        if (
            actual != expected
            or len(runs) != len(expected)
            or any(r["status"] != "passed" for r in runs)
        ):
            raise ValueError(
                "All six training runs must complete before test evaluation"
            )
        for run in runs:
            if run["settings"]["config_sha256"] != sha256(self.config.path):
                raise ValueError("Training configuration changed before evaluation")
        tracker = tracking.WandbTracker(
            {"mode": "online", "group": "ltr10-observed-regions-v1"}, self.config.output
        )
        tracker.require_verified()
        online = tracker.start(
            "frozen-test-benchmark",
            {
                "config_sha256": sha256(self.config.path),
                "test_manifest_sha256": sha256(self.config.output / "test_pairs.tsv"),
            },
        )
        try:
            train = FragmentDataset(self.config, "train")
            fitter = BaselineFitter(self.config, self.deadline)
            fit = fitter.fit(train)
            del train
            gc.collect()
            test = FragmentDataset(self.config, "test")
            baseline_rows = fitter.score(test, fit)
            write_tsv(self.output / "baseline_test_scores.tsv", baseline_rows)
            baseline_metric = Evaluator.aggregate(baseline_rows)
            baseline_metric.pop("known_base_accuracy")
            results, matrices = [], defaultdict(list)
            keys = [(r["pair_id"], r["direction"]) for r in test.rows]
            shared_rows = test.rows
            del test
            gc.collect()
            for number, run in enumerate(runs):
                self.deadline.check()
                name, seed = run["settings"]["model"], run["settings"]["seed"]
                directory = (
                    EXPERIMENT
                    / "model/checkpoints"
                    / os.path.basename(run["directory"])
                )
                checkpoint = directory / "best.pt"
                if sha256(checkpoint) != run["checkpoint_sha256"]:
                    raise ValueError("Validation-selected checkpoint changed")
                dataset = FragmentDataset(self.config, "test", name == "with_CNN")
                model = observed.ObservedRegionModel(
                    self.config.values["model"], name == "with_CNN"
                ).to(self.device)
                saved = torch.load(
                    checkpoint, map_location=self.device, weights_only=False
                )
                if saved["settings"] != run["settings"]:
                    raise ValueError(
                        "Checkpoint settings differ from the completed run"
                    )
                model.load_state_dict(saved["model"])
                del saved
                rows, metrics = Evaluator.score(
                    model, dataset, self.device, self.deadline
                )
                if [(r["pair_id"], r["direction"]) for r in rows] != keys:
                    raise ValueError(
                        "Models did not score identical ordered test pairs"
                    )
                path = self.output / f"{name}_seed{seed}_test_scores.tsv"
                write_tsv(path, rows)
                matrices[name].append(np.array([r["bits_per_base"] for r in rows]))
                diagnostics = {}
                distances = np.array([r["distance"] for r in dataset.rows])
                shuffled = np.random.default_rng(
                    self.config.values["processing"]["seed"]
                ).permutation(distances)
                for label, override in [
                    ("unchanged", None),
                    ("zero", lambda d, indices: torch.zeros_like(d)),
                    (
                        "shuffled",
                        lambda d, indices, shuffled=shuffled: torch.tensor(
                            shuffled[indices], dtype=d.dtype, device=d.device
                        ),
                    ),
                    ("double", lambda d, indices: 2 * d),
                ]:
                    _, diagnostics[label] = Evaluator.score(
                        model,
                        dataset,
                        self.device,
                        self.deadline,
                        self.config.values["train"]["pilot_validation_pairs"],
                        override,
                    )
                generation = GenerationDiagnostics.run(
                    model,
                    dataset,
                    seed,
                    self.deadline,
                    self.output / f"{name}_seed{seed}_samples.json",
                )
                result = {
                    "model": name,
                    "seed": seed,
                    "metrics": metrics,
                    "distance_diagnostics": diagnostics,
                    "generation": generation,
                    "checkpoint_sha256": run["checkpoint_sha256"],
                    "scores_sha256": sha256(path),
                }
                results.append(result)
                save_json(self.output / "neural_results.json", results)
                tracker.log(
                    {
                        f"{name}/seed{seed}/test_bits_per_base": metrics[
                            "balanced_bits_per_base"
                        ]
                    },
                    number,
                )
                print(json.dumps(result), flush=True)
                del dataset, model, rows
                gc.collect()
                torch.cuda.empty_cache()
            with_cnn = np.mean(matrices["with_CNN"], axis=0)
            without = np.mean(matrices["without_CNN"], axis=0)
            classical = np.array([r["bits_per_base"] for r in baseline_rows])
            seed = self.config.values["processing"]["seed"]
            contrasts = {
                "without_CNN_minus_with_CNN": PairUncertainty.contrast(
                    shared_rows, without, with_cnn, seed
                ),
                "classical_minus_with_CNN": PairUncertainty.contrast(
                    shared_rows, classical, with_cnn, seed
                ),
                "classical_minus_without_CNN": PairUncertainty.contrast(
                    shared_rows, classical, without, seed
                ),
            }
            stratified = self.stratify(
                shared_rows,
                {"classical": classical, "with_CNN": with_cnn, "without_CNN": without},
            )
            write_tsv(self.output / "stratified_scores.tsv", stratified)
            report = {
                "status": "completed",
                "config_sha256": sha256(self.config.path),
                "test_manifest_sha256": sha256(self.config.output / "test_pairs.tsv"),
                "baseline": {"fit": fit, "metrics": baseline_metric},
                "neural_runs": results,
                "contrasts": contrasts,
                "stratified_scores": stratified,
                "uniform_DNA_bits_per_base": 2.0,
                "training_results_sha256": sha256(
                    self.config.path_for("results") / "full_training_results.json"
                ),
                "wandb_url": online.url,
                "elapsed_seconds": time.monotonic() - start,
                "limitations": [
                    "Annotation segments and supplied observed lengths; complete biological lengths are not predicted.",
                    "Joint tree includes held-out DNA and has substantial alignment and distance uncertainty.",
                    "Near-match retrieval is bounded; residual phylogenetic dependence can remain across groups.",
                    "Baseline indel rates fit a fixed weighted sample of training pairs; JC69 omits CpG context and GTR composition variation.",
                    "Neural targets containing N use a masked objective in training; primary test DNA is fully known.",
                    "Observed-region likelihood and sample edit summaries are not fitness or selection estimates.",
                ],
            }
            self.figure(runs, results, baseline_metric)
            self.report_html(report, runs)
            online.summary.update(
                {
                    "status": "completed",
                    "classical_test_bits_per_base": baseline_metric[
                        "balanced_bits_per_base"
                    ],
                    "CNN_improvement_bits_per_base": contrasts[
                        "without_CNN_minus_with_CNN"
                    ]["mean_difference_bits_per_base"],
                }
            )
            tracker.finish()
            report["elapsed_seconds_including_wandb_finish"] = time.monotonic() - start
            save_json(self.output / "report.json", report)
            return report
        finally:
            tracker.finish()

    @staticmethod
    def stratify(rows, scores):
        # Quantile boundaries are descriptive summaries after scoring; they do
        # not filter examples or affect the frozen primary average.
        distance = np.array([float(r["distance"]) for r in rows])
        boundaries = np.quantile(distance, [0, 0.25, 0.5, 0.75, 1])
        labels = np.searchsorted(boundaries[1:-1], distance, side="right")
        strata = []
        for key in ["target_species", "target_subfamily"]:
            for value in sorted({r[key] for r in rows}):
                strata.append(
                    (key, value, [i for i, r in enumerate(rows) if r[key] == value])
                )
        for label in range(4):
            strata.append(
                (
                    "distance_quartile",
                    f"{label + 1}: {boundaries[label]:.4g}–{boundaries[label + 1]:.4g}",
                    np.flatnonzero(labels == label).tolist(),
                )
            )
        for label in [False, True]:
            strata.append(
                (
                    "internal_gap_present",
                    str(label),
                    [
                        i
                        for i, r in enumerate(rows)
                        if (int(r["internal_gap_bases"]) > 0) == label
                    ],
                )
            )
        result = []
        for key, label, indices in strata:
            if not indices:
                continue
            subset = [rows[i] for i in indices]
            weights = SpeciesGroupWeighting.weights(subset)
            result.append(
                {
                    "stratum": key,
                    "value": label,
                    "pairs": len(indices),
                    **{
                        name: float(np.dot(weights, value[indices]))
                        for name, value in scores.items()
                    },
                }
            )
        return result

    def figure(self, runs, results, baseline):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        colors = {"with_CNN": "#2166ac", "without_CNN": "#d6604d"}
        for run in runs:
            name = run["settings"]["model"]
            records = [
                json.loads(line)
                for line in (REPO / run["directory"] / "trace.jsonl")
                .read_text()
                .splitlines()
            ]
            validation = [r for r in records if r["kind"] == "validation"]
            axes[0].plot(
                [r["target_tokens"] / 1e6 for r in validation],
                [r["balanced_bits_per_base"] for r in validation],
                color=colors[name],
                alpha=0.7,
                label=name.replace("_", " ")
                if run["settings"]["seed"] == self.config.values["train"]["seeds"][0]
                else None,
            )
        axes[0].set(
            xlabel="Processed target bases (millions)",
            ylabel="Validation bits per base",
            title="Validation learning curves",
        )
        axes[0].legend(frameon=False)
        for i, name in enumerate(["without_CNN", "with_CNN"]):
            values = [
                r["metrics"]["balanced_bits_per_base"]
                for r in results
                if r["model"] == name
            ]
            axes[1].scatter([i] * len(values), values, color=colors[name], s=50)
            axes[1].plot(
                [i - 0.2, i + 0.2], [np.mean(values)] * 2, color=colors[name], lw=3
            )
        axes[1].axhline(
            baseline["balanced_bits_per_base"],
            color="#333333",
            ls="--",
            label="Fitted classical baseline",
        )
        axes[1].set(
            xticks=[0, 1],
            xticklabels=["Without CNN", "With frozen Borzoi CNN"],
            ylabel="Test bits per base (lower is better)",
            title="Same held-out pairs; three seeds",
        )
        axes[1].legend(frameon=False)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        for extension in ["png", "pdf"]:
            fig.savefig(self.output / f"training_comparison.{extension}", dpi=180)
        plt.close(fig)

    def report_html(self, report, runs):
        destination = REPO / "reports/ltr10_evolution"
        destination.mkdir(parents=True, exist_ok=True)
        rows = [
            f"<tr><td>Classical baseline</td><td>—</td><td>{report['baseline']['metrics']['balanced_bits_per_base']:.5f}</td></tr>"
        ]
        for run in report["neural_runs"]:
            rows.append(
                f"<tr><td>{html.escape(run['model'])}</td><td>{run['seed']}</td><td>{run['metrics']['balanced_bits_per_base']:.5f}</td></tr>"
            )
        illustration = base64.b64encode(
            (self.output / "training_comparison.png").read_bytes()
        ).decode()
        limitations = "".join(
            f"<li>{html.escape(s)}</li>" for s in report["limitations"]
        )
        contrast = report["contrasts"]["without_CNN_minus_with_CNN"]
        lower, upper = contrast["approximate_group_multiplier_95_interval"]
        text = f"""<!doctype html><meta charset="utf-8"><title>LTR10 observed-region benchmark</title>
<style>body{{font:17px/1.5 system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#223}}table{{border-collapse:collapse}}td,th{{padding:8px 18px;border-bottom:1px solid #ddd;text-align:left}}img{{max-width:100%}}</style>
<h1>LTR10 observed-region prediction across nine primates</h1>
<p>One joint database contains 15,615 annotation segments of at least 200 bases. Related copies were grouped before an approximately 80/10/10 split. The model receives the observed source LTR, its shared region, the joint-tree distance and the observed target length. It predicts the observed target DNA, without a biological end token.</p>
<p>All six neural runs completed their configured token limit or validation stopping rule. Total processed target bases: {sum(r["processed_target_tokens"] for r in runs):,}. Checkpoints were selected on validation likelihood before any test scoring.</p>
<p>The primary test average gives equal weight to species and then related target groups. All models score the same {report["baseline"]["metrics"]["directed_pairs"]:,} directed test pairs. Lower bits per base means better prediction.</p>
<table><tr><th>Model</th><th>Seed</th><th>Test bits/base</th></tr>{"".join(rows)}</table>
<p>Average improvement from Borzoi: {contrast["mean_difference_bits_per_base"]:.5f} bits/base. Approximate two-endpoint group-resampling 95% interval: [{lower:.5f}, {upper:.5f}]. Positive values favor Borzoi. This interval retains reverse-pair dependence, but remaining phylogenetic dependence may affect uncertainty.</p>
<img alt="Validation curves and held-out model comparison" src="data:image/png;base64,{illustration}">
<h2>Limits of the result</h2><ul>{limitations}</ul>
<p>Full scores, sampling diagnostics, hashes and settings: <code>{html.escape(str(self.output))}</code>.</p>"""
        (destination / "observed_region_benchmark.html").write_text(text)

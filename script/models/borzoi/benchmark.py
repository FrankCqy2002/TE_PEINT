"""Score the added architecture on the unchanged, previously reported test set.

This is a post-hoc comparator. The existing test results motivated its addition;
they do not select its checkpoints or hyperparameters. Original score files and
reports are read and checksum-checked, never overwritten or refitted.
"""

from __future__ import annotations

import base64
import gc
import html
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "2026-11-14_ltr10_fragment_model"
sys.path.insert(0, str(BASE / "scripts"))
from common import REPO, import_file, read_tsv, save_json, sha256, write_tsv
from feature_store import CompactFeatureStore
from regions import SpeciesGroupWeighting
from training_data import Evaluator, FragmentDataset

reference = import_file(
    "borzoi_only_reference_benchmark", BASE / "scripts/benchmark.py"
)
observed = import_file("borzoi_only_benchmark_model", ROOT / "model/observed.py")
tracking = import_file(
    "borzoi_only_tracker", REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py"
)
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_borzoi_only_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "borzoi_only": "Borzoi source + DNA decoder",
    "with_CNN": "Nucleotide source + Borzoi + source Transformer",
    "without_CNN": "Nucleotide source + source Transformer",
    "classical": "Classical substitution/indel baseline",
}


class Benchmark:
    """Use paired scoring, generation and group uncertainty from the reference."""

    def __init__(self, config, deadline):
        self.config, self.deadline = config, deadline
        self.results = config.path_for("results")
        self.output = self.results / "benchmark"
        self.output.mkdir(exist_ok=True)
        self.reference_files = {}

    @staticmethod
    def keys(rows):
        return [(r["pair_id"], str(r["direction"])) for r in rows]

    def reference_scores(self, shared_rows):
        """Verify previous per-pair files against their original completion report."""
        directory = BASE / "results/benchmark"
        report = json.loads((directory / "report.json").read_text())
        matrices = {"with_CNN": [], "without_CNN": []}
        for run in report["neural_runs"]:
            path = directory / f"{run['model']}_seed{run['seed']}_test_scores.tsv"
            digest = sha256(path)
            if digest != run["scores_sha256"]:
                raise ValueError("An original score file changed")
            self.reference_files[str(path.relative_to(REPO))] = digest
            rows = read_tsv(path)
            if self.keys(rows) != self.keys(shared_rows):
                raise ValueError("Original and added models have different test pairs")
            values = np.array([float(r["bits_per_base"]) for r in rows])
            weights = np.array(SpeciesGroupWeighting.weights(shared_rows))
            if not np.isclose(
                weights @ values, run["metrics"]["balanced_bits_per_base"], atol=1e-12
            ):
                raise ValueError("Original weighted metric cannot be reproduced")
            matrices[run["model"]].append((run["seed"], values))
        matrices = {
            name: np.stack([v for _, v in sorted(values)])
            for name, values in matrices.items()
        }
        path = directory / "baseline_test_scores.tsv"
        self.reference_files[str(path.relative_to(REPO))] = sha256(path)
        rows = read_tsv(path)
        if self.keys(rows) != self.keys(shared_rows):
            raise ValueError("Classical baseline has different test pairs")
        classical = np.array([float(r["bits_per_base"]) for r in rows])
        if not np.isclose(
            weights @ classical,
            report["baseline"]["metrics"]["balanced_bits_per_base"],
            atol=1e-12,
        ):
            raise ValueError("Original classical score cannot be reproduced")
        return matrices, classical, report

    def run(self):
        start = time.time()
        plan = json.loads((self.results / "evaluation_plan.json").read_text())
        if (
            plan["benchmark_source_sha256"] != sha256(Path(__file__))
            or plan["config_sha256"] != sha256(self.config.path)
            or plan["test_manifest_sha256"]
            != sha256(self.config.output / "test_pairs.tsv")
        ):
            raise ValueError(
                "Evaluation differs from the plan frozen before new test scoring"
            )
        runs = json.loads((self.results / "full_training_results.json").read_text())
        seeds = self.config.values["train"]["seeds"]
        if len(runs) != len(seeds) or {r["settings"]["seed"] for r in runs} != set(
            seeds
        ):
            raise ValueError("All three declared training seeds must finish first")
        for run in runs:
            if (
                run["status"] != "passed"
                or run["settings"]["model"] != "borzoi_only"
                or run["settings"]["config_sha256"] != sha256(self.config.path)
            ):
                raise ValueError(
                    "Completed run does not match the frozen configuration"
                )
        tracker = tracking.WandbTracker(
            {"mode": "online", "group": "ltr10-borzoi-only-source-v1"}, self.results
        )
        tracker.require_verified()
        online = tracker.start(
            "borzoi-only-shared-test",
            {
                "config_sha256": sha256(self.config.path),
                "test_manifest_sha256": sha256(self.config.output / "test_pairs.tsv"),
                "post_hoc_comparator": True,
            },
        )
        try:
            dataset = FragmentDataset(
                self.config, "test", True, CompactFeatureStore(self.config)
            )
            matrices, classical, old_report = self.reference_scores(dataset.rows)
            results, new_scores = [], []
            for number, run in enumerate(
                sorted(runs, key=lambda r: r["settings"]["seed"])
            ):
                self.deadline.check()
                seed = run["settings"]["seed"]
                path = Path(run["directory"]) / "best.pt"
                if sha256(path) != run["checkpoint_sha256"]:
                    raise ValueError("Validation-selected checkpoint changed")
                saved = torch.load(path, map_location="cuda:0", weights_only=False)
                if saved["settings"] != run["settings"]:
                    raise ValueError(
                        "Saved checkpoint metadata differs from completed fit"
                    )
                model = observed.ObservedRegionModel(
                    self.config.values["model"], True
                ).to("cuda:0")
                model.load_state_dict(saved["model"])
                del saved
                rows, metrics = Evaluator.score(model, dataset, "cuda:0", self.deadline)
                if self.keys(rows) != self.keys(dataset.rows):
                    raise ValueError("Scoring order differs from the shared manifest")
                score_path = self.output / f"borzoi_only_seed{seed}_test_scores.tsv"
                write_tsv(score_path, rows)
                new_scores.append(np.array([r["bits_per_base"] for r in rows]))
                distances = np.array([r["distance"] for r in dataset.rows])
                shuffled = np.random.default_rng(
                    self.config.values["processing"]["seed"]
                ).permutation(distances)
                diagnostics = {}
                for label, override in [
                    ("unchanged", None),
                    ("zero", lambda d, indices: torch.zeros_like(d)),
                    ("double", lambda d, indices: 2 * d),
                    (
                        "shuffled",
                        lambda d, indices, shuffled=shuffled: torch.tensor(
                            shuffled[indices], dtype=d.dtype, device=d.device
                        ),
                    ),
                ]:
                    _, diagnostics[label] = Evaluator.score(
                        model,
                        dataset,
                        "cuda:0",
                        self.deadline,
                        self.config.values["train"]["pilot_validation_pairs"],
                        override,
                    )
                generation = reference.GenerationDiagnostics.run(
                    model,
                    dataset,
                    seed,
                    self.deadline,
                    self.output / f"borzoi_only_seed{seed}_samples.json",
                )
                result = {
                    "model": "borzoi_only",
                    "seed": seed,
                    "metrics": metrics,
                    "distance_diagnostics": diagnostics,
                    "generation": generation,
                    "checkpoint_sha256": run["checkpoint_sha256"],
                    "scores_sha256": sha256(score_path),
                }
                results.append(result)
                save_json(self.output / "neural_results.json", results)
                tracker.log(
                    {
                        f"borzoi_only/seed{seed}/test_bits_per_base": metrics[
                            "balanced_bits_per_base"
                        ]
                    },
                    number,
                )
                print(json.dumps(result), flush=True)
                del model, rows
                gc.collect()
                torch.cuda.empty_cache()
            matrices["borzoi_only"] = np.stack(new_scores)
            means = {name: values.mean(0) for name, values in matrices.items()}
            means["classical"] = classical
            weights = np.array(SpeciesGroupWeighting.weights(dataset.rows))
            primary = {name: float(weights @ values) for name, values in means.items()}
            seed_values = {
                name: [float(weights @ v) for v in values]
                for name, values in matrices.items()
            }
            contrasts = {}
            for name in ("with_CNN", "without_CNN", "classical"):
                contrasts[f"{name}_minus_borzoi_only"] = (
                    reference.PairUncertainty.contrast(
                        dataset.rows,
                        means[name],
                        means["borzoi_only"],
                        self.config.values["processing"]["seed"],
                    )
                )
                if name in matrices:
                    values = np.array(seed_values[name]) - np.array(
                        seed_values["borzoi_only"]
                    )
                    contrasts[f"{name}_minus_borzoi_only"].update(
                        paired_seed_differences=values.tolist(),
                        paired_seed_sample_SD=float(values.std(ddof=1)),
                    )
            strata = reference.Benchmark.stratify(dataset.rows, means)
            write_tsv(self.output / "stratified_scores.tsv", strata)
            report = {
                "status": "completed",
                "post_hoc_comparator": True,
                "primary_bits_per_base": primary,
                "seed_bits_per_base": seed_values,
                "neural_runs": results,
                "contrasts": contrasts,
                "directed_test_pairs": len(dataset),
                "training_results_sha256": sha256(
                    self.results / "full_training_results.json"
                ),
                "config_sha256": sha256(self.config.path),
                "source_sha256": sha256(Path(__file__)),
                "test_manifest_sha256": sha256(self.config.output / "test_pairs.tsv"),
                "reference_report_sha256": sha256(
                    BASE / "results/benchmark/report.json"
                ),
                "reference_score_sha256": self.reference_files,
                "reference_baseline": old_report["baseline"],
                "wandb_url": online.url,
                "wandb_path": online.path,
                "limitations": old_report["limitations"]
                + [
                    "Comparator requested after original test scores were known; this is a post-hoc comparison without a new test split.",
                    "The comparison removes both raw source embeddings and two source Transformer blocks; it does not isolate either change or pretraining alone.",
                    "Three-seed group intervals condition on these trained models; they do not include full training-seed or tree uncertainty.",
                    "Convolution features are downsampled and mapped to base coordinates; exact base identities cannot be recovered by this mapping.",
                    "The source is Borzoi-only, but the DNA decoder and projection are trained; this is not original Borzoi's genomic-track prediction task.",
                    "Stopping at the target-token budget does not establish convergence. Shared-GPU timings are not a controlled speed benchmark.",
                ],
            }
            self.publish(report, runs)
            online.summary.update(
                {
                    "status": "completed",
                    "borzoi_only_test_bits_per_base": primary["borzoi_only"],
                    "original_hybrid_minus_borzoi_only": contrasts[
                        "with_CNN_minus_borzoi_only"
                    ]["mean_difference_bits_per_base"],
                }
            )
            tracker.finish()
            report["elapsed_seconds_including_wandb_finish"] = time.time() - start
            save_json(self.output / "report.json", report)
            return report
        finally:
            tracker.finish()

    def publish(self, report, runs):
        """Create a separate scientific figure and standalone reviewable report."""
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        for run in runs:
            history = [
                json.loads(line)
                for line in (Path(run["directory"]) / "trace.jsonl")
                .read_text()
                .splitlines()
            ]
            history = [v for v in history if v["kind"] == "validation"]
            axes[0].plot(
                [v["target_tokens"] / 1e6 for v in history],
                [v["balanced_bits_per_base"] for v in history],
                marker=".",
                label=f"Seed {run['settings']['seed']}",
            )
        axes[0].set(
            xlabel="Processed target bases (millions)",
            ylabel="Validation bits/base",
            title="Borzoi-only source: complete validation history",
        )
        axes[0].legend(frameon=False)
        names = ["borzoi_only", "with_CNN", "without_CNN", "classical"]
        for i, name in enumerate(names):
            values = report["seed_bits_per_base"].get(
                name, [report["primary_bits_per_base"][name]]
            )
            axes[1].scatter(np.linspace(i - 0.08, i + 0.08, len(values)), values, s=35)
            axes[1].plot(
                [i - 0.2, i + 0.2], [np.mean(values)] * 2, color="#333", linewidth=2
            )
        axes[1].set(
            xticks=range(4),
            xticklabels=[
                "Borzoi-only\nsource",
                "Original\nhybrid",
                "Nucleotide\nsource",
                "Classical",
            ],
            ylabel="Test bits/base (lower is better)",
            title="Same 35,704 test pairs; three neural seeds",
        )
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(self.output / f"comparison.{suffix}", dpi=180)
        plt.close(fig)
        rows = "".join(
            f"<tr><td>{html.escape(LABELS[name])}</td><td>{value:.6f}</td></tr>"
            for name, value in report["primary_bits_per_base"].items()
        )
        contrast = report["contrasts"]["with_CNN_minus_borzoi_only"]
        ci = contrast["approximate_group_multiplier_95_interval"]
        illustration = base64.b64encode(
            (self.output / "comparison.png").read_bytes()
        ).decode()
        limits = "".join(f"<li>{html.escape(x)}</li>" for x in report["limitations"])
        receipt = json.loads((self.results / "pilot_report.json").read_text())
        generation = "".join(
            f"<li>Seed {x['seed']}: {x['generation']['samples']} samples; mean source edit fraction "
            f"{x['generation']['mean_sample_edit_fraction_from_source']:.3%}; all supplied lengths matched.</li>"
            for x in report["neural_runs"]
        )
        body = f'''<!doctype html><meta charset="utf-8"><title>LTR10 Borzoi-only source comparison</title>
<style>body{{font:17px/1.5 system-ui;max-width:1150px;margin:40px auto;padding:0 24px;color:#223}}table{{border-collapse:collapse}}td,th{{padding:8px 16px;border-bottom:1px solid #ddd;text-align:left}}img{{max-width:100%}}</style>
<h1>Borzoi as the only source encoder</h1>
<p>This added comparison uses frozen Borzoi convolutions, the existing trainable projection/gate and the same causal DNA decoder. It removes the source nucleotide embedding path and both source Transformer blocks. There are 1,040,261 trainable parameters and 28,458,400 frozen convolution parameters. The original hybrid has 1,436,805 trainable parameters.</p>
<p>All models use the same nine-species LTR10 database, frozen folds, observed-region objective, supplied target length and estimated tree distance. Input edges use zero padding. The three new seeds are 17, 29 and 43. Each uses AdamW (learning rate 0.0003, weight decay 0.01), batch size 4 and a 100-million-target-base ceiling. Validation chooses the checkpoint. The pilot passed {receipt["verification_checks"]} implementation checks and an online W&amp;B write/read check.</p>
<p>This comparator was requested after the original test results were reported. It uses the unchanged 35,704 held-out pairs; there was no test-driven tuning of this new architecture. The primary average weights species, related groups, copies and partners equally in that order.</p>
<table><tr><th>Model</th><th>Test bits/base (lower is better)</th></tr>{rows}</table>
<p>Original hybrid minus Borzoi-only source: {contrast["mean_difference_bits_per_base"]:.6f} bits/base; approximate group-resampling 95% interval [{ci[0]:.6f}, {ci[1]:.6f}]. Positive favors Borzoi-only. This interval conditions on the three observed seeds.</p>
<img alt="Complete validation histories and test comparison" src="data:image/png;base64,{illustration}">
<h2>Generation checks</h2><p>Each seed generates three samples for each of the same 16 conditions used previously. These are descriptive edit alignments, not inferred evolutionary histories.</p><ul>{generation}</ul>
<h2>Limits</h2><ul>{limits}</ul>
<p><a href="{html.escape(report["wandb_url"])}">Online benchmark run</a>. Full per-pair scores, generation records, distances, strata, hashes and uncertainty: <code>{html.escape(str(self.output))}</code>.</p>'''
        destination = REPO / "reports/ltr10_evolution/borzoi_only_source_benchmark.html"
        destination.write_text(body)

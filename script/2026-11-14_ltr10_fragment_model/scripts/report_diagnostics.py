"""Render completed sample diagnostics and secondary scores without changing fits.

Figures are descriptive: sampled sequences and alternative edit paths are not
independent evolutionary histories. This command refuses incomplete benchmarks.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from common import REPO, Config, read_tsv, save_json, sha256
from runtime_budget import Deadline
from training_coverage import AppliedTrainingCoverage
from validation_history import SavedValidationHistory

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_report_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class DiagnosticsReport:
    """Create exportable figures and a self-contained companion to the main report."""

    def __init__(self, config):
        self.config = config
        self.output = config.path_for("results") / "benchmark"
        self.destination = REPO / "reports/ltr10_evolution"
        self.destination.mkdir(parents=True, exist_ok=True)
        ledger = json.loads(
            (config.path_for("results") / "campaign_budget.json").read_text()
        )
        self.deadline = Deadline(ledger["deadline_unix"])

    @staticmethod
    def table(headers, rows):
        cells = "".join("<th>" + html.escape(str(x)) + "</th>" for x in headers)
        body = "".join(
            "<tr>"
            + "".join("<td>" + html.escape(str(x)) + "</td>" for x in row)
            + "</tr>"
            for row in rows
        )
        return (
            "<table><thead><tr>"
            + cells
            + "</tr></thead><tbody>"
            + body
            + "</tbody></table>"
        )

    def figure(self, paths):
        groups = {"Observed target": [], "Without CNN": [], "With frozen CNN": []}
        seen = set()
        for row in paths:
            key = (row["pair_id"], str(row["direction"]))
            if row["comparison"] == "observed_target_vs_source" and key not in seen:
                groups["Observed target"].append(row)
                seen.add(key)
            elif row["comparison"] == "generated_vs_source":
                label = (
                    "Without CNN"
                    if row["run"].startswith("without_CNN_")
                    else "With frozen CNN"
                )
                groups[label].append(row)
        count = self.config.values["train"]["generation_pairs"]
        generated = (
            count
            * self.config.values["train"]["generation_samples_per_pair"]
            * len(self.config.values["train"]["seeds"])
        )
        if [len(rows) for rows in groups.values()] != [count, generated, generated]:
            raise ValueError("Incomplete or duplicated generation comparison cases")
        colors = {
            "Observed target": "#555555",
            "Without CNN": "#d6604d",
            "With frozen CNN": "#2166ac",
        }
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
        lengths = [1, 2, 3, 6, 11, 21, np.inf]
        labels = ["1", "2", "3–5", "6–10", "11–20", ">20"]
        ambiguity = []
        for index, (label, rows) in enumerate(groups.items()):
            events = [e for row in rows for e in row["events_on_one_optimal_path"]]
            sizes = [e["bases"] for e in events]
            positions = [e["reference_fraction"] for e in events]
            counts, _ = np.histogram(sizes, bins=lengths)
            axes[0].bar(
                np.arange(6) + (index - 1) * 0.25,
                counts / len(rows),
                width=0.24,
                color=colors[label],
                label=label,
            )
            counts, edges = np.histogram(positions, bins=np.linspace(0, 1, 11))
            axes[1].plot(
                (edges[1:] + edges[:-1]) / 2,
                counts / len(rows),
                marker="o",
                markersize=4,
                color=colors[label],
                label=label,
            )
            ambiguity.append(
                float(np.mean([r["multiple_optimal_edit_alignments"] for r in rows]))
            )
        axes[0].set(
            xticks=np.arange(6),
            xticklabels=labels,
            xlabel="Gap run length (bases)",
            ylabel="Edit-gap runs per sequence",
            title="Indel sizes on one optimal edit path",
        )
        axes[1].set(
            xlabel="Start position along observed source",
            ylabel="Edit-gap starts per sequence",
            title="Descriptive indel positions",
            xlim=(0, 1),
        )
        axes[2].bar(np.arange(3), ambiguity, color=list(colors.values()))
        axes[2].set(
            xticks=np.arange(3),
            xticklabels=["Observed\ntarget", "Without\nCNN", "With frozen\nCNN"],
            ylabel="Fraction with multiple optimal paths",
            ylim=(0, 1),
            title="Edit-alignment ambiguity",
        )
        axes[0].legend(frameon=False, fontsize=9)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(
            f"{count} fixed observed-region pairs; generated samples pooled across three seeds",
            fontsize=12,
        )
        fig.tight_layout()
        for extension in ["png", "pdf"]:
            fig.savefig(self.output / f"generation_diagnostics.{extension}", dpi=180)
        plt.close(fig)
        return {
            label: {
                "sequences": len(rows),
                "multiple_optimal_alignment_fraction": ambiguity[i],
            }
            for i, (label, rows) in enumerate(groups.items())
        }

    def learning_curves(self, runs, report):
        """Include final validations verified against both saved checkpoints."""
        histories = {}
        coverage = {}
        replay = AppliedTrainingCoverage(self.config)
        colors = {"without_CNN": "#d6604d", "with_CNN": "#2166ac"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for run in runs:
            self.deadline.check()
            name, seed = run["settings"]["model"], run["settings"]["seed"]
            key = f"{name}_seed{seed}"
            history = SavedValidationHistory.read(run)
            histories[key] = history
            coverage[key] = replay.read(run)
            records = history["records"]
            axes[0].plot(
                [r["target_tokens"] / 1e6 for r in records],
                [r["balanced_bits_per_base"] for r in records],
                color=colors[name],
                alpha=0.75,
                label=name.replace("_", " ")
                if seed == self.config.values["train"]["seeds"][0]
                else None,
            )
            axes[0].scatter(
                [history["selected_target_tokens"] / 1e6],
                [run["best_validation_bits_per_base"]],
                color=colors[name],
                marker="x",
                s=35,
            )
        axes[0].set(
            xlabel="Processed target bases (millions)",
            ylabel="Validation bits per base",
            title="Complete validation curves; × marks selected checkpoint",
        )
        axes[0].legend(frameon=False)
        for i, name in enumerate(colors):
            values = [
                r["metrics"]["balanced_bits_per_base"]
                for r in report["neural_runs"]
                if r["model"] == name
            ]
            axes[1].scatter([i] * len(values), values, color=colors[name], s=50)
            axes[1].plot(
                [i - 0.2, i + 0.2], [np.mean(values)] * 2, color=colors[name], lw=3
            )
        axes[1].axhline(
            report["baseline"]["metrics"]["balanced_bits_per_base"],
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
            fig.savefig(
                self.output / f"training_comparison_complete.{extension}", dpi=180
            )
        plt.close(fig)
        save_json(self.output / "complete_validation_histories.json", histories)
        save_json(self.output / "applied_training_coverage.json", coverage)
        return coverage

    def run(self):
        start = time.time()
        self.deadline.check()
        report = json.loads((self.output / "report.json").read_text())
        diagnostics = json.loads(
            (self.output / "additional_diagnostics.json").read_text()
        )
        if report["status"] != "completed" or diagnostics["status"] != "completed":
            raise ValueError(
                "Complete the shared benchmark and secondary diagnostics first"
            )
        if diagnostics["benchmark_report_sha256"] != sha256(
            self.output / "report.json"
        ):
            raise ValueError("Secondary results refer to a different benchmark")
        completed = json.loads(
            (self.config.path_for("results") / "full_training_results.json").read_text()
        )
        coverage = self.learning_curves(completed, report)
        completed_tokens = sum(r["processed_target_tokens"] for r in completed)
        token_stopped = sum(
            r["stop_reason"] == "target_token_budget" for r in completed
        )
        observed_edit = report["neural_runs"][0]["generation"][
            "mean_observed_edit_fraction_from_source"
        ]
        generated_edit = {
            name: float(
                np.mean(
                    [
                        r["generation"]["mean_sample_edit_fraction_from_source"]
                        for r in report["neural_runs"]
                        if r["model"] == name
                    ]
                )
            )
            for name in ["with_CNN", "without_CNN"]
        }
        discarded = []
        for path in sorted(
            self.config.path_for("checkpoints").glob("full_*/failure.json")
        ):
            failure = json.loads(path.read_text())
            discarded.append(
                {
                    "directory": str(path.parent),
                    "steps": failure["step"],
                    "target_tokens": failure["target_tokens"],
                    "checkpoint_preserved": (path.parent / "interrupted.pt").exists(),
                }
            )
        discarded_tokens = sum(r["target_tokens"] for r in discarded)
        exposure = {
            "completed_full_run_target_tokens": completed_tokens,
            "discarded_full_attempts": discarded,
            "total_full_optimizer_target_tokens_including_discarded_attempts": completed_tokens
            + discarded_tokens,
            "pilot_and_disposable_overfit_exposure_reported_separately": True,
        }
        paths = json.loads((self.output / "generation_edit_paths.json").read_text())
        sample_summary = self.figure(paths)
        scores = {
            (r["model"], r["seed"]): r["metrics"]["balanced_bits_per_base"]
            for r in report["neural_runs"]
        }
        seed_rows = []
        differences = []
        for seed in self.config.values["train"]["seeds"]:
            without, with_cnn = scores["without_CNN", seed], scores["with_CNN", seed]
            differences.append(without - with_cnn)
            seed_rows.append(
                [seed, f"{without:.5f}", f"{with_cnn:.5f}", f"{without - with_cnn:.5f}"]
            )
        strata = read_tsv(self.output / "stratified_scores.tsv") + read_tsv(
            self.output / "additional_stratified_scores.tsv"
        )
        stratum_table = self.table(
            [
                "Input stratum",
                "Bin / evidence",
                "Pairs",
                "Classical",
                "Without CNN",
                "With CNN",
            ],
            [
                [
                    r["stratum"],
                    r["value"],
                    r["pairs"],
                    *(
                        f"{float(r[k]):.5f}"
                        for k in ["classical", "without_CNN", "with_CNN"]
                    ),
                ]
                for r in strata
            ],
        )
        summaries = json.loads(
            (self.output / "generation_edit_summary.json").read_text()
        )
        edit_table = self.table(
            [
                "Run",
                "Substitutions",
                "Insertions",
                "Deletions",
                "Ambiguous edit alignments",
            ],
            [
                [
                    r["run"],
                    *(
                        f"{100 * r['mean_' + k + '_per_max_sequence_length']:.2f}%"
                        for k in [
                            "substitution_bases",
                            "insertion_bases",
                            "deletion_bases",
                        ]
                    ),
                    f"{100 * r['fraction_with_multiple_optimal_alignments']:.1f}%",
                ]
                for r in summaries
                if r["comparison"] == "generated_vs_source"
            ],
        )
        image = base64.b64encode(
            (self.output / "generation_diagnostics.png").read_bytes()
        ).decode()
        family_table = self.table(
            ["Model", "Secondary equal-subfamily bits/base"],
            [
                [k, f"{v:.5f}"]
                for k, v in diagnostics[
                    "secondary_equal_subfamily_bits_per_base"
                ].items()
            ],
        )
        document = f"""<!doctype html><meta charset="utf-8"><title>LTR10 sequence diagnostics</title>
<style>body{{font:16px/1.5 system-ui;max-width:1300px;margin:40px auto;padding:0 20px;color:#223}}table{{border-collapse:collapse;font-size:14px}}td,th{{padding:7px 12px;border-bottom:1px solid #ddd;text-align:left}}img{{max-width:100%}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style>
<h1>LTR10 sequence diagnostics</h1>
<p><a href="observed_region_benchmark.html">Main benchmark and learning curves</a>. These descriptive summaries use the completed fixed-test predictions. They do not select models, checkpoints or test pairs.</p>
<p>The completed full runs processed {completed_tokens:,} target bases. Preserved interrupted full attempts processed another {discarded_tokens:,}, for {completed_tokens + discarded_tokens:,} full-training target bases in total. Interrupted attempts do not initialize the completed runs. The shared campaign clock includes all attempts; pilot and disposable learning checks are reported separately.</p>
<p>The CNN model has 1,436,805 trainable parameters, versus 961,540 without CNN, plus 28,458,400 frozen pretrained convolution parameters. This compares the complete feature branch, including its trainable adapter and gate; it does not isolate pretraining from the additional adapter capacity.</p>
<p>{token_stopped} of the six runs stopped at the declared target-base budget. Completing that budget does not establish convergence. Runtime varied on the shared machine and with cache loading, so the observed run durations are not a controlled comparison of model speed.</p>
<h2>Actual training coverage</h2>
{self.table(["Run", "Applied directed pairs", "Target copies", "Related target groups"], [[key, row["applied_unique_directed_pairs"], row["applied_unique_target_copies"], row["applied_unique_target_groups"]] for key, row in coverage.items()])}
<p>Applied examples are recovered by replaying the unchanged seeded sampler and checking every logged token total and the final known-base total. This distinguishes examples used in optimizer updates from candidates drawn but skipped at the token ceiling. These target groups are not a complete census of independent biological insertion loci.</p>
<h2>Variation across training seeds</h2>
{self.table(["Seed", "Without CNN", "With CNN", "Improvement from CNN"], seed_rows)}
<p>Mean paired improvement: {np.mean(differences):.5f} bits/base; sample standard deviation across the three seeds: {np.std(differences, ddof=1):.5f}. Positive improvement favors CNN. Three seeds give limited information about training variability. The group-resampling interval in the main report conditions on the observed average across these seeds; it does not jointly resample training seeds.</p>
<h2>Generated observed regions</h2>
<p>All models use the same {self.config.values["train"]["generation_pairs"]} selected test pairs and three samples per pair per seed. Target length is supplied, not predicted. The figure pools samples across seeds, counts observed targets once per pair and weights these displayed cases equally. These cases are not an independent population sample. No uncertainty interval is implied.</p>
<p>Mean edit distance from the source, divided by the longer string: observed targets {100 * observed_edit:.2f}%; CNN-generated samples {100 * generated_edit["with_CNN"]:.2f}%; samples without CNN {100 * generated_edit["without_CNN"]:.2f}%. Generated sequences are more changed than the observed targets in these few cases. Better prediction likelihood does not establish calibrated evolutionary sampling.</p>
<img alt="Indel sizes and positions on one optimal edit path, and alignment ambiguity" src="data:image/png;base64,{image}">
<p>Edit paths minimize global unit-cost edit distance. Insertions and deletions are pooled in the figure; exact types, lengths and coordinates remain in the JSON outputs. A flagged tie means another equally optimal edit path exists. Even a unique path does not identify the biological mutation history. Gap positions in ambiguous alignments must be interpreted accordingly.</p>
{edit_table}
<p>Substitution, insertion and deletion percentages divide edit counts by the longer observed string and then average samples within each run. These are descriptive alignment summaries, not calibrated mutation probabilities.</p>
<h2>Secondary prediction summaries</h2>
<p>Each stratum uses the declared species/group/copy/partner weighting within that subset. Neural values average the three seeds. Bins summarize the fixed inputs and do not alter the primary score. Absence of a recorded orthology link is not evidence of paralogy.</p>
{stratum_table}
<details><summary>Input bin cutpoints</summary><pre>{html.escape(json.dumps(diagnostics["stratum_definitions"], indent=2))}</pre></details>
<p>The following secondary average weights subfamilies equally after applying the species/group weighting within each subfamily. The primary average in the main report remains pooled across all LTR10 with equal species and then groups.</p>
{family_table}
<p>Source data, exact event records, hashes and settings: <code>{html.escape(str(self.output))}</code>.</p>"""
        destination = self.destination / "observed_region_diagnostics.html"
        destination.write_text(document)
        main = self.destination / "observed_region_benchmark.html"
        marker = "<!-- LTR10_DIAGNOSTICS_LINK -->"
        text = main.read_text().split(marker)[0]
        complete_image = base64.b64encode(
            (self.output / "training_comparison_complete.png").read_bytes()
        ).decode()
        text, count = re.subn(
            r'<img alt="Validation curves and held-out model comparison" src="data:image/png;base64,[^"]+">',
            '<img alt="Validation curves and held-out model comparison" '
            f'src="data:image/png;base64,{complete_image}">',
            text,
        )
        if count != 1:
            raise ValueError("Expected one main-report learning-curve image")
        main.write_text(
            text
            + marker
            + f"\n<p>Completed full fits processed {completed_tokens:,} target bases; preserved interrupted full attempts processed another {discarded_tokens:,}. The campaign deadline includes both.</p>\n"
            + "<p>The learning curves include final validation points verified from saved checkpoints and run results. Original trace files are preserved unchanged; point provenance is recorded in complete_validation_histories.json.</p>\n"
            + f"<p>{token_stopped} of six runs stopped at the declared target-base budget; convergence is not established. The CNN comparison includes its additional trainable adapter capacity. The group-resampling interval conditions on the observed average across three training seeds.</p>\n"
            + '<p><a href="observed_region_diagnostics.html">Sequence diagnostics, seed variation and secondary results</a>.</p>\n'
        )
        self.deadline.check()
        artifacts = [
            destination,
            main,
            self.output / "generation_diagnostics.png",
            self.output / "generation_diagnostics.pdf",
            self.output / "training_comparison_complete.png",
            self.output / "training_comparison_complete.pdf",
            self.output / "complete_validation_histories.json",
            self.output / "applied_training_coverage.json",
        ]
        result = {
            "status": "completed",
            "start_unix": start,
            "end_unix": time.time(),
            "source_sha256": sha256(__file__),
            "postprocessing_module_sha256": {
                name: sha256(Path(__file__).parent / name)
                for name in ["validation_history.py", "training_coverage.py"]
            },
            "benchmark_report_sha256": sha256(self.output / "report.json"),
            "additional_diagnostics_sha256": sha256(
                self.output / "additional_diagnostics.json"
            ),
            "artifact_sha256": {str(p): sha256(p) for p in artifacts},
            "sample_groups": sample_summary,
            "paired_seed_improvements": differences,
            "full_training_exposure": exposure,
            "no_models_or_primary_scores_changed": True,
        }
        save_json(self.output / "report_artifacts.json", result)
        print(json.dumps({"status": "completed", "report": str(destination)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    DiagnosticsReport(Config(args.config)).run()

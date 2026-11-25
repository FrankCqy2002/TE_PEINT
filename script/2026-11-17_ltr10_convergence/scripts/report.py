"""Audit stopping evidence and report validation-selected fixed-test results."""
from __future__ import annotations

import html
import json
import math
import time

import bootstrap
import numpy as np
from bootstrap import PREVIOUS, REPO
from common import read_tsv, save_json, sha256, write_tsv
from convergence import PlateauController


class ConvergenceReport:
    def __init__(self, config):
        self.config = config

    @staticmethod
    def table(rows, columns):
        def render(value):
            return f"{value:.6f}" if isinstance(value, float) else str(value)
        head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(render(row.get(c, '')))}</td>" for c in columns) + "</tr>" for row in rows)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    def audit(self, runs, summaries):
        root = self.config.results
        settings = self.config.values["train"]
        train_rows = read_tsv(self.config.path_for("split") / "train_pairs.tsv")
        expected_test = read_tsv(self.config.path_for("split") / "test_pairs.tsv")
        identities = [(r["pair_id"], r["direction"], r["source_id"], r["target_id"]) for r in expected_test]
        checked = []
        for run in runs:
            assert run["config_sha256"] == sha256(self.config.path)
            assert run["checkpoint_sha256"] == sha256(run["checkpoint"])
            history = json.loads((root / "runs" / run["name"] / "validation_history.json").read_text())
            controller = PlateauController(settings["convergence"], settings["learning_rate"])
            for index, row in enumerate(history):
                assert not controller.converged, "Training continued beyond the declared stopping rule"
                assert row["learning_rate"] == controller.learning_rate
                action = controller.observe(row["balanced_bits_per_base"])
                assert action == row["controller_action"]
                assert controller.learning_rate == row["next_learning_rate"]
                assert row["stale_validations"] == controller.stale
            assert controller.converged == run["convergence_established"]
            assert min(r["balanced_bits_per_base"] for r in history) == run["best_validation_bits_per_base"]
            best = min(history, key=lambda r: r["balanced_bits_per_base"])
            assert best["step"] == run["best_step"]
            counts = np.load(root / "runs" / run["name"] / "training_draw_counts.npy")
            assert int(counts.sum()) == run["steps"] * settings["batch_size"]
            bases = int(np.dot(counts, [int(r["target_length"]) for r in train_rows]))
            assert bases == run["target_bases_seen"]
            assert int((counts > 0).sum()) == run["unique_training_rows_used"]
            checked.append({"model": run["name"], "converged_by_rule": controller.converged,
                            "validations": len(history), "lr_reductions": controller.reductions,
                            "final_stale_validations": controller.stale, "bases_recomputed_from_draws": bases})
        for summary in summaries:
            rows = read_tsv(root / "benchmark" / f'{summary["model"]}_test_scores.tsv')
            assert [(r["pair_id"], r["direction"], r["source_id"], r["target_id"]) for r in rows] == identities
            balanced = sum(float(r["evaluation_weight"]) * float(r["bits_per_base"]) for r in rows)
            assert abs(balanced - summary["balanced_bits_per_base"]) < 1e-9
            for row in rows:
                assert abs(float(row["negative_log_probability"]) / int(row["target_length"]) / math.log(2) - float(row["bits_per_base"])) < 1e-5
        mutation = json.loads((root / "mutations/receipt.json").read_text())
        full = next(r for r in runs if r["name"] == "full")
        assert mutation["checkpoint_sha256"] == full["checkpoint_sha256"]
        assert mutation["panel_sha256"] == sha256(PREVIOUS / "results/mutation_panel.tsv")
        assert not mutation["interactions_executed"] and not mutation["biological_reliability_executed"]
        assert not self.config.values["scope"]["reliability_and_biological_relevance"]
        ledger = json.loads((root / "campaign.json").read_text())
        assert time.time() < ledger["deadline_unix"]
        combined = ledger["prior_campaign_wall_seconds"] + time.time() - ledger["started_unix"]
        assert combined < self.config.values["budget"]["user_maximum_hours_exclusive"] * 3600
        result = {"status": "passed", "runs": checked, "same_test_manifest_all_models": True,
                  "training_exposure_verified": True, "best_checkpoint_verified": True,
                  "mutations_use_updated_full_checkpoint": True,
                  "deferred_stages_executed": False, "combined_wall_seconds_at_audit": combined}
        save_json(root / "output_audit.json", result)
        return result

    def run(self):
        root = self.config.results
        runs = json.loads((root / "neural_training.json").read_text())["runs"]
        neural = json.loads((root / "benchmark/neural_summary.json").read_text())
        classical = json.loads((root / "benchmark/classical_summary.json").read_text())
        summaries = [classical, *neural]
        audit = self.audit(runs, summaries)
        before = {r["model"]: r for r in read_tsv(PREVIOUS / "results/benchmark/comparison.tsv")}
        comparisons = [{"model": r["model"], "pairs": r["pairs"],
                        "balanced_bits_per_base": r["balanced_bits_per_base"],
                        "token_weighted_bits_per_base": r["token_weighted_bits_per_base"],
                        "previous_capped_bits_per_base": float(before[r["model"]]["balanced_bits_per_base"]),
                        "previous_minus_new_bits_per_base": float(before[r["model"]]["balanced_bits_per_base"]) - r["balanced_bits_per_base"]}
                       for r in summaries]
        write_tsv(root / "benchmark/comparison.tsv", comparisons)
        category_rows = [{"model": r["model"], "category": label,
                          "balanced_base_fraction": r[label + "_base_fraction"],
                          "bits_per_base": r[label + "_bits_per_base"], "accuracy": r[label + "_accuracy"]}
                         for r in neural for label in ["unchanged", "different_aligned", "target_insertion"]]
        write_tsv(root / "benchmark/base_categories.tsv", category_rows)
        self.plot(runs)
        all_converged = len(runs) == 4 and all(r["convergence_established"] for r in runs)
        full = next(r for r in neural if r["model"] == "full")
        distance_free = next((r for r in neural if r["model"] == "no_distance"), None)
        relative = "lower" if full["balanced_bits_per_base"] < classical["balanced_bits_per_base"] else "higher"
        outcome = f"The full model has {relative} test loss than the classical baseline: {full['balanced_bits_per_base']:.4f} versus {classical['balanced_bits_per_base']:.4f} bits/base."
        settings = self.config.values["train"]["convergence"]
        status = "All four neural runs reached the predeclared validation plateau." if all_converged else "The compute safety limit prevented one or more models from reaching the predeclared plateau."
        resource = "../../../tests/2026-11-17_ltr10_convergence/results"
        report = REPO / "reports/te_evolution/ltr10_prediction/2026-11-17_validation_convergence.html"
        content = f'''<!doctype html><html><head><meta charset="utf-8"><title>LTR10 training to validation convergence</title>
<style>body{{max-width:1150px;margin:36px auto;padding:0 24px;font:16px/1.55 system-ui;color:#182632}}table{{border-collapse:collapse;width:100%;margin:20px 0}}th,td{{padding:8px;border-bottom:1px solid #ccc;text-align:left}}th{{background:#edf2f7}}img{{max-width:100%}}.note{{border-left:4px solid #a65f24;padding-left:16px}}</style></head><body>
<h1>LTR10: training until validation stops improving</h1>
<p class="note"><b>{status}</b> {outcome} This is evidence of an optimization plateau under the specified rule, not proof of a global optimum or of biological constraint.</p>
<h2>Why this run replaces the token-limited experiment</h2>
<p>The previous 100-million-target-base ceiling stopped the full model while validation loss was still improving. All four neural variants were retrained from the same initial seed (17), because the previous saved weights did not include optimizer or random-number states. Previous results are preserved. The architecture, selected width 256, data, pair manifests, weighting, and test branch were unchanged.</p>
<h2>Stopping rule specified before training</h2>
<p>Evaluate all 1,799 validation directions after each 5 million processed target bases. A decrease of more than {settings['minimum_improvement_bits_per_base']} bits/base is a meaningful improvement. Five consecutive checks without one halve AdamW's learning rate, starting at 0.0003. At the minimum rate of 0.000003, ten checks without a meaningful improvement end training. Each rate change restarts patience. The absolute lowest validation loss selects the saved checkpoint, independently of the plateau threshold. There is no target-base ceiling.</p>
<p>The original 12-hour total compute allowance remains a safety limit, including the prior campaign's 45.49 minutes. A wall-time termination is explicitly marked incomplete, never convergence. Full model, optimizer, sampling queue, and CPU/GPU random state are saved at each validation. A GPU replay check verified identical parameters and metrics after restoring a training step.</p>
<p>All variants use the same convergence rule; they may consume different numbers of weighted examples and different runtimes. This compares validation-selected trained models, rather than equal-compute models. Source masking, batch size 4, weight decay 0.01, and all other model settings are unchanged.</p>
{self.table(runs, ['variant','target_bases_seen','steps','best_validation_bits_per_base','best_step','elapsed_seconds','stop_reason'])}
<img src="{resource}/benchmark/convergence_curves.png" alt="Validation loss and learning rates throughout training">
<h2>Fixed held-out branch</h2>
<p>Lower bits/base is better. All models score the same 3,012 directed pairs, weighted equally by species and then related groups. The classical baseline was reused byte-for-byte because only neural optimization changed.</p>
{self.table(comparisons, ['model','balanced_bits_per_base','previous_capped_bits_per_base','previous_minus_new_bits_per_base'])}
<h2>Unchanged and changed bases</h2>
{self.table(category_rows, ['model','category','balanced_base_fraction','bits_per_base','accuracy'])}
<h2>Interpretation limits and retained scope</h2>
<p>The test branch is almost entirely LTR10F. Validation was randomly selected from development directions and can include reverse partners of training pairs; it measures internal optimization progress. A validation plateau does not ensure generalization to the much more divergent test branch. Test results from the earlier experiment were already available, so this is a documented optimization revision on an existing benchmark, not a newly untouched test evaluation. Test loss did not control stopping, checkpoint selection, or learning-rate changes.</p>
<p>Single-mutation maps were recomputed on the same 12 preselected conditions using the newly selected full checkpoint. They remain conditional model sensitivity, not validated evolutionary constraint. Interaction scans, sequence organization, multiple-seed reliability, and biological validation remain unexecuted.</p>
<p><a href="{resource}/frozen_protocol.json">Frozen policy and source hashes</a> · <a href="{resource}/output_audit.json">Output audit</a> · <a href="{resource}/benchmark/comparison.tsv">Comparison table</a> · <a href="{resource}/mutations/single_substitutions.tsv">Updated single substitutions</a> · <a href="2026-11-17_branch_prediction.html">Previous capped experiment</a></p>
</body></html>'''
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(content)
        result = {"report": str(report), "all_converged_by_validation_rule": all_converged,
                  "comparison": comparisons, "full_beats_classical": full["balanced_bits_per_base"] < classical["balanced_bits_per_base"],
                  "full_beats_no_distance": full["balanced_bits_per_base"] < distance_free["balanced_bits_per_base"] if distance_free else None,
                  "audit": audit, "deferred_stages_executed": False}
        save_json(root / "final_summary.json", result)
        return result

    def plot(self, runs):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, layout="constrained")
        for run in runs:
            history = json.loads((self.config.results / "runs" / run["name"] / "validation_history.json").read_text())
            x = [r["target_bases_seen"] / 1e6 for r in history]
            line, = axes[0].plot(x, [r["balanced_bits_per_base"] for r in history], label=run["name"])
            axes[1].step(x, [r["next_learning_rate"] for r in history], where="post", color=line.get_color())
        axes[0].axvline(100, linestyle="--", color="gray", label="Previous stopping limit")
        axes[0].set_ylabel("Balanced validation bits/base")
        axes[0].legend()
        axes[1].set_yscale("log")
        axes[1].set_ylabel("Learning rate")
        axes[1].set_xlabel("Processed target bases (millions)")
        fig.savefig(self.config.results / "benchmark/convergence_curves.png", dpi=160)
        plt.close(fig)

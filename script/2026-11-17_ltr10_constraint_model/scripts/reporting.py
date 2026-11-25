"""Write a prediction/single-mutation report without running deferred analyses."""
from __future__ import annotations

from collections import defaultdict
import html
import json
from pathlib import Path

import numpy as np

from common import REPO, read_tsv, save_json, write_tsv
from dataset import Weighting


class BenchmarkReport:
    def __init__(self, config):
        self.config = config

    @staticmethod
    def table(rows, fields):
        def cell(value):
            if isinstance(value, float):
                return f"{value:.5f}"
            return html.escape(str(value))
        return "<table><thead><tr>" + "".join(f"<th>{html.escape(k.replace('_', ' '))}</th>" for k in fields) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{cell(row.get(k, '—'))}</td>" for k in fields) + "</tr>" for row in rows) + "</tbody></table>"

    def run(self):
        root = self.config.results
        neural = json.loads((root / "benchmark/neural_summary.json").read_text())
        classical = json.loads((root / "benchmark/classical_summary.json").read_text())
        runs = json.loads((root / "neural_training.json").read_text())["runs"]
        protocol = json.loads((root / "frozen_protocol.json").read_text())
        selection = json.loads((root / "width_selection.json").read_text())
        mutations = json.loads((root / "mutations/receipt.json").read_text()) if (root / "mutations/receipt.json").exists() else {"status": "not_run"}
        common = [classical, *neural]
        table = [{key: row[key] for key in ["model", "pairs", "balanced_bits_per_base", "token_weighted_bits_per_base"]} for row in common]
        write_tsv(root / "benchmark/comparison.tsv", table)
        full = next(r for r in neural if r["model"] == "full")
        effects = [{"comparison": f'full vs {r["model"]}', "other_minus_full_bits_per_base": r["balanced_bits_per_base"] - full["balanced_bits_per_base"]} for r in common if r["model"] != "full"]
        write_tsv(root / "benchmark/effects.tsv", effects)
        strata = []
        bins = json.loads((self.config.path_for("split") / "distance_bins.json").read_text())["boundaries"]
        for model in [r["model"] for r in common]:
            rows = read_tsv(root / "benchmark" / f"{model}_test_scores.tsv")
            groups = defaultdict(list)
            for row in rows:
                for field in ["target_species", "target_subfamily"]:
                    groups[field, row[field]].append(row)
                distance_bin = min(max(int(np.searchsorted(bins, float(row["distance"]), side="right")) - 1, 0), len(bins) - 2)
                groups["training_distance_bin", str(distance_bin)].append(row)
                groups["internal_gap_bases", "present" if int(row["internal_gap_bases"]) else "absent"].append(row)
            for (field, level), subset in groups.items():
                strata.append({"model": model, "stratum": field, "level": level, "pairs": len(subset), "balanced_bits_per_base": Weighting.mean(subset)})
        write_tsv(root / "benchmark/predictive_strata.tsv", strata)
        category_rows = [{"model": r["model"], "category": label, "balanced_base_fraction": r[label + "_base_fraction"], "bits_per_base": r[label + "_bits_per_base"], "accuracy": r[label + "_accuracy"]}
                         for r in neural for label in ["unchanged", "different_aligned", "target_insertion"]]
        write_tsv(root / "benchmark/base_categories.tsv", category_rows)
        self.curves(runs)
        report_dir = REPO / "reports/te_evolution/ltr10_prediction"
        report_dir.mkdir(parents=True, exist_ok=True)
        output = report_dir / "2026-11-17_branch_prediction.html"
        resource = "../../../tests/2026-11-17_ltr10_constraint_model/results"
        distance_free = next(r for r in neural if r["model"] == "no_distance")
        outcome = (
            f"The full neural model has not met the predictive benchmark: its held-out loss is {full['balanced_bits_per_base']:.3f} bits per base, "
            f"compared with {classical['balanced_bits_per_base']:.3f} for the classical baseline."
            if full["balanced_bits_per_base"] >= classical["balanced_bits_per_base"] else
            "The full neural model improves held-out likelihood over the classical baseline in this one-branch, one-seed comparison."
        )
        distance_outcome = (
            f"The distance-free model scores {distance_free['balanced_bits_per_base']:.3f}; adding distance does not improve the observed test result."
            if full["balanced_bits_per_base"] >= distance_free["balanced_bits_per_base"] else
            f"The distance-free model scores {distance_free['balanced_bits_per_base']:.3f}; the full model has lower test loss in this run."
        )
        gallery = ""
        if mutations.get("targets"):
            first = mutations["targets"][0]["test_row_index"]
            gallery = f'<img src="{resource}/mutations/target_{first}.png" alt="First preselected target mutation-sensitivity map">'
            gallery += "<p>All preselected maps: " + " · ".join(f'<a href="{resource}/mutations/target_{r["test_row_index"]}.png">target {r["test_row_index"]}</a>' for r in mutations["targets"]) + "</p>"
        content = f"""<!doctype html><html><head><meta charset="utf-8"><title>LTR10 branch prediction</title>
<style>body{{max-width:1100px;margin:36px auto;padding:0 24px;font:16px/1.55 system-ui;color:#182632}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{padding:8px 12px;text-align:left;border-bottom:1px solid #cbd5df}}th{{background:#edf2f7}}pre{{white-space:pre-wrap;background:#edf2f7;padding:16px}}img{{max-width:100%}}.note{{border-left:4px solid #ae6329;padding-left:16px}}</style></head><body>
<h1>LTR10: held-out branch prediction and single-mutation sensitivity</h1>
<p class="note"><b>{outcome}</b> {distance_outcome} The sensitivity maps remain diagnostic model outputs; this experiment does not establish evolutionary constraint.</p>
<p>This is a one-seed prediction benchmark on the corrected nine-primate dataset. Lower bits per target base means better prediction. The test branch was fixed before fitting; its two members in each cherry are both held out.</p>
{self.table(table, ['model', 'pairs', 'balanced_bits_per_base', 'token_weighted_bits_per_base'])}
<p>Primary averaging gives equal weight to target species, then related groups within species, then copies and partners. All models score the same 3,012 directed examples. The token-weighted result is a separate descriptive average.</p>
<h2>What each comparison tests</h2><ul>
<li><b>full:</b> frozen pretrained Borzoi convolutions, projection, two source layers and two paired causal decoder layers.</li>
<li><b>features_only:</b> frozen pretrained Borzoi plus projection and DNA decoder; no added source Transformer.</li>
<li><b>random_features:</b> same full architecture, but all convolution and normalization tensors are reset and frozen.</li>
<li><b>no_distance:</b> full architecture trained without a distance embedding.</li>
<li><b>classical:</b> a train-fitted, normalized JC69 substitution/geometric-indel likelihood conditional on the observed target length; this is not an independent neutral background.</li></ul>
{self.table(effects, ['comparison', 'other_minus_full_bits_per_base'])}
<p>Positive differences favor the full model. These are descriptive one-seed effects; no seed-agreement or biological-reliability analysis was run.</p>
<h2>Changed bases are reported separately</h2>
<p>Most aligned bases are unchanged. The table below separates prediction loss and accuracy at unchanged bases, different aligned bases, and positions where the target has a base and the source has a gap. These are conditional per-position losses using the observed target prefix, not independent evolutionary-event probabilities. Gaps do not establish the ancestral direction of an event.</p>
{self.table(category_rows, ['model', 'category', 'balanced_base_fraction', 'bits_per_base', 'accuracy'])}
<h2>Training and checkpoint selection</h2>
<p>Width {selection['width']} was selected using validation only after matched {protocol['width_screen_tokens']:,}-target-base width screens. Each full comparator had a {protocol['tokens_per_full_run']:,}-target-base ceiling, AdamW learning rate 0.0003, weight decay 0.01, batch size 4, dropout 0.1, gradient clipping 1.0, and seed 17. The loss adds separately averaged target prediction and masked-source reconstruction terms. Source masking hides 15% of bases before Borzoi. Validation uses clean sources.</p>
{self.table(runs, ['variant', 'width', 'target_bases_seen', 'steps', 'best_validation_bits_per_base', 'best_step', 'elapsed_seconds', 'stop_reason'])}
<p>All four runs used exactly the same weighted training draws, visiting {runs[0]['unique_training_rows_used']:,} of the 10,195 available directed rows; repeated draws reflect the approved species/group balancing. Token ceilings and validation patience are stopping rules, not proof of convergence. The frozen feature model has 28,458,400 parameters. Model-specific trainable counts and complete settings are recorded in <a href="{resource}/frozen_protocol.json">the protocol</a> and run receipts.</p>
<img src="{resource}/benchmark/validation_curves.png" alt="Validation learning curves">
<h2>Data and interpretation limits</h2>
<p>The database contains 15,474 observed LTR10 records, with unknown-base records and alternative assembly records removed. The frozen split contains 10,195 training, 1,799 validation and 3,012 test directions. Random direction-level validation permits reverse training partners; it is an internal monitor. The test branch is much more divergent from training and is almost entirely LTR10F (3,008 of 3,012 directions). This branch result does not establish generalization to every LTR10 branch or species.</p>
<p>Tree construction used the complete cohort, including test sequences. Distances are estimated tree-path substitutions per base, not known elapsed time or ancestor–descendant labels. Sources contain only observed LTR DNA with zero edge padding. Targets cover the observed shared region; length and source interval are supplied. No complete biological length or EOS is predicted.</p>
<p>The shortest Borzoi feature stride is eight bases. Copying pooled cells back to source coordinates does not restore lost single-base information; the added source layers and their positional encoding must work with that limitation. The fixed PEINT geometric distance embedding is used without rescaling. Its numerical changes can be small at these distances; the trained no-distance control assesses whether it adds predictive information here.</p>
<h2>Single-base sensitivity maps</h2>
<p>Status: {html.escape(mutations['status'])}. The panel was hash-selected before training. Each of the three alternative DNA bases is scored at every observed target position, using the fixed partner and measured distance. Positive change in full-sequence negative log probability means the model considers that mutation less likely under this condition. Downstream target-prefix effects are included. Scoring uses float32 without TF32 to resolve small likelihood differences.</p>
<p class="note">These are conditional mutation-sensitivity scores, not calibrated selection or functional constraint. An independent mutation background is unavailable. Interaction scans, sequence-organization tests, seed/distance reliability studies and external biological validation were not executed.</p>
{gallery}
<p><a href="{resource}/mutations/single_substitutions.tsv">Single-substitution table</a> · <a href="{resource}/mutation_panel.tsv">Frozen panel</a> · <a href="{resource}/benchmark/predictive_strata.tsv">Predictive strata</a> · <a href="{resource}/pilot.json">Pilot measurements</a></p>
<h2>Provenance</h2><p>Implementation and reproduction instructions are in <a href="../../../tests/2026-11-17_ltr10_constraint_model/README.md">the experiment README</a>. Existing preprocessing artifacts were verified, not regenerated. The architecture uses PEINT's paired layers and fixed geometric embedding, with a DNA-specific head and frozen Borzoi convolutional source features.</p>
<p><a href="https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py">Pinned PEINT layer implementation</a> · <a href="https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer_modules.py">Pinned distance embedding</a></p>
</body></html>"""
        output.write_text(content)
        result = {"report": str(output), "comparison": table, "effects": effects, "mutation_status": mutations["status"],
                  "interactions_executed": False, "reliability_and_biology_executed": False}
        save_json(root / "final_summary.json", result)
        return result

    def curves(self, runs):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        for run in runs:
            history = json.loads((self.config.results / "runs" / run["name"] / "validation_history.json").read_text())
            ax.plot([r["target_bases_seen"] / 1e6 for r in history], [r["balanced_bits_per_base"] for r in history], marker=".", label=run["variant"])
        ax.set_xlabel("Processed target bases (millions)")
        ax.set_ylabel("Balanced validation bits per base")
        ax.legend()
        fig.savefig(self.config.results / "benchmark/validation_curves.png", dpi=160)
        plt.close(fig)

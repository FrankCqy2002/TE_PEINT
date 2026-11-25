#!/usr/bin/env python3
"""Summarize the versioned curation and benchmark from their recorded receipts.

This report never changes admission rules, splits, pairs or fitted parameters.
Missing stages are labeled pending rather than borrowing results from v2.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from common import ROOT, WorkflowConfig, read_table, sha256, write_table


class RevisionReport:
    """Produce a human-readable report and reusable QC tables."""

    def __init__(self, config):
        self.config = config
        self.results = config.path_for("results")
        self.output = (
            ROOT.parents[1] / "reports/te_evolution/ltr10_prediction/revision_v3.md"
        )

    @staticmethod
    def table(headers, rows):
        return "\n".join(
            [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
            + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
        )

    def learning_curves(self):
        """Plot recorded losses only; no smoothing affects model selection."""
        import os

        os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10-matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
        for ax, name in zip(axes, ["M1", "M2", "M3"]):
            for seed in self.config.values["train"]["seeds"]:
                path = (
                    self.config.path_for("checkpoints")
                    / f"{name}_seed{seed}/trace.jsonl"
                )
                trace = [json.loads(line) for line in path.read_text().splitlines()]
                train = [r for r in trace if "train_nll_nats_per_base" in r]
                chunks = [train[i : i + 25] for i in range(0, len(train), 25)]
                (line,) = ax.plot(
                    [
                        mean(r["processed_target_tokens"] for r in chunk) / 1e6
                        for chunk in chunks
                    ],
                    [
                        mean(r["train_nll_nats_per_base"] for r in chunk) / np.log(2)
                        for chunk in chunks
                    ],
                    alpha=0.45,
                    linewidth=1,
                )
                val = [r for r in trace if "validation_bits_per_base" in r]
                ax.plot(
                    [r["processed_target_tokens"] / 1e6 for r in val],
                    [r["validation_bits_per_base"] for r in val],
                    "o--",
                    color=line.get_color(),
                    markersize=3,
                    label=f"Seed {seed}",
                )
            ax.set(title=name, xlabel="Processed target tokens (millions)")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Bits per observed target base")
        fig.suptitle(
            "Solid: sampled training loss; dashed: LTR10C validation NLL", fontsize=11
        )
        fig.tight_layout()
        path = self.results / "figures/learning_curves.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)
        return path

    def log_comparison(self, comparison):
        """Publish scalar benchmark summaries using the verified global account."""
        import yaml
        from tracking import WandbTracker

        settings = yaml.safe_load((ROOT / "config/wandb.yaml").read_text())["wandb"]
        tracker = WandbTracker(
            {**settings, "group": "ltr10-nine-species-v3"}, ROOT / "results/tracking"
        )
        tracker.require_verified()
        tracker.start(
            "benchmark-summary-v3",
            {
                "config_sha256": sha256(self.config.path),
                "score_sha256": comparison["score_sha256"],
            },
        )
        try:
            metrics = {}
            for name, result in comparison["comparisons"].items():
                metrics[f"comparison/{name}"] = result["delta_bits_per_base"]
                metrics[f"comparison/{name}_ci_low"] = result["ci95"][0]
                metrics[f"comparison/{name}_ci_high"] = result["ci95"][1]
            for name in ["M0", "M1", "M2", "M3"]:
                metrics[f"focal_bits/{name}"] = mean(
                    comparison["summaries"][f"{name}_seed{s}"]["per_subfamily"][
                        "LTR10C"
                    ]
                    for s in self.config.values["train"]["seeds"]
                )
            tracker.log(metrics, 0)
            receipt = {
                "run_url": tracker.run.url,
                "score_sha256": comparison["score_sha256"],
                "metrics": metrics,
            }
        finally:
            tracker.finish()
        from common import write_json

        write_json(self.results / "benchmark/wandb_summary.json", receipt)
        return receipt["run_url"]

    def run(self, log_wandb=False):
        data = self.config.output
        audit = json.loads((data / "data_audit.json").read_text())
        candidates = [
            json.loads(line)
            for line in (data / "candidates.jsonl").read_text().splitlines()
        ]
        by_assembly = []
        for item in audit["assemblies"]:
            by_assembly.append(
                {
                    "assembly": item["assembly"],
                    "annotation_records": item["original_annotation_records"],
                    "candidate_copies": item["reconciled_candidates"],
                    "accepted_copies": item["accepted"],
                    "discovery_seeds": item["novel_search_seed_records"],
                }
            )
        write_table(self.results / "curation_by_assembly.tsv", by_assembly)
        inventory = Counter(r["subfamily"] for r in candidates)
        families = [
            {"subfamily": f, "candidate_copies": inventory[f], "accepted_copies": n}
            for f, n in sorted(audit["accepted_subfamily_counts"].items())
        ]
        write_table(self.results / "curation_by_subfamily.tsv", families)
        sections = [
            "# Nine-species LTR10 revision (v3)",
            (
                f"The corrected inventory starts with **{audit['input_copies']:,} RepeatMasker annotation records** "
                f"and contains **{audit['candidate_copies']:,} reconciled candidate copies**. "
                f"**{audit['accepted_copies']:,} copies** pass the automated whole-copy/native-context checks. "
                "These are different counting units: annotations can be fragments, and the modeling subset is not a genome-wide copy census."
            ),
            self.table(
                [
                    "Assembly",
                    "Annotation records",
                    "Candidate copies",
                    "Modeling copies",
                ],
                [
                    [
                        r["assembly"],
                        r["annotation_records"],
                        r["candidate_copies"],
                        r["accepted_copies"],
                    ]
                    for r in by_assembly
                ],
            ),
            self.table(
                ["Subfamily", "Candidate copies", "Modeling copies"],
                [
                    [r["subfamily"], r["candidate_copies"], r["accepted_copies"]]
                    for r in families
                ],
            ),
            (
                f"Orthology is optional: **{audit['accepted_without_resolved_orthology']:,} admitted copies** have no resolved orthology. "
                f"The cohort includes {audit['accepted_coverage_below_90_percent']:,} copies below 90% consensus coverage "
                f"and {audit['accepted_internal_deletions']:,} with internal consensus deletions. "
                "No minimum four-copy insertion group is required. Every target remains contiguous, ungapped native genomic DNA."
            ),
            (
                f"Independent searches of all nine genomes produced {sum(r['discovery_seeds'] for r in by_assembly):,} "
                f"nonoverlapping discovery seeds and {audit['accepted_discovery_only']:,} accepted discovery-only copies. "
                "Thus the larger modeling cohort comes from corrected curation/admission, not thousands of newly discovered insertions. "
                "This search does not establish exhaustive genome-wide sensitivity."
            ),
            (
                "LTR10A required an explicit library audit. A 561-bp local model was supported by a native-flank alignment "
                "of 50 human loci separated by at least 20 kb; the original 609-bp Dfam model remains available. "
                "This empirical family variant is not an inferred ancestor. Its sequence, support table, MSA, "
                "selection rule and checksums are retained in `data/ltr10_evolution/raw/nine_species_v3/curated_library/`."
            ),
            (
                "Terminal anchors, independent local alignment and alignment-penalty sensitivity constrain boundaries. "
                "Unknown sequence, unsupported termini, competing repeats and unresolved nested insertions remain in the inventory "
                "with explicit reasons. Exclusion reasons overlap, so their counts should not be added as disjoint categories."
            ),
        ]
        if (data / "split_audit.json").exists():
            split = json.loads((data / "split_audit.json").read_text())
            sections += [
                self.table(
                    [
                        "Fold",
                        "Admitted copies",
                        "Connected groups",
                        "Evaluation bundles",
                    ],
                    [
                        [
                            f,
                            split["accepted_rows_by_fold"].get(f, 0),
                            split["blocks_by_fold"][f],
                            split["evaluation_bundles_by_fold"][f],
                        ]
                        for f in ["train", "validation", "test"]
                    ],
                ),
                (
                    "Grouping retains known orthology/provirus links, possible paired LTRs, original-annotation links, "
                    "exact/reverse-complement duplicates, overlapping source contexts and confirmed ≥98% global edit identity. "
                    "Excluded records can connect admitted copies. Deterministic disjoint bundles of at most eight connected "
                    "groups are fixed before model fitting; only within-bundle pairs enter evaluation. "
                    "Neither unknown orthology nor different bundles prove independent evolutionary ancestry."
                ),
            ]
        if (data / "pair_audit.json").exists():
            pairs = json.loads((data / "pair_audit.json").read_text())
            test = read_table(data / "test_pairs.tsv")
            focal = [r for r in test if r["subfamily"] == "LTR10C"]
            sections += [
                (
                    f"Frozen directed pairs: {pairs['fold_counts']}. Pair types across folds: {pairs['pair_type_counts']}. "
                    f"The focal test set has {len(focal):,} directions, {len({r['pair_id'] for r in focal}):,} unordered pairs "
                    f"and {len({r['block'] for r in focal}):,} evaluation bundles."
                ),
                (
                    "Same-subfamily MAFFT alignments feed FastTree GTR+CAT20 topology estimation with Gamma20 branch rescaling. "
                    "Gappy columns below 20% ACGT occupancy are removed only for tree inference. Complete observed strings remain "
                    "in the neural targets. Distances are path sums in substitutions/base, not insertion age. "
                    "Family-model curation, similarity grouping and distance labels use unsupervised full-cohort information "
                    "and are disclosed as transductive preprocessing."
                ),
            ]
        if (data / "integrity_audit.json").exists():
            checks = json.loads((data / "integrity_audit.json").read_text())
            sections.append(
                f"Integrity audit: **{checks['status']}**. Verified {checks['native_sequences_verified']:,} native strings "
                f"and their strand/context mappings, {checks['full_alignment_strings_verified']:,} complete alignment strings, "
                f"and {checks['historical_sequences_reconfirmed']:,} retained historical intervals. "
                f"Historical sequence was unavailable for {checks['historical_sequences_unavailable']:,} contributing intervals. "
                f"The independent top-five k-mer neighbor audit found {checks['test_copies_with_near_train_neighbor']} "
                "test copies above the train-neighbor identity threshold; retrieval is not exhaustive. "
                "All pair directions, folds and recorded grouping edges were checked."
            )
        sections.append(
            "The PyTorch model retains a single-nucleotide path, width 128, two encoder and two causal decoder blocks, "
            "four heads, RoPE, distance conditioning and teacher-forced A/C/G/T/EOS likelihood. "
            "M1 trains on LTR10C; M2 pools all nine subfamilies; M3 pools without Borzoi. M1/M2 use all seven frozen "
            "pretrained Borzoi convolution layers, source-only native ±512-bp context and taps at strides 8/32/64 "
            "(receptive fields 78/294/582 bp; 3,712 channels). Frozen CNN parameters: 28,458,400; "
            "trainable M1/M2 parameters: 1,420,038. Independent TensorFlow/PyTorch numerical agreement was verified."
        )
        settings = self.results / "full_training_settings.md"
        baseline_pilot = self.config.path_for("checkpoints") / "M0_pilot/result.json"
        if baseline_pilot.exists():
            pilot = json.loads(baseline_pilot.read_text())
            sections.append(
                f"The classical baseline pilot fitted {pilot['fit_receipt']['rows']} training pairs; "
                f"status: {pilot['status']}. Global and per-family optimizer outcomes are retained in its receipt. "
                f"[Online baseline pilot]({pilot['run_url']})."
            )
        if settings.exists():
            sections.append(
                "All three online W&B pilots passed before full training. "
                f"[Pilot results and full settings]({settings}) specify AdamW 3e-4, batch 4, "
                "seeds 17/29/43, a two-million-target-token ceiling per neural run and focal validation every 200k tokens. "
                "Training samples balance family, connected target group and species; validation selects the checkpoint. "
                "A passed pilot demonstrates executable gradients/logging, not predictive usefulness."
            )
        runs = []
        for seed in self.config.values["train"]["seeds"]:
            for name in ["M1", "M2", "M3"]:
                path = (
                    self.config.path_for("checkpoints")
                    / f"{name}_seed{seed}/result.json"
                )
                if path.exists():
                    runs.append(json.loads(path.read_text()))
        if runs:
            sections += [
                self.table(
                    [
                        "Run",
                        "Target tokens",
                        "LTR10C tokens",
                        "Unique target groups",
                        "Validation bits/base",
                        "Seconds",
                    ],
                    [
                        [
                            f"{r['model']}/{r['seed']}",
                            r["processed_target_tokens"],
                            r["processed_target_tokens_by_subfamily"].get("LTR10C", 0),
                            r["unique_connected_groups_seen"],
                            f"{r['best_validation_bits_per_base']:.5f}",
                            f"{r['runtime_seconds']:.1f}",
                        ]
                        for r in runs
                    ],
                ),
                (
                    "Equal total budgets do not imply equal focal exposure. Reaching the ceiling is not evidence of convergence. "
                    "Per-step losses, validation values, sampling repeats, checkpoints and online W&B links are retained for each run."
                ),
            ]
        if len(runs) == 9:
            sections.append(f"![Recorded learning curves]({self.learning_curves()})")
        online_audit = self.results / "wandb_run_audit.json"
        if online_audit.exists():
            online = json.loads(online_audit.read_text())
            sections.append(
                f"W&B read-back audit: **{online['status']}**, {online['verified_runs']} finished pilot/training runs with matching final counters."
            )
        comparison_path = self.results / "benchmark/comparison.json"
        if comparison_path.exists():
            result = json.loads(comparison_path.read_text())
            if result["score_sha256"] != sha256(
                comparison_path.parent / "per_pair_scores.tsv"
            ):
                raise ValueError("Comparison score file changed")
            if log_wandb:
                sections.append(
                    f"[Online benchmark summary]({self.log_comparison(result)})."
                )
            sections.append(
                self.table(
                    ["Model", "Mean focal test bits/base (lower is better)"],
                    [
                        [
                            name,
                            f"{mean(result['summaries'][f'{name}_seed{s}']['per_subfamily']['LTR10C'] for s in self.config.values['train']['seeds']):.6f}",
                        ]
                        for name in ["M0", "M1", "M2", "M3"]
                    ],
                )
            )
            for name, value in result["comparisons"].items():
                sections.append(
                    f"{name}: **{value['delta_bits_per_base']:.6f} bits/base**, "
                    f"paired 95% interval [{value['ci95'][0]:.6f}, {value['ci95'][1]:.6f}]. "
                    "Positive differences favor M2. Resampling keeps both directions and all pairs in a "
                    "prespecified bundle together, while resampling seeds. Remaining clade dependence and tree uncertainty are unmodeled."
                )
            delta = result["comparisons"]["M1_minus_M2"]
            if delta["ci95"][1] < 0:
                sections.append(
                    f"Under this fixed total-token budget, pooled training **worsened** focal prediction by "
                    f"{-delta['delta_bits_per_base']:.4f} bits/base on average. "
                    "This is a budget-conditional negative result. The pooled model received much less focal-family exposure; "
                    "it does not establish that pooling cannot help with a different training budget."
                )
            elif delta["ci95"][0] > 0:
                sections.append(
                    "Pooling reduced focal held-out NLL under the fixed budget. Generation/indel diagnostics below must also be considered before claiming a broader predictive benefit."
                )
            else:
                sections.append(
                    "The pooling comparison is inconclusive at this budget: its paired interval includes zero."
                )
            baseline_effect = result["comparisons"]["M0_minus_M2"]
            if baseline_effect["ci95"][1] < 0:
                sections.append(
                    "The classical baseline also outperformed M2 on focal test NLL. "
                    "The corrected data and executable neural training do not by themselves establish added predictive value."
                )
            cnn_effect = result["comparisons"]["M3_minus_M2"]
            if cnn_effect["ci95"][0] <= 0 <= cnn_effect["ci95"][1]:
                sections.append(
                    "The Borzoi increment is inconclusive: the paired interval for M3 minus M2 includes zero."
                )
            family_rows = []
            for family in sorted(audit["accepted_subfamily_counts"]):
                row = {"subfamily": family}
                for name in ["M0", "M1", "M2", "M3"]:
                    values = [
                        result["summaries"][f"{name}_seed{s}"]["per_subfamily"].get(
                            family
                        )
                        for s in self.config.values["train"]["seeds"]
                    ]
                    row[name] = (
                        mean(values) if all(v is not None for v in values) else None
                    )
                family_rows.append(row)
            write_table(
                self.results / "benchmark/per_subfamily_summary.tsv", family_rows
            )
            sections.append(
                self.table(
                    ["Subfamily", "M0", "M1", "M2", "M3"],
                    [
                        [
                            r["subfamily"],
                            *[
                                f"{r[name]:.4f}" if r[name] is not None else "—"
                                for name in ["M0", "M1", "M2", "M3"]
                            ],
                        ]
                        for r in family_rows
                    ],
                )
            )
            samples = []
            for path in sorted(comparison_path.parent.glob("M*_seed*_generation.json")):
                name = path.name.split("_")[0]
                for sample in json.loads(path.read_text())["samples"]:
                    samples.append(dict(model=name, **sample))
            sections.append(
                self.table(
                    [
                        "Model",
                        "Free-running samples",
                        "EOS termination fraction",
                        "Mean length",
                        "Mean inserted bases",
                        "Mean deleted bases",
                        "Ambiguous alignment fraction",
                    ],
                    [
                        [
                            name,
                            len(selected),
                            f"{mean(r['terminated'] for r in selected):.3f}",
                            f"{mean(r['length'] for r in selected):.1f}",
                            f"{mean(sum(r['insertions']) for r in selected):.1f}",
                            f"{mean(sum(r['deletions']) for r in selected):.1f}",
                            f"{mean(r['ambiguous_alignment'] for r in selected):.3f}",
                        ]
                        for name in ["M0", "M1", "M2", "M3"]
                        if (selected := [r for r in samples if r["model"] == name])
                    ],
                )
            )
            sampled_sources = {r["source_id"] for r in samples}
            observed = {}
            for row in test:
                if row["source_id"] in sampled_sources:
                    observed.setdefault(row["source_id"], row)
            sections.append(
                f"The {len(observed)} fixed generation conditions have observed target mean length "
                f"{mean(int(r['target_length']) for r in observed.values()):.1f} bp and mean observed length change "
                f"{mean(int(r['target_length_change']) for r in observed.values()):+.1f} bp. "
                "Neural EOS/cap-hit outcomes show that free-running generation is not yet uniformly reliable."
            )
            diagnostics = []
            for name in ["M1", "M2", "M3"]:
                by_factor = {}
                for seed in self.config.values["train"]["seeds"]:
                    original = result["summaries"][f"{name}_seed{seed}"][
                        "per_subfamily"
                    ]["LTR10C"]
                    for entry in json.loads(
                        (
                            comparison_path.parent / f"{name}_seed{seed}_distance.json"
                        ).read_text()
                    ):
                        by_factor.setdefault(entry["distance_factor"], []).append(
                            entry["per_subfamily"]["LTR10C"] - original
                        )
                diagnostics += [
                    {
                        "model": name,
                        "distance_perturbation": factor,
                        "mean_change_focal_bits_per_base": mean(values),
                    }
                    for factor, values in by_factor.items()
                ]
            write_table(self.results / "benchmark/distance_summary.tsv", diagnostics)
            sections.append(
                self.table(
                    ["Model", "Distance perturbation", "Change in focal bits/base"],
                    [
                        [
                            r["model"],
                            r["distance_perturbation"],
                            f"{r['mean_change_focal_bits_per_base']:+.5f}",
                        ]
                        for r in diagnostics
                    ],
                )
            )
            sections.append(
                "Positive distance-perturbation differences mean worse NLL with the same sequences. Sensitivity to distance alone does not establish calibration. Free-running indel summaries include capped outputs and ambiguous alignments; they are descriptive alignment outcomes, not calibrated event probabilities."
            )
            sections.append(
                "Full pair scores, species/subfamily/indel/CpG strata, distance perturbations and free-running "
                "substitution/indel diagnostics are in `results/v3/benchmark/`. Likelihood and sampled-sequence "
                "diagnostics measure different behavior. M0 is a normalized training-fitted JC69/indel transducer; "
                "its substitution process is simpler than the GTR tree model and omits context dependence."
            )
        else:
            sections.append(
                f"**Revised benchmark pending.** {len(runs)} of nine full neural runs have recorded results. "
                "No v2 result is substituted for the revised cohort."
            )
        sections += [
            (
                "Automated boundary support is not manual biological validation. The high-confidence whole-copy subset is "
                "ascertained toward observable termini and adequate assembly context. Known orthology remains incomplete, "
                "related clades can cross folds, and the result concerns new loci in represented families/species. "
                "These scores are not fitness estimates, reconstructed ancestry or proof of regulatory constraint."
            ),
            (
                f"[Processing note]({ROOT.parents[1] / 'data/ltr10_evolution/processing/2026-11-14_v3/README.md'}) · "
                f"[Runnable YAML]({self.config.path}) · [Experiment README]({ROOT / 'README.md'})"
            ),
        ]
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text("\n\n".join(sections) + "\n")
        print(self.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/benchmark.v3.yaml"
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Log final scalar comparisons online"
    )
    args = parser.parse_args()
    RevisionReport(WorkflowConfig(args.config)).run(args.wandb)

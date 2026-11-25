"""Shared fixed-pair scoring, block uncertainty and separately labeled generation diagnostics."""

from __future__ import annotations
from collections import defaultdict
import json
import math
import random
import time
import numpy as np
import torch
from Bio import Align
from model.baseline import ConditionalTransducer
from model.conditional import ConditionalSequenceModel, DNATokenizer, BOS, EOS
from common import ROOT, read_table, write_table, write_json, sha256, seqhash
from training import PairDataset, Trainer, MetricAggregator


class BlockComparison:
    """Resample seeds and insertion blocks; pair directions never separate."""

    @staticmethod
    def compare(left, right, replicates=1000, seed=20261113):
        def keyed(rows):
            return {
                (int(r["seed"]), r["pair_id"], r["source_id"], r["target_id"]): r
                for r in rows
            }

        a, b = keyed(left), keyed(right)
        if set(a) != set(b):
            raise ValueError(
                "Comparators must score exactly the same directed examples and seeds"
            )
        grouped = defaultdict(lambda: defaultdict(list))
        for key, row in a.items():
            other = b[key]
            if row["block"] != other["block"] or float(row["distance"]) != float(
                other["distance"]
            ):
                raise ValueError("Mismatched block or distance labels")
            grouped[key[0]][row["block"]].append(
                float(row["bits_per_base"]) - float(other["bits_per_base"])
            )
        seeds = sorted(grouped)
        blocks = sorted(grouped[seeds[0]])
        if any(set(grouped[s]) != set(blocks) for s in seeds):
            raise ValueError("Seed-specific missing evaluation blocks")
        values = np.array(
            [[np.mean(grouped[s][block]) for block in blocks] for s in seeds]
        )
        rng = np.random.default_rng(seed)
        boot = [
            float(
                values[
                    np.ix_(
                        rng.integers(len(seeds), size=len(seeds)),
                        rng.integers(len(blocks), size=len(blocks)),
                    )
                ].mean()
            )
            for _ in range(replicates)
        ]
        return dict(
            delta_bits_per_base=float(values.mean()),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
            per_seed={str(s): float(values[i].mean()) for i, s in enumerate(seeds)},
            seeds=len(seeds),
            independent_blocks=len(blocks),
            method="paired seed and insertion-block bootstrap; all rows/directions in a block retained",
            limitation="Few evaluation blocks: uncertainty is descriptive"
            if len(blocks) < 10
            else None,
        )


class GenerationDiagnostics:
    """Free-running strings have separate outputs from teacher-forced likelihoods."""

    def __init__(self, config):
        self.config = config
        torch.set_num_threads(config.values.get("train", {}).get("cpu_threads", 4))

    def conditions(self, dataset):
        """All models generate from identical, outcome-independent focal conditions."""
        seen = set()
        indices = []
        for i in sorted(
            range(len(dataset)), key=lambda i: seqhash(dataset.rows[i]["source_id"])
        ):
            row = dataset.rows[i]
            if (
                row["subfamily"] != self.config.values["focal_subfamily"]
                or row["source_id"] in seen
            ):
                continue
            seen.add(row["source_id"])
            indices.append(i)
            if (
                len(indices)
                >= self.config.values["benchmark"]["generation_source_limit"]
            ):
                break
        return indices

    def generation_cap(self):
        val = read_table(self.config.output / "validation_pairs.tsv")
        return min(
            self.config.values["benchmark"]["generation_max_length"],
            int(math.ceil(1.5 * max(int(r["target_length"]) for r in val))),
        )

    def run_baseline(self, model, dataset, seed):
        rng = np.random.default_rng(seed)
        cap = self.generation_cap()
        results = []
        for i in self.conditions(dataset):
            row = dataset.rows[i]
            source = dataset.copies[row["source_id"]]["sequence"]
            for sample in range(
                self.config.values["benchmark"]["samples_per_condition"]
            ):
                sequence, stopped = model.sample(
                    source, float(row["distance"]), rng, cap, row["subfamily"]
                )
                results.append(
                    dict(
                        source_id=row["source_id"],
                        distance=float(row["distance"]),
                        sample=sample,
                        seed=seed,
                        sequence=sequence,
                        length=len(sequence),
                        length_change=len(sequence) - len(source),
                        terminated=stopped,
                        cap_hit=not stopped,
                        source_copy_accuracy=sum(
                            a == b for a, b in zip(source, sequence)
                        )
                        / max(len(source), len(sequence), 1),
                        **self.alignment_summary(source, sequence),
                    )
                )
        return dict(
            policy={
                "cap": cap,
                "conditions": "same fixed focal sources/distances as neural models",
            },
            samples=results,
        )

    @staticmethod
    def alignment_summary(source, target):
        if not target:
            return dict(
                substitutions=0,
                insertions=[],
                deletions=[len(source)],
                ambiguous_alignment=False,
            )
        aligner = Align.PairwiseAligner(
            mode="global",
            match_score=2,
            mismatch_score=-2,
            open_gap_score=-5,
            extend_gap_score=-1,
        )
        alignments = aligner.align(source, target)
        aln = alignments[0]
        try:
            alignments[1]
            ambiguous = True
        except IndexError:
            ambiguous = False
        substitutions = 0
        insertions = []
        deletions = []
        positions = []
        for (a, c), (b, d) in zip(aln.coordinates.T[:-1], aln.coordinates.T[1:]):
            if a == b:
                insertions.append(int(d - c))
                positions.append(int(a))
            elif c == d:
                deletions.append(int(b - a))
                positions.append(int(a))
            else:
                substitutions += sum(x != y for x, y in zip(source[a:b], target[c:d]))
        return dict(
            substitutions=substitutions,
            insertions=insertions,
            deletions=deletions,
            indel_source_positions=positions,
            ambiguous_alignment=ambiguous,
        )

    @torch.no_grad()
    def run(self, model, dataset, device, seed):
        model.eval()
        settings = self.config.values["benchmark"]
        rng = torch.Generator(device=device).manual_seed(seed)
        # Choose a modest cap using only validation lengths, then freeze it.
        cap = self.generation_cap()
        policy = dict(
            cap=cap,
            selection="min(config cap, 1.5 * maximum validation target length)",
            sources=settings["generation_source_limit"],
            samples_per_condition=settings["samples_per_condition"],
        )
        results = []
        indices = self.conditions(dataset)
        tokenizer = DNATokenizer()
        for i in indices:
            batch, _, rows = dataset.batch([i], device)
            row = rows[0]
            samples = settings["samples_per_condition"]
            memory, valid, dist = model.encode(
                batch["source"], batch["distance"], batch["features"]
            )
            memory = memory.expand(samples, -1, -1)
            valid = valid.expand(samples, -1)
            dist = dist.expand(samples, -1, -1)
            generated = [[] for _ in range(samples)]
            stopped = [False] * samples
            decoder = torch.full((samples, 1), BOS, device=device, dtype=torch.long)
            for step in range(cap + 1):
                logits = (
                    model.decode(decoder, memory, valid, dist)[:, -1]
                    / settings["generation_temperature"]
                )
                tokens = torch.multinomial(logits.softmax(-1), 1, generator=rng)
                for sample, token in enumerate(tokens[:, 0].tolist()):
                    if stopped[sample]:
                        continue
                    if token == EOS:
                        stopped[sample] = True
                    elif step < cap:
                        generated[sample].append(token)
                if all(stopped) or step == cap:
                    break
                decoder = torch.cat([decoder, tokens], dim=1)
            for sample in range(samples):
                sequence = tokenizer.decode(generated[sample])
                source = dataset.copies[row["source_id"]]["sequence"]
                results.append(
                    dict(
                        source_id=row["source_id"],
                        distance=float(row["distance"]),
                        sample=sample,
                        seed=seed,
                        sequence=sequence,
                        length=len(sequence),
                        length_change=len(sequence) - len(source),
                        terminated=stopped[sample],
                        cap_hit=not stopped[sample],
                        source_copy_accuracy=sum(
                            a == b for a, b in zip(source, sequence)
                        )
                        / max(len(source), len(sequence), 1),
                        **self.alignment_summary(source, sequence),
                    )
                )
            print(
                f"Generated {len(results)} samples; last source {row['source_id']}",
                flush=True,
            )
        return dict(policy=policy, samples=results)


class BenchmarkRunner:
    def __init__(self, config):
        self.config = config
        torch.set_num_threads(config.values.get("train", {}).get("cpu_threads", 4))
        self.results = (
            config.path_for("results") / "benchmark"
            if "results" in config.values.get("paths", {})
            else ROOT / "results/benchmark"
        )

    def shared_distance_shuffle(self):
        """Build labels from the full frozen test manifest, before model filtering."""
        pairs = read_table(self.config.output / "test_pairs.tsv")
        original = {row["pair_id"]: row["distance"] for row in pairs}
        keys = sorted(original)
        shuffled = [original[key] for key in keys]
        random.Random(self.config.values["benchmark"]["bootstrap_seed"]).shuffle(
            shuffled
        )
        mapping = dict(zip(keys, shuffled))
        path = self.results / "shuffled_distances.tsv"
        write_table(
            path,
            [
                dict(
                    pair_id=key,
                    original_distance=original[key],
                    shuffled_distance=mapping[key],
                )
                for key in keys
            ],
        )
        return mapping

    def recheck_distance_shuffle(self):
        """Regenerate only the shuffled-distance diagnostic from saved checkpoints.

        This fixes diagnostic-label consistency without refitting or altering
        the primary fixed-test scores, generation samples or selected models.
        """
        config = self.config
        trainer = Trainer(config)
        device = trainer.device()
        mapping = self.shared_distance_shuffle()
        manifest = self.results / "shuffled_distances.tsv"
        receipt = []
        for seed in config.values["train"]["seeds"]:
            for name in ["M1", "M2", "M3"]:
                directory = config.path_for("checkpoints") / f"{name}_seed{seed}"
                checkpoint = directory / "best.pt"
                trained = json.loads((directory / "result.json").read_text())
                if sha256(checkpoint) != trained["checkpoint_sha256"]:
                    raise ValueError("Checkpoint checksum mismatch")
                saved = torch.load(checkpoint, map_location=device, weights_only=True)
                model = ConditionalSequenceModel(
                    saved["config"]["model"], name != "M3"
                ).to(device)
                model.load_state_dict(saved["model"])
                dataset = PairDataset(config, "test", name)
                for row in dataset.rows:
                    row["distance"] = mapping[row["pair_id"]]
                metrics = MetricAggregator.aggregate(
                    trainer.score(
                        model, dataset, device, config.values["train"]["batch_size"]
                    )
                )
                path = self.results / f"{name}_seed{seed}_distance.json"
                records = [
                    r
                    for r in json.loads(path.read_text())
                    if r["distance_factor"] != "shuffled_unordered_pairs"
                ]
                records.append(
                    dict(
                        distance_factor="shuffled_unordered_pairs",
                        shuffle_manifest_sha256=sha256(manifest),
                        **metrics,
                    )
                )
                write_json(path, records)
                receipt.append(
                    dict(
                        model=name,
                        seed=seed,
                        status="passed",
                        diagnostic_sha256=sha256(path),
                    )
                )
                print(
                    f"Shared distance shuffle checked: {name}, seed {seed}", flush=True
                )
        write_json(self.results / "distance_check_receipt.json", receipt)
        return receipt

    def fit_baseline(self, max_pairs=256, pilot=False):
        trainer = Trainer(self.config)
        trainer.tracker.require_verified()
        trainer.require_audited_data()
        directory = self.config.path_for("checkpoints") / (
            "M0_pilot" if pilot else "M0"
        )
        if directory.exists():
            raise RuntimeError(f"Preserve existing baseline run: {directory}")
        data = PairDataset(self.config, "train", "M3")
        # Equal-family round robin, one pair per family/block, selected without
        # validation or test outcomes. Small families contribute all their blocks.
        buckets = defaultdict(lambda: defaultdict(list))
        for row in data.rows:
            block = (
                data.connected_groups[row["target_id"]]
                if self.config.values.get("schema_version") == 3
                else row["block"]
            )
            buckets[row["subfamily"]][block].append(row)
        rng = random.Random(self.config.values["split"]["seed"])
        selected = []
        available = {family: sorted(blocks) for family, blocks in buckets.items()}
        for blocks in available.values():
            rng.shuffle(blocks)
        while any(available.values()) and len(selected) < max_pairs:
            for family in sorted(available):
                if available[family] and len(selected) < max_pairs:
                    block = available[family].pop()
                    selected.append(rng.choice(buckets[family][block]))
        rows = [
            dict(
                r,
                source_sequence=data.copies[r["source_id"]]["sequence"],
                target_sequence=data.copies[r["target_id"]]["sequence"],
            )
            for r in selected
        ]
        start = time.monotonic()
        baseline = ConditionalTransducer().fit(rows)
        baseline.fit_receipt.update(
            runtime_seconds=time.monotonic() - start,
            selection="equal-family round robin; one random directed pair per family/connected target group"
            if self.config.values.get("schema_version") == 3
            else "equal-family round robin; one random directed pair per family/insertion block",
            pairs_by_family={
                family: sum(r["subfamily"] == family for r in selected)
                for family in buckets
            },
            train_manifest_sha256=sha256(self.config.output / "train_pairs.tsv"),
            source_code_sha256=sha256(ROOT / "model/baseline.py"),
        )
        directory.mkdir(parents=True)
        write_json(directory / "model.json", baseline.state())
        write_table(directory / "fit_pairs.tsv", selected)
        trainer.tracker.start(
            "M0-pilot" if pilot else "M0-training",
            dict(
                training_pairs=len(rows),
                model="JC69 geometric indel conditional transducer",
                pilot=pilot,
            ),
        )
        try:
            trainer.tracker.log(
                {
                    "fitted_pairs": len(rows),
                    "runtime_seconds": baseline.fit_receipt["runtime_seconds"],
                },
                0,
            )
            write_json(
                directory / "result.json",
                dict(
                    status="passed",
                    pilot=pilot,
                    run_url=trainer.tracker.run.url,
                    model_sha256=sha256(directory / "model.json"),
                    training_pairs_sha256=sha256(directory / "fit_pairs.tsv"),
                    fit_receipt=baseline.fit_receipt,
                ),
            )
        finally:
            trainer.tracker.finish()
        return baseline.state()

    def run(self):
        config = self.config
        settings = config.values["benchmark"]
        trainer = Trainer(config)
        device = trainer.device()
        all_scores = []
        baseline_path = config.path_for("checkpoints") / "M0/model.json"
        if not baseline_path.exists():
            raise RuntimeError("Fit M0 before the shared benchmark")
        baseline = ConditionalTransducer.from_state(
            json.loads(baseline_path.read_text())
        )
        if baseline.fit_receipt.get("train_manifest_sha256") != sha256(
            config.output / "train_pairs.tsv"
        ):
            raise ValueError("Baseline was fitted to a different training manifest")
        data = PairDataset(config, "test", "M3")
        baseline_rows = []
        for index, row in enumerate(data.rows):
            x = data.copies[row["source_id"]]["sequence"]
            y = data.copies[row["target_id"]]["sequence"]
            d = float(row["distance"])
            lp = baseline.log_probability(x, y, d, row["subfamily"])
            baseline_rows.append(
                dict(
                    **row,
                    nll_nats=-lp,
                    sequence_log_probability=lp,
                    eos_nll_nats=baseline.eos_nll(d, row["subfamily"]),
                    bits_per_base=-lp / (math.log(2) * len(y)),
                    teacher_forced_base_accuracy="",
                )
            )
            if (index + 1) % 250 == 0:
                print(f"M0 scored {index + 1}/{len(data)} test pairs", flush=True)
        for seed in config.values["train"]["seeds"]:
            all_scores.extend(dict(r, model="M0", seed=seed) for r in baseline_rows)
            generation = GenerationDiagnostics(config).run_baseline(
                baseline, data, config.values["benchmark"]["generation_seed"] + seed
            )
            write_json(
                self.results / f"M0_seed{seed}_generation.json",
                generation,
            )
            for name in ["M1", "M2", "M3"]:
                print(
                    f"Benchmark {name}, seed {seed}: scoring and sampling", flush=True
                )
                directory = config.path_for("checkpoints") / f"{name}_seed{seed}"
                receipt = json.loads((directory / "result.json").read_text())
                expected = {
                    fold: sha256(config.output / f"{fold}_pairs.tsv")
                    for fold in ["train", "validation", "test"]
                }
                if receipt.get("input_manifests") != expected:
                    raise ValueError("Training and benchmark pair manifests differ")
                checkpoint = directory / "best.pt"
                if sha256(checkpoint) != receipt["checkpoint_sha256"]:
                    raise ValueError("Checkpoint checksum mismatch")
                saved = torch.load(checkpoint, map_location=device, weights_only=True)
                model = ConditionalSequenceModel(
                    saved["config"]["model"], name != "M3"
                ).to(device)
                model.load_state_dict(saved["model"])
                dataset = PairDataset(config, "test", name)
                scores = trainer.score(
                    model, dataset, device, config.values["train"]["batch_size"]
                )
                write_table(
                    self.results / "per_model" / f"{name}_seed{seed}_scores.tsv",
                    scores,
                )
                all_scores.extend(dict(r, model=name, seed=seed) for r in scores)
                generation = GenerationDiagnostics(config).run(
                    model,
                    dataset,
                    device,
                    config.values["benchmark"]["generation_seed"] + seed,
                )
                write_json(
                    self.results / f"{name}_seed{seed}_generation.json",
                    generation,
                )
                # Fixed distance perturbations use the same x/y/masks and never retune.
                diagnostics = []
                for factor in config.values["benchmark"]["distance_perturbations"]:
                    original = [r["distance"] for r in dataset.rows]
                    for row in dataset.rows:
                        row["distance"] = float(row["distance"]) * factor
                    perturbed = trainer.score(
                        model, dataset, device, config.values["train"]["batch_size"]
                    )
                    diagnostics.append(
                        dict(
                            distance_factor=factor,
                            **MetricAggregator.aggregate(perturbed),
                        )
                    )
                    for row, d in zip(dataset.rows, original):
                        row["distance"] = d
                original = [r["distance"] for r in dataset.rows]
                shuffle_map = self.shared_distance_shuffle()
                for row in dataset.rows:
                    row["distance"] = shuffle_map[row["pair_id"]]
                diagnostics.append(
                    dict(
                        distance_factor="shuffled_unordered_pairs",
                        shuffle_manifest_sha256=sha256(
                            self.results / "shuffled_distances.tsv"
                        ),
                        **MetricAggregator.aggregate(
                            trainer.score(
                                model,
                                dataset,
                                device,
                                config.values["train"]["batch_size"],
                            )
                        ),
                    )
                )
                for row, d in zip(dataset.rows, original):
                    row["distance"] = d
                write_json(
                    self.results / f"{name}_seed{seed}_distance.json",
                    diagnostics,
                )
        destination = self.results
        write_table(destination / "per_pair_scores.tsv", all_scores)
        focal = config.values["focal_subfamily"]
        settings = config.values["benchmark"]
        primary = [r for r in all_scores if r["subfamily"] == focal]
        comparisons = {}
        for left, right in [("M1", "M2"), ("M3", "M2"), ("M0", "M2")]:
            comparisons[left + "_minus_" + right] = BlockComparison.compare(
                [r for r in primary if r["model"] == left],
                [r for r in primary if r["model"] == right],
                settings["bootstrap_replicates"],
                settings["bootstrap_seed"],
            )
            if config.values.get("schema_version") == 3:
                comparison = comparisons[left + "_minus_" + right]
                comparison["evaluation_bundles"] = comparison.pop("independent_blocks")
                comparison["method"] = (
                    "paired seed and prespecified disjoint-bundle bootstrap; all pair directions and connected groups stay within bundles"
                )
                comparison["limitation"] = (
                    "Bundles can remain phylogenetically related; intervals do not account for unknown orthology, tree uncertainty or all clade dependence"
                )
        summaries = {}
        strata = []
        for name in ["M0", "M1", "M2", "M3"]:
            for seed in config.values["train"]["seeds"]:
                selected = [
                    r for r in all_scores if r["model"] == name and r["seed"] == seed
                ]
                summaries[f"{name}_seed{seed}"] = MetricAggregator.aggregate(selected)
                groups = defaultdict(list)
                for row in selected:
                    d = float(row["distance"])
                    length = int(row["target_length"])
                    indels = int(row["indel_bases"])
                    labels = dict(
                        subfamily=row["subfamily"],
                        species=row["target_species"],
                        pair_type=row["pair_type"],
                        distance_bin="near_<0.02"
                        if d < 0.02
                        else ("intermediate_0.02_0.10" if d < 0.1 else "far_>=0.10"),
                        length_bin="<500"
                        if length < 500
                        else ("500_650" if length <= 650 else ">650"),
                        indel_burden="none"
                        if not indels
                        else ("1_10" if indels <= 10 else ">10"),
                        indel_confidence=row["indel_confidence"],
                        variable_length=str(int(row["target_length_change"]) != 0),
                        tandem_indel=str(int(row["tandem_indel_bases"]) > 0),
                        cpg_fraction="<0.01"
                        if float(row["source_cpg_fraction"]) < 0.01
                        else ">=0.01",
                    )
                    for key, value in labels.items():
                        groups[key, value].append(row)
                for (key, value), rows in sorted(groups.items()):
                    metric = MetricAggregator.aggregate(rows)
                    strata.append(
                        dict(
                            model=name,
                            seed=seed,
                            stratum=key,
                            value=value,
                            group_balanced_bits_per_base=metric[
                                "group_balanced_bits_per_base"
                            ],
                            token_weighted_bits_per_base=metric[
                                "token_weighted_bits_per_base"
                            ],
                            blocks=metric["blocks"],
                            directed_pairs=metric["directed_pairs"],
                        )
                    )
        write_table(destination / "stratified_metrics.tsv", strata)
        report = dict(
            primary_focal_subfamily=focal,
            comparisons=comparisons,
            summaries=summaries,
            score_sha256=sha256(destination / "per_pair_scores.tsv"),
            claim="New insertion loci within represented LTR10 subfamilies; not fitness, ancestry or regulatory grammar",
            uncertainty="M0 is deterministic and repeated only to match paired neural seed keys",
        )
        write_json(destination / "comparison.json", report)
        return report

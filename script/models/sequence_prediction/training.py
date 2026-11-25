"""Balanced teacher-forced training, strict token budgets and validation checkpoints."""

from __future__ import annotations
from collections import defaultdict, Counter, OrderedDict
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
import yaml
from model.conditional import (
    ConditionalSequenceModel,
    DNATokenizer,
    PAD,
    BOS,
    EOS,
    conditional_nll,
)
from common import ROOT, read_table, write_json, sha256
from grouping import load_copies
from tracking import WandbTracker


class PairDataset:
    """Keep complete observed source/target strings; never crop targets to a batch cap."""

    def __init__(self, config, fold, model):
        self.config, self.model = config, model
        self.copies = {r["copy_id"]: r for r in load_copies(config.output)}
        path = config.output / f"{fold}_pairs.tsv"
        if not path.exists():
            raise RuntimeError(f"Missing frozen pairs: {path}")
        self.rows = read_table(path)
        self.connected_groups = {
            r["copy_id"]: r["block"] for r in read_table(config.output / "splits.tsv")
        }
        if model == "M1":
            self.rows = [
                r
                for r in self.rows
                if r["subfamily"] == config.values["focal_subfamily"]
            ]
        if not self.rows:
            raise RuntimeError(f"No {fold} pairs for {model}")
        self.tokenizer = DNATokenizer()
        self.features = {}
        if model in ["M1", "M2"]:
            verification = config.path_for("borzoi_verification")
            if not verification.exists():
                raise RuntimeError(
                    "Verified real Borzoi extraction is required for M1/M2"
                )
            self.verification = json.loads(verification.read_text())
            if not self.verification.get("torch_conversion_verified"):
                raise RuntimeError("Unverified feature conversion")
            if self.verification["prefix_sha256"] != sha256(
                config.path_for("borzoi_prefix")
            ):
                raise RuntimeError("Borzoi prefix hash changed")
            self.features = json.loads(
                (config.path_for("features") / "manifest.json").read_text()
            )
        self.feature_arrays = OrderedDict()

    def __len__(self):
        return len(self.rows)

    def tokens(self, index):
        return int(self.rows[index]["target_length"]) + 1

    def batch(self, indices, device):
        rows = [self.rows[i] for i in indices]
        source_seqs = [self.copies[r["source_id"]]["sequence"] for r in rows]
        target_seqs = [self.copies[r["target_id"]]["sequence"] for r in rows]
        max_source, max_target = (
            max(map(len, source_seqs)),
            max(map(len, target_seqs)) + 1,
        )
        source = torch.full((len(rows), max_source), PAD, dtype=torch.long)
        decoder = torch.full((len(rows), max_target), PAD, dtype=torch.long)
        target = decoder.clone()
        features = (
            torch.zeros(
                len(rows), max_source, self.config.values["model"]["feature_channels"]
            )
            if self.features
            else None
        )
        for i, (row, x, y) in enumerate(zip(rows, source_seqs, target_seqs)):
            xs, ys = self.tokenizer.encode(x), self.tokenizer.encode(y)
            source[i, : len(xs)] = torch.tensor(xs)
            decoder[i, : len(ys) + 1] = torch.tensor([BOS] + ys)
            target[i, : len(ys) + 1] = torch.tensor(ys + [EOS])
            if features is not None:
                cid = row["source_id"]
                entry = self.features[cid]
                if entry["sequence_sha256"] != self.copies[cid]["sequence_sha256"]:
                    raise ValueError("Stale source feature cache")
                if entry["prefix_sha256"] != self.verification["prefix_sha256"]:
                    raise ValueError("Wrong prefix feature cache")
                if cid not in self.feature_arrays:
                    if sha256(Path(entry["file"])) != entry["sha256"]:
                        raise ValueError("Feature file hash mismatch")
                    with np.load(entry["file"], allow_pickle=False) as archive:
                        if entry.get("storage") == "compact_convolution_taps":
                            self.feature_arrays[cid] = np.concatenate(
                                [
                                    archive[name][archive[name + "_indices"]]
                                    for name in ["conv1d_3", "conv1d_5", "conv1d_6"]
                                ],
                                axis=1,
                            )
                        else:
                            self.feature_arrays[cid] = archive["features"].copy()
                    limit = self.config.values["train"].get(
                        "feature_cache_memory_entries", 256
                    )
                    while len(self.feature_arrays) > limit:
                        self.feature_arrays.popitem(last=False)
                self.feature_arrays.move_to_end(cid)
                features[i, : len(xs)] = torch.from_numpy(self.feature_arrays[cid])
        return (
            dict(
                source=source.to(device),
                decoder_input=decoder.to(device),
                distance=torch.tensor(
                    [float(r["distance"]) for r in rows], device=device
                ),
                features=features.to(device) if features is not None else None,
            ),
            target.to(device),
            rows,
        )


class BalancedBucketSampler:
    """Sample equal families, blocks, target species; bucket without truncating DNA."""

    def __init__(self, dataset, seed, bucket_size):
        self.dataset, self.rng, self.bucket_size = (
            dataset,
            random.Random(seed),
            bucket_size,
        )
        self.groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for i, r in enumerate(dataset.rows):
            block = (
                dataset.connected_groups[r["target_id"]]
                if hasattr(dataset, "connected_groups")
                else r["block"]
            )
            self.groups[r["subfamily"]][block][r["target_species"]].append(i)
        self.counts = Counter()
        self.queue = []

    def draw(self):
        if not self.queue:
            families = sorted(self.groups)
            self.rng.shuffle(families)
            for draw in range(self.bucket_size):
                family = families[draw % len(families)]
                blocks = self.groups[family]
                species = blocks[self.rng.choice(sorted(blocks))]
                self.queue.append(
                    self.rng.choice(species[self.rng.choice(sorted(species))])
                )
            self.queue.sort(
                key=lambda i: max(
                    len(
                        self.dataset.copies[self.dataset.rows[i]["source_id"]][
                            "sequence"
                        ]
                    ),
                    self.dataset.tokens(i),
                )
            )
        return self.queue.pop()


class MetricAggregator:
    """Equal unordered pairs within insertion blocks, then equal blocks/families."""

    @staticmethod
    def aggregate(rows):
        if not rows:
            raise ValueError("No scores to aggregate")
        families = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for r in rows:
            families[r["subfamily"]][r["block"]][r["pair_id"]].append(
                float(r["bits_per_base"])
            )
        family_means = {
            f: float(
                np.mean(
                    [
                        np.mean([np.mean(v) for v in pairs.values()])
                        for pairs in blocks.values()
                    ]
                )
            )
            for f, blocks in families.items()
        }
        return dict(
            group_balanced_bits_per_base=float(np.mean(list(family_means.values()))),
            per_subfamily=family_means,
            token_weighted_bits_per_base=sum(float(r["nll_nats"]) for r in rows)
            / (math.log(2) * sum(int(r["target_length"]) for r in rows)),
            blocks=len({r["block"] for r in rows}),
            directed_pairs=len(rows),
        )


class Trainer:
    """W&B online verification is a hard prerequisite, including for pilot runs."""

    def __init__(self, config):
        self.config = config
        self.settings = config.values["train"]
        self.tracker = WandbTracker(
            yaml.safe_load((ROOT / "config/wandb.yaml").read_text())["wandb"],
            ROOT / "results/tracking",
        )
        if config.values.get("schema_version") == 3:
            self.tracker.config["group"] = "ltr10-nine-species-v3"

    def device(self):
        choice = self.settings["device"]
        return (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if choice == "auto"
            else torch.device(choice)
        )

    def require_audited_data(self):
        """Prevent training on a missing audit or changed v3 data/manifests."""
        if self.config.values.get("schema_version") != 3:
            return
        path = self.config.output / "integrity_audit.json"
        if not path.exists():
            raise RuntimeError("Complete the dataset integrity audit before training")
        receipt = json.loads(path.read_text())
        if receipt.get("status") != "passed":
            raise RuntimeError("Dataset integrity audit did not pass")
        expected = {
            f"{fold}_pairs.tsv": digest
            for fold, digest in receipt["manifest_sha256"].items()
        }
        expected.update(receipt["data_sha256"])
        if any(
            sha256(self.config.output / name) != digest
            for name, digest in expected.items()
        ):
            raise RuntimeError("Dataset changed after the integrity audit")

    @staticmethod
    @torch.no_grad()
    def score(model, dataset, device, batch_size=4, indices=None):
        model.eval()
        scores = []
        indices = list(range(len(dataset))) if indices is None else indices
        for start in range(0, len(indices), batch_size):
            batch, target, rows = dataset.batch(
                indices[start : start + batch_size], device
            )
            logits = model(**batch)
            nll, eos, bases = conditional_nll(logits, target)
            correct = ((logits.argmax(-1) == target) & (target < EOS)).sum(1) / bases
            for i, row in enumerate(rows):
                scores.append(
                    dict(
                        **row,
                        nll_nats=float(nll[i]),
                        sequence_log_probability=-float(nll[i]),
                        eos_nll_nats=float(eos[i]),
                        bits_per_base=float(nll[i]) / (math.log(2) * int(bases[i])),
                        teacher_forced_base_accuracy=float(correct[i]),
                    )
                )
        return scores

    def settings_report(self, model_name, seed, pilot=False):
        model = ConditionalSequenceModel(
            self.config.values["model"], model_name in ["M1", "M2"]
        )
        counts = model.parameter_counts()
        if (
            model_name in ["M1", "M2"]
            and self.config.path_for("borzoi_prefix").exists()
        ):
            if self.config.values.get("schema_version") == 3:
                counts["frozen_cached_prefix"] = 28458400
            else:
                with np.load(
                    self.config.path_for("borzoi_prefix"), allow_pickle=False
                ) as prefix:
                    counts["frozen_cached_prefix"] = sum(
                        prefix[key].size for key in ["kernel", "bias"]
                    )
        else:
            counts["frozen_cached_prefix"] = 0
        return dict(
            model=model_name,
            seed=seed,
            pilot=pilot,
            architecture=self.config.values["model"],
            optimizer="AdamW",
            training=self.settings,
            counts=counts,
            device=str(self.device()),
            config_sha256=sha256(self.config.path),
            input_manifests={
                f: sha256(self.config.output / f"{f}_pairs.tsv")
                for f in ["train", "validation", "test"]
                if (self.config.output / f"{f}_pairs.tsv").exists()
            },
            source_code_sha256={
                str(path.relative_to(ROOT)): sha256(path)
                for folder in ["scripts", "model"]
                for path in sorted((ROOT / folder).glob("*.py"))
            },
            data_sha256={
                name: sha256(self.config.output / name)
                for name in ["copies.jsonl", "splits.tsv", "trees.tsv"]
                if (self.config.output / name).exists()
            },
            checkpoint_selection="focal LTR10C group-balanced validation NLL",
            evaluation_aggregation=(
                "equal subfamily, then prespecified disjoint evaluation bundle, then unordered pair"
                if self.config.values.get("schema_version") == 3
                else "equal subfamily, then insertion block, then unordered pair"
            ),
            status="settings only; no training performed",
        )

    def run(self, model_name, seed, pilot=False):
        self.tracker.require_verified()
        self.require_audited_data()
        if model_name not in ["M1", "M2", "M3"]:
            raise ValueError("Neural model must be M1, M2 or M3")
        if self.config.values.get("schema_version") == 3 and model_name in ["M1", "M2"]:
            cache = self.config.path_for("features")
            receipt = json.loads((cache / "receipt.json").read_text())
            if (
                not receipt["verified_real_checkpoint"]
                or not receipt["source_mapping_verified"]
                or receipt["manifest_sha256"] != sha256(cache / "manifest.json")
            ):
                raise RuntimeError(
                    "Complete and verify the convolution cache before training"
                )
        torch.set_num_threads(self.settings["cpu_threads"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        device = self.device()
        train = PairDataset(self.config, "train", model_name)
        validation = PairDataset(self.config, "validation", model_name)
        if pilot:
            by_family = defaultdict(list)
            for row in train.rows:
                by_family[row["subfamily"]].append(row)
            from common import seqhash

            for family in by_family:
                by_family[family].sort(
                    key=lambda r: seqhash(r["pair_id"] + "|" + r["source_id"])
                )
            selection = []
            while (
                any(by_family.values())
                and len(selection) < self.settings["pilot_max_pairs"]
            ):
                for family in sorted(by_family):
                    if (
                        by_family[family]
                        and len(selection) < self.settings["pilot_max_pairs"]
                    ):
                        selection.append(by_family[family].pop(0))
            train.rows = selection
        focal = self.config.values["focal_subfamily"]
        val_indices = [
            i for i, r in enumerate(validation.rows) if r["subfamily"] == focal
        ]
        if not val_indices:
            raise ValueError("No focal validation pairs")
        if pilot:
            val_indices = val_indices[: self.settings["pilot_max_pairs"]]
        model = ConditionalSequenceModel(
            self.config.values["model"], model_name in ["M1", "M2"]
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.settings["learning_rate"],
            weight_decay=self.settings["weight_decay"],
        )
        sampler = BalancedBucketSampler(
            train,
            seed,
            min(self.settings["bucket_size"], len(train))
            if pilot
            else self.settings["bucket_size"],
        )
        report = self.settings_report(model_name, seed, pilot)
        label = f"{model_name}_seed{seed}" + ("_pilot" if pilot else "")
        directory = self.config.path_for("checkpoints") / label
        if directory.exists():
            raise RuntimeError(
                f"Run exists: {directory}; preserve it and choose a new version"
            )
        directory.mkdir(parents=True)
        write_json(directory / "settings.json", report)
        self.tracker.start(label, report)
        tokens = steps = 0
        best = float("inf")
        start = time.monotonic()
        trace = []
        seen = set()
        seen_copies = set()
        family_tokens = Counter()
        source_split = {
            r["copy_id"]: r for r in read_table(self.config.output / "splits.tsv")
        }
        seen_groups = set()
        last_validation_step = 0
        next_validation_tokens = self.settings["validation_interval_tokens"]
        budget = self.settings["target_token_budget"]
        try:
            while tokens < budget and (
                not pilot or steps < self.settings["pilot_steps"]
            ):
                indices = []
                batch_tokens = 0
                for _ in range(self.settings["batch_size"]):
                    i = sampler.draw()
                    if tokens + batch_tokens + train.tokens(i) > budget:
                        break
                    indices.append(i)
                    batch_tokens += train.tokens(i)
                if not indices:
                    break
                batch, target, rows = train.batch(indices, device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                nll, _, bases = conditional_nll(model(**batch), target)
                # Sampling balances family/locus/species; each row contributes a
                # length-normalized conditional NLL, including its verified EOS.
                loss = (nll / bases).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.settings["clip_norm"]
                )
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite gradient norm")
                optimizer.step()
                steps += 1
                tokens += batch_tokens
                seen.update(r["block"] for r in rows)
                seen_copies.update(r["target_id"] for r in rows)
                seen_groups.update(source_split[r["target_id"]]["block"] for r in rows)
                for row in rows:
                    family_tokens[row["subfamily"]] += int(row["target_length"]) + 1
                sampler.counts.update(indices)
                item = dict(
                    step=steps,
                    processed_target_tokens=tokens,
                    train_nll_nats_per_base=float(loss.detach()),
                    gradient_norm=float(norm),
                    elapsed_seconds=time.monotonic() - start,
                )
                validate = (not pilot and tokens >= next_validation_tokens) or (
                    pilot and steps == self.settings["pilot_steps"]
                )
                if validate:
                    metrics = MetricAggregator.aggregate(
                        self.score(
                            model,
                            validation,
                            device,
                            self.settings["batch_size"],
                            val_indices,
                        )
                    )
                    value = metrics["group_balanced_bits_per_base"]
                    item["validation_bits_per_base"] = value
                    last_validation_step = steps
                    next_validation_tokens += self.settings[
                        "validation_interval_tokens"
                    ]
                    if value < best:
                        best = value
                        torch.save(
                            dict(
                                model=model.state_dict(),
                                optimizer=optimizer.state_dict(),
                                steps=steps,
                                tokens=tokens,
                                seed=seed,
                                model_name=model_name,
                                config=self.config.values,
                                metrics=metrics,
                            ),
                            directory / "best.pt",
                        )
                trace.append(item)
                self.tracker.log(item, steps)
                with (directory / "trace.jsonl").open("a") as handle:
                    handle.write(json.dumps(item) + "\n")
            if last_validation_step != steps or not (directory / "best.pt").exists():
                metrics = MetricAggregator.aggregate(
                    self.score(
                        model,
                        validation,
                        device,
                        self.settings["batch_size"],
                        val_indices,
                    )
                )
                value = metrics["group_balanced_bits_per_base"]
                if value < best:
                    best = value
                    torch.save(
                        dict(
                            model=model.state_dict(),
                            optimizer=optimizer.state_dict(),
                            steps=steps,
                            tokens=tokens,
                            seed=seed,
                            model_name=model_name,
                            config=self.config.values,
                            metrics=metrics,
                        ),
                        directory / "best.pt",
                    )
                item = dict(
                    step=steps,
                    processed_target_tokens=tokens,
                    validation_bits_per_base=value,
                    final_validation=True,
                    elapsed_seconds=time.monotonic() - start,
                )
                self.tracker.log(item, steps + 1)
                with (directory / "trace.jsonl").open("a") as handle:
                    handle.write(json.dumps(item) + "\n")
            result = dict(
                status="passed",
                model=model_name,
                seed=seed,
                pilot=pilot,
                steps=steps,
                processed_target_tokens=tokens,
                unique_training_blocks=len(seen),
                unique_connected_groups_seen=len(seen_groups),
                unique_target_copies_seen=len(seen_copies),
                processed_target_tokens_by_subfamily=dict(family_tokens),
                unique_sampled_pairs=len(sampler.counts),
                repeated_pair_draws=sum(sampler.counts.values()) - len(sampler.counts),
                runtime_seconds=time.monotonic() - start,
                best_validation_bits_per_base=best,
                checkpoint_sha256=sha256(directory / "best.pt"),
                parameter_counts=report["counts"],
                run_url=self.tracker.run.url,
                config_sha256=report["config_sha256"],
                input_manifests=report["input_manifests"],
                settings_sha256=sha256(directory / "settings.json"),
            )
            write_json(directory / "result.json", result)
            write_json(
                directory / "sampling_counts.json",
                {str(i): n for i, n in sampler.counts.items()},
            )
            return result
        finally:
            self.tracker.finish()

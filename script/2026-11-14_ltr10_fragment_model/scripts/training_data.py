"""Verified observed-region batches and species/group-balanced sampling."""

from __future__ import annotations

import json
from collections import Counter, OrderedDict

import numpy as np
import torch
from batch_staging import HostBatchBuilder
from common import EXPERIMENT, REPO, import_file, read_tsv, sha256
from device_staging import DeviceBatchBuilder, DeviceFeatureCache
from feature_store import CompactFeatureStore
from regions import SpeciesGroupWeighting

observed = import_file("ltr_fragment_train_model", EXPERIMENT / "model/observed.py")


class FragmentDataset:
    """Use full source LTRs and contiguous observed target regions, never EOS."""

    def __init__(self, config, fold, use_features=False, store=None):
        self.config, self.fold = config, fold
        self.copies = {r["copy_id"]: r for r in config.copies()}
        path = config.output / f"{fold}_pairs.tsv"
        receipt = json.loads((config.output / "pair_audit.json").read_text())
        if receipt["artifact_sha256"][str(path.relative_to(REPO))] != sha256(path):
            raise ValueError("Frozen pair manifest changed")
        self.rows = read_tsv(path)
        self.examples = []
        for row in self.rows:
            for key in [
                "source_start",
                "source_end",
                "target_start",
                "target_end",
                "target_length",
                "target_known_bases",
            ]:
                row[key] = int(row[key])
            row["distance"] = float(row["distance"])
            row["evaluation_weight"] = float(row["evaluation_weight"])
            source = self.copies[row["source_id"]]["sequence"]
            target = self.copies[row["target_id"]]["sequence"][
                row["target_start"] : row["target_end"]
            ]
            if (
                len(target) != row["target_length"]
                or len(target) - target.count("N") != row["target_known_bases"]
            ):
                raise ValueError(
                    "Observed target coordinates do not match the manifest"
                )
            self.examples.append(
                observed.ObservedExample(
                    source,
                    target,
                    row["source_start"],
                    row["source_end"],
                    row["distance"],
                )
            )
        self.weights = np.asarray(SpeciesGroupWeighting.weights(self.rows))
        if not np.allclose(
            self.weights,
            [r["evaluation_weight"] for r in self.rows],
            rtol=1e-12,
            atol=1e-15,
        ):
            raise ValueError(
                "Saved weights differ from the declared species/group objective"
            )
        self.use_features = use_features
        self.store = (store or CompactFeatureStore(config)) if use_features else None
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.rows)

    def feature(self, cid):
        if cid not in self.cache:
            # The first read checks the payload hash and source-coordinate map.
            self.cache[cid] = self.store.get(self.copies[cid])
            while (
                len(self.cache)
                > self.config.values["train"]["feature_cache_memory_entries"]
            ):
                self.cache.popitem(last=False)
        self.cache.move_to_end(cid)
        return self.cache[cid]

    def batch(self, indices, device):
        examples = [self.examples[i] for i in indices]
        device = torch.device(device)
        if self.use_features and device.type == "cuda":
            key = str(device)
            if key not in self.store.device_caches:
                self.store.device_caches[key] = DeviceFeatureCache(self.store, device)
            return DeviceBatchBuilder.build(
                examples,
                [self.copies[self.rows[i]["source_id"]] for i in indices],
                self.store,
                device,
                self.store.device_caches[key],
            )
        features = (
            [self.feature(self.rows[i]["source_id"]) for i in indices]
            if self.use_features
            else None
        )
        inputs, targets = HostBatchBuilder.build(examples, features)
        return {k: v.to(device) for k, v in inputs.items()}, targets.to(device)

    def evaluation_indices(self, limit=None, seed=17):
        if limit is None or limit >= len(self):
            indices = np.arange(len(self))
        else:
            indices = np.random.default_rng(seed).choice(
                len(self), size=limit, replace=False, p=self.weights
            )
        # Length sorting reduces padding, with no change to the scored population.
        return sorted(
            indices.tolist(),
            key=lambda i: (len(self.examples[i].source), len(self.examples[i].target)),
        )


class BalancedSampler:
    """Sample the exact declared weights; bucket a small pool without cropping."""

    def __init__(self, dataset, seed):
        self.dataset, self.rng = dataset, np.random.default_rng(seed)
        self.cumulative = np.cumsum(dataset.weights)
        self.cumulative[-1] = 1.0
        self.queue, self.counts = [], Counter()

    def draw(self, batch_size):
        if len(self.queue) < batch_size:
            indices = np.searchsorted(
                self.cumulative,
                self.rng.random(
                    self.dataset.config.values["train"]["length_bucket_size"]
                ),
            ).tolist()
            indices.sort(
                key=lambda i: max(
                    len(self.dataset.examples[i].source),
                    len(self.dataset.examples[i].target),
                )
            )
            chunks = [
                indices[i : i + batch_size] for i in range(0, len(indices), batch_size)
            ]
            self.rng.shuffle(chunks)
            self.queue.extend(i for chunk in chunks for i in chunk)
        result, self.queue = self.queue[:batch_size], self.queue[batch_size:]
        self.counts.update(result)
        return result


class Evaluator:
    """Score identical frozen examples and retain per-pair likelihoods."""

    @staticmethod
    @torch.no_grad()
    def score(
        model, dataset, device, deadline=None, limit=None, distance_override=None
    ):
        model.eval()
        indices = dataset.evaluation_indices(limit)
        rows = []
        size = dataset.config.values["train"]["batch_size"]
        for offset in range(0, len(indices), size):
            if deadline is not None:
                deadline.check()
            chosen = indices[offset : offset + size]
            inputs, targets = dataset.batch(chosen, device)
            if distance_override is not None:
                inputs["distance"] = distance_override(inputs["distance"], chosen)
            logits = model(**inputs)
            score = observed.ObservedRegionLoss.per_example(
                logits, targets, require_known_targets=dataset.fold != "train"
            )
            nll = score["nll_nats"].cpu().tolist()
            counts = score["known_bases"].cpu().tolist()
            correct = (
                ((logits.argmax(-1) == targets) & (targets < 4)).sum(1).cpu().tolist()
            )
            for index, value, length, accuracy in zip(chosen, nll, counts, correct):
                rows.append(
                    dict(
                        dataset.rows[index],
                        nll_nats=value,
                        bits_per_base=value / (length * np.log(2)),
                        scored_known_bases=length,
                        correct_bases=accuracy,
                    )
                )
        # Sorting restores manifest order so model-to-model pairing is explicit.
        order = {(r["pair_id"], r["direction"]): i for i, r in enumerate(dataset.rows)}
        rows.sort(key=lambda r: order[(r["pair_id"], r["direction"])])
        return rows, Evaluator.aggregate(rows)

    @staticmethod
    def aggregate(rows):
        return {
            "balanced_bits_per_base": SpeciesGroupWeighting.mean(rows),
            "token_weighted_bits_per_base": sum(r["nll_nats"] for r in rows)
            / (np.log(2) * sum(r["scored_known_bases"] for r in rows)),
            "known_base_accuracy": sum(r.get("correct_bases", 0) for r in rows)
            / sum(r["scored_known_bases"] for r in rows),
            "directed_pairs": len(rows),
            "target_copies": len({r["target_id"] for r in rows}),
            "target_groups": len({r["target_group"] for r in rows}),
            "target_species": len({r["target_species"] for r in rows}),
        }

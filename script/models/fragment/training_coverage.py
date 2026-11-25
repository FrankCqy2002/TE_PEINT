"""Recover applied training examples by replaying the frozen seeded sampler.

The run's original coverage counters include drawn candidates. A candidate can
be skipped at the token ceiling, so report applied examples separately without
editing training logs or loading a model onto the GPU.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from common import REPO, sha256
from training_data import BalancedSampler, FragmentDataset


class AppliedTrainingCoverage:
    """Reproduce actual batch selection and check it against saved token totals."""

    def __init__(self, config):
        self.config = config
        self.dataset = FragmentDataset(config, "train", False)
        self.cache = {}

    def read(self, run):
        if run["status"] != "passed" or run["settings"]["pilot"]:
            raise ValueError("A completed full run is required")
        if run["settings"]["config_sha256"] != sha256(self.config.path):
            raise ValueError("Replay configuration differs from training")
        for path, digest in run["settings"]["training_source_sha256"].items():
            if sha256(REPO / path) != digest:
                raise ValueError(
                    "Replay requires the unchanged training implementation"
                )
        trace = [
            json.loads(line)
            for line in (Path(run["directory"]) / "trace.jsonl")
            .read_text()
            .splitlines()
        ]
        checkpoints = {
            row["step"]: row["target_tokens"] for row in trace if row["kind"] == "train"
        }
        key = (run["settings"]["seed"], run["steps"], run["stop_reason"])
        if key not in self.cache:
            sampler = BalancedSampler(self.dataset, key[0])
            applied = Counter()
            tokens, known = 0, 0
            totals = {}
            limit = self.config.values["train"]["target_token_budget"]
            size = self.config.values["train"]["batch_size"]
            for step in range(1, run["steps"] + 1):
                remaining = limit - tokens
                selected, cost = [], 0
                for index in sampler.draw(size):
                    row = self.dataset.rows[index]
                    if cost + row["target_length"] <= remaining:
                        selected.append(index)
                        cost += row["target_length"]
                if not selected:
                    raise ValueError(
                        "Replay ran out of eligible examples before the saved step"
                    )
                tokens += cost
                known += sum(
                    self.dataset.rows[i]["target_known_bases"] for i in selected
                )
                applied.update(selected)
                totals[step] = tokens
            remaining = limit - tokens
            if (
                run["stop_reason"] == "target_token_budget"
                and remaining
                >= self.config.values["processing"]["selected_min_shared_bases"]
            ):
                # The trainer draws one terminal batch if none of its examples
                # fits. Those candidates are counted but receive no update.
                terminal = sampler.draw(size)
                if any(
                    self.dataset.rows[i]["target_length"] <= remaining for i in terminal
                ):
                    raise ValueError(
                        "Replay could continue beyond the reported token stop"
                    )
            rows = [self.dataset.rows[i] for i in applied]
            candidates = [self.dataset.rows[i] for i in sampler.counts]
            self.cache[key] = {
                "applied_unique_directed_pairs": len(applied),
                "applied_unique_target_copies": len({r["target_id"] for r in rows}),
                "applied_unique_target_groups": len({r["target_group"] for r in rows}),
                "applied_pair_presentations": sum(applied.values()),
                "maximum_presentations_of_one_pair": max(applied.values()),
                "candidate_unique_directed_pairs": len(candidates),
                "candidate_unique_target_copies": len(
                    {r["target_id"] for r in candidates}
                ),
                "candidate_unique_target_groups": len(
                    {r["target_group"] for r in candidates}
                ),
                "processed_target_tokens": tokens,
                "known_target_tokens": known,
                "totals": totals,
            }
        replay = self.cache[key]
        if (
            replay["processed_target_tokens"] != run["processed_target_tokens"]
            or replay["known_target_tokens"] != run["known_target_tokens"]
            or any(
                replay["totals"][step] != tokens for step, tokens in checkpoints.items()
            )
            or replay["candidate_unique_directed_pairs"] != run["unique_training_pairs"]
            or replay["candidate_unique_target_copies"]
            != run["unique_training_target_copies"]
            or replay["candidate_unique_target_groups"]
            != run["unique_training_target_groups"]
        ):
            raise ValueError(
                "Seeded replay does not reproduce the saved training metadata"
            )
        return {
            **{k: v for k, v in replay.items() if k != "totals"},
            "method": "deterministic replay of the unchanged sampler and token-ceiling selection",
            "original_candidate_counters_unchanged": True,
            "optimizer_updates_during_replay": 0,
            "trace_training_points_verified": len(checkpoints),
            "run_result_sha256": sha256(Path(run["directory"]) / "result.json"),
            "train_manifest_sha256": sha256(self.config.output / "train_pairs.tsv"),
        }

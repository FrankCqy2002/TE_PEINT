"""Score single substitutions in observed targets; do not generate sequences."""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from common import EXPERIMENT, Deadline, import_file, read_tsv, save_json, sha256, write_tsv
from training import load_model

network = import_file("ltr17_network", EXPERIMENT / "model/network.py")


class SingleMutationScorer:
    """Change one target base, hold its partner/distance/length fixed.

    Each score is a FULL sequence likelihood difference, including changed
    downstream prefix probabilities. It is not just the local softmax ratio.
    Source memories may be reused because x is unchanged. They must be rebuilt
    for any source mutation in a future, separately authorized analysis.
    """
    def __init__(self, model, batch_size=16):
        self.model = model.eval()
        self.batch_size = batch_size
        self.deadline = Deadline()

    @torch.no_grad()
    def score_targets(self, targets, memories, valid, distance):
        n = len(targets)
        # Differences between nearly equal sequence scores need float32, even
        # though the training/prediction benchmark uses BF16 mixed precision.
        logits = self.model.decode(targets, [m.expand(n, -1, -1) for m in memories], valid.expand(n, -1), distance.expand(n))
        sums, _, _ = network.PredictionLoss.target_rows(logits, targets)
        return sums

    @torch.no_grad()
    def scan(self, batch):
        if batch["source"].shape[0] != 1 or (batch["target"] == 4).any():
            raise ValueError("Single-target mutation scans require one unpadded target")
        memories, valid, _ = self.model.encode(batch)
        target = batch["target"]
        reference_nll = float(self.score_targets(target, memories, valid, batch["distance"])[0])
        reference = target[0].tolist()
        mutations = [(i, a) for i, base in enumerate(reference) for a in range(4) if a != base]
        scores = np.zeros((len(reference), 4), dtype=float)
        batched_values = {}
        for start in range(0, len(mutations), self.batch_size):
            self.deadline.check()
            chunk = mutations[start:start + self.batch_size]
            candidates = target.expand(len(chunk), -1).clone()
            for row, (position, alt) in enumerate(chunk):
                candidates[row, position] = alt
            nll = self.score_targets(candidates, memories, valid, batch["distance"]).tolist()
            for (position, alt), value in zip(chunk, nll):
                scores[position, alt] = (value - reference_nll) / math.log(2)
                batched_values[position, alt] = value
        # A direct, batch-size-one calculation verifies the accelerated scorer.
        # This is software verification, not a biological stability study.
        position, alt = mutations[len(mutations) // 2]
        single = target.clone()
        single[0, position] = alt
        direct = float(self.score_targets(single, memories, valid, batch["distance"])[0])
        error = abs(direct - batched_values[position, alt])
        # Reject numerical differences large enough to obscure small effects.
        if error > 0.001:
            raise FloatingPointError(f"Batched mutation score differs by {error:.3g} nats")
        return scores, reference_nll, error


class MutationWorkflow:
    def __init__(self, config, dataset):
        self.config, self.dataset = config, dataset

    def run(self):
        if not self.config.values["scope"]["single_mutation_sensitivity"]:
            raise RuntimeError("Mutation scoring is disabled")
        receipt = json.loads((self.config.results / "preparation.json").read_text())
        panel_path = self.config.results / "mutation_panel.tsv"
        if sha256(panel_path) != receipt["mutation_panel_sha256"]:
            raise ValueError("Mutation panel changed after it was frozen")
        name = self.config.values["mutations"]["checkpoint"]
        checkpoint = self.config.path_for("checkpoints") / f"{name}.pt"
        model, saved = load_model(self.config, checkpoint)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        scorer = SingleMutationScorer(model, self.config.values["mutations"]["batch_size"])
        rows, panels = [], []
        output = self.config.results / "mutations"
        output.mkdir(parents=True, exist_ok=True)
        for entry in read_tsv(panel_path):
            idx = int(entry["test_row_index"])
            batch = self.dataset.batch("test", [idx], "cuda")
            scores, reference, check = scorer.scan(batch)
            metadata = self.dataset.rows["test"][idx]
            target = self.dataset.examples["test"][idx].target
            for position, base in enumerate(target):
                for alt in "ACGT":
                    if alt != base:
                        rows.append({"test_row_index": idx, "pair_id": metadata["pair_id"], "source_id": metadata["source_id"],
                                     "target_id": metadata["target_id"], "target_species": metadata["target_species"],
                                     "distance": metadata["distance"], "observed_region_position_0based": position,
                                     "target_copy_position_0based": metadata["target_start"] + position,
                                     "reference": base, "alternative": alt,
                                     "delta_negative_log_probability_bits": float(scores[position, "ACGT".index(alt)])})
            panels.append({"test_row_index": idx, "target_id": metadata["target_id"], "length": len(target),
                           "reference_nll_nats": reference, "batch_vs_single_error_nats": check})
            np.savez_compressed(output / f"target_{idx}.npz", delta_nll_bits=scores, reference=np.array(list(target)))
            self.plot(scores, target, metadata, output / f"target_{idx}.png")
            print(json.dumps(panels[-1]), flush=True)
        write_tsv(output / "single_substitutions.tsv", rows)
        result = {"status": "complete", "targets": panels, "substitutions_scored": len(rows),
                  "checkpoint_sha256": sha256(checkpoint), "panel_sha256": sha256(panel_path),
                  "interpretation": "source-conditioned mutation sensitivity; positive means lower predicted probability",
                  "calibrated_constraint": False, "neutral_background_available": False,
                  "precision": "float32_without_TF32_for_likelihood_differences",
                  "interactions_executed": False, "biological_reliability_executed": False}
        save_json(output / "receipt.json", result)
        return result

    @staticmethod
    def plot(scores, sequence, metadata, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        limit = max(float(np.max(np.abs(scores))), 1e-3)
        fig, ax = plt.subplots(figsize=(14, 3.4), layout="constrained")
        view = ax.imshow(scores.T, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
        ax.set_yticks(range(4), list("ACGT"))
        ax.set_xlabel("Position in the observed target region (0-based)")
        ax.set_ylabel("Alternative base")
        ax.set_title(f'{metadata["target_id"]} | fixed partner, d={metadata["distance"]:.5g}')
        fig.colorbar(view, ax=ax, label="Increase in full-sequence NLL (bits)")
        fig.savefig(path, dpi=160)
        plt.close(fig)

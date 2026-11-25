"""Verify the fixed distance calibration using training rows only."""
from __future__ import annotations

import math
import statistics

import bootstrap
from common import read_tsv, sha256


class DistanceCalibration:
    """Make the median ordinary-shuffled training example have model distance 1.

    Every directed training row contributes once, matching the loader. Include
    zero distances in the statistic; reject a zero median rather than inventing
    a fallback. Never fit a scale to validation/test or to prediction results.
    """

    def __init__(self, config):
        self.config = config
        self.path = config.path_for("split") / "train_pairs.tsv"

    def fit(self):
        before = sha256(self.path)
        rows = read_tsv(self.path)
        if not rows or any(row["fold"] != "train" for row in rows):
            raise ValueError("Calibration requires a nonempty training-only manifest")
        distances = [float(row["distance"]) for row in rows]
        if any(not math.isfinite(d) or d < 0 for d in distances):
            raise ValueError("Tree distances must be finite and nonnegative")
        median = statistics.median(distances)
        if median <= 0:
            raise ValueError("Training median must be positive for median scaling")
        if sha256(self.path) != before:
            raise RuntimeError("Training manifest changed during calibration")
        return {
            "method": "divide_by_training_median",
            "reference_median": median,
            "multiplier": 1.0 / median,
            "training_rows": len(rows),
            "training_pairs_sha256": before,
            "applied_in": "model_distance_embedding_only",
        }

    def verify(self):
        """Fail before training if YAML and the actual training data disagree."""
        expected = self.fit()
        actual = self.config.values["model"].get("distance_scaling")
        if actual != expected:
            raise ValueError(f"Distance calibration does not match training data: {expected}")
        if self.config.values["model"]["distance_units"] != "substitutions_per_base":
            raise ValueError("Input distances must retain their raw tree units")
        return expected

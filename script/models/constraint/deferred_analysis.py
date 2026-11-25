"""Prepared interfaces for later work. Nothing here runs in the current campaign.

The explicit scope checks protect the user's instruction not to start interaction,
organization, reliability or biological-relevance analyses. Existing prediction
scores cannot silently be relabeled as calibrated evolutionary constraint.
"""
from __future__ import annotations

import math
import numpy as np


class ScopeGate:
    def __init__(self, config):
        self.scope = config.values["scope"]

    def require(self, stage):
        if not self.scope.get(stage, False):
            raise PermissionError(f"Stage deferred by the user: {stage}")


class InteractionAnalysis:
    """Full-likelihood double-mutant effects, conditioned on the same source.

    A future caller supplies a scorer returning log p(sequence | fixed x,d,L).
    Candidate positions must be declared separately; this interface does not
    enumerate all O(L^2) double mutants or select motifs automatically.
    """
    def __init__(self, config, log_probability):
        self.gate, self.log_probability = ScopeGate(config), log_probability

    def double_mutant(self, reference, first, second):
        self.gate.require("interactions_and_sequence_organization")
        i, a = first
        j, b = second
        if i == j or a not in "ACGT" or b not in "ACGT":
            raise ValueError("Two distinct positions and canonical alternatives required")
        if not (0 <= i < len(reference) and 0 <= j < len(reference)) or reference[i] == a or reference[j] == b:
            raise ValueError("Invalid or unchanged mutation")
        def changed(edits):
            sequence = list(reference)
            for position, base in edits:
                sequence[position] = base
            return "".join(sequence)
        q0 = self.log_probability(reference)
        q1 = self.log_probability(changed([first]))
        q2 = self.log_probability(changed([second]))
        q12 = self.log_probability(changed([first, second]))
        return {"interaction_log_probability_bits": (q12 - q1 - q2 + q0) / math.log(2),
                "spacing_bases": abs(i - j)}

    def compare_organizations(self, reference, declared_controls):
        """Score user-specified same-length rearrangements; preserve audit inputs."""
        self.gate.require("interactions_and_sequence_organization")
        if not declared_controls:
            raise ValueError("Explicit organization controls required")
        base = self.log_probability(reference)
        output = []
        for name, sequence in declared_controls.items():
            if len(sequence) != len(reference) or set(sequence) - set("ACGT"):
                raise ValueError("Controls must retain observed length and known DNA")
            output.append({"control": name, "delta_log_probability_bits": (self.log_probability(sequence) - base) / math.log(2)})
        return output


class ReliabilityAndBiology:
    """Later seed agreement and external quantitative measurements, keyed by IDs."""
    def __init__(self, config):
        self.gate = ScopeGate(config)

    def compare_scores(self, first, second):
        self.gate.require("reliability_and_biological_relevance")
        from scipy.stats import spearmanr
        ids = sorted(set(first) & set(second))
        if len(ids) < 3:
            raise ValueError("At least three shared, explicitly matched observations required")
        x, y = np.array([first[i] for i in ids]), np.array([second[i] for i in ids])
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.ptp(x) == 0 or np.ptp(y) == 0:
            raise ValueError("Correlation requires finite, variable observations")
        return {"matched_ids": ids, "n": len(ids), "spearman_rho": float(spearmanr(x, y).statistic),
                "note": "Descriptive agreement only; dependent observations require a separate uncertainty design"}


class IndependentBackgroundCorrection:
    """Refuse to treat a training-fitted LTR comparator as a neutral reference."""
    def __init__(self, config, provenance):
        ScopeGate(config).require("calibrated_constraint")
        required = ["independent_data_sha256", "calibration_method", "applicable_population", "context_model"]
        if not all(provenance.get(k) for k in required) or not provenance.get("independently_calibrated"):
            raise ValueError("Independent mutation-process calibration and provenance required")
        self.provenance = provenance

    def excess_penalty(self, model_delta_nll_bits, background_delta_nll_bits):
        return np.asarray(model_delta_nll_bits) - np.asarray(background_delta_nll_bits)

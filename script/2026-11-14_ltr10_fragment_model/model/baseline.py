"""Normalized substitution/indel likelihood conditional on observed target length.

A source-position transducer inserts a geometric number of IID bases before
each source position and after the final position, then deletes or substitutes
each source base. The forward sum integrates alignments. Dividing by the exact
length probability gives p(y | observed source window, distance, target length).
Unobserved source flanks are outside that window, never scored as deletions.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln, logsumexp


class ImpossibleObservationLength(ValueError):
    """Conditioning is undefined when the supplied length has zero probability."""


class ObservedLengthTransducer:
    """A pooled JC69 plus geometric-indel comparator, with no subfamily input.

    Rates and insertion frequencies are model parameters, not fitted values in
    this implementation check. Any future fitting must use training folds only.
    N is integrated as uniform source uncertainty or missing target identity;
    neither interpretation invents a particular DNA base.
    """

    def __init__(self, insertion_rate=0.1, deletion_rate=0.1, pi=None):
        if any(
            not math.isfinite(rate) or rate < 0
            for rate in [insertion_rate, deletion_rate]
        ):
            raise ValueError("Indel rates must be finite and nonnegative")
        self.insertion_rate, self.deletion_rate = insertion_rate, deletion_rate
        self.pi = np.asarray([0.25] * 4 if pi is None else pi, dtype=float)
        if (
            self.pi.shape != (4,)
            or not np.isfinite(self.pi).all()
            or (self.pi <= 0).any()
            or not np.isclose(self.pi.sum(), 1, atol=1e-12, rtol=1e-12)
        ):
            raise ValueError("Insertion probabilities must be positive and normalized")

    def _log_rates(self, distance):
        if not math.isfinite(distance) or distance < 0:
            raise ValueError("Genetic distance must be finite and nonnegative")
        insertion = self.insertion_rate * distance
        deletion = self.deletion_rate * distance
        if not math.isfinite(insertion + deletion):
            raise ValueError("Rate-distance product overflow")
        # Keep stop/survival in log space; no epsilon floor changes zero distance.
        logr = math.log(-math.expm1(-insertion)) if insertion else -math.inf
        logdelete = math.log(-math.expm1(-deletion)) if deletion else -math.inf
        return logr, -insertion, logdelete, -deletion

    @staticmethod
    def _power(log_probability, count):
        """Use the exact 0*log(0)=0 limit without NaNs or warnings."""
        count = np.asarray(count)
        result = np.zeros(count.shape, dtype=float)
        np.multiply(count, log_probability, out=result, where=count != 0)
        return result

    def log_length_probability(self, source_length, target_length, distance):
        """Convolve surviving-source Binomial with inserted-base Negative Binomial.

        There are n+1 independent insertion slots. If s source bases survive,
        k=m-s inserted bases complete an observed target of length m.
        """
        if any(
            not isinstance(v, (int, np.integer)) or v < 0
            for v in [source_length, target_length]
        ):
            raise ValueError("Sequence lengths must be nonnegative integers")
        logr, logstop, logdelete, logsurvive = self._log_rates(distance)
        n, m = source_length, target_length
        s = np.arange(min(n, m) + 1)
        k = m - s
        survivors = gammaln(n + 1) - gammaln(s + 1) - gammaln(n - s + 1)
        survivors += self._power(logsurvive, s) + self._power(logdelete, n - s)
        inserted = gammaln(n + k + 1) - gammaln(n + 1) - gammaln(k + 1)
        inserted += (n + 1) * logstop + self._power(logr, k)
        return float(logsumexp(survivors + inserted))

    def joint_log_probability(self, source, target, distance):
        """Forward sum over every alignment, before conditioning on length."""
        if set(source + target) - set("ACGTN"):
            raise ValueError("Expected native A/C/G/T/N strings, not aligned gaps")
        logr, logstop, logdelete, logsurvive = self._log_rates(distance)
        ids = np.array([-1 if b == "N" else "ACGT".index(b) for b in target], dtype=int)
        unknown = ids < 0
        insertion_emission = np.where(unknown, 1.0, self.pi[ids])
        alpha = np.full(len(target) + 1, -np.inf)
        alpha[0] = 0
        if math.isfinite(logr):
            prefix = np.r_[0.0, np.cumsum(logr + np.log(insertion_emission))]

            def insert(vector):
                return prefix + np.logaddexp.accumulate(vector - prefix)
        else:

            def insert(vector):
                return vector

        same = 0.25 + 0.75 * math.exp(-4 * distance / 3)
        different = -0.25 * math.expm1(-4 * distance / 3)
        for base in source:
            beta = insert(alpha)
            following = beta + logstop + logdelete
            emission = (
                np.full(len(target), 0.25)
                if base == "N"
                else np.where(ids == "ACGT".index(base), same, different)
            )
            emission = np.where(unknown, 1.0, emission)
            logemission = np.full(len(target), -np.inf)
            np.log(emission, out=logemission, where=emission > 0)
            following[1:] = np.logaddexp(
                following[1:], beta[:-1] + logstop + logsurvive + logemission
            )
            alpha = following
        return float(insert(alpha)[-1] + logstop)

    def log_probability(self, source, target, distance):
        """Conditional likelihood; target length is information, not an outcome."""
        denominator = self.log_length_probability(len(source), len(target), distance)
        if denominator == -math.inf:
            raise ImpossibleObservationLength(
                "Observed length is impossible at these rates/distance; no epsilon fallback"
            )
        value = self.joint_log_probability(source, target, distance) - denominator
        if math.isnan(value) or value > 1e-8:
            raise FloatingPointError("Invalid normalized conditional likelihood")
        return min(value, 0.0)

    def score(self, example, require_known_target=True):
        if require_known_target and "N" in example.target:
            raise ValueError("Shared primary evaluation requires known target DNA")
        return self.log_probability(
            example.baseline_source, example.target, example.distance
        )

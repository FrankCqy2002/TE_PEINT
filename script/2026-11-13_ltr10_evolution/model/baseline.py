"""Normalized JC69 substitution + geometric-insertion/deletion transducer.

At each source position insert geometrically many IID bases, then delete or
substitute the source base; at the final position insert then terminate. This
defines a proper conditional distribution over all finite target strings.
The forward recursion sums every possible alignment, including empty targets.
Rates are distance-dependent, with shrinkage of family-specific rates toward
global train-only estimates. JC69 is a restricted DNA model, not GTR or CpG-aware.
"""

from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize


class ConditionalTransducer:
    def __init__(self, insertion_rate=0.1, deletion_rate=0.1, pi=None):
        self.insertion_rate = insertion_rate
        self.deletion_rate = deletion_rate
        self.pi = np.asarray(pi if pi is not None else [0.25] * 4, dtype=float)
        if np.any(self.pi <= 0) or not np.isclose(self.pi.sum(), 1):
            raise ValueError(
                "Insertion emissions must be strictly positive and normalized"
            )
        self.family_rates = {}
        self.fit_receipt = {}

    def log_probability(self, source: str, target: str, distance: float, family=None):
        """Stable O(|x||y|) time/O(|y|) memory forward sum, in natural logs."""
        if distance < 0 or not np.isfinite(distance):
            raise ValueError("Invalid branch-path distance")
        if set(source + target) - set("ACGT"):
            raise ValueError("Unknown bases are not deletions")
        if distance == 0:
            return 0.0 if source == target else -math.inf
        ir, dr = self.family_rates.get(
            family, [self.insertion_rate, self.deletion_rate]
        )
        r, delete = -np.expm1(-ir * distance), -np.expm1(-dr * distance)
        r, delete = np.clip(r, 1e-12, 1 - 1e-12), np.clip(delete, 1e-12, 1 - 1e-12)
        ids = np.array(["ACGT".index(b) for b in target], dtype=int)
        # The insertion recurrence is solved by a log-space cumulative sum.
        prefix = np.r_[0.0, np.cumsum(np.log(r) + np.log(self.pi[ids]))]
        alpha = np.full(len(target) + 1, -np.inf)
        alpha[0] = 0
        same = 0.25 + 0.75 * np.exp(-4 * distance / 3)
        different = -0.25 * np.expm1(-4 * distance / 3)
        for base in source:
            beta = prefix + np.logaddexp.accumulate(alpha - prefix)
            following = beta + np.log1p(-r) + np.log(delete)
            emission = np.where(ids == "ACGT".index(base), same, different)
            following[1:] = np.logaddexp(
                following[1:],
                beta[:-1] + np.log1p(-r) + np.log1p(-delete) + np.log(emission),
            )
            alpha = following
        beta = prefix + np.logaddexp.accumulate(alpha - prefix)
        return float(beta[-1] + np.log1p(-r))

    def eos_nll(self, distance, family=None):
        """Final stop factor only; latent path advance decisions remain in sequence NLL."""
        ir = self.family_rates.get(family, [self.insertion_rate, self.deletion_rate])[0]
        return ir * distance

    def sample(self, source, distance, rng, cap, family=None):
        """Sample the same normalized transducer used for likelihood scoring."""
        ir, dr = self.family_rates.get(
            family, [self.insertion_rate, self.deletion_rate]
        )
        insert = -np.expm1(-ir * distance)
        delete = -np.expm1(-dr * distance)
        same = 0.25 + 0.75 * np.exp(-4 * distance / 3)
        different = 0.25 - 0.25 * np.exp(-4 * distance / 3)
        output = []
        for position in range(len(source) + 1):
            while rng.random() < insert:
                if len(output) >= cap:
                    return "".join(output), False
                output.append(str(rng.choice(list("ACGT"), p=self.pi)))
            if position == len(source):
                break
            if rng.random() >= delete:
                if len(output) >= cap:
                    return "".join(output), False
                probabilities = np.full(4, different)
                probabilities["ACGT".index(source[position])] = same
                output.append(str(rng.choice(list("ACGT"), p=probabilities)))
        return "".join(output), True

    def fit(self, pairs: list[dict], shrinkage=10.0, maxiter=50):
        if not pairs or any(p["fold"] != "train" for p in pairs):
            raise ValueError("Baseline fitting requires only training pairs")
        counts = np.ones(4)
        for pair in pairs:
            for base in pair["target_sequence"]:
                counts["ACGT".index(base)] += 1
        self.pi = counts / counts.sum()

        def optimize(rows, center=None):
            def objective(log_rates):
                self.insertion_rate, self.deletion_rate = np.exp(log_rates)
                values = [
                    -self.log_probability(
                        p["source_sequence"], p["target_sequence"], float(p["distance"])
                    )
                    * float(p.get("weight", 1))
                    for p in rows
                ]
                if not np.isfinite(values).all():
                    raise ValueError(
                        "Zero-distance conflicting sequences have zero baseline probability"
                    )
                penalty = (
                    0
                    if center is None
                    else shrinkage * np.sum((log_rates - center) ** 2)
                )
                return sum(values) + penalty

            fit = minimize(
                objective,
                np.log([0.1, 0.1]) if center is None else center,
                method="L-BFGS-B",
                bounds=[(-9, 4)] * 2,
                options={"maxiter": maxiter},
            )
            return fit

        global_fit = optimize(pairs)
        center = global_fit.x.copy()
        statuses = {
            "global": {
                "success": bool(global_fit.success),
                "message": str(global_fit.message),
            }
        }
        for family in sorted({p["subfamily"] for p in pairs}):
            fit = optimize([p for p in pairs if p["subfamily"] == family], center)
            self.family_rates[family] = np.exp(fit.x).tolist()
            statuses[family] = {
                "success": bool(fit.success),
                "message": str(fit.message),
            }
        self.insertion_rate, self.deletion_rate = np.exp(center)
        self.fit_receipt = {
            "rows": len(pairs),
            "optimizer": statuses,
            "shrinkage": shrinkage,
            "training_only": True,
            "substitution_model": "JC69",
        }
        return self

    def state(self):
        return dict(
            insertion_rate=float(self.insertion_rate),
            deletion_rate=float(self.deletion_rate),
            pi=self.pi.tolist(),
            family_rates=self.family_rates,
            fit_receipt=self.fit_receipt,
        )

    @classmethod
    def from_state(cls, state):
        obj = cls(state["insertion_rate"], state["deletion_rate"], state["pi"])
        obj.family_rates, obj.fit_receipt = state["family_rates"], state["fit_receipt"]
        return obj

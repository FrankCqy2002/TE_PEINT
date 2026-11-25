"""Synthetic checks of joint-baseline probability and the single headline metric."""
from __future__ import annotations

import itertools
import json
import math
import time

import numpy as np

from classical import Transducer, joint_bpb, joint_negative_log_probability


class JointBaselineChecks:
    """Use enumerable tiny strings to test probability meanings directly."""

    def run(self):
        start = time.monotonic()
        model = Transducer(0.1, 0.2)
        distance = 0.1
        max_identity_error = 0.0
        max_sum_error = 0.0
        for source in ["A", "AC"]:
            for length in range(5):
                probabilities = []
                for letters in itertools.product("ACGT", repeat=length):
                    target = "".join(letters)
                    joint = model.joint_log_probability(source, target, distance)
                    conditional = model.log_probability(source, target, distance)
                    length_score = model.log_length_probability(len(source), len(target), distance)
                    error = abs(joint - conditional - length_score)
                    max_identity_error = max(max_identity_error, error)
                    assert error < 1e-11
                    measured = joint_negative_log_probability(source, target, distance, [0.1, 0.2])
                    assert abs(measured + joint) < 1e-11
                    probabilities.append(math.exp(joint))
                expected = math.exp(model.log_length_probability(len(source), length, distance))
                error = abs(sum(probabilities) - expected)
                max_sum_error = max(max_sum_error, error)
                assert error < 1e-11
        length_mass = sum(math.exp(model.log_length_probability(2, m, distance)) for m in range(101))
        assert abs(length_mass - 1) < 1e-12
        assert joint_negative_log_probability("AC", "AC", 0, [0.1, 0.2]) == 0
        assert math.isinf(joint_negative_log_probability("AC", "AG", 0, [0.1, 0.2]))
        # Unequal-length rows demonstrate total-bases weighting, not mean row bpb.
        assert joint_bpb([2, 12], [1, 3]) == 3.5
        # Uniform five-class DNA/END output: length+one emitted tokens, but only
        # actual DNA bases in the denominator. This matches the neural metric.
        lengths = np.array([2, 6])
        bits = (lengths + 1) * math.log2(5)
        assert abs(joint_bpb(bits, lengths) - 10 * math.log2(5) / 8) < 1e-12
        for bad in [([math.inf], [1]), ([1], [0]), ([1], [1.5])]:
            try:
                joint_bpb(*bad)
            except (ValueError, FloatingPointError):
                pass
            else:
                raise AssertionError("Invalid metric input was accepted")
        result = {"status": "passed", "joint_equals_conditional_plus_length_max_error": max_identity_error,
                  "sum_over_strings_equals_length_probability_max_error": max_sum_error,
                  "length_probability_mass_0_to_100": length_mass,
                  "zero_distance_exact_identity": True, "single_total_bits_per_DNA_base_metric": True,
                  "training_or_test_data_used": False, "model_fitting_started": False,
                  "wandb_contacted": False, "elapsed_seconds": time.monotonic() - start}
        print(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    JointBaselineChecks().run()

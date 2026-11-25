"""Memory assembly must preserve every observed input, including N and padding."""

import numpy as np
import pytest
import torch
from batch_staging import HostBatchBuilder, observed


@pytest.mark.parametrize("with_features", [False, True])
def test_inputs_exactly_equal_reference(with_features):
    examples = [
        observed.ObservedExample("ACGNTACG", "GNTAC", 2, 7, 0.731234567),
        observed.ObservedExample("ACG", "ACGTACG", 0, 3, 0.0),
        observed.ObservedExample("NACGTACGTACGT", "AC", 5, 7, 3.8),
    ]
    rng = np.random.default_rng(19)
    features = (
        [rng.normal(size=(len(r.source), 3712)).astype(np.float32) for r in examples]
        if with_features
        else None
    )
    expected, expected_target = observed.ObservedBatch.build(examples, features)
    actual, actual_target = HostBatchBuilder.build(examples, features)
    assert set(expected) == set(actual)
    for key in expected:
        assert expected[key].dtype == actual[key].dtype
        assert torch.equal(expected[key], actual[key])
    assert torch.equal(expected_target, actual_target)


def test_invalid_features_are_rejected():
    row = observed.ObservedExample("ACG", "ACT", 0, 3, 0.2)
    for value in [np.ones((2, 4)), np.full((3, 4), np.nan), np.full((3, 4), np.inf)]:
        with pytest.raises(ValueError, match="source coordinates"):
            HostBatchBuilder.build([row], [value])

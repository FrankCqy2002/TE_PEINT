"""Normalization, causal masking and observation boundaries for the revised task."""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from common import EXPERIMENT, Config, import_file

observed = import_file("observed_model_tests", EXPERIMENT / "model/observed.py")
baseline = import_file("observed_baseline_tests", EXPERIMENT / "model/baseline.py")
torch.set_num_threads(2)


def tiny_config():
    return {
        "d_model": 16,
        "heads": 2,
        "feedforward": 32,
        "dropout": 0.0,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "feature_channels": 12,
        "feature_gate_initial_logit": -2.0,
        "max_trainable_parameters": 1500000,
    }


@pytest.mark.parametrize("rates", [(0.1, 0.2), (0.0, 0.2), (0.1, 0.0), (0.0, 0.0)])
@pytest.mark.parametrize("distance", [0.0, 1e-12, 0.7, 50.0])
def test_baseline_normalizes_at_each_observed_length(rates, distance):
    model = baseline.ObservedLengthTransducer(*rates, pi=[0.1, 0.2, 0.3, 0.4])
    for source in ["", "A", "AC", "AN"]:
        for length in range(4):
            words = ["".join(x) for x in itertools.product("ACGT", repeat=length)]
            mass = sum(
                math.exp(model.joint_log_probability(source, w, distance))
                for w in words
            )
            denominator = model.log_length_probability(len(source), length, distance)
            assert math.exp(denominator) == pytest.approx(mass, abs=1e-11, rel=1e-10)
            if denominator == -math.inf:
                with pytest.raises(baseline.ImpossibleObservationLength):
                    model.log_probability(source, words[0], distance)
            else:
                assert sum(
                    math.exp(model.log_probability(source, w, distance)) for w in words
                ) == pytest.approx(1.0, abs=1e-10)


def test_unknown_baseline_target_sums_over_missing_identity():
    model = baseline.ObservedLengthTransducer(pi=[0.1, 0.2, 0.3, 0.4])
    probability = math.exp(model.log_probability("AC", "AN", 0.3))
    assert probability == pytest.approx(
        sum(math.exp(model.log_probability("AC", "A" + base, 0.3)) for base in "ACGT")
    )
    assert model.log_probability("AC", "NN", 0.3) == pytest.approx(0, abs=1e-12)


def test_unobserved_flanks_have_no_baseline_deletion_penalty():
    model = baseline.ObservedLengthTransducer()
    observed_example = observed.ObservedExample("AAAAACGTTTTT", "ACGT", 4, 8, 0.0)
    assert observed_example.baseline_source == "ACGT"
    assert model.score(observed_example) == 0.0
    assert model.log_probability("ACGT", "AGGT", 0.0) == -math.inf
    with pytest.raises(baseline.ImpossibleObservationLength):
        model.log_probability("ACGT", "ACG", 0.0)


def test_batch_preserves_unknown_positions_and_has_no_end_target():
    examples = [
        observed.ObservedExample("AACNGT", "ACNGT", 1, 6, 0.2),
        observed.ObservedExample("ACG", "CG", 1, 3, 0.1),
    ]
    inputs, targets = observed.ObservedBatch.build(examples)
    assert inputs["target_lengths"].tolist() == [5, 2]
    assert targets[0].tolist() == [0, 1, observed.UNKNOWN, 2, 3]
    assert inputs["decoder_input"][0].tolist() == [
        observed.START,
        0,
        1,
        observed.UNKNOWN,
        2,
    ]
    assert targets[1].tolist() == [1, 2, observed.PAD, observed.PAD, observed.PAD]
    assert inputs["source_region"][0].tolist() == [False, True, True, True, True, True]


def test_masked_unknown_loss_is_not_reported_as_exact_sequence_likelihood():
    logits = torch.zeros(2, 3, 4, requires_grad=True)
    target = torch.tensor([[0, observed.UNKNOWN, 3], [2, 1, observed.PAD]])
    result = observed.ObservedRegionLoss.per_example(logits, target)
    torch.testing.assert_close(result["bits_per_known_base"], torch.tensor([2.0, 2.0]))
    assert result["exact_known_sequence_likelihood"].tolist() == [False, True]
    result["nll_nats"].sum().backward()
    torch.testing.assert_close(logits.grad[0, 1], torch.zeros(4))
    torch.testing.assert_close(logits.grad[1, 2], torch.zeros(4))
    with pytest.raises(ValueError, match="requires known target"):
        observed.ObservedRegionLoss.per_example(
            logits, target, require_known_targets=True
        )


def test_neural_likelihood_sums_to_one_at_fixed_observed_length():
    torch.manual_seed(17)
    model = observed.ObservedRegionModel(tiny_config(), False).eval()
    examples = [
        observed.ObservedExample("ACNTA", "".join(word), 1, 4, 0.3)
        for word in itertools.product("ACGT", repeat=3)
    ]
    inputs, target = observed.ObservedBatch.build(examples)
    with torch.no_grad():
        loss = observed.ObservedRegionLoss.per_example(model(**inputs), target, True)
    assert torch.exp(-loss["nll_nats"]).sum().item() == pytest.approx(1.0, abs=2e-6)


def test_future_prefix_bases_cannot_change_earlier_predictions():
    torch.manual_seed(17)
    model = observed.ObservedRegionModel(tiny_config(), False).eval()
    inputs, _ = observed.ObservedBatch.build(
        [observed.ObservedExample("ACNTA", "ACGT", 1, 4, 0.3)]
    )
    with torch.no_grad():
        first = model(**inputs)
        inputs["decoder_input"][0, -1] = 3
        changed = model(**inputs)
    torch.testing.assert_close(first[:, :-1], changed[:, :-1], atol=0, rtol=0)


def test_source_padding_and_batch_mates_do_not_change_valid_predictions():
    torch.manual_seed(17)
    model = observed.ObservedRegionModel(tiny_config(), False).eval()
    row = observed.ObservedExample("ACNTA", "AG", 1, 4, 0.3)
    alone, _ = observed.ObservedBatch.build([row])
    batched, _ = observed.ObservedBatch.build(
        [row, observed.ObservedExample("T" * 13, "AGCTA", 0, 13, 0.2)]
    )
    with torch.no_grad():
        a = model(**alone)[0]
        b = model(**batched)[0, :2]
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


def test_cnn_features_are_source_only_and_detached_from_gradients():
    model = observed.ObservedRegionModel(tiny_config(), True)
    inputs, target = observed.ObservedBatch.build(
        [observed.ObservedExample("ACGT", "AG", 0, 4, 0.3)]
    )
    features = torch.randn(1, 4, 12, requires_grad=True)
    result = observed.ObservedRegionLoss.per_example(
        model(**inputs, features=features), target
    )
    result["nll_nats"].sum().backward()
    assert features.grad is None
    assert model.adapter[0].weight.grad is not None
    assert torch.isfinite(model.adapter[0].weight.grad).all()
    assert model.length[0].weight.grad is not None
    assert torch.isfinite(model.length[0].weight.grad).all()


def test_generation_has_the_given_observed_length_and_no_end_symbol():
    model = observed.ObservedRegionModel(tiny_config(), False).eval()
    examples = [
        observed.ObservedExample("ACGT", "AG", 0, 4, 0.2),
        observed.ObservedExample("ACGT", "ACGTA", 0, 4, 0.4),
    ]
    inputs, _ = observed.ObservedBatch.build(examples)
    inputs.pop("decoder_input")
    result = model.generate(**inputs, generator=torch.Generator().manual_seed(13))
    assert result.shape == (2, 5)
    assert (result[0, :2] < 4).all() and (result[0, 2:] == observed.PAD).all()
    assert (result[1] < 4).all()


def test_real_architecture_respects_parameter_ceiling():
    config = Config(EXPERIMENT / "config/workflow.yaml")
    counts = {}
    for features in [False, True]:
        model = observed.ObservedRegionModel(config.values["model"], features)
        counts[features] = model.parameter_counts()["trainable"]
        assert counts[features] < config.values["model"]["max_trainable_parameters"]
        assert model.output.out_features == 4
    assert counts[True] > counts[False]

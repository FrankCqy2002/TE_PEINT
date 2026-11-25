#!/usr/bin/env python3
"""CPU-only checks of source-only motif scoring and fixed-reference semantics.

These tests use explicit PWM arithmetic, real selected motif annotations, and
a deliberately simple fake scorer. They do not load a checkpoint or invoke
CUDA. Full-network cache/truncation checks remain the inference runner's job.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch


# The engine imports the older run_pilot module. Load this newer engine under
# a distinct name so that ordinary imports cannot resolve to a partial module.
SCRIPT = Path(__file__).with_name("run_pilot.py")
SPEC = importlib.util.spec_from_file_location("source_distance_engine_under_test", SCRIPT)
ENGINE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ENGINE
SPEC.loader.exec_module(ENGINE)


def direct_pwm_score(word, pwm, strand):
    """Independent scalar reference using an explicitly oriented DNA word."""
    if strand == "-":
        word = word.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    return sum(float(pwm["ACGT".index(base), column]) for column, base in enumerate(word))


def one_hot(word):
    q = np.zeros((len(word), 5), dtype=np.float64)
    for index, base in enumerate(word):
        q[index, "ACGT".index(base)] = 1
    return q


def fixture(strand="+", control=True):
    source = "ACGT" * 16
    pwm = np.arange(84, dtype=float).reshape(4, 21) / 100
    # Equal C/G weights create genuine neutral substitutions to test exact
    # delta classification without subtracting rounded whole-motif scores.
    pwm[2] = pwm[1]
    record = {
        "sample_id": "cpu_fixture", "source": source, "fold": "train",
        "source_p53": {"model": "p53_fixture", "start": 5, "end": 26,
                       "center": 15, "strand": strand},
        "source_tead": {"model": "tead_fixture", "start": 28, "end": 31,
                        "center": 29, "strand": "+"},
        "control_window": {"start": 41, "end": 62, "center": 51} if control else None,
    }
    return record, pwm


class RecordingCPUScorer:
    """Verify fixed target context while the engine varies encoder sources."""

    def __init__(self, original):
        self.original = original
        self.encode_calls = 0
        self.decode_calls = 0
        self.reference_calls = 0

    def verify_source(self, record):
        if record["source"] != self.original:
            raise AssertionError("The original record was changed")

    def prepare_reference(self, original, end):
        if original != self.original:
            raise AssertionError("A source mutant became the decoder reference")
        self.reference_calls += 1
        return ENGINE.reference_tokens(original, end)

    def encode(self, variants):
        self.encode_calls += 1
        return variants.clone(), torch.ones_like(variants, dtype=torch.bool)

    def decode(self, memories, source_valid, reference, distance, start, end):
        self.decode_calls += 1
        expected = torch.tensor([ENGINE.BOS] + ["ACGT".index(base) for base in self.original[:end-1]])
        if not torch.equal(reference, expected):
            raise AssertionError("Decoder reference changed under a source mutation")
        return np.full((len(memories), end-start, 5), .2, dtype=np.float64)

    def predict(self, sources, target, distance):
        if target != self.original:
            raise AssertionError("Direct check received a mutated decoder reference")
        return torch.full((len(sources), len(target)+1, 5), math.log(.2), dtype=torch.float64)


class SourceDistanceContracts(unittest.TestCase):
    def test_one_hot_matches_independent_pwm_on_both_strands(self):
        pwm = np.array([[.1, .2, .3], [.4, .5, .6], [.7, .8, .9], [1., 1.1, 1.2]])
        word = "ACG"
        for strand in ("+", "-"):
            result = ENGINE.motif_readouts(one_hot(word), ENGINE.oriented_weights(pwm, strand), word)
            self.assertAlmostEqual(float(result["score"]), direct_pwm_score(word, pwm, strand))
            self.assertEqual(float(result["observed_word_bpb"]), 0.)
            self.assertEqual(float(result["end_mean"]), 0.)

    def test_real_selected_one_hot_recovers_frozen_scanner_scores(self):
        selection = ENGINE.EXPERIMENT / "results/source_manifest.jsonl"
        records = [json.loads(line) for line in selection.read_text().splitlines()]
        models = json.loads((ENGINE.REPO / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json").read_text())
        self.assertEqual(len(records), 24)
        for record in records:
            for field in ("source_p53", "source_tead"):
                hit = record[field]
                word = record["source"][hit["start"]:hit["end"]]
                pwm = np.asarray(models[hit["model"]]["pwm"])
                result = ENGINE.motif_readouts(one_hot(word), ENGINE.oriented_weights(pwm, hit["strand"]), word)
                self.assertAlmostEqual(float(result["score"]), hit["score"], places=11)

    def test_end_competition_changes_word_likelihood_not_conditional_pwm(self):
        word = "ACG"
        weights = np.arange(12, dtype=float).reshape(3, 4)
        dna = np.tile([.1, .2, .3, .4], (3, 1))
        mass = np.array([1., .25, 1e-25])
        q = np.column_stack((dna * mass[:, None], 1-mass))
        baseline = np.column_stack((dna, np.zeros(3)))
        result = ENGINE.motif_readouts(q[None, None], weights, word)
        original = ENGINE.motif_readouts(baseline, weights, word)
        self.assertAlmostEqual(float(result["score"][0, 0]), float(original["score"]))
        self.assertAlmostEqual(float(result["observed_word_bpb"][0, 0]),
                               float(original["observed_word_bpb"]) - float(np.log2(mass).mean()))
        self.assertAlmostEqual(float(result["end_mean"][0, 0]), float((1-mass).mean()))
        self.assertEqual(float(result["end_max"][0, 0]), 1.)

    def test_invalid_probabilities_and_zero_dna_mass_are_rejected(self):
        weights = np.ones((1, 4))
        with self.assertRaisesRegex(ValueError, "zero-probability DNA"):
            ENGINE.motif_readouts(np.array([[0., 0., 0., 0., 1.]]), weights, "A")
        with self.assertRaisesRegex(ValueError, "Invalid five-way"):
            ENGINE.motif_readouts(np.full((1, 5), .3), weights, "A")

    def test_variants_are_single_source_edits_with_exact_pwm_deltas(self):
        for strand in ("+", "-"):
            record, pwm = fixture(strand)
            snapshot = json.dumps(record, sort_keys=True)
            variants, metadata = ENGINE.make_variants(record, pwm)
            self.assertEqual(len(variants), 127)
            np.testing.assert_array_equal(np.bincount(metadata["variant_group"]), [1, 63, 63])
            base = variants[0].numpy()
            p53 = record["source_p53"]
            original_score = direct_pwm_score(record["source"][5:26], pwm, strand)
            neutral = 0
            for i in range(1, len(variants)):
                changed = np.flatnonzero(variants[i].numpy() != base)
                np.testing.assert_array_equal(changed, [metadata["variant_position"][i]])
                self.assertEqual(int(variants[i, changed[0]]), metadata["variant_alt"][i])
                if metadata["variant_group"][i] == 1:
                    word = "".join("ACGT"[b] for b in variants[i, p53["start"]:p53["end"]].tolist())
                    expected = direct_pwm_score(word, pwm, strand) - original_score
                    self.assertAlmostEqual(metadata["p53_pwm_delta"][i], expected, places=12)
                    if base[changed[0]] in (1, 2) and metadata["variant_alt"][i] in (1, 2):
                        self.assertEqual(metadata["p53_pwm_delta"][i], 0.)
                        neutral += 1
                else:
                    self.assertEqual(metadata["p53_pwm_delta"][i], 0.)
            self.assertGreater(neutral, 0)
            self.assertEqual(snapshot, json.dumps(record, sort_keys=True))
        record, pwm = fixture(control=False)
        variants, _ = ENGINE.make_variants(record, pwm)
        self.assertEqual(len(variants), 64)

    def test_reference_excludes_current_and_future_target_letters(self):
        original = "ACGTACGT"
        ref = ENGINE.reference_tokens(original, 5)
        np.testing.assert_array_equal(ref.numpy(), [ENGINE.BOS, 0, 1, 2, 3])
        # Position four is the final scored base: it is not an input token.
        changed = original[:4] + "T" + original[5:]
        self.assertTrue(torch.equal(ref, ENGINE.reference_tokens(changed, 5)))
        with self.assertRaises(ValueError):
            ENGINE.reference_tokens(original, 0)

    def test_real_engine_keeps_original_reference_for_every_source_variant(self):
        record, pwm = fixture()
        scorer = RecordingCPUScorer(record["source"])
        engine = ENGINE.SourceDistancePilot.__new__(ENGINE.SourceDistancePilot)
        engine.predictor = scorer
        engine.settings = {"inference": {"batch_size": 16},
                           "checks": {"maximum_probability_difference": 1e-8}}
        engine.distances = np.array([.01, .1])
        engine.motifs = {"p53_fixture": {"pwm": pwm},
                         "tead_fixture": {"pwm": np.arange(12, dtype=float).reshape(4, 3)}}
        engine.fingerprint = {"purpose": "synthetic_cpu_check"}
        engine.check_budget = lambda: None
        engine.numerical_checks = lambda *args: {"passed": True, "synthetic_fixture": True}
        with tempfile.TemporaryDirectory(prefix="p53_source_reference_check_") as tmp:
            engine.maps = Path(tmp)
            with redirect_stdout(io.StringIO()):
                meta = engine.score_source(record)
            with np.load(engine.maps / "cpu_fixture.npz") as saved:
                self.assertEqual(saved["q_tead"].shape, (127, 2, 3, 5))
            self.assertEqual(meta["variant_count"], 127)
        self.assertEqual(scorer.reference_calls, 1)
        self.assertEqual(scorer.encode_calls, 8)
        self.assertEqual(scorer.decode_calls, 16)


if __name__ == "__main__":
    unittest.main(verbosity=2)

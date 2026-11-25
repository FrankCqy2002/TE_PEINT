#!/usr/bin/env python3
"""Independent CPU checks of coordinate and weighting contracts.

Small synthetic matrices deliberately have asymmetric values, unequal sequence
lengths, opposite p53 strands, and missing coverage. They test aggregation
mechanics, not biological predictions, and never invoke model inference.
Temporary manifest/array fixtures are removed automatically after each check.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aggregate_plot import (
    BidirectionalPair, DirectionMap, PilotAggregator, PRIMARY_TEAD,
    SECONDARY_TEAD, finite_mean,
)


def directions(pair_id, forward, reverse, source_center, target_center, strand="+"):
    """Construct paired maps with a one-base anchor for transparent indexing."""
    m, n = forward.shape
    if reverse.shape != (n, m):
        raise ValueError("Reverse matrix dimensions must swap source and target")
    source, target = "A" * n, "C" * m

    def anchor(center):
        return {"start": center, "end": center + 1, "center": center, "strand": strand}

    records = []
    for direction, J in enumerate((forward, reverse)):
        is_forward = direction == 0
        meta = {
            "pair_id": pair_id, "sample_id": f"{pair_id}_d{direction}",
            "direction": direction, "distance": 0.02,
            "source": source if is_forward else target,
            "target": target if is_forward else source,
            "source_id": f"{pair_id}_{'x' if is_forward else 'y'}",
            "target_id": f"{pair_id}_{'y' if is_forward else 'x'}",
            "source_p53": anchor(source_center if is_forward else target_center),
            "target_p53": anchor(target_center if is_forward else source_center),
            "target_partner_hits": [],
        }
        item = DirectionMap(meta, {"sensitivity": J,
                                  "signed_observed_bits": J - 0.2}, Path(f"{meta['sample_id']}.json"))
        item.validate()
        records.append(item)
    return records


class AggregationContracts(unittest.TestCase):
    def setUp(self):
        # Non-symmetric matrices make accidental reverse transposition visible.
        self.forward = .01 * (10 * np.arange(4)[:, None] + np.arange(3)[None] + 1)
        self.reverse = .2 + .005 * (10 * np.arange(3)[:, None] + np.arange(4)[None])

    def test_reverse_is_not_transposed_and_coverage_is_intersection(self):
        pair = BidirectionalPair(directions("a", self.forward, self.reverse, 1, 2))
        np.testing.assert_array_equal(pair.u, [-1, 0, 1])
        np.testing.assert_array_equal(pair.v, [-1, 0, 1])
        expected = np.array([
            [(self.forward[v + 2, u + 1] + self.reverse[v + 1, u + 2]) / 2
             for u in (-1, 0, 1)] for v in (-1, 0, 1)
        ])
        np.testing.assert_allclose(pair.maps["sensitivity"], expected, atol=1e-15)
        self.assertGreater(np.abs(expected - expected.T).max(), 0.01)
        np.testing.assert_allclose(pair.profiles["sensitivity"], expected[:, 1])

    def test_minus_strand_reverses_both_display_axes_only(self):
        pair = BidirectionalPair(directions("minus", self.forward, self.reverse, 1, 2, "-"))
        expected = np.array([
            [(self.forward[2 - v, 1 - u] + self.reverse[1 - v, 2 - u]) / 2
             for u in (-1, 0, 1)] for v in (-1, 0, 1)
        ])
        np.testing.assert_allclose(pair.maps["sensitivity"], expected, atol=1e-15)
        self.assertEqual(pair.directions[0].meta["source"], "AAA")
        self.assertEqual(pair.directions[0].meta["target"], "CCCC")

    def test_pairs_have_equal_weight_and_missing_cells_stay_nan(self):
        small = BidirectionalPair(directions("small", self.forward, self.reverse, 1, 2))
        large = BidirectionalPair(directions("large", np.full((5, 5), .8), np.full((5, 5), .6), 2, 2))
        engine = PilotAggregator.__new__(PilotAggregator)
        engine.u = engine.v = np.arange(-3, 4)
        result = engine.aggregate([small, large])
        self.assertEqual(result["coverage"][0, 0], 0)
        self.assertTrue(np.isnan(result["sensitivity"][0, 0]))
        self.assertEqual(result["coverage"][1, 1], 1)
        self.assertAlmostEqual(result["sensitivity"][1, 1], .7)
        self.assertEqual(result["coverage"][3, 3], 2)
        self.assertAlmostEqual(result["sensitivity"][3, 3], (small.maps["sensitivity"][1, 1] + .7) / 2)

    def test_finite_mean_preserves_real_zero_and_empty_coverage(self):
        means, counts = finite_mean(np.array([[np.nan, 0., -2.], [np.nan, np.nan, 4.]]))
        self.assertTrue(np.isnan(means[0]))
        np.testing.assert_array_equal(counts, [0, 1, 2])
        np.testing.assert_allclose(means[1:], [0., 1.])

    def test_horizontal_background_is_row_median_not_motif_average(self):
        J = np.array([[.2, .8, .4], [.1, .05, .3]])
        direction = directions("median", J, np.full((3, 2), .2), 1, 1)[0]
        profile = direction.profile()
        np.testing.assert_allclose(profile["sensitivity"], [.8, .05])
        np.testing.assert_allclose(profile["background_median"], [.3, .2])
        np.testing.assert_allclose(profile["residual"], [.5, -.15])

    def test_manifest_rejects_an_incomplete_panel(self):
        pair = directions("manifest", self.forward, self.reverse, 1, 2)
        with tempfile.TemporaryDirectory(prefix="p53_aggregate_check_") as tmp:
            root = Path(tmp)
            maps, results, figures = (root / name for name in ("maps", "results", "figures"))
            maps.mkdir(); results.mkdir()
            for item in pair:
                stem = maps / item.meta["sample_id"]
                stem.with_suffix(".json").write_text(json.dumps(item.meta))
                np.savez(stem.with_suffix(".npz"), **item.arrays)
            manifest = [item.meta for item in pair] + [{"sample_id": "missing_direction"}]
            (results / "selected_pairs.jsonl").write_text("\n".join(json.dumps(x) for x in manifest))
            with self.assertRaisesRegex(ValueError, "Inference is incomplete"):
                PilotAggregator(maps, results, figures)

    def test_partner_hits_cannot_give_one_pair_extra_population_weight(self):
        def make_pair(pair_id, values_f, values_r):
            matrices = []
            for values in (values_f, values_r):
                J = np.full((31, 31), .05)
                for row, value in values.items():
                    J[row, 15] = value
                matrices.append(J)
            return BidirectionalPair(directions(pair_id, *matrices, 15, 15))

        def hit(position, model=PRIMARY_TEAD):
            return {"start": position, "end": position + 1, "center": position,
                    "strand": "+", "model": model, "score": 5., "threshold": 1.}

        first = make_pair("partners_a", {1: .2, 2: .4}, {1: .9})
        second = make_pair("partners_b", {1: .2}, {})
        first.directions[0].meta["target_partner_hits"] = [hit(1), hit(2), hit(15), hit(1, SECONDARY_TEAD)]
        first.directions[1].meta["target_partner_hits"] = [hit(1)]
        second.directions[0].meta["target_partner_hits"] = [hit(1)]
        engine = PilotAggregator.__new__(PilotAggregator)
        engine.pairs = [first, second]
        captured = {}
        engine.plot_partners = lambda pairs, bins: captured.update(pairs=pairs, bins=bins)
        with tempfile.TemporaryDirectory(prefix="p53_partner_check_") as tmp:
            engine.results = Path(tmp)
            receipt = engine.partner_summary()
        self.assertEqual(receipt["p53_overlapping_hits_excluded_from_spacing"], 1)
        primary = [row for row in captured["bins"] if row["model"] == PRIMARY_TEAD]
        self.assertEqual(len(primary), 1)
        self.assertEqual(primary[0]["pair_count"], 2)
        self.assertEqual(primary[0]["both_direction_pair_count"], 1)
        # Pair A: mean(mean(.2,.4),.9)=.6; pair B: .2; population=.4.
        self.assertAlmostEqual(primary[0]["sensitivity"], .4)
        self.assertEqual(primary[0]["bin_start_bp"], -20)
        self.assertEqual(len([row for row in captured["bins"] if row["model"] == SECONDARY_TEAD]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

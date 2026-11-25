"""Audit the frozen neural/classical comparison without fitting either model.

Recompute all classical test likelihoods, independently check row metadata and
aggregation, and enumerate short evolutionary paths to check normalization.
The ongoing neural training and its stopping rule are never modified.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

# Limit CPU contention with the separately running GPU training process.
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"

import numpy as np
import scipy

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
PREVIOUS = REPO / "tests/2026-11-17_ltr10_constraint_model"
CURRENT = REPO / "tests/2026-11-17_ltr10_convergence"
sys.path.insert(0, str(PREVIOUS / "scripts"))
from common import Config, import_file, read_tsv, save_json, sha256, write_tsv
from dataset import BranchDataset

baseline_path = REPO / "tests/2026-11-14_ltr10_fragment_model/model/baseline.py"
baseline = import_file("audited_classical_baseline", baseline_path)


def score_pair(task):
    """Recalculate the saved model, also checking distance precision effects."""
    source, target, distance, rates = task
    model = baseline.ObservedLengthTransducer(*rates)
    return (
        -model.log_probability(source, target, distance),
        -model.log_probability(source, target, float(np.float32(distance))),
        model.log_length_probability(len(source), len(target), distance),
    )


class EnumeratedReference:
    """Explicitly list every deletion mask and insertion placement on tiny DNA.

    This does not call the forward recursion or length formula being checked.
    At a fixed target length, all possible paths are finite and enumerable.
    """

    @staticmethod
    def compositions(total, slots):
        if slots == 1:
            yield (total,)
        else:
            for first in range(total + 1):
                for rest in EnumeratedReference.compositions(total - first, slots - 1):
                    yield (first, *rest)

    @classmethod
    def joint(cls, source, target, distance, rates):
        n, m = len(source), len(target)
        insertion = -math.expm1(-rates[0] * distance)
        deletion = -math.expm1(-rates[1] * distance)
        same = 0.25 + 0.75 * math.exp(-4 * distance / 3)
        other = (1 - same) / 3
        terms = []
        for keep in product([False, True], repeat=n):
            survivors = sum(keep)
            inserted = m - survivors
            if inserted < 0:
                continue
            path_mass = ((1 - insertion) ** (n + 1) * insertion ** inserted
                         * deletion ** (n - survivors) * (1 - deletion) ** survivors)
            for counts in cls.compositions(inserted, n + 1):
                position, emission = 0, 1.0
                for i in range(n + 1):
                    emission *= 0.25 ** counts[i]
                    position += counts[i]
                    if i < n and keep[i]:
                        emission *= same if source[i] == target[position] else other
                        position += 1
                assert position == m
                terms.append(path_mass * emission)
        return math.fsum(terms)

    @classmethod
    def check(cls, fitted_rates):
        errors, mass_errors, cases = [], [], 0
        for rates in [fitted_rates, [0.7, 0.2]]:
            for distance in [0.03, 0.7]:
                model = baseline.ObservedLengthTransducer(*rates)
                for source in ["", "A", "AC", "AGT"]:
                    for length in range(4):
                        targets = ["".join(t) for t in product("ACGT", repeat=length)]
                        reference = [cls.joint(source, t, distance, rates) for t in targets]
                        total = math.fsum(reference)
                        mass_errors.append(abs(total - math.exp(model.log_length_probability(len(source), length, distance))))
                        actual = [math.exp(model.log_probability(source, t, distance)) for t in targets]
                        mass_errors.append(abs(math.fsum(actual) - 1))
                        errors.extend(abs(a - r / total) for a, r in zip(actual, reference))
                        cases += len(targets)
        assert max(errors) < 1e-12 and max(mass_errors) < 1e-12
        zero = baseline.ObservedLengthTransducer(*fitted_rates)
        assert zero.log_probability("AC", "AC", 0) == 0
        assert zero.log_probability("AC", "AG", 0) == -math.inf
        try:
            zero.log_probability("AC", "A", 0)
        except baseline.ImpossibleObservationLength:
            pass
        else:
            raise AssertionError("A different length must be impossible at zero distance")
        return {"sequence_cases": cases, "max_conditional_probability_error": max(errors),
                "max_probability_mass_error": max(mass_errors), "zero_distance_checks": "passed"}


class BaselineAudit:
    """Check identities, input information, fitting provenance, and score units."""

    @staticmethod
    def independent_weights(rows):
        # Count distinct species/groups/copies without importing the scorer's
        # weighting implementation, so a shared aggregation bug can be detected.
        species = {r["target_species"] for r in rows}
        groups = {s: {r["target_group"] for r in rows if r["target_species"] == s} for s in species}
        copies, partners = {}, {}
        for row in rows:
            key = (row["target_species"], row["target_group"])
            copies.setdefault(key, set()).add(row["target_id"])
            partners.setdefault((*key, row["target_id"]), []).append(row["source_id"])
        return np.array([1 / (len(species) * len(groups[r["target_species"]])
                             * len(copies[(r["target_species"], r["target_group"])])
                             * len(partners[(r["target_species"], r["target_group"], r["target_id"])]))
                         for r in rows])

    @staticmethod
    def match_metadata(reference, scored):
        assert len(reference) == len(scored)
        assert len({(r["pair_id"], r["direction"]) for r in scored}) == len(scored)
        for expected, actual in zip(reference, scored):
            for key, value in expected.items():
                if isinstance(value, (int, float)):
                    assert float(actual[key]) == value, (key, value, actual[key])
                else:
                    assert actual[key] == value, (key, value, actual[key])

    def run(self):
        start = time.monotonic()
        output = EXPERIMENT / "results"
        output.mkdir(parents=True, exist_ok=True)
        config = Config(CURRENT / "config/workflow.yaml")
        dataset = BranchDataset(config)
        protocol = json.loads((CURRENT / "results/frozen_protocol.json").read_text())
        for name, digest in protocol["source_sha256"].items():
            assert sha256(REPO / name) == digest, f"Frozen code changed: {name}"

        # Resolve latest once; subsequent snapshots cannot change this audit.
        neural_receipt = json.loads((CURRENT / "results/interim_test/latest.json").read_text())
        neural_root = Path(neural_receipt["output_directory"])
        neural = read_tsv(neural_root / "full_test_scores.tsv")
        classical_root = PREVIOUS / "results/benchmark"
        classical = read_tsv(classical_root / "classical_test_scores.tsv")
        summary = json.loads((classical_root / "classical_summary.json").read_text())
        assert sha256(neural_receipt["checkpoint"]) == neural_receipt["checkpoint_sha256"]
        assert dataset.hashes == neural_receipt["input_sha256"] == summary["fit"]["input_sha256"]
        rows = dataset.rows["test"]
        for scored in [classical, neural]:
            self.match_metadata(rows, scored)
        weights = self.independent_weights(rows)
        assert np.allclose(weights, [r["evaluation_weight"] for r in rows], rtol=0, atol=1e-15)
        assert abs(weights.sum() - 1) < 1e-12

        # Reproduce the training-only fitting sample exactly from its saved seed.
        fit_indices = np.asarray(summary["fit"]["training_row_indices"])
        replayed = np.random.default_rng(config.values["train"]["seed"]).choice(
            len(dataset.rows["train"]), len(fit_indices), replace=True, p=dataset.weights["train"])
        assert np.array_equal(fit_indices, replayed)
        fitted_ids = {dataset.rows["train"][i][k] for i in fit_indices for k in ["source_id", "target_id"]}
        test_ids = {r[k] for r in rows for k in ["source_id", "target_id"]}
        assert not fitted_ids & test_ids

        rates = summary["fit"]["rates"]
        probability_checks = EnumeratedReference.check(rates)
        print(json.dumps({"phase": "metadata_and_probability_checks_passed", "pairs": len(rows)}), flush=True)
        tasks = [(e.baseline_source, e.target, e.distance, rates) for e in dataset.examples["test"]]
        with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
            scores = np.array(list(pool.map(score_pair, tasks, chunksize=16)))
        lengths = np.array([r["target_length"] for r in rows])
        saved_classical = np.array([float(r["negative_log_probability"]) for r in classical])
        error = np.abs(scores[:, 0] - saved_classical)
        assert error.max() < 1e-9

        # Check nats-to-bits conversion and both means independently for BOTH models.
        aggregates = {}
        for name, scored, recorded in [("classical", classical, summary), ("neural", neural, neural_receipt["full_model"])]:
            nll = np.array([float(r["negative_log_probability"]) for r in scored])
            bits = nll / lengths / math.log(2)
            assert np.allclose(bits, [float(r["bits_per_base"]) for r in scored], rtol=0, atol=1e-12)
            balanced = float(weights @ bits)
            token_weighted = float(nll.sum() / lengths.sum() / math.log(2))
            assert abs(balanced - recorded["balanced_bits_per_base"]) < 1e-12
            assert abs(token_weighted - recorded["token_weighted_bits_per_base"]) < 1e-12
            assert recorded["target_bases"] == int(lengths.sum())
            aggregates[name] = {"balanced_bits_per_base": balanced, "token_weighted_bits_per_base": token_weighted}

        examples = dataset.examples["test"]
        excluded = np.array([len(e.source) - len(e.baseline_source) for e in examples])
        fraction_same = sum(w * int(r["unchanged_bases"]) / r0["target_length"] for w, r, r0 in zip(weights, neural, rows))
        comparison = [{"pair_id": row["pair_id"], "direction": row["direction"],
                       "source_length": len(e.source), "source_window_length": len(e.baseline_source),
                       "target_length": len(e.target), "distance": e.distance,
                       "classical_bits_per_base": float(scores[i, 0] / lengths[i] / math.log(2)),
                       "neural_bits_per_base": float(neural[i]["bits_per_base"]),
                       "negative_log_length_probability": float(-scores[i, 2]),
                       "classical_recalculation_error_nats": float(error[i]),
                       "evaluation_weight": float(weights[i])}
                      for i, (row, e) in enumerate(zip(rows, examples))]
        write_tsv(output / "pair_comparison.tsv", comparison)
        paths = [Path(__file__), baseline_path, CURRENT / "config/workflow.yaml",
                 CURRENT / "results/frozen_protocol.json", neural_root / "receipt.json",
                 neural_root / "full_test_scores.tsv", classical_root / "classical_summary.json",
                 classical_root / "classical_test_scores.tsv"]
        receipt = {"status": "passed", "pairs": len(rows), "target_bases": int(lengths.sum()),
                   "all_manifest_fields_match_both_score_tables": True,
                   "frozen_training_protocol_unchanged": True, "input_sha256": dataset.hashes,
                   "artifact_sha256": {str(p.relative_to(REPO)): sha256(p) for p in paths},
                   "neural_snapshot_training_bases": neural_receipt["checkpoint_target_bases_seen"],
                   "neural_checkpoint_sha256": neural_receipt["checkpoint_sha256"],
                   "training_draws_reproduced": len(fit_indices), "unique_training_rows_in_fit": len(set(fit_indices)),
                   "fitting_copy_ids_overlap_test": False, "fitted_insertion_deletion_rates": rates,
                   "probability_checks": probability_checks, "max_classical_recalculation_error_nats": float(error.max()),
                   "aggregates": aggregates,
                   "float32_distance_max_pair_bits_difference": float(np.max(np.abs(scores[:, 0] - scores[:, 1]) / lengths / math.log(2))),
                   "length_conditioning_balanced_reduction_bits_per_base": float(weights @ (-scores[:, 2] / lengths / math.log(2))),
                   "source_representation": {"classical": "exact DNA of supplied source interval",
                                             "neural": "pooled frozen Borzoi features of full observed source plus interval indicator",
                                             "test_pairs_with_source_bases_outside_interval": int((excluded > 0).sum()),
                                             "median_extra_source_bases": float(np.median(excluded)),
                                             "maximum_extra_source_bases": int(excluded.max())},
                   "balanced_target_fraction_matching_aligned_source": fraction_same,
                   "both_condition_on_observed_target_length": True,
                   "both_receive_same_tree_distance_and_region_boundaries": True,
                   "baseline_receives_fixed_internal_alignment": False,
                   "baseline_sums_possible_alignments": True,
                   "baseline_refitted": False, "training_changed": False,
                   "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
                   "elapsed_seconds": time.monotonic() - start}
        save_json(output / "audit.json", receipt)
        print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    BaselineAudit().run()

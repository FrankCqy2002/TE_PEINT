"""Fit and score the classical baseline using joint, variable-length likelihood.

The historical transducer is reused read-only. Its `joint_log_probability`
already includes termination and sums over alignments, so neither a target-
length denominator nor an extra END penalty belongs in this score.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
import multiprocessing
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
import yaml

from dataset import EXPERIMENT, REPO, FrozenRegionPairs, sha256


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE_PATH = REPO / "tests/2026-11-14_ltr10_fragment_model/model/baseline.py"
TRACKING_PATH = REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py"
Transducer = import_file("cnn_classical_original_transducer", BASELINE_PATH).ObservedLengthTransducer


def joint_negative_log_probability(source, target, distance, rates):
    """Return natural-log joint NLL; the caller supplies raw tree distance."""
    if set(source + target) - set("ACGT"):
        raise ValueError("The shared benchmark requires known, ungapped DNA")
    if len(rates) != 2 or any(not math.isfinite(r) or r <= 0 for r in rates):
        raise ValueError("Two finite, positive insertion/deletion rates are required")
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("Tree distance must be finite and nonnegative")
    # This is an exact model limit, not a distance floor or approximation.
    if distance == 0:
        return 0.0 if source == target else math.inf
    value = -Transducer(*rates).joint_log_probability(source, target, distance)
    if math.isnan(value) or value < -1e-8:
        raise FloatingPointError("Invalid joint sequence probability")
    return max(value, 0.0)


def joint_bpb(joint_bits, lengths):
    """One headline metric: total joint bits divided by actual DNA base count."""
    bits = np.asarray(joint_bits, dtype=float)
    bases = np.asarray(lengths, dtype=float)
    if bits.shape != bases.shape or bits.ndim != 1 or not len(bits):
        raise ValueError("Expected equally shaped, nonempty per-pair score vectors")
    if not np.isfinite(bits).all() or (bits < -1e-8).any():
        raise FloatingPointError("Nonfinite or negative joint bits")
    if not np.isfinite(bases).all() or (bases <= 0).any() or not np.equal(bases, np.floor(bases)).all():
        raise ValueError("Lengths must count positive whole DNA bases")
    return float(bits.sum() / bases.sum())


def score_chunk(task):
    """A process-pool task preserves row order and has no tracking side effects."""
    pairs, rates = task
    return [joint_negative_log_probability(p.source, p.target, p.distance, rates) for p in pairs]


def write_json(path, value):
    """Atomic writes are confined to this invocation's exclusively claimed folder."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class ClassicalJointBenchmark:
    """All-training-row fit, then fixed-parameter scoring on the held-out test set.

    Training minimizes mean per-pair joint NLL / (target DNA length + 1),
    matching the neural target-loss normalization. Reporting uses total joint
    bits / total DNA bases. Species/group weights do not enter either calculation.
    """

    def __init__(self, config, settings, *, config_path=None, baseline_config_path=None):
        self.config, self.settings = config, settings
        self.data = FrozenRegionPairs(config)
        self.output = REPO / settings["output"]
        self.workers = int(settings.get("workers", 6))
        self.chunksize = int(settings.get("chunksize", 32))
        if self.workers < 1 or self.chunksize < 1:
            raise ValueError("Worker and chunk counts must be positive")
        self.sources = [Path(__file__).resolve(), Path(__file__).with_name("dataset.py"), BASELINE_PATH, TRACKING_PATH]
        self.sources.extend(Path(p).resolve() for p in (config_path, baseline_config_path) if p is not None)
        self.source_hashes = {str(p.relative_to(REPO)): sha256(p) for p in self.sources}
        self.trace = []

    def check_sources(self):
        self.data.verify_unchanged()
        for path, digest in self.source_hashes.items():
            if sha256(REPO / path) != digest:
                raise ValueError(f"Source/configuration changed during benchmark: {path}")

    def probabilities(self, pool, pairs, rates):
        tasks = [(pairs[i:i + self.chunksize], tuple(rates)) for i in range(0, len(pairs), self.chunksize)]
        chunks = map(score_chunk, tasks) if pool is None else pool.map(score_chunk, tasks)
        values = np.asarray([value for chunk in chunks for value in chunk], dtype=float)
        if values.shape != (len(pairs),) or not np.isfinite(values).all():
            raise FloatingPointError("Joint baseline produced an impossible/nonfinite example")
        return values

    def fit(self, pool, tracker, *, fold="train", authorize_fit=False):
        """No fold other than the original training fold may fit rates."""
        if not authorize_fit:
            raise RuntimeError("Fitting must be explicitly authorized by the caller")
        tracker.require_verified()
        if tracker.run is None or tracker.run.settings.mode != "online":
            raise RuntimeError("Fitting requires an established online W&B run")
        if fold != "train":
            raise ValueError("Baseline rate fitting is restricted to the training fold")
        pairs = self.data.folds["train"].pairs
        lengths = np.asarray([len(p.target) + 1 for p in pairs])
        lower, upper = map(float, self.settings.get("rate_bounds", [1e-6, 10.0]))
        initial = np.asarray(self.settings.get("initial_rates", [0.1, 0.1]), dtype=float)
        if not 0 < lower < upper or initial.shape != (2,) or not np.isfinite(initial).all() or ((initial < lower) | (initial > upper)).any():
            raise ValueError("Invalid rate bounds or initial insertion/deletion rates")
        start = time.monotonic()
        cache = {}

        def objective(log_rates):
            key = tuple(float(v) for v in log_rates)
            if key in cache:
                return cache[key]
            evaluation_start = time.monotonic()
            rates = np.exp(log_rates)
            nll = self.probabilities(pool, pairs, rates)
            score = float(np.mean(nll / lengths))
            row = {"evaluation": len(self.trace) + 1, "training_target_ce_nats": score,
                   "training_joint_bpb": joint_bpb(nll / math.log(2), lengths - 1),
                   "insertion_rate": float(rates[0]), "deletion_rate": float(rates[1]),
                   "evaluation_seconds": time.monotonic() - evaluation_start,
                   "elapsed_seconds": time.monotonic() - start}
            self.trace.append(row)
            cache[key] = score
            write_json(self.output / "fit_progress.json", {"status": "fitting", "trace": self.trace})
            tracker.log({f"baseline_fit/{name}": value for name, value in row.items()}, step=len(self.trace))
            print(json.dumps(row), flush=True)
            return score

        result = minimize(objective, np.log(initial), method="L-BFGS-B",
                          bounds=[(math.log(lower), math.log(upper))] * 2,
                          options={"maxiter": int(self.settings.get("maxiter", 100)),
                                   "ftol": float(self.settings.get("ftol", 1e-9)),
                                   "eps": float(self.settings.get("finite_difference_step", 1e-5))})
        rates = tuple(float(v) for v in np.exp(result.x))
        fit = {"status": "converged" if result.success else "not_converged", "rates": rates,
               "optimizer_success": bool(result.success), "optimizer_message": str(result.message),
               "iterations": int(result.nit), "objective_evaluations": len(self.trace),
               "objective_nats": float(objective(result.x)),
               "objective": "mean_per_pair_joint_NLL_divided_by_target_DNA_length_plus_one",
               "fit_fold": "train", "training_rows": len(pairs), "all_training_rows_used": True,
               "sampling": "none_all_rows_once_per_objective", "species_group_weights_used": False,
               "insertion_frequencies": [0.25] * 4, "substitution_model": "JC69_fixed_tree_distance_scale",
               "target_length_conditioning": False, "test_used_for_fitting": False,
               "fit_seconds": time.monotonic() - start, "settings": self.settings,
               "input_hashes": self.data.input_hashes, "source_hashes": self.source_hashes,
               "wandb_run_url": tracker.run.url, "trace": self.trace}
        write_json(self.output / "fit.json", fit)
        if not result.success:
            raise RuntimeError("Baseline optimization did not converge; test evaluation was not started")
        return fit

    def score(self, pool, fit, tracker, *, fold="test"):
        """Score every fixed test row once with the converged, training-only rates."""
        if fold != "test":
            raise ValueError("This benchmark entry scores the frozen test fold only")
        if (fit.get("status") != "converged" or fit.get("fit_fold") != "train"
                or fit.get("input_hashes") != self.data.input_hashes or fit.get("source_hashes") != self.source_hashes):
            raise ValueError("Scoring requires a converged training fit on these exact inputs")
        self.check_sources()
        pairs = self.data.folds[fold].pairs
        rates = tuple(fit["rates"])
        start = time.monotonic()
        nll = self.probabilities(pool, pairs, rates)
        rows = [{"row_index": i, "pair_id": p.pair_id, "direction": p.direction,
                 "source_id": p.source_id, "target_id": p.target_id,
                 "source_length": len(p.source), "target_length": len(p.target), "distance": p.distance,
                 "negative_log_probability": float(value), "joint_bits": float(value / math.log(2))}
                for i, (p, value) in enumerate(zip(pairs, nll))]
        with (self.output / "test_scores.tsv").open("x") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        summary = {"status": "complete", "model": "JC69_geometric_indel_joint", "fold": fold,
                   "metric": "joint_bpb", "joint_bpb": joint_bpb([r["joint_bits"] for r in rows], [r["target_length"] for r in rows]),
                   "pairs": len(rows), "target_DNA_bases": sum(r["target_length"] for r in rows),
                   "joint_bits": sum(r["joint_bits"] for r in rows), "rates": rates,
                   "source": "same_selected_observed_interval_as_neural_model",
                   "distance_units": "raw_tree_substitutions_per_base", "target_length_conditioning": False,
                   "termination": "implicit_in_transducer_joint_likelihood_no_extra_END_penalty",
                   "species_group_weights_used": False, "test_used_for_training_decisions": False,
                   "score_seconds": time.monotonic() - start, "input_hashes": self.data.input_hashes,
                   "source_hashes": self.source_hashes, "fit_sha256": sha256(self.output / "fit.json"),
                   "test_scores_sha256": sha256(self.output / "test_scores.tsv"), "wandb_run_url": tracker.run.url}
        self.check_sources()
        write_json(self.output / "summary.json", summary)
        tracker.log({"baseline_test/joint_bpb": summary["joint_bpb"], "baseline_test/pairs": len(rows),
                     "baseline_test/target_DNA_bases": summary["target_DNA_bases"]}, step=len(self.trace) + 1)
        print(json.dumps(summary), flush=True)
        return summary

    def run(self, tracker, *, authorize_fit=False):
        """Authorization and a verified online W&B round trip precede any fitting."""
        if not authorize_fit:
            raise RuntimeError("Fitting must be explicitly authorized by the caller")
        tracker.require_verified()
        self.check_sources()
        # Exclusive ownership prevents silently overwriting a previous benchmark.
        self.output.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        try:
            tracker.start("cnn-comparison-classical-joint", {"purpose": "train_only_classical_joint_refit_then_test",
                          "settings": self.settings, "input_hashes": self.data.input_hashes,
                          "source_hashes": self.source_hashes})
            if tracker.run is None or tracker.run.settings.mode != "online":
                raise RuntimeError("Online W&B run was not established")
            write_json(self.output / "status.json", {"status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
                                                    "wandb_run_url": tracker.run.url})
            if self.workers == 1:
                fit = self.fit(None, tracker, authorize_fit=authorize_fit)
                summary = self.score(None, fit, tracker)
            else:
                with ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                    fit = self.fit(pool, tracker, authorize_fit=authorize_fit)
                    summary = self.score(pool, fit, tracker)
            write_json(self.output / "status.json", {"status": "complete", "elapsed_seconds": time.monotonic() - start,
                                                    "metric": "joint_bpb", "joint_bpb": summary["joint_bpb"]})
            return summary
        except BaseException as exc:
            # Never serialize an SDK exception: it could contain request details.
            write_json(self.output / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                                    "error_type": type(exc).__name__, "elapsed_seconds": time.monotonic() - start})
            raise
        finally:
            tracker.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/workflow.yaml")
    parser.add_argument("--baseline-config", type=Path, default=EXPERIMENT / "config/baseline.yaml")
    parser.add_argument("--authorize-fit", action="store_true")
    args = parser.parse_args()
    if not args.authorize_fit:
        parser.error("--authorize-fit is required; no fitting has started")
    config = yaml.safe_load(args.config.read_text())
    settings = yaml.safe_load(args.baseline_config.read_text())
    tracker_class = import_file("cnn_classical_online_tracking", TRACKING_PATH).WandbTracker
    tracker = tracker_class(config.get("wandb", {}), REPO / settings["tracking"])
    benchmark = ClassicalJointBenchmark(config, settings, config_path=args.config, baseline_config_path=args.baseline_config)
    benchmark.run(tracker, authorize_fit=args.authorize_fit)


if __name__ == "__main__":
    main()
